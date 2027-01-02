//! Committed datatype inspection and in-place creation restrictions.

use alloc::collections::BTreeMap;
use core::num::NonZeroU32;

use hdf5_pure::CompoundMember;
use hdf5_pure::CompoundType;
use hdf5_pure::ContiguousStorage;
use hdf5_pure::DatatypeMemberName;
use hdf5_pure::{
    AttrValue, CharacterSet, DatasetBuilder, Datatype, DatatypeByteOrder, Error, File, FileBuilder,
    FixedPointType, FormatError, Group, Layout, MessageType, OffsetWidth, StringPadding,
    VariableLengthType,
};
use hdf5_pure_format::__private::{AccessMode, FormatWidths, MessageFlags};
use rstest::rstest;
use test_util::datatype;
use test_util::datatype::containers::{self, CompoundField, MemberOffset};
use test_util::datatype::leaf::{self, Version};
use test_util::identity::Fixture;
use test_util_hdf5::assertion;
use test_util_hdf5::file_builder;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;
use test_util_hdf5::{identity, storage};

#[rstest]
#[case::two_bytes(OffsetWidth::Two, 10)]
#[case::four_bytes(OffsetWidth::Four, 12)]
#[case::eight_bytes(OffsetWidth::Eight, 16)]
fn file_builder_writes_committed_compounds_at_the_file_offset_width(
    #[case] width: OffsetWidth,
    #[case] descriptor_size: u8,
) {
    let tag_offset = u64::from(descriptor_size);
    let datatype = string_and_tag(tag_offset);
    let expected = string_and_tag_bytes(descriptor_size, tag_offset);
    let mut builder = FileBuilder::new();
    builder.with_offset_width(width);
    builder.commit_datatype("record", datatype.clone());
    builder
        .create_dataset("value")
        .with_unallocated_storage(datatype.clone(), &[3])
        .with_committed_datatype("record");
    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let superblock = file.superblock();
    assert_eq!(superblock.offset_size(), width);
    let root = file.root();
    assert_eq!(root.named_datatype("record").unwrap(), datatype);
    assert_eq!(root.named_datatype_references("record").unwrap(), 2);
    let dataset = file.dataset("value").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), [3]);
    assert_eq!(dataset.element_size().unwrap(), 17);
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::Unallocated,
            size: 51,
        }
    );

    let datatype_address = storage::root_object_address(&file, &bytes, "record");
    let mut shared = datatype::committed_reference(datatype_address.get());
    let unused_address_bytes = size_of::<u64>() - usize::from(width.get());
    shared.truncate(shared.len() - unused_address_bytes);
    for (name, flags, body) in [
        (
            "record",
            MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING,
            expected,
        ),
        (
            "value",
            MessageFlags::CONSTANT | MessageFlags::SHARED,
            shared,
        ),
    ] {
        let address = storage::root_object_address(&file, &bytes, name);
        let header = hdf5_pure_metadata::__private::object_header::parse(
            &bytes,
            AccessMode::ReadOnly,
            usize::try_from(address.get()).unwrap(),
            FormatWidths {
                offsets: width,
                lengths: superblock.length_size(),
            },
        )
        .unwrap();
        let messages = header
            .messages
            .iter()
            .filter(|message| message.msg_type == MessageType::DATATYPE)
            .map(|message| (message.flags, message.data.as_slice()))
            .collect::<Vec<_>>();
        assert_eq!(messages, [(flags, body.as_slice())]);
    }
}

#[rstest]
#[case::different_layout(OffsetWidth::Two, 11, FormatError::CommittedDatatypeMismatch {
    path: "record".into(),
    user: "dataset \"value\"".into(),
})]
#[case::invalid_layout(OffsetWidth::Four, 10, FormatError::CompoundFieldOverlap {
    first: DatatypeMemberName::from(c"v"),
    second: DatatypeMemberName::from(c"tag"),
})]
fn file_builder_rejects_incompatible_committed_compound_uses_before_output(
    #[case] width: OffsetWidth,
    #[case] tag_offset: u64,
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    builder.with_offset_width(width);
    builder.commit_datatype("record", string_and_tag(12));
    builder
        .create_dataset("value")
        .with_unallocated_storage(string_and_tag(tag_offset), &[3])
        .with_committed_datatype("record");
    let mut destination = b"previous bytes".to_vec();
    let error = builder.finish_to(&mut destination).unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
    assert_eq!(destination, b"previous bytes");
}

#[test]
fn file_builder_counts_committed_datatype_references_from_all_attribute_owners() {
    let datatype = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ));
    let value = AttrValue::VarLenAsciiString("shared".into());
    let file = file_builder::build_and_open(|builder| {
        builder.with_offset_width(OffsetWidth::Two);
        builder.commit_datatype("string", datatype.clone());
        builder.set_attr_committed("label", value.clone(), "string");
        builder.create_group_with("group", |group| {
            group.set_attr_committed("label", value.clone(), "/string");
        });
        builder
            .create_dataset("dataset")
            .with_data::<u8>(&[5])
            .set_attr_committed("label", value.clone(), "string");
    });
    let root = file.root();
    let group = file.group("group").unwrap();
    let dataset = file.dataset("dataset").unwrap();
    assert_eq!(root.named_datatype_references("string").unwrap(), 4);
    let expected_datatypes = BTreeMap::from([("label".into(), datatype)]);
    let expected_attributes = BTreeMap::from([("label".into(), value)]);
    for (datatypes, attributes) in [
        (
            test_util_hdf5::attr::attr_datatypes_map(root.attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(root.attrs().unwrap()),
        ),
        (
            test_util_hdf5::attr::attr_datatypes_map(group.attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(group.attrs().unwrap()),
        ),
        (
            test_util_hdf5::attr::attr_datatypes_map(dataset.attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap()),
        ),
    ] {
        assert_eq!(datatypes, expected_datatypes);
        assert_eq!(attributes, expected_attributes);
    }
}

#[rstest]
#[case::dataset(false)]
#[case::attribute(true)]
fn in_place_creation_shares_committed_datatypes_and_preserves_existing_datasets(
    #[case] attribute: bool,
) {
    let path = test_util::temp::temp_path("committed.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("integer_type", Datatype::i32());
    builder
        .create_dataset("preserved")
        .with_data::<i32>(&[11, 13]);
    builder.write(&path).unwrap();
    {
        let file = session::open_rw(&path).unwrap();
        file.root()
            .create_dataset("created", |builder| {
                builder.with_data::<i32>(&[1]);
                if attribute {
                    builder.set_attr_committed("scale", AttrValue::I32(7), "integer_type");
                } else {
                    builder.with_committed_datatype("integer_type");
                }
            })
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("integer_type")
            .unwrap(),
        2
    );
    let created = reopened.dataset("created").unwrap();
    assert_eq!(created.read::<i32>().unwrap(), [1]);
    if attribute {
        assert_eq!(
            test_util_hdf5::attr::attrs_map(created.attrs().unwrap())["scale"],
            AttrValue::I32(7)
        );
    }
    assert_eq!(
        reopened
            .dataset("preserved")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11, 13]
    );
    reopened.close().unwrap();
}

#[rstest]
#[case::dataset(
    |builder: &mut DatasetBuilder| {
        builder.with_committed_datatype("integer_type");
    },
    "an overwrite changes values only; it cannot assign a committed datatype\nHINT: set it when the dataset is created"
)]
#[case::attribute(
    |builder: &mut DatasetBuilder| {
        builder.set_attr_committed("scale", AttrValue::I32(7), "integer_type");
    },
    "an overwrite changes values only; it cannot set attributes\nHINT: set them with a separate edit"
)]
fn in_place_overwrite_rejects_committed_datatypes_without_changing_the_file(
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected_reason: &str,
) {
    let path = test_util::temp::temp_path("committed-overwrite.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("integer_type", Datatype::i32());
    builder
        .create_dataset("preserved")
        .with_data::<i32>(&[11, 13]);
    builder.write(&path).unwrap();
    let before = std::fs::read(&path).unwrap();
    {
        let file = session::open_rw(&path).unwrap();
        let mut dataset = file.dataset("preserved").unwrap();
        let error = dataset
            .write_staged(|builder| {
                builder.with_data::<i32>(&[1, 2]);
                configure(builder);
            })
            .unwrap_err();
        assertion::edit_unsupported(&error, expected_reason);
        assert!(!file.has_staged_edits());
        drop(dataset);
        file.commit().unwrap();
        file.close().unwrap();
    }
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::committed_datatype_v1(Fixture::CommittedDatatypeV1)]
#[case::hard_link_undo(Fixture::HardLinkUndo)]
fn independent_identity_files_have_complete_contents(
    #[case] fixture: Fixture,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
) {
    let bytes = fixture.build();
    let file = backend.open_image(bytes.clone()).unwrap();
    identity::assert_contents(&file, fixture, DatatypeByteOrder::LittleEndian);
    identity::assert_storage(&file, &bytes, fixture);
    file.close().unwrap();
}

fn string_and_tag(tag_offset: u64) -> Datatype {
    Datatype::Compound(
        CompoundType::new(
            const { NonZeroU32::new(17).unwrap() },
            vec![
                CompoundMember::new(
                    DatatypeMemberName::from(c"v"),
                    0,
                    Datatype::VariableLength(VariableLengthType::string(
                        StringPadding::NullTerminate,
                        CharacterSet::Ascii,
                    )),
                ),
                CompoundMember::new(
                    DatatypeMemberName::from(c"tag"),
                    tag_offset,
                    Datatype::FixedPoint(FixedPointType::u8()),
                ),
            ],
        )
        .unwrap(),
    )
}

fn string_and_tag_bytes(descriptor_size: u8, tag_offset: u64) -> Vec<u8> {
    let byte = leaf::unsigned_byte(Version::One);
    let string = datatype::variable_length(
        Version::One.get(),
        NULL_TERMINATED_ASCII_FLAGS,
        u32::from(descriptor_size),
        &byte,
    );
    containers::compound(
        Version::Three.get(),
        [2, 0, 0],
        17,
        MemberOffset::One,
        &[
            CompoundField {
                name: b"v",
                offset: 0,
                datatype: &string,
            },
            CompoundField {
                name: b"tag",
                offset: tag_offset,
                datatype: &byte,
            },
        ],
    )
}

const NULL_TERMINATED_ASCII_FLAGS: [u8; 3] = [0x01, 0, 0];

#[test]
fn staged_group_named_datatypes_is_empty_for_new_and_replacement_groups() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("staged-named-datatypes.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("replaced", |group| {
        group.commit_datatype("old_type", Datatype::i32());
    });
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let fresh = file.root().create_group("fresh").unwrap();
    assert!(fresh.named_datatypes().unwrap().is_empty());

    file.root().delete("replaced").unwrap();
    let replaced = file.root().create_group("replaced").unwrap();
    assert!(replaced.named_datatypes().unwrap().is_empty());
    assert!(
        file.group("replaced")
            .unwrap()
            .named_datatypes()
            .unwrap()
            .is_empty()
    );

    file.commit().unwrap();
    assert!(fresh.named_datatypes().unwrap().is_empty());
    assert!(replaced.named_datatypes().unwrap().is_empty());
    drop(fresh);
    drop(replaced);
    file.close().unwrap();
}

#[rstest]
#[case::replaced_by_dataset(|group: &Group| {
    group
        .create_dataset("replaced", |builder| {
            builder.with_data::<i32>(&[1, 2]);
        })
        .map(drop)
})]
#[case::replaced_by_group(|group: &Group| group.create_group("replaced").map(drop))]
fn replacing_a_committed_datatype_excludes_it_from_listings_and_datatype_lookups(
    #[case] stage_replacement: fn(&Group) -> Result<(), Error>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("replace-committed-datatype.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("types", |group| {
        group.commit_datatype("kept", Datatype::i32());
        group.commit_datatype("replaced", Datatype::f64());
    });
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let group = file.group("types").unwrap();
    group.delete("replaced").unwrap();
    stage_replacement(&group).unwrap();

    assert_eq!(group.named_datatypes().unwrap(), ["kept"]);
    assert_eq!(group.named_datatype("kept").unwrap(), Datatype::i32());
    assert_eq!(group.named_datatype_references("kept").unwrap(), 1);
    assert_not_a_named_datatype(
        group.named_datatype("replaced").unwrap_err(),
        "types/replaced",
    );
    assert_not_a_named_datatype(
        group.named_datatype_references("replaced").unwrap_err(),
        "types/replaced",
    );
    assert_not_a_named_datatype(
        file.root().named_datatype("types/replaced").unwrap_err(),
        "types/replaced",
    );
    assert_not_a_named_datatype(
        file.root()
            .named_datatype_references("types/replaced")
            .unwrap_err(),
        "types/replaced",
    );

    file.commit().unwrap();
    assert_eq!(group.named_datatypes().unwrap(), ["kept"]);
    assert_not_a_named_datatype(
        group.named_datatype("replaced").unwrap_err(),
        "types/replaced",
    );
    assert_not_a_named_datatype(
        group.named_datatype_references("replaced").unwrap_err(),
        "types/replaced",
    );
    drop(group);
    file.close().unwrap();
}

#[test]
fn plain_staged_deletion_keeps_committed_datatype_visible_until_commit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("plain-delete-committed-datatype.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("shared", Datatype::i32());
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();
    root.delete("shared").unwrap();

    assert_eq!(root.named_datatypes().unwrap(), ["shared"]);
    assert_eq!(root.named_datatype("shared").unwrap(), Datatype::i32());
    assert_eq!(root.named_datatype_references("shared").unwrap(), 1);

    file.commit().unwrap();
    assert!(root.named_datatypes().unwrap().is_empty());
    assertion::path_not_found(root.named_datatype("shared").unwrap_err(), "shared");
    assertion::path_not_found(
        root.named_datatype_references("shared").unwrap_err(),
        "shared",
    );
    drop(root);
    file.close().unwrap();
}

#[rstest]
#[case::named_datatypes(|group: &Group| group.named_datatypes().map(drop))]
#[case::named_datatype_relative(|group: &Group| group.named_datatype("shared").map(drop))]
#[case::named_datatype_absolute(|group: &Group| group.named_datatype("/shared").map(drop))]
#[case::named_datatype_references_relative(|group: &Group| {
    group.named_datatype_references("shared").map(drop)
})]
#[case::named_datatype_references_absolute(|group: &Group| {
    group.named_datatype_references("/shared").map(drop)
})]
fn discarded_staged_group_rejects_named_datatype_listing_and_lookups(
    #[case] query: fn(&Group) -> Result<(), Error>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("discarded-group-named-datatypes.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("shared", Datatype::i32());
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let discarded = file.root().create_group("outer").unwrap();
    file.root().delete("outer").unwrap();
    let replacement = file.root().create_group("outer").unwrap();
    replacement
        .create_dataset("shared", |builder| {
            builder.with_data::<i32>(&[1]);
        })
        .unwrap();

    assertion::creation_discarded(query(&discarded).unwrap_err(), "outer");
    file.commit().unwrap();
    assertion::creation_discarded(query(&discarded).unwrap_err(), "outer");
    assert!(replacement.named_datatypes().unwrap().is_empty());
    assert_eq!(
        replacement.named_datatype("/shared").unwrap(),
        Datatype::i32()
    );
    assert_eq!(replacement.named_datatype_references("/shared").unwrap(), 1);
    drop(discarded);
    drop(replacement);
    file.close().unwrap();
}

fn assert_not_a_named_datatype(error: Error, expected_path: &str) {
    let Error::NotANamedDatatype(actual_path) = error else {
        panic!("expected NotANamedDatatype for {expected_path:?}, got {error:?}");
    };
    assert_eq!(actual_path, expected_path);
}

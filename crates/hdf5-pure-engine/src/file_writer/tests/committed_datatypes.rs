use hdf5_pure_core::Datatype;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util::attribute::{UnpaddedAttribute, UnpaddedVersion};

use super::super::*;
use super::support;
use crate::object_path::ObjectPath;

#[rstest]
#[case::one_reference(1)]
#[case::four_references(4)]
fn committed_datatype_header_matches_independent_bytes(#[case] references: u32) {
    let datatype = Datatype::u8();
    let datatype = write::Datatype::new(&datatype, WIDTHS.offsets).unwrap();
    let bytes = build_committed_datatype_oh(WIDTHS, datatype, references).unwrap();
    assert_eq!(
        bytes,
        support::expected_committed_datatype_header(references)
    );
}

#[test]
fn the_reference_count_is_the_link_plus_every_user() {
    let mut w = FileWriter::new();
    w.root_mut().commit_datatype("mytype", Datatype::i32());
    w.root_mut()
        .set_attr_committed("root_attr", AttrValue::I32(1), "mytype");
    let ds = w.root_mut().create_dataset("typed");
    ds.with_data::<i32>(&[1, 2]);
    ds.with_committed_datatype("mytype");
    ds.set_attr_committed("shared_attr", AttrValue::I32(2), "mytype");
    let bytes = w.finish().unwrap();

    // 1 hard link + the dataset + two attributes.
    assert_eq!(committed_reference_count(&bytes, "mytype"), Some(4));
}

#[rstest]
#[case::compact(UnpaddedVersion::Two, AttributeStorage::Compact, 0)]
#[case::dense(
    UnpaddedVersion::Three,
    AttributeStorage::Dense,
    crate::attribute_policy::DEFAULT_MAX_COMPACT
)]
fn writer_places_committed_attribute_bodies_with_resolved_addresses(
    #[case] version: UnpaddedVersion,
    #[case] storage: AttributeStorage,
    #[case] fillers: u16,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    use test_util::widths::Widths;

    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let mut writer = FileWriter::new();
    writer
        .with_offset_width(widths.offsets)
        .with_length_width(widths.lengths);
    writer.root_mut().commit_datatype("schema", Datatype::i32());
    for index in 0..fillers {
        writer
            .root_mut()
            .set_attr(&format!("a{index}"), AttrValue::I32(i32::from(index)));
    }
    let value = 17_i32;
    writer
        .root_mut()
        .set_attr_committed("label", AttrValue::I32(value), "schema");
    let image = writer.finish().unwrap();

    let (superblock, root) = support::parse_file(&image);
    let address = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(
            &image,
            AddressMap::from_effective_base(superblock.base_address()),
        ),
        AccessMode::ReadOnly,
        &superblock,
        widths,
        &ObjectPath::parse("schema").unwrap(),
    )
    .unwrap();
    let expected = UnpaddedAttribute::committed(
        version,
        "label",
        address,
        Widths::new(
            usize::from(offsets.get()),
            usize::from(widths.lengths.get()),
        ),
        &test_util::dataspace::VersionTwo::scalar().build(),
        &value.to_le_bytes(),
    )
    .build();
    assert_eq!(
        support::root_attribute_body(&image, &superblock, root, storage, "label"),
        expected
    );
}

#[test]
fn an_unreferenced_committed_type_stores_no_count() {
    let mut w = FileWriter::new();
    w.root_mut().commit_datatype("mytype", Datatype::i32());
    let bytes = w.finish().unwrap();

    assert_eq!(committed_reference_count(&bytes, "mytype"), None);
}

// Check the shared-message flag as well as the referenced datatype address.
#[test]
fn a_dataset_naming_a_committed_type_stores_a_reference_to_it() {
    let mut w = FileWriter::new();
    w.root_mut().commit_datatype("mytype", Datatype::i32());
    let ds = w.root_mut().create_dataset("typed");
    ds.with_data::<i32>(&[1, 2]);
    ds.with_committed_datatype("mytype");
    let bytes = w.finish().unwrap();

    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let type_addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("mytype").unwrap(),
    )
    .unwrap();
    let ds_addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("typed").unwrap(),
    )
    .unwrap();
    let hdr = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        ds_addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let msg = hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATATYPE)
        .expect("a dataset always has a datatype message");

    assert!(
        msg.flags.is_shared(),
        "the record must say its body is a reference, or the reference decodes as a type"
    );
    assert_eq!(
        msg.data,
        write::SharedReference::object_header(OFFSET_WIDTH, RelativeAddress::new(type_addr))
            .unwrap()
            .to_bytes()
            .unwrap(),
        "the reference must name the object the link resolves to"
    );
}

#[rstest]
#[case::root_attribute(false, "root attribute \"tag\"")]
#[case::subgroup_attribute(true, "attribute \"tag\" of group \"nested\"")]
fn committed_attribute_mismatch_identifies_root_or_subgroup(
    #[case] nested: bool,
    #[case] expected_user: &str,
) {
    let mut writer = FileWriter::new();
    writer.root_mut().commit_datatype("schema", Datatype::f64());
    if nested {
        writer
            .root_mut()
            .create_group_with("nested", |group| {
                group.set_attr_committed("tag", AttrValue::I32(1), "schema");
                Ok(())
            })
            .unwrap();
    } else {
        writer
            .root_mut()
            .set_attr_committed("tag", AttrValue::I32(1), "schema");
    }
    assert_eq!(
        writer.finish().unwrap_err(),
        FormatError::CommittedDatatypeMismatch {
            path: "schema".into(),
            user: expected_user.into(),
        }
    );
}

/// Reads a committed datatype's reference count, returning `None` for an omitted message.
fn committed_reference_count(bytes: &[u8], path: &str) -> Option<u32> {
    let sb = superblock::read(bytes).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let hdr = object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let msg = hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::OBJECT_REFERENCE_COUNT)?;
    Some(u32::from_le_bytes(msg.data[1..5].try_into().unwrap()))
}

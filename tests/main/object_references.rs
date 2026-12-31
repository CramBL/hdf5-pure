use alloc::collections::BTreeMap;

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::Group;
use hdf5_pure::LengthWidth;
use hdf5_pure::MaxExtent;
use hdf5_pure::Object;
use hdf5_pure::OffsetWidth;
use rstest::rstest;
use test_util::bytes;
use test_util::data_layout;
use test_util::dataspace::VersionTwo as DataspaceV2;
use test_util::datatype::{self, LegacyReference, leaf};
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2::Header as ObjectHeaderV2;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::assertion;
use test_util_hdf5::session;

#[rstest]
#[case::two_byte_ref_in_two_byte_file(OffsetWidth::Two, LengthWidth::Two, 2)]
#[case::eight_byte_ref_in_two_byte_file(OffsetWidth::Two, LengthWidth::Two, 8)]
#[case::four_byte_ref_in_four_byte_file(OffsetWidth::Four, LengthWidth::Four, 4)]
#[case::four_byte_ref_in_four_eight_file(OffsetWidth::Four, LengthWidth::Eight, 4)]
#[case::eight_byte_ref_in_four_byte_file(OffsetWidth::Four, LengthWidth::Four, 8)]
#[case::eight_byte_ref_in_eight_byte_file(OffsetWidth::Eight, LengthWidth::Eight, 8)]
fn dereference_resolves_object_references_at_file_offset_width_and_eight_bytes(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] ref_width: u32,
) {
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        lengths,
        0,
        &datatype::object_reference(ref_width),
        |addresses| {
            let values = [addresses.target, addresses.subgroup, addresses.target];
            (
                encode_references(&values, ref_width as usize),
                Some(values.len() as u64),
            )
        },
    );
    let file = File::from_bytes(file_bytes).unwrap();
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);

    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert_eq!(resolved.len(), 3);
    let Object::Dataset(first) = &resolved[0] else {
        panic!("expected dataset at index 0, got {:?}", resolved[0]);
    };
    assert_eq!(first.read::<f64>().unwrap(), TARGET_VALUES);

    let Object::Group(second) = &resolved[1] else {
        panic!("expected group at index 1, got {:?}", resolved[1]);
    };
    assert_eq!(
        second.dataset("member").unwrap().read::<f64>().unwrap(),
        MEMBER_VALUES
    );

    let Object::Dataset(third) = &resolved[2] else {
        panic!("expected dataset at index 2, got {:?}", resolved[2]);
    };
    assert_eq!(third.read::<f64>().unwrap(), TARGET_VALUES);
}

#[rstest]
#[case::two_byte(OffsetWidth::Two, LengthWidth::Two)]
#[case::four_byte(OffsetWidth::Four, LengthWidth::Four)]
#[case::eight_byte(OffsetWidth::Eight, LengthWidth::Eight)]
fn dereference_applies_userblock_base_address_at_each_offset_width(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let ref_width = u32::from(offsets.get());
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        lengths,
        512,
        &datatype::object_reference(ref_width),
        |addresses| {
            let values = [addresses.target, addresses.subgroup];
            (
                encode_references(&values, ref_width as usize),
                Some(values.len() as u64),
            )
        },
    );
    let file = File::from_bytes(file_bytes).unwrap();
    assert_eq!(file.superblock().base_address().get(), 512);
    assert_eq!(file.superblock().offset_size(), offsets);

    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert_eq!(resolved.len(), 2);
    let Object::Dataset(target) = &resolved[0] else {
        panic!("expected dataset at index 0, got {:?}", resolved[0]);
    };
    assert_eq!(target.read::<f64>().unwrap(), TARGET_VALUES);

    let Object::Group(group) = &resolved[1] else {
        panic!("expected group at index 1, got {:?}", resolved[1]);
    };
    assert_eq!(
        group.dataset("member").unwrap().read::<f64>().unwrap(),
        MEMBER_VALUES
    );
}

#[rstest]
#[case::two_byte_ref_in_two_byte_file(OffsetWidth::Two, 2)]
#[case::eight_byte_ref_in_two_byte_file(OffsetWidth::Two, 8)]
#[case::four_byte_ref_in_four_byte_file(OffsetWidth::Four, 4)]
#[case::eight_byte_ref_in_four_byte_file(OffsetWidth::Four, 8)]
#[case::eight_byte_ref_in_eight_byte_file(OffsetWidth::Eight, 8)]
fn dereference_returns_empty_vec_for_empty_reference_dataset(
    #[case] offsets: OffsetWidth,
    #[case] ref_width: u32,
) {
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        LengthWidth::Eight,
        0,
        &datatype::object_reference(ref_width),
        |_| (Vec::new(), None),
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert!(resolved.is_empty());
}

#[rstest]
#[case::two_byte_null(OffsetWidth::Two, 2, 0)]
#[case::two_byte_undefined(OffsetWidth::Two, 2, 0xFFFF)]
#[case::two_byte_file_eight_byte_null(OffsetWidth::Two, 8, 0)]
#[case::two_byte_file_eight_byte_file_undefined(OffsetWidth::Two, 8, 0xFFFF)]
#[case::two_byte_file_eight_byte_out_of_range(OffsetWidth::Two, 8, 0x1_0000)]
#[case::two_byte_file_eight_byte_u64_max(OffsetWidth::Two, 8, u64::MAX)]
#[case::four_byte_null(OffsetWidth::Four, 4, 0)]
#[case::four_byte_undefined(OffsetWidth::Four, 4, 0xFFFF_FFFF)]
#[case::four_byte_file_eight_byte_null(OffsetWidth::Four, 8, 0)]
#[case::four_byte_file_eight_byte_file_undefined(OffsetWidth::Four, 8, 0xFFFF_FFFF)]
#[case::four_byte_file_eight_byte_out_of_range(OffsetWidth::Four, 8, 0x1_0000_0000)]
#[case::four_byte_file_eight_byte_u64_max(OffsetWidth::Four, 8, u64::MAX)]
#[case::eight_byte_null(OffsetWidth::Eight, 8, 0)]
#[case::eight_byte_undefined(OffsetWidth::Eight, 8, u64::MAX)]
fn dereference_rejects_null_undefined_and_out_of_range_addresses(
    #[case] offsets: OffsetWidth,
    #[case] ref_width: u32,
    #[case] address: u64,
) {
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        LengthWidth::Eight,
        0,
        &datatype::object_reference(ref_width),
        |_| (encode_references(&[address], ref_width as usize), Some(1)),
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let error = file
        .dataset("references")
        .unwrap()
        .dereference()
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(error, FormatError::InvalidObjectReference(address));
}

#[rstest]
#[case::two_byte(OffsetWidth::Two, 2)]
#[case::four_byte(OffsetWidth::Four, 4)]
#[case::eight_byte(OffsetWidth::Eight, 8)]
fn dereference_resolves_committed_datatype_target(
    #[case] offsets: OffsetWidth,
    #[case] ref_width: u32,
) {
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        LengthWidth::Eight,
        0,
        &datatype::object_reference(ref_width),
        |addresses| {
            (
                encode_references(&[addresses.committed], ref_width as usize),
                Some(1),
            )
        },
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert_eq!(resolved.len(), 1);
    let Object::NamedDatatype(datatype) = &resolved[0] else {
        panic!("expected NamedDatatype, got {:?}", resolved[0]);
    };
    assert_eq!(*datatype, Datatype::f64());
}

#[rstest]
#[case::two_byte(OffsetWidth::Two, 2)]
#[case::four_byte(OffsetWidth::Four, 4)]
#[case::eight_byte(OffsetWidth::Eight, 8)]
fn dereference_rejects_unknown_object_header_target(
    #[case] offsets: OffsetWidth,
    #[case] ref_width: u32,
) {
    let (file_bytes, addresses) = build_reference_fixture(
        offsets,
        LengthWidth::Eight,
        0,
        &datatype::object_reference(ref_width),
        |addresses| {
            (
                encode_references(&[addresses.unknown], ref_width as usize),
                Some(1),
            )
        },
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let error = file
        .dataset("references")
        .unwrap()
        .dereference()
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::InvalidObjectReference(addresses.unknown)
    );
}

#[rstest]
#[case::one_byte_in_two_byte_file(OffsetWidth::Two, 1, "2-byte or 8-byte object reference")]
#[case::three_byte_in_two_byte_file(OffsetWidth::Two, 3, "2-byte or 8-byte object reference")]
#[case::four_byte_in_two_byte_file(OffsetWidth::Two, 4, "2-byte or 8-byte object reference")]
#[case::sixteen_byte_in_two_byte_file(OffsetWidth::Two, 16, "2-byte or 8-byte object reference")]
#[case::two_byte_in_four_byte_file(OffsetWidth::Four, 2, "4-byte or 8-byte object reference")]
#[case::three_byte_in_four_byte_file(OffsetWidth::Four, 3, "4-byte or 8-byte object reference")]
#[case::sixteen_byte_in_four_byte_file(OffsetWidth::Four, 16, "4-byte or 8-byte object reference")]
#[case::two_byte_in_eight_byte_file(OffsetWidth::Eight, 2, "8-byte object reference")]
#[case::three_byte_in_eight_byte_file(OffsetWidth::Eight, 3, "8-byte object reference")]
#[case::four_byte_in_eight_byte_file(OffsetWidth::Eight, 4, "8-byte object reference")]
#[case::sixteen_byte_in_eight_byte_file(OffsetWidth::Eight, 16, "8-byte object reference")]
fn dereference_rejects_unsupported_object_reference_element_widths(
    #[case] offsets: OffsetWidth,
    #[case] ref_width: u32,
    #[case] expected: &'static str,
) {
    let (file_bytes, _) = build_reference_fixture(
        offsets,
        LengthWidth::Eight,
        0,
        &datatype::object_reference(ref_width),
        |_| (vec![0u8; ref_width as usize], Some(1)),
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let error = file
        .dataset("references")
        .unwrap()
        .dereference()
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected,
            actual: "object reference with unsupported width",
        }
    );
}

#[rstest]
#[case::non_reference_dataset(datatype::f64_le(), vec![0u8; 8], "non-reference datatype")]
#[case::region_reference_dataset(
    LegacyReference::DatasetRegion.bytes(leaf::Version::One),
    vec![0u8; LegacyReference::DatasetRegion.size() as usize],
    "dataset region reference",
)]
fn dereference_rejects_non_object_reference_datatypes(
    #[case] reference_datatype: Vec<u8>,
    #[case] payload: Vec<u8>,
    #[case] actual: &'static str,
) {
    let (file_bytes, _) = build_reference_fixture(
        OffsetWidth::Four,
        LengthWidth::Four,
        0,
        &reference_datatype,
        |_| (payload, Some(1)),
    );
    let file = File::from_bytes(file_bytes).unwrap();
    let error = file
        .dataset("references")
        .unwrap()
        .dereference()
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "object reference",
            actual,
        }
    );
}

fn build_reference_fixture(
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock_size: usize,
    reference_datatype: &[u8],
    build_payload: impl FnOnce(&ReferenceFixtureAddresses) -> (Vec<u8>, Option<u64>),
) -> (Vec<u8>, ReferenceFixtureAddresses) {
    let widths = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let placeholder_superblock = Superblock::new(widths).build();
    let mut image = Image::starting_with(&vec![0u8; placeholder_superblock.len()]);

    let target_bytes: Vec<u8> = TARGET_VALUES
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let target = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .message(Message::new(
                MessageType::DATASPACE,
                &DataspaceV2::simple(widths, &[TARGET_VALUES.len() as u64], None).build(),
            ))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&target_bytes),
            ))
            .build(),
    ) as u64;

    let member_bytes: Vec<u8> = MEMBER_VALUES
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let member = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .message(Message::new(
                MessageType::DATASPACE,
                &DataspaceV2::simple(widths, &[MEMBER_VALUES.len() as u64], None).build(),
            ))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&member_bytes),
            ))
            .build(),
    ) as u64;

    let subgroup = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("member", member).build(widths),
            ))
            .build(),
    ) as u64;

    let committed = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .build(),
    ) as u64;

    let unknown = image.append(&ObjectHeaderV2::new().message(Message::nil(0)).build()) as u64;

    let addresses = ReferenceFixtureAddresses {
        target,
        subgroup,
        committed,
        unknown,
    };
    let (raw_payload, count) = build_payload(&addresses);
    let dataspace = match count {
        Some(len) => DataspaceV2::simple(widths, &[len], None).build(),
        None => DataspaceV2::null().build(),
    };
    let references = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, reference_datatype))
            .message(Message::new(MessageType::DATASPACE, &dataspace))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&raw_payload),
            ))
            .build(),
    ) as u64;

    let root = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("target", target).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("subgroup", subgroup).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("committed", committed).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("references", references).build(widths),
            ))
            .build(),
    ) as u64;

    let superblock = Superblock::new(widths)
        .base_address(userblock_size as u64)
        .root_header_address(root)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &superblock);

    let mut file_bytes = vec![0u8; userblock_size];
    file_bytes.extend_from_slice(&image.build());
    (file_bytes, addresses)
}

fn encode_references(addresses: &[u64], width: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(addresses.len() * width);
    for &address in addresses {
        bytes::push_uint(&mut payload, address, width);
    }
    payload
}

struct ReferenceFixtureAddresses {
    target: u64,
    subgroup: u64,
    committed: u64,
    unknown: u64,
}

const TARGET_VALUES: [f64; 3] = [10.0, 20.0, 30.0];
const MEMBER_VALUES: [f64; 1] = [42.0];

#[test]
fn dereferenced_group_listings_reflect_staged_children_and_replacements() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-staged-listings.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group_with("target", |group| {
            group.create_dataset("kept_ds").with_data::<i32>(&[1]);
            group.create_dataset("ds_to_group").with_data::<i32>(&[2]);
            group.create_group_with("kept_group", |_| Ok(()))?;
            group.create_group_with("group_to_ds", |_| Ok(()))?;
            group.commit_datatype("kept_type", Datatype::i32());
            group.commit_datatype("type_to_ds", Datatype::f64());
            group.commit_datatype("type_to_group", Datatype::u8());
            Ok(())
        })
        .unwrap();
    builder
        .create_dataset("references")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();

    root.delete("target/ds_to_group").unwrap();
    root.create_group("target/ds_to_group").unwrap();
    root.delete("target/group_to_ds").unwrap();
    root.create_dataset("target/group_to_ds", |builder| {
        builder.with_data::<i32>(&[20]);
    })
    .unwrap();
    root.delete("target/type_to_ds").unwrap();
    root.create_dataset("target/type_to_ds", |builder| {
        builder.with_data::<i32>(&[30]);
    })
    .unwrap();
    root.delete("target/type_to_group").unwrap();
    root.create_group("target/type_to_group").unwrap();
    root.create_dataset("target/staged_ds", |builder| {
        builder
            .with_data::<i32>(&[40])
            .with_chunks(&[2])
            .with_maxshape(&[MaxExtent::unlimited()]);
    })
    .unwrap();
    root.create_group("target/staged_group").unwrap();

    let deref_group = dereference_single_group(&file, "references");

    assert_eq!(
        deref_group.datasets().unwrap(),
        ["kept_ds", "group_to_ds", "type_to_ds", "staged_ds"]
    );
    assert_eq!(
        deref_group.groups().unwrap(),
        ["kept_group", "ds_to_group", "type_to_group", "staged_group"]
    );
    assert_eq!(deref_group.named_datatypes().unwrap(), ["kept_type"]);

    let mut iter_datasets: BTreeMap<String, _> = deref_group.iter_datasets().unwrap().collect();
    assert_eq!(
        iter_datasets.keys().map(String::as_str).collect::<Vec<_>>(),
        ["group_to_ds", "kept_ds", "staged_ds", "type_to_ds"]
    );
    let stored_ds = iter_datasets.remove("kept_ds").unwrap();
    let mut staged_ds = iter_datasets.remove("staged_ds").unwrap();
    assert_eq!(stored_ds.read::<i32>().unwrap(), [1]);
    assert_eq!(staged_ds.shape().unwrap(), [1]);
    let Error::NotCommitted(staged_ds_path) = staged_ds.read::<i32>().unwrap_err() else {
        panic!("expected NotCommitted for staged dataset");
    };
    assert_eq!(staged_ds_path, "target/staged_ds");

    let mut iter_groups: BTreeMap<String, _> = deref_group.iter_groups().unwrap().collect();
    assert_eq!(
        iter_groups.keys().map(String::as_str).collect::<Vec<_>>(),
        ["ds_to_group", "kept_group", "staged_group", "type_to_group"]
    );
    let stored_sub = iter_groups.remove("kept_group").unwrap();
    let staged_sub = iter_groups.remove("staged_group").unwrap();
    assert!(stored_sub.datasets().unwrap().is_empty());
    let Error::NotCommitted(staged_sub_path) = staged_sub.attrs().unwrap_err() else {
        panic!("expected NotCommitted for staged subgroup");
    };
    assert_eq!(staged_sub_path, "target/staged_group");

    staged_ds
        .append_staged(|appender| {
            appender.append::<i32>(&[41]);
        })
        .unwrap();
    staged_sub.set_attr("label", AttrValue::I64(7)).unwrap();

    let deref_before_commit = dereference_single_group(&file, "references");
    file.commit().unwrap();

    assert_eq!(staged_ds.read::<i32>().unwrap(), [40, 41]);
    assert_eq!(
        staged_sub.attrs().unwrap(),
        BTreeMap::from([("label".to_owned(), AttrValue::I64(7))])
    );
    assert!(matches!(stored_ds.read::<i32>(), Err(Error::StaleHandle)));
    assert!(matches!(stored_sub.datasets(), Err(Error::StaleHandle)));
    for stale in [&deref_group, &deref_before_commit] {
        assert!(matches!(stale.datasets(), Err(Error::StaleHandle)));
        assert!(matches!(stale.groups(), Err(Error::StaleHandle)));
        assert!(matches!(stale.named_datatypes(), Err(Error::StaleHandle)));
        assert!(matches!(stale.iter_datasets(), Err(Error::StaleHandle)));
        assert!(matches!(stale.iter_groups(), Err(Error::StaleHandle)));
    }

    drop(iter_datasets);
    drop(iter_groups);
    drop(stored_ds);
    drop(staged_ds);
    drop(stored_sub);
    drop(staged_sub);
    drop(deref_before_commit);
    drop(deref_group);
    drop(root);
    file.close().unwrap();
}

#[test]
fn dereferenced_group_iterated_staged_handles_report_creation_discarded_after_delete() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-staged-discarded.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("target", |_| Ok(())).unwrap();
    builder
        .create_dataset("references")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_dataset("target/staged_ds", |builder| {
            builder.with_data::<i32>(&[5]);
        })
        .unwrap();
    file.root().create_group("target/staged_group").unwrap();

    let deref_group = dereference_single_group(&file, "references");
    let (_, staged_ds) = deref_group.iter_datasets().unwrap().next().unwrap();
    let (_, staged_group) = deref_group.iter_groups().unwrap().next().unwrap();
    file.root().delete("target/staged_ds").unwrap();
    file.root().delete("target/staged_group").unwrap();

    assertion::creation_discarded(staged_ds.shape().unwrap_err(), "target/staged_ds");
    assertion::creation_discarded(staged_group.attrs().unwrap_err(), "target/staged_group");

    drop(staged_ds);
    drop(staged_group);
    drop(deref_group);
    file.close().unwrap();
}

#[test]
fn dereferenced_hard_linked_group_deduplicates_children_staged_through_aliases() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-hard-linked-aliases.h5");
    std::fs::write(&path, build_hard_linked_group_reference_fixture()).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();

    root.create_dataset("alias_a/from_a", |builder| {
        builder.with_data::<i32>(&[1]);
    })
    .unwrap();
    root.create_dataset("alias_b/from_b", |builder| {
        builder.with_data::<i32>(&[2]);
    })
    .unwrap();
    root.create_dataset("alias_a/dup_ds", |builder| {
        builder.with_data::<i32>(&[3]);
    })
    .unwrap();
    root.create_dataset("alias_b/dup_ds", |builder| {
        builder.with_data::<i32>(&[4]);
    })
    .unwrap();
    root.create_group("alias_a/sub_a").unwrap();
    root.create_group("alias_b/sub_b").unwrap();
    root.create_group("alias_a/dup_group").unwrap();
    root.create_group("alias_b/dup_group").unwrap();
    root.delete("alias_a/stored_type").unwrap();
    root.create_dataset("alias_a/stored_type", |builder| {
        builder.with_data::<i32>(&[9]);
    })
    .unwrap();

    let deref_group = dereference_single_group(&file, "references");

    assert_eq!(
        deref_group.datasets().unwrap(),
        ["stored_ds", "from_a", "from_b", "dup_ds", "stored_type"]
    );
    assert_eq!(
        deref_group.groups().unwrap(),
        ["stored_sub", "sub_a", "sub_b", "dup_group"]
    );
    assert!(deref_group.named_datatypes().unwrap().is_empty());
    assert_eq!(
        deref_group
            .iter_datasets()
            .unwrap()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["stored_ds", "from_a", "from_b", "dup_ds", "stored_type"]
    );
    assert_eq!(
        deref_group
            .iter_groups()
            .unwrap()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["stored_sub", "sub_a", "sub_b", "dup_group"]
    );

    drop(deref_group);
    drop(root);
    file.discard_staged_edits().unwrap();
    file.close().unwrap();
}

#[test]
fn dereferenced_group_ignores_children_staged_under_a_replacement_of_its_path_or_ancestor() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-replaced-group.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group_with("outer", |outer| {
            outer.create_group_with("inner", |inner| {
                inner.create_dataset("original").with_data::<i32>(&[1]);
                inner.commit_datatype("original_type", Datatype::i32());
                Ok(())
            })
        })
        .unwrap();
    builder
        .create_group_with("direct", |direct| {
            direct.create_dataset("original").with_data::<i32>(&[2]);
            direct.commit_datatype("original_type", Datatype::i32());
            Ok(())
        })
        .unwrap();
    builder
        .create_dataset("references")
        .with_path_references(&["direct", "outer/inner"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();

    root.delete("direct").unwrap();
    root.create_group_with("direct", |group| {
        group.create_dataset("original", |builder| {
            builder.with_data::<i32>(&[20]);
        });
        group.create_dataset("replacement_ds", |builder| {
            builder.with_data::<i32>(&[21]);
        });
        group.create_group("replacement_sub");
    })
    .unwrap();

    root.delete("outer").unwrap();
    root.create_group_with("outer", |outer| {
        outer.create_group_with("inner", |inner| {
            inner.create_dataset("replacement_ds", |builder| {
                builder.with_data::<i32>(&[10]);
            });
            inner.create_group("replacement_sub");
        });
    })
    .unwrap();

    let objects = file.dataset("references").unwrap().dereference().unwrap();
    let [Object::Group(deref_direct), Object::Group(deref_inner)] = objects.as_slice() else {
        panic!("expected two groups, got {objects:?}");
    };

    for (deref, expected_value) in [(deref_direct, 2), (deref_inner, 1)] {
        assert_eq!(deref.datasets().unwrap(), ["original"]);
        assert!(deref.groups().unwrap().is_empty());
        assert_eq!(deref.named_datatypes().unwrap(), ["original_type"]);
        let datasets: Vec<_> = deref.iter_datasets().unwrap().collect();
        assert_eq!(datasets.len(), 1);
        assert_eq!(datasets[0].0, "original");
        assert_eq!(datasets[0].1.read::<i32>().unwrap(), [expected_value]);
        assert_eq!(deref.iter_groups().unwrap().len(), 0);
    }

    drop(objects);
    drop(root);
    file.close().unwrap();
}

#[test]
fn dereferenced_hard_linked_group_lists_surviving_alias_children_when_other_alias_is_replaced() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-hard-linked-replaced-alias.h5");
    std::fs::write(&path, build_hard_linked_group_reference_fixture()).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();

    root.delete("alias_a").unwrap();
    root.create_group_with("alias_a", |group| {
        group.create_dataset("in_replacement", |builder| {
            builder.with_data::<i32>(&[10]);
        });
        group.create_group("replacement_sub");
    })
    .unwrap();
    root.create_dataset("alias_b/in_original", |builder| {
        builder.with_data::<i32>(&[20]);
    })
    .unwrap();
    root.create_group("alias_b/original_sub").unwrap();

    let deref_group = dereference_single_group(&file, "references");

    assert_eq!(
        deref_group.datasets().unwrap(),
        ["stored_ds", "in_original"]
    );
    assert_eq!(
        deref_group.groups().unwrap(),
        ["stored_sub", "original_sub"]
    );
    assert_eq!(deref_group.named_datatypes().unwrap(), ["stored_type"]);

    drop(deref_group);
    drop(root);
    file.commit().unwrap();
    let alias_a = file.group("alias_a").unwrap();
    assert_eq!(alias_a.datasets().unwrap(), ["in_replacement"]);
    assert_eq!(alias_a.groups().unwrap(), ["replacement_sub"]);
    let alias_b = file.group("alias_b").unwrap();
    let mut alias_b_datasets = alias_b.datasets().unwrap();
    alias_b_datasets.sort();
    assert_eq!(alias_b_datasets, ["in_original", "stored_ds"]);
    let mut alias_b_groups = alias_b.groups().unwrap();
    alias_b_groups.sort();
    assert_eq!(alias_b_groups, ["original_sub", "stored_sub"]);
    assert_eq!(alias_b.named_datatypes().unwrap(), ["stored_type"]);
    drop(alias_a);
    drop(alias_b);
    file.close().unwrap();
}

#[test]
fn dereferenced_root_group_listings_reflect_root_staged_children() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deref-root-staged.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("stored").with_data::<i32>(&[1]);
    builder.commit_datatype("replaced_type", Datatype::i32());
    builder
        .create_dataset("references")
        .with_path_references(&["/"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();
    root.delete("replaced_type").unwrap();
    root.create_dataset("replaced_type", |builder| {
        builder.with_data::<i32>(&[2]);
    })
    .unwrap();
    root.create_group("staged_group").unwrap();

    let deref_root = dereference_single_group(&file, "references");
    assert_eq!(
        deref_root.datasets().unwrap(),
        ["stored", "references", "replaced_type"]
    );
    assert_eq!(deref_root.groups().unwrap(), ["staged_group"]);
    assert!(deref_root.named_datatypes().unwrap().is_empty());

    drop(deref_root);
    drop(root);
    file.close().unwrap();
}

#[test]
fn stale_dataset_handle_metadata_getters_return_stale_handle() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("stale-dataset-metadata.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2, 3])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4])
        .with_shuffle();
    builder
        .create_dataset("references")
        .with_path_references(&["series"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let objects = file.dataset("references").unwrap().dereference().unwrap();
    let [Object::Dataset(handle)] = <[Object; 1]>::try_from(objects).unwrap() else {
        panic!("expected one dataset from object reference");
    };
    assert_eq!(handle.shape().unwrap(), vec![3]);
    assert_eq!(handle.element_size().unwrap(), 4);
    assert!(handle.is_chunked());

    file.root()
        .create_dataset("other", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap();
    file.commit().unwrap();

    let err = handle.shape().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.maxshape().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    assert!(!handle.is_chunked());
    let err = handle.chunk_shape().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.filters().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.layout().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.chunk_index().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.filter_pipeline().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = handle.element_size().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");

    drop(handle);
    file.close().unwrap();
}

fn dereference_single_group(file: &File, dataset_path: &str) -> Group {
    let objects = file.dataset(dataset_path).unwrap().dereference().unwrap();
    let [Object::Group(group)] = <[Object; 1]>::try_from(objects).unwrap() else {
        panic!("expected one group from {dataset_path:?}");
    };
    group
}

fn build_hard_linked_group_reference_fixture() -> Vec<u8> {
    let widths = Widths::EIGHT;
    let placeholder_superblock = Superblock::new(widths).build();
    let mut image = Image::starting_with(&vec![0u8; placeholder_superblock.len()]);

    let stored_ds_bytes = 1.0f64.to_le_bytes();
    let stored_ds = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .message(Message::new(
                MessageType::DATASPACE,
                &DataspaceV2::simple(widths, &[1], None).build(),
            ))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&stored_ds_bytes),
            ))
            .build(),
    ) as u64;
    let mut compact_link_info = vec![LINK_INFO_VERSION, 0];
    bytes::push_address(&mut compact_link_info, None, widths.offset);
    bytes::push_address(&mut compact_link_info, None, widths.offset);

    let stored_sub = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::LINK_INFO, &compact_link_info))
            .build(),
    ) as u64;
    let stored_type = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .build(),
    ) as u64;
    let mut ref_count = vec![OBJECT_REFERENCE_COUNT_VERSION];
    ref_count.extend_from_slice(&2u32.to_le_bytes());
    let shared_group = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::OBJECT_REFERENCE_COUNT,
                &ref_count,
            ))
            .message(Message::new(MessageType::LINK_INFO, &compact_link_info))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("stored_ds", stored_ds).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("stored_sub", stored_sub).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("stored_type", stored_type).build(widths),
            ))
            .build(),
    ) as u64;

    let ref_payload = encode_references(&[shared_group], 8);
    let references = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::DATATYPE,
                &datatype::object_reference(8),
            ))
            .message(Message::new(
                MessageType::DATASPACE,
                &DataspaceV2::simple(widths, &[1], None).build(),
            ))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&ref_payload),
            ))
            .build(),
    ) as u64;

    let root = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::LINK_INFO, &compact_link_info))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("alias_a", shared_group).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("alias_b", shared_group).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("references", references).build(widths),
            ))
            .build(),
    ) as u64;

    let superblock = Superblock::new(widths)
        .base_address(0)
        .root_header_address(root)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &superblock);
    image.build()
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_linkinfo`, version 4.0, defines Link Info version 0.
const LINK_INFO_VERSION: u8 = 0;
// Section `subsubsec_fmt4_dataobject_hdr_msg_refcount`, version 4.0, defines Object Reference
// Count version 0.
const OBJECT_REFERENCE_COUNT_VERSION: u8 = 0;

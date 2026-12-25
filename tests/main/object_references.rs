use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FormatError;
use hdf5_pure::LengthWidth;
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
fn dereference_rejects_committed_datatype_target(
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
                encode_references(&[addresses.committed], ref_width as usize),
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
        FormatError::InvalidObjectReference(addresses.committed)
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

    let addresses = ReferenceFixtureAddresses {
        target,
        subgroup,
        committed,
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
}

const TARGET_VALUES: [f64; 3] = [10.0, 20.0, 30.0];
const MEMBER_VALUES: [f64; 1] = [42.0];

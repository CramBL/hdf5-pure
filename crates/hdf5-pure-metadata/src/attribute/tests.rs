use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::{
    BaseAddress, DecodedRelativeAddress, FormatError, MessageType, OffsetWidth, RelativeAddress,
};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeContext;
use hdf5_pure_format::__private::AttributeCreationOrderIndex;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::AttributeRecord;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::{BTREE_V2_ATTRIBUTE_CREATION_ORDER, BTREE_V2_ATTRIBUTE_NAME};
use rstest::rstest;
use test_util::attribute as test_attr;
use test_util::btree::v2 as btree_v2;
use test_util::bytes as test_bytes;
use test_util::checksum as test_checksum;
use test_util::dataspace;
use test_util::datatype;
use test_util::fractal_heap as heap_fixture;
use test_util::object_header::{Message, MessageType as RecordType, v2};
use test_util::widths::Widths;

use super::read;
use super::*;
use crate::address::{AddressMap, ImageFormat};
use crate::attribute_policy::AttributeStorage;
use crate::object_header;
use crate::placed_source::PlacedSource;
use crate::view::{PhysicalBytes, PhysicalView, StoredBytes};

// "Fractal Heap" of the format specification, version 4.0, defines tiny heap ID type 2
// in bits 4 and 5. Zero length bits encode a one-byte object.
const TINY_ID_TAG: u8 = 0x20;

const WIDTHS: Widths = Widths::EIGHT;
const NODE_SIZE: u64 = 512;
const NAME_RECORD_SIZE: u16 = AttributeRecord::name_record_size(8);
const DENSE_BLOCK_ADDRESS: u64 = 0x600;

fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

fn shared_dense_record_fixture() -> (Vec<u8>, AttributeInfoMessage, FormatWidths) {
    let mut header = heap_fixture::Header::new(0xFFFF).build(WIDTHS);
    test_bytes::set_u16_at(&mut header, 5, 8);
    let len = header.len();
    test_checksum::restamp(&mut header, 0, len);
    let mut image = vec![0; 0x500];
    image[..header.len()].copy_from_slice(&header);
    let info = place_one_name_record(
        &mut image,
        &[TINY_ID_TAG, b'a', 0, 0, 0, 0, 0, 0],
        MessageFlags::SHARED,
        Some(42),
    );
    (image, info, FormatWidths::from_sizes(8, 8).unwrap())
}

fn place_one_name_record(
    image: &mut [u8],
    heap_id: &[u8],
    flags: MessageFlags,
    creation_index: Option<u16>,
) -> AttributeInfoMessage {
    let record = btree_v2::attribute_name_record(
        heap_id,
        flags.get(),
        creation_index.map_or(0, u32::from),
        9,
    );
    let index =
        btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, NAME_RECORD_SIZE, 0x300, 1).build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);
    image[0x200..0x200 + index.len()].copy_from_slice(&index);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    AttributeInfoMessage::new(
        OffsetWidth::Eight,
        creation_index,
        DecodedRelativeAddress::Defined(RelativeAddress::new(0)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x200)),
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap()
}

#[rstest]
#[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER)]
#[case::links(btree_v2::LINK_NAME_TYPE)]
fn dense_attribute_name_indexes_require_the_name_client(
    #[case] tree_type: u8,
    #[values(false, true)] streaming: bool,
) {
    let (mut image, info, widths) = shared_dense_record_fixture();
    let index = btree_v2::Header::new(tree_type, NAME_RECORD_SIZE, 0x300, 1).build(WIDTHS);
    image[0x200..0x200 + index.len()].copy_from_slice(&index);
    let error = if streaming {
        read::extract_dense_attributes(
            PhysicalView::with_format(
                image.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::ZERO,
            None,
            &mut |body, resolver| decode_attribute(body, AttributeContext::new(widths, resolver)),
        )
        .unwrap_err()
    } else {
        read::extract_dense_attributes_from_bytes(
            zero_base_bytes(&image),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::ZERO,
            widths,
            None,
        )
        .unwrap_err()
    };
    assert_eq!(error, FormatError::InvalidBTreeNodeType(tree_type));
}

#[rstest]
#[case::buffered_without_table(false, None)]
#[case::source_without_table(true, None)]
#[case::buffered_without_index(false, Some(SohmTable { indexes: vec![] }))]
#[case::source_without_index(true, Some(SohmTable { indexes: vec![] }))]
#[case::buffered_without_heap(false, Some(attribute_shared_table(None)))]
#[case::source_without_heap(true, Some(attribute_shared_table(None)))]
fn selected_shared_dense_records_report_shared_storage_errors(
    #[case] streaming: bool,
    #[case] table: Option<SohmTable>,
    #[values(0, 512)] base: usize,
) {
    let (image, info, widths) = shared_dense_record_fixture();
    let mut physical = vec![0; base];
    physical.extend_from_slice(&image);
    let expected = if table.is_some() {
        FormatError::SohmIndexMissing(MessageType::ATTRIBUTE.to_u16())
    } else {
        FormatError::UnsupportedSohmReference
    };
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
    let error = if streaming {
        read::extract_dense_attributes(
            PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses)),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::new(0),
            table.as_ref(),
            &mut |body, resolver| decode_attribute(body, AttributeContext::new(widths, resolver)),
        )
        .unwrap_err()
    } else {
        read::extract_dense_attributes_from_bytes(
            PhysicalBytes::new(&physical, addresses).stored().unwrap(),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::new(0),
            widths,
            table.as_ref(),
        )
        .unwrap_err()
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn dense_attribute_selectors_skip_shared_records_before_heap_access(#[case] base: usize) {
    let (image, info, widths) = shared_dense_record_fixture();
    let source = PlacedSource::new(base as u64, image);
    let mut selected = Vec::new();
    visit_dense_attribute_messages_from_source(
        &source.physical(widths).stored(),
        AccessMode::ReadWrite,
        &info,
        RelativeAddress::new(0),
        widths,
        None,
        |flags| {
            selected.push(flags);
            !flags.is_shared()
        },
        |_, _| panic!("a skipped record must not be visited"),
    )
    .unwrap();
    assert_eq!(selected, [MessageFlags::SHARED]);
    assert_eq!(
        source
            .reads
            .borrow()
            .iter()
            .map(|&(offset, _)| offset)
            .collect::<Vec<_>>(),
        [
            base as u64,
            base as u64,
            (base + 0x200) as u64,
            (base + 0x300) as u64
        ]
    );
}

#[rstest]
#[case::invalid_heap(0, false, FormatError::InvalidFractalHeapSignature)]
#[case::heap_before_missing_index(0, true, FormatError::InvalidFractalHeapSignature)]
#[case::missing_index(0x200, true, FormatError::UnexpectedEof { expected: 1, available: 0 })]
#[case::invalid_index(0x200, false, FormatError::InvalidBTreeV2Signature)]
fn dense_visits_preserve_storage_error_precedence(
    #[case] corrupt_at: usize,
    #[case] missing_index: bool,
    #[case] expected: FormatError,
    #[values(0, 512)] base: usize,
) {
    let (mut image, mut info, widths) = shared_dense_record_fixture();
    image[corrupt_at] = 0;
    if missing_index {
        info = AttributeInfoMessage::new(
            widths.offsets,
            info.max_creation_index(),
            DecodedRelativeAddress::Defined(info.fractal_heap_address().unwrap()),
            DecodedRelativeAddress::Undefined,
            info.creation_order_index(),
        )
        .unwrap();
    }
    let mut physical = vec![0; base];
    physical.extend_from_slice(&image);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
    let stored =
        PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses))
            .stored();
    assert_eq!(
        visit_dense_attribute_messages_from_source(
            &stored,
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::new(0),
            widths,
            None,
            |_| panic!("invalid storage is rejected before record selection"),
            |_, _| panic!("invalid storage is rejected before visiting messages"),
        )
        .unwrap_err(),
        expected
    );
    assert_eq!(
        read::extract_dense_attributes_from_bytes(
            PhysicalBytes::new(&physical, addresses).stored().unwrap(),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::new(0),
            widths,
            None,
        )
        .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::tracked(Some(42), Some(42))]
#[case::untracked(None, None)]
fn shared_dense_messages_preserve_tracked_creation_order(
    #[case] max_creation_index: Option<u16>,
    #[case] expected: Option<u16>,
) {
    let (image, mut info, widths) = shared_dense_record_fixture();
    info.set_max_creation_index(max_creation_index);
    let table = attribute_shared_table(Some(RelativeAddress::new(0)));
    let mut observed = Vec::new();
    let stored = PhysicalView::with_format(
        image.as_slice(),
        ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
    )
    .stored();
    visit_dense_attribute_messages_from_source(
        &stored,
        AccessMode::ReadOnly,
        &info,
        RelativeAddress::new(0),
        widths,
        Some(&table),
        |_| true,
        |data, order| {
            observed.push((data.to_vec(), order));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(observed, [(b"a".to_vec(), expected)]);
}

#[rstest]
#[case::complete(&[], None)]
#[case::trailing_bytes(&[0xa5, 0x5a], Some(2))]
fn a_dense_attribute_ends_its_heap_object(
    #[case] tail: &[u8],
    #[case] trailing: Option<usize>,
    #[values(false, true)] streaming: bool,
) {
    let message = test_util::attribute::Attribute::new(
        "a",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &1.5f64.to_le_bytes(),
    )
    .flags(test_util::attribute::Flags::NONE)
    .build();
    let (image, info, widths) = private_dense_record_fixture(&[message.as_slice(), tail].concat());
    let expected = match trailing {
        None => Ok(vec![parse(&message).unwrap()]),
        Some(trailing) => Err(FormatError::TrailingMetadataBytes {
            consumed: message.len(),
            frame_len: message.len() + trailing,
        }),
    };
    let read = if streaming {
        read::extract_dense_attributes(
            PhysicalView::with_format(
                image.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::ZERO,
            None,
            &mut |body, resolver| decode_attribute(body, AttributeContext::new(widths, resolver)),
        )
        .map(|attrs| attrs.into_iter().map(|attr| attr.message).collect())
    } else {
        read::extract_dense_attributes_from_bytes(
            zero_base_bytes(&image),
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::ZERO,
            widths,
            None,
        )
    };
    assert_eq!(read, expected);
}

fn private_dense_record_fixture(object: &[u8]) -> (Vec<u8>, AttributeInfoMessage, FormatWidths) {
    let heap = heap_fixture::Header::new(DENSE_BLOCK_ADDRESS)
        .heap_id_length(8)
        .managed_object_count(1);
    let header = heap.build(WIDTHS);
    let mut image = vec![0; DENSE_BLOCK_ADDRESS as usize];
    image[..header.len()].copy_from_slice(&header);
    image.extend_from_slice(&heap.direct_block(0, object, WIDTHS));
    let id = heap.managed_id(
        u16::try_from(heap.direct_block_prefix_len(WIDTHS)).unwrap(),
        u8::try_from(object.len()).unwrap(),
    );
    let info = place_one_name_record(&mut image, &id, MessageFlags::NONE, None);
    (image, info, FormatWidths::from_sizes(8, 8).unwrap())
}

fn attribute_shared_table(heap_address: Option<RelativeAddress>) -> SohmTable {
    SohmTable {
        indexes: vec![SohmIndexHeader {
            message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
            min_message_size: 1,
            list_max: 50,
            btree_min: 40,
            message_count: 1,
            kind: SohmIndexKind::List,
            index_address: None,
            heap_address,
        }],
    }
}

fn place_attribute_name_index(
    file: &mut [u8],
    header_at: usize,
    root_at: usize,
) -> Vec<NonEmptyRange<RelativeAddress>> {
    let record = vec![0; usize::from(NAME_RECORD_SIZE)];
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);
    let header = btree_v2::Header::new(
        BTREE_V2_ATTRIBUTE_NAME,
        NAME_RECORD_SIZE,
        u64::try_from(root_at).unwrap(),
        1,
    )
    .build(WIDTHS);
    file[header_at..header_at + header.len()].copy_from_slice(&header);
    file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);
    vec![
        NonEmptyRange::new(
            RelativeAddress::new(u64::try_from(header_at).unwrap()),
            NonZeroU64::new(u64::try_from(header.len()).unwrap()).unwrap(),
        )
        .unwrap(),
        NonEmptyRange::new(
            RelativeAddress::new(u64::try_from(root_at).unwrap()),
            NonZeroU64::new(NODE_SIZE).unwrap(),
        )
        .unwrap(),
    ]
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn dense_attribute_storage_walk_uses_only_defined_indexes(
    #[case] base: usize,
    #[values(
        AttributeCreationOrderIndex::Absent,
        AttributeCreationOrderIndex::Undefined
    )]
    index: AttributeCreationOrderIndex,
) {
    let mut file = vec![0; 0x800];
    let expected = place_attribute_name_index(&mut file, 0x100, 0x200);
    let info = AttributeInfoMessage::new(
        OffsetWidth::Eight,
        Some(1),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x80)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x100)),
        index,
    )
    .unwrap();

    let mut physical = vec![0; base];
    physical.extend_from_slice(&file);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let stored =
        PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses))
            .stored();
    let extents = collect_dense_attribute_index_storage_extents(&stored, &info, widths).unwrap();

    assert_eq!(extents, expected);
}

#[test]
fn attribute_info_storage_inspection_distinguishes_compact_dense_and_malformed() {
    let compact = AttributeInfoMessage::compact(OffsetWidth::Eight, None, false);
    let mut compact_bytes = vec![0u8; compact.encoded_len()];
    compact.encode_into(&mut compact_bytes).unwrap();
    assert_eq!(
        inspect_attribute_info_storage(OffsetWidth::Eight, &compact_bytes).unwrap(),
        AttributeStorage::Compact
    );

    let dense = AttributeInfoMessage::new(
        OffsetWidth::Eight,
        None,
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x400)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x500)),
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap();
    let mut dense_bytes = vec![0u8; dense.encoded_len()];
    dense.encode_into(&mut dense_bytes).unwrap();
    assert_eq!(
        inspect_attribute_info_storage(OffsetWidth::Eight, &dense_bytes).unwrap(),
        AttributeStorage::Dense
    );

    assert_eq!(
        inspect_attribute_info_storage(OffsetWidth::Eight, &[0xFF, 0]),
        Err(FormatError::InvalidAttributeInfoVersion(0xFF))
    );
}

#[test]
fn attribute_collection_inspection_reports_typed_creation_order_errors() {
    let header_bytes = v2::Header::new()
        .flags(v2::HeaderFlags::TRACKS_CREATION_ORDER)
        .build();
    let header = object_header::parse(
        &header_bytes,
        AccessMode::ReadOnly,
        0,
        FormatWidths::from_sizes(8, 8).unwrap(),
    )
    .unwrap();
    let name = b"a\0";
    let dt_bytes = datatype::fixed_string(4);
    let ds_bytes = dataspace::v1(0, dataspace::Flags::NONE, &[], None);
    let mut attr_bytes = vec![2, 0];
    attr_bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
    attr_bytes.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
    attr_bytes.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
    attr_bytes.extend_from_slice(name);
    attr_bytes.extend_from_slice(&dt_bytes);
    attr_bytes.extend_from_slice(&ds_bytes);
    attr_bytes.extend_from_slice(b"test");
    let scalar = parse(&attr_bytes).unwrap();
    assert_eq!(
        inspect_attribute_collection(
            &header,
            vec![StoredAttribute {
                message: scalar.clone(),
                creation_index: None,
            }],
            OffsetWidth::Eight,
        )
        .err(),
        Some(AttributeCollectionError::MissingCreationIndex)
    );
    assert_eq!(
        inspect_attribute_collection(
            &header,
            vec![StoredAttribute {
                message: scalar,
                creation_index: Some(u16::MAX),
            }],
            OffsetWidth::Eight,
        )
        .err(),
        Some(AttributeCollectionError::CreationCounterOverflow)
    );
}

#[rstest]
fn find_attribute_skips_malformed_compact_siblings(#[values(false, true)] streaming: bool) {
    let broken = test_util::attribute::Attribute::new("broken", &[0xFF; 8], &[], &[])
        .flags(test_util::attribute::Flags::NONE)
        .build();
    let healthy = test_util::attribute::Attribute::new(
        "healthy",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &42.5f64.to_le_bytes(),
    )
    .flags(test_util::attribute::Flags::NONE)
    .build();
    let header_bytes = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE, &broken))
        .message(Message::new(RecordType::ATTRIBUTE, &healthy))
        .build();
    let widths = FormatWidths::EIGHT;
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();
    let lookup = |name: &str| {
        if streaming {
            find_attribute(
                PhysicalView::with_format(
                    header_bytes.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &header,
                None,
                name,
            )
        } else {
            find_attribute_from_bytes(
                zero_base_bytes(&header_bytes),
                AccessMode::ReadOnly,
                &header,
                widths,
                None,
                name,
            )
        }
    };

    let found = lookup("healthy").unwrap().unwrap();
    assert_eq!(found.message.name, "healthy");
    assert_eq!(found.message.raw_data, 42.5f64.to_le_bytes());
    assert_eq!(found.creation_index, None);
    assert_eq!(lookup("missing").unwrap(), None);
    assert_eq!(
        lookup("broken").unwrap_err(),
        FormatError::InvalidDatatypeMessageVersion(15)
    );
}

#[rstest]
fn find_attribute_searches_dense_name_index_and_skips_unrelated_records(
    #[values(false, true)] streaming: bool,
) {
    let widths = FormatWidths::EIGHT;
    let target_msg = test_util::attribute::Attribute::new(
        "target",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &99.0f64.to_le_bytes(),
    )
    .flags(test_util::attribute::Flags::NONE)
    .build();
    let target_hash = hdf5_pure_format::__private::jenkins_lookup3(b"target");
    let before_hash = target_hash.wrapping_sub(1);
    let after_hash = target_hash.wrapping_add(1);
    assert!(before_hash < target_hash && target_hash < after_hash);

    let fh = heap_fixture::Header::new(0x400).heap_id_length(8);
    let fh_header = fh.build(WIDTHS);
    let obj_offset = u16::try_from(fh.direct_block_prefix_len(WIDTHS)).unwrap();
    let mut dblock = fh.direct_block(0x100, &target_msg, WIDTHS);
    dblock.resize(128, 0);
    let target_id = fh.managed_id(obj_offset, u8::try_from(target_msg.len()).unwrap());

    let broken_id = [0x30u8; 8];
    let records = [
        btree_v2::attribute_name_record(&broken_id, 0, 0, before_hash),
        btree_v2::attribute_name_record(&target_id, 0, 1, target_hash),
        btree_v2::attribute_name_record(&broken_id, 0, 2, after_hash),
    ];
    let index_hdr =
        btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, NAME_RECORD_SIZE, 0x300, 3).build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &records);

    let mut image = vec![0u8; 0x800];
    image[0x100..0x100 + fh_header.len()].copy_from_slice(&fh_header);
    image[0x200..0x200 + index_hdr.len()].copy_from_slice(&index_hdr);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    image[0x400..0x400 + dblock.len()].copy_from_slice(&dblock);

    let info_bytes = test_util::attribute::info(Some(0x100), Some(0x200), WIDTHS);
    let header_bytes = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE_INFO, &info_bytes))
        .build();
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();

    let lookup = |name: &str| {
        if streaming {
            find_attribute(
                PhysicalView::with_format(
                    image.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &header,
                None,
                name,
            )
        } else {
            find_attribute_from_bytes(
                zero_base_bytes(&image),
                AccessMode::ReadOnly,
                &header,
                widths,
                None,
                name,
            )
        }
    };

    let found = lookup("target").unwrap().unwrap();
    assert_eq!(found.message.name, "target");
    assert_eq!(found.message.raw_data, 99.0f64.to_le_bytes());
    assert_eq!(found.creation_index, None);
    assert_eq!(lookup("absent").unwrap(), None);
}

#[rstest]
fn find_attribute_resolves_dense_hash_collisions(#[values(false, true)] streaming: bool) {
    let widths = FormatWidths::EIGHT;
    let left_name = "k155448";
    let middle_name = "k3";
    let right_name = "k69209";
    let shared_hash = hdf5_pure_format::__private::jenkins_lookup3(left_name.as_bytes());
    assert_eq!(
        shared_hash,
        hdf5_pure_format::__private::jenkins_lookup3(right_name.as_bytes())
    );
    assert!(left_name < middle_name && middle_name < right_name);

    let entries = [(left_name, b'L'), (middle_name, b'M'), (right_name, b'R')];
    let messages: Vec<Vec<u8>> = entries
        .iter()
        .map(|(name, value)| {
            test_util::attribute::Attribute::new(
                name,
                &datatype::fixed_string(1),
                &dataspace::scalar(),
                &[*value],
            )
            .flags(test_util::attribute::Flags::NONE)
            .build()
        })
        .collect();

    let fh = heap_fixture::Header::new(0x400).heap_id_length(8);
    let fh_header = fh.build(WIDTHS);
    let mut offset = fh.direct_block_prefix_len(WIDTHS);
    let mut objects = Vec::new();
    let mut records = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let id = fh.managed_id(
            u16::try_from(offset).unwrap(),
            u8::try_from(message.len()).unwrap(),
        );
        records.push(btree_v2::attribute_name_record(
            &id,
            0,
            u32::try_from(index).unwrap(),
            shared_hash,
        ));
        objects.extend_from_slice(message);
        offset += message.len();
    }
    let mut dblock = fh.direct_block(0x100, &objects, WIDTHS);
    dblock.resize(128, 0);

    let index_hdr = btree_v2::Header::new(
        BTREE_V2_ATTRIBUTE_NAME,
        NAME_RECORD_SIZE,
        0x300,
        u16::try_from(records.len()).unwrap(),
    )
    .build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &records);

    let mut image = vec![0u8; 0x800];
    image[0x100..0x100 + fh_header.len()].copy_from_slice(&fh_header);
    image[0x200..0x200 + index_hdr.len()].copy_from_slice(&index_hdr);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    image[0x400..0x400 + dblock.len()].copy_from_slice(&dblock);

    let info_bytes = test_util::attribute::info(Some(0x100), Some(0x200), WIDTHS);
    let header_bytes = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE_INFO, &info_bytes))
        .build();
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();

    let lookup = |name| {
        if streaming {
            find_attribute(
                PhysicalView::with_format(
                    image.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &header,
                None,
                name,
            )
        } else {
            find_attribute_from_bytes(
                zero_base_bytes(&image),
                AccessMode::ReadOnly,
                &header,
                widths,
                None,
                name,
            )
        }
    };

    let found_left = lookup(left_name).unwrap().unwrap();
    assert_eq!(found_left.message.name, left_name);
    assert_eq!(found_left.message.raw_data, b"L");
    assert_eq!(found_left.creation_index, None);

    let found_right = lookup(right_name).unwrap().unwrap();
    assert_eq!(found_right.message.name, right_name);
    assert_eq!(found_right.message.raw_data, b"R");
    assert_eq!(found_right.creation_index, None);
}

#[rstest]
fn find_attribute_propagates_compact_creation_index_when_tracked(
    #[values(false, true)] streaming: bool,
) {
    let body = test_util::attribute::Attribute::new(
        "tracked",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &12.5f64.to_le_bytes(),
    )
    .flags(test_util::attribute::Flags::NONE)
    .build();
    let header_bytes = v2::Header::new()
        .flags(v2::HeaderFlags::TRACKS_CREATION_ORDER)
        .message(Message::new(RecordType::ATTRIBUTE, &body).with_creation_order(7))
        .build();
    let widths = FormatWidths::EIGHT;
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();
    let found = if streaming {
        find_attribute(
            PhysicalView::with_format(
                header_bytes.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &header,
            None,
            "tracked",
        )
    } else {
        find_attribute_from_bytes(
            zero_base_bytes(&header_bytes),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            "tracked",
        )
    }
    .unwrap()
    .unwrap();
    assert_eq!(found.message.name, "tracked");
    assert_eq!(found.creation_index, Some(7));
}

#[rstest]
#[case::tracked_valid(Some(20), 19, Ok(Some(19)))]
#[case::tracked_out_of_range(
    Some(20),
    u32::from(u16::MAX) + 1,
    Err(FormatError::AttributeCreationOrderOutOfRange(u32::from(u16::MAX) + 1))
)]
#[case::untracked_ignores_record_order(None, u32::from(u16::MAX) + 1, Ok(None))]
fn find_attribute_validates_dense_creation_index_when_tracked(
    #[case] max_creation_index: Option<u16>,
    #[case] stored_order: u32,
    #[case] expected_index: Result<Option<u16>, FormatError>,
    #[values(false, true)] streaming: bool,
) {
    let widths = FormatWidths::EIGHT;
    let target_msg = test_util::attribute::Attribute::new(
        "dense_attr",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &3.25f64.to_le_bytes(),
    )
    .flags(test_util::attribute::Flags::NONE)
    .build();
    let fh = heap_fixture::Header::new(0x400).heap_id_length(8);
    let fh_header = fh.build(WIDTHS);
    let obj_offset = u16::try_from(fh.direct_block_prefix_len(WIDTHS)).unwrap();
    let mut dblock = fh.direct_block(0x100, &target_msg, WIDTHS);
    dblock.resize(128, 0);
    let target_id = fh.managed_id(obj_offset, u8::try_from(target_msg.len()).unwrap());
    let record = btree_v2::attribute_name_record(
        &target_id,
        0,
        stored_order,
        hdf5_pure_format::__private::jenkins_lookup3(b"dense_attr"),
    );
    let index_hdr =
        btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, NAME_RECORD_SIZE, 0x300, 1).build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);

    let mut image = vec![0u8; 0x800];
    image[0x100..0x100 + fh_header.len()].copy_from_slice(&fh_header);
    image[0x200..0x200 + index_hdr.len()].copy_from_slice(&index_hdr);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    image[0x400..0x400 + dblock.len()].copy_from_slice(&dblock);

    let info = AttributeInfoMessage::new(
        OffsetWidth::Eight,
        max_creation_index,
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x100)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x200)),
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap();
    let info_bytes = hdf5_pure_format::__private::Encode::to_bytes(&info).unwrap();
    let header_bytes = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE_INFO, &info_bytes))
        .build();
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();

    let result = if streaming {
        find_attribute(
            PhysicalView::with_format(
                image.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &header,
            None,
            "dense_attr",
        )
    } else {
        find_attribute_from_bytes(
            zero_base_bytes(&image),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            "dense_attr",
        )
    };
    match expected_index {
        Ok(expected) => {
            let found = result.unwrap().unwrap();
            assert_eq!(found.message.name, "dense_attr");
            assert_eq!(found.creation_index, expected);
        }
        Err(expected) => assert_eq!(result.unwrap_err(), expected),
    }
}

#[rstest]
fn find_attribute_scans_dense_records_for_replacement_character_name(
    #[values(false, true)] streaming: bool,
) {
    let widths = FormatWidths::EIGHT;
    let first_msg = test_attr::Attribute::new(
        "alpha",
        &datatype::fixed_string(1),
        &dataspace::scalar(),
        b"A",
    )
    .flags(test_attr::Flags::NONE)
    .build();
    let mut non_utf8_msg = test_attr::Attribute::new(
        "midX",
        &datatype::fixed_string(1),
        &dataspace::scalar(),
        b"B",
    )
    .flags(test_attr::Flags::NONE)
    .build();
    assert_eq!(&non_utf8_msg[8..13], b"midX\0");
    non_utf8_msg[11] = 0xFF;
    let last_msg = test_attr::Attribute::new(
        "omega",
        &datatype::fixed_string(1),
        &dataspace::scalar(),
        b"C",
    )
    .flags(test_attr::Flags::NONE)
    .build();

    let mut entries = [
        (b"alpha".as_slice(), 10u32, first_msg),
        (b"mid\xFF".as_slice(), 20u32, non_utf8_msg),
        (b"omega".as_slice(), 30u32, last_msg),
    ];
    entries.sort_by_key(|(raw_name, _, _)| (test_checksum::lookup3(raw_name), *raw_name));
    assert_eq!(entries[1].0, b"mid\xFF");

    let fh = heap_fixture::Header::new(0x400).heap_id_length(8);
    let fh_header = fh.build(WIDTHS);
    let mut offset = fh.direct_block_prefix_len(WIDTHS);
    let mut objects = Vec::new();
    let mut records = Vec::new();
    for (raw_name, creation_order, message) in &entries {
        let id = fh.managed_id(
            u16::try_from(offset).unwrap(),
            u8::try_from(message.len()).unwrap(),
        );
        records.push(btree_v2::attribute_name_record(
            &id,
            0,
            *creation_order,
            test_checksum::lookup3(raw_name),
        ));
        objects.extend_from_slice(message);
        offset += message.len();
    }
    let mut dblock = fh.direct_block(0x100, &objects, WIDTHS);
    dblock.resize(256, 0);

    let index_hdr = btree_v2::Header::new(
        BTREE_V2_ATTRIBUTE_NAME,
        NAME_RECORD_SIZE,
        0x300,
        u16::try_from(records.len()).unwrap(),
    )
    .build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &records);

    let mut image = vec![0u8; 0x800];
    image[0x100..0x100 + fh_header.len()].copy_from_slice(&fh_header);
    image[0x200..0x200 + index_hdr.len()].copy_from_slice(&index_hdr);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    image[0x400..0x400 + dblock.len()].copy_from_slice(&dblock);

    let info = AttributeInfoMessage::new(
        OffsetWidth::Eight,
        Some(40),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x100)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x200)),
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap();
    let info_bytes = info.to_bytes().unwrap();
    let header_bytes = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE_INFO, &info_bytes))
        .build();
    let header = object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, widths).unwrap();

    let lookup = |name: &str| {
        if streaming {
            find_attribute(
                PhysicalView::with_format(
                    image.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &header,
                None,
                name,
            )
        } else {
            find_attribute_from_bytes(
                zero_base_bytes(&image),
                AccessMode::ReadOnly,
                &header,
                widths,
                None,
                name,
            )
        }
    };

    let found = lookup("mid\u{FFFD}").unwrap().unwrap();
    assert_eq!(found.message.name, "mid\u{FFFD}");
    assert_eq!(found.message.raw_data, b"B");
    assert_eq!(found.creation_index, Some(20));
    assert_eq!(lookup("absent\u{FFFD}").unwrap(), None);
}

fn parse(data: &[u8]) -> Result<AttributeMessage, FormatError> {
    decode_attribute(
        BorrowedBody::exact_object(data),
        AttributeContext::without_resolver(FormatWidths::EIGHT),
    )
}

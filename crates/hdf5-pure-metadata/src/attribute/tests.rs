use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::{BaseAddressExt, NonEmptyRange, RelativeAddressExt};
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
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::{BTREE_V2_ATTRIBUTE_CREATION_ORDER, BTREE_V2_ATTRIBUTE_NAME};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::bytes as test_bytes;
use test_util::checksum as test_checksum;
use test_util::dataspace;
use test_util::datatype;
use test_util::fractal_heap as heap_fixture;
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
    let header_bytes = test_util::object_header::v2::Header::new()
        .flags(test_util::object_header::v2::HeaderFlags::TRACKS_CREATION_ORDER)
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

fn parse(data: &[u8]) -> Result<AttributeMessage, FormatError> {
    decode_attribute(
        BorrowedBody::exact_object(data),
        AttributeContext::without_resolver(FormatWidths::EIGHT),
    )
}

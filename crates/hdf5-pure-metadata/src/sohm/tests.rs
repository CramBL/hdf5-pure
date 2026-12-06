use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTREE_V2_LINK_CREATION_ORDER;
use hdf5_pure_format::__private::FHEAP_ID_LEN;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmLocation;
use hdf5_pure_format::__private::SohmRecord;
use hdf5_pure_format::__private::SohmTable;
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::fractal_heap;
use test_util::image::Image;
use test_util::sohm;
use test_util::widths::Widths;

use super::read;
use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::view::PhysicalBytes;
use crate::view::PhysicalView;
use crate::view::StoredBytes;
use crate::view::StoredView;

const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

#[derive(Clone, Copy, Debug)]
enum InvalidIndex {
    AddressOverflow,
    BTreeTruncated,
    BTreeType,
    ListSignature,
    ListTruncated,
}

#[rstest]
#[case::address_overflow(InvalidIndex::AddressOverflow)]
#[case::btree_truncated(InvalidIndex::BTreeTruncated)]
#[case::btree_type(InvalidIndex::BTreeType)]
#[case::list_signature(InvalidIndex::ListSignature)]
#[case::list_truncated(InvalidIndex::ListTruncated)]
fn stored_indexes_preserve_exact_errors(
    #[case] invalid: InvalidIndex,
    #[values(0, 512)] base: usize,
) {
    let btree = matches!(
        invalid,
        InvalidIndex::BTreeTruncated | InvalidIndex::BTreeType
    );
    let address = if matches!(invalid, InvalidIndex::AddressOverflow) {
        u64::MAX
    } else {
        64
    };
    let mut encoded = if btree {
        btree_v2::Header::new(BTREE_V2_LINK_CREATION_ORDER, sohm::RECORD_SIZE - 1, 256, 1)
            .build(Widths::EIGHT)
    } else {
        sohm::list(&[sohm::heap_record(7, 3, [0; 8], Widths::EIGHT)])
    };
    let expected = match invalid {
        InvalidIndex::AddressOverflow => FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: if base == 0 {
                encoded.len() as u64
            } else {
                base as u64
            },
        },
        InvalidIndex::BTreeTruncated => {
            let expected = address + u64::try_from(encoded.len()).unwrap();
            encoded.truncate(encoded.len() - 5);
            FormatError::UnexpectedSourceEof {
                expected,
                available: address + u64::try_from(encoded.len()).unwrap(),
            }
        }
        InvalidIndex::ListTruncated => {
            let expected = (base + 64 + encoded.len()) as u64;
            encoded.pop();
            FormatError::UnexpectedSourceEof {
                expected,
                available: expected - 1,
            }
        }
        InvalidIndex::BTreeType => FormatError::InvalidSohmBTreeType(BTREE_V2_LINK_CREATION_ORDER),
        InvalidIndex::ListSignature => {
            encoded[0] = 0;
            FormatError::InvalidSohmListSignature
        }
    };
    let mut image = vec![0; base + 64];
    image.extend_from_slice(&encoded);
    let stored = stored_view(&image, base as u64, FORMAT_WIDTHS);
    let index = SohmIndexHeader {
        message_type_flags: 1 << MessageType::DATATYPE.to_u16(),
        min_message_size: 0,
        list_max: 50,
        btree_min: 40,
        message_count: 1,
        kind: if btree {
            SohmIndexKind::BTree
        } else {
            SohmIndexKind::List
        },
        index_address: Some(StoredAddress::new(address)),
        heap_address: None,
    };
    assert_eq!(
        read::read_index_records_from_source(&stored, &index, FORMAT_WIDTHS).unwrap_err(),
        expected,
    );
}

#[rstest]
#[case::two_byte_leaf(
    btree_with_unpadded_record(TWO_BYTE_OFFSETS, TWO_BYTE_OBJECT_HEADER_SPAN),
    OffsetWidth::Two,
    TWO_BYTE_OBJECT_HEADER_SPAN
)]
#[case::four_byte_leaf(
    btree_with_unpadded_record(FOUR_BYTE_OFFSETS, FOUR_BYTE_OBJECT_HEADER_SPAN),
    OffsetWidth::Four,
    FOUR_BYTE_OBJECT_HEADER_SPAN
)]
#[case::two_byte_missing_leaf(
    btree_header(TWO_BYTE_OFFSETS, TWO_BYTE_OBJECT_HEADER_SPAN, 1),
    OffsetWidth::Two,
    TWO_BYTE_OBJECT_HEADER_SPAN
)]
#[case::four_byte_missing_leaf(
    btree_header(FOUR_BYTE_OFFSETS, FOUR_BYTE_OBJECT_HEADER_SPAN, 1),
    OffsetWidth::Four,
    FOUR_BYTE_OBJECT_HEADER_SPAN
)]
fn index_reader_rejects_an_unpadded_btree_stride_before_reading_nodes(
    #[case] image: Vec<u8>,
    #[case] offsets: OffsetWidth,
    #[case] stride: u16,
) {
    assert_index_records(
        &image,
        SohmIndexKind::BTree,
        1,
        offsets,
        Err(FormatError::DataSizeMismatch {
            expected: usize::from(sohm::RECORD_SIZE),
            actual: usize::from(stride),
        }),
    );
}

#[rstest]
#[case::two(TWO_BYTE_OFFSETS, OffsetWidth::Two)]
#[case::four(FOUR_BYTE_OFFSETS, OffsetWidth::Four)]
#[case::eight(Widths::EIGHT, OffsetWidth::Eight)]
fn index_reader_decodes_the_same_mixed_records_from_lists_and_btrees(
    #[case] widths: Widths,
    #[case] offsets: OffsetWidth,
) {
    let id = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut object_header =
        sohm::object_header_record(3, ATTRIBUTE_MESSAGE_TYPE, 2, 0x1234, widths);
    object_header[sohm::OBJECT_HEADER_ADDRESS_OFFSET + widths.offset..].fill(0xA5);
    let records = [object_header, sohm::heap_record(7, 4, id, widths)];
    let expected = vec![
        SohmRecord {
            hash: 3,
            location: SohmLocation::ObjectHeader {
                message_type: ATTRIBUTE_MESSAGE_TYPE,
                creation_index: 2,
                address: StoredAddress::new(0x1234),
            },
        },
        SohmRecord {
            hash: 7,
            location: SohmLocation::Heap {
                reference_count: 4,
                heap_id: id,
            },
        },
    ];
    assert_index_records(
        &sohm::list(&records),
        SohmIndexKind::List,
        2,
        offsets,
        Ok(expected.clone()),
    );
    let mut list_with_reserved_capacity = sohm::list(&records);
    list_with_reserved_capacity.extend_from_slice(&vec![0xA5; 3 * usize::from(sohm::RECORD_SIZE)]);
    assert_index_records(
        &list_with_reserved_capacity,
        SohmIndexKind::List,
        2,
        offsets,
        Ok(expected.clone()),
    );
    assert_index_records(
        &single_leaf_btree(widths, sohm::RECORD_SIZE, &records),
        SohmIndexKind::BTree,
        2,
        offsets,
        Ok(expected),
    );
}

#[test]
fn index_reader_applies_btree_header_checksum_policy_before_checking_the_stride() {
    let stride = sohm::RECORD_SIZE + 1;
    let mut header = btree_header(Widths::EIGHT, stride, 1);
    let checksum_error = damage_checksum(&mut header);
    assert_index_records(
        &header,
        SohmIndexKind::BTree,
        1,
        OffsetWidth::Eight,
        Err(if cfg!(feature = "checksum") {
            checksum_error
        } else {
            FormatError::DataSizeMismatch {
                expected: usize::from(sohm::RECORD_SIZE),
                actual: usize::from(stride),
            }
        }),
    );
}

#[rstest]
#[case::list(sohm::list(&[record_with_invalid_location()]), SohmIndexKind::List, 0)]
#[case::btree(
    single_leaf_btree(Widths::EIGHT, sohm::RECORD_SIZE, &[record_with_invalid_location()]),
    SohmIndexKind::BTree,
    ROOT_ADDRESS,
)]
fn shared_message_index_reader_applies_checksum_policy_before_decoding_locations(
    #[case] mut image: Vec<u8>,
    #[case] kind: SohmIndexKind,
    #[case] container_at: usize,
) {
    let location_error = FormatError::InvalidSohmRecordLocation(INVALID_LOCATION);
    assert_index_records(
        &image,
        kind,
        1,
        OffsetWidth::Eight,
        Err(location_error.clone()),
    );
    let checksum_error = damage_checksum(&mut image[container_at..]);
    assert_index_records(
        &image,
        kind,
        1,
        OffsetWidth::Eight,
        Err(if cfg!(feature = "checksum") {
            checksum_error
        } else {
            location_error
        }),
    );
}

fn record_with_invalid_location() -> Vec<u8> {
    let mut record = sohm::heap_record(7, 3, [1; FHEAP_ID_LEN], Widths::EIGHT);
    record[0] = INVALID_LOCATION;
    record
}

fn btree_with_unpadded_record(widths: Widths, stride: u16) -> Vec<u8> {
    let mut record = sohm::object_header_record(7, ATTRIBUTE_MESSAGE_TYPE, 2, 64, widths);
    record.truncate(usize::from(stride));
    single_leaf_btree(widths, stride, &[record])
}

fn single_leaf_btree(widths: Widths, stride: u16, records: &[Vec<u8>]) -> Vec<u8> {
    let header = btree_header(widths, stride, u16::try_from(records.len()).unwrap());
    let mut image = Image::starting_with(&header);
    image.place(ROOT_ADDRESS, &btree_v2::leaf(sohm::BTREE_TYPE, records));
    image.build()
}

fn btree_header(widths: Widths, stride: u16, count: u16) -> Vec<u8> {
    btree_v2::Header::new(sohm::BTREE_TYPE, stride, ROOT_ADDRESS as u64, count).build(widths)
}

fn assert_index_records(
    image: &[u8],
    kind: SohmIndexKind,
    message_count: u16,
    offsets: OffsetWidth,
    expected: Result<Vec<SohmRecord>, FormatError>,
) {
    let index = SohmIndexHeader {
        message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
        min_message_size: 0,
        list_max: 50,
        btree_min: 40,
        message_count,
        kind,
        index_address: Some(StoredAddress::new(0)),
        heap_address: None,
    };
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Eight,
    };
    let bytes = zero_base_bytes(image);
    assert_eq!(
        read::read_index_records_from_source(&bytes, &index, widths),
        expected,
    );
    let view = stored_view(image, 0, widths);
    assert_eq!(
        read::read_index_records_from_source(&view, &index, widths),
        expected,
    );
}

fn damage_checksum(bytes: &mut [u8]) -> FormatError {
    let (body, stored) = bytes
        .split_last_chunk_mut::<{ checksum::CHECKSUM }>()
        .unwrap();
    stored[0] ^= 1;
    FormatError::ChecksumMismatch {
        expected: u32::from_le_bytes(*stored),
        computed: checksum::lookup3(body),
    }
}

const ROOT_ADDRESS: usize = 256;
const ATTRIBUTE_MESSAGE_TYPE: u8 = MessageType::ATTRIBUTE.to_u16().to_le_bytes()[0];
const INVALID_LOCATION: u8 = 9;
const TWO_BYTE_OFFSETS: Widths = Widths {
    offset: 2,
    length: 8,
};
const FOUR_BYTE_OFFSETS: Widths = Widths {
    offset: 4,
    length: 8,
};
const TWO_BYTE_OBJECT_HEADER_SPAN: u16 =
    (sohm::OBJECT_HEADER_ADDRESS_OFFSET + TWO_BYTE_OFFSETS.offset) as u16;
const FOUR_BYTE_OBJECT_HEADER_SPAN: u16 =
    (sohm::OBJECT_HEADER_ADDRESS_OFFSET + FOUR_BYTE_OFFSETS.offset) as u16;

#[rstest]
#[case::buffered_long(false, 9)]
#[case::source_long(true, 9)]
#[case::buffered_short(false, 7)]
#[case::source_short(true, 7)]
fn a_shared_heap_declaring_a_different_id_length_is_rejected(
    #[case] streaming: bool,
    #[case] declared: u16,
) {
    assert_eq!(
        shared_message(streaming, declared),
        Err(FormatError::InvalidFractalHeapIdLength {
            expected: usize::from(declared),
            actual: FHEAP_ID_LEN,
        })
    );
}

#[rstest]
#[case::buffered(false)]
#[case::source(true)]
fn a_shared_heap_with_eight_byte_ids_resolves_a_tiny_message(#[case] streaming: bool) {
    assert_eq!(shared_message(streaming, 8).unwrap(), b"a");
}

#[test]
fn an_index_with_no_address_holds_no_records() {
    let index = SohmIndexHeader {
        message_type_flags: 1 << 3,
        min_message_size: 250,
        list_max: 50,
        btree_min: 40,
        message_count: 2,
        kind: SohmIndexKind::List,
        index_address: None,
        heap_address: Some(StoredAddress::new(0x5678)),
    };
    let view = stored_view(&[], 0, FORMAT_WIDTHS);
    assert!(
        read::read_index_records_from_source(&view, &index, FORMAT_WIDTHS)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_list_index_is_read_at_the_address_its_header_names() {
    let mut image = vec![0u8; 64];
    image.extend_from_slice(&sohm::list(&[sohm::heap_record(
        0xDEAD_BEEF,
        3,
        [7, 0, 0, 0, 0, 0, 0, 0],
        Widths::EIGHT,
    )]));
    let index = SohmIndexHeader {
        message_type_flags: 1 << 3,
        min_message_size: 250,
        list_max: 50,
        btree_min: 40,
        message_count: 1,
        kind: SohmIndexKind::List,
        index_address: Some(StoredAddress::new(64)),
        heap_address: Some(StoredAddress::new(0x5678)),
    };

    let view = stored_view(&image, 0, FORMAT_WIDTHS);
    let records = read::read_index_records_from_source(&view, &index, FORMAT_WIDTHS).unwrap();
    assert_eq!(
        records[0].location,
        SohmLocation::Heap {
            reference_count: 3,
            heap_id: [7, 0, 0, 0, 0, 0, 0, 0],
        }
    );
}

#[test]
fn a_message_type_no_index_covers_is_named_in_the_error() {
    let table = SohmTable {
        indexes: vec![SohmIndexHeader {
            message_type_flags: 1 << 3,
            min_message_size: 250,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            kind: SohmIndexKind::List,
            index_address: Some(StoredAddress::new(0x1234)),
            heap_address: Some(StoredAddress::new(0x5678)),
        }],
    };
    assert_eq!(
        read::index_for_read(&table, MessageType::FILL_VALUE).unwrap_err(),
        FormatError::SohmIndexMissing(MessageType::FILL_VALUE.to_u16())
    );
}

#[test]
fn an_index_without_a_heap_cannot_answer_a_lookup() {
    let table = SohmTable {
        indexes: vec![SohmIndexHeader {
            message_type_flags: 1 << 3,
            min_message_size: 250,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            kind: SohmIndexKind::List,
            index_address: Some(StoredAddress::new(0x1234)),
            heap_address: None,
        }],
    };
    assert_eq!(
        read::index_for_read(&table, MessageType::DATATYPE).unwrap_err(),
        FormatError::SohmIndexMissing(MessageType::DATATYPE.to_u16())
    );
}

fn shared_message(streaming: bool, declared: u16) -> Result<Vec<u8>, FormatError> {
    let mut header = FractalHeapHeader::parse_at(
        &fractal_heap::Header::new(256).build(Widths::EIGHT),
        0,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    header.heap_id_length = declared;
    let image = header
        .serialize(OffsetWidth::Eight, LengthWidth::Eight)
        .unwrap();
    let table = SohmTable {
        indexes: vec![SohmIndexHeader {
            message_type_flags: 1 << MessageType::DATATYPE.to_u16(),
            min_message_size: 0,
            list_max: 0,
            btree_min: 0,
            message_count: 0,
            kind: SohmIndexKind::List,
            index_address: None,
            heap_address: Some(StoredAddress::new(0)),
        }],
    };
    let id = [TINY_ID_FIRST_BYTE, b'a', 0, 0, 0, 0, 0, 0];
    if streaming {
        let view = stored_view(&image, 0, FORMAT_WIDTHS);
        read::read_heap_message_from_source(
            &view,
            AccessMode::ReadOnly,
            &table,
            MessageType::DATATYPE,
            &id,
            FORMAT_WIDTHS,
        )
    } else {
        read::read_heap_message(
            zero_base_bytes(&image),
            AccessMode::ReadOnly,
            &table,
            MessageType::DATATYPE,
            &id,
            FORMAT_WIDTHS,
        )
    }
}

fn stored_view(image: &[u8], base: u64, widths: FormatWidths) -> StoredView<&[u8]> {
    PhysicalView::with_format(
        image,
        ImageFormat::new(
            widths,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        ),
    )
    .stored()
}

fn zero_base_bytes(image: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(image, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

// A version 0 tiny ID has type 2 in bits 4 and 5 ("Fractal Heap", specification 4.0).
const TINY_ID_FIRST_BYTE: u8 = 0x20;

use alloc::vec;
use alloc::vec::Vec;

use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::widths::Widths;

use super::*;
use crate::btree::v2::BTREE_V2_LINK_NAME;
use crate::codec::{DecodeFrame, DecodePrefix};
use crate::error::FormatError;
use crate::fractal_heap::FractalHeapHeader;
use crate::fractal_heap::FractalHeapIdKind;
use crate::fractal_heap::FractalHeapIdLayout;
use crate::message_flags::MessageFlags;
use crate::shared_message::FHEAP_ID_LEN;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

// "Fractal Heap" of the format specification, version 4.0, defines tiny heap ID type 2
// in bits 4 and 5. Zero length bits encode a one-byte object.
const TINY_ID_TAG: u8 = 0x20;

fn attribute_id_layout() -> FractalHeapIdLayout {
    let mut header = FractalHeapHeader::decode_frame(
        &test_util::fractal_heap::Header::new(256).build(Widths::EIGHT),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    header.heap_id_length = 8;
    FractalHeapIdLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight)
}

#[rstest]
#[case::name(BTREE_V2_ATTRIBUTE_NAME)]
#[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER)]
fn dense_attribute_targets_keep_shared_ids_out_of_the_private_parser(#[case] tree_type: u8) {
    let id = [0xFF; FHEAP_ID_LEN];
    let mut bytes = btree_v2::attribute_name_record(&id, MessageFlags::SHARED.get(), 42, 9);
    if tree_type == BTREE_V2_ATTRIBUTE_CREATION_ORDER {
        bytes.truncate(13);
    }
    let record = DenseAttributeRecord::parse(&bytes, tree_type, 8).unwrap();
    assert_eq!(record.flags(), MessageFlags::SHARED);
    assert_eq!(record.creation_order(), 42);
    let DenseAttributeTarget::Shared(target) = record.target(&attribute_id_layout()).unwrap()
    else {
        panic!("expected a shared target")
    };
    assert_eq!(target.bytes(), &id);
}

#[rstest]
#[case::name(BTREE_V2_ATTRIBUTE_NAME)]
#[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER)]
fn dense_attribute_private_targets_contain_parsed_ids(#[case] tree_type: u8) {
    let id = [TINY_ID_TAG, b'a', 0, 0, 0, 0, 0, 0];
    let mut bytes = btree_v2::attribute_name_record(&id, 0, 42, 9);
    if tree_type == BTREE_V2_ATTRIBUTE_CREATION_ORDER {
        bytes.truncate(13);
    }
    let record = DenseAttributeRecord::parse(&bytes, tree_type, 8).unwrap();
    let DenseAttributeTarget::Private(target) = record.target(&attribute_id_layout()).unwrap()
    else {
        panic!("expected a private target")
    };
    assert_eq!(target.id().kind(), FractalHeapIdKind::Tiny { bytes: b"a" });
}

#[rstest]
#[case::short_id(BTREE_V2_ATTRIBUTE_NAME, 7, 17)]
#[case::missing_flags(BTREE_V2_ATTRIBUTE_NAME, 8, 17)]
#[case::short_creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER, 12, 13)]
#[case::short_name_hash(BTREE_V2_ATTRIBUTE_NAME, 16, 17)]
fn dense_attribute_record_fields_must_be_complete(
    #[case] tree_type: u8,
    #[case] len: usize,
    #[case] required: usize,
) {
    let bytes = vec![0; len];
    assert_eq!(
        DenseAttributeRecord::parse(&bytes, tree_type, 8).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: required,
            available: len
        }
    );
}

#[rstest]
#[case::short(7)]
#[case::long(9)]
fn dense_shared_targets_require_eight_byte_ids(#[case] len: u16) {
    let bytes = btree_v2::attribute_name_record(
        &vec![0; usize::from(len)],
        MessageFlags::SHARED.get(),
        0,
        0,
    );
    let record = DenseAttributeRecord::parse(&bytes, BTREE_V2_ATTRIBUTE_NAME, len).unwrap();
    assert_eq!(
        record.target(&attribute_id_layout()).unwrap_err(),
        FormatError::InvalidFractalHeapIdLength {
            expected: FHEAP_ID_LEN,
            actual: usize::from(len)
        }
    );
}

#[test]
fn dense_private_targets_reject_an_unknown_heap_id_type() {
    let bytes = btree_v2::attribute_name_record(&[0x30, 0, 0, 0, 0, 0, 0, 0], 0, 0, 0);
    let record = DenseAttributeRecord::parse(&bytes, BTREE_V2_ATTRIBUTE_NAME, 8).unwrap();
    assert_eq!(
        record.target(&attribute_id_layout()).unwrap_err(),
        FormatError::InvalidHeapIdType(3)
    );
}

#[test]
fn dense_attribute_records_reject_other_tree_types() {
    assert_eq!(
        DenseAttributeRecord::parse(&[0; 17], BTREE_V2_LINK_NAME, 8).unwrap_err(),
        FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_NAME)
    );
}

#[test]
fn dense_private_targets_reject_ids_of_a_different_length_from_the_heap() {
    let bytes = btree_v2::attribute_name_record(&[0; 7], 0, 0, 0);
    let record = DenseAttributeRecord::parse(&bytes, BTREE_V2_ATTRIBUTE_NAME, 7).unwrap();
    assert_eq!(
        record.target(&attribute_id_layout()).unwrap_err(),
        FormatError::InvalidFractalHeapIdLength {
            expected: 8,
            actual: 7
        }
    );
}

#[test]
fn an_attribute_name_record_holds_its_heap_id_flags_creation_order_and_hash() {
    let mut data = Vec::new();
    AttributeRecord {
        heap_id: &[1, 2, 3, 4, 5, 6, 7, 8],
        flags: MessageFlags::CONSTANT,
        creation_order: 0x0A0B,
    }
    .encode_name_record(&mut data, 0x1122_3344)
    .unwrap();

    assert_eq!(
        data,
        [
            1, 2, 3, 4, 5, 6, 7, 8, 0x01, 0x0B, 0x0A, 0, 0, 0x44, 0x33, 0x22, 0x11
        ]
    );
    assert_eq!(
        data.len(),
        usize::from(AttributeRecord::name_record_size(8))
    );
    let context = DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_NAME, 8).unwrap();
    let record = DenseAttributeRecord::decode_frame(&data, context).unwrap();
    assert_eq!(record.flags(), MessageFlags::CONSTANT);
    assert_eq!(record.creation_order(), 0x0A0B);
    assert_eq!(record.name_hash(), Some(0x1122_3344));
    assert_eq!(record.heap_id, &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn an_attribute_creation_order_record_omits_the_hash() {
    let mut data = Vec::new();
    AttributeRecord {
        heap_id: &[9; 8],
        flags: MessageFlags::NONE,
        creation_order: 7,
    }
    .encode_creation_order_record(&mut data)
    .unwrap();

    assert_eq!(data, [9, 9, 9, 9, 9, 9, 9, 9, 0, 7, 0, 0, 0]);
    assert_eq!(
        data.len(),
        usize::from(AttributeRecord::creation_order_record_size(8))
    );
    let context = DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_CREATION_ORDER, 8).unwrap();
    let record = DenseAttributeRecord::decode_frame(&data, context).unwrap();
    assert_eq!(record.flags(), MessageFlags::NONE);
    assert_eq!(record.creation_order(), 7);
    assert_eq!(record.name_hash(), None);
    assert_eq!(record.heap_id, &[9; 8]);
}

#[rstest]
#[case::unknown_client(0xFF, 8, FormatError::InvalidBTreeNodeType(0xFF))]
#[case::link_client(
    BTREE_V2_LINK_NAME,
    8,
    FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_NAME)
)]
#[case::zero_heap_id_name(BTREE_V2_ATTRIBUTE_NAME, 0, FormatError::InvalidBTreeV2Signature)]
#[case::zero_heap_id_creation_order(
    BTREE_V2_ATTRIBUTE_CREATION_ORDER,
    0,
    FormatError::InvalidBTreeV2Signature
)]
#[case::unrepresentable_name_record(
    BTREE_V2_ATTRIBUTE_NAME,
    u16::MAX,
    FormatError::InvalidBTreeV2Signature
)]
#[case::unrepresentable_creation_order_record(
    BTREE_V2_ATTRIBUTE_CREATION_ORDER,
    u16::MAX,
    FormatError::InvalidBTreeV2Signature
)]
fn dense_attribute_record_context_rejects_invalid_types_and_heap_id_lengths(
    #[case] tree_type: u8,
    #[case] heap_id_length: u16,
    #[case] expected: FormatError,
) {
    assert_eq!(
        DenseAttributeRecordContext::new(tree_type, heap_id_length).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::name(BTREE_V2_ATTRIBUTE_NAME, 9)]
#[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER, 5)]
fn dense_attribute_record_context_accepts_the_largest_representable_record(
    #[case] tree_type: u8,
    #[case] fixed_len: u16,
) {
    let max_heap_id_length = u16::MAX - fixed_len;
    let context = DenseAttributeRecordContext::new(tree_type, max_heap_id_length).unwrap();
    assert_eq!(context.tree_type(), tree_type);
    assert_eq!(context.heap_id_length(), max_heap_id_length);
    assert_eq!(context.record_size(), usize::from(u16::MAX));
    assert_eq!(
        DenseAttributeRecordContext::new(tree_type, max_heap_id_length + 1).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
}

#[rstest]
#[case::name(BTREE_V2_ATTRIBUTE_NAME, 17)]
#[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER, 13)]
fn dense_attribute_record_codecs_enforce_consumed_length_trailing_bytes_and_truncation(
    #[case] tree_type: u8,
    #[case] expected_len: usize,
) {
    let context = DenseAttributeRecordContext::new(tree_type, 8).unwrap();
    assert_eq!(context.record_size(), expected_len);

    let id = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let mut bytes = btree_v2::attribute_name_record(&id, MessageFlags::SHARED.get(), 42, 0x9988);
    if tree_type == BTREE_V2_ATTRIBUTE_CREATION_ORDER {
        bytes.truncate(expected_len);
    }

    let exact_prefix = DenseAttributeRecord::decode_prefix(&bytes, context).unwrap();
    assert_eq!(exact_prefix.consumed(), expected_len);
    let expected = exact_prefix.into_value();
    assert_eq!(expected.flags(), MessageFlags::SHARED);
    assert_eq!(expected.creation_order(), 42);
    assert_eq!(
        DenseAttributeRecord::decode_frame(&bytes, context).unwrap(),
        expected
    );

    let mut with_trailing = bytes.clone();
    with_trailing.extend_from_slice(&[0xA5, 0x5A, 0xCC]);
    let trailing_prefix = DenseAttributeRecord::decode_prefix(&with_trailing, context).unwrap();
    assert_eq!(trailing_prefix.consumed(), expected_len);
    assert_eq!(trailing_prefix.into_value(), expected);
    assert_eq!(
        DenseAttributeRecord::decode_frame(&with_trailing, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected_len,
            frame_len: with_trailing.len(),
        }
    );

    let truncated = &bytes[..expected_len - 1];
    let expected_eof = FormatError::UnexpectedEof {
        expected: expected_len,
        available: truncated.len(),
    };
    assert_eq!(
        DenseAttributeRecord::decode_prefix(truncated, context).unwrap_err(),
        expected_eof
    );
    assert_eq!(
        DenseAttributeRecord::decode_frame(truncated, context).unwrap_err(),
        expected_eof
    );
}

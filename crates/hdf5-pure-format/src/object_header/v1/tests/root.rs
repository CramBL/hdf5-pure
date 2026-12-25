use rstest::rstest;

use super::*;
use crate::address::RelativeAddress;
use crate::codec::DecodeFrame as _;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::chunk::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use crate::object_header::v1::header_message::{
    HeaderMessageV1, OBJECT_HEADER_V1_MESSAGE_BODY_MAX, ObjectHeaderV1ContinuationMessage,
};
use crate::object_header::v1::padding::MAX_NIL_RECORD_LEN;
use crate::object_header::v2::ObjectHeaderContinuation;
use crate::width::FormatWidths;

fn sample_record(tag: u8, payload_len: usize) -> Vec<u8> {
    HeaderMessageV1::raw(
        MessageFlags::NONE,
        MessageType::DATATYPE,
        &vec![tag; payload_len],
    )
    .unwrap()
    .to_bytes()
    .unwrap()
}

#[rstest]
#[case::exact_fit(0, &[])]
#[case::minimum_nil(8, &[0])]
#[case::sixteen_byte_nil(16, &[8])]
#[case::twenty_four_byte_nil(24, &[16])]
#[case::single_max_nil(MAX_NIL_RECORD_LEN, &[OBJECT_HEADER_V1_MESSAGE_BODY_MAX])]
#[case::two_nils_with_zero_body_tail(MAX_NIL_RECORD_LEN + 8, &[OBJECT_HEADER_V1_MESSAGE_BODY_MAX, 0])]
#[case::two_nils_with_aligned_tail(MAX_NIL_RECORD_LEN + 24, &[OBJECT_HEADER_V1_MESSAGE_BODY_MAX, 16])]
#[case::two_full_nils(MAX_NIL_RECORD_LEN * 2, &[OBJECT_HEADER_V1_MESSAGE_BODY_MAX, OBJECT_HEADER_V1_MESSAGE_BODY_MAX])]
fn root_block_emits_aligned_nil_padding_and_round_trips(
    #[case] slack: usize,
    #[case] expected_nil_bodies: &[usize],
) {
    let record = sample_record(0x33, 8);
    let chunk_len = (OBJECT_HEADER_V1_PREFIX_LEN + record.len() + slack).to_u64();

    let block = ObjectHeaderV1RootBlock::new(3, chunk_len, &record).unwrap();
    assert_eq!(block.reference_count(), 3);
    assert_eq!(
        block.header_size(),
        u32::try_from(record.len() + slack).unwrap()
    );
    assert_eq!(
        usize::from(block.message_count()),
        1 + expected_nil_bodies.len()
    );

    let bytes = block.to_bytes().unwrap();
    let parsed = ObjectHeaderV1RootChunk::decode_frame(&bytes, ()).unwrap();
    assert_eq!(parsed.prefix().reference_count(), 3);
    assert_eq!(parsed.prefix().message_count(), block.message_count());
    assert_eq!(parsed.prefix().header_size(), block.header_size());
    assert_eq!(parsed.frame().chunk_len(), bytes.len());

    let records = parsed
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(records.len(), 1 + expected_nil_bodies.len());
    assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
    assert_eq!(records[0].body(), &[0x33; 8]);
    for (record, &expected_body_len) in records[1..].iter().zip(expected_nil_bodies) {
        assert_eq!(record.msg_type(), MessageType::NIL);
        assert_eq!(record.flags(), MessageFlags::NONE);
        assert_eq!(record.body().len(), expected_body_len);
        assert!(record.body().iter().all(|&byte| byte == 0));
    }
}

#[test]
fn root_block_option_a_rewrite_updates_messages_and_message_count_at_same_length() {
    let first = sample_record(0x11, 8);
    let second = sample_record(0x22, 8);
    let chunk_len = (OBJECT_HEADER_V1_PREFIX_LEN + first.len() + second.len() + 16).to_u64();

    let initial = ObjectHeaderV1RootBlock::new(1, chunk_len, &first)
        .unwrap()
        .to_bytes()
        .unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(&initial, ()).unwrap();
    assert_eq!(previous.prefix().message_count(), 2);

    let mut updated_records = first;
    updated_records.extend_from_slice(&second);
    let rewritten = ObjectHeaderV1RootBlock::new(1, chunk_len, &updated_records).unwrap();
    assert_eq!(rewritten.message_count(), 3);

    let mut buffer = vec![0u8; rewritten.encoded_len()];
    let diff = rewritten.encode_switch_into(previous, &mut buffer).unwrap();
    assert_eq!(diff.start, 2);
    let physical =
        ObjectHeaderV1RootBlock::switch_physical_range(PhysicalAddress::new(512), diff.clone())
            .unwrap();
    assert_eq!(
        physical,
        FileRange::new(
            PhysicalAddress::new(512 + diff.start.to_u64()),
            diff.len().to_u64(),
        )
        .unwrap()
    );
    assert!(physical.within_single_physical_sector());
    assert_eq!(
        ObjectHeaderV1RootBlock::switch_physical_range(
            PhysicalAddress::new(u64::MAX - 1),
            diff.clone()
        )
        .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 1,
            length: diff.start.to_u64(),
        }
    );

    let mut patched = initial;
    patched[diff.clone()].copy_from_slice(&buffer[diff]);
    let parsed = ObjectHeaderV1RootChunk::decode_frame(&patched, ()).unwrap();
    assert_eq!(parsed.prefix().message_count(), 3);
    assert_eq!(parsed.prefix().reference_count(), 1);
    let types = parsed
        .frame()
        .records()
        .map(|record| record.unwrap().msg_type())
        .collect::<Vec<_>>();
    assert_eq!(
        types,
        [
            MessageType::DATATYPE,
            MessageType::DATATYPE,
            MessageType::NIL
        ]
    );
}

#[test]
fn root_block_strips_input_nils_and_supports_empty_minimum_header() {
    let empty = ObjectHeaderV1RootBlock::with_minimum_len(1, &[]).unwrap();
    assert_eq!(empty.encoded_len(), OBJECT_HEADER_V1_PREFIX_LEN);
    assert_eq!(empty.message_count(), 0);
    assert_eq!(empty.header_size(), 0);
    let empty_bytes = empty.to_bytes().unwrap();
    let parsed = ObjectHeaderV1RootChunk::decode_frame(&empty_bytes, ()).unwrap();
    assert_eq!(parsed.frame().records().count(), 0);

    let mut with_nil = vec![0u8; OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN];
    let record = sample_record(0x44, 8);
    with_nil.extend_from_slice(&record);
    let stripped = ObjectHeaderV1RootBlock::with_minimum_len(2, &with_nil).unwrap();
    assert_eq!(
        stripped.encoded_len(),
        OBJECT_HEADER_V1_PREFIX_LEN + record.len()
    );
    assert_eq!(stripped.message_count(), 1);
}

#[rstest]
#[case::zero(0)]
#[case::shorter_than_prefix(15)]
#[case::unaligned_one(17)]
#[case::unaligned_four(20)]
#[case::unaligned_seven(23)]
#[case::shorter_than_records(24)]
#[case::exceeds_u32_header_size(u64::from(u32::MAX) + 17)]
fn root_block_rejects_invalid_chunk_length(#[case] chunk_len: u64) {
    let record = sample_record(0x55, 8);
    assert_eq!(
        ObjectHeaderV1RootBlock::new(1, chunk_len, &record).unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        }
    );
}

#[test]
fn root_block_rejects_unaligned_message_body_and_embedded_continuation() {
    let mut unaligned = sample_record(0x55, 8);
    unaligned[2..4].copy_from_slice(&5u16.to_le_bytes());
    assert_eq!(
        ObjectHeaderV1RootBlock::with_minimum_len(1, &unaligned).unwrap_err(),
        FormatError::InvalidObjectHeaderMessageSize(5)
    );

    let widths = FormatWidths::EIGHT;
    let cont = ObjectHeaderV1ContinuationMessage::new(
        widths,
        ObjectHeaderContinuation::new(RelativeAddress::new(0x200), 16, widths).unwrap(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    assert_eq!(
        ObjectHeaderV1RootBlock::with_minimum_len(1, &cont).unwrap_err(),
        FormatError::Internal(
            "an object-header allocation requires flattened message records".into()
        )
    );
}

#[test]
fn root_block_rejects_message_count_above_u16_max() {
    let one = HeaderMessageV1::raw(MessageFlags::NONE, MessageType::DATATYPE, &[])
        .unwrap()
        .to_bytes()
        .unwrap();
    let count = usize::from(u16::MAX) + 1;
    let mut records = Vec::with_capacity(one.len() * count);
    for _ in 0..count {
        records.extend_from_slice(&one);
    }
    assert_eq!(
        ObjectHeaderV1RootBlock::with_minimum_len(1, &records).unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: count.to_u64(),
            target: "the version 1 object header message count",
        }
    );
}

use rstest::rstest;

use super::*;
use crate::address::RelativeAddress;
use crate::codec::DecodeFrame as _;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::chunk::ObjectHeaderV1ChunkFrame;
use crate::object_header::v1::header_message::{
    HeaderMessageV1, OBJECT_HEADER_V1_MESSAGE_BODY_MAX,
};
use crate::object_header::v1::padding::MAX_NIL_RECORD_LEN;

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
#[case::widths_2_2(2, 2)]
#[case::widths_2_4(2, 4)]
#[case::widths_2_8(2, 8)]
#[case::widths_4_2(4, 2)]
#[case::widths_4_4(4, 4)]
#[case::widths_4_8(4, 8)]
#[case::widths_8_2(8, 2)]
#[case::widths_8_4(8, 4)]
#[case::widths_8_8(8, 8)]
fn continuation_chunk_with_chained_continuation_round_trips_across_all_widths(
    #[case] offset_width: u8,
    #[case] length_width: u8,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let record = sample_record(0x77, 8);
    let next = ObjectHeaderContinuation::new(RelativeAddress::new(0x0200), 32, widths).unwrap();
    let chunk_len =
        (record.len() + 8 + ObjectHeaderV1ContinuationMessage::record_len(widths)).to_u64();

    let chunk =
        ObjectHeaderV1ContinuationChunk::with_continuation(widths, chunk_len, &record, next)
            .unwrap();
    assert_eq!(chunk.widths(), widths);
    assert_eq!(chunk.continuation(), Some(next));
    assert_eq!(chunk.message_count().get(), 3);

    let bytes = chunk.to_bytes().unwrap();
    let frame = ObjectHeaderV1ChunkFrame::decode_frame(&bytes, ()).unwrap();
    assert_eq!(frame.records_start(), 0);
    assert_eq!(frame.chunk_len(), bytes.len());
    let records = frame.records().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
    assert_eq!(records[0].body(), &[0x77; 8]);
    assert_eq!(records[1].msg_type(), MessageType::NIL);
    assert_eq!(records[1].body(), &[]);
    assert_eq!(
        records[2].msg_type(),
        MessageType::OBJECT_HEADER_CONTINUATION
    );
    let decoded = ObjectHeaderContinuation::decode(records[2].body_with_origin(), widths).unwrap();
    assert_eq!(decoded.value(), &next);
}

#[test]
fn empty_continuation_chunk_emits_single_eight_byte_nil_record() {
    let chunk = ObjectHeaderV1ContinuationChunk::new(FormatWidths::EIGHT, &[]).unwrap();
    assert_eq!(chunk.encoded_len(), OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN);
    assert_eq!(chunk.message_count().get(), 1);
    assert_eq!(chunk.to_bytes().unwrap(), [0u8; 8]);
}

#[rstest]
#[case::exact(0, 1)]
#[case::min_nil(8, 2)]
#[case::sixteen_nil(16, 2)]
#[case::max_single_nil(MAX_NIL_RECORD_LEN, 2)]
#[case::two_nils(MAX_NIL_RECORD_LEN + 8, 3)]
fn continuation_chunk_accounts_for_nil_padding_in_message_count(
    #[case] slack: usize,
    #[case] expected_count: u16,
) {
    let record = sample_record(0x12, 8);
    let chunk_len = (record.len() + slack).to_u64();
    let chunk =
        ObjectHeaderV1ContinuationChunk::with_length(FormatWidths::EIGHT, chunk_len, &record)
            .unwrap();
    assert_eq!(chunk.message_count().get(), expected_count);

    let bytes = chunk.to_bytes().unwrap();
    let frame = ObjectHeaderV1ChunkFrame::decode_frame(&bytes, ()).unwrap();
    let records = frame.records().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(records.len(), usize::from(expected_count));
    if slack > MAX_NIL_RECORD_LEN {
        assert_eq!(records[1].body().len(), OBJECT_HEADER_V1_MESSAGE_BODY_MAX);
        assert_eq!(records[2].body().len(), slack - MAX_NIL_RECORD_LEN - 8);
    }
}

#[rstest]
#[case::zero(0)]
#[case::four(4)]
#[case::seven(7)]
#[case::twelve(12)]
#[case::too_short_for_record(8)]
fn continuation_chunk_rejects_zero_unaligned_or_too_short_length(#[case] chunk_len: u64) {
    let record = sample_record(0x12, 8);
    assert_eq!(
        ObjectHeaderV1ContinuationChunk::with_length(FormatWidths::EIGHT, chunk_len, &record)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 1,
            length: chunk_len,
        }
    );
}

#[test]
fn continuation_chunk_rejects_length_overflowing_length_width_and_bad_chained_next() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuationChunk::with_length(widths, 0x1_0000, &[]).unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        }
    );

    let bad_next =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x100), 12, FormatWidths::EIGHT)
            .unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuationChunk::with_continuation(FormatWidths::EIGHT, 32, &[], bad_next)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 2,
            length: 12,
        }
    );
}

#[test]
fn continuation_chunk_rejects_message_count_above_u16_max() {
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
        ObjectHeaderV1ContinuationChunk::new(FormatWidths::EIGHT, &records).unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: count.to_u64(),
            target: "the version 1 object header message count",
        }
    );
}

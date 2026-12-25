use rstest::rstest;

use super::*;
use crate::address::RelativeAddress;
use crate::codec::DecodeFrame as _;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::header_message::HeaderMessageV1;
use crate::object_header::v1::root::ObjectHeaderV1RootBlock;

fn sample_record(msg_type: MessageType, tag: u8, payload_len: usize) -> Vec<u8> {
    HeaderMessageV1::raw(MessageFlags::NONE, msg_type, &vec![tag; payload_len])
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn nz(value: u16) -> NonZeroU16 {
    NonZeroU16::new(value).unwrap()
}

#[rstest]
#[case::widths_2_2_empty(2, 2, 0, 32)]
#[case::widths_2_4_empty(2, 4, 0, 32)]
#[case::widths_2_8_empty(2, 8, 0, 40)]
#[case::widths_4_2_empty(4, 2, 0, 32)]
#[case::widths_4_4_empty(4, 4, 0, 32)]
#[case::widths_4_8_empty(4, 8, 0, 40)]
#[case::widths_8_2_empty(8, 2, 0, 40)]
#[case::widths_8_4_empty(8, 4, 0, 40)]
#[case::widths_8_8_empty(8, 8, 0, 40)]
#[case::widths_8_8_with_dataspace(8, 8, 32, 72)]
fn minimum_continued_chunk_zero_len_accounts_for_widths_and_retained_records(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] retained_len: usize,
    #[case] expected: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, retained_len).unwrap(),
        expected
    );
}

#[rstest]
#[case::one(1)]
#[case::four(4)]
#[case::seven(7)]
fn minimum_continued_chunk_zero_len_rejects_unaligned_retained_length(#[case] retained_len: usize) {
    let widths = FormatWidths::EIGHT;
    assert_eq!(
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, retained_len).unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: (OBJECT_HEADER_V1_PREFIX_LEN
                + retained_len
                + ObjectHeaderV1ContinuationMessage::record_len(widths))
            .to_u64(),
        }
    );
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
fn continued_chunk_zero_encodes_retained_nil_and_continuation_across_all_widths(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[values(0, 8, 24)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let dataspace = sample_record(MessageType::DATASPACE, 0x2A, 16);
    let cont = ObjectHeaderContinuation::new(RelativeAddress::new(0x0400), 64, widths).unwrap();
    let chunk_len = (ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, dataspace.len())
        .unwrap()
        + slack)
        .to_u64();

    let chunk_zero =
        ObjectHeaderV1ContinuedChunkZero::new(2, widths, chunk_len, &dataspace, cont, nz(5))
            .unwrap();
    let expected_nil_count = u16::from(slack > 0);
    assert_eq!(chunk_zero.chunk_message_count(), 2 + expected_nil_count);
    assert_eq!(chunk_zero.message_count(), 7 + expected_nil_count);
    assert_eq!(chunk_zero.reference_count(), 2);
    assert_eq!(
        chunk_zero.retained_records_range(),
        OBJECT_HEADER_V1_PREFIX_LEN..OBJECT_HEADER_V1_PREFIX_LEN + dataspace.len()
    );
    assert_eq!(
        chunk_zero.continuation_switch_range(),
        chunk_zero.continuation_body_range()
    );

    let bytes = chunk_zero.to_bytes().unwrap();
    let parsed = ObjectHeaderV1RootChunk::decode_frame(&bytes, ()).unwrap();
    assert_eq!(parsed.prefix().message_count(), chunk_zero.message_count());
    assert_eq!(parsed.prefix().reference_count(), 2);
    assert_eq!(parsed.prefix().header_size(), chunk_zero.header_size());

    let records = parsed
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(records.len(), usize::from(chunk_zero.chunk_message_count()));
    assert_eq!(records[0].msg_type(), MessageType::DATASPACE);
    assert_eq!(records[0].body(), &[0x2A; 16]);
    let cont_record = records.last().unwrap();
    assert_eq!(
        cont_record.msg_type(),
        MessageType::OBJECT_HEADER_CONTINUATION
    );
    let decoded_cont =
        ObjectHeaderContinuation::decode(cont_record.body_with_origin(), widths).unwrap();
    assert_eq!(decoded_cont.value(), &cont);
    assert_eq!(
        &bytes[chunk_zero.continuation_body_range()],
        &cont_record.body()[..ObjectHeaderContinuation::body_len(widths)]
    );
}

#[test]
fn continued_chunk_zero_continuation_only_switch_diffs_only_continuation_body() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let chunk_len =
        (ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0).unwrap() + 16).to_u64();
    let first_cont =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x0100), 48, widths).unwrap();
    let initial =
        ObjectHeaderV1ContinuedChunkZero::new(1, widths, chunk_len, &[], first_cont, nz(4))
            .unwrap()
            .to_bytes()
            .unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(&initial, ()).unwrap();

    let second_cont =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x0280), 64, widths).unwrap();
    let updated =
        ObjectHeaderV1ContinuedChunkZero::new(1, widths, chunk_len, &[], second_cont, nz(4))
            .unwrap();

    let mut encoded = vec![0u8; updated.encoded_len()];
    let switch = updated.encode_switch_into(previous, &mut encoded).unwrap();
    let body_range = updated.continuation_body_range();
    assert!(switch.start >= body_range.start);
    assert!(switch.end <= body_range.end);
    assert!(!switch.is_empty());

    let mut patched = initial;
    patched[switch.clone()].copy_from_slice(&encoded[switch]);
    assert_eq!(patched, encoded);

    let same_cont_switch = updated
        .encode_switch_into(
            ObjectHeaderV1RootChunk::decode_frame(&patched, ()).unwrap(),
            &mut encoded,
        )
        .unwrap();
    assert!(same_cont_switch.is_empty());
}

#[test]
fn continued_chunk_zero_switch_with_changed_message_count_spans_prefix_through_continuation() {
    let widths = FormatWidths::EIGHT;
    let dataspace = sample_record(MessageType::DATASPACE, 0x11, 16);
    let chunk_len = (ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, dataspace.len())
        .unwrap()
        + 16)
        .to_u64();
    let first_cont =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x0400), 64, widths).unwrap();
    let initial =
        ObjectHeaderV1ContinuedChunkZero::new(1, widths, chunk_len, &dataspace, first_cont, nz(4))
            .unwrap()
            .to_bytes()
            .unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(&initial, ()).unwrap();

    let second_cont =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x0800), 96, widths).unwrap();
    let updated =
        ObjectHeaderV1ContinuedChunkZero::new(1, widths, chunk_len, &dataspace, second_cont, nz(5))
            .unwrap();

    let mut encoded = vec![0u8; updated.encoded_len()];
    let switch = updated.encode_switch_into(previous, &mut encoded).unwrap();
    assert_eq!(switch.start, 2);
    assert!(switch.end <= updated.continuation_body_range().end);
    assert!(switch.end > updated.continuation_body_range().start);

    let physical = ObjectHeaderV1ContinuedChunkZero::switch_physical_range(
        PhysicalAddress::new(512),
        switch.clone(),
    )
    .unwrap();
    assert!(physical.within_single_physical_sector());

    let mut patched = initial;
    patched[switch.clone()].copy_from_slice(&encoded[switch]);
    assert_eq!(patched, encoded);
}

#[test]
fn continued_chunk_zero_first_split_from_regular_root_block_retains_dataspace_and_can_shrink() {
    let widths = FormatWidths::EIGHT;
    let dataspace = sample_record(MessageType::DATASPACE, 0x05, 16);
    let datatype = sample_record(MessageType::DATATYPE, 0x06, 24);
    let layout = sample_record(MessageType::DATA_LAYOUT, 0x07, 24);
    let mut regular_records = dataspace.clone();
    regular_records.extend_from_slice(&datatype);
    regular_records.extend_from_slice(&layout);

    let initial = ObjectHeaderV1RootBlock::with_minimum_len(1, &regular_records)
        .unwrap()
        .to_bytes()
        .unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(&initial, ()).unwrap();

    let continuation =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1000), 80, widths).unwrap();
    let chunk_zero = ObjectHeaderV1ContinuedChunkZero::with_minimum_len(
        1,
        widths,
        &dataspace,
        continuation,
        nz(3),
    )
    .unwrap();
    assert!(chunk_zero.encoded_len() < previous.frame().chunk_len());

    let mut encoded = vec![0u8; chunk_zero.encoded_len()];
    let switch = chunk_zero
        .encode_switch_into(previous, &mut encoded)
        .unwrap();
    let mut patched = initial[..chunk_zero.encoded_len()].to_vec();
    patched[switch.clone()].copy_from_slice(&encoded[switch]);
    assert_eq!(patched, encoded);

    let parsed = ObjectHeaderV1RootChunk::decode_frame(&patched, ()).unwrap();
    assert_eq!(parsed.prefix().message_count(), 5);
    let records = parsed
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].msg_type(), MessageType::DATASPACE);
    assert_eq!(
        records[1].msg_type(),
        MessageType::OBJECT_HEADER_CONTINUATION
    );
}

#[test]
fn continued_chunk_zero_encode_switch_rejects_growing_past_previous_chunk_or_short_output() {
    let widths = FormatWidths::EIGHT;
    let cont = ObjectHeaderContinuation::new(RelativeAddress::new(0x1000), 32, widths).unwrap();
    let small = ObjectHeaderV1ContinuedChunkZero::with_minimum_len(1, widths, &[], cont, nz(2))
        .unwrap()
        .to_bytes()
        .unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(&small, ()).unwrap();

    let larger = ObjectHeaderV1ContinuedChunkZero::new(
        1,
        widths,
        (small.len() + 8).to_u64(),
        &[],
        cont,
        nz(2),
    )
    .unwrap();
    let mut big_buf = vec![0u8; larger.encoded_len()];
    assert_eq!(
        larger
            .encode_switch_into(previous, &mut big_buf)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: larger.encoded_len().to_u64(),
        }
    );

    let same =
        ObjectHeaderV1ContinuedChunkZero::with_minimum_len(1, widths, &[], cont, nz(2)).unwrap();
    let mut short_buf = vec![0xAAu8; same.encoded_len() - 1];
    assert_eq!(
        same.encode_switch_into(previous, &mut short_buf)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: same.encoded_len(),
            available: same.encoded_len() - 1,
        }
    );
    assert!(short_buf.iter().all(|&byte| byte == 0xAA));
}

#[test]
fn continued_chunk_zero_rejects_total_message_count_overflow() {
    let widths = FormatWidths::EIGHT;
    let cont = ObjectHeaderContinuation::new(RelativeAddress::new(0x1000), 32, widths).unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuedChunkZero::with_minimum_len(1, widths, &[], cont, nz(u16::MAX))
            .unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: u64::from(u16::MAX) + 1,
            target: "the version 1 object header message count",
        }
    );
}

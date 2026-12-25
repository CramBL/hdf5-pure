use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags};
use test_util::object_header::{Message, MessageFlags as RecordFlags, MessageType as RecordType};
use test_util::widths::Widths;

use super::super::ObjectHeaderContinuationChunk;
use super::support::{TRACKED, TRACKED_FLAGS};
use crate::address::RelativeAddress;
use crate::codec::Encode as _;
use crate::convert::Narrow as _;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v2::{
    CHECKSUM_LEN, MessageRecordEntry, MessageRecordLayout, ObjectHeaderChunkFrame,
    ObjectHeaderContinuation,
};
use crate::width::FormatWidths;

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, HeaderFlags::default())]
#[case::tracked(TRACKED, TRACKED_FLAGS)]
fn continuation_chunk_encodes_multiple_messages_with_flags_and_creation_order(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
) {
    let source_messages = [
        Message::new(RecordType::DATATYPE, &[0x11, 0x22, 0x33])
            .with_flags(RecordFlags::CONSTANT)
            .with_creation_order(3),
        Message::new(RecordType::DATASPACE, &[0x44, 0x55, 0x66, 0x77, 0x88])
            .with_flags(RecordFlags::NONE)
            .with_creation_order(9),
        Message::new(RecordType::ATTRIBUTE, &[0xaa, 0xbb])
            .with_flags(RecordFlags::FORBID_SHARING)
            .with_creation_order(42),
    ];
    let raw_records = independent::message_records(&source_messages, flags);
    let widths = FormatWidths::EIGHT;

    let chunk = ObjectHeaderContinuationChunk::new(layout, widths, &raw_records).unwrap();
    let expected = independent::continuation_chunk(&source_messages, flags);
    assert_eq!(chunk.encoded_len(), expected.len());
    assert_eq!(chunk.layout(), layout);
    assert_eq!(chunk.widths(), widths);
    assert_eq!(chunk.continuation(), None);

    let encoded = chunk.to_bytes().unwrap();
    assert_eq!(encoded, expected);

    let frame = ObjectHeaderChunkFrame::parse_continuation(&encoded, layout).unwrap();
    let parsed = frame
        .records()
        .map(|entry| entry.unwrap().record().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0].msg_type(), MessageType::DATATYPE);
    assert_eq!(parsed[0].flags(), MessageFlags::CONSTANT);
    assert_eq!(parsed[0].body(), &[0x11, 0x22, 0x33]);
    assert_eq!(
        parsed[0].creation_index(),
        layout.tracks_creation_order().then_some(3)
    );
    assert_eq!(parsed[1].msg_type(), MessageType::DATASPACE);
    assert_eq!(parsed[1].flags(), MessageFlags::NONE);
    assert_eq!(parsed[1].body(), &[0x44, 0x55, 0x66, 0x77, 0x88]);
    assert_eq!(
        parsed[1].creation_index(),
        layout.tracks_creation_order().then_some(9)
    );
    assert_eq!(parsed[2].msg_type(), MessageType::ATTRIBUTE);
    assert_eq!(parsed[2].flags(), MessageFlags::FORBID_SHARING);
    assert_eq!(parsed[2].body(), &[0xaa, 0xbb]);
    assert_eq!(
        parsed[2].creation_index(),
        layout.tracks_creation_order().then_some(42)
    );
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, HeaderFlags::default())]
#[case::tracked(TRACKED, TRACKED_FLAGS)]
fn continuation_chunk_strips_source_nil_records_and_trailing_gap(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
) {
    let first = Message::new(RecordType::DATATYPE, &[1, 2]).with_creation_order(1);
    let second = Message::new(RecordType::DATASPACE, &[3, 4, 5]).with_creation_order(2);
    let mut input = independent::message_records(
        &[
            Message::nil(7),
            first.clone(),
            Message::nil(0),
            Message::nil(12),
            second.clone(),
            Message::nil(4),
        ],
        flags,
    );
    input.extend_from_slice(&[0xde, 0xad]);

    let chunk = ObjectHeaderContinuationChunk::new(layout, FormatWidths::EIGHT, &input).unwrap();
    let expected = independent::continuation_chunk(&[first, second], flags);
    assert_eq!(chunk.encoded_len(), expected.len());
    assert_eq!(chunk.to_bytes().unwrap(), expected);
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, HeaderFlags::default())]
#[case::tracked(TRACKED, TRACKED_FLAGS)]
fn continuation_chunk_with_length_encodes_gap_and_nil_padding(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
    #[values(0, 1, 2, 3, 4, 5, 6, 7, 17)] slack: usize,
) {
    let message = Message::new(RecordType::DATATYPE, &[0x10, 0x20, 0x30])
        .with_flags(RecordFlags::CONSTANT)
        .with_creation_order(5);
    let raw_records = independent::message_records(core::slice::from_ref(&message), flags);
    let minimal = independent::continuation_chunk(core::slice::from_ref(&message), flags);
    let target_len = (minimal.len() + slack).to_u64();

    let chunk = ObjectHeaderContinuationChunk::with_length(
        layout,
        FormatWidths::EIGHT,
        target_len,
        &raw_records,
    )
    .unwrap();
    let encoded = chunk.to_bytes().unwrap();
    assert_eq!(encoded.len().to_u64(), target_len);

    let frame = ObjectHeaderChunkFrame::parse_continuation(&encoded, layout).unwrap();
    let entries = frame.records().collect::<Result<Vec<_>, _>>().unwrap();
    if slack == 0 {
        assert_eq!(entries.len(), 1);
    } else if slack < layout.prefix_len() {
        assert_eq!(entries.len(), 2);
        let MessageRecordEntry::Gap(gap) = entries[1] else {
            panic!("expected trailing gap for {slack}-byte slack, got {entries:?}");
        };
        assert_eq!(gap.bytes(), vec![0u8; slack]);
    } else {
        assert_eq!(entries.len(), 2);
        let MessageRecordEntry::Record(nil) = entries[1] else {
            panic!("expected NIL record for {slack}-byte slack, got {entries:?}");
        };
        assert_eq!(nil.msg_type(), MessageType::NIL);
        assert_eq!(nil.body(), vec![0u8; slack - layout.prefix_len()]);
    }
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, HeaderFlags::default())]
#[case::tracked(TRACKED, TRACKED_FLAGS)]
fn continuation_chunk_with_continuation_places_nil_before_and_gap_after_link(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
    #[values(2, 4, 8)] width: u8,
    #[values(0, 1, 3, 4, 6, 13)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(width, width).unwrap();
    let message = Message::new(RecordType::DATATYPE, &[0x77, 0x88]).with_creation_order(11);
    let raw_records = independent::message_records(core::slice::from_ref(&message), flags);
    let next = ObjectHeaderContinuation::new(RelativeAddress::new(0x1200), 64, widths).unwrap();
    let base_len = 8 + raw_records.len() + ObjectHeaderContinuation::record_len(layout, widths);
    let target_len = (base_len + slack).to_u64();

    let chunk = ObjectHeaderContinuationChunk::with_continuation(
        layout,
        widths,
        target_len,
        &raw_records,
        next,
    )
    .unwrap();
    assert_eq!(chunk.continuation(), Some(next));
    let encoded = chunk.to_bytes().unwrap();

    let cont_fixture = Message::continuation(
        0x1200,
        64,
        Widths::new(usize::from(width), usize::from(width)),
    );
    let mut expected_messages = vec![message];
    if slack >= layout.prefix_len() {
        expected_messages.push(Message::nil(slack - layout.prefix_len()));
    }
    expected_messages.push(cont_fixture);
    let mut expected = independent::continuation_chunk(&expected_messages, flags);
    if slack > 0 && slack < layout.prefix_len() {
        expected.truncate(expected.len() - CHECKSUM_LEN);
        expected.resize(expected.len() + slack, 0);
        test_util::checksum::append(&mut expected);
    }
    assert_eq!(encoded, expected);

    let frame = ObjectHeaderChunkFrame::parse_continuation(&encoded, layout).unwrap();
    let records = frame
        .records()
        .filter_map(|entry| entry.unwrap().record())
        .collect::<Vec<_>>();
    let decoded_cont = records
        .iter()
        .find(|record| record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION)
        .unwrap();
    assert_eq!(
        ObjectHeaderContinuation::decode(decoded_cont.body_with_origin(), widths)
            .unwrap()
            .into_value(),
        next
    );
}

#[rstest]
#[case::untracked_minimal(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 8)]
#[case::untracked_nil(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 12)]
#[case::tracked_minimal(TRACKED, 8)]
#[case::tracked_nil(TRACKED, 14)]
fn empty_continuation_chunk_accepts_zero_or_nil_padding(
    #[case] layout: MessageRecordLayout,
    #[case] length: u64,
) {
    let chunk =
        ObjectHeaderContinuationChunk::with_length(layout, FormatWidths::EIGHT, length, &[])
            .unwrap();
    let encoded = chunk.to_bytes().unwrap();
    assert_eq!(encoded.len().to_u64(), length);
    let frame = ObjectHeaderChunkFrame::parse_continuation(&encoded, layout).unwrap();
    let non_nil = frame
        .records()
        .filter_map(|entry| entry.unwrap().record())
        .filter(|record| record.msg_type() != MessageType::NIL)
        .count();
    assert_eq!(non_nil, 0);
}

#[rstest]
#[case::untracked_gap_one(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 9)]
#[case::untracked_gap_three(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 11)]
#[case::tracked_gap_one(TRACKED, 9)]
#[case::tracked_gap_five(TRACKED, 13)]
fn empty_continuation_chunk_rejects_gap_without_preceding_record(
    #[case] layout: MessageRecordLayout,
    #[case] length: u64,
) {
    assert_eq!(
        ObjectHeaderContinuationChunk::with_length(layout, FormatWidths::EIGHT, length, &[])
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength { index: 1, length }
    );
}

#[test]
fn continuation_chunk_rejects_oversized_length_for_narrow_length_width() {
    let widths = FormatWidths::from_sizes(8, 2).unwrap();
    assert_eq!(
        ObjectHeaderContinuationChunk::with_length(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            widths,
            65_536,
            &[],
        )
        .unwrap_err(),
        FormatError::LengthTooLarge {
            length: 65_536,
            length_size: 2,
        }
    );
}

#[test]
fn continuation_chunk_rejects_oversized_nil_padding() {
    let layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    let slack = layout.prefix_len() + OBJECT_HEADER_MESSAGE_MAX + 1;
    let err = ObjectHeaderContinuationChunk::with_length(
        layout,
        FormatWidths::EIGHT,
        (8 + slack).to_u64(),
        &[],
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::NIL.to_u16(),
            size: OBJECT_HEADER_MESSAGE_MAX + 1,
        }
    );
}

#[test]
fn continuation_chunk_rejects_truncated_and_embedded_continuation_records() {
    let layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    assert_eq!(
        ObjectHeaderContinuationChunk::new(layout, FormatWidths::EIGHT, &[1, 4, 0, 0, 0xaa])
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 8,
            available: 5,
        }
    );
    let cont = independent::message_record(
        &Message::new(RecordType::OBJECT_HEADER_CONTINUATION, &[0; 16]),
        HeaderFlags::default(),
    );
    assert_eq!(
        ObjectHeaderContinuationChunk::new(layout, FormatWidths::EIGHT, &cont).unwrap_err(),
        FormatError::Internal(
            "an object-header allocation requires flattened message records".into()
        )
    );
}

#[test]
fn continuation_chunk_rejects_short_continuation_target_length() {
    let widths = FormatWidths::EIGHT;
    let next = ObjectHeaderContinuation::new(RelativeAddress::new(512), 7, widths).unwrap();
    assert_eq!(
        ObjectHeaderContinuationChunk::with_continuation(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            widths,
            64,
            &[],
            next,
        )
        .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 2,
            length: 7,
        }
    );
}

#[rstest]
#[case::untracked_zero(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 0)]
#[case::untracked_min(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 4)]
#[case::untracked_padded(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 14)]
#[case::tracked_min(TRACKED, 6)]
#[case::tracked_padded(TRACKED, 18)]
fn continuation_chunk_with_nil_before_trailing_keeps_trailing_record_last(
    #[case] layout: MessageRecordLayout,
    #[case] nil_len: usize,
) {
    let flags = if layout.tracks_creation_order() {
        HeaderFlags(0x04)
    } else {
        HeaderFlags::default()
    };
    let leading = independent::message_record(&Message::new(RecordType::DATATYPE, &[7; 8]), flags);
    let trailing = independent::message_record(
        &Message::new(RecordType::DATASPACE, &[2, 1, 1, 1, 4, 0]),
        flags,
    );
    let chunk = ObjectHeaderContinuationChunk::with_nil_before_trailing(
        layout,
        FormatWidths::EIGHT,
        &leading,
        nil_len,
        &trailing,
    )
    .unwrap();
    let encoded = chunk.to_bytes().unwrap();
    assert_eq!(encoded.len(), 8 + leading.len() + nil_len + trailing.len());
    let frame = ObjectHeaderChunkFrame::parse_continuation(&encoded, layout).unwrap();
    let records: Vec<_> = frame
        .records()
        .map(|entry| entry.unwrap().record())
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect();
    if nil_len == 0 {
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
        assert_eq!(records[1].msg_type(), MessageType::DATASPACE);
    } else {
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
        assert_eq!(records[1].msg_type(), MessageType::NIL);
        assert_eq!(
            records[1].body(),
            vec![0u8; nil_len - layout.prefix_len()].as_slice()
        );
        assert_eq!(records[2].msg_type(), MessageType::DATASPACE);
    }
}

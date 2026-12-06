use rstest::rstest;
use test_util::object_header::v2 as v2_bytes;

use super::*;
use crate::codec::{DecodePrefix, Encode};
use crate::object_header::v2::HeaderMessage;

#[rstest]
#[case::a_record_that_ends_the_region(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    &[0x01, 2, 0, 0x01, 7, 8],
    Ok(Some(MessageRecord {
        msg_type: MessageType::DATASPACE,
        flags: MessageFlags::CONSTANT,
        creation_index: None,
        start: 0,
        body_start: 4,
        body: &[7, 8],
    }))
)]
#[case::a_tracked_record(
    TRACKED,
    &[0x01, 1, 0, 0, 0x34, 0x12, 7],
    Ok(Some(MessageRecord {
        msg_type: MessageType::DATASPACE,
        flags: MessageFlags::NONE,
        creation_index: Some(0x1234),
        start: 0,
        body_start: 6,
        body: &[7],
    }))
)]
#[case::a_tail_shorter_than_a_record_prefix(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x01, 2, 0], Ok(None))]
#[case::a_tail_shorter_than_a_tracked_prefix(TRACKED, &[0x01, 0, 0, 0, 0x34], Ok(None))]
#[case::a_body_past_the_region(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    &[0x01, 3, 0, 0, 7, 8],
    Err(FormatError::UnexpectedEof { expected: 7, available: 6 })
)]
fn a_record_is_read_within_its_region(
    #[case] layout: MessageRecordLayout,
    #[case] region: &[u8],
    #[case] expected: Result<Option<MessageRecord<'_>>, FormatError>,
) {
    assert_eq!(layout.next_message(region, 0), expected);
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x01, 2, 0, 0x01, 7, 8, 0xA5][..], 4, 6)]
#[case::tracked(TRACKED, &[0x01, 1, 0, 0, 0x34, 0x12, 7, 0xA5][..], 6, 7)]
fn a_record_consumes_its_prefix_and_declared_body(
    #[case] layout: MessageRecordLayout,
    #[case] input: &[u8],
    #[case] body_start: usize,
    #[case] consumed: usize,
) {
    let parsed = MessageRecord::decode_prefix(input, layout).unwrap();

    assert_eq!(parsed.consumed(), consumed);
    assert_eq!(parsed.value().range(), 0..consumed);
    assert_eq!(parsed.value().body_range(), body_start..consumed);
    assert_eq!(parsed.value().body(), &input[body_start..consumed]);
}

#[rstest]
#[case::inside_the_prefix(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x01, 2, 0][..], 4)]
#[case::inside_the_creation_index(TRACKED, &[0x01, 2, 0, 0, 0x34][..], 6)]
#[case::inside_the_body(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x01, 2, 0, 0, 7][..], 6)]
fn a_truncated_record_is_rejected(
    #[case] layout: MessageRecordLayout,
    #[case] input: &[u8],
    #[case] expected: usize,
) {
    assert_eq!(
        MessageRecord::decode_prefix(input, layout).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available: input.len(),
        }
    );
}

#[rstest]
#[case::untracked_gap(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    &[0x01, 1, 0, 0, 7, 0x0C, 0xFF, 0xFF][..],
    MessageRecord {
        msg_type: MessageType::DATASPACE,
        flags: MessageFlags::NONE,
        creation_index: None,
        start: 0,
        body_start: 4,
        body: &[7],
    },
    5
)]
#[case::tracked_gap_holding_an_untracked_prefix(
    TRACKED,
    &[0x01, 1, 0, 0, 0x34, 0x12, 7, 0x01, 0, 0, 0, 0xA5][..],
    MessageRecord {
        msg_type: MessageType::DATASPACE,
        flags: MessageFlags::NONE,
        creation_index: Some(0x1234),
        start: 0,
        body_start: 6,
        body: &[7],
    },
    7
)]
fn records_end_at_a_gap_shorter_than_the_record_prefix(
    #[case] layout: MessageRecordLayout,
    #[case] region: &[u8],
    #[case] record: MessageRecord<'_>,
    #[case] gap_start: usize,
) {
    assert_eq!(
        MessageRecords::new(layout, region, 0).collect::<Vec<_>>(),
        [
            Ok(MessageRecordEntry::Record(record)),
            Ok(MessageRecordEntry::Gap(ObjectHeaderGap {
                start: gap_start,
                bytes: &region[gap_start..],
            })),
        ]
    );
}

#[rstest]
#[case::an_untracked_record(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x01, 0, 0, 0][..], None)]
#[case::a_tracked_record(TRACKED, &[0x01, 0, 0, 0, 0x34, 0x12][..], Some(0x1234))]
#[case::a_tracked_record_cut_short(TRACKED, &[0x01, 0, 0, 0, 0x34][..], None)]
fn a_creation_index_is_read_where_the_layout_has_one(
    #[case] layout: MessageRecordLayout,
    #[case] region: &[u8],
    #[case] expected: Option<u16>,
) {
    assert_eq!(layout.creation_index(region, 0), expected);
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x0C, 1, 0, 0x02, 0xAA][..])]
#[case::tracked(TRACKED, &[0x0C, 1, 0, 0x02, 0x02, 0x01, 0xAA][..])]
fn a_record_stores_a_creation_index_only_where_the_header_tracks_one(
    #[case] layout: MessageRecordLayout,
    #[case] expected: &[u8],
) {
    assert_eq!(
        HeaderMessage::raw(
            layout,
            MessageFlags::SHARED,
            0x0102,
            MessageType::ATTRIBUTE,
            &[0xaa],
        )
        .unwrap()
        .to_bytes()
        .unwrap(),
        expected
    );
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, &[0x0A, 1, 0, 0, 0xAA][..])]
#[case::tracked(TRACKED, &[0x0A, 1, 0, 0, 0, 0, 0xAA][..])]
fn group_info_encodes_the_supplied_zero_index_only_when_tracked(
    #[case] layout: MessageRecordLayout,
    #[case] expected: &[u8],
) {
    let record = HeaderMessage::raw(
        layout,
        MessageFlags::NONE,
        0,
        MessageType::GROUP_INFO,
        &[0xaa],
    )
    .unwrap();
    assert_eq!(record.to_bytes().unwrap(), expected);
}

const TRACKED: MessageRecordLayout = MessageRecordLayout::from_header_flags(
    v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER.0
        | v2_bytes::HeaderFlags::INDEXES_CREATION_ORDER.0,
);

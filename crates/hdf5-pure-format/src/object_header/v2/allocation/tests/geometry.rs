use core::ops::RangeInclusive;

use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags};
use test_util::object_header::{Message, MessageFlags as RecordFlags, MessageType as RecordType};

use super::super::{ObjectHeaderAllocation, ObjectHeaderAllocationGeometry};
use super::support::{self, EmptyRecords, TRACKED_FLAGS};
use crate::address::RelativeAddress;
use crate::codec::Encode as _;
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::MessageRecordLayout;
use crate::object_header::v2::{
    AttributePhaseChange, MessageRecordEntry, ObjectHeaderPrefix, ObjectHeaderRootChunk,
    ObjectTimes, ParsedObjectHeaderPrefix,
};
use crate::width::{FormatWidths, UintWidth};

#[test]
fn too_many_owned_chunks_are_rejected() {
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        17_000_000,
        &[],
    )
    .err()
    .unwrap();
    assert!(matches!(err, FormatError::NestingDepthExceeded), "{err:?}");
}

#[test]
fn oversized_materialization_is_rejected() {
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        u64::MAX,
        &[],
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        FormatError::ValueTooLargeForPlatform {
            value: u64::MAX,
            target: "object header allocation"
        }
    );
}

#[test]
fn narrow_continuation_lengths_bound_each_child_allocation() {
    let plan = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 2).unwrap(),
        RelativeAddress::new(128),
        1_048_576,
        &[],
    )
    .unwrap();
    let image = plan.encode().unwrap();
    assert!(
        plan.chunks()
            .skip(1)
            .all(|(_, len)| u16::try_from(len).is_ok())
    );
    let mut data = vec![0; 128];
    data.extend(image);
    assert_eq!(
        support::decode_v2_chain(&data, 128, FormatWidths::from_sizes(8, 2).unwrap())
            .messages
            .len(),
        0
    );
}

#[test]
fn malformed_later_records_are_rejected_before_encoding() {
    let mut records = independent::message_record(
        &Message::new(RecordType::NIL, &[0; 4]),
        HeaderFlags::default(),
    );
    records.extend([1, 4, 0, 0, 1]);
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        128,
        &records,
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        FormatError::UnexpectedEof {
            expected: 16,
            available: 13
        }
    );
}

#[test]
fn external_continuation_records_require_flattening() {
    let records = independent::message_record(
        &Message::new(RecordType::OBJECT_HEADER_CONTINUATION, &[0; 16]),
        HeaderFlags::default(),
    );
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        128,
        &records,
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        FormatError::Internal(
            "an object-header allocation requires flattened message records".into()
        )
    );
}

#[test]
fn insufficient_capacity_is_rejected() {
    let records = independent::message_record(
        &Message::new(RecordType::DATATYPE, &[5, 6]),
        HeaderFlags::default(),
    );
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        16,
        &records,
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        FormatError::Internal(
            "a 16-byte allocation cannot represent an object header with 6 message bytes".into()
        )
    );
}

#[test]
fn the_last_supported_chunk_fits_without_materializing_its_payload() {
    let records = independent::message_record(
        &Message::new(RecordType::DATATYPE, &[5, 6]),
        HeaderFlags::default(),
    );
    let plan = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        16_785_144,
        &records,
    )
    .unwrap();
    assert_eq!(plan.chunks().len(), 256);
    assert_eq!(plan.chunks().map(|(_, len)| len).sum::<u64>(), 16_785_144);
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        16_785_145,
        &records,
    )
    .unwrap_err();
    assert!(matches!(err, FormatError::NestingDepthExceeded), "{err:?}");
}

#[rstest]
#[case::without_flags_gap(HeaderFlags::default(), 13)]
#[case::tracked_first_gap(TRACKED_FLAGS, 13)]
#[case::tracked_second_gap(TRACKED_FLAGS, 15)]
#[case::tracked_third_gap(TRACKED_FLAGS, 16)]
#[case::smaller_than_prefix(HeaderFlags::default(), 10)]
fn empty_capacity_without_a_complete_representation_is_rejected(
    #[case] flags: HeaderFlags,
    #[case] allocation: u64,
    #[values(EmptyRecords::Empty, EmptyRecords::NilOnly)] input: EmptyRecords,
) {
    let records = input.records(flags);
    let err = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        allocation,
        &records,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::Internal(format!(
            "a {allocation}-byte allocation cannot represent an object header with 0 message bytes"
        ))
    );
}

#[rstest]
#[case::without_flags(HeaderFlags::default(), &[11..=11, 15..=266, 12..=12, 16..=65_547, 14..=14, 18..=65_553, 18..=18, 22..=65_557], 12..=65_547, 28..=65_567)]
#[case::tracked(TRACKED_FLAGS, &[11..=11, 17..=266, 12..=12, 18..=65_547, 14..=14, 20..=65_555, 18..=18, 24..=65_559], 14..=65_549, 30..=65_571)]
fn empty_geometry_exposes_exact_framing_ranges(
    #[case] flags: HeaderFlags,
    #[case] roots: &[RangeInclusive<u64>],
    #[case] terminal: RangeInclusive<u64>,
    #[case] continued: RangeInclusive<u64>,
) {
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        FormatWidths::from_sizes(8, 8).unwrap(),
        &[],
    )
    .unwrap();
    assert_eq!(
        geometry.root_chunk_lengths(false).collect::<Vec<_>>(),
        roots
    );
    assert_eq!(geometry.continuation_chunk_lengths(false), terminal);
    assert_eq!(geometry.continuation_chunk_lengths(true), continued);
}

#[rstest]
#[case::too_short_root(&[30, 12], 0, 30)]
#[case::too_short_child(&[37, 11], 1, 11)]
#[case::too_short_continued_child(&[37, 27, 12], 1, 27)]
#[case::oversized_padding(&[37, 65_548], 1, 65_548)]
#[case::unrepresentable_empty_root(&[13], 0, 13)]
#[case::missing_root(&[], 0, 0)]
fn chosen_chunk_lengths_reject_unrepresentable_records(
    #[case] lengths: &[u64],
    #[case] index: usize,
    #[case] length: u64,
) {
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &[],
    )
    .unwrap();
    let err = geometry
        .into_chunked_allocation(RelativeAddress::new(128), lengths.iter().sum(), lengths)
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::InvalidObjectHeaderChunkLength { index, length }
    );
}

#[rstest]
#[case::one_byte(266, UintWidth::One)]
#[case::two_bytes(267, UintWidth::Two)]
#[case::last_two_bytes(65_547, UintWidth::Two)]
#[case::four_bytes(65_548, UintWidth::Four)]
fn chosen_root_lengths_select_a_representable_size_field(
    #[case] root_len: u64,
    #[case] width: UintWidth,
) {
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &[],
    )
    .unwrap();
    let plan = geometry
        .into_chunked_allocation(RelativeAddress::new(128), root_len + 12, &[root_len, 12])
        .unwrap();
    assert_eq!(
        UintWidth::from_flags(
            ParsedObjectHeaderPrefix::parse_prefix(&plan.encode().unwrap())
                .unwrap()
                .flags()
        ),
        width
    );
}

#[rstest]
#[case::last_supported(256)]
#[case::over_limit(257)]
fn chosen_chunks_keep_the_chunk_count_limit(#[case] count: usize) {
    let mut lengths = vec![28; count];
    lengths[0] = 31;
    lengths[count - 1] = 12;
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &[],
    )
    .unwrap();
    let result =
        geometry.into_chunked_allocation(RelativeAddress::new(128), lengths.iter().sum(), &lengths);
    if count > 256 {
        assert_eq!(result.unwrap_err(), FormatError::NestingDepthExceeded);
    } else {
        let plan = result.unwrap();
        assert_eq!(plan.chunks().len(), count);
        assert_eq!(plan.encode().unwrap().len().to_u64(), lengths.iter().sum());
    }
}

#[test]
fn narrow_length_fields_bound_exposed_and_chosen_chunks() {
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 2).unwrap(),
        &[],
    )
    .unwrap();
    assert_eq!(geometry.continuation_chunk_lengths(false), 12..=65_535);
    assert_eq!(geometry.continuation_chunk_lengths(true), 22..=65_535);
    let err = geometry
        .into_chunked_allocation(RelativeAddress::new(128), 65_567, &[31, 65_536])
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::InvalidObjectHeaderChunkLength {
            index: 1,
            length: 65_536
        }
    );
}

#[test]
fn chosen_chunk_length_sum_overflow_is_rejected() {
    let geometry = ObjectHeaderAllocationGeometry::new(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &[],
    )
    .unwrap();
    assert_eq!(
        geometry
            .into_chunked_allocation(RelativeAddress::new(128), 64, &[u64::MAX, 1])
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
}

#[rstest]
#[case::untracked_zero_slack(HeaderFlags::default(), None, None, 0)]
#[case::untracked_gap_one(HeaderFlags::default(), Some(SAMPLE_TIMES), None, 1)]
#[case::untracked_gap_two(HeaderFlags::default(), None, Some(SAMPLE_PHASE), 2)]
#[case::untracked_gap_three(HeaderFlags::default(), Some(SAMPLE_TIMES), Some(SAMPLE_PHASE), 3)]
#[case::untracked_nil_four(HeaderFlags::default(), None, None, 4)]
#[case::untracked_nil_five(HeaderFlags::default(), Some(SAMPLE_TIMES), None, 5)]
#[case::untracked_nil_six(HeaderFlags::default(), None, Some(SAMPLE_PHASE), 6)]
#[case::untracked_nil_seventeen(HeaderFlags::default(), Some(SAMPLE_TIMES), Some(SAMPLE_PHASE), 17)]
#[case::tracked_zero_slack(TRACKED_FLAGS, Some(SAMPLE_TIMES), Some(SAMPLE_PHASE), 0)]
#[case::tracked_gap_one(TRACKED_FLAGS, None, None, 1)]
#[case::tracked_gap_two(TRACKED_FLAGS, Some(SAMPLE_TIMES), None, 2)]
#[case::tracked_gap_three(TRACKED_FLAGS, None, Some(SAMPLE_PHASE), 3)]
#[case::tracked_gap_four(TRACKED_FLAGS, None, None, 4)]
#[case::tracked_gap_five(TRACKED_FLAGS, Some(SAMPLE_TIMES), Some(SAMPLE_PHASE), 5)]
#[case::tracked_nil_six(TRACKED_FLAGS, Some(SAMPLE_TIMES), None, 6)]
#[case::tracked_nil_seventeen(TRACKED_FLAGS, None, Some(SAMPLE_PHASE), 17)]
fn root_chunk_encoding_writes_exact_length_with_gap_and_nil_padding(
    #[case] flags: HeaderFlags,
    #[case] times: Option<ObjectTimes>,
    #[case] phase: Option<AttributePhaseChange>,
    #[case] slack: usize,
) {
    let layout = MessageRecordLayout::from_header_flags(flags.0);
    let prefix = ObjectHeaderPrefix {
        layout,
        times,
        attribute_phase_change: phase,
    };
    let message = Message::new(RecordType::DATATYPE, &[0x11, 0x22, 0x33])
        .with_flags(RecordFlags::CONSTANT)
        .with_creation_order(7);
    let mut source = independent::message_records(&[Message::nil(5), message.clone()], flags);
    source.extend_from_slice(&[0xde, 0xad]);

    let geometry =
        ObjectHeaderAllocationGeometry::new(prefix, FormatWidths::EIGHT, &source).unwrap();
    let base_len = prefix
        .encode_header(&independent::message_record(&message, flags))
        .len();
    let target_len = (base_len + slack).to_u64();

    let encoding = geometry.root_chunk_encoding(target_len).unwrap();
    assert_eq!(encoding.encoded_len().to_u64(), target_len);
    let encoded = encoding.to_bytes().unwrap();
    assert_eq!(encoded.len().to_u64(), target_len);

    let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&encoded).unwrap();
    assert_eq!(consumed, encoded.len());
    assert_eq!(root.prefix().prefix(), prefix);
    let entries = root
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let MessageRecordEntry::Record(first) = entries[0] else {
        panic!("expected datatype record, got {entries:?}");
    };
    assert_eq!(first.msg_type(), MessageType::DATATYPE);
    assert_eq!(first.body(), &[0x11, 0x22, 0x33]);
    assert_eq!(
        first.creation_index(),
        layout.tracks_creation_order().then_some(7)
    );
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
#[case::max_one_byte_chunk(266, UintWidth::One)]
#[case::min_two_byte_chunk(267, UintWidth::Two)]
#[case::single_sector_max(512, UintWidth::Two)]
fn root_chunk_encoding_selects_size_width_for_fixed_length(
    #[case] chunk_len: u64,
    #[case] expected_width: UintWidth,
) {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let record = independent::message_record(
        &Message::new(RecordType::DATATYPE, &[0xaa; 8]),
        HeaderFlags::default(),
    );
    let geometry =
        ObjectHeaderAllocationGeometry::new(prefix, FormatWidths::EIGHT, &record).unwrap();
    let encoded = geometry
        .root_chunk_encoding(chunk_len)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(encoded.len().to_u64(), chunk_len);
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&encoded).unwrap();
    assert_eq!(root.prefix().size_width(), expected_width);
}

#[test]
fn root_chunk_encoding_rejects_short_unrepresentable_and_oversized_lengths() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let record = independent::message_record(
        &Message::new(RecordType::DATATYPE, &[0xbb; 8]),
        HeaderFlags::default(),
    );
    let non_empty =
        ObjectHeaderAllocationGeometry::new(prefix, FormatWidths::EIGHT, &record).unwrap();
    assert_eq!(
        non_empty.root_chunk_encoding(22).unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: 22,
        }
    );
    assert_eq!(
        non_empty.root_chunk_encoding(u64::MAX).unwrap_err(),
        FormatError::ValueTooLargeForPlatform {
            value: u64::MAX,
            target: "object header root chunk",
        }
    );

    let empty = ObjectHeaderAllocationGeometry::new(prefix, FormatWidths::EIGHT, &[]).unwrap();
    assert_eq!(empty.root_chunk_encoding(11).unwrap().encoded_len(), 11);
    assert_eq!(empty.root_chunk_encoding(12).unwrap().encoded_len(), 12);
    assert_eq!(
        empty.root_chunk_encoding(13).unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: 13,
        }
    );
    assert_eq!(empty.root_chunk_encoding(14).unwrap().encoded_len(), 14);
    assert_eq!(empty.root_chunk_encoding(15).unwrap().encoded_len(), 15);
}

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(10)
    .with_modification(20)
    .with_change(30)
    .with_birth(40);

const SAMPLE_PHASE: AttributePhaseChange = AttributePhaseChange {
    max_compact: 12,
    min_dense: 5,
};

use core::slice;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{BaseAddress, PhysicalAddress};
use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageFlags as RecordFlags, MessageType as RecordType};
use test_util::widths::Widths;

use super::super::{ObjectHeaderContinuationChunk, ObjectHeaderContinuedChunkZero};
use super::support::{self, TRACKED, TRACKED_FLAGS, UNTRACKED};
use crate::address::RelativeAddress;
use crate::codec::Encode as _;
use crate::convert::Narrow as _;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::message_type::MessageType;
use crate::object_header::v2::{
    AttributePhaseChange, CHECKSUM_LEN, MessageRecordEntry, MessageRecordLayout,
    ObjectHeaderContinuation, ObjectHeaderPrefix, ObjectHeaderRootChunk, ObjectTimes, RecordSplice,
};
use crate::width::{FormatWidths, UintWidth};

#[rstest]
#[case::untracked_minimal_widths_2(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    2,
    2,
    0,
    19
)]
#[case::untracked_minimal_widths_4(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    4,
    4,
    0,
    23
)]
#[case::untracked_minimal_widths_8(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    8,
    8,
    0,
    31
)]
#[case::untracked_mixed_widths_2_8(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    2,
    8,
    0,
    25
)]
#[case::tracked_with_times_and_phase_widths_8(
    ObjectHeaderPrefix {
        layout: TRACKED,
        times: Some(SAMPLE_TIMES),
        attribute_phase_change: Some(SAMPLE_PHASE),
    },
    8,
    8,
    0,
    53
)]
#[case::kept_dataspace_fits_one_byte_size_field(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    8,
    8,
    235,
    266
)]
#[case::kept_dataspace_widens_to_two_byte_size_field(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    8,
    8,
    236,
    268
)]
#[case::kept_records_widen_to_four_byte_size_field(
    ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    8,
    8,
    65_516,
    65_550
)]
fn minimum_continued_chunk_zero_len_accounts_for_prefix_widths_and_retained_records(
    #[case] prefix: ObjectHeaderPrefix,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] retained_len: usize,
    #[case] expected: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    assert_eq!(
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, retained_len).unwrap(),
        expected
    );
}

#[rstest]
#[case::one_byte(UintWidth::One, 0, Some(31))]
#[case::one_byte_max_payload(UintWidth::One, 235, Some(266))]
#[case::one_byte_overflow(UintWidth::One, 236, None)]
#[case::two_bytes(UintWidth::Two, 0, Some(32))]
#[case::two_bytes_max_payload(UintWidth::Two, 65_515, Some(65_547))]
#[case::two_bytes_overflow(UintWidth::Two, 65_516, None)]
#[case::four_bytes(UintWidth::Four, 0, Some(34))]
#[case::eight_bytes(UintWidth::Eight, 0, Some(38))]
fn minimum_continued_chunk_zero_len_with_size_width_respects_fixed_width_bounds(
    #[case] size_width: UintWidth,
    #[case] retained_len: usize,
    #[case] expected: Option<usize>,
) {
    assert_eq!(
        ObjectHeaderContinuedChunkZero::minimum_chunk_len_with_size_width(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            FormatWidths::EIGHT,
            size_width,
            retained_len,
        )
        .unwrap(),
        expected
    );
}

#[rstest]
#[case::untracked_zero_slack(UNTRACKED, 8, 8, UintWidth::One, None, None, 0)]
#[case::untracked_gap_one(UNTRACKED, 8, 8, UintWidth::One, None, None, 1)]
#[case::untracked_gap_three(UNTRACKED, 8, 8, UintWidth::One, None, None, 3)]
#[case::untracked_nil_four(UNTRACKED, 8, 8, UintWidth::One, None, None, 4)]
#[case::untracked_nil_five(UNTRACKED, 8, 8, UintWidth::One, None, None, 5)]
#[case::untracked_nil_six(UNTRACKED, 8, 8, UintWidth::One, None, None, 6)]
#[case::untracked_nil_thirteen(UNTRACKED, 8, 8, UintWidth::One, None, None, 13)]
#[case::tracked_zero_slack(TRACKED, 8, 8, UintWidth::One, None, None, 0)]
#[case::tracked_gap_one(TRACKED, 8, 8, UintWidth::One, None, None, 1)]
#[case::tracked_gap_three(TRACKED, 8, 8, UintWidth::One, None, None, 3)]
#[case::tracked_gap_four(TRACKED, 8, 8, UintWidth::One, None, None, 4)]
#[case::tracked_gap_five(TRACKED, 8, 8, UintWidth::One, None, None, 5)]
#[case::tracked_nil_six(TRACKED, 8, 8, UintWidth::One, None, None, 6)]
#[case::tracked_nil_thirteen(TRACKED, 8, 8, UintWidth::One, None, None, 13)]
#[case::widths_two_two(UNTRACKED, 2, 2, UintWidth::One, None, None, 0)]
#[case::widths_two_four(TRACKED, 2, 4, UintWidth::One, None, None, 5)]
#[case::widths_two_eight(UNTRACKED, 2, 8, UintWidth::One, None, None, 3)]
#[case::widths_four_two(TRACKED, 4, 2, UintWidth::One, None, None, 13)]
#[case::widths_four_four(UNTRACKED, 4, 4, UintWidth::One, None, None, 4)]
#[case::widths_four_eight(TRACKED, 4, 8, UintWidth::One, None, None, 1)]
#[case::widths_eight_two(UNTRACKED, 8, 2, UintWidth::One, None, None, 6)]
#[case::widths_eight_four(TRACKED, 8, 4, UintWidth::One, None, None, 0)]
#[case::size_one_times_and_phase(
    UNTRACKED,
    8,
    8,
    UintWidth::One,
    Some(SAMPLE_TIMES),
    Some(SAMPLE_PHASE),
    3
)]
#[case::size_two_times(UNTRACKED, 8, 8, UintWidth::Two, Some(SAMPLE_TIMES), None, 1)]
#[case::size_two_tracked_phase(TRACKED, 8, 8, UintWidth::Two, None, Some(SAMPLE_PHASE), 6)]
#[case::size_four_phase(UNTRACKED, 8, 8, UintWidth::Four, None, Some(SAMPLE_PHASE), 13)]
#[case::size_four_tracked_times(TRACKED, 8, 8, UintWidth::Four, Some(SAMPLE_TIMES), None, 4)]
#[case::size_eight_plain(UNTRACKED, 8, 8, UintWidth::Eight, None, None, 0)]
#[case::size_eight_tracked_times_and_phase(
    TRACKED,
    8,
    8,
    UintWidth::Eight,
    Some(SAMPLE_TIMES),
    Some(SAMPLE_PHASE),
    5
)]
fn continued_chunk_zero_encoding_matches_independent_bytes_across_widths_prefix_fields_and_padding(
    #[case] layout: MessageRecordLayout,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] size_width: UintWidth,
    #[case] times: Option<ObjectTimes>,
    #[case] phase: Option<AttributePhaseChange>,
    #[case] slack: usize,
) {
    let prefix = ObjectHeaderPrefix {
        layout,
        times,
        attribute_phase_change: phase,
    };
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let continuation =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1200), 64, widths).unwrap();
    let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len_with_size_width(
        prefix, widths, size_width, 0,
    )
    .unwrap()
    .unwrap();
    let chunk_len = (min_len + slack).to_u64();

    let chunk_zero = ObjectHeaderContinuedChunkZero::new(
        prefix,
        widths,
        size_width,
        chunk_len,
        &[],
        continuation,
    )
    .unwrap();
    let encoded = chunk_zero.to_bytes().unwrap();
    assert_eq!(encoded.len().to_u64(), chunk_len);
    assert_eq!(chunk_zero.prefix(), prefix);
    assert_eq!(chunk_zero.widths(), widths);
    assert_eq!(chunk_zero.size_width(), size_width);
    assert_eq!(chunk_zero.continuation(), continuation);

    let mut flags = HeaderFlags(size_width.flag_bits());
    if layout.tracks_creation_order() {
        flags = HeaderFlags(flags.0 | HeaderFlags::TRACKS_CREATION_ORDER.0);
    }
    if layout.indexes_creation_order() {
        flags = HeaderFlags(flags.0 | HeaderFlags::INDEXES_CREATION_ORDER.0);
    }
    let cont_fixture = Message::continuation(
        0x1200,
        64,
        Widths::new(usize::from(offset_width), usize::from(length_width)),
    );
    let mut records = Vec::new();
    if slack >= layout.prefix_len() {
        records.push(Message::nil(slack - layout.prefix_len()));
    }
    records.push(cont_fixture);
    let mut header = independent::Header::new().flags(flags).messages(records);
    if let Some(times) = times {
        header = header.timestamps(Timestamps {
            access: times.access(),
            modification: times.modification(),
            change: times.change(),
            birth: times.birth(),
        });
    }
    if let Some(phase) = phase {
        header = header.phase_change(phase.max_compact, phase.min_dense);
    }
    let mut expected = header.build();
    if slack > 0 && slack < layout.prefix_len() {
        let size_offset = prefix.prefix_len(size_width) - usize::from(size_width.get());
        let old_size =
            test_util::bytes::uint_at(&expected, size_offset, usize::from(size_width.get()));
        expected.truncate(expected.len() - CHECKSUM_LEN);
        expected.resize(expected.len() + slack, 0);
        test_util::bytes::set_uint_at(
            &mut expected,
            size_offset,
            usize::from(size_width.get()),
            old_size + slack.to_u64(),
        );
        test_util::checksum::append(&mut expected);
    }
    assert_eq!(encoded, expected);

    let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&encoded).unwrap();
    assert_eq!(consumed, encoded.len());
    assert_eq!(root.prefix().prefix(), prefix);
    assert_eq!(root.prefix().size_width(), size_width);
    let entries = root
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    if slack > 0 && slack < layout.prefix_len() {
        let Some(MessageRecordEntry::Gap(gap)) = entries.last() else {
            panic!("expected trailing gap for {slack}-byte slack, got {entries:?}");
        };
        assert_eq!(gap.bytes(), vec![0u8; slack]);
    }
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, HeaderFlags::default())]
#[case::tracked(TRACKED, TRACKED_FLAGS)]
fn continued_chunk_zero_and_continuation_chunk_round_trip_through_v2_chain_reader(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
    #[values(false, true)] keep_dataspace_in_chunk_zero: bool,
) {
    let prefix = ObjectHeaderPrefix {
        layout,
        times: Some(SAMPLE_TIMES),
        attribute_phase_change: None,
    };
    let widths = FormatWidths::from_sizes(4, 4).unwrap();
    let dataspace = Message::new(RecordType::DATASPACE, &[2, 1, 0, 1, 10, 0, 0, 0])
        .with_flags(RecordFlags::NONE)
        .with_creation_order(1);
    let datatype = Message::new(RecordType::DATATYPE, &[0x11, 0x22, 0x33, 0x44])
        .with_flags(RecordFlags::CONSTANT)
        .with_creation_order(2);
    let attribute = Message::new(RecordType::ATTRIBUTE, &[0xaa, 0xbb, 0xcc])
        .with_flags(RecordFlags::NONE)
        .with_creation_order(3);

    let (chunk_zero_messages, continuation_messages) = if keep_dataspace_in_chunk_zero {
        (
            independent::message_records(slice::from_ref(&dataspace), flags),
            independent::message_records(&[datatype.clone(), attribute.clone()], flags),
        )
    } else {
        (
            Vec::new(),
            independent::message_records(
                &[dataspace.clone(), datatype.clone(), attribute.clone()],
                flags,
            ),
        )
    };

    let continuation_chunk =
        ObjectHeaderContinuationChunk::new(layout, widths, &continuation_messages).unwrap();
    let continuation_addr = RelativeAddress::new(512);
    let continuation_bytes = continuation_chunk.to_bytes().unwrap();
    let continuation =
        ObjectHeaderContinuation::new(continuation_addr, continuation_bytes.len().to_u64(), widths)
            .unwrap();
    let chunk_zero = ObjectHeaderContinuedChunkZero::with_minimum_len(
        prefix,
        widths,
        &chunk_zero_messages,
        continuation,
    )
    .unwrap();
    let chunk_zero_bytes = chunk_zero.to_bytes().unwrap();

    let mut image = vec![0u8; 512 + continuation_bytes.len()];
    image[128..128 + chunk_zero_bytes.len()].copy_from_slice(&chunk_zero_bytes);
    image[512..512 + continuation_bytes.len()].copy_from_slice(&continuation_bytes);

    let decoded = support::decode_v2_chain(&image, 128, widths);
    assert_eq!(decoded.messages.len(), 3);
    assert_eq!(decoded.messages[0].msg_type, MessageType::DATASPACE);
    assert_eq!(decoded.messages[0].data, dataspace.data);
    assert_eq!(decoded.messages[1].msg_type, MessageType::DATATYPE);
    assert_eq!(decoded.messages[1].data, datatype.data);
    assert_eq!(decoded.messages[2].msg_type, MessageType::ATTRIBUTE);
    assert_eq!(decoded.messages[2].data, attribute.data);
}

#[rstest]
#[case::untracked_no_slack(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    HeaderFlags::default(),
    0
)]
#[case::untracked_gap(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    HeaderFlags::default(),
    3
)]
#[case::untracked_nil(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    HeaderFlags::default(),
    16
)]
#[case::tracked_gap(TRACKED, TRACKED_FLAGS, 5)]
#[case::tracked_nil(TRACKED, TRACKED_FLAGS, 20)]
fn continuation_only_switch_range_patches_existing_chunk_zero_byte_for_byte(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
    #[case] slack: usize,
    #[values(None, Some(SAMPLE_TIMES))] times: Option<ObjectTimes>,
    #[values(false, true)] keep_dataspace: bool,
) {
    let prefix = ObjectHeaderPrefix {
        layout,
        times,
        attribute_phase_change: None,
    };
    let widths = FormatWidths::EIGHT;
    let retained = if keep_dataspace {
        independent::message_record(
            &Message::new(RecordType::DATASPACE, &[2, 1, 0, 1, 10, 0, 0, 0]),
            flags,
        )
    } else {
        Vec::new()
    };
    let min_len =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, retained.len()).unwrap();
    let chunk_len = (min_len + slack).to_u64();

    let old_cont = ObjectHeaderContinuation::new(RelativeAddress::new(513), 80, widths).unwrap();
    let new_cont = ObjectHeaderContinuation::new(RelativeAddress::new(2_050), 144, widths).unwrap();
    let old_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix, widths, chunk_len, &retained, old_cont,
    )
    .unwrap();
    let old_bytes = old_chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let new_chunk_zero = ObjectHeaderContinuedChunkZero::new(
        prefix,
        widths,
        previous.prefix().size_width(),
        chunk_len,
        &retained,
        new_cont,
    )
    .unwrap();
    let mut new_bytes = vec![0u8; new_chunk_zero.encoded_len()];
    let switch = new_chunk_zero
        .encode_switch_into(previous, &mut new_bytes)
        .unwrap();
    assert_eq!(switch, new_chunk_zero.continuation_switch_range());
    let expected_len = ObjectHeaderContinuation::body_len(widths)
        + if slack < layout.prefix_len() {
            slack
        } else {
            0
        }
        + CHECKSUM_LEN;
    assert_eq!(switch.len(), expected_len);
    assert_eq!(switch.end, new_bytes.len());
    assert_eq!(new_chunk_zero.continuation_body_range().start, switch.start);

    let mut patched = old_bytes.clone();
    patched[switch.clone()].copy_from_slice(&new_bytes[switch]);
    assert_eq!(patched, new_bytes);
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();
    assert_eq!(root.prefix().prefix(), prefix);
}

#[rstest]
#[case::access_changed(SAMPLE_TIMES.with_access(101), 6)]
#[case::touched_modification_and_change(SAMPLE_TIMES.with_modification(501).with_change(501), 10)]
#[case::change_only(SAMPLE_TIMES.with_change(501), 14)]
#[case::birth_only(SAMPLE_TIMES.with_birth(501), 18)]
fn timestamp_update_switch_range_starts_at_first_mutated_time_byte(
    #[case] updated_times: ObjectTimes,
    #[case] expected_start: usize,
    #[values(false, true)] keep_dataspace: bool,
) {
    let old_prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        times: Some(SAMPLE_TIMES),
        attribute_phase_change: Some(SAMPLE_PHASE),
    };
    let new_prefix = ObjectHeaderPrefix {
        times: Some(updated_times),
        ..old_prefix
    };
    let widths = FormatWidths::EIGHT;
    let retained = if keep_dataspace {
        independent::message_record(
            &Message::new(RecordType::DATASPACE, &[2, 1, 0, 1, 4, 0, 0, 0]),
            HeaderFlags::default(),
        )
    } else {
        Vec::new()
    };
    let chunk_len =
        (ObjectHeaderContinuedChunkZero::minimum_chunk_len(old_prefix, widths, retained.len())
            .unwrap()
            + 12)
            .to_u64();

    let old_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        old_prefix,
        widths,
        chunk_len,
        &retained,
        ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap(),
    )
    .unwrap();
    let old_bytes = old_chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let new_chunk_zero = ObjectHeaderContinuedChunkZero::new(
        new_prefix,
        widths,
        previous.prefix().size_width(),
        chunk_len,
        &retained,
        ObjectHeaderContinuation::new(RelativeAddress::new(1_024), 96, widths).unwrap(),
    )
    .unwrap();
    let mut new_bytes = vec![0u8; new_chunk_zero.encoded_len()];
    let switch = new_chunk_zero
        .encode_switch_into(previous, &mut new_bytes)
        .unwrap();
    assert_eq!(switch, expected_start..new_bytes.len());

    let mut patched = old_bytes.clone();
    patched[switch.clone()].copy_from_slice(&new_bytes[switch]);
    assert_eq!(patched, new_bytes);
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();
    assert_eq!(root.prefix().prefix(), new_prefix);
}

#[test]
fn retained_dataspace_update_switch_range_starts_at_mutated_dataspace_byte() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let widths = FormatWidths::EIGHT;
    let old_dataspace = independent::message_record(
        &Message::new(RecordType::DATASPACE, &[2, 1, 0, 1, 4, 0, 0, 0]),
        HeaderFlags::default(),
    );
    let new_dataspace = RecordSplice::first(prefix.layout, &old_dataspace, MessageType::DATASPACE)
        .unwrap()
        .unwrap()
        .replace_body(&[2, 1, 0, 1, 8, 0, 0, 0])
        .unwrap();
    let chunk_len =
        (ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, old_dataspace.len())
            .unwrap()
            + 16)
            .to_u64();

    let old_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        chunk_len,
        &old_dataspace,
        ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap(),
    )
    .unwrap();
    let old_bytes = old_chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let new_chunk_zero = ObjectHeaderContinuedChunkZero::new(
        prefix,
        widths,
        previous.prefix().size_width(),
        chunk_len,
        &new_dataspace,
        ObjectHeaderContinuation::new(RelativeAddress::new(1_024), 128, widths).unwrap(),
    )
    .unwrap();
    let mut new_bytes = vec![0u8; new_chunk_zero.encoded_len()];
    let switch = new_chunk_zero
        .encode_switch_into(previous, &mut new_bytes)
        .unwrap();
    let retained_range = new_chunk_zero.retained_records_range();
    assert_eq!(
        retained_range,
        previous.prefix().consumed()..previous.prefix().consumed() + new_dataspace.len()
    );
    assert_eq!(
        switch,
        retained_range.start + prefix.layout.prefix_len() + 4..new_bytes.len()
    );

    let mut patched = old_bytes.clone();
    patched[switch.clone()].copy_from_slice(&new_bytes[switch]);
    assert_eq!(patched, new_bytes);
    ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();
}

#[test]
fn non_canonical_previous_chunk_layouts_produce_exact_valid_switch_ranges() {
    let widths = FormatWidths::EIGHT;
    let raw_widths = Widths::EIGHT;

    let cont_before_nil = independent::Header::new()
        .message(Message::continuation(512, 64, raw_widths))
        .message(Message::nil(12))
        .build();
    assert_non_canonical_switch(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &cont_before_nil,
        &[],
    );

    let multiple_nils = independent::Header::new()
        .message(Message::nil(4))
        .message(Message::nil(4))
        .message(Message::continuation(512, 64, raw_widths))
        .build();
    assert_non_canonical_switch(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &multiple_nils,
        &[],
    );

    let nonzero_nil = independent::Header::new()
        .message(Message::new(RecordType::NIL, &[0xaa; 12]))
        .message(Message::continuation(512, 64, raw_widths))
        .build();
    assert_non_canonical_switch(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &nonzero_nil,
        &[],
    );

    let tracked_prefix = ObjectHeaderPrefix::with_layout(TRACKED);
    let nonzero_creation_order = independent::Header::new()
        .flags(TRACKED_FLAGS)
        .message(Message::nil(8))
        .message(Message::continuation(512, 64, raw_widths).with_creation_order(7))
        .build();
    assert_non_canonical_switch(tracked_prefix, widths, &nonzero_creation_order, &[]);

    let dataspace_msg = Message::new(RecordType::DATASPACE, &[2, 1, 0, 1, 4, 0, 0, 0]);
    let nil_before_dataspace = independent::Header::new()
        .message(Message::nil(8))
        .message(dataspace_msg.clone())
        .message(Message::continuation(512, 64, raw_widths))
        .build();
    let kept_dataspace = independent::message_record(&dataspace_msg, HeaderFlags::default());
    assert_non_canonical_switch(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &nil_before_dataspace,
        &kept_dataspace,
    );
}

#[test]
fn identical_chunk_zero_switch_produces_empty_range() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let widths = FormatWidths::EIGHT;
    let chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        48,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap(),
    )
    .unwrap();
    let old_bytes = chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let mut encoded = vec![0u8; chunk_zero.encoded_len()];
    let switch = chunk_zero
        .encode_switch_into(previous, &mut encoded)
        .unwrap();
    assert_eq!(switch, encoded.len()..encoded.len());
    assert_eq!(encoded, old_bytes);
}

#[test]
fn shrinking_first_split_switch_range_covers_size_or_flags_fields() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let widths = FormatWidths::EIGHT;

    let same_width_old = prefix.encode_header(&[0u8; 80]);
    let (same_width_prev, _) = ObjectHeaderRootChunk::parse_prefix(&same_width_old).unwrap();
    assert_eq!(same_width_prev.prefix().size_width(), UintWidth::One);
    let shrunk = ObjectHeaderContinuedChunkZero::with_minimum_len(
        prefix,
        widths,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap(),
    )
    .unwrap();
    let mut shrunk_bytes = vec![0u8; shrunk.encoded_len()];
    let switch = shrunk
        .encode_switch_into(same_width_prev, &mut shrunk_bytes)
        .unwrap();
    assert_eq!(switch, 6..shrunk_bytes.len());
    let mut patched = same_width_old[..shrunk_bytes.len()].to_vec();
    patched[switch.clone()].copy_from_slice(&shrunk_bytes[switch]);
    assert_eq!(patched, shrunk_bytes);
    ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();

    let wide_old = prefix.encode_header(&[0u8; 300]);
    let (wide_prev, _) = ObjectHeaderRootChunk::parse_prefix(&wide_old).unwrap();
    assert_eq!(wide_prev.prefix().size_width(), UintWidth::Two);
    let switch = shrunk
        .encode_switch_into(wide_prev, &mut shrunk_bytes)
        .unwrap();
    assert_eq!(switch, 5..shrunk_bytes.len());
    let mut patched = wide_old[..shrunk_bytes.len()].to_vec();
    patched[switch.clone()].copy_from_slice(&shrunk_bytes[switch]);
    assert_eq!(patched, shrunk_bytes);
    ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();
}

#[test]
fn encode_switch_into_rejects_chunk_zero_longer_than_previous_chunk_and_short_output() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let widths = FormatWidths::EIGHT;
    let old_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        48,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap(),
    )
    .unwrap();
    let old_bytes = old_chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let larger_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        64,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(1_024), 64, widths).unwrap(),
    )
    .unwrap();
    let mut output = vec![0xa5; 64];
    assert_eq!(
        larger_chunk_zero
            .encode_switch_into(previous, &mut output)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: 64,
        }
    );
    assert_eq!(output, vec![0xa5; 64]);

    let mut short_output = vec![0x5a; 47];
    assert_eq!(
        old_chunk_zero
            .encode_switch_into(previous, &mut short_output)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 48,
            available: 47,
        }
    );
    assert_eq!(short_output, vec![0x5a; 47]);
}

#[test]
fn chunk_zero_switch_physical_range_checks_single_sector_containment() {
    let prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        times: Some(SAMPLE_TIMES),
        attribute_phase_change: None,
    };
    let widths = FormatWidths::EIGHT;
    let chunk_len = 80;
    let old_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        chunk_len,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(1_025), 64, widths).unwrap(),
    )
    .unwrap();
    let old_bytes = old_chunk_zero.to_bytes().unwrap();
    let (previous, _) = ObjectHeaderRootChunk::parse_prefix(&old_bytes).unwrap();

    let base = BaseAddress::new(100);
    let chunk_range = FileRange::from_relative(base, RelativeAddress::new(380), chunk_len).unwrap();
    assert_eq!(chunk_range.start(), PhysicalAddress::new(480));
    assert!(!chunk_range.within_single_physical_sector());

    let unchanged_times = ObjectHeaderContinuedChunkZero::new(
        prefix,
        widths,
        previous.prefix().size_width(),
        chunk_len,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(2_050), 96, widths).unwrap(),
    )
    .unwrap();
    let mut buf = [0u8; 80];
    let cont_switch = unchanged_times
        .encode_switch_into(previous, &mut buf)
        .unwrap();
    let cont_physical = ObjectHeaderContinuedChunkZero::switch_physical_range(
        chunk_range.start(),
        cont_switch.clone(),
    )
    .unwrap();
    assert_eq!(
        cont_physical,
        FileRange::new(PhysicalAddress::new(540), 20).unwrap()
    );
    assert!(cont_physical.within_single_physical_sector());

    let touched_prefix = ObjectHeaderPrefix {
        times: Some(SAMPLE_TIMES.with_modification(999).with_change(999)),
        ..prefix
    };
    let timed = ObjectHeaderContinuedChunkZero::new(
        touched_prefix,
        widths,
        previous.prefix().size_width(),
        chunk_len,
        &[],
        ObjectHeaderContinuation::new(RelativeAddress::new(2_050), 96, widths).unwrap(),
    )
    .unwrap();
    let timed_switch = timed.encode_switch_into(previous, &mut buf).unwrap();
    let timed_physical =
        ObjectHeaderContinuedChunkZero::switch_physical_range(chunk_range.start(), timed_switch)
            .unwrap();
    assert_eq!(
        timed_physical,
        FileRange::new(PhysicalAddress::new(490), 70).unwrap()
    );
    assert!(!timed_physical.within_single_physical_sector());

    assert_eq!(
        ObjectHeaderContinuedChunkZero::switch_physical_range(
            PhysicalAddress::new(u64::MAX),
            cont_switch,
        )
        .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 60,
        }
    );
}

#[test]
fn continued_chunk_zero_rejects_undersized_oversized_and_invalid_continuation_inputs() {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let widths = FormatWidths::EIGHT;
    let valid_cont = ObjectHeaderContinuation::new(RelativeAddress::new(512), 64, widths).unwrap();

    assert_eq!(
        ObjectHeaderContinuedChunkZero::new(prefix, widths, UintWidth::One, 30, &[], valid_cont)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: 30,
        }
    );
    assert_eq!(
        ObjectHeaderContinuedChunkZero::new(prefix, widths, UintWidth::One, 267, &[], valid_cont)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: 267,
        }
    );
    let oversized_slack = prefix.layout.prefix_len() + OBJECT_HEADER_MESSAGE_MAX + 1;
    let oversized_len = (14 + 20 + oversized_slack).to_u64();
    assert_eq!(
        ObjectHeaderContinuedChunkZero::new(
            prefix,
            widths,
            UintWidth::Four,
            oversized_len,
            &[],
            valid_cont,
        )
        .unwrap_err(),
        FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::NIL.to_u16(),
            size: OBJECT_HEADER_MESSAGE_MAX + 1,
        }
    );
    let short_cont = ObjectHeaderContinuation::new(RelativeAddress::new(512), 7, widths).unwrap();
    assert_eq!(
        ObjectHeaderContinuedChunkZero::with_minimum_len(prefix, widths, &[], short_cont)
            .unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength {
            index: 1,
            length: 7,
        }
    );
    let narrow_widths = FormatWidths::from_sizes(2, 2).unwrap();
    let wide_cont =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1_0000), 64, widths).unwrap();
    assert_eq!(
        ObjectHeaderContinuedChunkZero::with_minimum_len(prefix, narrow_widths, &[], wide_cont)
            .unwrap_err(),
        FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        }
    );
}

fn assert_non_canonical_switch(
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    old_bytes: &[u8],
    retained_messages: &[u8],
) {
    let (previous, consumed) = ObjectHeaderRootChunk::parse_prefix(old_bytes).unwrap();
    assert_eq!(consumed, old_bytes.len());

    let new_chunk_zero = ObjectHeaderContinuedChunkZero::new(
        prefix,
        widths,
        previous.prefix().size_width(),
        old_bytes.len().to_u64(),
        retained_messages,
        ObjectHeaderContinuation::new(RelativeAddress::new(2_048), 96, widths).unwrap(),
    )
    .unwrap();
    let mut new_bytes = vec![0u8; new_chunk_zero.encoded_len()];
    let switch = new_chunk_zero
        .encode_switch_into(previous, &mut new_bytes)
        .unwrap();
    assert!(switch.start < new_chunk_zero.continuation_switch_range().start);
    assert_eq!(switch.end, new_bytes.len());

    let mut patched = old_bytes.to_vec();
    patched[switch.clone()].copy_from_slice(&new_bytes[switch]);
    assert_eq!(patched, new_bytes);
    ObjectHeaderRootChunk::parse_prefix(&patched).unwrap();
}

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(100)
    .with_modification(200)
    .with_change(300)
    .with_birth(400);

const SAMPLE_PHASE: AttributePhaseChange = AttributePhaseChange {
    max_compact: 12,
    min_dense: 8,
};

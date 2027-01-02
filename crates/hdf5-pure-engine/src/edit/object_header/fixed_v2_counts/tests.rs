use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectReferenceCountIssue;
use hdf5_pure_format::__private::ObjectTimes;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageFlags as TestFlags, MessageType as RecordType};
use test_util::widths::Widths;

use super::{
    V2ObjectRevisionPlan, V2ObjectRevisionSpec, V2ReferenceCountError, V2ReferenceCountTransition,
};
use crate::edit::object_header::fixed_v2::ChunkZeroRetention;
use crate::edit::object_header::reference_count::HeaderCountError;
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::error::Error;
use crate::source::BytesSource;

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(100)
    .with_modification(200)
    .with_change(300)
    .with_birth(400);

fn build_chunks(
    root_rel: u64,
    widths: FormatWidths,
    root_bytes: &[u8],
    extra: &[(u64, &[u8])],
) -> Vec<OhChunk> {
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let root_phys = addresses
        .to_physical(RelativeAddress::new(root_rel))
        .unwrap();
    let mut total_len = usize::try_from(root_phys.get()).unwrap() + root_bytes.len();
    for &(rel, bytes) in extra {
        let phys = addresses.to_physical(RelativeAddress::new(rel)).unwrap();
        total_len = total_len.max(usize::try_from(phys.get()).unwrap() + bytes.len());
    }
    let mut image = vec![0u8; total_len];
    let start = usize::try_from(root_phys.get()).unwrap();
    image[start..start + root_bytes.len()].copy_from_slice(root_bytes);
    for &(rel, bytes) in extra {
        let phys = usize::try_from(
            addresses
                .to_physical(RelativeAddress::new(rel))
                .unwrap()
                .get(),
        )
        .unwrap();
        image[phys..phys + bytes.len()].copy_from_slice(bytes);
    }
    object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths).unwrap()
}

fn region_with_records(
    widths: FormatWidths,
    props: ObjectHeaderPrefix,
    messages: &[(MessageType, &[u8])],
) -> OhRegion {
    let mut region = OhRegion::empty(widths, props);
    for &(msg_type, body) in messages {
        region
            .push_raw_record(msg_type, MessageFlags::NONE, 0, body)
            .unwrap();
    }
    region
}

#[rstest]
#[case::increment_one_to_two(1, 1, 0, 2, 2)]
#[case::increment_two_to_three(2, 1, 0, 3, 3)]
#[case::increment_one_to_five(1, 4, 0, 5, 5)]
#[case::decrement_two_to_one(2, 0, 1, 2, 1)]
#[case::decrement_three_to_two(3, 0, 1, 3, 2)]
#[case::decrement_five_to_one(5, 0, 4, 5, 1)]
#[case::combined_same_net(1, 1, 1, 2, 1)]
#[case::combined_growing(2, 3, 1, 5, 4)]
#[case::combined_shrinking(5, 1, 4, 6, 2)]
#[case::unchanged_zero(1, 0, 0, 1, 1)]
fn transition_compute_tracks_stored_peak_and_final_counts(
    #[case] stored: u32,
    #[case] increment: u32,
    #[case] decrement: u32,
    #[case] expected_peak: u32,
    #[case] expected_final: u32,
) {
    let transition = V2ReferenceCountTransition::compute(stored, increment, decrement).unwrap();
    assert_eq!(transition.stored().get(), stored);
    assert_eq!(transition.peak().get(), expected_peak);
    assert_eq!(transition.final_count().get(), expected_final);
}

#[rstest]
#[case::zero_plus_one(0, 1, 0)]
#[case::zero_plus_two_minus_one(0, 2, 1)]
#[case::zero_minus_one(0, 0, 1)]
#[case::zero_unchanged(0, 0, 0)]
fn transition_compute_rejects_zero_stored_count(
    #[case] stored: u32,
    #[case] increment: u32,
    #[case] decrement: u32,
) {
    let err = V2ReferenceCountTransition::compute(stored, increment, decrement).unwrap_err();
    assert!(
        matches!(err, V2ReferenceCountError::ZeroStoredCount),
        "{err:?}"
    );
    let mapped: Error = err.into();
    let Error::EditUnsupported(reason) = mapped else {
        panic!("expected EditUnsupported, got {mapped:?}");
    };
    assert_eq!(reason, "object header has a zero stored reference count");
}

#[rstest]
#[case::max_plus_one(u32::MAX, 1, 0)]
#[case::near_max_plus_two(u32::MAX - 1, 2, 0)]
#[case::max_plus_one_then_minus_one(u32::MAX, 1, 1)]
fn transition_compute_rejects_u32_overflow(
    #[case] stored: u32,
    #[case] increment: u32,
    #[case] decrement: u32,
) {
    let err = V2ReferenceCountTransition::compute(stored, increment, decrement).unwrap_err();
    assert!(
        matches!(
            err,
            V2ReferenceCountError::Overflow {
                stored: actual_stored,
                increment: actual_inc,
            } if actual_stored == stored && actual_inc == increment
        ),
        "{err:?}"
    );
    let mapped: Error = err.into();
    let Error::EditUnsupported(reason) = mapped else {
        panic!("expected EditUnsupported, got {mapped:?}");
    };
    assert_eq!(
        reason,
        "the planned reference count does not fit its stored field"
    );
}

#[rstest]
#[case::one_minus_one(1, 0, 1, 1)]
#[case::two_minus_two(2, 0, 2, 2)]
#[case::two_minus_three(2, 0, 3, 2)]
#[case::one_plus_one_minus_two(1, 1, 2, 2)]
fn transition_compute_rejects_underflow_below_one(
    #[case] stored: u32,
    #[case] increment: u32,
    #[case] decrement: u32,
    #[case] expected_peak: u32,
) {
    let err = V2ReferenceCountTransition::compute(stored, increment, decrement).unwrap_err();
    assert!(
        matches!(
            err,
            V2ReferenceCountError::Underflow {
                peak,
                decrement: actual_dec,
            } if peak == expected_peak && actual_dec == decrement
        ),
        "{err:?}"
    );
    let mapped: Error = err.into();
    let Error::EditUnsupported(reason) = mapped else {
        panic!("expected EditUnsupported, got {mapped:?}");
    };
    assert_eq!(reason, "the planned reference count drops below one");
}

#[test]
fn plan_rejects_overflow_underflow_and_unusable_count_messages_in_phase_zero() {
    let widths = FormatWidths::EIGHT;

    let max_header = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::reference_count(u32::MAX))
        .build();
    let max_chunks = build_chunks(64, widths, &max_header, &[]);
    let overflow = V2ObjectRevisionPlan::plan(
        max_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(
            overflow,
            V2ReferenceCountError::Overflow {
                stored: u32::MAX,
                increment: 1
            }
        ),
        "{overflow:?}"
    );

    let implicit_one_header = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .build();
    let one_chunks = build_chunks(64, widths, &implicit_one_header, &[]);
    let underflow = V2ObjectRevisionPlan::plan(
        one_chunks,
        widths,
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(
            underflow,
            V2ReferenceCountError::Underflow {
                peak: 1,
                decrement: 1
            }
        ),
        "{underflow:?}"
    );

    let repeated_header = independent::Header::new()
        .message(Message::reference_count(2))
        .message(Message::reference_count(2))
        .build();
    let repeated_chunks = build_chunks(64, widths, &repeated_header, &[]);
    let repeated_err = V2ObjectRevisionPlan::plan(
        repeated_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(
            repeated_err,
            V2ReferenceCountError::HeaderCount(HeaderCountError::Ambiguous)
        ),
        "{repeated_err:?}"
    );

    let shared_header = independent::Header::new()
        .message(Message::reference_count(2).with_flags(TestFlags::SHARED))
        .build();
    let shared_chunks = build_chunks(64, widths, &shared_header, &[]);
    let shared_err = V2ObjectRevisionPlan::plan(
        shared_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(
            shared_err,
            V2ReferenceCountError::HeaderCount(HeaderCountError::Unsupported(
                ObjectReferenceCountIssue::Shared
            ))
        ),
        "{shared_err:?}"
    );

    let zero_header = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::reference_count(0))
        .build();
    for spec in [
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        V2ObjectRevisionSpec::default()
            .with_increment(2)
            .with_decrement(1),
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
    ] {
        let zero_chunks = build_chunks(64, widths, &zero_header, &[]);
        let zero_err = V2ObjectRevisionPlan::plan(
            zero_chunks,
            widths,
            spec,
            ChunkZeroRetention::None,
            TimestampUpdate::Preserve,
        )
        .unwrap_err();
        assert!(
            matches!(zero_err, V2ReferenceCountError::ZeroStoredCount),
            "{zero_err:?}"
        );
    }
}

#[rstest]
#[case::explicit_zero(vec![Message::reference_count(0)])]
#[case::shared(vec![Message::reference_count(2).with_flags(TestFlags::SHARED)])]
#[case::unsupported_version(vec![Message::new(RecordType::OBJECT_REFERENCE_COUNT, &[1, 2, 0, 0, 0])])]
#[case::repeated(vec![Message::reference_count(2), Message::reference_count(2)])]
fn plan_without_count_changes_skips_untouched_count_inspection(#[case] count_msgs: Vec<Message>) {
    let widths = FormatWidths::EIGHT;
    let mut header_builder = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::new(RecordType::ATTRIBUTE, &[2; 16]))
        .message(Message::nil(32));
    for msg in count_msgs {
        header_builder = header_builder.message(msg);
    }
    let root = header_builder.build();
    let chunks = build_chunks(64, widths, &root, &[]);
    let props = chunks[0].props();

    let stage_3b = region_with_records(
        widths,
        props,
        &[
            (MessageType::DATATYPE, &[1; 16]),
            (MessageType::ATTRIBUTE, &[3; 16]),
        ],
    );
    let stage_3c = region_with_records(
        widths,
        props,
        &[
            (MessageType::DATATYPE, &[1; 16]),
            (MessageType::ATTRIBUTE, &[4; 16]),
        ],
    );
    let outcome = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(stage_3b)
            .with_stage_3c(stage_3c),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2ObjectRevisionPlan::Ready(prepared) = outcome else {
        panic!("expected Ready plan when counts do not change, got {outcome:?}");
    };
    assert_eq!(prepared.counts(), None);
    assert_eq!(prepared.stage_count(), 2);
    assert!(prepared.all_stages_in_place());
}

#[test]
fn plan_stage_3b_and_3d_reads_stored_count_directly_across_chunks() {
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::new(RecordType::ATTRIBUTE, &[2; 16]),
            Message::reference_count(2),
            Message::nil(16),
        ],
        HeaderFlags::default(),
    );
    let root = independent::Header::new()
        .message(Message::continuation(
            continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(
        64,
        widths,
        &root,
        &[(continuation_rel, &continuation_bytes)],
    );
    let stage_3b = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::ATTRIBUTE, &[9; 16]),
        ],
    );
    let outcome = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(stage_3b)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2ObjectRevisionPlan::Ready(prepared) = outcome else {
        panic!("expected Ready 3b+3d plan, got {outcome:?}");
    };
    assert_eq!(
        prepared.counts(),
        Some(V2ReferenceCountTransition::compute(2, 0, 1).unwrap())
    );
    assert_eq!(prepared.stage_count(), 2);
    assert!(prepared.all_stages_in_place());

    let zero_continuation = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::reference_count(0),
        ],
        HeaderFlags::default(),
    );
    let zero_root = independent::Header::new()
        .message(Message::continuation(
            continuation_rel,
            zero_continuation.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let zero_chunks = build_chunks(
        64,
        widths,
        &zero_root,
        &[(continuation_rel, &zero_continuation)],
    );
    let stage_3b_zero = region_with_records(
        widths,
        zero_chunks[0].props(),
        &[(MessageType::DATATYPE, &[1; 8])],
    );
    let err = V2ObjectRevisionPlan::plan(
        zero_chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(stage_3b_zero)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(err, V2ReferenceCountError::ZeroStoredCount),
        "{err:?}"
    );
}

#[test]
fn plan_reports_undersized_first_block_for_increment_overflowing_chunk_zero() {
    let widths = FormatWidths::EIGHT;
    let small_root = independent::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &[0u8; 8]))
        .build();
    let chunks = build_chunks(64, widths, &small_root, &[]);
    let expected_span = chunks[0].span;
    let expected_min =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(chunks[0].props(), widths, 0).unwrap()
            as u64;
    assert!(expected_span.length() < expected_min);

    let outcome = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2ObjectRevisionPlan::UndersizedFirstBlock {
        span,
        minimum_chunk_zero_len,
    } = outcome
    else {
        panic!("expected UndersizedFirstBlock, got {outcome:?}");
    };
    assert_eq!(span, expected_span);
    assert_eq!(minimum_chunk_zero_len, expected_min);
}

#[test]
fn multi_stage_in_place_plan_keeps_all_three_stages_in_place_on_single_sector_chunk() {
    let widths = FormatWidths::EIGHT;
    let root = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::new(RecordType::ATTRIBUTE, &[2; 16]))
        .message(Message::nil(32))
        .build();
    let chunks = build_chunks(64, widths, &root, &[]);
    assert!(chunks[0].span.within_single_physical_sector());

    let stage_3b = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 16]),
            (MessageType::ATTRIBUTE, &[9; 16]),
        ],
    );
    let outcome = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(1)
            .with_stage_3b(stage_3b)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    let V2ObjectRevisionPlan::Ready(prepared) = outcome else {
        panic!("expected Ready plan, got {outcome:?}");
    };
    assert_eq!(
        prepared.counts(),
        Some(V2ReferenceCountTransition::compute(1, 1, 1).unwrap())
    );
    assert_eq!(prepared.stage_count(), 3);
    assert!(prepared.all_stages_in_place());
}

#[test]
fn multi_stage_split_timestamped_header_updates_root_timestamp_once_and_keeps_all_stages_in_place()
{
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::new(RecordType::ATTRIBUTE, &[2; 16]),
            Message::nil(24),
        ],
        HeaderFlags::default(),
    );
    let root = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::continuation(
            continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(
        64,
        widths,
        &root,
        &[(continuation_rel, &continuation_bytes)],
    );

    let stage_3b = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::ATTRIBUTE, &[7; 16]),
        ],
    );
    let outcome = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(2)
            .with_stage_3b(stage_3b)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(1_500),
    )
    .unwrap();
    let V2ObjectRevisionPlan::Ready(prepared) = outcome else {
        panic!("expected Ready plan, got {outcome:?}");
    };
    let counts = prepared.counts().unwrap();
    assert_eq!(counts.peak().get(), 3);
    assert_eq!(counts.final_count().get(), 2);
    assert_eq!(prepared.stage_count(), 3);
    assert!(prepared.all_stages_in_place());
}

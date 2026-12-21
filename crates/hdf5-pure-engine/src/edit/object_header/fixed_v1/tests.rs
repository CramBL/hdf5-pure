use alloc::vec;
use alloc::vec::Vec;
use core::slice;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{Dataspace, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::write::{self, HeaderMessageV1};
use hdf5_pure_format::__private::{
    DecodeFrame, Encode, FormatWidths, MessageFlags, ObjectHeaderContinuation,
    ObjectHeaderV1ContinuationChunk, ObjectHeaderV1ContinuedChunkZero,
    ObjectHeaderV1ReferenceCountPatch, ObjectHeaderV1RootBlock, ObjectHeaderV1RootChunk,
};

use super::*;
use crate::edit::object_header::OhRegion;

const OBJECT_COMMENT: MessageType = MessageType::from_u16(0x000D);

fn make_v1_region(widths: FormatWidths, messages: &[(MessageType, &[u8])]) -> OhRegion {
    let mut region = OhRegion::empty_v1(widths);
    for &(msg_type, body) in messages {
        region
            .push_raw_record(msg_type, MessageFlags::NONE, 0, body)
            .unwrap();
    }
    region
}

fn make_single_chunk(
    start: u64,
    reference_count: u32,
    chunk_len: u64,
    region: &OhRegion,
) -> OhV1Chunk {
    let block = ObjectHeaderV1RootBlock::new(reference_count, chunk_len, region).unwrap();
    let bytes = block.to_bytes().unwrap();
    OhV1Chunk::from_root_bytes(
        FileRange::new(PhysicalAddress::new(start), bytes.len() as u64).unwrap(),
        bytes,
    )
    .unwrap()
}

#[test]
fn single_sector_v1_root_option_a_updates_in_place_and_skips_noop() {
    let widths = FormatWidths::EIGHT;
    let initial = make_v1_region(widths, &[(MessageType::DATA_LAYOUT, &[3, 0, 2, 0, 1, 2])]);
    let root = make_single_chunk(64, 1, 96, &initial);

    let same = V1HeaderUpdatePlan::plan(
        slice::from_ref(&root),
        &initial,
        1,
        ChunkZeroRetention::None,
    )
    .unwrap();
    let V1HeaderUpdatePlan::Ready(PreparedV1HeaderUpdate::InPlace(None)) = same else {
        panic!("expected zero-write no-op Option A, got {same:?}");
    };

    let updated = make_v1_region(
        widths,
        &[
            (MessageType::DATA_LAYOUT, &[3, 0, 4, 0, 9, 8, 7, 6]),
            (MessageType::NIL, &[]),
            (OBJECT_COMMENT, b"hello\0"),
        ],
    );
    let plan = V1HeaderUpdatePlan::plan(
        slice::from_ref(&root),
        &updated,
        1,
        ChunkZeroRetention::None,
    )
    .unwrap();
    let V1HeaderUpdatePlan::Ready(PreparedV1HeaderUpdate::InPlace(Some(write))) = plan else {
        panic!("expected single-sector Option A write, got {plan:?}");
    };
    assert!(write.range().within_single_physical_sector());
    let patched = root
        .with_patched_range(write.range().start(), write.bytes())
        .unwrap();
    let parsed = ObjectHeaderV1RootChunk::decode_frame(patched.raw_bytes(), ()).unwrap();
    assert_eq!(parsed.prefix().reference_count(), 1);
    assert_eq!(parsed.prefix().message_count(), 3);
}

#[test]
fn split_v1_continuation_chunk_in_place_requires_matching_message_count_and_falls_back_otherwise() {
    let widths = FormatWidths::EIGHT;
    let continuation_initial = make_v1_region(
        widths,
        &[
            (OBJECT_COMMENT, b"alpha\0"),
            (MessageType::DATA_LAYOUT, &[3, 0, 2, 0, 1, 2]),
        ],
    );
    let continuation_chunk_fmt =
        ObjectHeaderV1ContinuationChunk::with_length(widths, 96, &continuation_initial).unwrap();
    let continuation_bytes = continuation_chunk_fmt.to_bytes().unwrap();
    let continuation_span =
        FileRange::new(PhysicalAddress::new(256), continuation_bytes.len() as u64).unwrap();
    let continuation_chunk =
        OhV1Chunk::from_continuation_bytes(continuation_span, continuation_bytes).unwrap();

    let continuation = ObjectHeaderContinuation::new(
        RelativeAddress::new(continuation_span.start().get()),
        continuation_span.length(),
        widths,
    )
    .unwrap();
    let chunk_zero = ObjectHeaderV1ContinuedChunkZero::with_minimum_len(
        1,
        widths,
        &[],
        continuation,
        continuation_chunk_fmt.message_count(),
    )
    .unwrap();
    let chunk_zero_bytes = chunk_zero.to_bytes().unwrap();
    let root_chunk = OhV1Chunk::from_root_bytes(
        FileRange::new(PhysicalAddress::new(64), chunk_zero_bytes.len() as u64).unwrap(),
        chunk_zero_bytes,
    )
    .unwrap();

    let same_count_updated = make_v1_region(
        widths,
        &[
            (OBJECT_COMMENT, b"bravo\0"),
            (MessageType::DATA_LAYOUT, &[3, 0, 4, 0, 9, 8, 7, 6]),
        ],
    );
    let plan = V1HeaderUpdatePlan::plan(
        &[root_chunk.clone(), continuation_chunk.clone()],
        &same_count_updated,
        1,
        ChunkZeroRetention::None,
    )
    .unwrap();
    let V1HeaderUpdatePlan::Ready(PreparedV1HeaderUpdate::InPlace(Some(write))) = plan else {
        panic!("expected continuation-chunk in-place write, got {plan:?}");
    };
    assert_eq!(write.range(), continuation_span);

    let extra_msg_updated = make_v1_region(
        widths,
        &[
            (OBJECT_COMMENT, b"bravo\0"),
            (MessageType::DATA_LAYOUT, &[3, 0, 4, 0, 9, 8, 7, 6]),
            (OBJECT_COMMENT, b"third\0"),
        ],
    );
    let fallback = V1HeaderUpdatePlan::plan(
        &[root_chunk, continuation_chunk],
        &extra_msg_updated,
        1,
        ChunkZeroRetention::None,
    )
    .unwrap();
    let V1HeaderUpdatePlan::Ready(PreparedV1HeaderUpdate::ContinuationSwitch(switch_plan)) =
        fallback
    else {
        panic!(
            "expected continuation switch when continuation chunk message count changes, got {fallback:?}"
        );
    };
    assert_eq!(switch_plan.superseded_continuations(), &[continuation_span]);
}

#[test]
fn v1_first_split_retains_dataspace_and_reclaims_straddling_tail() {
    let widths = FormatWidths::EIGHT;
    let ds = Dataspace::simple(vec![4], None).unwrap();
    let mut ds_body = Vec::new();
    let ds_msg = write::Dataspace::new(&ds, widths.lengths).unwrap();
    ds_body.resize(ds_msg.encoded_len(), 0);
    ds_msg.encode_into(&mut ds_body).unwrap();

    let mut initial = OhRegion::empty_v1(widths);
    initial
        .push_raw_record(MessageType::DATASPACE, MessageFlags::NONE, 0, &ds_body)
        .unwrap();
    initial
        .push_raw_record(OBJECT_COMMENT, MessageFlags::NONE, 0, &[b'a'; 64])
        .unwrap();
    let root = make_single_chunk(440, 1, 128, &initial);
    assert!(!root.span.within_single_physical_sector());

    let mut grown = initial.clone();
    grown
        .push_raw_record(OBJECT_COMMENT, MessageFlags::NONE, 0, &[b'b'; 80])
        .unwrap();
    let plan = V1HeaderUpdatePlan::plan(
        &[root],
        &grown,
        1,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
    )
    .unwrap();
    let V1HeaderUpdatePlan::Ready(PreparedV1HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch on straddling v1 split, got {plan:?}");
    };
    assert!(!switch_plan.retained_bytes.is_empty());
    assert!(switch_plan.chunk_zero_span.within_single_physical_sector());
    let tail = switch_plan
        .reclaimed_tail()
        .expect("tail should be reclaimed");
    assert_eq!(tail.start(), switch_plan.chunk_zero_span.end());
    assert_eq!(tail.end(), PhysicalAddress::new(440 + 128));
}

#[test]
fn v1_undersized_first_block_reports_minimum_chunk_zero_len() {
    let widths = FormatWidths::EIGHT;
    let initial = make_v1_region(widths, &[(OBJECT_COMMENT, b"hi\0")]);
    let root = make_single_chunk(64, 1, 32, &initial);
    let grown = make_v1_region(
        widths,
        &[
            (OBJECT_COMMENT, b"hi\0"),
            (OBJECT_COMMENT, b"bigger_record_exceeds_32_bytes\0"),
        ],
    );
    let plan = V1HeaderUpdatePlan::plan(&[root], &grown, 1, ChunkZeroRetention::None).unwrap();
    let expected_min =
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0).unwrap() as u64;
    let V1HeaderUpdatePlan::UndersizedFirstBlock {
        span,
        minimum_chunk_zero_len,
    } = plan
    else {
        panic!("expected UndersizedFirstBlock, got {plan:?}");
    };
    assert_eq!(span, FileRange::new(PhysicalAddress::new(64), 32).unwrap());
    assert_eq!(minimum_chunk_zero_len, expected_min);

    let rev_plan = V1ObjectRevisionPlan::plan(
        vec![make_single_chunk(64, 1, 32, &initial)],
        widths,
        V1ObjectRevisionSpec::default().with_stage_3b(grown),
        ChunkZeroRetention::None,
    )
    .unwrap();
    let V1ObjectRevisionPlan::UndersizedFirstBlock {
        span: rev_span,
        minimum_chunk_zero_len: rev_min,
    } = rev_plan
    else {
        panic!("expected UndersizedFirstBlock on revision plan, got {rev_plan:?}");
    };
    assert_eq!(
        rev_span,
        FileRange::new(PhysicalAddress::new(64), 32).unwrap()
    );
    assert_eq!(rev_min, expected_min);
}

#[test]
fn v1_revision_plan_validates_counts_and_keeps_stage_3a_3b_3d_coherent() {
    let widths = FormatWidths::EIGHT;
    let initial = make_v1_region(widths, &[(OBJECT_COMMENT, b"init\0")]);

    let zero_root = make_single_chunk(64, 0, 96, &initial);
    let zero_err = V1ObjectRevisionPlan::plan(
        vec![zero_root],
        widths,
        V1ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
    )
    .unwrap_err();
    assert!(matches!(zero_err, V2ReferenceCountError::ZeroStoredCount));

    let max_root = make_single_chunk(64, u32::MAX, 96, &initial);
    let overflow_err = V1ObjectRevisionPlan::plan(
        vec![max_root],
        widths,
        V1ObjectRevisionSpec::default().with_increment(1),
        ChunkZeroRetention::None,
    )
    .unwrap_err();
    assert!(matches!(
        overflow_err,
        V2ReferenceCountError::Overflow {
            stored: u32::MAX,
            increment: 1,
        }
    ));

    let one_root = make_single_chunk(64, 1, 96, &initial);
    let underflow_err = V1ObjectRevisionPlan::plan(
        vec![one_root],
        widths,
        V1ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
    )
    .unwrap_err();
    assert!(matches!(
        underflow_err,
        V2ReferenceCountError::Underflow {
            peak: 1,
            decrement: 1,
        }
    ));

    let root = make_single_chunk(64, 2, 96, &initial);
    let updated = make_v1_region(
        widths,
        &[(OBJECT_COMMENT, b"init\0"), (OBJECT_COMMENT, b"added\0")],
    );
    let revision = match V1ObjectRevisionPlan::plan(
        vec![root.clone()],
        widths,
        V1ObjectRevisionSpec::default()
            .with_increment(2)
            .with_stage_3b(updated)
            .with_decrement(1),
        ChunkZeroRetention::None,
    )
    .unwrap()
    {
        V1ObjectRevisionPlan::Ready(rev) => rev,
        other => panic!("expected Ready revision, got {other:?}"),
    };
    assert_eq!(
        revision.counts(),
        Some(V2ReferenceCountTransition::compute(2, 2, 1).unwrap())
    );
    assert!(revision.all_stages_in_place());

    let stage_3a = revision.stage_3a_write.as_ref().unwrap();
    let expected_3a = ObjectHeaderV1ReferenceCountPatch::for_chunk(root.span, 4).unwrap();
    assert_eq!(stage_3a.range(), expected_3a.range());
    assert_eq!(stage_3a.bytes(), expected_3a.bytes());

    let after_3a = root
        .with_patched_range(stage_3a.range().start(), stage_3a.bytes())
        .unwrap();
    let PlannedV1Stage::Ready {
        prepared: PreparedV1HeaderUpdate::InPlace(Some(stage_3b)),
        ..
    } = &revision.stages[0]
    else {
        panic!("expected in-place Stage 3b write");
    };
    let after_3b = after_3a
        .with_patched_range(stage_3b.range().start(), stage_3b.bytes())
        .unwrap();
    assert_eq!(
        after_3b.prefix().unwrap().reference_count(),
        4,
        "Stage 3b must preserve Stage 3a's peak count"
    );
    assert_eq!(after_3b.prefix().unwrap().message_count(), 3);

    let stage_3d = revision.stage_3d_write.as_ref().unwrap();
    let expected_3d = ObjectHeaderV1ReferenceCountPatch::for_chunk(root.span, 3).unwrap();
    assert_eq!(stage_3d.range(), expected_3d.range());
    assert_eq!(stage_3d.bytes(), expected_3d.bytes());
    let after_3d = after_3b
        .with_patched_range(stage_3d.range().start(), stage_3d.bytes())
        .unwrap();
    assert_eq!(after_3d.prefix().unwrap().reference_count(), 3);
}

#[test]
fn v1_decrement_only_succeeds_even_on_undersized_header() {
    let widths = FormatWidths::EIGHT;
    let initial = make_v1_region(widths, &[(OBJECT_COMMENT, b"hi\0")]);
    let undersized = make_single_chunk(64, 2, 32, &initial);
    let revision = match V1ObjectRevisionPlan::plan(
        vec![undersized.clone()],
        widths,
        V1ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
    )
    .unwrap()
    {
        V1ObjectRevisionPlan::Ready(rev) => rev,
        other => panic!("expected Ready 4-byte decrement on undersized v1 header, got {other:?}"),
    };
    assert!(revision.stages.is_empty());
    let stage_3d = revision.stage_3d_write.as_ref().unwrap();
    let expected = ObjectHeaderV1ReferenceCountPatch::for_chunk(undersized.span, 1).unwrap();
    assert_eq!(stage_3d.range(), expected.range());
    assert_eq!(stage_3d.bytes(), expected.bytes());
}

#[test]
fn v1_continuation_chunk_partitioning_respects_narrow_length_width_alignment() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let mut continuation_messages = Vec::new();
    let payload = vec![b'z'; 20_000];
    for _ in 0..4 {
        HeaderMessageV1::raw(MessageFlags::NONE, OBJECT_COMMENT, &payload)
            .unwrap()
            .append_to(&mut continuation_messages)
            .unwrap();
    }
    let ranges = partition_v1_continuation_chunks(widths, &continuation_messages).unwrap();
    assert!(ranges.len() >= 2);
    let mut covered = 0usize;
    for range in ranges {
        assert_eq!(range.start, covered);
        assert_eq!(range.len() % 8, 0);
        assert!(range.len() <= 65_528);
        covered = range.end;
    }
    assert_eq!(covered, continuation_messages.len());
}

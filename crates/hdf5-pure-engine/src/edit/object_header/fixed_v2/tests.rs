use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FileSpacePageSize;
#[cfg(feature = "std")]
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::ObjectHeaderContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::ObjectTimes;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageType;
use hdf5_pure_space::__private::SessionSpace;
use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::widths::Widths;

use super::{ChunkZeroRetention, PreparedV2HeaderUpdate, V2HeaderUpdatePlan};
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::error::{Error, FormatError};
use crate::source::BytesSource;

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(100)
    .with_modification(200)
    .with_change(300)
    .with_birth(400);

const TRACKED: MessageRecordLayout =
    MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0);

fn build_chunks(
    base: u64,
    root_rel: u64,
    widths: FormatWidths,
    root_bytes: &[u8],
    extra: &[(u64, &[u8])],
) -> Vec<OhChunk> {
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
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

#[test]
fn single_sector_single_chunk_header_fitting_in_place_plans_option_a() {
    let widths = FormatWidths::EIGHT;
    let root_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::new(RecordType::ATTRIBUTE, &[2; 16]))
        .build();
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);
    assert!(chunks[0].span.within_single_physical_sector());

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 16]),
            (MessageType::ATTRIBUTE, &[3; 12]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(prepared) = plan else {
        panic!("expected Option A in-place plan, got {plan:?}");
    };
    assert!(prepared.is_in_place());
    let PreparedV2HeaderUpdate::InPlace(write) = prepared else {
        panic!("expected InPlace variant");
    };
    assert_eq!(write.range(), chunks[0].span);
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    assert_eq!(
        parsed.prefix().prefix().times,
        Some(SAMPLE_TIMES.with_modification(999).with_change(999))
    );
}

#[test]
fn single_chunk_header_growing_past_chunk_zero_plans_first_split() {
    let widths = FormatWidths::EIGHT;
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 16]))
        .message(Message::new(RecordType::DATASPACE, &[2; 16]))
        .build();
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);
    assert!(chunks[0].span.within_single_physical_sector());

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 16]),
            (MessageType::DATASPACE, &[2; 16]),
            (MessageType::ATTRIBUTE, &[3; 48]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch plan, got {plan:?}");
    };
    assert_eq!(switch_plan.chunk_zero_span(), chunks[0].span);
    assert_eq!(switch_plan.reclaimed_tail(), None);
    assert!(!switch_plan.retains_chunk_zero_message());
    assert_eq!(switch_plan.continuation_chunk_count(), 1);
    assert!(switch_plan.superseded_continuations().is_empty());
}

#[rstest]
#[case::widths_2_2_empty(2, 2, 0)]
#[case::widths_2_2_small_message(2, 2, 2)]
#[case::widths_4_4_small_message(4, 4, 4)]
#[case::widths_8_8_small_message(8, 8, 8)]
fn undersized_chunk_zero_returns_undersized_outcome(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] body_len: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let mut builder = independent::Header::new();
    if body_len > 0 {
        builder = builder.message(Message::new(RecordType::LINK_INFO, &vec![0u8; body_len]));
    }
    let root_bytes = builder.build();
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);
    let expected_min =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(chunks[0].props(), widths, 0).unwrap()
            as u64;
    assert!(chunks[0].span.length() < expected_min);

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[(MessageType::ATTRIBUTE, &[0xAA; 64])],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::CurrentTime,
    )
    .unwrap();

    let V2HeaderUpdatePlan::UndersizedFirstBlock {
        span,
        minimum_chunk_zero_len,
    } = plan
    else {
        panic!("expected UndersizedFirstBlock, got {plan:?}");
    };
    assert_eq!(span, chunks[0].span);
    assert_eq!(minimum_chunk_zero_len, expected_min);
}

#[test]
fn already_split_header_updates_continuation_chunk_in_place_when_chunk_zero_is_unchanged() {
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::new(RecordType::ATTRIBUTE, &[2; 24]),
        ],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::continuation(
            continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(
        0,
        64,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );
    assert_eq!(chunks.len(), 2);

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::ATTRIBUTE, &[9; 20]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::CurrentTime,
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::InPlace(write)) = plan else {
        panic!("expected continuation-chunk in-place plan, got {plan:?}");
    };
    assert_eq!(write.range(), chunks[1].span);
}

#[test]
fn single_sector_split_header_with_timestamp_update_plans_continuation_chunk_and_root_timestamp_in_place()
 {
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[2; 24])],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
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
        0,
        64,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );
    assert!(chunks[0].span.within_single_physical_sector());
    assert!(chunks[1].span.within_single_physical_sector());

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[(MessageType::ATTRIBUTE, &[3; 16])],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationChunkAndTimestampInPlace {
        continuation_chunk,
        root_timestamp,
    }) = plan
    else {
        panic!(
            "expected two-write continuation chunk and root timestamp in-place plan, got {plan:?}"
        );
    };
    assert_eq!(continuation_chunk.range(), chunks[1].span);
    assert_eq!(root_timestamp.range(), chunks[0].span);
    let (parsed_root, consumed) =
        ObjectHeaderRootChunk::parse_prefix(root_timestamp.bytes()).unwrap();
    assert_eq!(consumed, root_timestamp.bytes().len());
    assert_eq!(
        parsed_root.prefix().prefix().times,
        Some(SAMPLE_TIMES.with_modification(999).with_change(999))
    );
    assert_eq!(
        parsed_root.frame().records_region(),
        chunks[0].root_chunk().unwrap().frame().records_region()
    );
}

#[test]
fn split_header_with_timestamp_update_plans_continuation_switch_when_chunk_straddles_or_overflows()
{
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[2; 24])],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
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

    let straddling_root = build_chunks(
        0,
        500,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );
    assert!(!straddling_root[0].span.within_single_physical_sector());
    assert!(straddling_root[1].span.within_single_physical_sector());
    let smaller_updated = region_with_records(
        widths,
        straddling_root[0].props(),
        &[(MessageType::ATTRIBUTE, &[3; 16])],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &straddling_root,
        &smaller_updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch when chunk 0 straddles, got {plan:?}");
    };
    assert_eq!(
        switch_plan.new_prefix.times,
        Some(SAMPLE_TIMES.with_modification(999).with_change(999))
    );
    assert_eq!(
        switch_plan.superseded_continuations(),
        &[straddling_root[1].span]
    );

    let straddling_continuation_rel = 1_016u64;
    let straddling_continuation_root = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::continuation(
            straddling_continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let straddling_continuation = build_chunks(
        0,
        64,
        widths,
        &straddling_continuation_root,
        &[(straddling_continuation_rel, &continuation_bytes)],
    );
    assert!(
        straddling_continuation[0]
            .span
            .within_single_physical_sector()
    );
    assert!(
        !straddling_continuation[1]
            .span
            .within_single_physical_sector()
    );
    let plan = V2HeaderUpdatePlan::plan(
        &straddling_continuation,
        &smaller_updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    assert!(
        matches!(
            plan,
            V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(_))
        ),
        "expected continuation switch when continuation chunk straddles, got {plan:?}"
    );

    let single_sector = build_chunks(
        0,
        64,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );
    let overflowing_updated = region_with_records(
        widths,
        single_sector[0].props(),
        &[(MessageType::ATTRIBUTE, &[4; 64])],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &single_sector,
        &overflowing_updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    assert!(
        matches!(
            plan,
            V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(_))
        ),
        "expected continuation switch when continuation chunk overflows, got {plan:?}"
    );
}

#[test]
fn single_sector_split_header_with_retained_dataspace_and_timestamp_update_rewrites_in_place_until_dataspace_changes()
 {
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::new(RecordType::ATTRIBUTE, &[2; 24]),
        ],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::new(RecordType::DATASPACE, &[0x11; 16]))
        .message(Message::continuation(
            continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(
        0,
        64,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );

    let unchanged_dataspace = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::DATASPACE, &[0x11; 16]),
            (MessageType::ATTRIBUTE, &[3; 16]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &unchanged_dataspace,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationChunkAndTimestampInPlace {
        continuation_chunk,
        root_timestamp,
    }) = plan
    else {
        panic!(
            "expected ContinuationChunkAndTimestampInPlace when retained DATASPACE is unchanged, got {plan:?}"
        );
    };
    assert_eq!(continuation_chunk.range(), chunks[1].span);
    assert_eq!(root_timestamp.range(), chunks[0].span);

    let changed_dataspace = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::DATASPACE, &[0x22; 16]),
            (MessageType::ATTRIBUTE, &[3; 16]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &changed_dataspace,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Touch(999),
    )
    .unwrap();
    assert!(
        matches!(
            plan,
            V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(_))
        ),
        "expected ContinuationSwitch when retained DATASPACE changes, got {plan:?}"
    );
}

#[test]
fn already_split_header_with_retained_dataspace_rewrites_continuation_chunk_in_place_until_dataspace_changes()
 {
    let widths = FormatWidths::EIGHT;
    let continuation_rel = 1_024u64;
    let continuation_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::DATATYPE, &[1; 8]),
            Message::new(RecordType::ATTRIBUTE, &[2; 24]),
        ],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATASPACE, &[0x11; 16]))
        .message(Message::continuation(
            continuation_rel,
            continuation_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(
        0,
        64,
        widths,
        &root_bytes,
        &[(continuation_rel, &continuation_bytes)],
    );

    let unchanged_dataspace = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::DATASPACE, &[0x11; 16]),
            (MessageType::ATTRIBUTE, &[3; 16]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &unchanged_dataspace,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::InPlace(write)) = plan else {
        panic!(
            "expected continuation-chunk in-place update when retained DATASPACE is unchanged, got {plan:?}"
        );
    };
    assert_eq!(write.range(), chunks[1].span);

    let changed_dataspace = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[1; 8]),
            (MessageType::DATASPACE, &[0x22; 16]),
            (MessageType::ATTRIBUTE, &[3; 16]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &changed_dataspace,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch when retained DATASPACE changes, got {plan:?}");
    };
    assert!(switch_plan.retains_chunk_zero_message());
    assert_eq!(switch_plan.superseded_continuations(), &[chunks[1].span]);
}

#[test]
fn retained_dataspace_stays_in_chunk_zero_when_room_permits_and_moves_to_continuation_otherwise() {
    let widths = FormatWidths::EIGHT;

    let spacious_root = independent::Header::new()
        .message(Message::new(RecordType::DATASPACE, &[0x11; 16]))
        .message(Message::new(RecordType::DATATYPE, &[0x22; 24]))
        .build();
    let spacious_chunks = build_chunks(0, 64, widths, &spacious_root, &[]);
    let updated = region_with_records(
        widths,
        spacious_chunks[0].props(),
        &[
            (MessageType::DATASPACE, &[0x11; 16]),
            (MessageType::DATATYPE, &[0x22; 24]),
            (MessageType::ATTRIBUTE, &[0x33; 64]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &spacious_chunks,
        &updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(spacious_plan)) = plan
    else {
        panic!("expected continuation switch");
    };
    assert!(spacious_plan.retains_chunk_zero_message());

    let tight_root = independent::Header::new()
        .message(Message::new(RecordType::DATASPACE, &[0x11; 20]))
        .build();
    let tight_chunks = build_chunks(0, 64, widths, &tight_root, &[]);
    let min_empty =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(tight_chunks[0].props(), widths, 0)
            .unwrap() as u64;
    let min_with_dataspace =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(tight_chunks[0].props(), widths, 24)
            .unwrap() as u64;
    assert!(tight_chunks[0].span.length() >= min_empty);
    assert!(tight_chunks[0].span.length() < min_with_dataspace);

    let tight_updated = region_with_records(
        widths,
        tight_chunks[0].props(),
        &[
            (MessageType::DATASPACE, &[0x11; 20]),
            (MessageType::ATTRIBUTE, &[0x44; 64]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &tight_chunks,
        &tight_updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(tight_plan)) = plan
    else {
        panic!("expected continuation switch");
    };
    assert!(!tight_plan.retains_chunk_zero_message());
}

#[test]
fn oversized_chunk_zero_shrinks_to_single_sector_chunk_zero_and_schedules_tail_reclamation() {
    let widths = FormatWidths::EIGHT;
    let root_bytes = independent::Header::new()
        .flags(HeaderFlags(1))
        .message(Message::new(RecordType::DATASPACE, &[0x11; 16]))
        .message(Message::new(RecordType::ATTRIBUTE, &[0xAA; 600]))
        .build();
    assert!(root_bytes.len() as u64 > PHYSICAL_SECTOR_SIZE);
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATASPACE, &[0x11; 16]),
            (MessageType::ATTRIBUTE, &[0xBB; 64]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch for oversized chunk 0");
    };
    assert!(switch_plan.retains_chunk_zero_message());
    assert!(
        switch_plan
            .chunk_zero_span()
            .within_single_physical_sector()
    );
    let tail = switch_plan.reclaimed_tail().unwrap();
    assert_eq!(tail.start(), switch_plan.chunk_zero_span().end());
    assert_eq!(tail.end(), chunks[0].span.end());
    assert!(switch_plan.superseded_continuations().is_empty());
}

#[test]
fn straddling_chunk_zero_near_sector_end_keeps_chunk_zero_extent() {
    let widths = FormatWidths::EIGHT;
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[0x11; 32]))
        .message(Message::new(RecordType::DATASPACE, &[0x22; 16]))
        .build();
    let chunks = build_chunks(0, 500, widths, &root_bytes, &[]);
    assert!(!chunks[0].span.within_single_physical_sector());

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[0x11; 32]),
            (MessageType::DATASPACE, &[0x22; 16]),
            (MessageType::ATTRIBUTE, &[0x33; 40]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch for straddling chunk 0");
    };
    assert_eq!(switch_plan.chunk_zero_span(), chunks[0].span);
    assert_eq!(switch_plan.reclaimed_tail(), None);
}

#[test]
fn two_byte_length_width_chains_multiple_continuation_chunks_on_record_boundaries() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let root_bytes = independent::Header::new()
        .flags(HeaderFlags::TRACKS_CREATION_ORDER)
        .message(Message::new(RecordType::DATATYPE, &[0x11; 24]))
        .build();
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);
    assert_eq!(chunks[0].layout(), TRACKED);

    let mut updated = OhRegion::empty(widths, chunks[0].props());
    for index in 0u16..5 {
        updated
            .push_raw_record(
                MessageType::ATTRIBUTE,
                MessageFlags::NONE,
                index,
                &vec![index as u8; 20_000],
            )
            .unwrap();
    }

    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected chained continuation switch");
    };
    assert_eq!(switch_plan.continuation_chunk_count(), 2);
}

#[test]
fn multi_continuation_header_schedules_all_superseded_continuations_for_reclamation() {
    let widths = FormatWidths::EIGHT;
    let cont2 = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[2; 16])],
        HeaderFlags::default(),
    );
    let cont1 = independent::continuation_chunk(
        &[
            Message::new(RecordType::ATTRIBUTE, &[1; 16]),
            Message::continuation(1_536, cont2.len() as u64, Widths::EIGHT),
        ],
        HeaderFlags::default(),
    );
    let root = independent::Header::new()
        .message(Message::continuation(
            1_024,
            cont1.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let chunks = build_chunks(0, 64, widths, &root, &[(1_024, &cont1), (1_536, &cont2)]);
    assert_eq!(chunks.len(), 3);

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[(MessageType::ATTRIBUTE, &[9; 16])],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected consolidating continuation switch");
    };
    assert_eq!(
        switch_plan.superseded_continuations(),
        &[chunks[1].span, chunks[2].span]
    );
}

#[test]
fn plan_rejects_empty_chunks_mismatched_layout_overlapping_chunks_and_continuation_records() {
    let widths = FormatWidths::EIGHT;
    let empty_region = OhRegion::empty(widths, ObjectHeaderPrefix::default());
    let err = V2HeaderUpdatePlan::plan(
        &[],
        &empty_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    let Error::Format(FormatError::Internal(reason)) = &err else {
        panic!("expected Internal, got {err:?}");
    };
    assert_eq!(reason, "object header has no root chunk");

    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1; 24]))
        .build();
    let chunks = build_chunks(0, 64, widths, &root_bytes, &[]);

    let mismatched_layout = OhRegion::empty(widths, ObjectHeaderPrefix::with_layout(TRACKED));
    let err = V2HeaderUpdatePlan::plan(
        &chunks,
        &mismatched_layout,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    let Error::Format(FormatError::Internal(reason)) = &err else {
        panic!("expected Internal, got {err:?}");
    };
    assert_eq!(
        reason,
        "updated messages do not match the object header record layout"
    );

    let mut with_continuation = OhRegion::empty(widths, chunks[0].props());
    with_continuation
        .push_raw_record(
            MessageType::OBJECT_HEADER_CONTINUATION,
            MessageFlags::NONE,
            0,
            &[0u8; 16],
        )
        .unwrap();
    let err = V2HeaderUpdatePlan::plan(
        &chunks,
        &with_continuation,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    let Error::Format(FormatError::Internal(reason)) = &err else {
        panic!("expected Internal, got {err:?}");
    };
    assert_eq!(
        reason,
        "an object-header update requires flattened message records"
    );

    let cont_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[1; 16])],
        HeaderFlags::default(),
    );
    let cont_root = independent::Header::new()
        .message(Message::continuation(
            1_024,
            cont_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .message(Message::continuation(
            1_024,
            cont_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let overlapping = build_chunks(0, 64, widths, &cont_root, &[(1_024, &cont_bytes)]);
    assert_eq!(overlapping.len(), 3);
    assert_eq!(overlapping[1].span, overlapping[2].span);

    let valid_updated = region_with_records(
        widths,
        overlapping[0].props(),
        &[(MessageType::ATTRIBUTE, &[2; 16])],
    );
    let err = V2HeaderUpdatePlan::plan(
        &overlapping,
        &valid_updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for overlapping chunks, got {err:?}");
    };
    assert_eq!(reason, "object header chunks overlap");
}

#[rstest]
#[case::page_512_generic_large_crossing_pages(Some(512), 1_024, 700, 1_055, 669, FreeClass::Dead)]
#[case::page_512_generic_large_single_page_tail(Some(512), 1_024, 700, 1_536, 188, FreeClass::Dead)]
#[case::page_4096_generic_large_crossing_pages(
    Some(4_096),
    4_096,
    4_200,
    4_127,
    4_169,
    FreeClass::Dead
)]
#[case::page_4096_small_metadata_same_page_tail(
    Some(4_096),
    4_096,
    700,
    4_127,
    669,
    FreeClass::Page(PageType::Meta)
)]
#[case::page_4096_unaligned_root_crossing_page(
    Some(4_096),
    4_000,
    700,
    4_031,
    669,
    FreeClass::Dead
)]
#[case::flat_strategy_returns_meta(None, 1_024, 700, 1_055, 669, FreeClass::Page(PageType::Meta))]
fn classify_reclaimed_root_tail_preserves_page_type_homogeneity(
    #[case] page_size: Option<u64>,
    #[case] root_start: u64,
    #[case] root_len: u64,
    #[case] tail_start: u64,
    #[case] tail_len: u64,
    #[case] expected: FreeClass,
) {
    let space = match page_size {
        Some(size) => SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::try_from(size).unwrap(),
        ),
        None => SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        ),
    };
    let actual = super::classify_reclaimed_root_tail(
        &space,
        RelativeAddress::new(root_start),
        root_len,
        RelativeAddress::new(tail_start),
        tail_len,
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[cfg(feature = "std")]
#[test]
fn write_phase_one_splits_header_into_single_sector_continuation_chunk_and_rewrites_in_place() {
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_format::__private::ObjectHeaderChunkFrame;

    use crate::edit::WriteEngine;
    use crate::edit::commit::fixed_header::{FixedHeaderSwitches, SwitchStage};
    use crate::image::WriteBuffering;
    use crate::source::MetadataCacheConfig;
    use crate::{File, FileBuilder, FileLocking, LibVer, PersistedFreeSpacePolicy, SyncPolicy};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_v2_smoke.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(&path).unwrap();

    let addr = {
        let file = File::open(&path).unwrap();
        PhysicalAddress::new(file.dataset("d").unwrap().header_address().unwrap())
    };
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();

    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let chunks = object_header::read_oh_chunks(&engine.image(), addr, addresses, widths).unwrap();
    let mut updated =
        WriteEngine::gather_oh_messages(&engine.image(), addr, addresses, widths).unwrap();
    updated
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[0xAB; 256])
        .unwrap();

    let V2HeaderUpdatePlan::Ready(prepared) = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected ready update plan");
    };
    assert!(!prepared.is_in_place());

    engine
        .execute_fixed_header_commit(|phase_one| {
            let output = prepared.write_phase_one(phase_one)?;
            let mut switches = FixedHeaderSwitches::default();
            output.extend_switches(SwitchStage::ObjectAndLink, &mut switches);
            Ok(switches)
        })
        .unwrap();

    let after = object_header::read_oh_chunks(&engine.image(), addr, addresses, widths).unwrap();
    assert_eq!(after.len(), 2);
    assert!(after[1].span.within_single_physical_sector());
    ObjectHeaderChunkFrame::parse_continuation(after[1].raw_bytes(), after[1].layout()).unwrap();

    let V2HeaderUpdatePlan::Ready(in_place_prepared) = V2HeaderUpdatePlan::plan(
        &after,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected ready in-place continuation chunk plan");
    };
    assert!(in_place_prepared.is_in_place());
    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(in_place_prepared
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    drop(reopened);
}

#[rstest]
#[case::compact_straddling_chunk_zero(500, 64)]
#[case::oversized_straddling_chunk_zero(500, 600)]
fn straddling_chunk_zero_moves_retained_dataspace_to_continuation_tail(
    #[case] root_start: u64,
    #[case] attr_len: usize,
) {
    let widths = FormatWidths::EIGHT;
    let ds_body = [
        2, 1, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    ];
    let mut builder = independent::Header::new();
    if attr_len > 200 {
        builder = builder.flags(HeaderFlags(1));
    }
    let root_bytes = builder
        .message(Message::new(RecordType::DATATYPE, &[0x11; 24]))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::ATTRIBUTE, &vec![0x22; attr_len]))
        .build();
    let chunks = build_chunks(0, root_start, widths, &root_bytes, &[]);
    assert!(!chunks[0].span.within_single_physical_sector());

    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[0x11; 24]),
            (MessageType::DATASPACE, &ds_body),
            (MessageType::ATTRIBUTE, &vec![0x33; 600]),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch for straddling chunk 0, got {plan:?}");
    };
    assert!(!switch_plan.retains_chunk_zero_message());
    assert!(switch_plan.trailing_tail.is_some());
    assert_eq!(switch_plan.continuation_chunk_count(), 1);
    let cont_bytes = &switch_plan.continuation_bytes;
    let mut last_type = None;
    let mut pos = 0;
    while let Some(record) = switch_plan
        .new_prefix
        .layout
        .next_message(cont_bytes, pos)
        .unwrap()
    {
        pos = record.range().end;
        last_type = Some(record.msg_type());
    }
    assert_eq!(last_type, Some(MessageType::DATASPACE));
}

#[rstest]
#[case::between_terminal_and_continued_limits(64_500)]
#[case::splitting_between_layout_and_dataspace(65_465)]
fn length_width_two_split_preserves_trailing_layout_and_dataspace_with_headroom(
    #[case] attr_body_len: usize,
) {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let ds_body = [2, 1, 1, 1, 4, 0, 0xff, 0xff];
    let layout_body = [4, 2, 0, 2, 1, 4, 4, 1, 0, 0, 0, 0];
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[0x11; 24]))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout_body))
        .build();
    let chunks = build_chunks(0, 500, widths, &root_bytes, &[]);
    assert!(!chunks[0].span.within_single_physical_sector());

    let attr_payload = vec![0x33; attr_body_len];
    let updated = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[0x11; 24]),
            (MessageType::DATASPACE, &ds_body),
            (MessageType::DATA_LAYOUT, &layout_body),
            (MessageType::ATTRIBUTE, &attr_payload),
        ],
    );
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) = plan
    else {
        panic!("expected continuation switch for straddling chunk 0, got {plan:?}");
    };
    assert!(!switch_plan.retains_chunk_zero_message());
    assert_eq!(switch_plan.continuation_chunk_count(), 2);

    let trailing = switch_plan.trailing_tail.unwrap();
    let terminal_range = switch_plan
        .continuation_chunk_ranges
        .last()
        .unwrap()
        .clone();
    let terminal_slice = &switch_plan.continuation_bytes[terminal_range];
    assert!(terminal_slice.len() >= trailing.record_len as usize);
    assert!(
        u16::try_from(8 + terminal_slice.len() as u64 + 3 * PHYSICAL_SECTOR_SIZE).is_ok(),
        "terminal chunk len {} leaves insufficient NIL headroom",
        terminal_slice.len()
    );

    let mut terminal_types = Vec::new();
    let mut pos = 0;
    while let Some(record) = switch_plan
        .new_prefix
        .layout
        .next_message(terminal_slice, pos)
        .unwrap()
    {
        pos = record.range().end;
        terminal_types.push(record.msg_type());
    }
    assert_eq!(
        terminal_types,
        vec![MessageType::DATA_LAYOUT, MessageType::DATASPACE]
    );
}

#[rstest]
#[case::untracked(HeaderFlags::default(), MessageRecordLayout::CREATION_ORDER_UNTRACKED)]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER, TRACKED)]
fn length_width_two_split_reserves_exact_reuse_probe_headroom_at_boundary(
    #[case] flags: HeaderFlags,
    #[case] layout: MessageRecordLayout,
) {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let ds_body = [2, 1, 1, 1, 4, 0, 0xff, 0xff];
    let layout_body = [4, 2, 0, 2, 1, 4, 4, 1, 0, 0, 0, 0];
    let root_bytes = independent::Header::new()
        .flags(flags)
        .message(Message::new(RecordType::DATATYPE, &[0x11; 24]))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout_body))
        .build();
    let chunks = build_chunks(0, 500, widths, &root_bytes, &[]);
    assert!(!chunks[0].span.within_single_physical_sector());

    let prefix_len = layout.prefix_len();
    let non_attr_len =
        (prefix_len + 24) + (prefix_len + ds_body.len()) + (prefix_len + layout_body.len());
    let expected_headroom = HeaderTailSectorPlan::max_continuation_nil_padding(layout, 4);
    let max_single_payload = usize::from(u16::MAX) - 8 - expected_headroom;
    let exact_attr_body_len = max_single_payload - non_attr_len - prefix_len;

    let fits_one_chunk = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[0x11; 24]),
            (MessageType::DATASPACE, &ds_body),
            (MessageType::DATA_LAYOUT, &layout_body),
            (MessageType::ATTRIBUTE, &vec![0x33; exact_attr_body_len]),
        ],
    );
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(single_plan)) =
        V2HeaderUpdatePlan::plan(
            &chunks,
            &fits_one_chunk,
            ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
            TimestampUpdate::Preserve,
        )
        .unwrap()
    else {
        panic!("expected continuation switch for single-chunk boundary");
    };
    assert_eq!(single_plan.continuation_chunk_count(), 1);
    assert_eq!(
        8 + single_plan.continuation_bytes.len() + expected_headroom,
        usize::from(u16::MAX)
    );

    let exceeds_by_one = region_with_records(
        widths,
        chunks[0].props(),
        &[
            (MessageType::DATATYPE, &[0x11; 24]),
            (MessageType::DATASPACE, &ds_body),
            (MessageType::DATA_LAYOUT, &layout_body),
            (MessageType::ATTRIBUTE, &vec![0x33; exact_attr_body_len + 1]),
        ],
    );
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(split_plan)) =
        V2HeaderUpdatePlan::plan(
            &chunks,
            &exceeds_by_one,
            ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
            TimestampUpdate::Preserve,
        )
        .unwrap()
    else {
        panic!("expected continuation switch for split boundary");
    };
    assert_eq!(split_plan.continuation_chunk_count(), 2);
    let terminal_range = split_plan.continuation_chunk_ranges.last().unwrap().clone();
    let terminal_len = split_plan.continuation_bytes[terminal_range].len();
    let terminal_with_headroom = 8 + terminal_len + expected_headroom;
    assert_eq!(
        usize::from(u16::try_from(terminal_with_headroom).unwrap()),
        terminal_with_headroom
    );
}

#[cfg(feature = "std")]
#[test]
fn length_width_two_continuation_split_near_u16_max_commits_and_reopens_under_reuse_probes() {
    use core::num::NonZeroUsize;

    use hdf5_pure_core::AttrValue;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::MaxExtent;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_format::__private::DataspaceRecord;
    use hdf5_pure_space::__private::{AllocationClass, Extent};
    use test_util::attribute::Attribute;

    use crate::edit::WriteEngine;
    use crate::edit::commit::fixed_header::SwitchStage;
    use crate::source::MetadataCacheConfig;
    use crate::{File, FileBuilder, FileLocking, LibVer, PersistedFreeSpacePolicy};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("length_width_two_reuse_probe.h5");
    let pad_value = "a".repeat(600);
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(OffsetWidth::Four)
        .with_length_width(LengthWidth::Two)
        .with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(false)
                .with_threshold(1)
                .build(),
        )
        .with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = builder.create_dataset("d");
    ds.with_data::<i32>(&[10, 20, 30, 40])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .set_attr("pad", AttrValue::String(pad_value.clone()));
    builder.write(&path).unwrap();

    let source_addr = {
        let file = File::open(&path).unwrap();
        let addr = PhysicalAddress::new(file.dataset("d").unwrap().header_address().unwrap());
        file.close().unwrap();
        addr
    };

    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    engine.aggregation = None;
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let chunks =
        object_header::read_oh_chunks(&engine.image(), source_addr, addresses, widths).unwrap();
    assert!(!chunks[0].span.within_single_physical_sector());

    let layout = chunks[0].layout();
    let headroom = HeaderTailSectorPlan::max_continuation_nil_padding(layout, 4);
    let base_region =
        WriteEngine::gather_oh_messages(&engine.image(), source_addr, addresses, widths).unwrap();
    let base_plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &base_region,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(base_switch)) =
        base_plan
    else {
        panic!("expected continuation switch on straddling chunk 0");
    };
    let base_cont_len = base_switch.continuation_bytes.len();
    let sample_attr = Attribute::new(
        "big",
        &test_util::datatype::fixed_string(1),
        &test_util::dataspace::scalar(),
        b"x",
    )
    .build();
    let attr_overhead = layout.prefix_len() + sample_attr.len() - 1;
    let max_single_payload = usize::from(u16::MAX) - 8 - headroom;
    let big_value_len = max_single_payload - base_cont_len - attr_overhead;
    let big_value = "b".repeat(big_value_len);
    let big_attr = Attribute::new(
        "big",
        &test_util::datatype::fixed_string(u32::try_from(big_value_len).unwrap()),
        &test_util::dataspace::scalar(),
        big_value.as_bytes(),
    )
    .build();

    let mut updated = base_region;
    updated
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &big_attr)
        .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)) =
        V2HeaderUpdatePlan::plan(
            &chunks,
            &updated,
            ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
            TimestampUpdate::Preserve,
        )
        .unwrap()
    else {
        panic!("expected continuation switch for near-u16::MAX payload");
    };
    assert_eq!(switch_plan.continuation_chunk_count(), 1);
    let trailing = switch_plan.trailing_tail.unwrap();
    let tail_len = NonZeroUsize::from(trailing.tail_len).get();
    let tail_plan =
        HeaderTailSectorPlan::continuation(layout, switch_plan.continuation_bytes.len(), tail_len)
            .unwrap();
    assert_eq!(
        tail_plan.total_len(0).unwrap(),
        usize::from(u16::MAX) - headroom
    );

    let mut probe_nil = 0usize;
    let mut slot_starts_and_lens = Vec::new();
    let mut cursor = engine.image.len().next_multiple_of(512) + 512;
    for _ in 0..4 {
        let len_for_probe = tail_plan.total_len(probe_nil).unwrap();
        let wanted_offset = 512 - tail_len + 1;
        let phase = (wanted_offset + 512 - ((len_for_probe - tail_len) % 512)) % 512;
        let slot_start = cursor + phase as u64;
        let next_nil = tail_plan
            .required_nil_padding_at_least(PhysicalAddress::new(slot_start), probe_nil)
            .unwrap();
        assert!(next_nil > probe_nil);
        let slot_len =
            u64::from(u16::try_from(tail_plan.total_len(next_nil).unwrap() - 1).unwrap());
        slot_starts_and_lens.push((slot_start, slot_len));
        cursor = (slot_start + slot_len).next_multiple_of(512) + 512;
        probe_nil = next_nil;
    }
    let extend_by = usize::try_from(cursor - engine.image.len()).unwrap();
    engine.append(&vec![0u8; extend_by]).unwrap();
    let eof_before = engine.image.len();
    for &(slot_start, slot_len) in &slot_starts_and_lens {
        let stored = addresses
            .to_stored(PhysicalAddress::new(slot_start))
            .unwrap();
        engine.space.return_allocation(
            Extent::new(stored, ByteLength::new(slot_len)).unwrap(),
            AllocationClass::Metadata,
        );
    }

    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(PreparedV2HeaderUpdate::ContinuationSwitch(switch_plan)
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();

    let after =
        object_header::read_oh_chunks(&engine.image(), source_addr, addresses, widths).unwrap();
    assert_eq!(after.len(), 2);
    let cont = &after[1];
    assert_eq!(cont.span.start().get(), eof_before);
    assert_eq!(
        u64::from(u16::try_from(cont.span.length()).unwrap()),
        cont.span.length()
    );
    let (msg_region, mut pos) = cont.message_region();
    let mut layout_phys = None;
    let mut dim_phys = None;
    while let Some(record) = cont.next_record(pos).unwrap() {
        pos = record.range().end;
        let record_start_in_chunk =
            cont.span.length() - 4 - msg_region.len() as u64 + record.range().start as u64;
        match record.msg_type() {
            MessageType::DATA_LAYOUT => {
                layout_phys = Some(cont.span.start().get() + record_start_in_chunk);
            }
            MessageType::DATASPACE => {
                let parsed =
                    DataspaceRecord::decode(record.body_with_origin(), widths.lengths).unwrap();
                let body_start_in_chunk = cont.span.length() - 4 - msg_region.len() as u64
                    + record.body_range().start as u64;
                dim_phys = Some(
                    cont.span.start().get()
                        + body_start_in_chunk
                        + parsed.dimension_fields().start as u64,
                );
            }
            _ => {}
        }
    }
    let tail_start = layout_phys.unwrap_or_else(|| dim_phys.unwrap());
    let chunk_end = cont.span.end().get();
    assert_eq!(
        tail_start / PHYSICAL_SECTOR_SIZE,
        (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
        "continuation tail [{tail_start}..{chunk_end}) straddles a 512-byte sector"
    );

    engine.close_session(true).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let reopened_ds = reopened.dataset("d").unwrap();
    assert_eq!(reopened_ds.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        reopened_ds.attr("pad").unwrap().unwrap().value().unwrap(),
        AttrValue::String(pad_value)
    );
    assert_eq!(
        reopened_ds.attr("big").unwrap().unwrap().value().unwrap(),
        AttrValue::AsciiString(big_value)
    );
    reopened.close().unwrap();
}

#[cfg(feature = "std")]
#[rstest]
#[case::none_unlimited(FileSpaceSettings::none(), true, 4, None)]
#[case::aggr_unlimited(FileSpaceSettings::aggr(), true, 4, None)]
#[case::fsm_aggr_fixed_array(
    FileSpaceSettings::fsm_aggr()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    false,
    4,
    Some(64)
)]
#[case::page_512_single_chunk(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    false,
    16,
    Some(16)
)]
#[case::page_600_unlimited(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(600).unwrap())
        .build(),
    true,
    4,
    None
)]
#[case::page_4096_unlimited(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    true,
    4,
    None
)]
fn place_v2_object_header_continuation_capable_places_extensible_dataspace_last_in_single_sector(
    #[case] settings: FileSpaceSettings,
    #[case] unlimited: bool,
    #[case] chunk_len: u64,
    #[case] max_fixed: Option<u64>,
) {
    use hdf5_pure_core::AttrValue;
    use hdf5_pure_core::MaxExtent;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_format::__private::DataspaceRecord;

    use crate::edit::WriteEngine;
    use crate::source::MetadataCacheConfig;
    use crate::{File, FileBuilder, FileLocking, LibVer, PersistedFreeSpacePolicy};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("relocate_extensible.h5");
    let maxshape = if unlimited {
        MaxExtent::unlimited()
    } else {
        MaxExtent::fixed(max_fixed.unwrap()).unwrap()
    };
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = builder.create_dataset("d");
    ds.with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[chunk_len])
        .with_maxshape(&[maxshape]);
    for idx in 0..4 {
        ds.set_attr(&format!("a{idx}"), AttrValue::String("x".repeat(40)));
    }
    builder.write(&path).unwrap();

    let source_addr = {
        let file = File::open(&path).unwrap();
        let addr = PhysicalAddress::new(file.dataset("d").unwrap().header_address().unwrap());
        file.close().unwrap();
        addr
    };
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let base_region =
        WriteEngine::gather_oh_messages(&engine.image(), source_addr, addresses, widths).unwrap();

    for extra_len in [0usize, 180, 460, 500, 520, 960] {
        let mut region = base_region.clone();
        if extra_len > 0 {
            region
                .push_raw_record(
                    MessageType::ATTRIBUTE,
                    MessageFlags::NONE,
                    0,
                    &vec![0x5a; extra_len],
                )
                .unwrap();
        }
        let placed = engine
            .place_v2_object_header_continuation_capable(&region, TimestampUpdate::Preserve)
            .unwrap();
        let chunks = object_header::read_oh_chunks(
            &engine.image(),
            placed.header_address(),
            addresses,
            widths,
        )
        .unwrap();
        assert_eq!(chunks.len(), 1);
        let root = &chunks[0];
        let (msg_region, mut pos) = root.message_region();
        let mut types = Vec::new();
        let mut dim_phys = None;
        while let Some(record) = root.next_record(pos).unwrap() {
            pos = record.range().end;
            let msg_type = record.msg_type();
            if msg_type == MessageType::DATASPACE {
                let parsed =
                    DataspaceRecord::decode(record.body_with_origin(), widths.lengths).unwrap();
                let dim_offset = parsed.dimension_fields().start as u64;
                let body_start_in_chunk = root.span.length() - 4 - msg_region.len() as u64
                    + record.body_range().start as u64;
                dim_phys = Some(root.span.start().get() + body_start_in_chunk + dim_offset);
            }
            types.push(msg_type);
        }
        assert_eq!(types.last().copied(), Some(MessageType::DATASPACE));
        let dim_start = dim_phys.unwrap();
        let chunk_end = root.span.end().get();
        assert_eq!(
            dim_start / PHYSICAL_SECTOR_SIZE,
            (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
            "extra_len={extra_len} range [{dim_start}..{chunk_end}) straddles a 512-byte sector"
        );
    }
    engine.close_session(false).unwrap();
}

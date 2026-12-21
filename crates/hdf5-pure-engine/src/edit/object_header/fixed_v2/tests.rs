use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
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

const SAMPLE_TIMES: ObjectTimes = ObjectTimes {
    access: 100,
    modification: 200,
    change: 300,
    birth: 400,
};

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
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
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
        Some(SAMPLE_TIMES.touched(999))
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
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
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
        Some(SAMPLE_TIMES.touched(999))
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
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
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
        Some(SAMPLE_TIMES.touched(999))
    );
    assert_eq!(
        switch_plan.superseded_continuations(),
        &[straddling_root[1].span]
    );

    let straddling_continuation_rel = 1_016u64;
    let straddling_continuation_root = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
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
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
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
    use hdf5_pure_core::FileSpaceSettings;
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

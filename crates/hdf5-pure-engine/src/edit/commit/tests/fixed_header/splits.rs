use alloc::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hdf5_pure_core::__private::{FileRange, NonZeroByteLength, PHYSICAL_SECTOR_SIZE};
use hdf5_pure_core::{AttrValue, FileSpaceSettings, MessageType, PhysicalAddress, UserblockSize};
use hdf5_pure_format::__private::{
    Encode as _, MessageFlags, ObjectHeaderContinuation, ObjectHeaderContinuationChunk,
    ObjectHeaderContinuedChunkZero, ObjectHeaderPrefix, ObjectTimes,
};
use hdf5_pure_space::__private::{AllocationClass, ReservationRequest};
use rstest::rstest;
use test_util::disk_log::{self, DiskOp, IoEvent, Recording, Synchronization};
use test_util::object_header::v2 as independent;
use test_util::power_loss::{PowerLossConfig, PowerLossTrace, TornOperation};
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;

use super::support::{self, FixtureKind};
use crate::edit::WriteEngine;
use crate::edit::commit::fixed_header::SwitchStage;
use crate::edit::object_header::fixed_v2::{ChunkZeroRetention, V2HeaderUpdatePlan};
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::image::WriteBuffering;
use crate::source::{BytesSource, MetadataCacheConfig, Source as _};
use crate::{File, FileBuilder, LibVer, SyncPolicy};

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(1_600_000_000)
    .with_modification(1_600_000_100)
    .with_change(1_600_000_200);

fn gather_messages(engine: &WriteEngine, addr: PhysicalAddress) -> OhRegion {
    WriteEngine::gather_oh_messages(
        &engine.image(),
        addr,
        engine.context.address_map(),
        engine.context.widths(),
    )
    .unwrap()
}

fn chunk_message_types(chunk: &OhChunk) -> Vec<MessageType> {
    let mut types = Vec::new();
    let (_, mut pos) = chunk.message_region();
    while let Some(record) = chunk.next_record(pos).unwrap() {
        pos = record.range().end;
        types.push(record.msg_type());
    }
    types
}

fn build_dataset_file(
    path: &Path,
    kind: FixtureKind,
    userblock: u64,
    initial_tag: &str,
) -> PhysicalAddress {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
        builder.with_userblock_content(b"split-userblock-header");
    }
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String(initial_tag.into()));
    builder.write(path).unwrap();
    support::dataset_header_address(path, "data")
}

fn commit_v2_header_update(
    engine: &mut WriteEngine,
    addr: PhysicalAddress,
    updated: &OhRegion,
    retention: ChunkZeroRetention,
    timestamp_update: TimestampUpdate,
) -> bool {
    let chunks = support::read_object_chunks(engine, addr);
    let V2HeaderUpdatePlan::Ready(prepared) =
        V2HeaderUpdatePlan::plan(&chunks, updated, retention, timestamp_update).unwrap()
    else {
        panic!("expected ready v2 fixed-header update plan");
    };
    let in_place = prepared.is_in_place();
    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(prepared
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();
    in_place
}

fn build_timestamped_dataset_file(
    path: &Path,
    straddling: bool,
    settings: impl Into<FileSpaceSettings>,
) -> PhysicalAddress {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[5, 6, 7, 8])
        .set_attr("tag", AttrValue::String("old_time_tag".into()));
    builder.write(path).unwrap();

    let original_addr = support::dataset_header_address(path, "data");
    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let orig_chunks = support::read_object_chunks(&engine, original_addr);
    assert_eq!(orig_chunks.len(), 1);
    let (region, start) = orig_chunks[0].message_region();
    let records = region[start..].to_vec();

    let timed_prefix = ObjectHeaderPrefix {
        times: Some(SAMPLE_TIMES),
        ..orig_chunks[0].props()
    };
    let timed_bytes = timed_prefix.encode_header(&records);
    let min_timed_chunk_zero =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(timed_prefix, widths, 0).unwrap();

    let target_offset = if straddling {
        let current = engine.image.len();
        let next_sector = current.div_ceil(PHYSICAL_SECTOR_SIZE) * PHYSICAL_SECTOR_SIZE;
        let offset = next_sector - 16;
        let pad = if offset >= current {
            offset - current
        } else {
            next_sector + PHYSICAL_SECTOR_SIZE - 16 - current
        };
        if pad > 0 {
            let _ = engine.append(&vec![0u8; pad as usize]).unwrap();
        }
        let phys = PhysicalAddress::new(engine.append(&timed_bytes).unwrap());
        let span = FileRange::new(phys, timed_bytes.len() as u64).unwrap();
        assert!(!span.within_single_physical_sector());
        assert!(
            PHYSICAL_SECTOR_SIZE - (span.start().get() % PHYSICAL_SECTOR_SIZE)
                < min_timed_chunk_zero as u64
        );
        phys
    } else {
        let pad = (PHYSICAL_SECTOR_SIZE - (engine.image.len() % PHYSICAL_SECTOR_SIZE))
            % PHYSICAL_SECTOR_SIZE;
        if pad > 0 {
            let _ = engine.append(&vec![0u8; pad as usize]).unwrap();
        }
        let phys = PhysicalAddress::new(engine.append(&timed_bytes).unwrap());
        let span = FileRange::new(phys, timed_bytes.len() as u64).unwrap();
        assert!(span.within_single_physical_sector());
        phys
    };

    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let root_chunks = support::read_object_chunks(&engine, root_addr);
    assert_eq!(root_chunks.len(), 1);
    let old_stored = addresses
        .to_stored(original_addr)
        .unwrap()
        .get()
        .to_le_bytes();
    let new_stored = addresses
        .to_stored(target_offset)
        .unwrap()
        .get()
        .to_le_bytes();
    let mut root_region = gather_messages(&engine, root_addr);
    let bytes = root_region.bytes_mut();
    let pos = bytes
        .windows(old_stored.len())
        .position(|window| window == old_stored)
        .expect("root group link must point to dataset header");
    bytes[pos..pos + new_stored.len()].copy_from_slice(&new_stored);
    let new_root = root_chunks[0].props().encode_header(&root_region);
    assert_eq!(new_root.len() as u64, root_chunks[0].span.length());
    engine
        .write_at(root_chunks[0].span.start().get(), &new_root)
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(path).unwrap();
    assert_eq!(
        file.dataset("data").unwrap().header_address().unwrap(),
        target_offset.get()
    );
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![5, 6, 7, 8]
    );
    assert_eq!(
        file.dataset("data")
            .unwrap()
            .attr("tag")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::String("old_time_tag".into())
    );
    drop(file);
    target_offset
}

fn space_covers_range(engine: &WriteEngine, range: FileRange) -> bool {
    let start = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    let end = start.checked_add(range.length()).unwrap();
    engine
        .space
        .reusable_sections()
        .any(|extent| extent.start() <= start && extent.end() >= end)
}

fn require_disjoint_from_torn_writes(
    recording: &Recording,
    torn_ops: &[TornOperation],
    range: FileRange,
) -> Result<(), String> {
    for torn in torn_ops {
        if let DiskOp::Write { offset, bytes } = &recording.operations[torn.operation_index] {
            let op_range =
                FileRange::new(PhysicalAddress::new(*offset), bytes.len() as u64).unwrap();
            if op_range.overlaps(range) {
                return Err(format!("single-sector continuation switch tore: {torn:?}"));
            }
        }
    }
    Ok(())
}

fn assert_all_ordered_prefix_kills_valid(
    base_bytes: &[u8],
    recording: &Recording,
    addr: PhysicalAddress,
    expected_values: &[i32],
    old_tag: &str,
    new_tag: &str,
    expected_times: Option<(ObjectTimes, ObjectTimes)>,
) {
    let mut image = base_bytes.to_vec();
    let mut observed_tags = BTreeSet::new();
    for step in 0..=recording.operations.len() {
        if step > 0 {
            recording.operations[step - 1].apply(&mut image);
        }
        let file = File::from_bytes(image.clone())
            .unwrap_or_else(|err| panic!("prefix kill step {step} failed to open: {err:?}"));
        let dataset = file.dataset("data").unwrap_or_else(|err| {
            panic!("prefix kill step {step} failed to open dataset: {err:?}")
        });
        assert_eq!(dataset.read::<i32>().unwrap(), expected_values);
        let AttrValue::String(tag) = dataset.attr("tag").unwrap().unwrap().value().unwrap() else {
            panic!("prefix kill step {step} corrupted tag attribute");
        };
        assert!(
            tag == old_tag || tag == new_tag,
            "prefix kill step {step} saw unexpected tag {tag:?}"
        );
        observed_tags.insert(tag.clone());

        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(&image),
            addr,
            hdf5_pure_metadata::__private::AddressMap::from_effective_base(
                file.superblock().base_address(),
            ),
            hdf5_pure_format::__private::FormatWidths::EIGHT,
        )
        .unwrap_or_else(|err| panic!("prefix kill step {step} checksum check failed: {err:?}"));
        if let Some((old_times, new_times)) = expected_times {
            let actual = chunks[0].props().times.unwrap();
            if tag == old_tag {
                assert_eq!(
                    actual, old_times,
                    "prefix kill step {step} old timestamps mismatch"
                );
            } else {
                assert_eq!(
                    actual, new_times,
                    "prefix kill step {step} new timestamps mismatch"
                );
            }
        }
    }
    assert_eq!(
        observed_tags,
        [old_tag, new_tag]
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
    );
}

#[rstest]
#[case::non_persistent_none(FixtureKind::NonPersistentNone, 0)]
#[case::persistent_fsm_aggr(FixtureKind::PersistentFsmAggr, 0)]
#[case::persistent_page(FixtureKind::PersistentPage, 0)]
#[case::persistent_fsm_aggr_userblock_512(FixtureKind::PersistentFsmAggr, 512)]
fn first_split_allocates_single_sector_continuation_chunk_orders_phases_and_parses_cleanly(
    #[case] kind: FixtureKind,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("first_split.h5");
    let addr = build_dataset_file(&path, kind, userblock, "v1");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = support::superblock_range(&engine);
    let before_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(before_chunks.len(), 1);
    let root_span = before_chunks[0].span;

    let mut updated = gather_messages(&engine, addr);
    let long_value = "a".repeat(220);
    support::set_compact_attribute(&mut updated, "tag", &AttrValue::String(long_value.clone()));

    disk_log::start();
    let in_place = commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    let recording = disk_log::finish();
    assert!(!in_place);

    let after_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(after_chunks.len(), 2);
    assert_eq!(after_chunks[0].span, root_span);
    let continuation_span = after_chunks[1].span;
    assert!(continuation_span.length() <= PHYSICAL_SECTOR_SIZE);
    assert!(
        continuation_span.within_single_physical_sector(),
        "new continuation OCHK must fit within one 512-byte sector: {continuation_span:?}"
    );

    let continuation_writes =
        support::write_event_indices_overlapping(&recording, continuation_span);
    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let chunk_zero_writes = support::write_event_indices_overlapping(&recording, root_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);

    assert!(!continuation_writes.is_empty());
    assert!(!sb_writes.is_empty());
    assert_eq!(chunk_zero_writes.len(), 1);
    let continuation_last = *continuation_writes.last().unwrap();
    let sb_first = sb_writes[0];
    let sb_last = *sb_writes.last().unwrap();
    let chunk_zero_idx = chunk_zero_writes[0];

    let barrier_before_sb = syncs
        .iter()
        .copied()
        .find(|&idx| idx > continuation_last && idx < sb_first);
    let barrier_before_chunk_zero = syncs
        .iter()
        .copied()
        .find(|&idx| idx > sb_last && idx < chunk_zero_idx);
    let barrier_after_chunk_zero = syncs.iter().copied().find(|&idx| idx > chunk_zero_idx);
    assert!(
        barrier_before_sb.is_some(),
        "missing Phase 1 -> Phase 2 barrier: {recording:?}"
    );
    assert!(
        barrier_before_chunk_zero.is_some(),
        "missing Phase 2 -> Stage 3b barrier: {recording:?}"
    );
    assert!(
        barrier_after_chunk_zero.is_some(),
        "missing Stage 3b -> Phase 5 barrier: {recording:?}"
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.header_address().unwrap(), addr.get());
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String(long_value)
    );
    drop(file);
}

#[test]
fn subsequent_switches_update_continuation_chunk_in_place_when_fitting_and_reclaim_superseded_chunk_when_growing_or_straddling()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("subsequent_switches.h5");
    let addr = build_dataset_file(&path, FixtureKind::PersistentFsmAggr, 0, "init");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = support::superblock_range(&engine);

    let mut split_region = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut split_region,
        "tag",
        &AttrValue::String("a".repeat(200)),
    );
    assert!(!commit_v2_header_update(
        &mut engine,
        addr,
        &split_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    ));
    let split_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(split_chunks.len(), 2);
    let root_span = split_chunks[0].span;
    let cont1_span = split_chunks[1].span;
    assert!(cont1_span.within_single_physical_sector());

    let mut fitting_region = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut fitting_region,
        "tag",
        &AttrValue::String("b".repeat(160)),
    );
    let len_before = engine.image.len();
    let reused_before = engine.space.reused_allocations();

    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &fitting_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    let option_a_recording = disk_log::finish();
    assert!(took_option_a);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    assert!(support::write_event_indices_overlapping(&option_a_recording, root_span).is_empty());
    assert!(support::write_event_indices_overlapping(&option_a_recording, sb_range).is_empty());
    assert_eq!(
        support::write_event_indices_overlapping(&option_a_recording, cont1_span).len(),
        1
    );
    assert_eq!(
        support::sync_event_indices(&option_a_recording, Synchronization::All).len(),
        1
    );

    let mut grown_region = gather_messages(&engine, addr);
    let grown_value = "c".repeat(280);
    support::set_compact_attribute(
        &mut grown_region,
        "tag",
        &AttrValue::String(grown_value.clone()),
    );

    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &grown_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    let grow_recording = disk_log::finish();
    assert!(!took_option_a);

    let grown_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(grown_chunks.len(), 2);
    let cont2_span = grown_chunks[1].span;
    assert_ne!(cont2_span.start(), cont1_span.start());
    assert!(cont2_span.within_single_physical_sector());

    let chunk_zero_writes: Vec<_> = grow_recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => {
                let range = FileRange::new(PhysicalAddress::new(offset), requested as u64).ok()?;
                range.overlaps(root_span).then_some(range)
            }
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } => None,
        })
        .collect();
    assert_eq!(chunk_zero_writes.len(), 1);
    assert_eq!(
        chunk_zero_writes[0].length(),
        ObjectHeaderContinuation::body_len(engine.context.widths()) as u64
            + object_header::OBJECT_HEADER_CHECKSUM_SIZE as u64
    );
    assert!(
        space_covers_range(&engine, cont1_span),
        "Phase 5 must reclaim old continuation chunk ({cont1_span:?}) into SessionSpace"
    );

    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let current_msgs = gather_messages(&engine, addr);
    let straddle_continuation =
        ObjectHeaderContinuationChunk::new(grown_chunks[0].layout(), widths, &current_msgs)
            .unwrap()
            .to_bytes()
            .unwrap();
    let cur_len = engine.image.len();
    let next_sector = cur_len.div_ceil(PHYSICAL_SECTOR_SIZE) * PHYSICAL_SECTOR_SIZE;
    let pad = if next_sector - 16 >= cur_len {
        next_sector - 16 - cur_len
    } else {
        next_sector + PHYSICAL_SECTOR_SIZE - 16 - cur_len
    };
    if pad > 0 {
        let _ = engine.append(&vec![0u8; pad as usize]).unwrap();
    }
    let straddle_phys = PhysicalAddress::new(engine.append(&straddle_continuation).unwrap());
    let straddle_span = FileRange::new(straddle_phys, straddle_continuation.len() as u64).unwrap();
    assert!(!straddle_span.within_single_physical_sector());
    let straddle_cont = ObjectHeaderContinuation::new(
        addresses.to_stored(straddle_phys).unwrap(),
        straddle_span.length(),
        widths,
    )
    .unwrap();
    let prev_root = grown_chunks[0].root_chunk().unwrap();
    let chunk_zero = ObjectHeaderContinuedChunkZero::new(
        grown_chunks[0].props(),
        widths,
        prev_root.prefix().size_width(),
        root_span.length(),
        &[],
        straddle_cont,
    )
    .unwrap();
    engine
        .write_at(root_span.start().get(), &chunk_zero.to_bytes().unwrap())
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();

    let mut after_straddle_region = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut after_straddle_region,
        "tag",
        &AttrValue::String("d".repeat(120)),
    );
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &after_straddle_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    assert!(!took_option_a);
    let healed_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(healed_chunks.len(), 2);
    assert!(healed_chunks[1].span.within_single_physical_sector());
    assert!(
        space_covers_range(&engine, straddle_span),
        "Phase 5 must reclaim straddling OCHK ({straddle_span:?}) into SessionSpace"
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("d".repeat(120))
    );
    drop(file);
}

#[test]
fn multi_continuation_header_consolidates_and_reclaims_all_superseded_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_cont.h5");
    let addr = build_dataset_file(&path, FixtureKind::PersistentFsmAggr, 0, "seed");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let orig_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(orig_chunks.len(), 1);
    let root_span = orig_chunks[0].span;
    let props = orig_chunks[0].props();
    let msgs = gather_messages(&engine, addr);

    let mut part1 = OhRegion::empty(widths, props);
    let mut part2 = OhRegion::empty(widths, props);
    let mut pos = 0;
    let mut index = 0usize;
    while let Some(record) = msgs.next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if index == 0 {
            part1.push_bytes(&msgs[range]);
        } else {
            part2.push_bytes(&msgs[range]);
        }
        index += 1;
    }

    let ochk2_bytes = ObjectHeaderContinuationChunk::new(props.layout, widths, &part2)
        .unwrap()
        .to_bytes()
        .unwrap();
    let ochk2_phys = PhysicalAddress::new(engine.append(&ochk2_bytes).unwrap());
    let ochk2_span = FileRange::new(ochk2_phys, ochk2_bytes.len() as u64).unwrap();
    let cont2 = ObjectHeaderContinuation::new(
        addresses.to_stored(ochk2_phys).unwrap(),
        ochk2_span.length(),
        widths,
    )
    .unwrap();
    let ochk1_len = object_header::MIN_CONTINUATION_CHUNK_LEN
        + part1.len() as u64
        + ObjectHeaderContinuation::record_len(props.layout, widths) as u64;
    let ochk1_bytes = ObjectHeaderContinuationChunk::with_continuation(
        props.layout,
        widths,
        ochk1_len,
        &part1,
        cont2,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let ochk1_phys = PhysicalAddress::new(engine.append(&ochk1_bytes).unwrap());
    let ochk1_span = FileRange::new(ochk1_phys, ochk1_bytes.len() as u64).unwrap();
    let cont1 = ObjectHeaderContinuation::new(
        addresses.to_stored(ochk1_phys).unwrap(),
        ochk1_span.length(),
        widths,
    )
    .unwrap();
    let chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        props,
        widths,
        root_span.length(),
        &[],
        cont1,
    )
    .unwrap();
    engine
        .write_at(root_span.start().get(), &chunk_zero.to_bytes().unwrap())
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();

    let pre_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(pre_chunks.len(), 3);
    assert_eq!(pre_chunks[1].span, ochk1_span);
    assert_eq!(pre_chunks[2].span, ochk2_span);

    let mut updated = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut updated,
        "tag",
        &AttrValue::String("consolidated".into()),
    );

    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    assert!(!took_option_a);

    let post_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(post_chunks.len(), 2);
    assert!(post_chunks[1].span.within_single_physical_sector());
    assert!(
        space_covers_range(&engine, ochk1_span),
        "Phase 5 must reclaim ochk1 ({ochk1_span:?})"
    );
    assert!(
        space_covers_range(&engine, ochk2_span),
        "Phase 5 must reclaim ochk2 ({ochk2_span:?})"
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("consolidated".into())
    );
    drop(file);
}

#[test]
fn retained_dataspace_stays_in_chunk_zero_when_room_permits_and_moves_to_continuation_when_tight() {
    let dir = tempfile::tempdir().unwrap();
    let spacious_path = dir.path().join("retain_dataspace.h5");
    let addr = build_dataset_file(&spacious_path, FixtureKind::NonPersistentNone, 0, "initial");

    let mut engine = support::open_engine(
        &spacious_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut updated = gather_messages(&engine, addr);
    support::set_compact_attribute(&mut updated, "tag", &AttrValue::String("x".repeat(220)));

    assert!(!commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    ));
    let after_split = support::read_object_chunks(&engine, addr);
    assert_eq!(after_split.len(), 2);
    assert!(chunk_message_types(&after_split[0]).contains(&MessageType::DATASPACE));
    assert!(
        chunk_message_types(&after_split[0]).contains(&MessageType::OBJECT_HEADER_CONTINUATION)
    );
    assert!(!chunk_message_types(&after_split[1]).contains(&MessageType::DATASPACE));

    let mut continuation_edit = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut continuation_edit,
        "tag",
        &AttrValue::String("y".repeat(180)),
    );
    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &continuation_edit,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    );
    let recording = disk_log::finish();
    assert!(took_option_a);
    assert!(support::write_event_indices_overlapping(&recording, after_split[0].span).is_empty());

    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&spacious_path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("y".repeat(180))
    );
    drop(file);

    let tight_path = dir.path().join("tight_dataspace.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(&tight_path).unwrap();
    let tight_addr = support::dataset_header_address(&tight_path, "data");

    let mut engine = support::open_engine(
        &tight_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let orig = support::read_object_chunks(&engine, tight_addr);
    let orig_msgs = gather_messages(&engine, tight_addr);
    let ds_len = orig_msgs
        .splice_first(MessageType::DATASPACE)
        .unwrap()
        .unwrap()
        .record()
        .range()
        .len();
    let min_empty =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(orig[0].props(), widths, 0).unwrap();
    let min_with_ds =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(orig[0].props(), widths, ds_len).unwrap();
    assert!(min_empty < min_with_ds);

    let continuation_bytes =
        ObjectHeaderContinuationChunk::new(orig[0].layout(), widths, &orig_msgs)
            .unwrap()
            .to_bytes()
            .unwrap();
    let continuation_phys = PhysicalAddress::new(engine.append(&continuation_bytes).unwrap());
    let cont = ObjectHeaderContinuation::new(
        addresses.to_stored(continuation_phys).unwrap(),
        continuation_bytes.len() as u64,
        widths,
    )
    .unwrap();
    let tight_chunk_zero =
        ObjectHeaderContinuedChunkZero::with_minimum_len(orig[0].props(), widths, &[], cont)
            .unwrap()
            .to_bytes()
            .unwrap();
    assert_eq!(tight_chunk_zero.len(), min_empty);
    engine
        .write_at(orig[0].span.start().get(), &tight_chunk_zero)
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();

    let mut grown = gather_messages(&engine, tight_addr);
    support::set_compact_attribute(&mut grown, "extra", &AttrValue::String("z".repeat(200)));
    assert!(!commit_v2_header_update(
        &mut engine,
        tight_addr,
        &grown,
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE),
        TimestampUpdate::Preserve,
    ));
    let tight_after = support::read_object_chunks(&engine, tight_addr);
    assert_eq!(tight_after.len(), 2);
    assert!(!chunk_message_types(&tight_after[0]).contains(&MessageType::DATASPACE));
    assert!(chunk_message_types(&tight_after[1]).contains(&MessageType::DATASPACE));

    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&tight_path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(
        dataset.attr("extra").unwrap().unwrap().value().unwrap(),
        AttrValue::String("z".repeat(200))
    );
    drop(file);
}

#[test]
fn oversized_chunk_zero_shrinks_to_single_sector_chunk_zero_and_reclaims_tail_into_session_space() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oversized_chunk0.h5");
    let initial_big = "M".repeat(640);
    let addr = build_dataset_file(&path, FixtureKind::PersistentFsmAggr, 0, &initial_big);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let before = support::read_object_chunks(&engine, addr);
    assert_eq!(before.len(), 1);
    let old_span = before[0].span;
    assert!(old_span.length() > PHYSICAL_SECTOR_SIZE);
    let sector_remaining = PHYSICAL_SECTOR_SIZE - (old_span.start().get() % PHYSICAL_SECTOR_SIZE);
    let min_chunk_zero = ObjectHeaderContinuedChunkZero::minimum_chunk_len(
        before[0].props(),
        engine.context.widths(),
        0,
    )
    .unwrap() as u64;
    assert!(sector_remaining >= min_chunk_zero);

    let mut updated = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut updated,
        "tag",
        &AttrValue::String("shrunk_value".into()),
    );

    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    let recording = disk_log::finish();
    assert!(!took_option_a);

    let after = support::read_object_chunks(&engine, addr);
    assert_eq!(after.len(), 2);
    let new_chunk_zero_span = after[0].span;
    assert_eq!(new_chunk_zero_span.start(), old_span.start());
    assert_eq!(new_chunk_zero_span.length(), min_chunk_zero);
    assert!(new_chunk_zero_span.within_single_physical_sector());
    assert!(after[1].span.within_single_physical_sector());

    let expected_tail_len = old_span.length() - new_chunk_zero_span.length();
    let tail_range = FileRange::new(new_chunk_zero_span.end(), expected_tail_len).unwrap();
    assert!(
        space_covers_range(&engine, tail_range),
        "Phase 5 must reclaim the chunk-0 tail ({tail_range:?}) into SessionSpace"
    );

    let chunk_zero_writes: Vec<_> = recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => {
                let range = FileRange::new(PhysicalAddress::new(offset), requested as u64).ok()?;
                range.overlaps(old_span).then_some(range)
            }
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } => None,
        })
        .collect();
    assert_eq!(chunk_zero_writes.len(), 1);
    assert!(chunk_zero_writes[0].within_single_physical_sector());
    assert!(chunk_zero_writes[0].end() <= new_chunk_zero_span.end());

    let reuse_req = ReservationRequest::new(
        NonZeroByteLength::new(300).unwrap(),
        AllocationClass::Metadata,
    )
    .within_physical_sector(engine.context.superblock().base_address());
    let reused_before = engine.space.reused_allocations();
    let placement = engine.reserve_request(reuse_req).unwrap();
    assert!(engine.space.reused_allocations() > reused_before);
    let placed_range = FileRange::new(PhysicalAddress::new(placement.address()), 300).unwrap();
    assert!(placed_range.within_single_physical_sector());
    assert!(
        placed_range.start() >= tail_range.start() && placed_range.end() <= tail_range.end(),
        "expected reuse from reclaimed tail {tail_range:?}, got {placed_range:?}"
    );
    drop(engine);

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("shrunk_value".into())
    );
    drop(file);
}

#[test]
fn persistent_page_oversized_chunk_zero_shrink_keeps_partial_tail_edges_out_of_small_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("persistent_page_oversized.h5");
    let initial_big = "P".repeat(1_150);
    let initial_addr = build_dataset_file(&path, FixtureKind::PersistentPage, 0, &initial_big);

    let addr = {
        let mut setup = support::open_engine(
            &path,
            SyncPolicy::Always,
            Some(WriteBuffering::Unbuffered),
            MetadataCacheConfig::disabled(),
        );
        let addresses = setup.context.address_map();
        let orig = support::read_object_chunks(&setup, initial_addr);
        assert_eq!(orig.len(), 1);
        let raw_oversized = orig[0].raw_bytes().to_vec();
        let placed_id = setup.place_object_header(&raw_oversized).unwrap();
        let placed_addr = placed_id.header_address();

        let root_addr = addresses
            .to_physical(setup.context.superblock().root_group_address())
            .unwrap();
        let root_chunks = support::read_object_chunks(&setup, root_addr);
        assert_eq!(root_chunks.len(), 1);
        let old_stored = addresses
            .to_stored(initial_addr)
            .unwrap()
            .get()
            .to_le_bytes();
        let new_stored = addresses
            .to_stored(placed_addr)
            .unwrap()
            .get()
            .to_le_bytes();
        let mut root_region = gather_messages(&setup, root_addr);
        let bytes = root_region.bytes_mut();
        let pos = bytes
            .windows(old_stored.len())
            .position(|window| window == old_stored)
            .expect("root group link must point to dataset header");
        bytes[pos..pos + new_stored.len()].copy_from_slice(&new_stored);
        let new_root = root_chunks[0].props().encode_header(&root_region);
        assert_eq!(new_root.len() as u64, root_chunks[0].span.length());
        setup
            .write_at(root_chunks[0].span.start().get(), &new_root)
            .unwrap();
        setup.fsm_dirty = true;
        setup.close_session(false).unwrap();
        placed_addr
    };

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let page_size = engine.space.page_size().unwrap().get();
    assert_eq!(page_size, PHYSICAL_SECTOR_SIZE);
    let addresses = engine.context.address_map();

    let before = support::read_object_chunks(&engine, addr);
    assert_eq!(before.len(), 1);
    let old_span = before[0].span;
    let old_stored_start = addresses.to_stored(old_span.start()).unwrap().get();
    assert_eq!(old_stored_start % page_size, 0);
    assert!(old_span.length() > 2 * page_size);
    assert_ne!(old_span.length() % page_size, 0);

    let mut updated = gather_messages(&engine, addr);
    support::set_compact_attribute(
        &mut updated,
        "tag",
        &AttrValue::String("paged_shrunk".into()),
    );

    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    );
    assert!(!took_option_a);

    let after = support::read_object_chunks(&engine, addr);
    assert_eq!(after.len(), 2);
    let chunk_zero_span = after[0].span;
    assert_eq!(chunk_zero_span.start(), old_span.start());
    assert!(chunk_zero_span.within_single_physical_sector());
    assert!(after[1].span.within_single_physical_sector());

    let tail_start = addresses.to_stored(chunk_zero_span.end()).unwrap().get();
    let tail_end = addresses.to_stored(old_span.end()).unwrap().get();
    let interior_start = tail_start.div_ceil(page_size) * page_size;
    let interior_end = (tail_end / page_size) * page_size;
    assert!(tail_start < interior_start);
    assert!(interior_start < interior_end);
    assert!(interior_end < tail_end);

    let sections = engine.space.paged_sections().unwrap().unwrap();
    for extent in sections.metadata() {
        assert!(
            extent.end().get() <= tail_start || extent.start().get() >= tail_end,
            "generic-large chunk-0 tail ({tail_start}..{tail_end}) leaked into PagedSmallMetadata: {extent:?}"
        );
    }
    for extent in sections.raw() {
        let overlaps_leading =
            extent.start().get() < interior_start && extent.end().get() > tail_start;
        assert!(
            !overlaps_leading,
            "partial leading tail edge leaked into PagedSmallRaw: {extent:?}"
        );
        if extent.start().get() < tail_end && extent.end().get() > tail_start {
            assert_eq!(
                extent.start().get() % page_size,
                0,
                "promoted tail page must be page-aligned: {extent:?}"
            );
            assert_eq!(
                extent.len().get() % page_size,
                0,
                "promoted tail page must be a whole-page multiple: {extent:?}"
            );
        }
    }
    assert!(
        sections.raw().iter().any(|extent| {
            extent.start().get() <= interior_start && extent.end().get() >= interior_end
        }),
        "complete interior page ({interior_start}..{interior_end}) should be promoted to reusable whole-page space"
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened_engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let persisted_sections = reopened_engine.space.paged_sections().unwrap().unwrap();
    for extent in persisted_sections.metadata() {
        assert!(
            extent.end().get() <= tail_start || extent.start().get() >= interior_start,
            "persisted PagedSmallMetadata must not contain partial leading tail edge: {extent:?}"
        );
    }
    for extent in persisted_sections.raw() {
        assert!(
            extent.end().get() <= tail_start || extent.start().get() >= interior_start,
            "persisted PagedSmallRaw must not contain partial leading tail edge: {extent:?}"
        );
    }
    drop(reopened_engine);

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("paged_shrunk".into())
    );
    drop(file);
}

#[rstest]
#[case::single_sector_timestamped_explicit(false, TimestampUpdate::Touch(1_750_000_000))]
#[case::straddling_timestamped_explicit(true, TimestampUpdate::Touch(1_750_000_000))]
#[case::straddling_timestamped_current_time(true, TimestampUpdate::CurrentTime)]
fn straddling_and_timestamped_headers_succeed_and_survive_crash_replay(
    #[case] straddling: bool,
    #[case] timestamp_update: TimestampUpdate,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("straddling_timed.h5");
    let addr = build_timestamped_dataset_file(&path, straddling, FileSpaceSettings::none());

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let sb_range = support::superblock_range(&engine);
    let before_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(before_chunks.len(), 1);
    assert_eq!(
        before_chunks[0].span.within_single_physical_sector(),
        !straddling
    );
    assert_eq!(before_chunks[0].props().times, Some(SAMPLE_TIMES));

    let mut split_msgs = gather_messages(&engine, addr);
    let split_tag = "s".repeat(220);
    support::set_compact_attribute(
        &mut split_msgs,
        "tag",
        &AttrValue::String(split_tag.clone()),
    );
    let base_bytes_1 = engine.image.disk_bytes().unwrap();

    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &split_msgs,
        ChunkZeroRetention::None,
        timestamp_update,
    );
    let recording_1 = disk_log::finish();
    assert!(!took_option_a);

    let after_split = support::read_object_chunks(&engine, addr);
    assert_eq!(after_split.len(), 2);
    let split_times = after_split[0].props().times.unwrap();
    assert_eq!(
        (split_times.access(), split_times.birth()),
        (SAMPLE_TIMES.access(), SAMPLE_TIMES.birth())
    );
    match timestamp_update {
        TimestampUpdate::Touch(t) => {
            assert_eq!((split_times.modification(), split_times.change()), (t, t))
        }
        TimestampUpdate::CurrentTime => {
            assert!(split_times.modification() >= SAMPLE_TIMES.modification());
            assert!(split_times.change() >= SAMPLE_TIMES.change());
        }
        TimestampUpdate::Preserve => panic!("expected Touch or CurrentTime timestamp update"),
    }

    assert_all_ordered_prefix_kills_valid(
        &base_bytes_1,
        &recording_1,
        addr,
        &[5, 6, 7, 8],
        "old_time_tag",
        &split_tag,
        Some((SAMPLE_TIMES, split_times)),
    );

    let next_update = TimestampUpdate::Touch(1_800_000_000);
    let mut second_msgs = gather_messages(&engine, addr);
    let second_tag = "t".repeat(180);
    support::set_compact_attribute(
        &mut second_msgs,
        "tag",
        &AttrValue::String(second_tag.clone()),
    );
    let base_bytes_2 = engine.image.disk_bytes().unwrap();
    let len_before_second = engine.image.len();
    let reused_before_second = engine.space.reused_allocations();

    disk_log::start();
    let took_option_a = commit_v2_header_update(
        &mut engine,
        addr,
        &second_msgs,
        ChunkZeroRetention::None,
        next_update,
    );
    let recording_2 = disk_log::finish();

    let after_second = support::read_object_chunks(&engine, addr);
    assert_eq!(after_second.len(), 2);
    let second_times = after_second[0].props().times.unwrap();
    assert_eq!(
        second_times,
        SAMPLE_TIMES
            .with_modification(1_800_000_000)
            .with_change(1_800_000_000)
    );

    if straddling {
        assert!(!took_option_a);
        assert_all_ordered_prefix_kills_valid(
            &base_bytes_2,
            &recording_2,
            addr,
            &[5, 6, 7, 8],
            &split_tag,
            &second_tag,
            Some((split_times, second_times)),
        );
    } else {
        assert!(took_option_a);
        assert_eq!(after_second[1].span, after_split[1].span);
        assert_eq!(engine.image.len(), len_before_second);
        assert_eq!(engine.space.reused_allocations(), reused_before_second);
        assert!(support::write_event_indices_overlapping(&recording_2, sb_range).is_empty());

        let continuation_writes =
            support::write_event_indices_overlapping(&recording_2, after_split[1].span);
        let root_writes =
            support::write_event_indices_overlapping(&recording_2, after_split[0].span);
        let syncs = support::sync_event_indices(&recording_2, Synchronization::All);
        assert_eq!(continuation_writes.len(), 1);
        assert_eq!(root_writes.len(), 1);
        assert_eq!(syncs.len(), 2);
        assert!(continuation_writes[0] < syncs[0]);
        assert!(syncs[0] < root_writes[0]);
        assert!(root_writes[0] < syncs[1]);

        let trace = PowerLossTrace::parse(base_bytes_2, &recording_2).unwrap();
        assert_eq!(trace.epochs().len(), 2);
        let mut observed = BTreeSet::new();
        let report = trace.check_states(&PowerLossConfig::default(), |state| {
            require_disjoint_from_torn_writes(
                &recording_2,
                &state.torn_operations(),
                after_split[0].span,
            )?;
            require_disjoint_from_torn_writes(
                &recording_2,
                &state.torn_operations(),
                after_split[1].span,
            )?;
            let chunks = object_header::read_oh_chunks(
                &BytesSource::new(state.bytes()),
                addr,
                base_map,
                widths,
            )
            .map_err(|err| format!("checksum verification failed: {err:?}"))?;
            let actual_times = chunks[0]
                .props()
                .times
                .ok_or_else(|| "missing object timestamps".to_owned())?;
            let file = File::from_bytes(state.bytes().to_vec())
                .map_err(|err| format!("File::from_bytes failed: {err:?}"))?;
            let dataset = file
                .dataset("data")
                .map_err(|err| format!("dataset open failed: {err:?}"))?;
            if dataset
                .read::<i32>()
                .map_err(|err| format!("dataset read failed: {err:?}"))?
                != [5, 6, 7, 8]
            {
                return Err("dataset values corrupted".into());
            }
            let AttrValue::String(tag) = dataset
                .attr("tag")
                .map_err(|err| format!("attr open failed: {err:?}"))?
                .ok_or_else(|| "missing tag attribute".to_owned())?
                .value()
                .map_err(|err| format!("attr decode failed: {err:?}"))?
            else {
                return Err("unexpected tag attribute type".into());
            };
            let allowed = (tag == split_tag && actual_times == split_times)
                || (tag == second_tag && actual_times == split_times)
                || (tag == second_tag && actual_times == second_times);
            if !allowed {
                return Err(format!(
                    "unexpected power-loss pair: tag={tag:?}, times={actual_times:?}"
                ));
            }
            observed.insert((tag, (actual_times.modification(), actual_times.change())));
            Ok(())
        });
        report.assert_clean("single-sector-split-continuation-and-root-timestamp-in-place");
        assert_eq!(
            observed,
            BTreeSet::from([
                (
                    split_tag.clone(),
                    (split_times.modification(), split_times.change())
                ),
                (
                    second_tag.clone(),
                    (split_times.modification(), split_times.change())
                ),
                (
                    second_tag.clone(),
                    (second_times.modification(), second_times.change()),
                ),
            ])
        );

        let mut growing_msgs = gather_messages(&engine, addr);
        let growing_tag = "g".repeat(260);
        support::set_compact_attribute(
            &mut growing_msgs,
            "tag",
            &AttrValue::String(growing_tag.clone()),
        );
        let took_option_a = commit_v2_header_update(
            &mut engine,
            addr,
            &growing_msgs,
            ChunkZeroRetention::None,
            TimestampUpdate::Touch(1_850_000_000),
        );
        assert!(!took_option_a);
        let after_growth = support::read_object_chunks(&engine, addr);
        assert_ne!(after_growth[1].span, after_second[1].span);
        assert_eq!(
            after_growth[0].props().times,
            Some(
                SAMPLE_TIMES
                    .with_modification(1_850_000_000)
                    .with_change(1_850_000_000)
            )
        );
    }

    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn split_timestamped_persistent_high_threshold_updates_keep_file_length_constant_across_timestamp_ticks()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("persistent_high_threshold_ticks.h5");
    let addr = build_timestamped_dataset_file(
        &path,
        false,
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(u64::MAX),
    );

    {
        let mut engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            Some(WriteBuffering::Unbuffered),
            MetadataCacheConfig::disabled(),
        );
        let mut split_msgs = gather_messages(&engine, addr);
        support::set_compact_attribute(
            &mut split_msgs,
            "tag",
            &AttrValue::String("seed_payload_".to_owned() + &"a".repeat(200)),
        );
        assert!(!commit_v2_header_update(
            &mut engine,
            addr,
            &split_msgs,
            ChunkZeroRetention::None,
            TimestampUpdate::Touch(1_700_000_000),
        ));
        engine.close_session(false).unwrap();
    }

    let baseline_len = fs::metadata(&path).unwrap().len();
    for tick in 1u32..=6 {
        let mut engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            Some(WriteBuffering::Unbuffered),
            MetadataCacheConfig::disabled(),
        );
        let sb_range = support::superblock_range(&engine);
        let mut updated = gather_messages(&engine, addr);
        let value = format!("tick_{tick:03}_") + &"b".repeat(200);
        support::set_compact_attribute(&mut updated, "tag", &AttrValue::String(value.clone()));

        disk_log::start();
        let took_option_a = commit_v2_header_update(
            &mut engine,
            addr,
            &updated,
            ChunkZeroRetention::None,
            TimestampUpdate::Touch(1_700_000_000 + tick),
        );
        let recording = disk_log::finish();

        assert!(took_option_a);
        assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
        assert_eq!(engine.image.len(), baseline_len);
        engine.close_session(false).unwrap();
        drop(engine);

        assert_eq!(fs::metadata(&path).unwrap().len(), baseline_len);
        let reopened = File::open(&path).unwrap();
        assert_eq!(
            reopened
                .dataset("data")
                .unwrap()
                .attr("tag")
                .unwrap()
                .unwrap()
                .value()
                .unwrap(),
            AttrValue::String(value)
        );
        drop(reopened);
    }
}

#[test]
fn undersized_narrow_root_header_returns_undersized_outcome_with_zero_writes_or_allocations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("undersized_narrow.h5");

    let widths = Widths::new(2, 2);
    let sb_placeholder = v2_superblock::Superblock::new(widths).build();
    let root_addr = sb_placeholder.len() as u64;
    let empty_root = independent::Header::new().build();
    assert_eq!(empty_root.len(), 11);
    let total_eof = root_addr + empty_root.len() as u64;
    let sb_bytes = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(total_eof)
        .build();
    let mut image = Vec::with_capacity(total_eof as usize);
    image.extend_from_slice(&sb_bytes);
    image.extend_from_slice(&empty_root);
    fs::write(&path, &image).unwrap();
    let before_bytes = fs::read(&path).unwrap();

    let engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let root_phys = PhysicalAddress::new(root_addr);
    let chunks = support::read_object_chunks(&engine, root_phys);
    assert_eq!(chunks.len(), 1);
    let mut updated = gather_messages(&engine, root_phys);
    updated
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[0xAB; 32])
        .unwrap();

    let len_before = engine.image.len();
    let reused_before = engine.space.reused_allocations();
    disk_log::start();
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::CurrentTime,
    )
    .unwrap();
    let recording = disk_log::finish();

    let V2HeaderUpdatePlan::UndersizedFirstBlock {
        span,
        minimum_chunk_zero_len,
    } = plan
    else {
        panic!("expected UndersizedFirstBlock, got {plan:?}");
    };
    assert_eq!(span, chunks[0].span);
    assert_eq!(minimum_chunk_zero_len, 19);
    assert!(recording.events.is_empty());
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before_bytes);
}

#[rstest]
#[case::non_persistent_none(FixtureKind::NonPersistentNone)]
#[case::persistent_fsm_aggr(FixtureKind::PersistentFsmAggr)]
fn power_loss_replay_for_first_split_and_subsequent_continuation_switch_reads_complete_old_or_new_header(
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_splits.h5");
    let addr = build_dataset_file(&path, kind, 0, "state_0");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();

    let before_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(before_chunks.len(), 1);
    assert!(before_chunks[0].span.within_single_physical_sector());
    let root_span = before_chunks[0].span;

    let mut split_region = gather_messages(&engine, addr);
    let state_1 = "1".repeat(220);
    support::set_compact_attribute(
        &mut split_region,
        "tag",
        &AttrValue::String(state_1.clone()),
    );
    let base_bytes_1 = engine.image.disk_bytes().unwrap();

    disk_log::start();
    assert!(!commit_v2_header_update(
        &mut engine,
        addr,
        &split_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    ));
    let recording_1 = disk_log::finish();

    let trace_1 = PowerLossTrace::parse(base_bytes_1, &recording_1).unwrap();
    let mut observed_1 = BTreeSet::new();
    let report_1 = trace_1.check_states(&PowerLossConfig::default(), |state| {
        require_disjoint_from_torn_writes(&recording_1, &state.torn_operations(), root_span)?;
        object_header::read_oh_chunks(&BytesSource::new(state.bytes()), addr, base_map, widths)
            .map_err(|err| format!("checksum verification failed: {err:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|err| format!("File::from_bytes failed: {err:?}"))?;
        let dataset = file
            .dataset("data")
            .map_err(|err| format!("dataset open failed: {err:?}"))?;
        if dataset
            .read::<i32>()
            .map_err(|err| format!("read failed: {err:?}"))?
            != [10, 20, 30, 40]
        {
            return Err("dataset values corrupted".into());
        }
        let attr = dataset
            .attr("tag")
            .map_err(|err| format!("attr open failed: {err:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|err| format!("attr decode failed: {err:?}"))?;
        match attr {
            Some(AttrValue::String(value)) if value == "state_0" || value == state_1 => {
                observed_1.insert(value);
                Ok(())
            }
            other => Err(format!("unexpected tag value: {other:?}")),
        }
    });
    report_1.assert_clean("first-split-single-sector");
    assert_eq!(
        observed_1,
        ["state_0", state_1.as_str()]
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
    );

    let mut grow_region = gather_messages(&engine, addr);
    let state_2 = "2".repeat(300);
    support::set_compact_attribute(&mut grow_region, "tag", &AttrValue::String(state_2.clone()));
    let base_bytes_2 = engine.image.disk_bytes().unwrap();

    disk_log::start();
    assert!(!commit_v2_header_update(
        &mut engine,
        addr,
        &grow_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    ));
    let recording_2 = disk_log::finish();
    drop(engine);

    let trace_2 = PowerLossTrace::parse(base_bytes_2, &recording_2).unwrap();
    let mut observed_2 = BTreeSet::new();
    let report_2 = trace_2.check_states(&PowerLossConfig::default(), |state| {
        require_disjoint_from_torn_writes(&recording_2, &state.torn_operations(), root_span)?;
        let verified =
            object_header::read_oh_chunks(&BytesSource::new(state.bytes()), addr, base_map, widths)
                .map_err(|err| format!("checksum verification failed: {err:?}"))?;
        if verified.len() != 2 {
            return Err(format!("expected 2 chunks, got {}", verified.len()));
        }
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|err| format!("File::from_bytes failed: {err:?}"))?;
        let dataset = file
            .dataset("data")
            .map_err(|err| format!("dataset open failed: {err:?}"))?;
        if dataset
            .read::<i32>()
            .map_err(|err| format!("read failed: {err:?}"))?
            != [10, 20, 30, 40]
        {
            return Err("dataset values corrupted".into());
        }
        let attr = dataset
            .attr("tag")
            .map_err(|err| format!("attr open failed: {err:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|err| format!("attr decode failed: {err:?}"))?;
        match attr {
            Some(AttrValue::String(value)) if value == state_1 || value == state_2 => {
                observed_2.insert(value);
                Ok(())
            }
            other => Err(format!("unexpected tag value: {other:?}")),
        }
    });
    report_2.assert_clean("subsequent-continuation-switch-single-sector");
    assert_eq!(
        observed_2,
        [state_1, state_2].into_iter().collect::<BTreeSet<_>>()
    );
}

#[test]
fn power_loss_replay_for_oversized_chunk_zero_shrink_reads_complete_old_or_new_header() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_oversized_shrink.h5");
    let old_tag = "O".repeat(640);
    let addr = build_dataset_file(&path, FixtureKind::PersistentFsmAggr, 0, &old_tag);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let old_span = support::read_object_chunks(&engine, addr)[0].span;
    assert!(old_span.length() > PHYSICAL_SECTOR_SIZE);

    let mut updated = gather_messages(&engine, addr);
    let new_tag = "N".repeat(120);
    support::set_compact_attribute(&mut updated, "tag", &AttrValue::String(new_tag.clone()));
    let base_bytes = engine.image.disk_bytes().unwrap();

    disk_log::start();
    assert!(!commit_v2_header_update(
        &mut engine,
        addr,
        &updated,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    ));
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_disjoint_from_torn_writes(&recording, &state.torn_operations(), old_span)?;
        object_header::read_oh_chunks(&BytesSource::new(state.bytes()), addr, base_map, widths)
            .map_err(|err| format!("checksum verification failed: {err:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|err| format!("File::from_bytes failed: {err:?}"))?;
        let dataset = file
            .dataset("data")
            .map_err(|err| format!("dataset open failed: {err:?}"))?;
        if dataset
            .read::<i32>()
            .map_err(|err| format!("read failed: {err:?}"))?
            != [10, 20, 30, 40]
        {
            return Err("dataset values corrupted".into());
        }
        let attr = dataset
            .attr("tag")
            .map_err(|err| format!("attr open failed: {err:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|err| format!("attr decode failed: {err:?}"))?;
        match attr {
            Some(AttrValue::String(value)) if value == old_tag || value == new_tag => {
                observed.insert(value);
                Ok(())
            }
            other => Err(format!("unexpected tag value: {other:?}")),
        }
    });
    report.assert_clean("oversized-chunk-zero-shrink");
    assert_eq!(
        observed,
        [old_tag, new_tag].into_iter().collect::<BTreeSet<_>>()
    );
}

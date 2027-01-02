use alloc::collections::BTreeSet;
use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
use hdf5_pure_core::{AttrValue, CharacterSet, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::write;
use hdf5_pure_format::__private::{
    LinkMessageView, MessageFlags, ObjectHeaderContinuedChunkZero, ObjectHeaderPrefix, ObjectTimes,
};
use rstest::rstest;
use test_util::disk_log::{self, IoEvent, Synchronization};
use test_util::object_header::v2 as independent;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};

use super::support::{self, FixtureKind};
use crate::edit::WriteEngine;
use crate::edit::commit::fixed_header::{FixedHeaderSwitches, LiveWrite, SwitchStage};
use crate::edit::object_header::fixed_v2::{ChunkZeroRetention, V2HeaderUpdatePlan};
use crate::edit::object_header::fixed_v2_counts::{
    V2ObjectRevisionPlan, V2ObjectRevisionSpec, V2ReferenceCountError,
};
use crate::edit::object_header::{self, OhRegion, TimestampUpdate};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::{File, FileBuilder, LibVer, SyncPolicy};

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(1_700_000_000)
    .with_modification(1_700_000_100)
    .with_change(1_700_000_200);

fn read_stored_count(engine: &WriteEngine, addr: PhysicalAddress) -> (u32, bool) {
    let chunks = support::read_object_chunks(engine, addr);
    let region = OhRegion::from_chunks(&chunks, engine.context.widths()).unwrap();
    let count = region.reference_count().unwrap();
    let has_message = has_refcount_message(&region);
    (count, has_message)
}

fn has_refcount_message(region: &OhRegion) -> bool {
    let mut pos = 0;
    while let Some(record) = region.next_record(pos).unwrap() {
        pos = record.range().end;
        if record.msg_type() == MessageType::OBJECT_REFERENCE_COUNT {
            return true;
        }
    }
    false
}

fn extent_is_reusable(engine: &WriteEngine, range: FileRange) -> bool {
    let stored = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    engine.space.reusable_sections().any(|section| {
        section.start() <= stored && section.end().get() >= stored.get() + range.length()
    })
}

fn add_hard_link_record(region: &mut OhRegion, link_name: &str, target_stored: RelativeAddress) {
    let link = write::Link::hard(
        region.widths().offsets,
        link_name,
        target_stored,
        None,
        CharacterSet::Ascii,
    )
    .unwrap();
    region.push_message(link, MessageFlags::NONE, 0).unwrap();
}

fn remove_link_record(region: &OhRegion, link_name: &str) -> OhRegion {
    let widths = region.widths();
    let mut updated = region.empty_like();
    let mut pos = 0;
    let mut removed = false;
    while let Some(record) = region.next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if record.msg_type() == MessageType::LINK
            && LinkMessageView::parse_prefix(record.body(), widths.offsets)
                .unwrap()
                .name_bytes()
                == link_name.as_bytes()
        {
            removed = true;
            continue;
        }
        updated.push_bytes(&region[range]);
    }
    assert!(removed, "link {link_name:?} not found in group region");
    updated
}

fn rewrite_dataset_header_aligned(
    engine: &mut WriteEngine,
    dataset_name: &str,
    new_prefix: ObjectHeaderPrefix,
    region: &OhRegion,
) -> PhysicalAddress {
    let addresses = engine.context.address_map();
    let widths = engine.context.widths();
    let old_addr = {
        let on_disk = engine.image.disk_bytes().unwrap();
        let file = File::from_bytes(on_disk).unwrap();
        PhysicalAddress::new(
            file.dataset(dataset_name)
                .unwrap()
                .header_address()
                .unwrap(),
        )
    };
    let encoded = new_prefix.encode_header(region);
    let pad =
        (PHYSICAL_SECTOR_SIZE - (engine.image.len() % PHYSICAL_SECTOR_SIZE)) % PHYSICAL_SECTOR_SIZE;
    if pad > 0 {
        let _ = engine.append(&vec![0u8; pad as usize]).unwrap();
    }
    let new_addr = PhysicalAddress::new(engine.append(&encoded).unwrap());
    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let root_chunks = support::read_object_chunks(engine, root_addr);
    let mut root_region = OhRegion::from_chunks(&root_chunks, widths).unwrap();
    let old_stored = addresses.to_stored(old_addr).unwrap().get().to_le_bytes();
    let new_stored = addresses.to_stored(new_addr).unwrap().get().to_le_bytes();
    let bytes = root_region.bytes_mut();
    let mut patched = 0usize;
    let mut idx = 0;
    while idx + old_stored.len() <= bytes.len() {
        if bytes[idx..idx + old_stored.len()] == old_stored {
            bytes[idx..idx + new_stored.len()].copy_from_slice(&new_stored);
            patched += 1;
            idx += old_stored.len();
        } else {
            idx += 1;
        }
    }
    assert!(
        patched >= 1,
        "root group link must reference dataset header"
    );
    let new_root = root_chunks[0].props().encode_header(&root_region);
    assert_eq!(new_root.len() as u64, root_chunks[0].span.length());
    engine
        .write_at(root_chunks[0].span.start().get(), &new_root)
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.force_sync().unwrap();
    new_addr
}

fn build_padded_single_sector_dataset(
    path: &Path,
    kind: FixtureKind,
    initial_count: u32,
    nil_slack: usize,
) -> PhysicalAddress {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String("alpha_01".into()));
    builder.write(path).unwrap();

    let old_addr = support::dataset_header_address(path, "data");
    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let chunks = support::read_object_chunks(&engine, old_addr);
    let mut region = OhRegion::from_chunks(&chunks, engine.context.widths()).unwrap();
    if initial_count > 1 {
        region
            .reference_count_mut()
            .unwrap()
            .set(initial_count)
            .unwrap();
    }
    if nil_slack > 0 {
        region
            .push_raw_record(
                MessageType::NIL,
                MessageFlags::NONE,
                0,
                &vec![0u8; nil_slack],
            )
            .unwrap();
    }
    let addr = rewrite_dataset_header_aligned(&mut engine, "data", chunks[0].props(), &region);
    let check = support::read_object_chunks(&engine, addr);
    assert_eq!(check.len(), 1);
    assert!(check[0].span.within_single_physical_sector());
    engine.close_session(false).unwrap();
    drop(engine);
    addr
}

fn build_split_timestamped_dataset(
    path: &Path,
    initial_count: u32,
    extra_attr_len: usize,
    nil_slack: usize,
) -> (PhysicalAddress, FileRange) {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, FixtureKind::PersistentFsmAggr);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String("initial_tag".into()));
    builder.write(path).unwrap();

    let old_addr = support::dataset_header_address(path, "data");
    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let chunks = support::read_object_chunks(&engine, old_addr);
    let base_region = OhRegion::from_chunks(&chunks, engine.context.widths()).unwrap();
    let timed_prefix = ObjectHeaderPrefix {
        times: Some(SAMPLE_TIMES),
        ..chunks[0].props()
    };
    let addr = rewrite_dataset_header_aligned(&mut engine, "data", timed_prefix, &base_region);

    let timed_chunks = support::read_object_chunks(&engine, addr);
    let mut split_region = OhRegion::from_chunks(&timed_chunks, engine.context.widths()).unwrap();
    if initial_count > 1 {
        split_region
            .reference_count_mut()
            .unwrap()
            .set(initial_count)
            .unwrap();
    }
    support::set_compact_attribute(
        &mut split_region,
        "blob",
        &AttrValue::String("b".repeat(extra_attr_len)),
    );
    if nil_slack > 0 {
        split_region
            .push_raw_record(
                MessageType::NIL,
                MessageFlags::NONE,
                0,
                &vec![0u8; nil_slack],
            )
            .unwrap();
    }
    let V2HeaderUpdatePlan::Ready(prepared) = V2HeaderUpdatePlan::plan(
        &timed_chunks,
        &split_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected split plan");
    };
    assert!(!prepared.is_in_place());
    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(prepared
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();

    let after = support::read_object_chunks(&engine, addr);
    assert_eq!(after.len(), 2);
    let continuation_span = after[1].span;
    if nil_slack > 0 && after[1].span.within_single_physical_sector() {
        let mut padded_continuation_region =
            OhRegion::from_chunks(&after, engine.context.widths()).unwrap();
        support::replace_compact_attribute(
            &mut padded_continuation_region,
            "blob",
            &AttrValue::String("b".repeat(extra_attr_len.saturating_sub(nil_slack))),
        );
        let V2HeaderUpdatePlan::Ready(prep2) = V2HeaderUpdatePlan::plan(
            &after,
            &padded_continuation_region,
            ChunkZeroRetention::None,
            TimestampUpdate::Preserve,
        )
        .unwrap() else {
            panic!("expected in-place shrink for slack");
        };
        assert!(prep2.is_in_place());
        engine
            .execute_fixed_header_commit(|phase_one| {
                Ok(prep2
                    .write_phase_one(phase_one)?
                    .into_switches(SwitchStage::ObjectAndLink))
            })
            .unwrap();
    }

    engine.close_session(false).unwrap();
    drop(engine);
    (addr, continuation_span)
}

fn live_link_count_to_address(file: &File, target_addr: u64) -> u32 {
    let root = file.group("/").unwrap();
    let mut count = 0u32;
    for name in root.datasets().unwrap() {
        if root.dataset(&name).unwrap().header_address().unwrap() == target_addr {
            count += 1;
        }
    }
    count
}

#[rstest]
#[case::one_to_two(1, 1, 2)]
#[case::two_to_three(2, 1, 3)]
#[case::one_to_five(1, 4, 5)]
fn single_stage_increment_option_a_has_zero_allocations_and_precedes_stage_3b(
    #[case] initial: u32,
    #[case] delta: u32,
    #[case] expected: u32,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inc_option_a.h5");
    let addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, initial, 32);

    let slot_range = support::dataset_data_range(&path, "data");
    let stage_3b_marker = FileRange::new(slot_range.start(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let chunk0_span = chunks[0].span;

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(delta).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready revision plan");
    };
    assert!(revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            switches.object_and_link_switches.push(LiveWrite::new(
                stage_3b_marker.start(),
                10i32.to_le_bytes().to_vec(),
            )?);
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    assert_eq!(engine.image.len(), len_before);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    let s3a_writes = support::write_event_indices_overlapping(&recording, chunk0_span);
    let s3b_writes = support::write_event_indices_overlapping(&recording, stage_3b_marker);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(s3a_writes.len(), 1);
    assert_eq!(s3b_writes.len(), 1);
    assert!(s3a_writes[0] < s3b_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > s3a_writes[0] && sync < s3b_writes[0])
    );

    assert_eq!(read_stored_count(&engine, addr), (expected, true));
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    drop(reopened);
}

#[test]
fn single_stage_increment_continuation_chunk_and_timestamp_in_place_orders_continuation_before_root_timestamp_and_3b()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inc_continuation_ts.h5");
    let (addr, continuation_span) = build_split_timestamped_dataset(&path, 1, 180, 32);

    let slot = support::dataset_data_range(&path, "data");
    let stage_3b_marker = FileRange::new(slot.start(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    assert_eq!(chunks[1].span, continuation_span);
    assert!(root_span.within_single_physical_sector());
    assert!(continuation_span.within_single_physical_sector());

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(1_700_005_000),
    )
    .unwrap() else {
        panic!("expected Ready plan");
    };
    assert!(revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            switches.object_and_link_switches.push(LiveWrite::new(
                stage_3b_marker.start(),
                10i32.to_le_bytes().to_vec(),
            )?);
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    assert_eq!(engine.image.len(), len_before);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    let continuation_writes =
        support::write_event_indices_overlapping(&recording, continuation_span);
    let ts_writes = support::write_event_indices_overlapping(&recording, root_span);
    let s3b_writes = support::write_event_indices_overlapping(&recording, stage_3b_marker);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(continuation_writes.len(), 1);
    assert_eq!(ts_writes.len(), 1);
    assert_eq!(s3b_writes.len(), 1);
    assert!(continuation_writes[0] < ts_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > continuation_writes[0] && sync < ts_writes[0])
    );
    assert!(ts_writes[0] < s3b_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > ts_writes[0] && sync < s3b_writes[0])
    );
    assert_eq!(read_stored_count(&engine, addr), (2, true));
    let updated_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(
        updated_chunks[0].props().times,
        Some(
            SAMPLE_TIMES
                .with_modification(1_700_005_000)
                .with_change(1_700_005_000),
        )
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn single_stage_increment_first_split_and_subsequent_continuation_switch_reclaim_superseded_chunk()
{
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inc_split_continuation.h5");
    let addr = build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, 0);

    let slot = support::dataset_data_range(&path, "data");
    let stage_3b_marker = FileRange::new(slot.start(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let chunks_before = support::read_object_chunks(&engine, addr);
    let root_span = chunks_before[0].span;

    let V2ObjectRevisionPlan::Ready(split_revision) = V2ObjectRevisionPlan::plan(
        chunks_before,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready split plan");
    };
    assert!(!split_revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            split_revision.write_phase_one(phase_one, &mut switches)?;
            switches.object_and_link_switches.push(LiveWrite::new(
                stage_3b_marker.start(),
                10i32.to_le_bytes().to_vec(),
            )?);
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let after_split = support::read_object_chunks(&engine, addr);
    assert_eq!(after_split.len(), 2);
    let continuation_one = after_split[1].span;
    assert!(continuation_one.within_single_physical_sector());
    assert_eq!(read_stored_count(&engine, addr), (2, true));

    let continuation_writes =
        support::write_event_indices_overlapping(&recording, continuation_one);
    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let chunk_zero_writes = support::write_event_indices_overlapping(&recording, root_span);
    let s3b_writes = support::write_event_indices_overlapping(&recording, stage_3b_marker);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(continuation_writes.len(), 1);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(chunk_zero_writes.len(), 1);
    assert_eq!(s3b_writes.len(), 1);
    assert!(continuation_writes[0] < sb_writes[0]);
    assert!(sb_writes[0] < chunk_zero_writes[0]);
    assert!(chunk_zero_writes[0] < s3b_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > chunk_zero_writes[0] && sync < s3b_writes[0])
    );

    let mut large_region = OhRegion::from_chunks(&after_split, widths).unwrap();
    support::set_compact_attribute(
        &mut large_region,
        "big",
        &AttrValue::String("x".repeat(600)),
    );
    let V2HeaderUpdatePlan::Ready(grow_plan) = V2HeaderUpdatePlan::plan(
        &after_split,
        &large_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected grow continuation switch");
    };
    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(grow_plan
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();
    let large_chunks = support::read_object_chunks(&engine, addr);
    assert_eq!(large_chunks.len(), 2);
    let large_continuation = large_chunks[1].span;
    assert!(!large_continuation.within_single_physical_sector());

    let V2ObjectRevisionPlan::Ready(subsequent_inc) = V2ObjectRevisionPlan::plan(
        large_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready subsequent continuation switch");
    };
    assert!(!subsequent_inc.all_stages_in_place());
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            subsequent_inc.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();

    assert_eq!(read_stored_count(&engine, addr), (3, true));
    assert!(
        extent_is_reusable(&engine, large_continuation),
        "superseded multi-sector continuation chunk must be reclaimed in Phase 5"
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[rstest]
#[case::two_to_one(2, 1, 1, false)]
#[case::three_to_two(3, 1, 2, true)]
#[case::five_to_one(5, 4, 1, false)]
fn single_stage_decrement_option_a_removes_refcount_for_one_and_follows_stage_3c_unlink(
    #[case] initial: u32,
    #[case] delta: u32,
    #[case] expected: u32,
    #[case] expect_refcount_msg: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dec_option_a.h5");
    let addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, initial, 16);

    let slot = support::dataset_data_range(&path, "data");
    let unlink_marker = FileRange::new(slot.start(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let chunk0_span = chunks[0].span;

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(delta).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready decrement plan");
    };
    assert!(revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            switches.unlink_switches.push(LiveWrite::new(
                unlink_marker.start(),
                10i32.to_le_bytes().to_vec(),
            )?);
            revision.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    assert_eq!(engine.image.len(), len_before);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    let s3c_writes = support::write_event_indices_overlapping(&recording, unlink_marker);
    let s3d_writes = support::write_event_indices_overlapping(&recording, chunk0_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(s3c_writes.len(), 1);
    assert_eq!(s3d_writes.len(), 1);
    assert!(s3c_writes[0] < s3d_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > s3c_writes[0] && sync < s3d_writes[0])
    );

    assert_eq!(
        read_stored_count(&engine, addr),
        (expected, expect_refcount_msg)
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn single_stage_decrement_continuation_chunk_and_timestamp_in_place_runs_continuation_before_timestamp_after_stage_3c()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dec_continuation_ts.h5");
    let (addr, continuation_span) = build_split_timestamped_dataset(&path, 2, 180, 16);

    let slot = support::dataset_data_range(&path, "data");
    let s3c_primary = FileRange::new(slot.start(), 4).unwrap();
    let s3c_ts = FileRange::new(slot.start().checked_add(4).unwrap(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    assert_eq!(chunks[1].span, continuation_span);

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(1_700_009_000),
    )
    .unwrap() else {
        panic!("expected Ready plan");
    };
    assert!(revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            switches.push_stage_writes(
                SwitchStage::Unlink,
                Some(LiveWrite::new(
                    s3c_primary.start(),
                    10i32.to_le_bytes().to_vec(),
                )?),
                Some(LiveWrite::new(
                    s3c_ts.start(),
                    20i32.to_le_bytes().to_vec(),
                )?),
            );
            revision.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    assert_eq!(engine.image.len(), len_before);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    let s3c_primary_w = support::write_event_indices_overlapping(&recording, s3c_primary);
    let s3c_ts_w = support::write_event_indices_overlapping(&recording, s3c_ts);
    let s3d_cont_w = support::write_event_indices_overlapping(&recording, continuation_span);
    let s3d_ts_w = support::write_event_indices_overlapping(&recording, root_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(s3c_primary_w.len(), 1);
    assert_eq!(s3c_ts_w.len(), 1);
    assert_eq!(s3d_cont_w.len(), 1);
    assert_eq!(s3d_ts_w.len(), 1);

    let ordered = [s3c_primary_w[0], s3c_ts_w[0], s3d_cont_w[0], s3d_ts_w[0]];
    for pair in ordered.windows(2) {
        assert!(pair[0] < pair[1], "expected {} < {}", pair[0], pair[1]);
        assert!(syncs.iter().any(|&sync| sync > pair[0] && sync < pair[1]));
    }
    assert_eq!(read_stored_count(&engine, addr), (1, false));
    assert_eq!(
        support::read_object_chunks(&engine, addr)[0].props().times,
        Some(
            SAMPLE_TIMES
                .with_modification(1_700_009_000)
                .with_change(1_700_009_000),
        )
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn single_stage_decrement_continuation_switch_reclaims_superseded_chunk_in_phase_five() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dec_continuation.h5");
    let (addr, old_continuation_span) = build_split_timestamped_dataset(&path, 3, 620, 0);

    let slot = support::dataset_data_range(&path, "data");
    let unlink_marker = FileRange::new(slot.start(), 4).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    assert_eq!(chunks[1].span, old_continuation_span);
    assert!(!old_continuation_span.within_single_physical_sector());

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(2).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Touch(1_700_010_000),
    )
    .unwrap() else {
        panic!("expected Ready continuation switch decrement");
    };
    assert!(!revision.all_stages_in_place());

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            switches.unlink_switches.push(LiveWrite::new(
                unlink_marker.start(),
                10i32.to_le_bytes().to_vec(),
            )?);
            revision.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let after = support::read_object_chunks(&engine, addr);
    assert_eq!(after.len(), 2);
    let new_continuation_span = after[1].span;
    assert_ne!(new_continuation_span, old_continuation_span);

    let new_cont_w = support::write_event_indices_overlapping(&recording, new_continuation_span);
    let sb_w = support::write_event_indices_overlapping(&recording, sb_range);
    let s3c_w = support::write_event_indices_overlapping(&recording, unlink_marker);
    let s3d_w = support::write_event_indices_overlapping(&recording, root_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert!(!new_cont_w.is_empty());
    assert_eq!(sb_w.len(), 1);
    assert_eq!(s3c_w.len(), 1);
    assert_eq!(s3d_w.len(), 1);
    assert!(*new_cont_w.last().unwrap() < sb_w[0]);
    assert!(sb_w[0] < s3c_w[0]);
    assert!(s3c_w[0] < s3d_w[0]);
    assert!(syncs.iter().any(|&sync| sync > s3c_w[0] && sync < s3d_w[0]));

    assert_eq!(read_stored_count(&engine, addr), (1, false));
    assert!(
        extent_is_reusable(&engine, old_continuation_span),
        "superseded continuation chunk must be reclaimed in Phase 5"
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[rstest]
#[case::option_a(32, "beta_002", true)]
#[case::continuation_switch(
    0,
    "much_longer_attribute_forcing_stage_3b_continuation_switch_past_3a_chunk",
    false
)]
fn multi_stage_3a_increment_and_3b_edit_preserves_increment_and_reclaims_intermediate_chunk(
    #[case] nil_slack: usize,
    #[case] new_tag: &str,
    #[case] expect_in_place: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_3a_3b.h5");
    let addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, nil_slack);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    let mut stage_3b_region = OhRegion::from_chunks(&chunks, widths).unwrap();
    support::replace_compact_attribute(
        &mut stage_3b_region,
        "tag",
        &AttrValue::String(new_tag.into()),
    );
    assert_eq!(stage_3b_region.reference_count().unwrap(), 1);

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(1)
            .with_stage_3b(stage_3b_region),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready multi-stage plan");
    };
    assert_eq!(revision.all_stages_in_place(), expect_in_place);

    let mut intermediate_freed = Vec::new();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            intermediate_freed = switches.freed.iter().map(|&(range, _)| range).collect();
            if !expect_in_place {
                assert_eq!(switches.reference_count_increments.len(), 1);
                assert_eq!(switches.object_and_link_switches.len(), 1);
                assert!(
                    switches.object_and_link_switches[0].bytes().len()
                        < switches.reference_count_increments[0].bytes().len(),
                    "Stage 3b must diff against Stage 3a's continued chunk 0, not pre-Stage-3a chunk 0"
                );
            }
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let root_writes = support::write_event_indices_overlapping(&recording, root_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(root_writes.len(), 2);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > root_writes[0] && sync < root_writes[1])
    );

    if expect_in_place {
        assert_eq!(engine.image.len(), len_before);
        assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
        assert!(intermediate_freed.is_empty());
    } else {
        assert_eq!(intermediate_freed.len(), 1);
        assert!(
            extent_is_reusable(&engine, intermediate_freed[0]),
            "intermediate Stage 3a continuation chunk must be reclaimed in Phase 5"
        );
    }

    assert_eq!(read_stored_count(&engine, addr), (2, true));
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String(new_tag.into())
    );
    drop(reopened);
}

#[rstest]
#[case::option_a(32, "beta_002", true)]
#[case::multi_sector_continuation_switch(0, &"z".repeat(600), false)]
fn multi_stage_3b_edit_and_3d_decrement_preserves_edit_and_reclaims_intermediate_chunk(
    #[case] nil_slack: usize,
    #[case] new_tag: &str,
    #[case] expect_in_place: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_3b_3d.h5");
    let addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 2, nil_slack);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    let mut stage_3b_region = OhRegion::from_chunks(&chunks, widths).unwrap();
    support::replace_compact_attribute(
        &mut stage_3b_region,
        "tag",
        &AttrValue::String(new_tag.into()),
    );

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(stage_3b_region)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready 3b+3d plan");
    };
    assert_eq!(revision.all_stages_in_place(), expect_in_place);

    let mut freed_extents = Vec::new();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            freed_extents = switches.freed.iter().map(|&(range, _)| range).collect();
            if !expect_in_place {
                assert_eq!(switches.object_and_link_switches.len(), 1);
                assert_eq!(switches.reference_count_decrements.len(), 1);
                assert!(
                    switches.reference_count_decrements[0].bytes().len()
                        < switches.object_and_link_switches[0].bytes().len(),
                    "Stage 3d must diff against Stage 3b's continued chunk 0"
                );
            }
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let root_writes = support::write_event_indices_overlapping(&recording, root_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(root_writes.len(), 2);
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > root_writes[0] && sync < root_writes[1])
    );
    if !expect_in_place {
        assert_eq!(freed_extents.len(), 1);
        assert!(
            extent_is_reusable(&engine, freed_extents[0]),
            "intermediate Stage 3b continuation chunk must be reclaimed in Phase 5"
        );
    }

    assert_eq!(read_stored_count(&engine, addr), (1, false));
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String(new_tag.into())
    );
    drop(reopened);
}

#[rstest]
#[case::option_a(32, 1, 1, "gamma_03", true, 0)]
#[case::multi_continuation_switch(0, 2, 2, &"w".repeat(600), false, 2)]
fn multi_stage_3a_3b_3d_same_object_executes_allocation_free_and_reclaims_intermediate_chunks(
    #[case] nil_slack: usize,
    #[case] inc: u32,
    #[case] dec: u32,
    #[case] new_tag: &str,
    #[case] expect_in_place: bool,
    #[case] expected_reclaimed_chunks: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_3a_3b_3d.h5");
    let addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, nil_slack);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    let mut stage_3b_region = OhRegion::from_chunks(&chunks, widths).unwrap();
    support::replace_compact_attribute(
        &mut stage_3b_region,
        "tag",
        &AttrValue::String(new_tag.into()),
    );

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(inc)
            .with_stage_3b(stage_3b_region)
            .with_decrement(dec),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready 3a+3b+3d plan");
    };
    let counts = revision.counts().unwrap();
    assert_eq!(counts.peak().get(), 1 + inc);
    assert_eq!(counts.final_count().get(), 1 + inc - dec);
    assert_eq!(revision.all_stages_in_place(), expect_in_place);

    let mut freed_extents = Vec::new();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            freed_extents = switches.freed.iter().map(|&(range, _)| range).collect();
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let root_writes = support::write_event_indices_overlapping(&recording, root_span);
    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(root_writes.len(), 3);
    for pair in root_writes.windows(2) {
        assert!(syncs.iter().any(|&sync| sync > pair[0] && sync < pair[1]));
    }

    if expect_in_place {
        assert_eq!(engine.image.len(), len_before);
        assert!(sb_writes.is_empty());
    } else {
        assert_eq!(sb_writes.len(), 1);
        assert!(sb_writes[0] < root_writes[0]);
    }
    assert_eq!(freed_extents.len(), expected_reclaimed_chunks);
    for freed in freed_extents {
        assert!(
            extent_is_reusable(&engine, freed),
            "intermediate continuation chunk {freed:?} must be reclaimed in Phase 5"
        );
    }

    assert_eq!(read_stored_count(&engine, addr), (1, false));
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String(new_tag.into())
    );
    drop(reopened);
}

#[test]
fn multi_stage_3a_first_split_followed_by_3b_and_3d_in_place_reuses_new_continuation_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_3a_split_3b_3d_inplace.h5");
    let addr = build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, 0);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let chunks = support::read_object_chunks(&engine, addr);
    let root_span = chunks[0].span;
    let mut stage_3b_region = OhRegion::from_chunks(&chunks, widths).unwrap();
    support::replace_compact_attribute(
        &mut stage_3b_region,
        "tag",
        &AttrValue::String("gamma_03".into()),
    );

    let V2ObjectRevisionPlan::Ready(revision) = V2ObjectRevisionPlan::plan(
        chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(1)
            .with_stage_3b(stage_3b_region)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready 3a-split + 3b/3d-in-place plan");
    };
    let counts = revision.counts().unwrap();
    assert_eq!(counts.peak().get(), 2);
    assert_eq!(counts.final_count().get(), 1);
    assert!(!revision.all_stages_in_place());

    let mut freed_extents = Vec::new();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            revision.write_phase_one(phase_one, &mut switches)?;
            freed_extents = switches.freed.iter().map(|&(range, _)| range).collect();
            assert_eq!(switches.reference_count_increments.len(), 1);
            assert_eq!(switches.object_and_link_switches.len(), 1);
            assert_eq!(switches.reference_count_decrements.len(), 1);
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();

    let after = support::read_object_chunks(&engine, addr);
    assert_eq!(after.len(), 2);
    let continuation_span = after[1].span;
    assert!(continuation_span.within_single_physical_sector());
    assert!(
        freed_extents.is_empty(),
        "in-place Stage 3b and 3d on the new continuation chunk must leave zero superseded chunks"
    );

    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let root_writes = support::write_event_indices_overlapping(&recording, root_span);
    let continuation_writes =
        support::write_event_indices_overlapping(&recording, continuation_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(
        root_writes.len(),
        1,
        "chunk 0 should be written only once for the Stage 3a continuation switch"
    );
    assert_eq!(
        continuation_writes.len(),
        3,
        "continuation chunk should be written in Phase 1, Stage 3b, and Stage 3d"
    );

    let ordered = [
        continuation_writes[0],
        sb_writes[0],
        root_writes[0],
        continuation_writes[1],
        continuation_writes[2],
    ];
    for pair in ordered.windows(2) {
        assert!(pair[0] < pair[1], "expected {} < {}", pair[0], pair[1]);
        assert!(syncs.iter().any(|&sync| sync > pair[0] && sync < pair[1]));
    }

    assert_eq!(read_stored_count(&engine, addr), (1, false));
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("gamma_03".into())
    );
    drop(reopened);
}

#[test]
fn phase_zero_validation_rejects_zero_count_overflow_underflow_and_undersized_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase0_validation.h5");
    let max_addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, u32::MAX, 16);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();

    let undersized_bytes = independent::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &[0u8; 8]))
        .build();
    let undersized_addr = PhysicalAddress::new(engine.append(&undersized_bytes).unwrap());
    let zero_count_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[1u8; 16]))
        .message(Message::reference_count(0))
        .build();
    let zero_count_addr = PhysicalAddress::new(engine.append(&zero_count_bytes).unwrap());
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.force_sync().unwrap();

    let disk_before = engine.image.disk_bytes().unwrap();
    let len_before = engine.image.len();

    disk_log::start();
    let zero_inc = V2ObjectRevisionPlan::plan(
        support::read_object_chunks(&engine, zero_count_addr),
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(zero_inc, V2ReferenceCountError::ZeroStoredCount),
        "{zero_inc:?}"
    );

    let zero_inc_dec = V2ObjectRevisionPlan::plan(
        support::read_object_chunks(&engine, zero_count_addr),
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(2)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap_err();
    assert!(
        matches!(zero_inc_dec, V2ReferenceCountError::ZeroStoredCount),
        "{zero_inc_dec:?}"
    );

    let overflow = V2ObjectRevisionPlan::plan(
        support::read_object_chunks(&engine, max_addr),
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

    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let underflow = V2ObjectRevisionPlan::plan(
        support::read_object_chunks(&engine, root_addr),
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

    let undersized_chunks = support::read_object_chunks(&engine, undersized_addr);
    let expected_span = undersized_chunks[0].span;
    let expected_min =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(undersized_chunks[0].props(), widths, 0)
            .unwrap() as u64;
    let undersized_outcome = V2ObjectRevisionPlan::plan(
        undersized_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    assert!(
        matches!(
            undersized_outcome,
            V2ObjectRevisionPlan::UndersizedFirstBlock {
                span,
                minimum_chunk_zero_len,
            } if span == expected_span && minimum_chunk_zero_len == expected_min
        ),
        "{undersized_outcome:?}"
    );
    let recording = disk_log::finish();

    assert!(
        recording
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. } | IoEvent::Resize { .. })),
        "Phase 0 rejections must perform zero writes or resizes: {recording:?}"
    );
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.image.disk_bytes().unwrap(), disk_before);
    drop(engine);
}

#[rstest]
#[case::option_a(32)]
#[case::first_split_continuation_switch(0)]
fn power_loss_link_addition_maintains_stored_count_ge_live_links(#[case] nil_slack: usize) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_link_add.h5");
    let dataset_addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, nil_slack);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let dataset_stored = addresses.to_stored(dataset_addr).unwrap();

    let dataset_chunks = support::read_object_chunks(&engine, dataset_addr);
    let V2ObjectRevisionPlan::Ready(dataset_inc) = V2ObjectRevisionPlan::plan(
        dataset_chunks,
        widths,
        V2ObjectRevisionSpec::increment_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready increment plan");
    };

    let root_chunks = support::read_object_chunks(&engine, root_addr);
    let mut updated_root = OhRegion::from_chunks(&root_chunks, widths).unwrap();
    add_hard_link_record(&mut updated_root, "alias", dataset_stored);
    let V2HeaderUpdatePlan::Ready(root_link_add) = V2HeaderUpdatePlan::plan(
        &root_chunks,
        &updated_root,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready root link plan");
    };

    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            dataset_inc.write_phase_one(phase_one, &mut switches)?;
            root_link_add
                .write_phase_one(phase_one)?
                .extend_switches(SwitchStage::ObjectAndLink, &mut switches);
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let live_links = live_link_count_to_address(&file, dataset_addr.get());
        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            dataset_addr,
            addresses,
            widths,
        )
        .map_err(|error| format!("dataset header parse failed: {error:?}"))?;
        let region = OhRegion::from_chunks(&chunks, widths)
            .map_err(|error| format!("OhRegion::from_chunks failed: {error:?}"))?;
        let stored_count = region
            .reference_count()
            .map_err(|error| format!("reference_count failed: {error:?}"))?;
        if stored_count < live_links {
            return Err(format!(
                "crash-safety violation: stored_count={stored_count} < live_links={live_links}"
            ));
        }
        let values = file
            .dataset("data")
            .map_err(|error| format!("open data failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("read data failed: {error:?}"))?;
        if values != vec![10, 20, 30, 40] {
            return Err(format!("corrupt dataset values: {values:?}"));
        }
        if live_links == 2 {
            let alias_values = file
                .dataset("alias")
                .map_err(|error| format!("open alias failed: {error:?}"))?
                .read::<i32>()
                .map_err(|error| format!("read alias failed: {error:?}"))?;
            if alias_values != vec![10, 20, 30, 40] {
                return Err(format!("corrupt alias values: {alias_values:?}"));
            }
        }
        observed.insert((stored_count, live_links));
        Ok(())
    });

    report.assert_clean("power-loss-link-addition");
    assert_eq!(
        observed,
        BTreeSet::from([(1, 1), (2, 1), (2, 2)]),
        "must observe pre-3a, post-3a/pre-3b, and post-3b states"
    );
}

#[rstest]
#[case::option_a(false)]
#[case::continuation_switch(true)]
fn power_loss_link_removal_maintains_stored_count_ge_live_links(
    #[case] force_continuation_switch: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_link_remove.h5");
    let dataset_addr = if force_continuation_switch {
        build_split_timestamped_dataset(&path, 2, 620, 0).0
    } else {
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 2, 16)
    };

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let dataset_stored = addresses.to_stored(dataset_addr).unwrap();

    let initial_root_chunks = support::read_object_chunks(&engine, root_addr);
    let mut root_with_alias = OhRegion::from_chunks(&initial_root_chunks, widths).unwrap();
    add_hard_link_record(&mut root_with_alias, "alias", dataset_stored);
    let V2HeaderUpdatePlan::Ready(seed_alias) = V2HeaderUpdatePlan::plan(
        &initial_root_chunks,
        &root_with_alias,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready seed alias plan");
    };
    engine
        .execute_fixed_header_commit(|phase_one| {
            Ok(seed_alias
                .write_phase_one(phase_one)?
                .into_switches(SwitchStage::ObjectAndLink))
        })
        .unwrap();

    let root_chunks_before = support::read_object_chunks(&engine, root_addr);
    let root_region_before = OhRegion::from_chunks(&root_chunks_before, widths).unwrap();
    let root_region_after = remove_link_record(&root_region_before, "alias");
    let V2HeaderUpdatePlan::Ready(root_unlink) = V2HeaderUpdatePlan::plan(
        &root_chunks_before,
        &root_region_after,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready unlink plan");
    };

    let dataset_chunks = support::read_object_chunks(&engine, dataset_addr);
    let V2ObjectRevisionPlan::Ready(dataset_dec) = V2ObjectRevisionPlan::plan(
        dataset_chunks,
        widths,
        V2ObjectRevisionSpec::decrement_only(NonZeroU32::new(1).unwrap()),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready decrement plan");
    };
    assert_eq!(
        dataset_dec.all_stages_in_place(),
        !force_continuation_switch
    );

    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            root_unlink
                .write_phase_one(phase_one)?
                .extend_switches(SwitchStage::Unlink, &mut switches);
            dataset_dec.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let live_links = live_link_count_to_address(&file, dataset_addr.get());
        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            dataset_addr,
            addresses,
            widths,
        )
        .map_err(|error| format!("dataset header parse failed: {error:?}"))?;
        let region = OhRegion::from_chunks(&chunks, widths)
            .map_err(|error| format!("OhRegion::from_chunks failed: {error:?}"))?;
        let stored_count = region
            .reference_count()
            .map_err(|error| format!("reference_count failed: {error:?}"))?;
        if stored_count < live_links {
            return Err(format!(
                "crash-safety violation: stored_count={stored_count} < live_links={live_links}"
            ));
        }
        let values = file
            .dataset("data")
            .map_err(|error| format!("open data failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("read data failed: {error:?}"))?;
        if values != vec![10, 20, 30, 40] {
            return Err(format!("corrupt dataset values: {values:?}"));
        }
        observed.insert((stored_count, live_links));
        Ok(())
    });

    report.assert_clean("power-loss-link-removal");
    assert_eq!(
        observed,
        BTreeSet::from([(2, 2), (2, 1), (1, 1)]),
        "must observe pre-3c, post-3c/pre-3d, and post-3d states"
    );
}

#[test]
fn power_loss_multi_stage_increment_edit_unlink_decrement_maintains_stored_count_ge_live_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_multi_stage.h5");
    let dataset_addr =
        build_padded_single_sector_dataset(&path, FixtureKind::PersistentFsmAggr, 1, 32);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let root_addr = addresses
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let dataset_stored = addresses.to_stored(dataset_addr).unwrap();

    let dataset_chunks = support::read_object_chunks(&engine, dataset_addr);
    let mut edited_dataset = OhRegion::from_chunks(&dataset_chunks, widths).unwrap();
    support::replace_compact_attribute(
        &mut edited_dataset,
        "tag",
        &AttrValue::String("beta_002".into()),
    );
    let V2ObjectRevisionPlan::Ready(dataset_revision) = V2ObjectRevisionPlan::plan(
        dataset_chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_increment(1)
            .with_stage_3b(edited_dataset)
            .with_decrement(1),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready multi-stage dataset plan");
    };

    let root_chunks = support::read_object_chunks(&engine, root_addr);
    let mut root_stage_3b = OhRegion::from_chunks(&root_chunks, widths).unwrap();
    add_hard_link_record(&mut root_stage_3b, "alias", dataset_stored);
    let root_stage_3c = remove_link_record(&root_stage_3b, "data");
    let V2ObjectRevisionPlan::Ready(root_revision) = V2ObjectRevisionPlan::plan(
        root_chunks,
        widths,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(root_stage_3b)
            .with_stage_3c(root_stage_3c),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready multi-stage root plan");
    };

    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            dataset_revision.write_phase_one(phase_one, &mut switches)?;
            root_revision.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let live_links = live_link_count_to_address(&file, dataset_addr.get());
        if live_links == 0 {
            return Err("dataset lost all live links mid-commit".into());
        }
        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            dataset_addr,
            addresses,
            widths,
        )
        .map_err(|error| format!("dataset header parse failed: {error:?}"))?;
        let region = OhRegion::from_chunks(&chunks, widths)
            .map_err(|error| format!("OhRegion::from_chunks failed: {error:?}"))?;
        let stored_count = region
            .reference_count()
            .map_err(|error| format!("reference_count failed: {error:?}"))?;
        if stored_count < live_links {
            return Err(format!(
                "crash-safety violation: stored_count={stored_count} < live_links={live_links}"
            ));
        }
        let live_name = if file.dataset("alias").is_ok() {
            "alias"
        } else {
            "data"
        };
        let ds = file
            .dataset(live_name)
            .map_err(|error| format!("open {live_name:?} failed: {error:?}"))?;
        let values = ds
            .read::<i32>()
            .map_err(|error| format!("read failed: {error:?}"))?;
        if values != vec![10, 20, 30, 40] {
            return Err(format!("corrupt dataset values: {values:?}"));
        }
        let value = ds
            .attr("tag")
            .map_err(|error| format!("attr failed: {error:?}"))?
            .unwrap()
            .value()
            .map_err(|error| format!("attr value failed: {error:?}"))?;
        let AttrValue::String(tag) = value else {
            return Err(format!("unexpected tag value: {value:?}"));
        };
        observed.insert((stored_count, live_links, tag));
        Ok(())
    });

    report.assert_clean("power-loss-multi-stage-replace-and-edit");
    assert!(observed.contains(&(1, 1, "alpha_01".into())));
    assert!(observed.contains(&(2, 1, "alpha_01".into())));
    assert!(observed.contains(&(2, 2, "beta_002".into())));
    assert!(observed.contains(&(2, 1, "beta_002".into())));
    assert!(observed.contains(&(1, 1, "beta_002".into())));

    let final_file = File::open(&path).unwrap();
    let err = final_file.dataset("data").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound for unlinked dataset, got {err:?}");
    };
    assert_eq!(missing, "data");
    let alias = final_file.dataset("alias").unwrap();
    assert_eq!(alias.header_address().unwrap(), dataset_addr.get());
    assert_eq!(alias.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        alias.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("beta_002".into())
    );
    drop(final_file);
}

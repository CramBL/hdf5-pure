use std::fs;

use hdf5_pure_core::__private::{ByteLength, FileRange, NonZeroByteLength};
use hdf5_pure_core::{FileSpaceSettings, PhysicalAddress, RelativeAddress, SuperblockVersion};
use hdf5_pure_space::__private::{
    AllocationClass, Extent, FreeClass, PageType, ReservationRequest,
};
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::disk_log::{self, IoEvent, Synchronization};

use super::support::{
    FixtureKind, build_fixture, build_v0_or_v1_fixture, dataset_data_range, open_engine,
    read_disk_superblock, resize_event_indices, superblock_range, sync_event_indices,
    write_event_indices_overlapping,
};
use crate::edit::TRAILING_FREE_TRUNCATION_LIMIT;
use crate::edit::commit::PublicationState;
use crate::edit::commit::fixed_header::{FixedHeaderSwitches, LiveWrite, SwitchStage};
use crate::edit::object_header::fixed_v2::V2HeaderUpdateOutput;
use crate::error::Error;
use crate::image::WriteBuffering;
use crate::source::{MetadataCacheConfig, Source as _};
use crate::{File, FileAccessProperties, FileBuilder, SyncPolicy};

#[rstest]
#[case::non_persistent_none(FixtureKind::NonPersistentNone)]
#[case::non_persistent_fsm_aggr(FixtureKind::NonPersistentFsmAggr)]
#[case::non_persistent_page(FixtureKind::NonPersistentPage)]
#[case::persistent_fsm_aggr(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn zero_allocation_commit_skips_phase_two_and_issues_single_switch_and_barrier(
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("zero_alloc.h5");
    build_fixture(&path, kind, 128);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let sb_before = engine.context.superblock().clone();
    let len_before = engine.image.len();

    let switch_range = FileRange::new(slot.start(), 32).unwrap();
    let replacement = vec![0x5Au8; 32];

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![
                LiveWrite::new(switch_range.start(), replacement.clone()).unwrap(),
            ],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    assert!(
        sb_writes.is_empty(),
        "expected zero superblock writes: {recording:?}"
    );

    let writes: Vec<_> = recording
        .events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, IoEvent::Write { .. }))
        .collect();
    assert_eq!(
        writes.len(),
        1,
        "expected exactly one switch write: {recording:?}"
    );
    assert_eq!(
        write_event_indices_overlapping(&recording, switch_range),
        vec![writes[0].0]
    );

    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(
        syncs.len(),
        1,
        "expected exactly one post-switch barrier: {recording:?}"
    );
    assert!(writes[0].0 < syncs[0]);
    assert!(resize_event_indices(&recording).is_empty());

    assert_eq!(engine.context.superblock(), &sb_before);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(
        engine
            .image
            .read_exact_at(switch_range.start().get(), replacement.len())
            .unwrap(),
        replacement
    );
    drop(engine);
}

#[rstest]
#[case::persistent_fsm_aggr(FixtureKind::PersistentFsmAggr, FreeClass::Dead)]
#[case::persistent_page(FixtureKind::PersistentPage, FreeClass::Page(PageType::Raw))]
fn allocating_persistent_commit_orders_all_phases_excludes_own_frees_and_avoids_second_manager_rewrite(
    #[case] kind: FixtureKind,
    #[case] free_class: FreeClass,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("persistent_ordering.h5");
    build_fixture(&path, kind, 512);
    let slot = dataset_data_range(&path, "slot");
    let tail = dataset_data_range(&path, "tail");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let initial_eof = engine.image.len();

    let s3a = FileRange::new(slot.start(), 8).unwrap();
    let s3a_times = FileRange::new(slot.start().checked_add(8).unwrap(), 8).unwrap();
    let s3b_cache = FileRange::new(slot.start().checked_add(16).unwrap(), 4).unwrap();
    let s3b_pad = FileRange::new(slot.start().checked_add(24).unwrap(), 16).unwrap();
    let s3b_switch = FileRange::new(slot.start().checked_add(40).unwrap(), 16).unwrap();
    let s3b_times = FileRange::new(slot.start().checked_add(56).unwrap(), 8).unwrap();
    let s3c = FileRange::new(slot.start().checked_add(64).unwrap(), 16).unwrap();
    let s3c_times = FileRange::new(slot.start().checked_add(80).unwrap(), 8).unwrap();
    let s3d = FileRange::new(slot.start().checked_add(88).unwrap(), 8).unwrap();
    let s3d_times = FileRange::new(slot.start().checked_add(96).unwrap(), 8).unwrap();
    let newly_freed = FileRange::new(tail.start(), 128).unwrap();

    let mut phase1_range = None;

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let payload = vec![0x77u8; 4_096];
            let allocated_at = eng.alloc_or_append_typed(&payload, AllocationClass::Metadata)?;
            phase1_range = Some(FileRange::new(
                PhysicalAddress::new(allocated_at),
                payload.len() as u64,
            )?);
            Ok(FixedHeaderSwitches {
                reference_count_increments: vec![LiveWrite::new(s3a.start(), vec![0xA1; 8])?],
                reference_count_increment_timestamps: vec![LiveWrite::new(
                    s3a_times.start(),
                    vec![0xA2; 8],
                )?],
                scratch_pad_cache_type_clears: vec![LiveWrite::new(s3b_cache.start(), vec![0; 4])?],
                scratch_pad_payload_clears: vec![LiveWrite::new(s3b_pad.start(), vec![0; 16])?],
                object_and_link_switches: vec![LiveWrite::new(s3b_switch.start(), vec![0xB2; 16])?],
                object_and_link_timestamps: vec![LiveWrite::new(s3b_times.start(), vec![0xB3; 8])?],
                relocated_root: None,
                unlink_switches: vec![LiveWrite::new(s3c.start(), vec![0xC3; 16])?],
                unlink_timestamps: vec![LiveWrite::new(s3c_times.start(), vec![0xC4; 8])?],
                reference_count_decrements: vec![LiveWrite::new(s3d.start(), vec![0xD4; 8])?],
                reference_count_decrement_timestamps: vec![LiveWrite::new(
                    s3d_times.start(),
                    vec![0xD5; 8],
                )?],
                freed: vec![(newly_freed, free_class)],
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let phase1_range = phase1_range.unwrap();
    let phase1_writes = write_event_indices_overlapping(&recording, phase1_range);
    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    let s3a_writes = write_event_indices_overlapping(&recording, s3a);
    let s3a_times_writes = write_event_indices_overlapping(&recording, s3a_times);
    let s3b_cache_writes = write_event_indices_overlapping(&recording, s3b_cache);
    let s3b_pad_writes = write_event_indices_overlapping(&recording, s3b_pad);
    let s3b_switch_writes = write_event_indices_overlapping(&recording, s3b_switch);
    let s3b_times_writes = write_event_indices_overlapping(&recording, s3b_times);
    let s3c_writes = write_event_indices_overlapping(&recording, s3c);
    let s3c_times_writes = write_event_indices_overlapping(&recording, s3c_times);
    let s3d_writes = write_event_indices_overlapping(&recording, s3d);
    let s3d_times_writes = write_event_indices_overlapping(&recording, s3d_times);
    let syncs = sync_event_indices(&recording, Synchronization::All);

    assert_eq!(
        sb_writes.len(),
        1,
        "persistent commit must write superblock once in Phase 2"
    );
    assert_eq!(s3a_writes.len(), 1);
    assert_eq!(s3a_times_writes.len(), 1);
    assert_eq!(s3b_cache_writes.len(), 1);
    assert_eq!(s3b_pad_writes.len(), 1);
    assert_eq!(s3b_switch_writes.len(), 1);
    assert_eq!(s3b_times_writes.len(), 1);
    assert_eq!(s3c_writes.len(), 1);
    assert_eq!(s3c_times_writes.len(), 1);
    assert_eq!(s3d_writes.len(), 1);
    assert_eq!(s3d_times_writes.len(), 1);

    let phase1_last = *phase1_writes.last().unwrap();
    let sb_write = sb_writes[0];
    let has_sync_between =
        |before: usize, after: usize| syncs.iter().any(|&sync| sync > before && sync < after);
    let has_sync_after = |before: usize| syncs.iter().any(|&sync| sync > before);

    let ordered_events = [
        phase1_last,
        sb_write,
        s3a_writes[0],
        s3a_times_writes[0],
        s3b_cache_writes[0],
        s3b_pad_writes[0],
        s3b_switch_writes[0],
        s3b_times_writes[0],
        s3c_writes[0],
        s3c_times_writes[0],
        s3d_writes[0],
        s3d_times_writes[0],
    ];
    for pair in ordered_events.windows(2) {
        assert!(pair[0] < pair[1], "expected {} < {}", pair[0], pair[1]);
        assert!(
            has_sync_between(pair[0], pair[1]),
            "expected sync barrier between {} and {}",
            pair[0],
            pair[1]
        );
    }
    assert!(has_sync_after(s3d_times_writes[0]));

    assert!(engine.image.len() > initial_eof);
    assert!(engine.fsm_dirty);
    let newly_freed_stored = engine
        .context
        .address_map()
        .to_stored(newly_freed.start())
        .unwrap();
    assert!(
        engine.space.reusable_sections().any(|extent| {
            extent.start() <= newly_freed_stored
                && extent.end().get() >= newly_freed_stored.get() + newly_freed.length()
        }),
        "Phase 5 must admit newly freed extent into SessionSpace"
    );

    let on_disk_bytes = engine.image.disk_bytes().unwrap();
    let snapshot_file = File::from_bytes(on_disk_bytes).unwrap();
    let persisted = snapshot_file.persisted_free_sections().unwrap().unwrap();
    assert!(
        persisted.sections().all(|section| {
            let start = section.address().get();
            let end = start + section.length().get();
            end <= newly_freed_stored.get()
                || start >= newly_freed_stored.get() + newly_freed.length()
        }),
        "Phase 2 persisted managers must exclude this commit's own newly freed extent"
    );
    drop(snapshot_file);

    engine.finalize_persist().unwrap();
    assert!(!engine.fsm_dirty);
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let persisted_after_finalize = reopened.persisted_free_sections().unwrap().unwrap();
    assert!(
        persisted_after_finalize.sections().any(|section| {
            let start = section.address().get();
            let end = start + section.length().get();
            start <= newly_freed_stored.get()
                && end >= newly_freed_stored.get() + newly_freed.length()
        }),
        "finalize_persist must persist Phase 5 freed extents"
    );
    drop(reopened);
}

#[rstest]
#[case::superblock_v0(SuperblockVersion::Zero)]
#[case::superblock_v1(SuperblockVersion::One)]
fn phase_two_updates_v0_and_v1_eof_without_touching_root_scratch_pad(
    #[case] version: SuperblockVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v0v1_eof_only.h5");
    let fixture = build_v0_or_v1_fixture(&path, version);

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    assert_eq!(engine.context.superblock().version(), version);
    let eof_before = engine.context.superblock().eof_address().get();
    let root_ste_range = FileRange::new(
        PhysicalAddress::new(fixture.root_ste_offset),
        fixture.root_ste_bytes.len() as u64,
    )
    .unwrap();
    let eof_field_range =
        FileRange::new(PhysicalAddress::new(fixture.eof_field_offset), 8).unwrap();

    let mut appended_range = None;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let bytes = [0x99u8; 64];
            let at = eng.append(&bytes)?;
            appended_range = Some(FileRange::new(
                PhysicalAddress::new(at),
                bytes.len() as u64,
            )?);
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(
                    fixture.switch_offset,
                    vec![0x44; 16],
                )?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let appended_range = appended_range.unwrap();
    let phase1_writes = write_event_indices_overlapping(&recording, appended_range);
    let eof_writes = write_event_indices_overlapping(&recording, eof_field_range);
    let ste_writes = write_event_indices_overlapping(&recording, root_ste_range);
    let switch_writes = write_event_indices_overlapping(
        &recording,
        FileRange::new(fixture.switch_offset, 16).unwrap(),
    );
    let syncs = sync_event_indices(&recording, Synchronization::All);

    assert!(
        ste_writes.is_empty(),
        "v0/v1 EOF-only Phase 2 must not write root symbol-table entry or scratch-pad"
    );
    assert_eq!(eof_writes.len(), 1);
    let IoEvent::Write {
        offset, requested, ..
    } = recording.events[eof_writes[0]]
    else {
        panic!("expected write event for v0/v1 EOF update");
    };
    assert_eq!(offset, fixture.eof_field_offset);
    assert_eq!(requested, 8);
    assert!(phase1_writes[0] < eof_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&s| s > phase1_writes[0] && s < eof_writes[0])
    );
    assert!(eof_writes[0] < switch_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&s| s > eof_writes[0] && s < switch_writes[0])
    );
    assert!(syncs.iter().any(|&s| s > switch_writes[0]));

    let new_eof = engine.context.superblock().eof_address().get();
    assert_eq!(new_eof, eof_before + 64);
    drop(engine);

    let on_disk = fs::read(&path).unwrap();
    assert_eq!(read_disk_superblock(&path).eof_address().get(), new_eof);
    let ste_start = fixture.root_ste_offset as usize;
    let ste_end = ste_start + fixture.root_ste_bytes.len();
    assert_eq!(
        &on_disk[ste_start..ste_end],
        fixture.root_ste_bytes.as_slice()
    );
}

#[test]
fn non_persistent_always_phase_five_lowers_eof_syncs_and_truncates_trailing_free_space() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non_persistent_truncate.h5");
    build_fixture(&path, FixtureKind::NonPersistentFsmAggr, 128);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let initial_len = engine.image.len();
    let tail_len = TRAILING_FREE_TRUNCATION_LIMIT.get();
    let tail_bytes = vec![0xEEu8; usize::try_from(tail_len).unwrap()];

    let appended_at = engine.append(&tail_bytes).unwrap();
    let trailing_range = FileRange::new(PhysicalAddress::new(appended_at), tail_len).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    let grown_len = engine.image.len();
    assert_eq!(grown_len, initial_len + tail_len);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x55; 16]).unwrap()],
            freed: vec![(trailing_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    let switch_writes =
        write_event_indices_overlapping(&recording, FileRange::new(slot.start(), 16).unwrap());
    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    let resizes = resize_event_indices(&recording);
    let syncs = sync_event_indices(&recording, Synchronization::All);

    assert_eq!(switch_writes.len(), 1);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(resizes.len(), 1);
    assert!(switch_writes[0] < sb_writes[0]);
    assert!(
        syncs
            .iter()
            .any(|&s| s > switch_writes[0] && s < sb_writes[0])
    );
    assert!(sb_writes[0] < resizes[0]);
    assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < resizes[0]));
    assert!(syncs.iter().any(|&s| s > resizes[0]));

    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), initial_len);
    assert_eq!(read_disk_superblock(&path).eof_address().get(), initial_len);
}

#[test]
fn non_persistent_always_phase_five_defers_trailing_free_space_below_truncation_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non_persistent_defer_tail.h5");
    build_fixture(&path, FixtureKind::NonPersistentFsmAggr, 128);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let initial_len = engine.image.len();
    let below_limit = TRAILING_FREE_TRUNCATION_LIMIT.get() - 1;
    let tail_bytes = vec![0xEEu8; usize::try_from(below_limit).unwrap()];

    let appended_at = engine.append(&tail_bytes).unwrap();
    let trailing_range = FileRange::new(PhysicalAddress::new(appended_at), below_limit).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    let grown_len = engine.image.len();
    assert_eq!(grown_len, initial_len + below_limit);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x55; 16]).unwrap()],
            freed: vec![(trailing_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let commit_recording = disk_log::finish();

    assert!(write_event_indices_overlapping(&commit_recording, sb_range).is_empty());
    assert!(resize_event_indices(&commit_recording).is_empty());
    assert_eq!(
        sync_event_indices(&commit_recording, Synchronization::All).len(),
        1
    );
    assert_eq!(engine.image.len(), grown_len);
    assert_eq!(engine.context.superblock().eof_address().get(), grown_len);
    assert!(engine.space.reusable_bytes().unwrap().get() >= below_limit);

    disk_log::start();
    engine.close_session(false).unwrap();
    let close_recording = disk_log::finish();
    assert_eq!(
        write_event_indices_overlapping(&close_recording, sb_range).len(),
        1
    );
    assert_eq!(resize_event_indices(&close_recording).len(), 1);
    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), initial_len);
    assert_eq!(read_disk_superblock(&path).eof_address().get(), initial_len);
}

#[test]
fn non_persistent_free_space_reuse_without_eof_growth_barriers_phase_one_before_stage_three() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse_barrier.h5");
    build_fixture(&path, FixtureKind::NonPersistentFsmAggr, 256);
    let slot = dataset_data_range(&path, "slot");
    let tail = dataset_data_range(&path, "tail");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let freed_region = FileRange::new(tail.start(), 128).unwrap();
    let eoa = engine.end_of_allocation().unwrap();
    let freed_stored = engine
        .context
        .address_map()
        .to_stored(freed_region.start())
        .unwrap();
    engine
        .space
        .record_freed(
            eoa,
            Extent::new(freed_stored, ByteLength::new(128)).unwrap(),
            FreeClass::Dead,
        )
        .unwrap();
    let len_before = engine.image.len();

    let mut phase1_range = None;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let payload = vec![0x66u8; 64];
            let at = eng.alloc_or_append_typed(&payload, AllocationClass::Metadata)?;
            phase1_range = Some(FileRange::new(
                PhysicalAddress::new(at),
                payload.len() as u64,
            )?);
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x88; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let phase1_range = phase1_range.unwrap();
    assert_eq!(engine.image.len(), len_before);
    assert!(write_event_indices_overlapping(&recording, sb_range).is_empty());

    let p1 = write_event_indices_overlapping(&recording, phase1_range);
    let s3 = write_event_indices_overlapping(&recording, FileRange::new(slot.start(), 16).unwrap());
    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(p1.len(), 1);
    assert_eq!(s3.len(), 1);
    assert!(p1[0] < s3[0]);
    assert!(syncs.iter().any(|&s| s > p1[0] && s < s3[0]));
    assert!(syncs.iter().any(|&s| s > s3[0]));
    drop(engine);
}

#[test]
fn persistent_free_space_reuse_without_eof_growth_runs_phase_two_excluding_own_frees() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("persistent_reuse.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 512);
    let slot = dataset_data_range(&path, "slot");
    let tail = dataset_data_range(&path, "tail");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let reusable_region = FileRange::new(tail.start(), 256).unwrap();
    let eoa = engine.end_of_allocation().unwrap();
    let reusable_stored = engine
        .context
        .address_map()
        .to_stored(reusable_region.start())
        .unwrap();
    engine
        .space
        .record_freed(
            eoa,
            Extent::new(reusable_stored, ByteLength::new(256)).unwrap(),
            FreeClass::Dead,
        )
        .unwrap();
    engine.fsm_dirty = true;
    engine.finalize_persist().unwrap();

    let persisted_reusable_before: Vec<_> = engine.space.reusable_sections().collect();
    assert!(!persisted_reusable_before.is_empty());
    let len_before = engine.image.len();

    let sb_range = superblock_range(&engine);
    let newly_freed = FileRange::new(tail.start().checked_add(256).unwrap(), 128).unwrap();
    let newly_freed_stored = engine
        .context
        .address_map()
        .to_stored(newly_freed.start())
        .unwrap();

    let mut phase1_range = None;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let payload = vec![0x55u8; 64];
            let at = eng.alloc_or_append_typed(&payload, AllocationClass::Metadata)?;
            phase1_range = Some(FileRange::new(
                PhysicalAddress::new(at),
                payload.len() as u64,
            )?);
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x9A; 16])?],
                freed: vec![(newly_freed, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let phase1_range = phase1_range.unwrap();
    let allocated_stored = engine
        .context
        .address_map()
        .to_stored(phase1_range.start())
        .unwrap();
    assert!(
        persisted_reusable_before.iter().any(|extent| {
            extent.start() <= allocated_stored
                && extent.end().get() >= allocated_stored.get() + phase1_range.length()
        }),
        "Phase 1 must reuse a persisted free section"
    );
    assert!(engine.image.len() <= len_before);
    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    let s3_writes =
        write_event_indices_overlapping(&recording, FileRange::new(slot.start(), 16).unwrap());
    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(s3_writes.len(), 1);
    assert!(sb_writes[0] < s3_writes[0]);
    assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < s3_writes[0]));

    let on_disk_bytes = engine.image.disk_bytes().unwrap();
    let snapshot_file = File::from_bytes(on_disk_bytes).unwrap();
    let persisted = snapshot_file.persisted_free_sections().unwrap().unwrap();
    assert!(
        persisted.sections().all(|section| {
            let start = section.address().get();
            let end = start + section.length().get();
            (end <= allocated_stored.get()
                || start >= allocated_stored.get() + phase1_range.length())
                && (end <= newly_freed_stored.get()
                    || start >= newly_freed_stored.get() + newly_freed.length())
        }),
        "Phase 2 persisted managers must exclude both the reused allocation and this commit's \
         newly freed extent"
    );
    drop(snapshot_file);
    drop(engine);
}

#[test]
fn reused_free_extent_plus_equal_alignment_gap_still_runs_phase_two() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse_cancel_gap.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 512);
    let slot = dataset_data_range(&path, "slot");
    let tail = dataset_data_range(&path, "tail");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let seed_len = 64u64;
    let freed_in_commit_one = FileRange::new(tail.start(), seed_len).unwrap();

    for _ in 0..8 {
        if engine.aggregation.unwrap().unused().next().is_some() {
            break;
        }
        engine
            .execute_fixed_header_commit(|phase1| {
                let eng = phase1.engine_mut()?;
                let _ = eng.alloc_or_append_typed(&[0x33u8; 512], AllocationClass::Metadata)?;
                Ok(FixedHeaderSwitches {
                    object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x34; 16])?],
                    ..FixedHeaderSwitches::default()
                })
            })
            .unwrap();
    }

    let agg_spare = engine
        .aggregation
        .unwrap()
        .unused()
        .next()
        .expect("expected active metadata aggregate window");
    assert!(agg_spare.len().get() >= 1_536);

    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let agg_cursor = eng.aggregation.unwrap().unused().next().unwrap().start();
            let sector_offset = agg_cursor.get() % 512;
            let mut pad_to_gap = (512 + (512 - seed_len) - sector_offset) % 512;
            if pad_to_gap < 512 {
                pad_to_gap += 512;
            }
            let pad_req = ReservationRequest::new(
                NonZeroByteLength::new(pad_to_gap).unwrap(),
                AllocationClass::Metadata,
            );
            let placement = eng.reserve_request(pad_req)?;
            let _ = eng.place(placement, &vec![0x44u8; pad_to_gap as usize])?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x45; 16])?],
                freed: vec![(freed_in_commit_one, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();

    let agg_cursor = engine
        .aggregation
        .unwrap()
        .unused()
        .next()
        .expect("expected remaining aggregate window")
        .start();
    assert_eq!(agg_cursor.get() % 512, 512 - seed_len);
    assert!(engine.space.largest(AllocationClass::Metadata).get() < 384);

    let reused_extent = engine
        .space
        .reusable_sections()
        .find(|extent| extent.len().get() >= seed_len)
        .expect("expected persisted free section");
    let reused_before = engine.space.reusable_bytes().unwrap();
    let len_before = engine.image.len();
    let sb_range = superblock_range(&engine);

    let mut allocated_from_free = None;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let reused = eng
                .space
                .allocate(ByteLength::new(seed_len), AllocationClass::Metadata)
                .expect("expected free-space allocation");
            let reused_phys = eng.context.address_map().to_physical(reused.start())?;
            eng.write_at(reused_phys.get(), &[0x55u8; 64])?;
            allocated_from_free = Some(reused);

            let single_sector_req = ReservationRequest::new(
                NonZeroByteLength::new(384).unwrap(),
                AllocationClass::Metadata,
            )
            .within_physical_sector(eng.context.superblock().base_address());
            let placement = eng.reserve_request(single_sector_req)?;
            let _ = eng.place(placement, &[0x66u8; 384])?;

            assert_eq!(
                eng.space.reusable_bytes()?,
                reused_before,
                "net reusable_bytes must cancel out between free reuse and aggregate alignment gap"
            );
            assert_eq!(eng.image.len(), len_before);

            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x77; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let allocated_from_free = allocated_from_free.unwrap();
    assert!(allocated_from_free.start() >= reused_extent.start());
    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    let s3_writes =
        write_event_indices_overlapping(&recording, FileRange::new(slot.start(), 16).unwrap());
    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(
        sb_writes.len(),
        1,
        "Phase 2 must run when persisted free space is reused even if net reusable_bytes is unchanged"
    );
    assert_eq!(s3_writes.len(), 1);
    assert!(sb_writes[0] < s3_writes[0]);
    assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < s3_writes[0]));

    let on_disk = engine.image.disk_bytes().unwrap();
    let snapshot_file = File::from_bytes(on_disk).unwrap();
    let persisted = snapshot_file.persisted_free_sections().unwrap().unwrap();
    assert!(
        persisted.sections().all(|section| {
            let start = section.address().get();
            let end = start + section.length().get();
            end <= allocated_from_free.start().get() || start >= allocated_from_free.end().get()
        }),
        "persisted managers must exclude the reused free extent"
    );
    drop(snapshot_file);
    drop(engine);
}

#[rstest]
#[case::non_persistent_fsm_aggr(FixtureKind::NonPersistentFsmAggr)]
#[case::persistent_fsm_aggr(FixtureKind::PersistentFsmAggr)]
fn zero_allocation_commit_on_file_with_trailing_bytes_past_superblock_eof_skips_phase_two(
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trailing_bytes.h5");
    build_fixture(&path, kind, 128);
    let slot = dataset_data_range(&path, "slot");

    let mut bytes = fs::read(&path).unwrap();
    let sb_eof = read_disk_superblock(&path).eof_address().get();
    assert_eq!(bytes.len() as u64, sb_eof);
    bytes.extend_from_slice(&[0xCCu8; 128]);
    fs::write(&path, &bytes).unwrap();

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    assert_eq!(engine.image.len(), sb_eof + 128);
    assert_eq!(engine.context.superblock().eof_address().get(), sb_eof);
    let sb_range = superblock_range(&engine);
    let switch_range = FileRange::new(slot.start(), 16).unwrap();

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![
                LiveWrite::new(switch_range.start(), vec![0x5Du8; 16]).unwrap(),
            ],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    assert!(
        write_event_indices_overlapping(&recording, sb_range).is_empty(),
        "zero-allocation commit must skip Phase 2 even when trailing bytes exist past superblock EOF"
    );
    let writes: Vec<_> = recording
        .events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, IoEvent::Write { .. }))
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(
        write_event_indices_overlapping(&recording, switch_range),
        vec![writes[0].0]
    );
    assert_eq!(
        sync_event_indices(&recording, Synchronization::All).len(),
        1
    );
    assert_eq!(engine.context.superblock().eof_address().get(), sb_eof);
    assert_eq!(engine.image.len(), sb_eof + 128);
    drop(engine);
}

#[test]
fn allocating_non_persistent_page_commit_pads_to_page_in_phase_two_and_retains_freed_extents() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non_persistent_page_alloc.h5");
    build_fixture(&path, FixtureKind::NonPersistentPage, 256);
    let slot = dataset_data_range(&path, "slot");
    let tail = dataset_data_range(&path, "tail");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let page_size = engine.space.page_size().unwrap().get();
    assert_eq!(page_size, 512);
    let sb_range = superblock_range(&engine);
    let initial_len = engine.image.len();
    assert_eq!(initial_len % page_size, 0);

    let mut phase1_end = 0;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let payload = [0x7Au8; 128];
            let at = eng.alloc_or_append_typed(&payload, AllocationClass::Metadata)?;
            phase1_end = at + payload.len() as u64;
            assert_ne!(phase1_end % page_size, 0);
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x8B; 16])?],
                freed: vec![(
                    FileRange::new(tail.start(), 128).unwrap(),
                    FreeClass::Page(PageType::Raw),
                )],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    let expected_eof = phase1_end.next_multiple_of(page_size);
    assert_eq!(engine.image.len(), expected_eof);
    assert_eq!(
        engine.context.superblock().eof_address().get(),
        expected_eof
    );
    assert!(resize_event_indices(&recording).is_empty());
    assert!(
        engine.space.reusable_sections().next().is_none(),
        "non-persistent PAGE Phase 5 must retain freed extents without admitting them as reusable"
    );

    let sb_writes = write_event_indices_overlapping(&recording, sb_range);
    let s3_writes =
        write_event_indices_overlapping(&recording, FileRange::new(slot.start(), 16).unwrap());
    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(s3_writes.len(), 1);
    assert!(sb_writes[0] < s3_writes[0]);
    assert!(syncs.iter().any(|&s| s < sb_writes[0]));
    assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < s3_writes[0]));
    assert!(syncs.iter().any(|&s| s > s3_writes[0]));
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), expected_eof);
    assert_eq!(
        read_disk_superblock(&path).eof_address().get(),
        expected_eof
    );
}

#[test]
fn lazy_allocation_snapshot_skips_cloning_on_zero_allocation_commit_and_restores_on_phase_one_rollback()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lazy_snapshot.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::OnClose,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let base_eoa = engine.end_of_allocation().unwrap();
    let synthetic_eoa = RelativeAddress::new(base_eoa.get() + 256 * 128);
    for index in 0..256u64 {
        let start = RelativeAddress::new(base_eoa.get() + index * 128);
        engine
            .space
            .record_freed(
                synthetic_eoa,
                Extent::new(start, ByteLength::new(64)).unwrap(),
                FreeClass::Dead,
            )
            .unwrap();
    }
    for index in 0..32u64 {
        engine.vl_overwrite_heaps.insert(
            PhysicalAddress::new(index * 64),
            vec![FileRange::new(PhysicalAddress::new(index * 64), 32).unwrap()],
        );
    }
    let heaps_before = engine.vl_overwrite_heaps.clone();
    let free_before: Vec<_> = engine.space.reusable_sections().collect();

    let switches_direct = FixedHeaderSwitches {
        object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x31; 16]).unwrap()],
        ..FixedHeaderSwitches::default()
    };
    let switches_readonly = FixedHeaderSwitches {
        object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x32; 16]).unwrap()],
        ..FixedHeaderSwitches::default()
    };
    let switches_control = FixedHeaderSwitches {
        object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x33; 16]).unwrap()],
        ..FixedHeaderSwitches::default()
    };

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (res, direct_measured) =
            allocation::measure("fixed_header_zero_alloc_switches", || {
                engine.execute_fixed_header_switches(switches_direct)
            });
        res.unwrap();

        let (res, readonly_measured) =
            allocation::measure("fixed_header_zero_alloc_readonly_phase1", || {
                engine.execute_fixed_header_commit(|phase1| {
                    assert!(
                        phase1
                            .engine()
                            .context
                            .superblock()
                            .base_address()
                            .is_zero()
                    );
                    Ok(switches_readonly)
                })
            });
        res.unwrap();

        let (res, control_measured) =
            allocation::measure("fixed_header_lazy_snapshot_control", || {
                engine.execute_fixed_header_commit(|phase1| {
                    let _ = phase1.engine_mut()?;
                    Ok(switches_control)
                })
            });
        res.unwrap();

        assert!(
            control_measured.bytes >= 4_096,
            "control must capture SessionSpace and vl_overwrite_heaps snapshot: {control_measured}"
        );
        assert_eq!(
            direct_measured.blocks, 0,
            "zero-allocation switches must not allocate for snapshots: {direct_measured}"
        );
        assert_eq!(
            readonly_measured.blocks, 0,
            "read-only Phase 1 inspection must not allocate for snapshots: {readonly_measured}"
        );
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        engine
            .execute_fixed_header_switches(switches_direct)
            .unwrap();
        engine
            .execute_fixed_header_commit(|phase1| {
                assert!(
                    phase1
                        .engine()
                        .context
                        .superblock()
                        .base_address()
                        .is_zero()
                );
                Ok(switches_readonly)
            })
            .unwrap();
        engine
            .execute_fixed_header_commit(|phase1| {
                let _ = phase1.engine_mut()?;
                Ok(switches_control)
            })
            .unwrap();
    }

    let err = engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let _ = eng
                .space
                .allocate(ByteLength::new(64), AllocationClass::Metadata);
            eng.vl_overwrite_heaps.insert(
                PhysicalAddress::new(99_999),
                vec![FileRange::new(PhysicalAddress::new(0), 16).unwrap()],
            );
            Err(Error::EditUnsupported("simulated phase-one abort"))
        })
        .unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(reason, "simulated phase-one abort");
    assert_eq!(engine.vl_overwrite_heaps, heaps_before);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    drop(engine);
}

#[rstest]
#[case::stage_3a(SwitchStage::ReferenceCountIncrement)]
#[case::stage_3b(SwitchStage::ObjectAndLink)]
#[case::stage_3c(SwitchStage::Unlink)]
#[case::stage_3d(SwitchStage::ReferenceCountDecrement)]
fn extend_switches_orders_body_write_before_root_timestamp_for_every_stage(
    #[case] stage: SwitchStage,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stage_timestamp_order.h5");
    build_fixture(&path, FixtureKind::NonPersistentNone, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let pre_range = FileRange::new(slot.start(), 8).unwrap();
    let body_range = FileRange::new(slot.start().checked_add(16).unwrap(), 16).unwrap();
    let ts_range = FileRange::new(slot.start().checked_add(48).unwrap(), 16).unwrap();
    let post_range = FileRange::new(slot.start().checked_add(80).unwrap(), 8).unwrap();

    let mut switches = FixedHeaderSwitches::default();
    match stage {
        SwitchStage::ReferenceCountIncrement => {
            switches
                .object_and_link_switches
                .push(LiveWrite::new(post_range.start(), vec![0xB0; 8]).unwrap());
        }
        SwitchStage::ObjectAndLink => {
            switches
                .reference_count_increments
                .push(LiveWrite::new(pre_range.start(), vec![0xA0; 8]).unwrap());
            switches
                .unlink_switches
                .push(LiveWrite::new(post_range.start(), vec![0xC0; 8]).unwrap());
        }
        SwitchStage::Unlink => {
            switches
                .object_and_link_switches
                .push(LiveWrite::new(pre_range.start(), vec![0xB0; 8]).unwrap());
            switches
                .reference_count_decrements
                .push(LiveWrite::new(post_range.start(), vec![0xD0; 8]).unwrap());
        }
        SwitchStage::ReferenceCountDecrement => {
            switches
                .unlink_switches
                .push(LiveWrite::new(pre_range.start(), vec![0xC0; 8]).unwrap());
        }
    }
    V2HeaderUpdateOutput {
        live_write: Some(LiveWrite::new(body_range.start(), vec![0x11; 16]).unwrap()),
        root_timestamp_write: Some(LiveWrite::new(ts_range.start(), vec![0x22; 16]).unwrap()),
        freed: Vec::new(),
    }
    .extend_switches(stage, &mut switches);

    disk_log::start();
    engine.execute_fixed_header_switches(switches).unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let body_writes = write_event_indices_overlapping(&recording, body_range);
    let ts_writes = write_event_indices_overlapping(&recording, ts_range);
    let syncs = sync_event_indices(&recording, Synchronization::All);
    assert_eq!(body_writes.len(), 1);
    assert_eq!(ts_writes.len(), 1);
    assert!(
        body_writes[0] < ts_writes[0],
        "body write must precede root timestamp write for {stage:?}"
    );
    assert!(
        syncs
            .iter()
            .any(|&sync| sync > body_writes[0] && sync < ts_writes[0]),
        "sync barrier must separate body write from root timestamp write for {stage:?}"
    );

    if stage != SwitchStage::ReferenceCountIncrement {
        let pre_writes = write_event_indices_overlapping(&recording, pre_range);
        assert_eq!(pre_writes.len(), 1);
        assert!(pre_writes[0] < body_writes[0]);
        assert!(
            syncs
                .iter()
                .any(|&sync| sync > pre_writes[0] && sync < body_writes[0])
        );
    }
    if stage != SwitchStage::ReferenceCountDecrement {
        let post_writes = write_event_indices_overlapping(&recording, post_range);
        assert_eq!(post_writes.len(), 1);
        assert!(ts_writes[0] < post_writes[0]);
        assert!(
            syncs
                .iter()
                .any(|&sync| sync > ts_writes[0] && sync < post_writes[0])
        );
    }
}

#[rstest]
#[case::threshold_one(1, 512)]
#[case::above_threshold(4_096, 4_096)]
fn flat_session_without_aggregation_defers_small_tail_and_truncates_on_close(
    #[case] threshold: u64,
    #[case] extent_len: u64,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non_aggregated_flat.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(threshold));
    builder.create_dataset("slot").with_data::<u8>(&[0x11; 128]);
    builder.write(&path).unwrap();
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        sync_policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine.aggregation = None;
    let sb_range = superblock_range(&engine);
    let initial_len = engine.image.len();

    let first_bytes = vec![0xAAu8; usize::try_from(extent_len).unwrap()];
    let second_bytes = vec![0xBBu8; usize::try_from(extent_len).unwrap()];
    let first_at = engine.append(&first_bytes).unwrap();
    let second_at = engine.append(&second_bytes).unwrap();
    let first_range = FileRange::new(PhysicalAddress::new(first_at), extent_len).unwrap();
    let second_range = FileRange::new(PhysicalAddress::new(second_at), extent_len).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    let grown_len = engine.image.len();
    assert_eq!(grown_len, initial_len + 2 * extent_len);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x33; 16]).unwrap()],
            freed: vec![(second_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x44; 16]).unwrap()],
            freed: vec![(first_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let commit_recording = disk_log::finish();

    assert!(write_event_indices_overlapping(&commit_recording, sb_range).is_empty());
    assert!(resize_event_indices(&commit_recording).is_empty());
    assert_eq!(engine.image.len(), grown_len);
    assert_eq!(
        engine.space.reusable_bytes().unwrap(),
        ByteLength::new(2 * extent_len)
    );

    disk_log::start();
    engine.close_session(false).unwrap();
    let close_recording = disk_log::finish();
    let sb_writes = write_event_indices_overlapping(&close_recording, sb_range);
    let resizes = resize_event_indices(&close_recording);
    let syncs = sync_event_indices(&close_recording, Synchronization::All);
    assert_eq!(sb_writes.len(), 1);
    assert_eq!(resizes.len(), 1);
    assert!(sb_writes[0] < resizes[0]);
    match sync_policy {
        SyncPolicy::Always => {
            assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < resizes[0]));
            assert!(syncs.iter().any(|&s| s > resizes[0]));
        }
        SyncPolicy::OnClose => {
            assert_eq!(syncs.len(), 1);
            assert!(syncs[0] > resizes[0]);
        }
    }
    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), initial_len);
    assert_eq!(read_disk_superblock(&path).eof_address().get(), initial_len);
}

#[rstest]
fn flat_session_without_aggregation_truncates_sub_threshold_tail_on_commit(
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non_aggregated_flat_sub_threshold.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(4_096));
    builder.create_dataset("slot").with_data::<u8>(&[0x11; 128]);
    builder.write(&path).unwrap();
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        sync_policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine.aggregation = None;
    let sb_range = superblock_range(&engine);
    let switch_range = FileRange::new(slot.start(), 16).unwrap();
    let initial_len = engine.image.len();

    let first_at = engine.append(&[0xAAu8; 512]).unwrap();
    let second_at = engine.append(&[0xBBu8; 512]).unwrap();
    let first_range = FileRange::new(PhysicalAddress::new(first_at), 512).unwrap();
    let second_range = FileRange::new(PhysicalAddress::new(second_at), 512).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    assert_eq!(engine.image.len(), initial_len + 1_024);

    for (freed_range, marker, expected_len) in [
        (second_range, 0x33u8, initial_len + 512),
        (first_range, 0x44u8, initial_len),
    ] {
        disk_log::start();
        engine
            .execute_fixed_header_switches(FixedHeaderSwitches {
                object_and_link_switches: vec![
                    LiveWrite::new(slot.start(), vec![marker; 16]).unwrap(),
                ],
                freed: vec![(freed_range, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
            .unwrap();
        let commit_recording = disk_log::finish();

        let switch_writes = write_event_indices_overlapping(&commit_recording, switch_range);
        let sb_writes = write_event_indices_overlapping(&commit_recording, sb_range);
        let resizes = resize_event_indices(&commit_recording);
        let syncs = sync_event_indices(&commit_recording, Synchronization::All);
        assert_eq!(switch_writes.len(), 1);
        assert_eq!(sb_writes.len(), 1);
        assert_eq!(resizes.len(), 1);
        assert!(switch_writes[0] < sb_writes[0]);
        assert!(sb_writes[0] < resizes[0]);
        match sync_policy {
            SyncPolicy::Always => {
                assert!(
                    syncs
                        .iter()
                        .any(|&s| s > switch_writes[0] && s < sb_writes[0])
                );
                assert!(syncs.iter().any(|&s| s > sb_writes[0] && s < resizes[0]));
                assert!(syncs.iter().any(|&s| s > resizes[0]));
            }
            SyncPolicy::OnClose => {
                assert!(syncs.is_empty());
            }
        }
        assert_eq!(engine.image.len(), expected_len);
        assert_eq!(
            engine.context.superblock().eof_address().get(),
            expected_len
        );
        assert_eq!(engine.space.reusable_bytes().unwrap(), ByteLength::new(0));
    }

    disk_log::start();
    engine.close_session(false).unwrap();
    let close_recording = disk_log::finish();
    assert!(write_event_indices_overlapping(&close_recording, sb_range).is_empty());
    assert!(resize_event_indices(&close_recording).is_empty());
    assert_eq!(
        sync_event_indices(&close_recording, Synchronization::All).len(),
        1
    );
    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), initial_len);
    assert_eq!(read_disk_superblock(&path).eof_address().get(), initial_len);
}

#[rstest]
fn non_persistent_aggregated_sub_threshold_tail_truncates_on_commit(
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
    #[values(false, true)] drop_without_close: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sub_threshold_commit.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(4_096));
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(&path).unwrap();
    let before = fs::metadata(&path).unwrap().len();

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(sync_policy),
        )
        .unwrap();
        file.root()
            .create_dataset("tail_a", |d| {
                d.with_data::<u8>(&[0x11; 3_000]);
            })
            .unwrap();
        file.root()
            .create_dataset("tail_b", |d| {
                d.with_data::<u8>(&[0x22; 3_000]);
            })
            .unwrap();
        file.commit().unwrap();
        let grown = fs::metadata(&path).unwrap().len();
        assert!(grown >= before + 6_000);

        file.root().delete("tail_b").unwrap();
        file.commit().unwrap();
        let after_first_delete = fs::metadata(&path).unwrap().len();
        assert!(
            after_first_delete < grown,
            "deleting sub-threshold tail_b must truncate on commit (grown {grown}, after {after_first_delete})"
        );

        file.root().delete("tail_a").unwrap();
        file.commit().unwrap();
        let after_second_delete = fs::metadata(&path).unwrap().len();
        assert!(
            after_second_delete < before + 2_048,
            "deleting sub-threshold tail_a must truncate on commit (before {before}, after {after_second_delete})"
        );

        if !drop_without_close {
            file.close().unwrap();
        }
    }

    let final_len = fs::metadata(&path).unwrap().len();
    assert!(
        final_len < before + 2_048,
        "close/drop must leave no residual sub-threshold tail (before {before}, final {final_len})"
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.file_size(), final_len);
    assert_eq!(reopened.root().datasets().unwrap(), vec!["keep"]);
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    reopened.close().unwrap();
}

#[test]
fn sub_threshold_tail_extents_separated_by_interior_aggregate_window_truncate_on_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interior_aggr_sub_threshold.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(4_096));
    builder.create_dataset("slot").with_data::<u8>(&[0x11; 128]);
    builder.write(&path).unwrap();
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let initial_len = engine.image.len();

    let mut lower_range = None;
    let mut upper_range = None;
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let raw_at = eng.alloc_or_append_typed(&[0xAAu8; 2_000], AllocationClass::Raw)?;
            let meta_at = eng.alloc_or_append_typed(&[0xBBu8; 3_000], AllocationClass::Metadata)?;
            lower_range = Some(FileRange::new(PhysicalAddress::new(raw_at), 2_000)?);
            upper_range = Some(FileRange::new(PhysicalAddress::new(meta_at), 3_000)?);
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x22; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let lower_range = lower_range.unwrap();
    let upper_range = upper_range.unwrap();
    assert_eq!(lower_range.start().get(), initial_len);
    assert_eq!(upper_range.start().get(), initial_len + 2_048);
    assert_eq!(engine.image.len(), initial_len + 5_048);

    let lower_stored = engine
        .context
        .address_map()
        .to_stored(lower_range.start())
        .unwrap();
    let upper_stored = engine
        .context
        .address_map()
        .to_stored(upper_range.start())
        .unwrap();

    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x33; 16]).unwrap()],
            freed: vec![(upper_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    assert_eq!(engine.image.len(), initial_len + 2_000);
    assert_eq!(
        engine.context.superblock().eof_address().get(),
        initial_len + 2_000
    );
    assert_eq!(engine.space.reusable_bytes().unwrap(), ByteLength::new(0));
    assert_eq!(
        engine
            .space
            .overlapping_tracked(Extent::new(upper_stored, ByteLength::new(64)).unwrap()),
        None
    );

    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x44; 16]).unwrap()],
            freed: vec![(lower_range, FreeClass::Dead)],
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    assert_eq!(engine.space.reusable_bytes().unwrap(), ByteLength::new(0));
    assert_eq!(
        engine
            .space
            .overlapping_tracked(Extent::new(lower_stored, ByteLength::new(64)).unwrap()),
        None
    );

    disk_log::start();
    engine.close_session(false).unwrap();
    let close_recording = disk_log::finish();
    assert!(write_event_indices_overlapping(&close_recording, sb_range).is_empty());
    assert!(resize_event_indices(&close_recording).is_empty());
    assert_eq!(engine.image.len(), initial_len);
    assert_eq!(engine.context.superblock().eof_address().get(), initial_len);
    drop(engine);

    assert_eq!(fs::metadata(&path).unwrap().len(), initial_len);
    assert_eq!(read_disk_superblock(&path).eof_address().get(), initial_len);
}

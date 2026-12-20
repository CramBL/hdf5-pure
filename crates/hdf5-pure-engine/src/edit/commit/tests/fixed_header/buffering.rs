use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::{PhysicalAddress, SuperblockStatusFlag};
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_space::__private::{AllocationClass, FreeClass};
use test_util::disk_log::{self, IoEvent, Synchronization};

use super::support::{
    FixtureKind, build_fixture, dataset_data_range, open_engine, superblock_range,
    sync_event_indices, write_event_indices_overlapping,
};
use crate::edit::DEFERRED_FREE_SYNC_LIMIT;
use crate::edit::commit::PublicationState;
use crate::edit::commit::fixed_header::{FixedHeaderSwitches, LiveWrite};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{MetadataCacheConfig, Source};
use crate::{File, SyncPolicy};

#[test]
fn operation_buffering_under_on_close_flushes_at_every_phase_barrier_without_fsync() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("operation_buffering.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 512);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::OnClose,
        Some(WriteBuffering::Operation {
            page_size: 4_096,
            max_bytes: 65_536,
        }),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&engine);
    let s3a = FileRange::new(slot.start(), 8).unwrap();
    let s3b = FileRange::new(slot.start().checked_add(16).unwrap(), 8).unwrap();
    let s3c = FileRange::new(slot.start().checked_add(32).unwrap(), 8).unwrap();

    let mut phase1_range = None;
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut();
            let payload = [0x42u8; 128];
            let at = eng.alloc_or_append_typed(&payload, AllocationClass::Metadata)?;
            phase1_range = Some(FileRange::new(
                PhysicalAddress::new(at),
                payload.len() as u64,
            )?);
            Ok(FixedHeaderSwitches {
                reference_count_increments: vec![LiveWrite::new(s3a.start(), vec![0x1A; 8])?],
                object_and_link_switches: vec![LiveWrite::new(s3b.start(), vec![0x2B; 8])?],
                unlink_switches: vec![LiveWrite::new(s3c.start(), vec![0x3C; 8])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let recording = disk_log::finish();

    assert!(sync_event_indices(&recording, Synchronization::All).is_empty());
    assert!(sync_event_indices(&recording, Synchronization::Data).is_empty());

    let p1 = write_event_indices_overlapping(&recording, phase1_range.unwrap());
    let sb = write_event_indices_overlapping(&recording, sb_range);
    let w3a = write_event_indices_overlapping(&recording, s3a);
    let w3b = write_event_indices_overlapping(&recording, s3b);
    let w3c = write_event_indices_overlapping(&recording, s3c);

    assert!(!p1.is_empty());
    assert_eq!(sb.len(), 1);
    assert_eq!(w3a.len(), 1);
    assert_eq!(w3b.len(), 1);
    assert_eq!(w3c.len(), 1);
    assert!(*p1.last().unwrap() < sb[0]);
    assert!(sb[0] < w3a[0]);
    assert!(w3a[0] < w3b[0]);
    assert!(w3b[0] < w3c[0]);

    let disk = engine.image.disk_bytes().unwrap();
    assert_eq!(
        &disk[s3a.start().get() as usize..s3a.end().get() as usize],
        &[0x1A; 8]
    );
    assert_eq!(
        &disk[s3b.start().get() as usize..s3b.end().get() as usize],
        &[0x2B; 8]
    );
    assert_eq!(
        &disk[s3c.start().get() as usize..s3c.end().get() as usize],
        &[0x3C; 8]
    );
    drop(engine);
}

#[test]
fn session_buffering_retains_dirty_pages_across_barriers_and_holds_v3_crash_mark() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session_buffering.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::OnClose,
        None,
        MetadataCacheConfig::disabled(),
    );
    engine.set_page_buffer_size(1 << 20).unwrap();
    assert!(
        engine
            .held_status_flags
            .contains(SuperblockStatusFlag::WriteAccess)
    );
    let disk_before = engine.image.disk_bytes().unwrap();

    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut();
            let _ = eng.alloc_or_append_typed(&[0x71u8; 128], AllocationClass::Metadata)?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x82; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let commit_recording = disk_log::finish();

    assert!(
        commit_recording
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. })),
        "WriteBuffering::Session must retain buffered pages across phase barriers: \
         {commit_recording:?}"
    );
    assert_eq!(engine.image.disk_bytes().unwrap(), disk_before);
    assert!(
        engine
            .context
            .superblock()
            .consistency_flags()
            .contains(SuperblockStatusFlag::WriteAccess)
    );
    assert_eq!(
        engine.image.read_exact_at(slot.start().get(), 16).unwrap(),
        vec![0x82; 16]
    );

    engine.force_sync().unwrap();
    let disk_after_sync = engine.image.disk_bytes().unwrap();
    assert_eq!(
        &disk_after_sync[slot.start().get() as usize..slot.start().get() as usize + 16],
        &[0x82; 16]
    );
    let synced_sb = superblock::read(disk_after_sync.as_slice())
        .unwrap()
        .superblock;
    assert!(
        synced_sb
            .consistency_flags()
            .contains(SuperblockStatusFlag::WriteAccess)
    );
    drop(engine);
}

#[test]
fn on_close_defers_freed_extents_and_auto_syncs_at_the_deferred_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("on_close_deferred.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::OnClose,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let first_start = engine.append(&[0x10u8; 1_024]).unwrap();
    let first_freed = FileRange::new(PhysicalAddress::new(first_start), 1_024).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    engine.fsm_dirty = false;

    disk_log::start();
    engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xA0; 16])?],
                freed: vec![(first_freed, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let first_recording = disk_log::finish();

    assert!(sync_event_indices(&first_recording, Synchronization::All).is_empty());
    assert!(engine.space.has_deferred_frees());
    assert_eq!(engine.space.deferred_bytes(), ByteLength::new(1_024));
    assert!(!engine.fsm_dirty);

    let limit_bytes = DEFERRED_FREE_SYNC_LIMIT.get();
    let chunk_size = usize::try_from(limit_bytes).unwrap();
    let big_start = engine.append(&vec![0x20u8; chunk_size]).unwrap();
    let big_freed = FileRange::new(PhysicalAddress::new(big_start), limit_bytes).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;

    disk_log::start();
    engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xB0; 16])?],
                freed: vec![(big_freed, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let second_recording = disk_log::finish();

    assert!(
        !sync_event_indices(&second_recording, Synchronization::All).is_empty(),
        "reaching DEFERRED_FREE_SYNC_LIMIT must trigger force_sync()"
    );
    assert!(!engine.space.has_deferred_frees());
    assert_eq!(engine.space.deferred_bytes(), ByteLength::new(0));
    assert!(engine.fsm_dirty);
    assert!(engine.space.reusable_bytes().unwrap().get() >= limit_bytes + 1_024);
    drop(engine);
}

#[test]
fn switched_writes_invalidate_metadata_cache_and_clear_proved_free_of_references() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache_and_ref_flag.h5");
    build_fixture(&path, FixtureKind::NonPersistentFsmAggr, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Operation {
            page_size: 4_096,
            max_bytes: 65_536,
        }),
        MetadataCacheConfig::new(65_536),
    );
    let cached_offset = slot.start().get();
    let cached_len = 64usize;

    let first_read = engine
        .image
        .read_metadata(cached_offset, cached_len)
        .unwrap()
        .into_vec();
    assert_eq!(first_read, vec![0x11; cached_len]);
    let second_read = engine
        .image
        .read_metadata(cached_offset, cached_len)
        .unwrap()
        .into_vec();
    assert_eq!(second_read, first_read);
    let stats_before = engine.image.metadata_cache_stats().unwrap();
    assert_eq!(stats_before.hits(), 1);

    engine.proved_free_of_references = true;
    let switch_offset = PhysicalAddress::new(cached_offset + 16);
    let updated_slice = vec![0xFEu8; 16];
    engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(
                    switch_offset,
                    updated_slice.clone(),
                )?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();

    assert!(!engine.proved_free_of_references);
    let after_switch = engine
        .image
        .read_metadata(cached_offset, cached_len)
        .unwrap()
        .into_vec();
    let mut expected = vec![0x11u8; cached_len];
    expected[16..32].copy_from_slice(&updated_slice);
    assert_eq!(after_switch, expected);
    let stats_after = engine.image.metadata_cache_stats().unwrap();
    assert!(stats_after.misses() > stats_before.misses());

    engine.proved_free_of_references = true;
    let available_len = engine.image.len();
    let out_of_bounds = PhysicalAddress::new(available_len + 64);
    let err = engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(out_of_bounds, vec![0x01; 8])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    let Error::Format(FormatError::UnexpectedSourceEof {
        expected,
        available,
    }) = err
    else {
        panic!("expected UnexpectedSourceEof, got {err:?}");
    };
    assert_eq!(expected, available_len + 72);
    assert_eq!(available, available_len);
    assert!(
        engine.proved_free_of_references,
        "pre-mutation rollback must restore proved_free_of_references"
    );
    drop(engine);
}

#[test]
fn pre_mutation_rollback_under_session_buffering_preserves_earlier_committed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("session_rollback_preserves_prior_commit.h5");
    build_fixture(&path, FixtureKind::PersistentFsmAggr, 256);

    let mut engine = open_engine(
        &path,
        SyncPolicy::OnClose,
        None,
        MetadataCacheConfig::disabled(),
    );
    engine.set_page_buffer_size(1 << 20).unwrap();
    let disk_before_commits = engine.image.disk_bytes().unwrap();

    engine
        .create_group(&ObjectPathBuf::parse("committed_earlier"))
        .unwrap();
    engine.commit().unwrap();
    assert_eq!(
        engine.image.disk_bytes().unwrap(),
        disk_before_commits,
        "earlier commit must remain buffered in WriteBuffering::Session"
    );
    let len_after_first_commit = engine.image.len();

    let out_of_bounds = PhysicalAddress::new(len_after_first_commit + 256);
    let err = engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut();
            let _ = eng.append(&[0xEEu8; 128])?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(out_of_bounds, vec![0x01; 8])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    let Error::Format(FormatError::UnexpectedSourceEof {
        expected,
        available,
    }) = err
    else {
        panic!("expected UnexpectedSourceEof, got {err:?}");
    };
    assert_eq!(expected, len_after_first_commit + 264);
    assert_eq!(available, len_after_first_commit + 128);
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_after_first_commit);

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().groups().unwrap(),
        vec!["committed_earlier".to_string()]
    );
    drop(reopened);
}

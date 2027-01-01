use core::error::Error as CoreError;
use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_space::__private::{AllocationClass, FreeClass};
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent, Synchronization};

use super::support::{
    FixtureKind, build_fixture, dataset_data_range, open_engine, superblock_range,
    sync_event_indices, write_event_indices_overlapping,
};
use crate::SyncPolicy;
use crate::edit::CreationState;
use crate::edit::commit::PublicationState;
use crate::edit::commit::fixed_header::{FixedHeaderSwitches, LiveWrite};
use crate::edit::{TRAILING_FREE_TRUNCATION_LIMIT, WriteEngine};
use crate::error::Error;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{MetadataCacheConfig, Source as _};

fn assert_session_uncertain_and_blocks_subsequent_operations(
    engine: &mut WriteEngine,
    slot: FileRange,
) {
    assert_eq!(engine.publication, PublicationState::Uncertain);
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
    let err = engine.force_sync().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
    let err = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
    let err = engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x99; 8])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
}

#[derive(Clone, Copy, Debug)]
enum PreMutationFault {
    PhaseOneWrite,
    PreSuperblockBarrier,
    PhaseTwoManagerWrite,
}

#[rstest]
#[case::phase_one_write(
    FixtureKind::PersistentFsmAggr,
    WriteBuffering::Unbuffered,
    PreMutationFault::PhaseOneWrite
)]
#[case::pre_superblock_barrier_operation_buffered(
    FixtureKind::PersistentFsmAggr,
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PreMutationFault::PreSuperblockBarrier
)]
#[case::phase_two_manager_write(
    FixtureKind::PersistentFsmAggr,
    WriteBuffering::Unbuffered,
    PreMutationFault::PhaseTwoManagerWrite
)]
#[case::non_persistent_pre_superblock_barrier(
    FixtureKind::NonPersistentFsmAggr,
    WriteBuffering::Unbuffered,
    PreMutationFault::PreSuperblockBarrier
)]
fn fault_before_first_live_mutation_rolls_back_and_keeps_session_usable(
    #[case] kind: FixtureKind,
    #[case] buffering: WriteBuffering,
    #[case] fault: PreMutationFault,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pre_mutation_fault.h5");
    build_fixture(&path, kind, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut probe = open_engine(
        &path,
        SyncPolicy::Always,
        Some(buffering),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&probe);
    disk_log::start();
    probe
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let _ = eng.alloc_or_append_typed(&[0xAA; 128], AllocationClass::Metadata)?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xBB; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let baseline = disk_log::finish();
    drop(probe);

    build_fixture(&path, kind, 256);
    let slot = dataset_data_range(&path, "slot");
    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(buffering),
        MetadataCacheConfig::disabled(),
    );
    let len_before = engine.image.len();
    let sb_before = engine.context.superblock().clone();
    let free_before: Vec<_> = engine.space.reusable_sections().collect();
    let slot_before = engine.image.read_exact_at(slot.start().get(), 16).unwrap();

    let sb_event = write_event_indices_overlapping(&baseline, sb_range)[0];
    let writes_before_sb = baseline.events[..sb_event]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();

    disk_log::start();
    match fault {
        PreMutationFault::PhaseOneWrite => {
            disk_log::fail_write_after(0, 0);
        }
        PreMutationFault::PreSuperblockBarrier => {
            disk_log::fail_sync_after(0, FailurePoint::Before);
        }
        PreMutationFault::PhaseTwoManagerWrite => {
            assert!(
                writes_before_sb >= 2,
                "expected Phase 1 write and Phase 2 manager write before superblock"
            );
            disk_log::fail_write_after(writes_before_sb - 1, 0);
        }
    }

    let error = engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let _ = eng.alloc_or_append_typed(&[0xAA; 128], AllocationClass::Metadata)?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xBB; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected direct Error::Io on pre-mutation failure, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert!(
        write_event_indices_overlapping(&recording, sb_range).is_empty(),
        "superblock must not be written before a pre-mutation failure"
    );

    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.context.superblock(), &sb_before);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    assert_eq!(
        engine.image.read_exact_at(slot.start().get(), 16).unwrap(),
        slot_before
    );

    engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            let _ = eng.alloc_or_append_typed(&[0xCC; 128], AllocationClass::Metadata)?;
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xDD; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(
        engine.image.read_exact_at(slot.start().get(), 16).unwrap(),
        vec![0xDD; 16]
    );
    drop(engine);
}

#[derive(Clone, Copy, Debug)]
enum PostMutationFault {
    PhaseTwoSuperblockWrite,
    PostPhaseTwoBarrier,
    StageThreeSwitchWrite,
    StageThreeBarrier,
    ZeroAllocStageThreeWrite,
    ZeroAllocStageThreeBarrier,
}

#[rstest]
#[case::persistent_superblock_write(
    FixtureKind::PersistentFsmAggr,
    PostMutationFault::PhaseTwoSuperblockWrite
)]
#[case::non_persistent_superblock_write(
    FixtureKind::NonPersistentFsmAggr,
    PostMutationFault::PhaseTwoSuperblockWrite
)]
#[case::persistent_post_phase_two_barrier(
    FixtureKind::PersistentFsmAggr,
    PostMutationFault::PostPhaseTwoBarrier
)]
#[case::allocating_stage_three_write(
    FixtureKind::PersistentFsmAggr,
    PostMutationFault::StageThreeSwitchWrite
)]
#[case::allocating_stage_three_barrier(
    FixtureKind::PersistentFsmAggr,
    PostMutationFault::StageThreeBarrier
)]
#[case::zero_alloc_stage_three_write(
    FixtureKind::PersistentFsmAggr,
    PostMutationFault::ZeroAllocStageThreeWrite
)]
#[case::zero_alloc_stage_three_barrier(
    FixtureKind::NonPersistentNone,
    PostMutationFault::ZeroAllocStageThreeBarrier
)]
fn fault_at_or_after_first_live_mutation_marks_uncertain_and_returns_commit_interrupted(
    #[case] kind: FixtureKind,
    #[case] fault: PostMutationFault,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("post_mutation_fault.h5");
    build_fixture(&path, kind, 256);
    let slot = dataset_data_range(&path, "slot");
    let allocating = !matches!(
        fault,
        PostMutationFault::ZeroAllocStageThreeWrite | PostMutationFault::ZeroAllocStageThreeBarrier
    );

    let mut probe = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = superblock_range(&probe);
    disk_log::start();
    probe
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            if allocating {
                let _ = eng.alloc_or_append_typed(&[0xAA; 128], AllocationClass::Metadata)?;
            }
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xBB; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap();
    let baseline = disk_log::finish();
    drop(probe);

    build_fixture(&path, kind, 256);
    let slot = dataset_data_range(&path, "slot");
    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let switch_range = FileRange::new(slot.start(), 16).unwrap();
    let switch_event = write_event_indices_overlapping(&baseline, switch_range)[0];
    let syncs = sync_event_indices(&baseline, Synchronization::All);

    disk_log::start();
    match fault {
        PostMutationFault::PhaseTwoSuperblockWrite => {
            let sb_event = write_event_indices_overlapping(&baseline, sb_range)[0];
            let completed_writes = baseline.events[..sb_event]
                .iter()
                .filter(|event| matches!(event, IoEvent::Write { .. }))
                .count();
            disk_log::fail_write_after(completed_writes, 0);
        }
        PostMutationFault::PostPhaseTwoBarrier => {
            let sb_event = write_event_indices_overlapping(&baseline, sb_range)[0];
            let completed_syncs = syncs.iter().filter(|&&index| index < sb_event).count();
            disk_log::fail_sync_after(completed_syncs, FailurePoint::Before);
        }
        PostMutationFault::StageThreeSwitchWrite | PostMutationFault::ZeroAllocStageThreeWrite => {
            let completed_writes = baseline.events[..switch_event]
                .iter()
                .filter(|event| matches!(event, IoEvent::Write { .. }))
                .count();
            disk_log::fail_write_after(completed_writes, 0);
        }
        PostMutationFault::StageThreeBarrier | PostMutationFault::ZeroAllocStageThreeBarrier => {
            let completed_syncs = syncs.iter().filter(|&&index| index < switch_event).count();
            disk_log::fail_sync_after(completed_syncs, FailurePoint::Before);
        }
    }

    let error = engine
        .execute_fixed_header_commit(|phase1| {
            let eng = phase1.engine_mut()?;
            if allocating {
                let _ = eng.alloc_or_append_typed(&[0xAA; 128], AllocationClass::Metadata)?;
            }
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xBB; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    disk_log::clear_failures();
    let _recording = disk_log::finish();

    let Error::CommitInterrupted { source } = &error else {
        panic!("expected Error::CommitInterrupted, got {error:?}");
    };
    let Error::Io(io_error) = source.as_ref() else {
        panic!("expected Error::Io inside CommitInterrupted, got {source:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        CoreError::source(&error).unwrap().to_string(),
        source.to_string()
    );

    assert_session_uncertain_and_blocks_subsequent_operations(&mut engine, slot);
    drop(engine);
}

#[test]
fn a_commit_that_fails_before_publication_discards_its_creation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("discarded_creation.h5");
    build_fixture(&path, FixtureKind::NonPersistentNone, 128);
    let mut engine = open_unbuffered_engine(&path);
    let creation = engine
        .create_group(&ObjectPathBuf::parse("created").unwrap())
        .unwrap();

    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let error = engine.commit().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();

    let Error::Io(io_error) = &error else {
        panic!("expected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(engine.creation_state(creation), CreationState::Discarded);
}

#[test]
fn a_commit_interrupted_at_the_superblock_write_keeps_its_creation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interrupted_creation.h5");
    build_fixture(&path, FixtureKind::NonPersistentNone, 128);
    let control_path = dir.path().join("control.h5");
    std::fs::copy(&path, &control_path).unwrap();

    let mut control = open_unbuffered_engine(&control_path);
    let superblock = superblock_range(&control);
    control
        .create_group(&ObjectPathBuf::parse("created").unwrap())
        .unwrap();
    disk_log::start();
    control.commit().unwrap();
    let recording = disk_log::finish();
    let superblock_write = write_event_indices_overlapping(&recording, superblock)[0];
    let completed_writes = recording.events[..superblock_write]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();

    let mut engine = open_unbuffered_engine(&path);
    let creation = engine
        .create_group(&ObjectPathBuf::parse("created").unwrap())
        .unwrap();
    disk_log::start();
    disk_log::fail_write_after(completed_writes, 0);
    let error = engine.commit().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();

    let Error::CommitInterrupted { source } = &error else {
        panic!("expected Error::CommitInterrupted, got {error:?}");
    };
    let Error::Io(io_error) = source.as_ref() else {
        panic!("expected Error::Io inside CommitInterrupted, got {source:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(engine.creation_state(creation), CreationState::Committed);
}

fn open_unbuffered_engine(path: &Path) -> WriteEngine {
    open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    )
}

#[test]
fn phase_five_truncation_failure_marks_uncertain_and_returns_commit_interrupted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase5_truncate_fault.h5");
    build_fixture(&path, FixtureKind::NonPersistentFsmAggr, 128);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let tail_len = TRAILING_FREE_TRUNCATION_LIMIT.get();
    let tail_bytes = vec![0xEEu8; usize::try_from(tail_len).unwrap()];
    let appended_at = engine.append(&tail_bytes).unwrap();
    let trailing = FileRange::new(PhysicalAddress::new(appended_at), tail_len).unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.publication = PublicationState::Ready;
    let grown_eof = engine.context.superblock().eof_address().get();

    disk_log::start();
    disk_log::fail_resize_after(0, FailurePoint::Before);
    let error = engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0x55; 16])?],
                freed: vec![(trailing, FreeClass::Dead)],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    disk_log::clear_failures();
    let _recording = disk_log::finish();

    let Error::CommitInterrupted { source } = &error else {
        panic!("expected Error::CommitInterrupted on Phase 5 truncate failure, got {error:?}");
    };
    let Error::Io(io_error) = source.as_ref() else {
        panic!("expected Error::Io inside CommitInterrupted, got {source:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        CoreError::source(&error).unwrap().to_string(),
        source.to_string()
    );
    assert!(engine.context.superblock().eof_address().get() < grown_eof);

    assert_session_uncertain_and_blocks_subsequent_operations(&mut engine, slot);
    drop(engine);
}

#[test]
fn operation_buffered_stage_three_barrier_failure_discards_queued_writes_and_marks_uncertain() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("discard_queued_on_uncertain.h5");
    build_fixture(&path, FixtureKind::NonPersistentNone, 256);
    let slot = dataset_data_range(&path, "slot");

    let mut engine = open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Operation {
            page_size: 4_096,
            max_bytes: 65_536,
        }),
        MetadataCacheConfig::disabled(),
    );
    let before = engine.image.disk_bytes().unwrap();

    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let error = engine
        .execute_fixed_header_commit(|_| {
            Ok(FixedHeaderSwitches {
                object_and_link_switches: vec![LiveWrite::new(slot.start(), vec![0xAB; 16])?],
                ..FixedHeaderSwitches::default()
            })
        })
        .unwrap_err();
    disk_log::clear_failures();
    let _recording = disk_log::finish();

    let Error::CommitInterrupted { source } = &error else {
        panic!("expected Error::CommitInterrupted, got {error:?}");
    };
    let Error::Io(io_error) = source.as_ref() else {
        panic!("expected Error::Io inside CommitInterrupted, got {source:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_session_uncertain_and_blocks_subsequent_operations(&mut engine, slot);
    assert_eq!(engine.image.disk_bytes().unwrap(), before);
    drop(engine);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

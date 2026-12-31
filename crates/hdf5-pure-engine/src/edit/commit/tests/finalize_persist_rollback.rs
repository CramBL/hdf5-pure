use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings, MaxExtent};
use hdf5_pure_space::__private::{PageType, ReturnedExtents};
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent};

use super::fixed_header::support;
use crate::edit::commit::{PublicationPurpose, PublicationState};
use crate::edit::{AppendTarget, TailPlacement, WriteEngine};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{MetadataCacheConfig, Source as _};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{AppendBuilder, File, FileBuilder, LibVer, SyncPolicy};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PageFinalizeScenario {
    AppendedTail,
    ReusedTail,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PersistentStrategy {
    FsmAggr,
    Page,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrePublicationFault {
    OperationFlushWrite,
    PreSuperblockBarrier,
    WriteAfterGrowth,
}

#[rstest]
#[case::appended_write_after_growth(
    PageFinalizeScenario::AppendedTail,
    WriteBuffering::Unbuffered,
    PrePublicationFault::WriteAfterGrowth
)]
#[case::appended_pre_superblock_barrier_unbuffered(
    PageFinalizeScenario::AppendedTail,
    WriteBuffering::Unbuffered,
    PrePublicationFault::PreSuperblockBarrier
)]
#[case::appended_pre_superblock_barrier_operation_buffered(
    PageFinalizeScenario::AppendedTail,
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::PreSuperblockBarrier
)]
#[case::appended_operation_flush_write(
    PageFinalizeScenario::AppendedTail,
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::OperationFlushWrite
)]
#[case::reused_pre_superblock_barrier_operation_buffered(
    PageFinalizeScenario::ReusedTail,
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::PreSuperblockBarrier
)]
#[case::reused_operation_flush_write(
    PageFinalizeScenario::ReusedTail,
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::OperationFlushWrite
)]
fn persistent_page_finalize_persist_rolls_back_on_pre_publication_fault(
    #[case] scenario: PageFinalizeScenario,
    #[case] buffering: WriteBuffering,
    #[case] fault: PrePublicationFault,
) {
    let directory = tempfile::tempdir().unwrap();
    let probe_path = directory.path().join("probe.h5");
    let mut probe = prepare_persistent_page_engine(&probe_path, scenario, buffering);
    let superblock_span = support::superblock_range(&probe);
    let probe_len_before = probe.image.len();
    disk_log::start();
    probe.finalize_persist().unwrap();
    let baseline = disk_log::finish();
    if scenario == PageFinalizeScenario::AppendedTail {
        assert!(probe.image.len() > probe_len_before);
    } else {
        assert_eq!(probe.image.len(), probe_len_before);
    }
    probe.close_session(false).unwrap();
    drop(probe);
    let expected_persisted = File::open(&probe_path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();

    let path = directory.path().join("test.h5");
    let mut engine = prepare_persistent_page_engine(&path, scenario, buffering);
    let len_before = engine.image.len();
    let superblock_before = engine.context.superblock().clone();
    let free_before = engine.space.reusable_sections().collect::<Vec<_>>();
    let free_bytes_before = engine.space.reusable_bytes().unwrap();
    let tail_type_before = engine.space.paged_tail_type();
    let meta_pad_before = engine
        .space
        .pending_padding(PageType::Meta)
        .unwrap()
        .to_vec();
    let raw_pad_before = engine
        .space
        .pending_padding(PageType::Raw)
        .unwrap()
        .to_vec();
    let fsm_dirty_before = engine.fsm_dirty;

    let superblock_write_index =
        support::write_event_indices_overlapping(&baseline, superblock_span)[0];
    let writes_before_superblock = baseline.events[..superblock_write_index]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();

    disk_log::start();
    match fault {
        PrePublicationFault::WriteAfterGrowth => {
            assert!(writes_before_superblock >= 2);
            disk_log::fail_write_after(writes_before_superblock - 1, 0);
        }
        PrePublicationFault::PreSuperblockBarrier => {
            disk_log::fail_sync_after(0, FailurePoint::Before);
        }
        PrePublicationFault::OperationFlushWrite => {
            disk_log::fail_write_after(0, 0);
        }
    }
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        match fault {
            PrePublicationFault::PreSuperblockBarrier => "injected disk synchronization failure",
            PrePublicationFault::OperationFlushWrite | PrePublicationFault::WriteAfterGrowth => {
                "injected disk write failure"
            }
        }
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());

    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.image.disk_bytes().unwrap().len() as u64, len_before);
    assert_eq!(engine.context.superblock(), &superblock_before);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    assert_eq!(engine.space.reusable_bytes().unwrap(), free_bytes_before);
    assert_eq!(engine.space.paged_tail_type(), tail_type_before);
    assert_eq!(
        engine.space.pending_padding(PageType::Meta).unwrap(),
        meta_pad_before.as_slice()
    );
    assert_eq!(
        engine.space.pending_padding(PageType::Raw).unwrap(),
        raw_pad_before.as_slice()
    );
    assert_eq!(engine.fsm_dirty, fsm_dirty_before);

    assert_buffered_writes_empty(&mut engine);

    let on_disk = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
    assert_eq!(
        on_disk.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    drop(on_disk);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    reopened.storage_snapshot().assert_exact();
    drop(reopened);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    if scenario == PageFinalizeScenario::ReusedTail {
        assert_eq!(
            file.dataset("values").unwrap().read::<i32>().unwrap(),
            vec![0, 1, 2, 3]
        );
    }
    assert_eq!(
        file.persisted_free_sections().unwrap().unwrap(),
        expected_persisted
    );
}

#[rstest]
#[case::write_after_growth_unbuffered(
    WriteBuffering::Unbuffered,
    PrePublicationFault::WriteAfterGrowth
)]
#[case::pre_superblock_barrier_unbuffered(
    WriteBuffering::Unbuffered,
    PrePublicationFault::PreSuperblockBarrier
)]
#[case::pre_superblock_barrier_operation_buffered(
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::PreSuperblockBarrier
)]
#[case::operation_flush_write(
    WriteBuffering::Operation {
        page_size: 4_096,
        max_bytes: 65_536,
    },
    PrePublicationFault::OperationFlushWrite
)]
fn persistent_fsm_aggr_finalize_persist_rolls_back_after_file_growth_on_pre_publication_fault(
    #[case] buffering: WriteBuffering,
    #[case] fault: PrePublicationFault,
) {
    let directory = tempfile::tempdir().unwrap();
    let probe_path = directory.path().join("probe.h5");
    let mut probe = prepare_persistent_fsm_aggr_engine(&probe_path, buffering);
    let superblock_span = support::superblock_range(&probe);
    let probe_len_before = probe.image.len();
    disk_log::start();
    probe.finalize_persist().unwrap();
    let baseline = disk_log::finish();
    let superblock_write_index =
        support::write_event_indices_overlapping(&baseline, superblock_span)[0];
    let pre_superblock_max_end = baseline.events[..superblock_write_index]
        .iter()
        .filter_map(|event| {
            let IoEvent::Write {
                offset, requested, ..
            } = *event
            else {
                return None;
            };
            Some(offset + requested as u64)
        })
        .max()
        .unwrap_or(0);
    assert!(pre_superblock_max_end > probe_len_before);
    probe.close_session(false).unwrap();
    drop(probe);
    let expected_persisted = File::open(&probe_path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();

    let path = directory.path().join("test.h5");
    let mut engine = prepare_persistent_fsm_aggr_engine(&path, buffering);
    let len_before = engine.image.len();
    let superblock_before = engine.context.superblock().clone();
    let aggregation_before = engine.aggregation;
    let free_before = engine.space.reusable_sections().collect::<Vec<_>>();
    let free_bytes_before = engine.space.reusable_bytes().unwrap();
    let fsm_dirty_before = engine.fsm_dirty;

    let writes_before_superblock = baseline.events[..superblock_write_index]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();

    disk_log::start();
    match fault {
        PrePublicationFault::WriteAfterGrowth => {
            assert!(writes_before_superblock >= 2);
            disk_log::fail_write_after(writes_before_superblock - 1, 0);
        }
        PrePublicationFault::PreSuperblockBarrier => {
            disk_log::fail_sync_after(0, FailurePoint::Before);
        }
        PrePublicationFault::OperationFlushWrite => {
            disk_log::fail_write_after(0, 0);
        }
    }
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        match fault {
            PrePublicationFault::PreSuperblockBarrier => "injected disk synchronization failure",
            PrePublicationFault::OperationFlushWrite | PrePublicationFault::WriteAfterGrowth => {
                "injected disk write failure"
            }
        }
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());

    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.image.disk_bytes().unwrap().len() as u64, len_before);
    assert_eq!(engine.context.superblock(), &superblock_before);
    assert_eq!(engine.aggregation, aggregation_before);
    assert!(engine.aggregation.unwrap().publication_confirmed);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    assert_eq!(engine.space.reusable_bytes().unwrap(), free_bytes_before);
    assert_eq!(engine.fsm_dirty, fsm_dirty_before);

    assert_buffered_writes_empty(&mut engine);

    let on_disk = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
    assert_eq!(
        on_disk.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        on_disk.dataset("added").unwrap().read::<u8>().unwrap(),
        vec![0x55; 64]
    );
    drop(on_disk);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    reopened.storage_snapshot().assert_exact();
    drop(reopened);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        file.dataset("added").unwrap().read::<u8>().unwrap(),
        vec![0x55; 64]
    );
    assert_eq!(
        file.persisted_free_sections().unwrap().unwrap(),
        expected_persisted
    );
}

#[rstest]
#[case::persistent_page(PersistentStrategy::Page)]
#[case::persistent_fsm_aggr(PersistentStrategy::FsmAggr)]
fn finalize_persist_marks_session_uncertain_when_rollback_truncation_fails(
    #[case] strategy: PersistentStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rollback_truncate_failure.h5");
    let mut engine = match strategy {
        PersistentStrategy::Page => prepare_persistent_page_engine(
            &path,
            PageFinalizeScenario::AppendedTail,
            WriteBuffering::Unbuffered,
        ),
        PersistentStrategy::FsmAggr => {
            prepare_persistent_fsm_aggr_engine(&path, WriteBuffering::Unbuffered)
        }
    };
    let superblock_span = support::superblock_range(&engine);
    let len_before = engine.image.len();

    disk_log::start();
    disk_log::fail_sync_after(0, FailurePoint::Before);
    disk_log::fail_resize_after(0, FailurePoint::Before);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        "injected disk synchronization failure"
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());
    assert!(engine.image.len() > len_before);
    assert_eq!(engine.publication, PublicationState::Uncertain);
    if strategy == PersistentStrategy::FsmAggr {
        assert!(!engine.aggregation.unwrap().publication_confirmed);
    }

    let issued = engine.image.disk_bytes().unwrap();
    let err = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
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
    assert_eq!(engine.image.disk_bytes().unwrap(), issued);
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
}

#[rstest]
#[case::persistent_page(PersistentStrategy::Page)]
#[case::persistent_fsm_aggr(PersistentStrategy::FsmAggr)]
fn finalize_persist_preserves_uncertain_handling_after_superblock_write_failure(
    #[case] strategy: PersistentStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let probe_path = directory.path().join("probe.h5");
    let mut probe = match strategy {
        PersistentStrategy::Page => prepare_persistent_page_engine(
            &probe_path,
            PageFinalizeScenario::AppendedTail,
            WriteBuffering::Unbuffered,
        ),
        PersistentStrategy::FsmAggr => {
            prepare_persistent_fsm_aggr_engine(&probe_path, WriteBuffering::Unbuffered)
        }
    };
    let superblock_span = support::superblock_range(&probe);
    disk_log::start();
    probe.finalize_persist().unwrap();
    let baseline = disk_log::finish();
    drop(probe);

    let superblock_write_index =
        support::write_event_indices_overlapping(&baseline, superblock_span)[0];
    let writes_before_superblock = baseline.events[..superblock_write_index]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();

    let path = directory.path().join("test.h5");
    let mut engine = match strategy {
        PersistentStrategy::Page => prepare_persistent_page_engine(
            &path,
            PageFinalizeScenario::AppendedTail,
            WriteBuffering::Unbuffered,
        ),
        PersistentStrategy::FsmAggr => {
            prepare_persistent_fsm_aggr_engine(&path, WriteBuffering::Unbuffered)
        }
    };
    let len_before = engine.image.len();

    disk_log::start();
    disk_log::fail_write_after(writes_before_superblock, 0);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(io_error.to_string(), "injected disk write failure");
    assert!(engine.publication.attempted());
    assert!(engine.image.len() > len_before);
    let err = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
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
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
}

#[test]
fn persistent_page_session_buffered_finalize_persist_rollback_preserves_committed_writes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("session_buffered.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .with_threshold(1),
    );
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder
        .create_dataset("removable")
        .with_data::<u8>(&[0x22; 128]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::OnClose,
        None,
        MetadataCacheConfig::disabled(),
    );
    engine.set_page_buffer_size(1_024).unwrap();
    let mut created = DatasetBuilder::new("");
    created.with_data::<u8>(&[0x77; 128]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("buffered_commit").unwrap(), created)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("removable").unwrap())
        .unwrap();
    engine.commit().unwrap();
    assert!(engine.fsm_dirty);
    let len_before = engine.image.len();
    let superblock_before = engine.context.superblock().clone();
    let on_disk_before = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
    let missing = on_disk_before.dataset("buffered_commit").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path_missing)) = &missing else {
        panic!("expected PathNotFound, got {missing:?}");
    };
    assert_eq!(path_missing, "buffered_commit");
    drop(on_disk_before);

    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(io_error.to_string(), "injected disk write failure");
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.context.superblock(), &superblock_before);
    assert_eq!(engine.image.len(), len_before);
    assert!(engine.fsm_dirty);
    let buffered_view = File::from_bytes(
        engine
            .image
            .read_exact_at(0, usize::try_from(engine.image.len()).unwrap())
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        buffered_view.superblock().superblock_extension_address(),
        superblock_before.superblock_extension_address()
    );
    assert_eq!(
        buffered_view
            .dataset("buffered_commit")
            .unwrap()
            .read::<u8>()
            .unwrap(),
        vec![0x77; 128]
    );
    drop(buffered_view);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    reopened.storage_snapshot().assert_exact();
    drop(reopened);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        file.dataset("buffered_commit")
            .unwrap()
            .read::<u8>()
            .unwrap(),
        vec![0x77; 128]
    );
}

#[rstest]
#[case::appended_tail(PageFinalizeScenario::AppendedTail, true)]
#[case::reused_tail(PageFinalizeScenario::ReusedTail, false)]
fn commit_persisting_paged_preserves_session_space_on_pre_publication_fault(
    #[case] scenario: PageFinalizeScenario,
    #[case] grows_image: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("paged_no_pre_pub_mutation.h5");
    let mut engine = prepare_persistent_page_engine(&path, scenario, WriteBuffering::Unbuffered);
    let page_size = engine.space.page_size().unwrap().get();
    assert!(
        engine
            .end_of_allocation()
            .unwrap()
            .get()
            .is_multiple_of(page_size)
    );

    let len_before = engine.image.len();
    let superblock_span = support::superblock_range(&engine);
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let free_before = engine.space.reusable_sections().collect::<Vec<_>>();
    let free_bytes_before = engine.space.reusable_bytes().unwrap();
    let reused_before = engine.space.reused_allocations();
    let tail_type_before = engine.space.paged_tail_type();
    let meta_pad_before = engine
        .space
        .pending_padding(PageType::Meta)
        .unwrap()
        .to_vec();
    let raw_pad_before = engine
        .space
        .pending_padding(PageType::Raw)
        .unwrap()
        .to_vec();

    engine.publication = PublicationState::Ready;
    disk_log::start();
    disk_log::fail_sync_after(0, FailurePoint::Before);
    let error = engine
        .commit_persisting_paged(
            root,
            &ReturnedExtents::default(),
            TailPlacement::Anywhere,
            PublicationPurpose::Commit,
        )
        .unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        "injected disk synchronization failure"
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());
    assert_eq!(engine.image.len() > len_before, grows_image);
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    assert_eq!(engine.space.reusable_bytes().unwrap(), free_bytes_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    assert_eq!(engine.space.paged_tail_type(), tail_type_before);
    assert_eq!(
        engine.space.pending_padding(PageType::Meta).unwrap(),
        meta_pad_before.as_slice()
    );
    assert_eq!(
        engine.space.pending_padding(PageType::Raw).unwrap(),
        raw_pad_before.as_slice()
    );
}

#[rstest]
#[case::meta_tail(PageType::Meta)]
#[case::raw_tail(PageType::Raw)]
fn persistent_page_finalize_persist_rolls_back_partial_page_tail_padding(
    #[case] tail_type: PageType,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("unaligned_page_tail.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .with_threshold(1),
    );
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine.begin_page(tail_type).unwrap();
    engine.append(&[0x44; 64]).unwrap();
    let page_size = engine.space.page_size().unwrap().get();
    let len_before = engine.image.len();
    assert!(!len_before.is_multiple_of(page_size));
    let expected_padding_len = page_size - (len_before % page_size);
    let superblock_span = support::superblock_range(&engine);
    let free_before = engine.space.reusable_sections().collect::<Vec<_>>();
    let free_bytes_before = engine.space.reusable_bytes().unwrap();
    let reused_before = engine.space.reused_allocations();
    let tail_type_before = engine.space.paged_tail_type();
    let meta_pad_before = engine
        .space
        .pending_padding(PageType::Meta)
        .unwrap()
        .to_vec();
    let raw_pad_before = engine
        .space
        .pending_padding(PageType::Raw)
        .unwrap()
        .to_vec();
    let fsm_dirty_before = engine.fsm_dirty;

    disk_log::start();
    disk_log::fail_sync_after(0, FailurePoint::Before);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        "injected disk synchronization failure"
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.image.disk_bytes().unwrap().len() as u64, len_before);
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        free_before
    );
    assert_eq!(engine.space.reusable_bytes().unwrap(), free_bytes_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    assert_eq!(engine.space.paged_tail_type(), tail_type_before);
    assert_eq!(
        engine.space.pending_padding(PageType::Meta).unwrap(),
        meta_pad_before.as_slice()
    );
    assert_eq!(
        engine.space.pending_padding(PageType::Raw).unwrap(),
        raw_pad_before.as_slice()
    );
    assert_eq!(engine.fsm_dirty, fsm_dirty_before);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    let persisted = file.persisted_free_sections().unwrap().unwrap();
    assert!(
        persisted.sections().any(|section| {
            section.address().get() == len_before && section.length().get() == expected_padding_len
        }),
        "expected persisted padding ({len_before}, {expected_padding_len}) in {persisted:?}"
    );
}

#[rstest]
#[case::persistent_page(PersistentStrategy::Page)]
#[case::persistent_fsm_aggr(PersistentStrategy::FsmAggr)]
fn finalize_persist_rollback_preserves_committed_and_vlen_overwrite_heaps(
    #[case] strategy: PersistentStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("vlen_heaps_rollback.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(match strategy {
        PersistentStrategy::Page => FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .with_threshold(1),
        PersistentStrategy::FsmAggr => FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    });
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder
        .create_dataset("removable")
        .with_data::<u8>(&[0x22; 128]);
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["old", "values"]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut strings = DatasetBuilder::new("");
    strings.with_vlen_strings(&["replacement", "strings"]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("strings").unwrap(), strings)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("removable").unwrap())
        .unwrap();
    engine.commit().unwrap();
    assert!(engine.committed);
    assert!(!engine.vl_overwrite_heaps.is_empty());

    let committed_before = engine.committed;
    let vl_heaps_before = engine.vl_overwrite_heaps.clone();
    let superblock_span = support::superblock_range(&engine);

    disk_log::start();
    disk_log::fail_sync_after(0, FailurePoint::Before);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        "injected disk synchronization failure"
    );
    assert!(support::write_event_indices_overlapping(&recording, superblock_span).is_empty());
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.committed, committed_before);
    assert_eq!(engine.vl_overwrite_heaps, vl_heaps_before);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        file.dataset("strings").unwrap().read_string().unwrap(),
        vec!["replacement", "strings"]
    );
}

#[test]
fn persistent_page_reused_tail_rollback_skips_truncation_without_growth() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("reused_no_truncate.h5");
    let mut engine = prepare_persistent_page_engine(
        &path,
        PageFinalizeScenario::ReusedTail,
        WriteBuffering::Operation {
            page_size: 4_096,
            max_bytes: 65_536,
        },
    );
    let len_before = engine.image.len();

    disk_log::start();
    disk_log::fail_sync_after(0, FailurePoint::Before);
    disk_log::fail_resize_after(0, FailurePoint::Before);
    let error = engine.finalize_persist().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();

    let Error::Io(io_error) = error else {
        panic!("expected injected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), ErrorKind::Other);
    assert_eq!(
        io_error.to_string(),
        "injected disk synchronization failure"
    );
    assert!(
        recording
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Resize { .. })),
        "expected no resize during non-growing rollback, got {:?}",
        recording.events
    );
    assert_eq!(engine.publication, PublicationState::Ready);
    assert_eq!(engine.image.len(), len_before);

    engine.finalize_persist().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        vec![0, 1, 2, 3]
    );
}

fn prepare_persistent_page_engine(
    path: &Path,
    scenario: PageFinalizeScenario,
    buffering: WriteBuffering,
) -> WriteEngine {
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .with_threshold(1),
    );
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    match scenario {
        PageFinalizeScenario::AppendedTail => {
            builder
                .create_dataset("removable")
                .with_data::<u8>(&[0x22; 128]);
            builder.write(path).unwrap();
            let mut engine = support::open_engine(
                path,
                SyncPolicy::Always,
                Some(buffering),
                MetadataCacheConfig::disabled(),
            );
            engine
                .delete(&ObjectPathBuf::parse("removable").unwrap())
                .unwrap();
            engine.commit().unwrap();
            assert!(engine.fsm_dirty);
            engine
        }
        PageFinalizeScenario::ReusedTail => {
            builder
                .create_dataset("values")
                .with_data::<i32>(&[0, 1, 2])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[512]);
            builder
                .create_dataset("spare")
                .with_data::<u8>(&vec![0x33; 16_384]);
            builder.create_dataset("ceiling").with_data::<i32>(&[99]);
            builder.write(path).unwrap();
            let mut engine = support::open_engine(
                path,
                SyncPolicy::Always,
                Some(buffering),
                MetadataCacheConfig::disabled(),
            );
            engine
                .delete(&ObjectPathBuf::parse("spare").unwrap())
                .unwrap();
            engine.commit().unwrap();
            engine.finalize_persist().unwrap();
            let mut append = AppendBuilder::new();
            append.append::<i32>(&[3]);
            engine
                .append_inplace_gathered(
                    AppendTarget::Path(&ObjectPathBuf::parse("values").unwrap()),
                    &append,
                )
                .unwrap();
            assert!(engine.fsm_dirty);
            engine
        }
    }
}

fn prepare_persistent_fsm_aggr_engine(path: &Path, buffering: WriteBuffering) -> WriteEngine {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.write(path).unwrap();

    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(buffering),
        MetadataCacheConfig::disabled(),
    );
    let mut keep = DatasetBuilder::new("");
    keep.with_data::<u8>(&[0x11; 256]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("keep").unwrap(), keep)
        .unwrap();
    let mut added = DatasetBuilder::new("");
    added.with_data::<u8>(&[0x55; 64]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("added").unwrap(), added)
        .unwrap();
    engine.commit().unwrap();
    assert!(engine.aggregation.is_some());
    assert!(engine.aggregation.unwrap().unused_bytes().unwrap().get() > 0);
    engine
}

fn assert_buffered_writes_empty(engine: &mut WriteEngine) {
    disk_log::start();
    engine.image.flush().unwrap();
    let recording = disk_log::finish();
    assert!(
        recording
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. })),
        "expected no buffered writes after rollback, got {:?}",
        recording.events
    );
}

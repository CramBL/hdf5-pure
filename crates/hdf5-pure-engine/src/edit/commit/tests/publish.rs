use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings};
use hdf5_pure_space::__private::FreeList;
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent};

use super::fixed_header::support;
use crate::edit::WriteEngine;
use crate::edit::commit::PublicationState;
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::MetadataCacheConfig;
use crate::{File, FileBuilder, LibVer, SyncPolicy};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PostPublicationTruncateFault {
    AfterTruncate,
    BeforeTruncate,
    PostTruncateBarrier,
}

#[rstest]
#[case::before_truncate(PostPublicationTruncateFault::BeforeTruncate)]
#[case::after_truncate(PostPublicationTruncateFault::AfterTruncate)]
#[case::post_truncate_barrier(PostPublicationTruncateFault::PostTruncateBarrier)]
fn persistent_page_adopts_published_state_before_truncation_fault(
    #[case] fault: PostPublicationTruncateFault,
) {
    let directory = tempfile::tempdir().unwrap();
    let probe_path = directory.path().join("probe.h5");
    let mut probe = prepare_shrinking_persistent_page_engine(&probe_path);
    let superblock_span = support::superblock_range(&probe);
    let probe_len_before = probe.image.len();
    let probe_superblock_before = probe.context.superblock().clone();
    let probe_free_before = probe.reusable_free_sections().unwrap();
    let probe_stats_before = probe.reusable_space_stats().unwrap();
    let probe_old_blocks_before = probe.persist.as_ref().unwrap().old_blocks.clone();
    assert_eq!(probe.fsm_len, probe_len_before);

    disk_log::start();
    probe.finalize_persist().unwrap();
    let baseline = disk_log::finish();

    assert!(probe.image.len() < probe_len_before);
    let expected_eof = probe.image.len();
    let expected_superblock = probe.context.superblock().clone();
    let expected_free = probe.reusable_free_sections().unwrap();
    let mut expected_old_blocks = probe.persist.as_ref().unwrap().old_blocks.clone();
    assert_eq!(expected_superblock.eof_address().get(), expected_eof);
    assert_eq!(probe.fsm_len, expected_eof);
    assert!(!probe.fsm_dirty);
    assert!(probe.extension_chunks.is_empty());
    assert_ne!(
        expected_superblock.eof_address(),
        probe_superblock_before.eof_address()
    );
    assert_ne!(
        expected_superblock.superblock_extension_address(),
        probe_superblock_before.superblock_extension_address()
    );
    assert_ne!(expected_free, probe_free_before);
    assert_ne!(
        expected_free.free_bytes(),
        probe_stats_before.reusable_free_bytes()
    );
    assert_ne!(expected_old_blocks, probe_old_blocks_before);

    let shrink_index = baseline
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Resize { length, .. } if *length == expected_eof
            )
        })
        .unwrap();
    let superblock_writes_before_shrink =
        support::write_event_indices_overlapping(&baseline, superblock_span)
            .into_iter()
            .filter(|&index| index < shrink_index)
            .count();
    assert!(superblock_writes_before_shrink >= 1);
    let resizes_before_shrink = baseline.events[..shrink_index]
        .iter()
        .filter(|event| matches!(event, IoEvent::Resize { .. }))
        .count();
    let syncs_before_post_truncate_barrier = baseline.events[..shrink_index]
        .iter()
        .filter(|event| matches!(event, IoEvent::Synchronize { .. }))
        .count();

    probe.close_session(false).unwrap();
    drop(probe);
    let probe_file = File::open(&probe_path).unwrap();
    let expected_disk_superblock = probe_file.superblock().clone();
    let expected_persisted = probe_file.persisted_free_sections().unwrap().unwrap();
    drop(probe_file);
    let mut persisted_spans = expected_persisted
        .sections()
        .map(|section| (section.address().get(), section.length().get()))
        .collect::<Vec<_>>();
    persisted_spans.sort_unstable();
    let reusable_spans = expected_free
        .sections()
        .iter()
        .map(|section| (section.address().get(), section.length().get()))
        .collect::<Vec<_>>();
    assert_eq!(reusable_spans, persisted_spans);

    let path = directory.path().join("test.h5");
    let mut engine = prepare_shrinking_persistent_page_engine(&path);
    let len_before = engine.image.len();
    let superblock_before = engine.context.superblock().clone();
    let free_before = engine.reusable_free_sections().unwrap();
    let old_blocks_before = engine.persist.as_ref().unwrap().old_blocks.clone();
    assert_eq!(len_before, probe_len_before);
    assert_eq!(engine.fsm_len, len_before);
    assert_eq!(superblock_before, probe_superblock_before);
    assert_eq!(free_before, probe_free_before);
    assert_eq!(old_blocks_before, probe_old_blocks_before);

    disk_log::start();
    match fault {
        PostPublicationTruncateFault::BeforeTruncate => {
            disk_log::fail_resize_after(resizes_before_shrink, FailurePoint::Before);
        }
        PostPublicationTruncateFault::AfterTruncate => {
            disk_log::fail_resize_after(resizes_before_shrink, FailurePoint::After);
        }
        PostPublicationTruncateFault::PostTruncateBarrier => {
            disk_log::fail_sync_after(syncs_before_post_truncate_barrier, FailurePoint::Before);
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
            PostPublicationTruncateFault::BeforeTruncate
            | PostPublicationTruncateFault::AfterTruncate => "injected disk resize failure",
            PostPublicationTruncateFault::PostTruncateBarrier => {
                "injected disk synchronization failure"
            }
        }
    );
    assert_eq!(
        support::write_event_indices_overlapping(&recording, superblock_span).len(),
        superblock_writes_before_shrink
    );

    assert_eq!(engine.publication, PublicationState::Published);
    assert_eq!(engine.context.superblock(), &expected_superblock);
    assert!(!engine.fsm_dirty);
    assert!(engine.extension_chunks.is_empty());
    assert_eq!(
        engine.persist.as_ref().unwrap().old_blocks,
        expected_old_blocks
    );
    assert_eq!(engine.fsm_len, expected_eof);
    assert_eq!(engine.reusable_free_sections().unwrap(), expected_free);

    let stats = engine.reusable_space_stats().unwrap();
    assert_eq!(stats.reusable_free_bytes(), expected_free.free_bytes());
    let disk_len = u64::try_from(engine.image.disk_bytes().unwrap().len()).unwrap();
    match fault {
        PostPublicationTruncateFault::BeforeTruncate => {
            assert_eq!(engine.image.len(), len_before);
            assert_eq!(disk_len, len_before);
            assert!(engine.fsm_len < engine.image.len());
            assert_eq!(stats.logical_size(), len_before);
            let snapshot = engine.storage_snapshot();
            assert!(snapshot.unclassified_space.is_empty());
            assert_eq!(snapshot.logical_size, expected_eof);
            assert_eq!(snapshot.physical_size, len_before);
            assert_eq!(
                snapshot.trailing_slack_space,
                vec![(expected_eof, len_before - expected_eof)]
            );
        }
        PostPublicationTruncateFault::AfterTruncate => {
            assert_eq!(engine.image.len(), len_before);
            assert_eq!(disk_len, expected_eof);
            assert!(engine.fsm_len < engine.image.len());
            assert_eq!(stats.logical_size(), len_before);
        }
        PostPublicationTruncateFault::PostTruncateBarrier => {
            assert_eq!(engine.image.len(), expected_eof);
            assert_eq!(disk_len, expected_eof);
            assert_eq!(engine.fsm_len, engine.image.len());
            assert_eq!(stats.logical_size(), expected_eof);
            engine.storage_snapshot().assert_exact();
        }
    }

    let issued = engine.image.disk_bytes().unwrap();
    disk_log::start();
    let err = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
    let err = engine.close_session(false).unwrap_err();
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
    assert!(disk_log::finish().events.is_empty());

    let file = File::open(&path).unwrap();
    assert_eq!(file.superblock(), &expected_disk_superblock);
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        file.dataset("anchor").unwrap().read::<u8>().unwrap(),
        vec![0x33; 256]
    );
    let missing = file.dataset("tail").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path_missing)) = &missing else {
        panic!("expected PathNotFound for deleted tail, got {missing:?}");
    };
    assert_eq!(path_missing, "tail");
    assert_eq!(
        file.persisted_free_sections().unwrap().unwrap(),
        expected_persisted
    );
    drop(file);

    let mut reopened = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    assert_eq!(reopened.reusable_free_sections().unwrap(), expected_free);
    let mut reopened_old_blocks = reopened.persist.as_ref().unwrap().old_blocks.clone();
    reopened_old_blocks.sort_unstable();
    expected_old_blocks.sort_unstable();
    assert_eq!(
        FreeList::from_sorted(reopened_old_blocks)
            .unwrap()
            .extents(),
        FreeList::from_sorted(expected_old_blocks)
            .unwrap()
            .extents()
    );
    if fault != PostPublicationTruncateFault::BeforeTruncate {
        reopened.storage_snapshot().assert_exact();
    }
    reopened.close_session(false).unwrap();
    drop(reopened);

    let closed = File::open(&path).unwrap();
    assert_eq!(
        closed.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
    assert_eq!(
        closed.dataset("anchor").unwrap().read::<u8>().unwrap(),
        vec![0x33; 256]
    );
    assert_eq!(
        closed.persisted_free_sections().unwrap().unwrap(),
        expected_persisted
    );
}

fn prepare_shrinking_persistent_page_engine(path: &Path) -> WriteEngine {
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
        .create_dataset("spare")
        .with_data::<u8>(&[0x22; 4_096]);
    builder
        .create_dataset("anchor")
        .with_data::<u8>(&[0x33; 256]);
    builder
        .create_dataset("tail")
        .with_data::<u8>(&[0x44; 16_384]);
    builder.write(path).unwrap();

    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine.delete(&ObjectPathBuf::parse("spare")).unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();

    engine.delete(&ObjectPathBuf::parse("tail")).unwrap();
    engine.commit().unwrap();
    assert!(engine.fsm_dirty);
    engine
}

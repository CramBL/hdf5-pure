use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::{
    FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_space::__private::{
    AllocationClass, Extent, FreeClass, FreeList, ManagerKind, ReturnedExtents, SessionSpace,
};
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent};

use super::fixed_header::support;
use crate::edit::commit::PublicationState;
use crate::edit::{TailPlacement, WriteEngine};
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

#[rstest]
#[case::exact_threshold(8)]
#[case::above_threshold(10)]
fn shrink_to_trailing_free_run_relocates_flat_tail_at_and_above_threshold(
    #[case] available_tails: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_shrink_threshold.h5");
    let (mut engine, tail, reuse_start) = prepare_persistent_flat_tail_engine(&path);
    let tail_len = tail.len().get();
    let free_below = (available_tails - 1) * tail_len;
    let run_start = RelativeAddress::new(tail.start().get() - free_below);
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(reuse_start, ByteLength::new(512)).unwrap(),
    );
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(run_start, ByteLength::new(free_below)).unwrap(),
    );
    engine.space.finish_seed().unwrap();

    let len_before = engine.image.len();
    let ext_before = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();

    engine.shrink_to_the_trailing_free_run(root).unwrap();

    assert!(engine.image.len() < len_before);
    let ext_after = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    assert!(ext_after < ext_before);
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
}

#[rstest]
#[case::seven_tails(7, 0)]
#[case::one_byte_below_threshold(8, 1)]
fn shrink_to_trailing_free_run_skips_flat_tail_below_threshold(
    #[case] available_tails: u64,
    #[case] shortfall: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_shrink_below_threshold.h5");
    let (mut engine, tail, reuse_start) = prepare_persistent_flat_tail_engine(&path);
    let tail_len = tail.len().get();
    let free_below = (available_tails - 1) * tail_len - shortfall;
    let run_start = RelativeAddress::new(tail.start().get() - free_below);
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(reuse_start, ByteLength::new(512)).unwrap(),
    );
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(run_start, ByteLength::new(free_below)).unwrap(),
    );
    engine.space.finish_seed().unwrap();

    let len_before = engine.image.len();
    let ext_before = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();

    disk_log::start();
    engine.shrink_to_the_trailing_free_run(root).unwrap();
    let recording = disk_log::finish();

    assert!(recording.events.is_empty(), "{:?}", recording.events);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(
        engine
            .context
            .superblock()
            .superblock_extension_address()
            .unwrap(),
        ext_before
    );
}

#[test]
fn shrink_to_trailing_free_run_relocates_flat_tail_with_trailing_free_run_above_it() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_shrink_above_tail.h5");
    let (mut engine, tail, reuse_start) = prepare_persistent_flat_tail_engine(&path);
    let above_len = 8 * tail.len().get();
    engine
        .append(&vec![0u8; usize::try_from(above_len).unwrap()])
        .unwrap();
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(reuse_start, ByteLength::new(512)).unwrap(),
    );
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(tail.end(), ByteLength::new(above_len)).unwrap(),
    );
    engine.space.finish_seed().unwrap();

    let len_before = engine.image.len();
    let ext_before = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();

    engine.shrink_to_the_trailing_free_run(root).unwrap();

    assert!(engine.image.len() < len_before);
    assert!(
        engine
            .context
            .superblock()
            .superblock_extension_address()
            .unwrap()
            < ext_before
    );
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
}

#[test]
fn shrink_to_trailing_free_run_skips_flat_tail_with_live_data_above_it() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_shrink_live_above.h5");
    let (mut engine, tail, reuse_start) = prepare_persistent_flat_tail_engine(&path);
    let above_len = 8 * tail.len().get();
    engine
        .append(&vec![0u8; usize::try_from(above_len).unwrap()])
        .unwrap();
    engine.space.seed_persisted(
        Some(ManagerKind::Flat),
        Extent::new(reuse_start, ByteLength::new(512)).unwrap(),
    );
    engine.space.finish_seed().unwrap();

    let len_before = engine.image.len();
    let ext_before = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();

    disk_log::start();
    engine.shrink_to_the_trailing_free_run(root).unwrap();
    let recording = disk_log::finish();

    assert!(recording.events.is_empty(), "{:?}", recording.events);
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(
        engine
            .context
            .superblock()
            .superblock_extension_address()
            .unwrap(),
        ext_before
    );
}

#[test]
fn shrink_to_trailing_free_run_relocates_paged_tail_at_end_of_allocation() {
    let directory = tempfile::tempdir().unwrap();
    let probe_path = directory.path().join("paged_probe.h5");
    let build_paged = |file_path: &Path, page_size: u64| {
        let mut builder = FileBuilder::new();
        builder.with_libver_bounds(LibVer::V110, LibVer::V114);
        builder.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::try_from(page_size).unwrap())
                .with_threshold(1),
        );
        builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
        builder.write(file_path).unwrap();
    };

    let seed_raw_sections = |space: &mut SessionSpace, base: u64| {
        let mut cursor = base;
        for size in 1..=16u64 {
            space.seed_persisted(
                Some(ManagerKind::PagedSmallRaw),
                Extent::new(RelativeAddress::new(cursor), ByteLength::new(size)).unwrap(),
            );
            cursor += size + 1;
        }
        space.finish_seed().unwrap();
    };

    build_paged(&probe_path, 4_096);
    let mut probe = support::open_engine(
        &probe_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let probe_root = probe
        .context
        .address_map()
        .to_physical(probe.context.superblock().root_group_address())
        .unwrap();
    probe.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    seed_raw_sections(&mut probe.space, 4_096);
    probe
        .commit_persisting(
            probe_root,
            &ReturnedExtents::default(),
            TailPlacement::Anywhere,
        )
        .unwrap();
    let probe_blocks = &probe.persist.as_ref().unwrap().old_blocks;
    let exact_page_size = probe_blocks
        .iter()
        .map(|extent| extent.end())
        .max()
        .unwrap()
        .checked_distance_from(
            probe_blocks
                .iter()
                .map(|extent| extent.start())
                .min()
                .unwrap(),
        )
        .unwrap();
    assert!(exact_page_size >= 512);
    drop(probe);

    let path = directory.path().join("paged_shrink_at_eoa.h5");
    build_paged(&path, exact_page_size);
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let page_size = FileSpacePageSize::try_from(exact_page_size).unwrap();
    let free_start = engine.end_of_allocation().unwrap();
    assert!(free_start.get().is_multiple_of(exact_page_size));
    let free_len = 16 * exact_page_size;
    engine
        .append(&vec![0u8; usize::try_from(free_len).unwrap()])
        .unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    engine.space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page_size);
    seed_raw_sections(&mut engine.space, exact_page_size);
    engine
        .commit_persisting(root, &ReturnedExtents::default(), TailPlacement::Anywhere)
        .unwrap();

    let old_blocks = &engine.persist.as_ref().unwrap().old_blocks;
    let tail_start = old_blocks
        .iter()
        .map(|extent| extent.start())
        .min()
        .unwrap();
    let tail_end = old_blocks.iter().map(|extent| extent.end()).max().unwrap();
    assert_eq!(tail_end, engine.end_of_allocation().unwrap());
    assert_eq!(free_start.get() + free_len, tail_start.get());

    engine.space.seed_persisted(
        Some(ManagerKind::PagedLargeGeneric),
        Extent::new(free_start, ByteLength::new(free_len)).unwrap(),
    );
    engine.space.finish_seed().unwrap();

    let len_before = engine.image.len();
    engine.shrink_to_the_trailing_free_run(root).unwrap();

    assert!(engine.image.len() < len_before);
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![0x11; 256]
    );
}

#[test]
fn release_freed_skips_disabled_aggr_strategy() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("aggr_release_freed.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    assert!(engine.fresh_page_boundary.is_none());
    assert!(!engine.space.is_enabled());
    assert!(!engine.space.is_paged());
    let aggregation_before = engine.aggregation.unwrap();
    engine.append(&[0u8; 64]).unwrap();
    assert!(engine.end_of_allocation().unwrap() > aggregation_before.eoa());

    let cut = engine.release_freed(ReturnedExtents::default()).unwrap();
    assert_eq!(cut, None);
    assert_eq!(engine.aggregation, Some(aggregation_before));
}

#[test]
fn release_freed_returns_none_when_tail_cut_equals_image_length() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("release_freed_equal_len.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(1_024));
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let eoa = engine.end_of_allocation().unwrap();
    let unwritten = engine.reserve(16, AllocationClass::Metadata).unwrap();
    let unwritten_stored = engine
        .context
        .address_map()
        .to_stored(PhysicalAddress::new(unwritten.address()))
        .unwrap();
    assert_eq!(unwritten_stored, eoa);
    assert_eq!(engine.end_of_allocation().unwrap(), eoa);
    assert!(engine.effective_eoa().unwrap() > eoa);

    let freed = ReturnedExtents::from_sorted(vec![(
        Extent::new(unwritten_stored, ByteLength::new(16)).unwrap(),
        FreeClass::Dead,
    )])
    .unwrap();
    let cut = engine.release_freed(freed).unwrap();
    assert_eq!(cut, None);
    assert_eq!(engine.effective_eoa().unwrap(), eoa);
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
        .with_data::<u8>(&vec![0x44; 16_384]);
    builder.write(path).unwrap();

    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .delete(&ObjectPathBuf::parse("spare").unwrap())
        .unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();

    engine
        .delete(&ObjectPathBuf::parse("tail").unwrap())
        .unwrap();
    engine.commit().unwrap();
    assert!(engine.fsm_dirty);
    engine
}

fn prepare_persistent_flat_tail_engine(path: &Path) -> (WriteEngine, Extent, RelativeAddress) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.create_dataset("keep").with_data::<u8>(&[0x11; 256]);
    builder.write(path).unwrap();

    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let tiny_base = engine.end_of_allocation().unwrap();
    engine.append(&[0u8; 256]).unwrap();
    let reuse_start = engine.end_of_allocation().unwrap();
    engine.append(&vec![0u8; 512]).unwrap();
    engine.append(&[0u8; 64]).unwrap();
    engine.append(&vec![0u8; 8_192]).unwrap();
    engine.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let mut cursor = tiny_base.get();
    for size in 16..=20u64 {
        engine.space.seed_persisted(
            Some(ManagerKind::Flat),
            Extent::new(RelativeAddress::new(cursor), ByteLength::new(size)).unwrap(),
        );
        cursor += size + 1;
    }
    engine.space.finish_seed().unwrap();
    let root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    engine
        .commit_persisting(root, &ReturnedExtents::default(), TailPlacement::Anywhere)
        .unwrap();

    let old_blocks = &engine.persist.as_ref().unwrap().old_blocks;
    let tail_start = old_blocks
        .iter()
        .map(|extent| extent.start())
        .min()
        .unwrap();
    let tail_end = old_blocks.iter().map(|extent| extent.end()).max().unwrap();
    assert_eq!(tail_end, engine.end_of_allocation().unwrap());
    let tail = Extent::between(tail_start, tail_end).unwrap();
    engine.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    (engine, tail, reuse_start)
}

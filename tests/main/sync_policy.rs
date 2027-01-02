//! Integration checks for [`SyncPolicy`].
//!
//! Library tests verify barrier counts and crash-replay invariants. These tests
//! verify through the public API that [`SyncPolicy::OnClose`] produces the same
//! file as [`SyncPolicy::Always`] and honors the same `sync`, `close`, and
//! default-policy contracts.

use std::path::Path;

use hdf5_pure::{
    AttrValue, Error, File, FileAccessProperties, FileBuilder, FileSpaceStrategy, MaxExtent,
    ReusableSpaceStats, SyncPolicy,
};
use rstest::rstest;
use test_util_hdf5::assertion;
use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::file_space;

/// A file with one unlimited chunked dataset, so a session can reach it by both
/// an immediate append and a staged commit.
fn fixture(path: &Path) {
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).pure_create(path);
}

#[rstest]
#[case::default(None)]
#[case::persisted_fsm_aggr(Some(FileSpaceStrategy::FsmAggr))]
#[case::persisted_page(Some(FileSpaceStrategy::Page))]
fn on_close_writes_the_same_file_as_always(#[case] strategy: Option<FileSpaceStrategy>) {
    let dir = tempfile::tempdir().unwrap();
    let always_path = dir.path().join("always.h5");
    let on_close_path = dir.path().join("on_close.h5");

    let always = run_parity_workload(&always_path, strategy, SyncPolicy::Always);
    let on_close = run_parity_workload(&on_close_path, strategy, SyncPolicy::OnClose);

    assert_eq!(always.checkpoints, on_close.checkpoints);
    assert!(
        always.checkpoints[1].1.reusable_free_bytes() > 0,
        "deleting doomed dataset must leave reusable free space before sync"
    );
    assert_eq!(always.bytes.len(), on_close.bytes.len());
    assert_eq!(always.bytes, on_close.bytes);

    for path in [&always_path, &on_close_path] {
        file_space::assert_eof_matches_physical_size(path);
        let file = File::open(path).unwrap();
        assert_eq!(file.file_size(), always.bytes.len() as u64);
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            (0..12).collect::<Vec<_>>()
        );
        assert_eq!(
            file.dataset("g/inner").unwrap().read::<f64>().unwrap(),
            vec![2.5; 4]
        );
        assert_eq!(
            file.dataset("keep").unwrap().read::<i32>().unwrap(),
            vec![2; 64]
        );
        assert_eq!(
            file.dataset("reused").unwrap().read::<i32>().unwrap(),
            vec![9; 128]
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["tag"].as_i64(),
            Some(7)
        );
        assertion::path_not_found(file.dataset("doomed").unwrap_err(), "doomed");
        file.close().unwrap();
    }
}

#[rstest]
fn delete_releases_reusable_space_before_sync_for_dataset_and_subtree(
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reclaim_before_sync.h5");

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(1)
    }));
    builder
        .create_dataset("keep_low")
        .with_data::<i32>(&[1; 64]);
    builder
        .create_dataset("single")
        .with_data::<i32>(&vec![2; 2048]);
    let subtree = builder.create_group("subtree");
    subtree.create_dataset("a").with_data::<i32>(&[3; 1024]);
    subtree.create_dataset("b").with_data::<i32>(&[4; 1024]);
    subtree.create_dataset("c").with_data::<i32>(&[5; 1024]);
    builder
        .create_dataset("keep_high")
        .with_data::<i32>(&[6; 64]);
    builder.write(&path).unwrap();

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let free_before = file.reusable_space_stats().unwrap().reusable_free_bytes();

    file.root().delete("single").unwrap();
    file.commit().unwrap();
    let free_after_single = file.reusable_space_stats().unwrap().reusable_free_bytes();
    assert!(
        free_after_single >= free_before + 2048 * 4,
        "expected deleting single dataset to increase reusable free bytes from {free_before}, got {free_after_single}"
    );

    file.root().delete("subtree").unwrap();
    file.commit().unwrap();
    let free_after_subtree = file.reusable_space_stats().unwrap().reusable_free_bytes();
    assert!(
        free_after_subtree >= free_after_single + 3 * 1024 * 4,
        "expected deleting subtree to increase reusable free bytes from {free_after_single}, got {free_after_subtree}"
    );

    let size_before_reuse = file.file_size();
    file.root()
        .create_dataset("replacement", |dataset| {
            dataset.with_data::<i32>(&vec![7; 2048]);
        })
        .unwrap();
    file.commit().unwrap();
    assert!(
        file.file_size() <= size_before_reuse,
        "expected replacement write to reuse freed space without growing EOF ({} > {size_before_reuse})",
        file.file_size()
    );
    assert!(file.reusable_space_stats().unwrap().reusable_free_bytes() < free_after_subtree);
    file.close().unwrap();

    file_space::assert_eof_matches_physical_size(&path);
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("keep_low").unwrap().read::<i32>().unwrap(),
        vec![1; 64]
    );
    assert_eq!(
        reopened
            .dataset("keep_high")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![6; 64]
    );
    assert_eq!(
        reopened
            .dataset("replacement")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![7; 2048]
    );
    assertion::path_not_found(reopened.dataset("single").unwrap_err(), "single");
    assertion::path_not_found(reopened.group("subtree").unwrap_err(), "subtree");
    reopened.close().unwrap();
}

#[rstest]
fn repeated_delete_and_create_cycles_keep_file_size_bounded_without_sync(
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    const CYCLES: usize = 12;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bounded_cycles.h5");

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(1)
    }));
    builder.create_dataset("anchor").with_data::<i32>(&[1; 64]);
    builder.write(&path).unwrap();

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let mut sizes = Vec::with_capacity(CYCLES);
    for cycle in 0..CYCLES {
        let group_name = format!("cycle_{cycle}");
        file.root()
            .create_group_with(&group_name, |group| {
                for index in 0..3 {
                    group.create_dataset(&format!("part_{index}"), |dataset| {
                        dataset.with_data::<i32>(&[cycle as i32; 1024]);
                    });
                }
            })
            .unwrap();
        file.commit().unwrap();
        if cycle == 0 {
            file.root()
                .create_dataset("ceiling", |dataset| {
                    dataset.with_data::<i32>(&[9; 64]);
                })
                .unwrap();
            file.commit().unwrap();
        }
        sizes.push(file.file_size());
        let free_before_delete = file.reusable_space_stats().unwrap().reusable_free_bytes();
        file.root().delete(&group_name).unwrap();
        file.commit().unwrap();
        let free_after_delete = file.reusable_space_stats().unwrap().reusable_free_bytes();
        assert!(
            free_after_delete > free_before_delete,
            "cycle {cycle} did not increase reusable free bytes ({free_before_delete} -> {free_after_delete})"
        );
    }
    file.close().unwrap();

    let third = CYCLES / 3;
    let mid_peak = sizes[third..2 * third].iter().copied().max().unwrap();
    let tail_peak = sizes[2 * third..].iter().copied().max().unwrap();
    assert!(
        tail_peak <= mid_peak,
        "file size kept growing across create/delete cycles: {sizes:?}"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("anchor").unwrap().read::<i32>().unwrap(),
        vec![1; 64]
    );
    assert_eq!(
        reopened.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        vec![9; 64]
    );
    assertion::path_not_found(reopened.group("cycle_0").unwrap_err(), "cycle_0");
    reopened.close().unwrap();
}

#[rstest]
fn delete_commit_sync_then_immediate_append_shrinks_eof(
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete_sync_append.h5");

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(1)
    }));
    Unlimited::new("stream", &(0..16).collect::<Vec<i32>>(), 16).add_to(&mut builder);
    builder
        .create_dataset("tail")
        .with_data::<i32>(&vec![7; 8192]);
    builder.write(&path).unwrap();

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let size_before = file.file_size();
    file.root().delete("tail").unwrap();
    file.commit().unwrap();
    assert!(
        file.reusable_space_stats().unwrap().reusable_free_bytes() >= 8192 * 4,
        "deleting tail dataset must expose its freed storage before sync"
    );
    file.sync().unwrap();

    let mut stream = file.dataset("stream").unwrap();
    stream.append(&(16..48).collect::<Vec<i32>>()).unwrap();
    assert!(
        file.file_size() < size_before,
        "immediate append after deleting tail must shrink EOF ({} >= {size_before})",
        file.file_size()
    );
    file.sync().unwrap();
    stream.append(&(48..80).collect::<Vec<i32>>()).unwrap();
    drop(stream);
    file.close().unwrap();

    file_space::assert_eof_matches_physical_size(&path);
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("stream").unwrap().read::<i32>().unwrap(),
        (0..80).collect::<Vec<i32>>()
    );
    assertion::path_not_found(reopened.dataset("tail").unwrap_err(), "tail");
    reopened.close().unwrap();
}

#[rstest]
fn rolling_multi_epoch_appends_and_deletions_succeed_across_syncs(
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    const EPOCHS: usize = 12;
    const WINDOW: usize = 3;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rolling_epochs.h5");

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(1)
    }));
    builder.write(&path).unwrap();

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    for epoch in 0..EPOCHS {
        let group_name = format!("epoch_{epoch}");
        file.root()
            .create_group_with(&group_name, |group| {
                group.create_dataset("series", |dataset| {
                    dataset
                        .with_data::<i32>(&[])
                        .with_shape(&[0])
                        .with_chunks(&[64])
                        .with_maxshape(&[MaxExtent::unlimited()]);
                });
            })
            .unwrap();
        file.commit().unwrap();

        let dataset_path = format!("{group_name}/series");
        let base = (epoch as i32) * 1000;
        for step in 0..3 {
            let start = base + step * 96;
            file.dataset(&dataset_path)
                .unwrap()
                .append(&(start..start + 96).collect::<Vec<i32>>())
                .unwrap();
        }
        if epoch >= WINDOW {
            file.root()
                .delete(&format!("epoch_{}", epoch - WINDOW))
                .unwrap();
            file.commit().unwrap();
        }
        if epoch % 2 == 1 {
            file.sync().unwrap();
        }
        let tail_start = base + 3 * 96;
        file.dataset(&dataset_path)
            .unwrap()
            .append(&(tail_start..tail_start + 96).collect::<Vec<i32>>())
            .unwrap();
    }
    file.close().unwrap();

    file_space::assert_eof_matches_physical_size(&path);
    let reopened = File::open(&path).unwrap();
    for evicted in 0..(EPOCHS - WINDOW) {
        let name = format!("epoch_{evicted}");
        assertion::path_not_found(reopened.group(&name).unwrap_err(), &name);
    }
    for live in (EPOCHS - WINDOW)..EPOCHS {
        let base = (live as i32) * 1000;
        let expected: Vec<i32> = (base..base + 4 * 96).collect();
        assert_eq!(
            reopened
                .dataset(&format!("epoch_{live}/series"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            expected
        );
    }
    let persisted = reopened
        .persisted_free_sections()
        .unwrap()
        .expect("persistent strategy must record free-space managers");
    for live in (EPOCHS - WINDOW)..EPOCHS {
        let chunks = reopened
            .dataset(&format!("epoch_{live}/series"))
            .unwrap()
            .chunks()
            .unwrap();
        for chunk in chunks {
            let chunk_start = chunk.address().get();
            let chunk_end = chunk_start + chunk.storage_size();
            for section in persisted.sections() {
                assert!(
                    chunk_end <= section.address().get()
                        || section.end_address().get() <= chunk_start,
                    "persisted free section {section:?} overlaps live chunk {chunk:?}"
                );
            }
        }
    }
    reopened.close().unwrap();
}

#[rstest]
#[case::default(None)]
#[case::persisted_fsm_aggr(Some(FileSpaceStrategy::FsmAggr))]
#[case::persisted_page(Some(FileSpaceStrategy::Page))]
fn partial_chunk_immediate_append_and_commit_cycles_reclaim_and_match_policies(
    #[case] strategy: Option<FileSpaceStrategy>,
) {
    const CYCLES: usize = 48;
    const STEP: usize = 16;

    let dir = tempfile::tempdir().unwrap();
    let always_path = dir.path().join("partial_always.h5");
    let on_close_path = dir.path().join("partial_on_close.h5");

    let always = run_partial_chunk_cycles(&always_path, strategy, SyncPolicy::Always, CYCLES, STEP);
    let on_close =
        run_partial_chunk_cycles(&on_close_path, strategy, SyncPolicy::OnClose, CYCLES, STEP);

    assert_eq!(always.checkpoints, on_close.checkpoints);
    assert_eq!(always.bytes, on_close.bytes);

    let peak_size = always
        .checkpoints
        .iter()
        .map(|(size, _)| *size)
        .max()
        .unwrap();
    let unreclaimed_floor = (CYCLES as u64) * 256 * (size_of::<f64>() as u64);
    assert!(
        peak_size < unreclaimed_floor / 2,
        "superseded partial chunks were not reclaimed promptly (peak {peak_size}, unreclaimed floor {unreclaimed_floor})"
    );

    let expected: Vec<f64> = (0..(CYCLES * STEP)).map(|v| v as f64).collect();
    for path in [&always_path, &on_close_path] {
        file_space::assert_eof_matches_physical_size(path);
        let file = File::open(path).unwrap();
        assert_eq!(
            file.dataset("series").unwrap().read::<f64>().unwrap(),
            expected
        );
        assert_eq!(
            file.dataset("anchor").unwrap().read::<i32>().unwrap(),
            vec![1; 16]
        );
        file.close().unwrap();
    }
}

/// `sync` is a write-path operation: a read-only file has nothing to make
/// durable and says so, rather than reporting a success it did not perform.
#[test]
fn sync_is_refused_on_a_read_only_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ro.h5");
    fixture(&path);

    let file = File::open(&path).unwrap();
    assert!(
        matches!(file.sync(), Err(Error::ReadOnly)),
        "a read-only file must refuse sync"
    );
}

/// A sealed file refuses `sync` like every other write-path method — and needs
/// no sync, because `close` issued one. This is the pair that makes `OnClose`
/// a contract with no recipe attached: the caller cannot sync a closed file, and
/// does not have to.
#[test]
fn a_closed_file_refuses_sync_and_does_not_need_one() {
    let dir = tempfile::tempdir().unwrap();

    // A file that persists its free space, so `close` has manager re-homing to
    // do after the last barrier the caller could have asked for.
    let path = dir.path().join("persist.h5");
    file_space::write_persisting_unlimited_i32(&path, 8, 4, 1);

    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.dataset("d")
        .unwrap()
        .append(&[8i32, 9, 10, 11])
        .unwrap();
    file.root().create_group("g").unwrap();

    let handle = file.clone();
    file.close().unwrap();
    assert!(
        matches!(handle.sync(), Err(Error::FileClosed)),
        "a closed file must refuse sync; close already issued the barrier"
    );
    assert!(
        matches!(handle.root().create_group("late"), Err(Error::FileClosed)),
        "and must still be sealed against writes"
    );

    drop(handle);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(
        f.group("g").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
}

/// The default is the durable one: an application that never mentions the policy
/// keeps every barrier it had before this setting existed.
#[test]
fn the_default_policy_is_always() {
    assert_eq!(
        FileAccessProperties::new().sync_policy(),
        SyncPolicy::Always
    );
    assert_eq!(
        FileAccessProperties::default().sync_policy(),
        SyncPolicy::Always
    );
    assert_eq!(
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .sync_policy(),
        SyncPolicy::OnClose,
        "and the accessor reports what was asked for"
    );
}

fn run_parity_workload(
    path: &Path,
    strategy: Option<FileSpaceStrategy>,
    policy: SyncPolicy,
) -> PolicyRun {
    let mut builder = FileBuilder::new();
    if let Some(strategy) = strategy {
        builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(1)
        }));
    }
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).add_to(&mut builder);
    builder.create_dataset("doomed").with_data::<i32>(&[1; 256]);
    builder.create_dataset("keep").with_data::<i32>(&[2; 64]);
    builder.write(path).unwrap();

    let file =
        File::open_rw_with_options(path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let mut checkpoints = Vec::new();

    file.dataset("d")
        .unwrap()
        .append(&[8i32, 9, 10, 11])
        .unwrap();
    checkpoints.push((file.file_size(), file.reusable_space_stats().unwrap()));

    file.root().create_group("g").unwrap();
    file.root().delete("doomed").unwrap();
    file.commit().unwrap();
    checkpoints.push((file.file_size(), file.reusable_space_stats().unwrap()));

    file.group("g")
        .unwrap()
        .create_dataset("inner", |dataset| {
            dataset.with_data::<f64>(&[2.5; 4]).with_shape(&[4]);
        })
        .unwrap();
    file.root()
        .create_dataset("reused", |dataset| {
            dataset.with_data::<i32>(&[9; 128]);
        })
        .unwrap();
    file.root().set_attr("tag", AttrValue::I64(7)).unwrap();
    file.commit().unwrap();
    checkpoints.push((file.file_size(), file.reusable_space_stats().unwrap()));

    file.sync().unwrap();
    checkpoints.push((file.file_size(), file.reusable_space_stats().unwrap()));
    file.close().unwrap();

    PolicyRun {
        checkpoints,
        bytes: std::fs::read(path).unwrap(),
    }
}

fn run_partial_chunk_cycles(
    path: &Path,
    strategy: Option<FileSpaceStrategy>,
    policy: SyncPolicy,
    cycles: usize,
    step: usize,
) -> PolicyRun {
    let mut builder = FileBuilder::new();
    if let Some(strategy) = strategy {
        builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(1)
        }));
    }
    builder.create_dataset("anchor").with_data::<i32>(&[1; 16]);
    builder
        .create_dataset("series")
        .with_data::<f64>(&[])
        .with_shape(&[0])
        .with_chunks(&[256])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(path).unwrap();

    let file =
        File::open_rw_with_options(path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let mut checkpoints = Vec::with_capacity(cycles);
    for cycle in 0..cycles {
        let base = cycle * step;
        let values: Vec<f64> = (base..base + step).map(|v| v as f64).collect();
        file.dataset("series").unwrap().append(&values).unwrap();
        file.commit().unwrap();
        checkpoints.push((file.file_size(), file.reusable_space_stats().unwrap()));
    }
    file.close().unwrap();

    PolicyRun {
        checkpoints,
        bytes: std::fs::read(path).unwrap(),
    }
}

struct PolicyRun {
    checkpoints: Vec<(u64, ReusableSpaceStats)>,
    bytes: Vec<u8>,
}

use hdf5_pure::AttrValue;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::SyncPolicy;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::file_space;

use super::support;

#[test]
fn delete_then_truncate_shrinks_within_session() {
    let path = temp::temp_path("hdf5_pure_fs_shrink.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep")
        .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    // A single session: add a large dataset, delete it to release its blocks into
    // reusable session space, and close to truncate the trailing run.
    {
        let s = File::open_rw(&path).unwrap();
        s.root()
            .create_dataset("big", |b| {
                b.with_data::<f64>(&vec![7.0; 1024]);
            })
            .unwrap();
        s.commit().unwrap();
        let size_after_add = std::fs::metadata(&path).unwrap().len();
        assert!(size_after_add > size_start, "adding should grow the file");

        s.root().delete("big").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_after_add);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(1024),
            "deleting the just-added dataset should release its bytes for reuse"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete + support::f64_data_bytes(1024) <= size_after_add,
            "deleting the just-added dataset should reclaim its payload on close \
             (was {size_after_add}, now {size_after_delete})"
        );
        assert!(
            size_after_delete < size_start + 4096,
            "deleting the just-added dataset should truncate back near start \
             (start {size_start}, now {size_after_delete})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("big").unwrap_err(), "big");
}

#[test]
fn churn_within_session_stays_bounded() {
    let path = temp::temp_path("hdf5_pure_fs_churn.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let mut high_water = 0u64;
    {
        let s = File::open_rw(&path).unwrap();
        // Repeatedly add then delete a sizable dataset in the same session. With
        // reuse + truncation the file must not grow without bound across cycles.
        for i in 0..8 {
            s.root()
                .create_dataset("scratch", |b| {
                    b.with_data::<f64>(&vec![f64::from(i); 512]);
                })
                .unwrap();
            s.commit().unwrap();
            high_water = high_water.max(std::fs::metadata(&path).unwrap().len());
            s.root().delete("scratch").unwrap();
            s.commit().unwrap();
        }
    }

    let final_size = std::fs::metadata(&path).unwrap().len();
    // After the last delete the scratch space is reclaimed, so the file is far
    // smaller than the running peak, showing the freed space was reused and not
    // leaked on every cycle.
    assert!(
        final_size < high_water,
        "churn should reclaim space (peak {high_water}, final {final_size})"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn reuse_keeps_survivors_byte_exact() {
    let path = temp::temp_path("hdf5_pure_fs_reuse_exact.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("a").with_data::<i32>(&[10, 20, 30]);
    b.create_dataset("b").with_data::<f64>(&[1.5, 2.5]);
    b.write(&path).unwrap();

    {
        let s = File::open_rw(&path).unwrap();
        // Delete b, then add c in a later commit: c's bytes should land in the
        // region b vacated. a and the newly written c must both read back exact.
        s.root().delete("b").unwrap();
        s.commit().unwrap();
        s.root()
            .create_dataset("c", |b| {
                b.with_data::<i32>(&[7, 8, 9, 10]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    let mut names = file.root().datasets().unwrap();
    names.sort();
    assert_eq!(names, vec!["a".to_owned(), "c".to_owned()]);
    assert_eq!(
        file.dataset("a").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
    assert_eq!(
        file.dataset("c").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9, 10]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("b").unwrap_err(), "b");
}

#[test]
fn delete_subtree_reclaims_all_members() {
    let path = temp::temp_path("hdf5_pure_fs_subtree.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root().create_group("grp").unwrap();
        s.root()
            .create_dataset("grp/x", |b| {
                b.with_data::<f64>(&vec![1.0; 256]);
            })
            .unwrap();
        s.root()
            .create_dataset("grp/y", |b| {
                b.with_data::<f64>(&vec![2.0; 256]);
            })
            .unwrap();
        s.commit().unwrap();
        let with_group = std::fs::metadata(&path).unwrap().len();

        s.root().delete("grp").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), with_group);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes() >= support::f64_data_bytes(512),
            "deleting the subtree should release both member datasets for reuse"
        );
        s.close().unwrap();
        let after = std::fs::metadata(&path).unwrap().len();
        // The whole subtree (group header + both datasets' headers and data) is
        // reclaimed, shrinking the file well below its size with the group.
        assert!(
            after + support::f64_data_bytes(512) <= with_group,
            "deleting a subtree should reclaim its members (was {with_group}, now {after})"
        );
        assert!(
            after < size_start + 4096,
            "deleting the trailing subtree should truncate back near start \
             (start {size_start}, now {after})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    test_util_hdf5::assertion::path_not_found(file.group("grp").unwrap_err(), "grp");
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1]
    );
}

#[test]
fn trailing_slack_past_recorded_eof_stays_readable() {
    const SLACK: u64 = 4096;

    // `commit` makes the superblock recording the smaller end-of-file durable
    // *before* it physically `set_len`s the file, so a crash in that window leaves
    // a durable, smaller superblock EOF plus the not-yet-removed trailing bytes.
    // This pins down the reader-side property that makes such a crash harmless:
    // the reader navigates by the superblock's end-of-file address and never reads
    // the slack past it. It reproduces that on-disk state by re-appending leftover
    // bytes to a cleanly committed file and confirms the file still reads exactly.
    // (It exercises the *outcome* of the ordering, not the ordering itself.
    // Fault-injecting between the superblock sync and `set_len` would need a seam
    // File::open_rw does not yet expose, and remains future work.)
    let path = temp::temp_path("hdf5_pure_fs_trailing_slack.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[11, 22, 33]);
    b.write(&path).unwrap();

    // Add then delete a large dataset so closing the session truncates the file
    // back down, leaving the recorded end-of-file equal to the physical size.
    {
        let s = File::open_rw(&path).unwrap();
        s.root()
            .create_dataset("scratch", |b| {
                b.with_data::<f64>(&vec![5.0; 2048]);
            })
            .unwrap();
        s.commit().unwrap();
        s.root().delete("scratch").unwrap();
        s.commit().unwrap();
    }

    let (logical_eof, physical) = {
        let f = File::open(&path).unwrap();
        (f.superblock().eof_address().get(), f.file_size())
    };
    assert_eq!(
        logical_eof, physical,
        "a clean truncating commit leaves no slack past the recorded end-of-file"
    );

    // Simulate the crash: the smaller-EOF superblock is already durable, but the
    // process died before `set_len`, so the freed tail is still on disk. Re-append
    // leftover bytes to reproduce that physical state.
    {
        use std::io::Write as _;
        let mut handle = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        handle.write_all(&vec![0xAB; SLACK as usize]).unwrap();
        handle.flush().unwrap();
    }

    // The trailing slack is invisible to the reader: survivors read byte-exact and
    // the deleted object stays gone, even though the physical file now exceeds the
    // recorded end-of-file.
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.superblock().eof_address().get(),
        logical_eof,
        "the durable end-of-file address is unaffected by trailing slack"
    );
    assert_eq!(
        f.file_size(),
        physical + SLACK,
        "the physical file carries the leftover bytes the crash left behind"
    );
    assert_eq!(f.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![11, 22, 33]
    );
    test_util_hdf5::assertion::path_not_found(f.dataset("scratch").unwrap_err(), "scratch");
}
#[test]
fn edit_session_reuses_a_freed_hole() {
    const ELEMS: usize = 16384;
    let path = temp::temp_path("hdf5_pure_fs_reuse_hole.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("big")
        .with_data::<f64>(&vec![1.0; ELEMS])
        .with_chunks(&[2048]);
    b.create_dataset("tail").with_data::<i32>(&[9; 16]);
    b.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
        s.root()
            .create_dataset("big2", |b| {
                b.with_data::<f64>(&vec![2.0; ELEMS]).with_chunks(&[2048]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    let end = std::fs::metadata(&path).unwrap().len();
    assert!(
        end < start + support::f64_data_bytes(ELEMS) / 10,
        "the replacement should reuse the freed hole (start={start}, end={end})"
    );
    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("big2").unwrap().read::<f64>().unwrap(),
        vec![2.0; ELEMS]
    );
    assert_eq!(
        f.dataset("tail").unwrap().read::<i32>().unwrap(),
        vec![9; 16]
    );
}

#[test]
fn churn_of_groups_attributes_and_datasets_stays_bounded() {
    const ROUNDS: usize = 5;
    const GROUPS: usize = 4;
    const ELEMS: usize = 8192; // 64 KiB per dataset

    // Each round changes attribute and dataset values while preserving their shapes.
    // The final file size must remain below `baseline + baseline / 4`.
    //
    // A "ceiling" dataset written above the first round is what makes this a test
    // of *reuse*. Without it every freed round would reach end-of-file and be
    // truncated away, which keeps the file just as small while reusing nothing.
    let path = temp::temp_path("hdf5_pure_fs_full_churn.h5");

    let write_round = |s: &File, round: usize| {
        for g in 0..GROUPS {
            let name = format!("g{g}");
            s.root()
                .create_group_with(&name, |grp| {
                    for a in 0..8 {
                        grp.set_attr(
                            &format!("attr{a}"),
                            AttrValue::F64Array(vec![round as f64; 32]),
                        );
                    }
                })
                .unwrap();
            s.root()
                .create_dataset(&format!("{name}/plain"), |b| {
                    b.with_data::<f64>(&vec![round as f64; ELEMS])
                        .with_chunks(&[1024]);
                })
                .unwrap();
            s.root()
                .create_dataset(&format!("{name}/filtered"), |b| {
                    b.with_data::<f64>(
                        &(0..ELEMS).map(|i| (i + round) as f64).collect::<Vec<f64>>(),
                    )
                    .with_chunks(&[1024])
                    .with_deflate(DeflateLevel::Four);
                })
                .unwrap();
        }
    };

    let mut b = FileBuilder::new();
    b.create_dataset("anchor").with_data::<i32>(&[7; 64]);
    b.write(&path).unwrap();

    let baseline;
    let mut peak;
    {
        let s = File::open_rw(&path).unwrap();
        write_round(&s, 0);
        s.commit().unwrap();
        // Everything churned from here on sits *below* this dataset, so a freed
        // round is an interior hole, not a trailing run.
        s.root()
            .create_dataset("ceiling", |b| {
                b.with_data::<f64>(&vec![1.25; ELEMS]);
            })
            .unwrap();
        s.commit().unwrap();
        baseline = std::fs::metadata(&path).unwrap().len();
        peak = baseline;

        for round in 1..=ROUNDS {
            for g in 0..GROUPS {
                s.root().delete(&format!("g{g}")).unwrap();
            }
            s.commit().unwrap();
            write_round(&s, round);
            s.commit().unwrap();
            peak = peak.max(std::fs::metadata(&path).unwrap().len());
        }
    }

    let end = std::fs::metadata(&path).unwrap().len();
    assert!(
        end < baseline + baseline / 4,
        "churning {ROUNDS} identical rounds should reuse the space each round \
         frees, not accumulate it (baseline={baseline}, peak={peak}, final={end})"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("anchor").unwrap().read::<i32>().unwrap(),
        vec![7; 64]
    );
    for g in 0..GROUPS {
        assert_eq!(
            f.dataset(&format!("g{g}/plain"))
                .unwrap()
                .read::<f64>()
                .unwrap(),
            vec![ROUNDS as f64; ELEMS]
        );
        assert_eq!(
            f.dataset(&format!("g{g}/filtered"))
                .unwrap()
                .read::<f64>()
                .unwrap(),
            (0..ELEMS)
                .map(|i| (i + ROUNDS) as f64)
                .collect::<Vec<f64>>()
        );
        let attrs =
            test_util_hdf5::attr::attrs_map(f.group(&format!("g{g}")).unwrap().attrs().unwrap());
        for a in 0..8 {
            assert_eq!(
                attrs.get(&format!("attr{a}")),
                Some(&AttrValue::F64Array(vec![ROUNDS as f64; 32])),
            );
        }
    }
}

#[rstest]
#[case::within_aggregate_block(256)]
#[case::above_aggregate_block(3_000)]
fn sub_threshold_create_delete_churn_at_eof_stays_bounded_without_stranding_holes(
    #[case] payload_len: usize,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
) {
    const CYCLES: usize = 32;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sub_threshold_churn.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(4_096));
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(&path).unwrap();
    let initial_size = std::fs::metadata(&path).unwrap().len();

    let mut settled_with_scratch = 0u64;
    let mut settled_after_delete = 0u64;
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(sync_policy),
        )
        .unwrap();
        for cycle in 0..CYCLES {
            let payload = vec![cycle as u8; payload_len];
            file.root()
                .create_dataset("scratch", |dataset| {
                    dataset.with_data::<u8>(&payload);
                })
                .unwrap();
            file.commit().unwrap();
            let size_with_scratch = std::fs::metadata(&path).unwrap().len();
            assert_eq!(file.file_size(), size_with_scratch);

            file.root().delete("scratch").unwrap();
            file.commit().unwrap();
            let size_after_delete = std::fs::metadata(&path).unwrap().len();
            assert_eq!(file.file_size(), size_after_delete);
            assert!(
                size_after_delete < size_with_scratch,
                "cycle {cycle}: deleting sub-threshold tail must shrink file on commit \
                 (with_scratch={size_with_scratch}, after_delete={size_after_delete})"
            );
            assert_eq!(
                file.reusable_space_stats().unwrap().reusable_free_bytes(),
                0
            );

            if cycle == 1 {
                settled_with_scratch = size_with_scratch;
                settled_after_delete = size_after_delete;
            } else if cycle >= 2 {
                assert_eq!(
                    size_with_scratch, settled_with_scratch,
                    "cycle {cycle}: peak file size must stay constant across sub-threshold churn"
                );
                assert_eq!(
                    size_after_delete, settled_after_delete,
                    "cycle {cycle}: post-delete file size must not strand interior holes"
                );
            }
        }
        file.close().unwrap();
    }

    let final_size = std::fs::metadata(&path).unwrap().len();
    assert_eq!(final_size, settled_after_delete);
    assert!(
        final_size < initial_size + 2_048,
        "sub-threshold churn must leave no stranded holes after close \
         (initial={initial_size}, final={final_size})"
    );
    file_space::assert_eof_matches_physical_size(&path);

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    test_util_hdf5::assertion::path_not_found(reopened.dataset("scratch").unwrap_err(), "scratch");
    reopened.close().unwrap();
}

#[rstest]
#[case::threshold_one(1)]
#[case::above_threshold(4_096)]
fn reusable_trailing_runs_below_limit_defer_truncation_until_close(
    #[case] threshold: u64,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reusable_tail_defer.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(threshold));
    builder
        .create_dataset("anchor")
        .with_data::<i32>(&[10, 20, 30, 40]);
    builder
        .create_dataset("target")
        .with_data::<u8>(&vec![0x22; 12_288]);
    builder.write(&path).unwrap();
    let initial_size = std::fs::metadata(&path).unwrap().len();

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(sync_policy),
        )
        .unwrap();
        let anchor_extent = file_space::contiguous_extent(&file, "anchor");
        let target_extent = file_space::contiguous_extent(&file, "target");
        assert!(anchor_extent.end <= target_extent.start);
        assert_eq!(target_extent.end, initial_size);

        file.root().delete("target").unwrap();
        file.commit().unwrap();

        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            initial_size,
            "reusable trailing run below 16 MiB must defer truncation until close"
        );
        assert!(
            file.reusable_space_stats().unwrap().reusable_free_bytes() >= 12_288,
            "freed reusable trailing run must remain tracked for reuse"
        );
        file.close().unwrap();
    }

    let final_size = std::fs::metadata(&path).unwrap().len();
    assert!(
        final_size + 12_288 <= initial_size,
        "close must truncate deferred reusable trailing run \
         (initial={initial_size}, final={final_size})"
    );
    file_space::assert_eof_matches_physical_size(&path);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().datasets().unwrap(),
        vec!["anchor".to_owned()]
    );
    assert_eq!(
        reopened.dataset("anchor").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    test_util_hdf5::assertion::path_not_found(reopened.dataset("target").unwrap_err(), "target");
    reopened.close().unwrap();
}

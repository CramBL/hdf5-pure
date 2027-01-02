use std::fs;
use std::path::Path;

use hdf5_pure::{
    CreationOrder, Error, ExternalLink, File, FileBuilder, FileCreateProperties, FileSpaceSettings,
    Group, IterationOrder, LengthWidth, LibVer, LinkPhaseChange, LinkTarget, Object, OffsetWidth,
    SoftLink, SuperblockVersion,
};
use hdf5_pure_format::__private::LinkCreationOrderIndex;
use rstest::rstest;
use test_util_hdf5::session;
use test_util_hdf5::storage;

#[rstest]
#[case::default_empty(LinkPhaseChange::default(), 0, false)]
#[case::default_compact(LinkPhaseChange::default(), 8, false)]
#[case::default_dense(LinkPhaseChange::default(), 9, true)]
#[case::always_dense_empty(LinkPhaseChange::AlwaysDense, 0, false)]
#[case::always_dense_one(LinkPhaseChange::AlwaysDense, 1, true)]
#[case::custom_at_limit(COMPACT_LIMIT_TWO, 2, false)]
#[case::custom_above_limit(COMPACT_LIMIT_TWO, 3, true)]
#[case::one_way_at_limit(ONE_WAY_LIMIT_TWO, 2, false)]
#[case::one_way_above_limit(ONE_WAY_LIMIT_TWO, 3, true)]
#[case::runtime_custom(LinkPhaseChange::new(3, 2).unwrap(), 4, true)]
fn staged_group_with_link_phase_change_selects_initial_storage_and_reports_policy(
    #[case] policy: LinkPhaseChange,
    #[case] count: usize,
    #[case] expect_dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase-change-initial.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let pending = file
        .root()
        .create_group_with("target", |group| {
            group.with_link_phase_change(policy);
            for index in 0..count {
                group.create_dataset(&format!("item_{index:02}"), |dataset| {
                    dataset.with_data::<i32>(&[i32::try_from(index).unwrap()]);
                });
            }
        })
        .unwrap();

    let err = pending.link_phase_change().unwrap_err();
    let Error::NotCommitted(pending_path) = err else {
        panic!("expected NotCommitted, got {err:?}");
    };
    assert_eq!(pending_path, "target");

    file.commit().unwrap();
    assert_eq!(pending.link_phase_change().unwrap(), policy);
    drop(pending);
    file.close().unwrap();

    let bytes = fs::read(&path).unwrap();
    let storage = storage::group_link_storage(&bytes, "target");
    assert_eq!(
        storage.info().fractal_heap_address().is_some(),
        expect_dense
    );

    let reopened = File::open(&path).unwrap();
    let group = reopened.group("target").unwrap();
    assert_eq!(group.link_phase_change().unwrap(), policy);
    assert_eq!(group.datasets().unwrap().len(), count);
    drop(group);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::reverts_below_min_dense(COMPACT_LIMIT_TWO, false)]
#[case::one_way_stays_dense(ONE_WAY_LIMIT_TWO, true)]
#[case::always_dense_stays_dense(LinkPhaseChange::AlwaysDense, true)]
fn staged_group_with_link_phase_change_transitions_across_subsequent_commits(
    #[case] policy: LinkPhaseChange,
    #[case] dense_after_reversion_check: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase-change-transitions.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_group_with("target", |group| {
            group.with_link_phase_change(policy);
            group.create_dataset("d0", |dataset| {
                dataset.with_data::<i32>(&[0]);
            });
            group.create_dataset("d1", |dataset| {
                dataset.with_data::<i32>(&[1]);
            });
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let initial_dense = matches!(policy, LinkPhaseChange::AlwaysDense);
    assert_eq!(
        storage::group_link_storage(&fs::read(&path).unwrap(), "target")
            .info()
            .fractal_heap_address()
            .is_some(),
        initial_dense
    );

    let file = session::open_rw(&path).unwrap();
    file.group("target")
        .unwrap()
        .create_dataset("d2", |dataset| {
            dataset.with_data::<i32>(&[2]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    assert!(
        storage::group_link_storage(&fs::read(&path).unwrap(), "target")
            .info()
            .fractal_heap_address()
            .is_some()
    );

    let file = session::open_rw(&path).unwrap();
    let target = file.group("target").unwrap();
    target.delete("d1").unwrap();
    target.delete("d2").unwrap();
    file.commit().unwrap();
    drop(target);
    file.close().unwrap();

    assert!(
        storage::group_link_storage(&fs::read(&path).unwrap(), "target")
            .info()
            .fractal_heap_address()
            .is_some()
    );

    let file = session::open_rw(&path).unwrap();
    file.group("target").unwrap().delete("d0").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let storage = storage::group_link_storage(&fs::read(&path).unwrap(), "target");
    assert_eq!(
        storage.info().fractal_heap_address().is_some(),
        dense_after_reversion_check
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .group("target")
            .unwrap()
            .link_phase_change()
            .unwrap(),
        policy
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::untracked_compact(CreationOrder::Untracked, LinkPhaseChange::default(), false)]
#[case::untracked_dense(CreationOrder::Untracked, LinkPhaseChange::AlwaysDense, true)]
#[case::tracked_compact(CreationOrder::Tracked, LinkPhaseChange::default(), false)]
#[case::tracked_dense(CreationOrder::Tracked, LinkPhaseChange::AlwaysDense, true)]
#[case::indexed_compact(CreationOrder::Indexed, LinkPhaseChange::default(), false)]
#[case::indexed_dense(CreationOrder::Indexed, LinkPhaseChange::AlwaysDense, true)]
fn staged_group_with_link_creation_order_preserves_interleaved_call_order_and_continues_counter(
    #[case] order: CreationOrder,
    #[case] phase_change: LinkPhaseChange,
    #[case] expect_dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("creation-order-interleaved.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[77]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[11]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let pending = file
        .root()
        .create_group_with("ordered", |group| {
            group
                .with_link_phase_change(phase_change)
                .with_link_creation_order(order);
            group.create_soft_link("z_soft", SoftLink::new("/seed").unwrap());
            group.create_dataset("y_refs", |dataset| {
                dataset.with_path_references(&["ordered/a_target"]);
            });
            group.create_group("x_group");
            group.create_external_link("w_ext", ExternalLink::new("other.h5", "/payload").unwrap());
            group.create_dataset("a_target", |dataset| {
                dataset.with_data::<i32>(&[42]);
            });
        })
        .unwrap();

    file.copy("/seed", "/ordered/v_same_copy").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/ordered/u_cross_copy")
        .unwrap();
    pending
        .create_group_with("t_nested", |nested| {
            nested.create_dataset("leaf", |dataset| {
                dataset.with_data::<i32>(&[5]);
            });
        })
        .unwrap();

    let err = pending.link_creation_order().unwrap_err();
    let Error::NotCommitted(pending_path) = err else {
        panic!("expected NotCommitted, got {err:?}");
    };
    assert_eq!(pending_path, "ordered");
    let order_err = pending
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::NotCommitted(order_path) = order_err else {
        panic!("expected NotCommitted, got {order_err:?}");
    };
    assert_eq!(order_path, "ordered");

    file.commit().unwrap();
    assert_eq!(pending.link_creation_order().unwrap(), order);
    assert_eq!(pending.link_phase_change().unwrap(), phase_change);
    drop(pending);
    file.close().unwrap();
    foreign.close().unwrap();

    let expected_first_commit = [
        ("z_soft", 0_u64),
        ("y_refs", 1_u64),
        ("x_group", 2_u64),
        ("w_ext", 3_u64),
        ("a_target", 4_u64),
        ("v_same_copy", 5_u64),
        ("u_cross_copy", 6_u64),
        ("t_nested", 7_u64),
    ];

    let bytes = fs::read(&path).unwrap();
    let storage = storage::group_link_storage(&bytes, "ordered");
    assert_eq!(
        storage.info().fractal_heap_address().is_some(),
        expect_dense
    );
    match (order, expect_dense) {
        (CreationOrder::Indexed, true) => {
            assert!(
                storage
                    .info()
                    .creation_order_index()
                    .defined_address()
                    .is_some()
            );
        }
        (CreationOrder::Indexed, false) => {
            assert_eq!(
                storage.info().creation_order_index(),
                LinkCreationOrderIndex::Undefined
            );
        }
        (CreationOrder::Untracked | CreationOrder::Tracked, _) => {
            assert_eq!(
                storage.info().creation_order_index(),
                LinkCreationOrderIndex::Absent
            );
        }
    }

    let reopened = File::open(&path).unwrap();
    let ordered = reopened.group("ordered").unwrap();
    assert_eq!(ordered.link_creation_order().unwrap(), order);
    assert_eq!(ordered.link_phase_change().unwrap(), phase_change);

    let refs = ordered.dataset("y_refs").unwrap().dereference().unwrap();
    let Object::Dataset(ref_target) = &refs[0] else {
        panic!("expected dataset reference, got {:?}", refs[0]);
    };
    assert_eq!(ref_target.read::<i32>().unwrap(), [42]);
    assert_eq!(
        ordered
            .dataset("v_same_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11]
    );
    assert_eq!(
        ordered
            .dataset("u_cross_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [77]
    );
    drop(refs);

    if matches!(order, CreationOrder::Untracked) {
        let err = ordered
            .links_in_order(IterationOrder::CreationOrder)
            .unwrap_err();
        let Error::CreationOrderNotTracked(group_path) = err else {
            panic!("expected CreationOrderNotTracked, got {err:?}");
        };
        assert_eq!(group_path, "ordered");
        for link in ordered.links().unwrap() {
            assert_eq!(link.unwrap().creation_order(), None);
        }
    } else {
        assert_eq!(
            creation_order_pairs(&ordered),
            expected_first_commit
                .iter()
                .map(|&(name, idx)| (name.to_owned(), Some(idx)))
                .collect::<Vec<_>>()
        );
    }
    drop(ordered);
    reopened.close().unwrap();

    let file = session::open_rw(&path).unwrap();
    let ordered = file.group("ordered").unwrap();
    ordered.delete("x_group").unwrap();
    ordered
        .create_soft_link("b_second_soft", SoftLink::new("/seed").unwrap())
        .unwrap();
    ordered
        .create_dataset("c_second_ds", |dataset| {
            dataset.with_data::<i32>(&[88]);
        })
        .unwrap();
    ordered.create_group("d_second_group").unwrap();
    file.copy("/seed", "/ordered/e_second_copy").unwrap();
    file.commit().unwrap();
    drop(ordered);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ordered = reopened.group("ordered").unwrap();
    assert_eq!(ordered.link_creation_order().unwrap(), order);
    if !matches!(order, CreationOrder::Untracked) {
        assert_eq!(
            creation_order_pairs(&ordered),
            vec![
                ("z_soft".into(), Some(0)),
                ("y_refs".into(), Some(1)),
                ("w_ext".into(), Some(3)),
                ("a_target".into(), Some(4)),
                ("v_same_copy".into(), Some(5)),
                ("u_cross_copy".into(), Some(6)),
                ("t_nested".into(), Some(7)),
                ("b_second_soft".into(), Some(8)),
                ("c_second_ds".into(), Some(9)),
                ("d_second_group".into(), Some(10)),
                ("e_second_copy".into(), Some(11)),
            ]
        );
    }
    drop(ordered);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn existing_tracked_group_assigns_interleaved_staging_order_across_all_link_kinds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("existing-interleaved.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[31]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[13]);
    builder.create_group_with("tracked", |group| {
        group.with_link_creation_order(CreationOrder::Indexed);
        group.create_dataset("existing_0").with_data::<i32>(&[1]);
    });
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let tracked = file.group("tracked").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/tracked/m_cross")
        .unwrap();
    tracked
        .create_external_link("l_ext", ExternalLink::new("ext.h5", "/p").unwrap())
        .unwrap();
    tracked
        .create_dataset("k_refs", |dataset| {
            dataset.with_path_references(&["tracked/a_target"]);
        })
        .unwrap();
    tracked.create_group("j_group").unwrap();
    file.copy("/seed", "/tracked/i_same").unwrap();
    tracked
        .create_soft_link("h_soft", SoftLink::new("/seed").unwrap())
        .unwrap();
    tracked
        .create_dataset("a_target", |dataset| {
            dataset.with_data::<i32>(&[99]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(tracked);
    file.close().unwrap();
    foreign.close().unwrap();

    let expected = vec![
        ("existing_0".into(), Some(0)),
        ("m_cross".into(), Some(1)),
        ("l_ext".into(), Some(2)),
        ("k_refs".into(), Some(3)),
        ("j_group".into(), Some(4)),
        ("i_same".into(), Some(5)),
        ("h_soft".into(), Some(6)),
        ("a_target".into(), Some(7)),
    ];
    let bytes = fs::read(&path).unwrap();
    assert!(
        storage::group_link_storage(&bytes, "tracked")
            .info()
            .fractal_heap_address()
            .is_none()
    );
    let reopened = File::open(&path).unwrap();
    let tracked = reopened.group("tracked").unwrap();
    assert_eq!(creation_order_pairs(&tracked), expected);
    assert_eq!(native_order_pairs(&tracked), expected);
    let refs = tracked.dataset("k_refs").unwrap().dereference().unwrap();
    let Object::Dataset(ref_target) = &refs[0] else {
        panic!("expected dataset reference, got {:?}", refs[0]);
    };
    assert_eq!(ref_target.read::<i32>().unwrap(), [99]);
    drop((refs, tracked));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn untracked_existing_group_preserves_placement_order_including_reference_datasets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("untracked-placement.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[21]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[7]);
    builder.create_group("untracked");
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let untracked = file.group("untracked").unwrap();
    untracked
        .create_soft_link("z_soft", SoftLink::new("/seed").unwrap())
        .unwrap();
    untracked.create_group("y_group").unwrap();
    untracked
        .create_dataset("x_refs", |dataset| {
            dataset.with_path_references(&["untracked/a_target"]);
        })
        .unwrap();
    untracked
        .create_dataset("a_target", |dataset| {
            dataset.with_data::<i32>(&[55]);
        })
        .unwrap();
    file.copy("/seed", "/untracked/b_same").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/untracked/c_cross")
        .unwrap();
    file.commit().unwrap();
    drop(untracked);
    file.close().unwrap();
    foreign.close().unwrap();

    let bytes = fs::read(&path).unwrap();
    assert!(
        storage::group_link_storage(&bytes, "untracked")
            .info()
            .fractal_heap_address()
            .is_none()
    );
    let reopened = File::open(&path).unwrap();
    let untracked = reopened.group("untracked").unwrap();
    assert_eq!(
        native_order_pairs(&untracked),
        vec![
            ("b_same".into(), None),
            ("c_cross".into(), None),
            ("a_target".into(), None),
            ("x_refs".into(), None),
            ("y_group".into(), None),
            ("z_soft".into(), None),
        ]
    );
    let refs = untracked.dataset("x_refs").unwrap().dereference().unwrap();
    let Object::Dataset(ref_target) = &refs[0] else {
        panic!("expected dataset reference, got {:?}", refs[0]);
    };
    assert_eq!(ref_target.read::<i32>().unwrap(), [55]);
    drop((refs, untracked));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn bidirectional_five_kind_order_survives_failed_batch_rollback_and_pre_commit_delete() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bidirectional-order.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[31]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[13]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let ordered = file
        .root()
        .create_group_with("ordered", |group| {
            group.with_link_creation_order(CreationOrder::Indexed);
            group.create_dataset("d0", |dataset| {
                dataset.with_data::<i32>(&[0]);
            });
            group.create_group("g1");
            group.create_soft_link("s2", SoftLink::new("/seed").unwrap());
        })
        .unwrap();
    file.copy("/seed", "/ordered/c3").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/ordered/x4")
        .unwrap();

    let rollback_err = ordered
        .create_group_with("rolled_back_parent", |group| {
            group.create_soft_link("rolled_back_link", SoftLink::new("/seed").unwrap());
            group.create_dataset("", |dataset| {
                dataset.with_data::<i32>(&[0]);
            });
        })
        .unwrap_err();
    let Error::EditUnsupported(rollback_reason) = rollback_err else {
        panic!("expected EditUnsupported, got {rollback_err:?}");
    };
    assert_eq!(
        rollback_reason,
        "a write needs a link name, and this path holds none"
    );

    ordered.create_group("deleted_before_commit").unwrap();
    ordered.delete("deleted_before_commit").unwrap();

    file.copy_from(&foreign, "/foreign_ds", "/ordered/x5")
        .unwrap();
    file.copy("/seed", "/ordered/c6").unwrap();
    ordered
        .create_external_link("s7", ExternalLink::new("other.h5", "/target").unwrap())
        .unwrap();
    ordered.create_group("g8").unwrap();
    ordered
        .create_dataset("d9", |dataset| {
            dataset.with_data::<i32>(&[9]);
        })
        .unwrap();

    file.commit().unwrap();
    drop(ordered);
    file.close().unwrap();
    foreign.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ordered = reopened.group("ordered").unwrap();
    assert_eq!(
        creation_order_pairs(&ordered),
        vec![
            ("d0".into(), Some(0)),
            ("g1".into(), Some(1)),
            ("s2".into(), Some(2)),
            ("c3".into(), Some(3)),
            ("x4".into(), Some(4)),
            ("x5".into(), Some(5)),
            ("c6".into(), Some(6)),
            ("s7".into(), Some(7)),
            ("g8".into(), Some(8)),
            ("d9".into(), Some(9)),
        ]
    );
    drop(ordered);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn nested_staged_groups_keep_independent_policies_and_last_setter_call_wins() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested-independent.h5");
    FileBuilder::new().write(&path).unwrap();

    let parent_phase = LinkPhaseChange::from_constants::<4, 2>();
    let child_phase = LinkPhaseChange::from_constants::<1, 0>();

    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_group_with("parent", |parent| {
            parent
                .with_link_phase_change(LinkPhaseChange::AlwaysDense)
                .with_link_phase_change(parent_phase)
                .with_link_creation_order(CreationOrder::Tracked)
                .with_link_creation_order(CreationOrder::Indexed);
            parent.create_group_with("default_child", |child| {
                child.create_dataset("d", |dataset| {
                    dataset.with_data::<i32>(&[1]);
                });
            });
            parent.create_group_with("custom_child", |child| {
                child.create_dataset("z_first", |dataset| {
                    dataset.with_data::<i32>(&[2]);
                });
                child.create_soft_link("a_second", SoftLink::new("/parent/default_child").unwrap());
                child
                    .with_link_phase_change(LinkPhaseChange::default())
                    .with_link_phase_change(child_phase)
                    .with_link_creation_order(CreationOrder::Indexed)
                    .with_link_creation_order(CreationOrder::Tracked);
            });
            parent.create_group_with("always_dense_child", |child| {
                child.with_link_phase_change(LinkPhaseChange::AlwaysDense);
                child.create_dataset("only", |dataset| {
                    dataset.with_data::<i32>(&[3]);
                });
            });
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let bytes = fs::read(&path).unwrap();
    assert!(
        storage::group_link_storage(&bytes, "parent")
            .info()
            .fractal_heap_address()
            .is_none()
    );
    assert!(
        storage::group_link_storage(&bytes, "parent/default_child")
            .info()
            .fractal_heap_address()
            .is_none()
    );
    assert!(
        storage::group_link_storage(&bytes, "parent/custom_child")
            .info()
            .fractal_heap_address()
            .is_some()
    );
    assert!(
        storage::group_link_storage(&bytes, "parent/always_dense_child")
            .info()
            .fractal_heap_address()
            .is_some()
    );

    let reopened = File::open(&path).unwrap();
    let parent = reopened.group("parent").unwrap();
    assert_eq!(parent.link_phase_change().unwrap(), parent_phase);
    assert_eq!(
        parent.link_creation_order().unwrap(),
        CreationOrder::Indexed
    );
    assert_eq!(
        creation_order_pairs(&parent),
        vec![
            ("default_child".into(), Some(0)),
            ("custom_child".into(), Some(1)),
            ("always_dense_child".into(), Some(2)),
        ]
    );

    let default_child = reopened.group("parent/default_child").unwrap();
    assert_eq!(
        default_child.link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
    assert_eq!(
        default_child.link_creation_order().unwrap(),
        CreationOrder::Untracked
    );

    let custom_child = reopened.group("parent/custom_child").unwrap();
    assert_eq!(custom_child.link_phase_change().unwrap(), child_phase);
    assert_eq!(
        custom_child.link_creation_order().unwrap(),
        CreationOrder::Tracked
    );
    assert_eq!(
        creation_order_pairs(&custom_child),
        vec![("z_first".into(), Some(0)), ("a_second".into(), Some(1))]
    );

    let always_dense = reopened.group("parent/always_dense_child").unwrap();
    assert_eq!(
        always_dense.link_phase_change().unwrap(),
        LinkPhaseChange::AlwaysDense
    );
    assert_eq!(
        always_dense.link_creation_order().unwrap(),
        CreationOrder::Untracked
    );

    drop((parent, default_child, custom_child, always_dense));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn repeated_create_group_batch_rollback_discard_and_replacement_handle_group_properties() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lifecycle-properties.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("replaced", |group| {
        group
            .with_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_link_creation_order(CreationOrder::Indexed);
        group.create_dataset("old").with_data::<i32>(&[1]);
    });
    builder.write(&path).unwrap();

    let preserved_phase = LinkPhaseChange::from_constants::<3, 1>();
    let override_phase = LinkPhaseChange::from_constants::<5, 2>();

    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_group_with("discarded", |group| {
            group
                .with_link_phase_change(LinkPhaseChange::AlwaysDense)
                .with_link_creation_order(CreationOrder::Indexed);
        })
        .unwrap();
    file.discard_staged_edits().unwrap();
    assert!(!file.has_staged_edits());

    file.root().create_group("discarded").unwrap();

    file.root()
        .create_group_with("preserved", |group| {
            group
                .with_link_phase_change(preserved_phase)
                .with_link_creation_order(CreationOrder::Tracked);
        })
        .unwrap();
    file.root().create_group("preserved").unwrap();

    let err = file
        .root()
        .create_group_with("preserved", |group| {
            group
                .with_link_phase_change(LinkPhaseChange::AlwaysDense)
                .with_link_creation_order(CreationOrder::Untracked);
            group.create_dataset("", |dataset| {
                dataset.with_data::<i32>(&[0]);
            });
        })
        .unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "a write needs a link name, and this path holds none"
    );

    file.root()
        .create_group_with("overridden", |group| {
            group
                .with_link_phase_change(preserved_phase)
                .with_link_creation_order(CreationOrder::Tracked);
        })
        .unwrap();
    file.root()
        .create_group_with("overridden", |group| {
            group.with_link_phase_change(override_phase);
        })
        .unwrap();

    file.root().delete("replaced").unwrap();
    file.root()
        .create_group_with("replaced", |group| {
            group
                .with_link_phase_change(COMPACT_LIMIT_TWO)
                .with_link_creation_order(CreationOrder::Tracked);
            group.create_dataset("fresh", |dataset| {
                dataset.with_data::<i32>(&[2]);
            });
        })
        .unwrap();

    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let discarded = reopened.group("discarded").unwrap();
    assert_eq!(
        discarded.link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
    assert_eq!(
        discarded.link_creation_order().unwrap(),
        CreationOrder::Untracked
    );

    let preserved = reopened.group("preserved").unwrap();
    assert_eq!(preserved.link_phase_change().unwrap(), preserved_phase);
    assert_eq!(
        preserved.link_creation_order().unwrap(),
        CreationOrder::Tracked
    );

    let overridden = reopened.group("overridden").unwrap();
    assert_eq!(overridden.link_phase_change().unwrap(), override_phase);
    assert_eq!(
        overridden.link_creation_order().unwrap(),
        CreationOrder::Tracked
    );

    let replaced = reopened.group("replaced").unwrap();
    assert_eq!(replaced.link_phase_change().unwrap(), COMPACT_LIMIT_TWO);
    assert_eq!(
        replaced.link_creation_order().unwrap(),
        CreationOrder::Tracked
    );
    assert_eq!(
        creation_order_pairs(&replaced),
        vec![("fresh".into(), Some(0))]
    );

    drop((discarded, preserved, overridden, replaced));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
fn staged_group_properties_work_across_offset_and_length_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("widths.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_offset_width(offsets)
            .with_length_width(lengths),
    );
    builder.write(&path).unwrap();

    stage_and_verify_configured_group(&path, SuperblockVersion::Three);
    dir.close().unwrap();
}

#[rstest]
#[case::v18_v2_superblock(
    FileCreateProperties::new().with_libver_bounds(LibVer::Earliest, LibVer::V18),
    SuperblockVersion::Two
)]
#[case::v110_v3_superblock(
    FileCreateProperties::new().with_libver_bounds(LibVer::V110, LibVer::V110),
    SuperblockVersion::Three
)]
#[case::fsm_aggr_non_persistent(
    FileCreateProperties::new()
        .with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(false).build()),
    SuperblockVersion::Three
)]
#[case::fsm_aggr_persistent(
    FileCreateProperties::new()
        .with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true).build()),
    SuperblockVersion::Three
)]
#[case::page_non_persistent(
    FileCreateProperties::new()
        .with_file_space_settings(FileSpaceSettings::page().with_persistence(false).build()),
    SuperblockVersion::Three
)]
#[case::page_persistent(
    FileCreateProperties::new()
        .with_file_space_settings(FileSpaceSettings::page().with_persistence(true).build()),
    SuperblockVersion::Three
)]
fn staged_group_properties_work_across_libver_bounds_and_file_space_settings(
    #[case] properties: FileCreateProperties,
    #[case] expected_superblock: SuperblockVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strategy.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.write(&path).unwrap();

    stage_and_verify_configured_group(&path, expected_superblock);
    dir.close().unwrap();
}

fn stage_and_verify_configured_group(path: &Path, expected_superblock: SuperblockVersion) {
    let file = session::open_rw(path).unwrap();
    file.root()
        .create_group_with("configured", |group| {
            group
                .with_link_phase_change(LinkPhaseChange::AlwaysDense)
                .with_link_creation_order(CreationOrder::Indexed);
            group.create_soft_link("z_soft", SoftLink::new("/configured/a_ds").unwrap());
            group.create_group("m_sub");
            group.create_dataset("a_ds", |dataset| {
                dataset.with_data::<i32>(&[7, 8]);
            });
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let bytes = fs::read(path).unwrap();
    let storage = storage::group_link_storage(&bytes, "configured");
    assert!(storage.info().fractal_heap_address().is_some());
    assert!(
        storage
            .info()
            .creation_order_index()
            .defined_address()
            .is_some()
    );

    let reopened = File::open(path).unwrap();
    assert_eq!(reopened.superblock().version(), expected_superblock);
    let configured = reopened.group("configured").unwrap();
    assert_eq!(
        configured.link_phase_change().unwrap(),
        LinkPhaseChange::AlwaysDense
    );
    assert_eq!(
        configured.link_creation_order().unwrap(),
        CreationOrder::Indexed
    );
    assert_eq!(
        creation_order_pairs(&configured),
        vec![
            ("z_soft".into(), Some(0)),
            ("m_sub".into(), Some(1)),
            ("a_ds".into(), Some(2)),
        ]
    );
    assert_eq!(
        configured
            .link("z_soft")
            .unwrap()
            .expect("soft link exists")
            .target(),
        &LinkTarget::Soft(SoftLink::new("/configured/a_ds").unwrap())
    );
    assert_eq!(
        configured.dataset("a_ds").unwrap().read::<i32>().unwrap(),
        [7, 8]
    );
    drop(configured);
    reopened.close().unwrap();
}

fn native_order_pairs(group: &Group) -> Vec<(String, Option<u64>)> {
    group
        .links()
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect()
}

fn creation_order_pairs(group: &Group) -> Vec<(String, Option<u64>)> {
    group
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect()
}

const COMPACT_LIMIT_TWO: LinkPhaseChange = LinkPhaseChange::from_constants::<2, 1>();
const ONE_WAY_LIMIT_TWO: LinkPhaseChange = LinkPhaseChange::from_constants::<2, 0>();

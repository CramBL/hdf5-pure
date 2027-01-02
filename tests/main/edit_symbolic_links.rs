use std::fs;

use hdf5_pure::{
    CreationOrder, Datatype, Error, ExternalLink, File, FileBuilder, FileCreateProperties,
    FileSpaceSettings, FormatError, IterationOrder, LengthWidth, LibVer, Link, LinkPhaseChange,
    LinkTarget, Object, OffsetWidth, SoftLink, SuperblockVersion,
};
use rstest::rstest;
use test_util::group_info::GroupInfo as WireGroupInfo;
use test_util::image::Image;
use test_util::legacy;
use test_util::link_info::{Body as LinkInfoBody, CreationIndex, Width as LinkInfoWidth};
use test_util::link_message::SymbolicLink;
use test_util::object_header::v2::Header as V2ObjectHeader;
use test_util::object_header::{Message, MessageType as WireMessageType};
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::widths::Widths;

#[test]
fn in_place_soft_and_external_links_commit_via_group_and_staged_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in-place.h5");

    let mut builder = FileBuilder::new();
    builder.create_dataset("root_value").with_data::<i32>(&[11]);
    builder
        .create_group("VTKHDF")
        .create_group("geometry")
        .create_dataset("points")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    builder.create_group("existing");
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    root.create_soft_link("root_rel", SoftLink::new("root_value").unwrap())
        .unwrap();
    root.create_soft_link("existing/to_root", SoftLink::new("/root_value").unwrap())
        .unwrap();
    root.create_external_link(
        "existing/ext_ds",
        ExternalLink::new("sibling.h5", "/data/values").unwrap(),
    )
    .unwrap();
    let existing = file.group("existing").unwrap();
    existing
        .create_soft_link(
            "/abs_from_child",
            SoftLink::new("/VTKHDF/geometry").unwrap(),
        )
        .unwrap();
    existing
        .create_external_link(
            "/abs_ext",
            ExternalLink::new("other.h5", "/target").unwrap(),
        )
        .unwrap();

    root.create_group_with("Assembly", |group| {
        group.create_soft_link("geometry", SoftLink::new("/VTKHDF/geometry").unwrap());
        group.create_soft_link("dangling", SoftLink::new("/missing/target").unwrap());
        group.create_external_link("ext_group", ExternalLink::new("peer.h5", "/mesh").unwrap());
        group.create_group_with("sub", |sub| {
            sub.create_soft_link("up", SoftLink::new("/VTKHDF/geometry/points").unwrap());
            sub.create_soft_link("/from_staged_abs", SoftLink::new("root_value").unwrap());
        });
    })
    .unwrap();

    assert!(file.has_staged_edits());
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    drop((existing, root));
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("root_rel").unwrap().read::<i32>().unwrap(),
        [11]
    );
    assert_eq!(
        reopened
            .dataset("existing/to_root")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11]
    );
    assert_eq!(
        reopened
            .dataset("abs_from_child/points")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );
    assert_eq!(
        reopened
            .dataset("Assembly/geometry/points")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );
    assert_eq!(
        reopened
            .dataset("Assembly/sub/up")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );
    assert_eq!(
        reopened
            .dataset("from_staged_abs")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11]
    );
    assert_eq!(
        reopened
            .group("existing")
            .unwrap()
            .link("ext_ds")
            .unwrap()
            .unwrap()
            .target(),
        &LinkTarget::External(ExternalLink::new("sibling.h5", "/data/values").unwrap())
    );
    assert_eq!(
        reopened.root().link("abs_ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/target").unwrap())
    );
    assert_eq!(
        reopened
            .group("Assembly")
            .unwrap()
            .link("ext_group")
            .unwrap()
            .unwrap()
            .target(),
        &LinkTarget::External(ExternalLink::new("peer.h5", "/mesh").unwrap())
    );
    let Error::Format(FormatError::DanglingSoftLink {
        path: err_path,
        target,
    }) = reopened.dataset("Assembly/dangling").unwrap_err()
    else {
        panic!("expected DanglingSoftLink");
    };
    assert_eq!(err_path, "Assembly/dangling");
    assert_eq!(target, "/missing/target");
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn staged_symbolic_links_are_visible_in_link_queries_and_blocked_from_object_opens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("visibility.h5");

    let mut builder = FileBuilder::new();
    builder.create_dataset("keep_ds").with_data::<i32>(&[1]);
    builder.create_dataset("replace_ds").with_data::<i32>(&[2]);
    builder.create_group_with("replace_grp", |group| {
        group.create_dataset("child").with_data::<i32>(&[3]);
    });
    builder.commit_datatype("replace_dt", Datatype::i32());
    builder.create_group("ref_target");
    builder
        .create_dataset("refs")
        .with_path_references(&["ref_target"]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    let mut before_iter = root.links().unwrap();
    let soft_target = SoftLink::new("/keep_ds").unwrap();
    let ext_target = ExternalLink::new("ext.h5", "/v").unwrap();
    root.create_soft_link("new_soft", soft_target.clone())
        .unwrap();
    let invalid_err = before_iter.next().unwrap().unwrap_err();
    assert!(
        matches!(invalid_err, Error::IteratorInvalidated),
        "{invalid_err:?}"
    );
    drop(before_iter);

    root.create_external_link("new_ext", ext_target.clone())
        .unwrap();
    root.delete("replace_ds").unwrap();
    root.create_soft_link("replace_ds", soft_target.clone())
        .unwrap();
    root.delete("replace_grp").unwrap();
    root.create_external_link("replace_grp", ext_target.clone())
        .unwrap();
    root.delete("replace_dt").unwrap();
    root.create_soft_link("replace_dt", soft_target.clone())
        .unwrap();

    let staged_group = root
        .create_group_with("fresh", |group| {
            group.create_soft_link("s", SoftLink::new("/keep_ds").unwrap());
            group.create_external_link("e", ExternalLink::new("f.h5", "/x").unwrap());
        })
        .unwrap();

    root.create_soft_link("ref_target/sym", soft_target.clone())
        .unwrap();

    assert_eq!(
        root.link("new_soft").unwrap().unwrap().target(),
        &LinkTarget::Soft(soft_target.clone())
    );
    assert_eq!(
        root.link("new_ext").unwrap().unwrap().target(),
        &LinkTarget::External(ext_target.clone())
    );
    assert_eq!(
        root.link("replace_ds").unwrap().unwrap().target(),
        &LinkTarget::Soft(soft_target.clone())
    );
    assert_eq!(
        root.link("replace_grp").unwrap().unwrap().target(),
        &LinkTarget::External(ext_target.clone())
    );
    assert_eq!(
        staged_group.link("s").unwrap().unwrap().target(),
        &LinkTarget::Soft(soft_target.clone())
    );
    assert_eq!(
        staged_group.link("e").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("f.h5", "/x").unwrap())
    );

    let root_by_name: Vec<(String, LinkTarget)> = root
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|item| {
            let link = item.unwrap();
            (link.name().as_str().unwrap().to_owned(), link.into_target())
        })
        .collect();
    assert_eq!(
        root_by_name,
        vec![
            ("fresh".into(), LinkTarget::Hard),
            ("keep_ds".into(), LinkTarget::Hard),
            ("new_ext".into(), LinkTarget::External(ext_target.clone())),
            ("new_soft".into(), LinkTarget::Soft(soft_target.clone())),
            ("ref_target".into(), LinkTarget::Hard),
            ("refs".into(), LinkTarget::Hard),
            ("replace_ds".into(), LinkTarget::Soft(soft_target.clone())),
            ("replace_dt".into(), LinkTarget::Soft(soft_target.clone())),
            (
                "replace_grp".into(),
                LinkTarget::External(ext_target.clone()),
            ),
        ]
    );

    let staged_by_name: Vec<(String, LinkTarget)> = staged_group
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|item| {
            let link = item.unwrap();
            (link.name().as_str().unwrap().to_owned(), link.into_target())
        })
        .collect();
    assert_eq!(
        staged_by_name,
        vec![
            (
                "e".into(),
                LinkTarget::External(ExternalLink::new("f.h5", "/x").unwrap()),
            ),
            ("s".into(), LinkTarget::Soft(soft_target.clone())),
        ]
    );

    let refs = file.dataset("refs").unwrap();
    let Object::Group(ref_group) = refs.dereference().unwrap().into_iter().next().unwrap() else {
        panic!("expected Group from object reference");
    };
    assert_eq!(
        ref_group.link("sym").unwrap().unwrap().target(),
        &LinkTarget::Soft(soft_target.clone())
    );
    let ref_links: Vec<Link> = ref_group
        .links()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(ref_links.len(), 1);
    assert_eq!(ref_links[0].name().as_str(), Ok("sym"));
    assert_eq!(ref_links[0].target(), &LinkTarget::Soft(soft_target));
    assert!(ref_group.datasets().unwrap().is_empty());
    assert!(ref_group.groups().unwrap().is_empty());
    drop((ref_group, refs));

    let mut datasets = root.datasets().unwrap();
    datasets.sort();
    assert_eq!(datasets, vec!["keep_ds", "refs"]);
    let mut groups = root.groups().unwrap();
    groups.sort();
    assert_eq!(groups, vec!["fresh", "ref_target"]);
    assert!(root.named_datatypes().unwrap().is_empty());
    assert!(staged_group.datasets().unwrap().is_empty());
    assert!(staged_group.groups().unwrap().is_empty());
    assert!(staged_group.named_datatypes().unwrap().is_empty());

    for sym in [
        "new_soft",
        "new_ext",
        "replace_ds",
        "replace_grp",
        "replace_dt",
    ] {
        assert_not_committed(file.dataset(sym).err().unwrap(), sym);
        assert_not_committed(file.group(sym).err().unwrap(), sym);
        assert_not_committed(file.object(sym).err().unwrap(), sym);
        assert_not_committed(root.dataset(sym).err().unwrap(), sym);
        assert_not_committed(root.group(sym).err().unwrap(), sym);
        assert_not_committed(root.object(sym).err().unwrap(), sym);
        assert_not_committed(root.named_datatype(sym).unwrap_err(), sym);
    }
    assert_not_committed(
        file.dataset("replace_grp/child").err().unwrap(),
        "replace_grp",
    );
    assert_not_committed(root.dataset("new_soft/child").err().unwrap(), "new_soft");

    let mut while_staged_iter = root.links().unwrap();
    file.discard_staged_edits().unwrap();
    let discarded_iter_err = while_staged_iter.next().unwrap().unwrap_err();
    assert!(
        matches!(discarded_iter_err, Error::IteratorInvalidated),
        "{discarded_iter_err:?}"
    );
    drop((while_staged_iter, staged_group, root));
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn dense_transitions_reversions_and_creation_order_counters_persist_for_symbolic_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense-corder.h5");

    let mut builder = FileBuilder::new();
    builder.create_group_with("transition", |group| {
        for i in 0..7 {
            group
                .create_dataset(&format!("d{i}"))
                .with_data::<i32>(&[i]);
        }
    });
    builder.create_group_with("tracked", |group| {
        group.with_link_creation_order(CreationOrder::Tracked);
        group.create_dataset("first").with_data::<i32>(&[1]);
    });
    builder.create_group_with("indexed_dense", |group| {
        group
            .with_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_link_creation_order(CreationOrder::Indexed);
        group.create_dataset("first").with_data::<i32>(&[10]);
    });
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let transition = file.group("transition").unwrap();
    transition
        .create_soft_link("s0", SoftLink::new("d0").unwrap())
        .unwrap();
    transition
        .create_external_link("e0", ExternalLink::new("other.h5", "/a").unwrap())
        .unwrap();

    let tracked = file.group("tracked").unwrap();
    tracked
        .create_soft_link("s_one", SoftLink::new("first").unwrap())
        .unwrap();
    tracked
        .create_external_link("e_two", ExternalLink::new("other.h5", "/b").unwrap())
        .unwrap();

    let indexed = file.group("indexed_dense").unwrap();
    indexed
        .create_soft_link("s_one", SoftLink::new("first").unwrap())
        .unwrap();
    indexed
        .create_external_link("e_two", ExternalLink::new("other.h5", "/c").unwrap())
        .unwrap();
    file.commit().unwrap();

    for i in 1..6 {
        transition.delete(&format!("d{i}")).unwrap();
    }
    transition
        .create_soft_link("s1", SoftLink::new("d0").unwrap())
        .unwrap();
    tracked
        .create_soft_link("s_three", SoftLink::new("first").unwrap())
        .unwrap();
    indexed
        .create_soft_link("s_three", SoftLink::new("first").unwrap())
        .unwrap();
    file.commit().unwrap();
    drop((transition, tracked, indexed));
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let transition = reopened.group("transition").unwrap();
    let mut names: Vec<String> = transition
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    names.sort();
    assert_eq!(names, vec!["d0", "d6", "e0", "s0", "s1"]);
    assert_eq!(
        transition.dataset("s1").unwrap().read::<i32>().unwrap(),
        [0]
    );

    for (group_name, expected_ext) in [("tracked", "/b"), ("indexed_dense", "/c")] {
        let group = reopened.group(group_name).unwrap();
        let ordered: Vec<(String, Option<u64>, LinkTarget)> = group
            .links_in_order(IterationOrder::CreationOrder)
            .unwrap()
            .map(|item| {
                let link = item.unwrap();
                (
                    link.name().as_str().unwrap().to_owned(),
                    link.creation_order(),
                    link.into_target(),
                )
            })
            .collect();
        assert_eq!(
            ordered,
            vec![
                ("first".into(), Some(0), LinkTarget::Hard),
                (
                    "s_one".into(),
                    Some(1),
                    LinkTarget::Soft(SoftLink::new("first").unwrap()),
                ),
                (
                    "e_two".into(),
                    Some(2),
                    LinkTarget::External(ExternalLink::new("other.h5", expected_ext).unwrap()),
                ),
                (
                    "s_three".into(),
                    Some(3),
                    LinkTarget::Soft(SoftLink::new("first").unwrap()),
                ),
            ]
        );
    }
    drop(transition);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn symbol_table_group_converts_and_stores_symbolic_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy-sym.h5");
    fs::write(&path, legacy::nested_groups()).unwrap();

    let file = File::open_rw(&path).unwrap();
    let group_a = file.group("a").unwrap();
    group_a
        .create_soft_link("soft_b", SoftLink::new("b").unwrap())
        .unwrap();
    group_a
        .create_external_link("ext_x", ExternalLink::new("other.h5", "/x").unwrap())
        .unwrap();
    file.commit().unwrap();
    drop(group_a);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let group_a = reopened.group("a").unwrap();
    assert_eq!(
        group_a.link("soft_b").unwrap().unwrap().target(),
        &LinkTarget::Soft(SoftLink::new("b").unwrap())
    );
    assert_eq!(
        group_a.link("ext_x").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/x").unwrap())
    );
    assert_eq!(
        reopened.group("a/soft_b").unwrap().groups().unwrap(),
        vec!["c"]
    );
    drop(group_a);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn deleting_and_replacing_committed_symbolic_links_preserves_target_objects() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete-replace-sym.h5");

    let mut builder = FileBuilder::new();
    builder.create_dataset("data").with_data::<i32>(&[7, 8, 9]);
    builder.create_soft_link("del_soft", SoftLink::new("/data").unwrap());
    builder.create_external_link("del_ext", ExternalLink::new("a.h5", "/x").unwrap());
    builder.create_soft_link("rep_soft", SoftLink::new("/data").unwrap());
    builder.create_external_link("rep_ext", ExternalLink::new("a.h5", "/y").unwrap());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    root.delete("del_soft").unwrap();
    root.delete("del_ext").unwrap();
    root.delete("rep_soft").unwrap();
    root.create_soft_link("rep_soft", SoftLink::new("data").unwrap())
        .unwrap();
    root.delete("rep_ext").unwrap();
    root.create_dataset("rep_ext", |ds| {
        ds.with_data::<i32>(&[99]);
    })
    .unwrap();
    file.commit().unwrap();
    drop(root);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert!(reopened.root().link("del_soft").unwrap().is_none());
    assert!(reopened.root().link("del_ext").unwrap().is_none());
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        [7, 8, 9]
    );
    assert_eq!(
        reopened.dataset("rep_soft").unwrap().read::<i32>().unwrap(),
        [7, 8, 9]
    );
    assert_eq!(
        reopened.dataset("rep_ext").unwrap().read::<i32>().unwrap(),
        [99]
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn staged_group_atomic_rollback_and_errors_for_symbolic_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("errors.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V110);
    builder.create_dataset("existing").with_data::<i32>(&[1]);
    builder.create_group("ref_grp");
    builder
        .create_dataset("refs")
        .with_path_references(&["ref_grp"]);
    builder.write(&path).unwrap();

    let ro = File::open(&path).unwrap();
    assert!(matches!(
        ro.root()
            .create_soft_link("s", SoftLink::new("/existing").unwrap()),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(
        ro.root()
            .create_external_link("e", ExternalLink::new("f.h5", "/d").unwrap()),
        Err(Error::ReadOnly)
    ));
    ro.close().unwrap();

    let swmr_writer = File::open_swmr_writer(&path).unwrap();
    assert!(matches!(
        swmr_writer
            .root()
            .create_soft_link("s", SoftLink::new("/existing").unwrap()),
        Err(Error::SwmrStagedUnsupported)
    ));
    swmr_writer.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    let refs = file.dataset("refs").unwrap();
    let Object::Group(ref_grp) = refs.dereference().unwrap().into_iter().next().unwrap() else {
        panic!("expected Group");
    };
    assert!(matches!(
        ref_grp.create_soft_link("s", SoftLink::new("/existing").unwrap()),
        Err(Error::ReadOnly)
    ));
    drop((ref_grp, refs));

    for bad_path in ["", ".", "/"] {
        let err = root
            .create_soft_link(bad_path, SoftLink::new("/existing").unwrap())
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported("a write needs a link name, and this path holds none")
            ),
            "{err:?}"
        );
        let ext_err = root
            .create_external_link(bad_path, ExternalLink::new("f.h5", "/d").unwrap())
            .unwrap_err();
        assert!(
            matches!(
                ext_err,
                Error::EditUnsupported("a write needs a link name, and this path holds none")
            ),
            "{ext_err:?}"
        );
    }

    let nul_err = root
        .create_soft_link("bad\0name", SoftLink::new("/existing").unwrap())
        .unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(bad_name)) = &nul_err else {
        panic!("expected InvalidLinkName, got {nul_err:?}");
    };
    assert_eq!(bad_name, "bad\0name");
    let nul_ext_err = root
        .create_external_link("bad\0name", ExternalLink::new("f.h5", "/d").unwrap())
        .unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(bad_ext_name)) = &nul_ext_err else {
        panic!("expected InvalidLinkName, got {nul_ext_err:?}");
    };
    assert_eq!(bad_ext_name, "bad\0name");

    let rollback_invalid = root
        .create_group_with("rolled_back_invalid", |group| {
            group.create_soft_link("before", SoftLink::new("/existing").unwrap());
            group.create_external_link("", ExternalLink::new("f.h5", "/d").unwrap());
        })
        .unwrap_err();
    assert!(
        matches!(
            rollback_invalid,
            Error::EditUnsupported("a write needs a link name, and this path holds none")
        ),
        "{rollback_invalid:?}"
    );
    assert!(!file.has_staged_edits());

    let rollback_soft_invalid = root
        .create_group_with("rolled_back_soft_invalid", |group| {
            group.create_external_link("before", ExternalLink::new("f.h5", "/d").unwrap());
            group.create_soft_link("bad\0", SoftLink::new("/existing").unwrap());
        })
        .unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(bad_soft_name)) = &rollback_soft_invalid else {
        panic!("expected InvalidLinkName, got {rollback_soft_invalid:?}");
    };
    assert_eq!(bad_soft_name, "bad\0");
    assert!(!file.has_staged_edits());

    let rollback_collision = root
        .create_group_with("rolled_back_collision", |group| {
            group.create_soft_link("ok_link", SoftLink::new("/existing").unwrap());
            group.create_soft_link("ok_link", SoftLink::new("/other").unwrap());
        })
        .unwrap_err();
    assert!(
        matches!(
            rollback_collision,
            Error::EditUnsupported(
                "this session already stages an object with this name in the target group\n\
                 HINT: delete it to discard that creation before staging another in its place"
            )
        ),
        "{rollback_collision:?}"
    );
    assert!(!file.has_staged_edits());

    let discarded = root.create_group("temp").unwrap();
    root.delete("temp").unwrap();
    let discarded_err = discarded
        .create_soft_link("s", SoftLink::new("/existing").unwrap())
        .unwrap_err();
    assert!(
        matches!(discarded_err, Error::CreationDiscarded(ref p) if p == "temp"),
        "{discarded_err:?}"
    );
    drop(discarded);

    root.create_soft_link("missing_parent/s", SoftLink::new("/existing").unwrap())
        .unwrap();
    let missing_err = file.commit().unwrap_err();
    assert!(
        matches!(missing_err, Error::Format(FormatError::PathNotFound(ref p)) if p == "missing_parent"),
        "{missing_err:?}"
    );
    assert!(!file.has_staged_edits());

    file.close().unwrap();
    let closed_err = root
        .create_soft_link("after_close", SoftLink::new("/existing").unwrap())
        .unwrap_err();
    assert!(matches!(closed_err, Error::FileClosed), "{closed_err:?}");
    let closed_ext_err = root
        .create_external_link("after_close", ExternalLink::new("f.h5", "/d").unwrap())
        .unwrap_err();
    assert!(
        matches!(closed_ext_err, Error::FileClosed),
        "{closed_ext_err:?}"
    );
    drop(root);
    dir.close().unwrap();
}

#[rstest]
#[case::compact_soft(false, false)]
#[case::compact_external(false, true)]
#[case::dense_soft(true, false)]
#[case::dense_external(true, true)]
fn oversized_symbolic_links_fail_before_publication_without_corrupting_file(
    #[case] dense: bool,
    #[case] external: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oversized.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("keep").with_data::<i32>(&[7]);
    if dense {
        builder.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    builder.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    if external {
        let len = if dense { 5_000 } else { 65_530 };
        file.root()
            .create_external_link("big", ExternalLink::new(&"f".repeat(len), "o").unwrap())
            .unwrap();
    } else {
        let len = if dense { 5_000 } else { 65_530 };
        file.root()
            .create_soft_link("big", SoftLink::new(&"t".repeat(len)).unwrap())
            .unwrap();
    }
    let err = file.commit().unwrap_err();
    if dense {
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "a group's resulting links cannot be encoded in dense storage"
                )
            ),
            "{err:?}"
        );
    } else if external {
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "a new external link message exceeds the object-header message size limit"
                )
            ),
            "{err:?}"
        );
    } else {
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "a new soft link message exceeds the object-header message size limit"
                )
            ),
            "{err:?}"
        );
    }
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        [7]
    );
    assert!(reopened.root().link("big").unwrap().is_none());
    reopened.close().unwrap();
    assert_eq!(fs::read(&path).unwrap().len(), before.len());
    dir.close().unwrap();
}

#[rstest]
#[case::compact(LinkPhaseChange::default())]
#[case::dense(LinkPhaseChange::AlwaysDense)]
fn in_place_symbolic_links_preserve_non_utf8_raw_bytes(#[case] phase_change: LinkPhaseChange) {
    let source = File::from_bytes(build_raw_non_utf8_symbolic_links_file()).unwrap();
    let LinkTarget::Soft(raw_soft) = source
        .root()
        .link("raw_soft")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected soft link");
    };
    let LinkTarget::External(raw_ext) = source
        .root()
        .link("raw_ext")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected external link");
    };
    drop(source);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("raw-bytes.h5");
    let mut builder = FileBuilder::new();
    builder.with_root_group_link_phase_change(phase_change);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_soft_link("soft", raw_soft.clone())
        .unwrap();
    file.root()
        .create_external_link("ext", raw_ext.clone())
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().link("soft").unwrap().unwrap().target(),
        &LinkTarget::Soft(raw_soft)
    );
    assert_eq!(
        reopened.root().link("ext").unwrap().unwrap().target(),
        &LinkTarget::External(raw_ext)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::two_v18(
    OffsetWidth::Two,
    LengthWidth::Two,
    LibVer::V18,
    SuperblockVersion::Two
)]
#[case::four_v18(
    OffsetWidth::Four,
    LengthWidth::Four,
    LibVer::V18,
    SuperblockVersion::Two
)]
#[case::eight_v18(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    LibVer::V18,
    SuperblockVersion::Two
)]
#[case::two_v110(
    OffsetWidth::Two,
    LengthWidth::Two,
    LibVer::V110,
    SuperblockVersion::Three
)]
#[case::four_v110(
    OffsetWidth::Four,
    LengthWidth::Four,
    LibVer::V110,
    SuperblockVersion::Three
)]
#[case::eight_v110(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    LibVer::V110,
    SuperblockVersion::Three
)]
fn in_place_symbolic_links_work_across_widths_and_superblock_versions(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] libver: LibVer,
    #[case] expected_sb: SuperblockVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("widths.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_offset_width(offsets)
            .with_length_width(lengths)
            .with_libver_bounds(libver, libver),
    );
    builder.create_dataset("data").with_data::<i32>(&[5]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.superblock().version(), expected_sb);
    file.root()
        .create_soft_link("alias", SoftLink::new("/data").unwrap())
        .unwrap();
    file.root()
        .create_external_link("ext", ExternalLink::new("other.h5", "/data").unwrap())
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().version(), expected_sb);
    assert_eq!(
        reopened.dataset("alias").unwrap().read::<i32>().unwrap(),
        [5]
    );
    assert_eq!(
        reopened.root().link("ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/data").unwrap())
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::fsm_aggr_transient(FileSpaceSettings::fsm_aggr().with_persistence(false).build())]
#[case::fsm_aggr_persistent(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::page_transient(FileSpaceSettings::page().with_persistence(false).build())]
#[case::page_persistent(FileSpaceSettings::page().with_persistence(true).build())]
fn in_place_symbolic_links_work_across_file_space_strategies(#[case] settings: FileSpaceSettings) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("space.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_libver_bounds(LibVer::V110, LibVer::V110)
            .with_file_space_settings(settings),
    );
    builder.create_dataset("data").with_data::<i32>(&[1, 2]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_soft_link("soft", SoftLink::new("/data").unwrap())
        .unwrap();
    file.root()
        .create_external_link("ext", ExternalLink::new("peer.h5", "/d").unwrap())
        .unwrap();
    file.root()
        .create_group_with("dense_sub", |group| {
            for i in 0..9 {
                group.create_soft_link(&format!("s{i}"), SoftLink::new("/data").unwrap());
            }
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("soft").unwrap().read::<i32>().unwrap(),
        [1, 2]
    );
    assert_eq!(
        reopened
            .dataset("dense_sub/s8")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2]
    );
    assert_eq!(
        reopened.root().link("ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("peer.h5", "/d").unwrap())
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

fn assert_not_committed(err: Error, expected_path: &str) {
    let Error::NotCommitted(actual) = err else {
        panic!("expected NotCommitted({expected_path:?}), got {err:?}");
    };
    assert_eq!(actual, expected_path);
}

fn build_raw_non_utf8_symbolic_links_file() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 48]);
    let root_header = V2ObjectHeader::new()
        .message(Message::new(
            WireMessageType::LINK_INFO,
            &LinkInfoBody::new(
                LinkInfoWidth::Eight,
                None,
                None,
                None,
                CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ))
        .message(Message::new(
            WireMessageType::GROUP_INFO,
            &WireGroupInfo {
                phase_change: None,
                estimates: None,
            }
            .build(),
        ))
        .message(Message::new(
            WireMessageType::LINK,
            &SymbolicLink::soft_bytes("raw_soft", b"/dir/\xff/leaf").build(),
        ))
        .message(Message::new(
            WireMessageType::LINK,
            &SymbolicLink::external_bytes("raw_ext", b"file_\xfe.h5", b"/obj/\xff").build(),
        ))
        .build();
    let root_addr = image.append(&root_header) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    image.build()
}

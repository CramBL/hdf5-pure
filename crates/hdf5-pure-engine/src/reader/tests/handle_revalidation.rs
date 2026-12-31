use super::super::*;
use super::support;
use crate::FileBuilder;
use crate::reader::test_util as reader_test_util;

// -----------------------------------------------------------------------
// Handle re-validation across an edit (issue #351)
// -----------------------------------------------------------------------

/// Writes two chunked datasets with partial tails, a contiguous dataset, and a subgroup.
fn revalidation_fixture(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    for ds in ["log", "other"] {
        b.create_dataset(ds)
            .with_data::<i32>(&[0, 1])
            .with_shape(&[2])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
    }
    b.create_dataset("plain").with_data::<i32>(&[7, 8, 9]);
    let g = b.create_group("g");
    b.add_group(g.finish());
    b.write(path).unwrap();
}

#[test]
fn a_handle_follows_its_object_across_a_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("follow.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let mut ds = file.dataset("plain").unwrap();
    let group = file.group("g").unwrap();

    // The attribute and child edits relocate both object headers.
    ds.set_attr("units", AttrValue::AsciiString("m".into()))
        .unwrap();
    group
        .create_dataset("child", |b| {
            b.with_data::<i32>(&[4, 5]);
        })
        .unwrap();
    file.commit().unwrap();

    assert_eq!(
        support::format_attrs(ds.attrs()),
        vec![r#"units=AsciiString("m")"#.to_owned()],
        "the dataset handle must report the attribute the commit added"
    );
    assert_eq!(
        group.datasets().unwrap(),
        vec!["child".to_owned()],
        "the group handle must report the child the commit added"
    );
    assert_eq!(ds.read::<i32>().unwrap(), vec![7, 8, 9]);
    assert_eq!(
        group.dataset("child").unwrap().read::<i32>().unwrap(),
        vec![4, 5]
    );
    drop(group);
    drop(ds);
    file.close().unwrap();
}

// The appended elements share a chunk with the reader's cached values.
#[test]
fn an_append_through_one_handle_is_what_another_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two_handles.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let reader = file.dataset("log").unwrap();
    let mut writer = file.dataset("log").unwrap();

    assert_eq!(reader.read::<i32>().unwrap(), vec![0, 1]);
    assert!(
        reader.chunk_cache_stats().cached_chunks() > 0,
        "the read must leave the partial trailing chunk cached, or this \
         test cannot tell a retained chunk from a re-read one"
    );

    writer.append(&[2i32, 3]).unwrap();

    assert_eq!(
        reader.chunk_cache_stats().cached_chunks(),
        0,
        "the snapshot must report what the cache holds for a read, and the \
         append left it holding nothing a read will be served"
    );
    assert_eq!(reader.shape().unwrap(), vec![4]);
    assert_eq!(reader.read::<i32>().unwrap(), vec![0, 1, 2, 3]);
    drop(writer);
    drop(reader);
    file.close().unwrap();
}

// Cloned handles share their chunk cache.
#[test]
fn a_clone_is_a_second_handle_to_the_same_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clone.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let mut ds = file.dataset("log").unwrap();
    let copy = ds.clone();
    let root = file.root();
    let root_copy = root.clone();

    assert_eq!(copy.read::<i32>().unwrap(), vec![0, 1]);
    assert!(copy.chunk_cache_stats().cached_chunks() > 0);
    assert_eq!(
        ds.chunk_cache_stats().cached_chunks(),
        copy.chunk_cache_stats().cached_chunks(),
        "clones share one cache: a chunk read through either is warm for both"
    );

    ds.append(&[2i32, 3]).unwrap();
    assert_eq!(copy.read::<i32>().unwrap(), vec![0, 1, 2, 3]);

    root.create_group("later").unwrap();
    file.commit().unwrap();
    assert!(
        root_copy.groups().unwrap().contains(&"later".to_owned()),
        "a cloned group handle follows its group across a commit too"
    );
    drop(root_copy);
    drop(root);
    drop(copy);
    drop(ds);
    file.close().unwrap();
}

#[test]
fn a_handle_to_a_deleted_object_refuses_rather_than_reading_what_it_left() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deleted.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let ds = file.dataset("plain").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![7, 8, 9]);

    file.root().delete("plain").unwrap();
    file.commit().unwrap();

    assert!(
        matches!(
            ds.read::<i32>(),
            Err(Error::Format(FormatError::PathNotFound(ref p))) if p == "plain"
        ),
        "reading a deleted dataset must fail the way opening it does, got {:?}",
        ds.read::<i32>()
    );
    drop(ds);
    file.close().unwrap();
}

#[test]
fn a_reference_handle_reads_until_a_commit_could_have_moved_its_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("by_ref.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("log")
        .with_data::<i32>(&[0, 1])
        .with_shape(&[2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    b.create_dataset("refs").with_path_references(&["log"]);
    b.write(&path).unwrap();

    let file = reader_test_util::open_rw(&path).unwrap();
    let object = file
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0);
    let Object::Dataset(ds) = object else {
        panic!("expected a dataset, got {object:?}");
    };
    let mut by_ref = *ds;
    assert_eq!(by_ref.read::<i32>().unwrap(), vec![0, 1]);

    // An in-place append rewrites the header where it stands, so the address
    // is still the object's and the handle reads its own new elements.
    by_ref.append(&[2i32, 3]).unwrap();
    assert_eq!(by_ref.read::<i32>().unwrap(), vec![0, 1, 2, 3]);

    // A commit can put the header somewhere else, and nothing on disk marks
    // the bytes it vacated as dead.
    file.root().create_group("g").unwrap();
    file.commit().unwrap();
    assert!(
        matches!(by_ref.read::<i32>(), Err(Error::StaleHandle)),
        "unexpected: {:?}",
        by_ref.read::<i32>()
    );

    // And the recovery the error names: dereference again, against the file
    // the commit left.
    let object = file
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0);
    let Object::Dataset(ds) = object else {
        panic!("expected a dataset, got {object:?}");
    };
    let fresh = *ds;
    assert_eq!(fresh.read::<i32>().unwrap(), vec![0, 1, 2, 3]);
    drop(fresh);
    drop(by_ref);
    file.close().unwrap();
}

// `Relocating` advances both revisions, `InPlace` content only, and `Nothing` neither.
#[test]
fn every_write_entry_point_declares_what_it_changes() {
    type Step = (&'static str, Change, fn(&File));

    let dir = tempfile::tempdir().unwrap();

    let steps: Vec<Step> = vec![
        ("File::sync", Change::Nothing, |f| {
            f.sync().unwrap();
        }),
        ("File::discard_staged_edits", Change::Nothing, |f| {
            f.discard_staged_edits().unwrap();
        }),
        ("Dataset::chunk_cache_stats", Change::Nothing, |f| {
            assert_eq!(
                f.dataset("log").unwrap().chunk_cache_stats(),
                ChunkCacheStats::default()
            );
        }),
        ("Dataset::reset_chunk_cache_stats", Change::Nothing, |f| {
            f.dataset("log").unwrap().reset_chunk_cache_stats();
        }),
        ("BufferedAppender::new", Change::Nothing, |f| {
            let mut ds = f.dataset("log").unwrap();
            let app = ds.buffered_appender().unwrap();
            app.discard();
        }),
        ("Dataset::append", Change::InPlace, |f| {
            f.dataset("log").unwrap().append(&[9i32]).unwrap();
        }),
        ("Dataset::append_raw", Change::InPlace, |f| {
            f.dataset("log")
                .unwrap()
                .append_raw(&7i32.to_le_bytes())
                .unwrap();
        }),
        ("BufferedAppender::flush", Change::InPlace, |f| {
            let mut ds = f.dataset("log").unwrap();
            let mut app = ds.buffered_appender().unwrap();
            app.append(&[5i32, 6, 7, 8]).unwrap();
            app.flush().unwrap();
        }),
        ("Dataset::write", Change::Relocating, |f| {
            f.dataset("plain").unwrap().write(&[1i32, 2, 3]).unwrap();
        }),
        ("Dataset::set_attr", Change::Relocating, |f| {
            f.dataset("plain")
                .unwrap()
                .set_attr("a", AttrValue::I32(1))
                .unwrap();
        }),
        ("Dataset::remove_attr", Change::Relocating, |f| {
            let mut ds = f.dataset("plain").unwrap();
            ds.set_attr("gone", AttrValue::I32(1)).unwrap();
            f.commit().unwrap();
            ds.remove_attr("gone").unwrap();
        }),
        ("Dataset::write_staged", Change::Relocating, |f| {
            f.dataset("plain")
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<i32>(&[4, 5, 6]);
                })
                .unwrap();
        }),
        ("Dataset::append_staged", Change::Relocating, |f| {
            f.dataset("log")
                .unwrap()
                .append_staged(|b| {
                    b.append::<i32>(&[3]);
                })
                .unwrap();
        }),
        ("Group::create_group", Change::Relocating, |f| {
            f.root().create_group("fresh").unwrap();
        }),
        ("Group::create_dataset", Change::Relocating, |f| {
            f.root()
                .create_dataset("made", |b| {
                    b.with_data::<i32>(&[1]);
                })
                .unwrap();
        }),
        ("Group::delete", Change::Relocating, |f| {
            f.root().delete("plain").unwrap();
        }),
        ("Group::set_attr", Change::Relocating, |f| {
            f.root().set_attr("a", AttrValue::I32(1)).unwrap();
        }),
        ("Group::remove_attr", Change::Relocating, |f| {
            f.root().set_attr("gone", AttrValue::I32(1)).unwrap();
            f.commit().unwrap();
            f.root().remove_attr("gone").unwrap();
        }),
        ("Group::create_group_with", Change::Relocating, |f| {
            f.root()
                .create_group_with("built", |g| {
                    g.set_attr("a", AttrValue::I32(1));
                })
                .unwrap();
        }),
        ("File::copy", Change::Relocating, |f| {
            f.copy("plain", "copied").unwrap();
        }),
        ("File::commit", Change::Relocating, |f| {
            f.root().create_group("committed").unwrap();
            f.commit().unwrap();
        }),
    ];

    let revisions = |f: &File| (f.inner.content_revision(), f.inner.address_revision());
    let declared = |c: Change| match c {
        Change::Relocating => "Relocating",
        Change::InPlace => "InPlace",
        Change::Nothing => "Nothing",
    };
    for (name, change, step) in steps {
        let path = dir.path().join(format!("{}.h5", name.replace("::", "_")));
        revalidation_fixture(&path);
        let file = reader_test_util::open_rw(&path).unwrap();
        let before = revisions(&file);
        step(&file);
        let after = revisions(&file);
        let observed = match (after.0 > before.0, after.1 > before.1) {
            (true, true) => "Relocating",
            (true, false) => "InPlace",
            (false, false) => "Nothing",
            (false, true) => "an address move with no content change",
        };
        assert_eq!(
            observed,
            declared(change),
            "{name} is declared here as one thing and behaves as another \
             ({before:?} -> {after:?})"
        );
        file.close().unwrap();
    }

    // `close` consumes the file, so it cannot be a row above. It is one
    // operation: the commit it makes, which relocates like any other, and
    // the teardown, which re-homes free space and releases status flags
    // where they stand. Both counters therefore move once.
    let path = dir.path().join("File_close_weak.h5");
    revalidation_fixture(&path);
    let file = reader_test_util::open_rw(&path).unwrap();
    let before = revisions(&file);
    let by_path = file.dataset("plain").unwrap();
    let by_ref = {
        let mut b = FileBuilder::new();
        b.create_dataset("d").with_data::<i32>(&[1, 2]);
        b.create_dataset("refs").with_path_references(&["d"]);
        let refs_path = dir.path().join("File_close_weak_refs.h5");
        b.write(&refs_path).unwrap();
        let refs = reader_test_util::open_rw(&refs_path).unwrap();
        let object = refs
            .dataset("refs")
            .unwrap()
            .dereference()
            .unwrap()
            .remove(0);
        let Object::Dataset(ds) = object else {
            panic!("expected a dataset, got {object:?}");
        };
        let handle = *ds;
        refs.close_weak().unwrap();
        handle
    };
    let inner = Arc::clone(&file.inner);
    file.close_weak().unwrap();
    let after = (inner.content_revision(), inner.address_revision());
    assert_eq!(
        (after.0 - before.0, after.1 - before.1),
        (1, 1),
        "File::close_weak is one Relocating operation"
    );
    assert_eq!(
        by_path.read::<i32>().unwrap(),
        vec![7, 8, 9],
        "`close_weak` keeps reads through surviving handles working"
    );
    assert!(
        matches!(by_ref.read::<i32>(), Err(Error::StaleHandle)),
        "the one handle that cannot follow the commit `close_weak` makes: {:?}",
        by_ref.read::<i32>()
    );

    let strong_path = dir.path().join("File_close.h5");
    revalidation_fixture(&strong_path);
    let strong_file = reader_test_util::open_rw(&strong_path).unwrap();
    let strong_before = revisions(&strong_file);
    let strong_by_path = strong_file.dataset("plain").unwrap();
    let strong_by_ref = {
        let mut b = FileBuilder::new();
        b.create_dataset("d").with_data::<i32>(&[1, 2]);
        b.create_dataset("refs").with_path_references(&["d"]);
        let refs_path = dir.path().join("File_close_refs.h5");
        b.write(&refs_path).unwrap();
        let refs = reader_test_util::open_rw(&refs_path).unwrap();
        let object = refs
            .dataset("refs")
            .unwrap()
            .dereference()
            .unwrap()
            .remove(0);
        let Object::Dataset(ds) = object else {
            panic!("expected a dataset, got {object:?}");
        };
        let handle = *ds;
        refs.close().unwrap();
        handle
    };
    let strong_inner = Arc::clone(&strong_file.inner);
    strong_file.close().unwrap();
    let strong_after = (
        strong_inner.content_revision(),
        strong_inner.address_revision(),
    );
    assert_eq!(
        (
            strong_after.0 - strong_before.0,
            strong_after.1 - strong_before.1
        ),
        (1, 1),
        "File::close is one Relocating operation"
    );
    assert!(
        matches!(strong_by_path.read::<i32>(), Err(Error::FileClosed)),
        "{:?}",
        strong_by_path.read::<i32>()
    );
    assert!(
        matches!(strong_by_ref.read::<i32>(), Err(Error::FileClosed)),
        "{:?}",
        strong_by_ref.read::<i32>()
    );
}

#[rstest::rstest]
#[case::same_dataset(|file: &File| { file.dataset("log").unwrap().append(&[9i32]).unwrap(); }, &[0, 1, 9])]
#[case::other_dataset(|file: &File| { file.dataset("other").unwrap().append(&[9i32]).unwrap(); }, &[0, 1])]
#[case::sync(|file: &File| { file.sync().unwrap(); }, &[0, 1])]
fn an_edit_that_moves_no_header_leaves_a_reference_handle_reading(
    #[case] edit: fn(&File),
    #[case] expected: &[i32],
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reference.h5");
    let mut b = FileBuilder::new();
    for ds in ["log", "other"] {
        b.create_dataset(ds)
            .with_data::<i32>(&[0, 1])
            .with_shape(&[2])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
    }
    b.create_dataset("refs").with_path_references(&["log"]);
    b.write(&path).unwrap();

    let file = reader_test_util::open_rw(&path).unwrap();
    let object = file
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0);
    let Object::Dataset(ds) = object else {
        panic!("expected a dataset, got {object:?}");
    };
    let by_ref = *ds;
    assert_eq!(by_ref.read::<i32>().unwrap(), vec![0, 1], "before the edit");
    edit(&file);
    assert_eq!(by_ref.read::<i32>().unwrap(), expected);
    drop(by_ref);
    file.close().unwrap();
}

#[test]
fn a_handle_whose_path_becomes_a_group_keeps_refusing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replaced.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let ds = file.dataset("plain").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![7, 8, 9]);

    file.root().delete("plain").unwrap();
    file.root()
        .create_group_with("plain", |g| {
            g.set_attr("i_am_a_group", AttrValue::I32(42));
        })
        .unwrap();
    file.commit().unwrap();

    for call in 1..=3 {
        assert!(
            matches!(ds.attrs(), Err(Error::NotADataset(ref p)) if p == "plain"),
            "call {call} answered {:?}",
            ds.attrs()
        );
        assert!(matches!(ds.read::<i32>(), Err(Error::NotADataset(ref path)) if path == "plain"));
        assert!(matches!(ds.shape(), Err(Error::NotADataset(ref path)) if path == "plain"));
    }
    drop(ds);
    file.close().unwrap();
}

#[test]
fn reading_never_moves_the_file_on() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("readonly.h5");
    revalidation_fixture(&path);

    let file = File::open(&path).unwrap();
    assert_eq!(
        support::read_everything(&file),
        [
            r#"root groups: Ok(["g"])"#,
            r#"root datasets: Ok(["log", "other", "plain"])"#,
            "root attrs: []",
            "plain: shape Ok([3])",
            "plain: attrs []",
            "plain: all Ok([7, 8, 9])",
            "plain: rows Ok([8, 9])",
            "plain: raw rows Ok([7, 0, 0, 0])",
            "g/nested: error HDF5 format error: path not found: \"g/nested\"",
            "many_attrs: error HDF5 format error: path not found: \"many_attrs\"",
            "missing: error HDF5 format error: path not found: \"missing\"",
            "g/missing: error HDF5 format error: path not found: \"g/missing\"",
            "plain/nope: error not a group: \"plain\"",
        ]
    );
    let ds = file.dataset("log").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![0, 1]);
    assert!(ds.attrs().unwrap().is_empty());
    assert_eq!(
        ds.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::ExtensibleArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert_eq!(file.root().groups().unwrap(), vec!["g"]);
    assert_eq!(
        (file.inner.content_revision(), file.inner.address_revision()),
        (0, 0),
        "a read must not tell every handle its memo has expired"
    );
}

#[test]
fn a_group_handle_whose_path_becomes_a_dataset_keeps_refusing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replaced_group.h5");
    revalidation_fixture(&path);

    let file = reader_test_util::open_rw(&path).unwrap();
    let group = file.group("g").unwrap();
    assert!(group.datasets().unwrap().is_empty());

    file.root().delete("g").unwrap();
    file.root()
        .create_dataset("g", |b| {
            b.with_data::<i32>(&[7]);
        })
        .unwrap();
    file.commit().unwrap();

    for call in 1..=3 {
        assert!(
            matches!(group.attrs(), Err(Error::NotAGroup(ref p)) if p == "g"),
            "call {call} answered {:?}",
            group.attrs()
        );
    }
    assert!(matches!(group.datasets(), Err(Error::NotAGroup(ref path)) if path == "g"));
    assert!(matches!(group.groups(), Err(Error::NotAGroup(ref path)) if path == "g"));
    assert!(matches!(
        group.dataset("anything"),
        Err(Error::NotAGroup(ref path)) if path == "g"
    ));

    // The path still names something, and that something still opens as
    // what it now is.
    assert_eq!(file.dataset("g").unwrap().read::<i32>().unwrap(), vec![7]);
    drop(group);
    file.close().unwrap();
}

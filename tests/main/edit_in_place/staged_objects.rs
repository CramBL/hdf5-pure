use core::num::NonZeroU32;

use hdf5_pure::AttrValue;
use hdf5_pure::ChunkIndex;
use hdf5_pure::Error;
use hdf5_pure::FilterId;
use hdf5_pure::FilterParameters;
use hdf5_pure::Layout;
use hdf5_pure::MaxExtent;
use hdf5_pure::NumericKind;
use hdf5_pure::PartialEdgeFiltering;
use test_util_hdf5::session::EditFixture;

use super::support;

// ---------------------------------------------------------------------------
// Staged objects are addressable before the commit (issue #392)
// ---------------------------------------------------------------------------

#[test]
fn a_staged_subtree_is_addressable_before_the_commit() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_subtree.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    // The issue's reproducer: describe a nested schema, then bind handles to it
    // without a commit in between.
    let epoch = session
        .root()
        .create_group_with("epoch", |g| {
            g.create_dataset("sys_time", |b| {
                b.with_data::<u64>(&[])
                    .with_shape(&[0])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[4]);
            });
        })
        .unwrap();

    // Reachable by name from the file, from the root, and from the returned
    // handle, all before the commit.
    assert_eq!(
        session.group("epoch").unwrap().datasets().unwrap(),
        vec!["sys_time"]
    );
    assert_eq!(
        session.dataset("epoch/sys_time").unwrap().shape().unwrap(),
        vec![0]
    );
    assert_eq!(
        session.root().group("epoch").unwrap().datasets().unwrap(),
        vec!["sys_time"]
    );
    let mut col = epoch.dataset("sys_time").unwrap();

    // What the builder settled is returned from the staged record.
    assert_eq!(col.shape().unwrap(), vec![0]);
    assert_eq!(col.maxshape().unwrap(), Some(vec![MaxExtent::unlimited()]));
    assert_eq!(
        col.datatype().unwrap().numeric_kind(),
        Some(NumericKind::U64)
    );
    assert!(col.is_chunked());
    assert!(col.filters().unwrap().is_empty());

    // An append onto a dataset that is not written yet folds into the pending
    // creation, and the shape follows.
    col.append_staged(|a| {
        a.append::<u64>(&[1, 2, 3]);
    })
    .unwrap();
    assert_eq!(col.shape().unwrap(), vec![3]);

    session.commit().unwrap();

    // The same handles now read the objects in the file.
    assert_eq!(col.read::<u64>().unwrap(), vec![1, 2, 3]);
    assert_eq!(epoch.datasets().unwrap(), vec!["sys_time".to_owned()]);
    // The handles keep the session's exclusive lock alive. Drop them before
    // reopening, since that lock is mandatory on Windows.
    drop(col);
    drop(epoch);
    session.close().unwrap();

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("epoch/sys_time")
            .unwrap()
            .read::<u64>()
            .unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn a_staged_dataset_handle_is_an_ordinary_dataset_handle() {
    // The composability the issue requests: code that takes `&Dataset` accepts
    // one onto a dataset that is not committed yet.
    fn width(ds: &hdf5_pure::Dataset) -> u64 {
        ds.shape().unwrap().first().copied().unwrap_or(0)
    }
    fn count(group: &hdf5_pure::Group) -> usize {
        group.datasets().unwrap().len()
    }

    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_borrowed.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    let grp = session.root().create_group("run").unwrap();
    let ds = grp
        .create_dataset("col", |b| {
            b.with_data::<i32>(&[1, 2, 3, 4]);
        })
        .unwrap();
    assert_eq!(width(&ds), 4);
    assert_eq!(count(&grp), 1);
    session.commit().unwrap();
    assert_eq!(width(&ds), 4);
    assert_eq!(count(&grp), 1);
    drop(ds);
    drop(grp);
    session.close().unwrap();
}

#[test]
fn reading_a_staged_object_reports_that_it_is_not_committed() {
    let fixture =
        EditFixture::write_with("hdf5_pure_staged_visible_reads.h5", support::write_starter);

    let session = fixture.open_rw();
    let grp = session.root().create_group("run").unwrap();
    let mut col = grp
        .create_dataset("col", |b| {
            b.with_data::<i32>(&[7, 8])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[2]);
        })
        .unwrap();

    // A whole-dataset read must not return fill values for elements that are
    // only staged.
    assert!(
        matches!(col.read::<i32>(), Err(Error::NotCommitted(p)) if p == "run/col"),
        "a staged dataset must not read as fill values"
    );
    assert!(matches!(col.read_raw(), Err(Error::NotCommitted(p)) if p == "run/col"));
    assert!(matches!(col.attrs(), Err(Error::NotCommitted(p)) if p == "run/col"));
    assert!(matches!(grp.attrs(), Err(Error::NotCommitted(p)) if p == "run"));

    // In-place growth has no bytes to grow.
    assert!(matches!(col.append(&[9i32]), Err(Error::NotCommitted(p)) if p == "run/col"));
    assert!(matches!(
        col.append_raw(&[0u8; 4]),
        Err(Error::NotCommitted(p)) if p == "run/col"
    ));
    assert!(matches!(
        col.buffered_appender().map(|_| ()),
        Err(Error::NotCommitted(p)) if p == "run/col"
    ));

    // So do the staged edits that rewrite an object the file already holds.
    assert!(matches!(col.write(&[1i32, 2]), Err(Error::NotCommitted(p)) if p == "run/col"));
    assert!(matches!(
        col.write_staged(|b| {
            b.with_data::<i32>(&[1, 2]);
        }),
        Err(Error::NotCommitted(p)) if p == "run/col"
    ));
    assert!(matches!(
        col.set_attr("units", AttrValue::I64(1)),
        Err(Error::NotCommitted(p)) if p == "run/col"
    ));

    // A staged group takes attributes, which is what `create_group_with`'s
    // closure was the only way to do.
    grp.set_attr("kind", AttrValue::I64(3)).unwrap();
    session.commit().unwrap();
    assert_eq!(col.read::<i32>().unwrap(), vec![7, 8]);
    assert_eq!(grp.attrs().unwrap()["kind"], AttrValue::I64(3));
    drop(col);
    drop(grp);
    session.close().unwrap();
}

#[test]
fn a_replaced_path_resolves_to_the_object_replacing_it() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_replace.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    session.root().delete("original").unwrap();
    session
        .root()
        .create_dataset("original", |b| {
            b.with_data::<i32>(&[5, 6]);
        })
        .unwrap();

    // Before the commit the path already refers to the replacement, not the object
    // being removed. Reading it reports that and does not return the old
    // dataset's values.
    let replacement = session.dataset("original").unwrap();
    assert_eq!(
        replacement.datatype().unwrap().numeric_kind(),
        Some(NumericKind::I32)
    );
    assert_eq!(replacement.shape().unwrap(), vec![2]);
    assert!(matches!(
        replacement.read::<i32>(),
        Err(Error::NotCommitted(p)) if p == "original"
    ));
    // Listed once, not twice.
    assert_eq!(
        session.root().datasets().unwrap(),
        vec!["original".to_owned()]
    );

    session.commit().unwrap();
    assert_eq!(replacement.read::<i32>().unwrap(), vec![5, 6]);
    drop(replacement);
    session.close().unwrap();
}

#[test]
fn listings_merge_staged_children_without_duplicating_them() {
    let fixture = EditFixture::from_builder("hdf5_pure_staged_visible_listings.h5", |b| {
        b.create_dataset("kept").with_data::<i32>(&[1]);
        let mut shed = b.create_group("shed");
        shed.create_dataset("x").with_data::<i32>(&[2]);
        b.add_group(shed.finish());
    });

    let session = fixture.open_rw();
    let root = session.root();
    root.create_dataset("added", |b| {
        b.with_data::<i32>(&[3]);
    })
    .unwrap();
    root.create_group_with("nested", |g| {
        g.create_dataset("leaf", |b| {
            b.with_data::<i32>(&[4]);
        });
    })
    .unwrap();
    // A replacement: the name is on disk and staged at once.
    root.delete("kept").unwrap();
    root.create_dataset("kept", |b| {
        b.with_data::<i32>(&[5]);
    })
    .unwrap();

    let mut datasets = root.datasets().unwrap();
    datasets.sort();
    assert_eq!(datasets, vec!["added".to_owned(), "kept".to_owned()]);
    let mut groups = root.groups().unwrap();
    groups.sort();
    assert_eq!(groups, vec!["nested".to_owned(), "shed".to_owned()]);

    // The iterating forms agree, and hand back usable handles.
    let mut walked: Vec<String> = root.iter_datasets().unwrap().map(|(n, _)| n).collect();
    walked.sort();
    assert_eq!(walked, datasets);
    let mut walked_groups: Vec<String> = root.iter_groups().unwrap().map(|(n, _)| n).collect();
    walked_groups.sort();
    assert_eq!(walked_groups, groups);

    // A staged group lists its staged members, having no on-disk links at all.
    let nested = root.group("nested").unwrap();
    assert_eq!(nested.datasets().unwrap(), vec!["leaf".to_owned()]);
    assert!(nested.groups().unwrap().is_empty());

    session.commit().unwrap();
    let mut after = root.datasets().unwrap();
    after.sort();
    assert_eq!(after, datasets);
    assert_eq!(
        session.dataset("kept").unwrap().read::<i32>().unwrap(),
        vec![5]
    );
    drop(nested);
    drop(root);
    session.close().unwrap();
}

#[test]
fn a_rejected_commit_discards_the_creation_of_a_staged_handle() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_refused.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    let ds = session
        .root()
        .create_dataset("added", |b| {
            b.with_data::<i32>(&[1, 2]);
        })
        .unwrap();
    session.root().delete("no_such_object").unwrap();
    test_util_hdf5::assertion::path_not_found(session.commit().unwrap_err(), "no_such_object");
    let error = ds.read::<i32>().unwrap_err();
    assert!(
        matches!(&error, Error::CreationDiscarded(p) if p == "added"),
        "{error:?}"
    );
    let error = ds.shape().unwrap_err();
    assert!(
        matches!(&error, Error::CreationDiscarded(p) if p == "added"),
        "{error:?}"
    );

    drop(session);
    let error = ds.read::<i32>().unwrap_err();
    assert!(
        matches!(&error, Error::CreationDiscarded(p) if p == "added"),
        "{error:?}"
    );
    drop(ds);
    let reopened = fixture.reopen();
    test_util_hdf5::assertion::path_not_found(reopened.dataset("added").unwrap_err(), "added");
}

#[test]
fn a_lookup_of_a_staged_object_of_the_other_kind_is_refused() {
    let fixture =
        EditFixture::write_with("hdf5_pure_staged_visible_kinds.h5", support::write_starter);

    let session = fixture.open_rw();
    session.root().create_group("grp").unwrap();
    session
        .root()
        .create_dataset("set", |b| {
            b.with_data::<i32>(&[1]);
        })
        .unwrap();

    assert!(matches!(session.dataset("grp"), Err(Error::NotADataset(p)) if p == "grp"));
    assert!(matches!(session.group("set"), Err(Error::NotAGroup(p)) if p == "set"));
    assert!(matches!(
        session.root().dataset("grp"),
        Err(Error::NotADataset(p)) if p == "grp"
    ));
    assert!(matches!(
        session.root().group("set"),
        Err(Error::NotAGroup(p)) if p == "set"
    ));
    drop(session);
}

#[test]
fn appending_to_a_staged_dataset_of_the_wrong_type_is_refused() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_append_type.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    let mut col = session
        .root()
        .create_dataset("col", |b| {
            b.with_data::<i32>(&[1, 2]);
        })
        .unwrap();
    let err = col
        .append_staged(|a| {
            a.append::<f64>(&[1.0]);
        })
        .unwrap_err();
    let Error::AppendUnsupported(actual) = err else {
        panic!("{err:?}");
    };
    assert_eq!(
        actual,
        "appended element datatype does not match the staged dataset's datatype"
    );
    // The rejection staged nothing: the dataset is the one the builder described.
    assert_eq!(col.shape().unwrap(), vec![2]);

    // A contiguous staged dataset grows all the same. This is the builder's
    // data being extended, not a dataset in the file being appended to.
    col.append_staged(|a| {
        a.append::<i32>(&[3]);
    })
    .unwrap();
    session.commit().unwrap();
    assert_eq!(col.read::<i32>().unwrap(), vec![1, 2, 3]);
    drop(col);
    session.close().unwrap();
}

#[test]
fn appending_through_a_handle_onto_a_replaced_dataset_is_refused() {
    let fixture = EditFixture::from_builder("hdf5_pure_staged_visible_replace_append.h5", |b| {
        b.create_dataset("x")
            .with_data::<i32>(&[1, 2, 3])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
    });

    let session = fixture.open_rw();
    // A handle onto the object in the file, taken before it is replaced.
    let mut doomed = session.dataset("x").unwrap();
    session.root().delete("x").unwrap();
    session
        .root()
        .create_dataset("x", |b| {
            b.with_data::<i32>(&[100])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[4]);
        })
        .unwrap();

    // The elements were meant for the dataset this handle names, which the
    // commit is removing. Growing the replacement under it would move them to
    // another object without saying so.
    let err = doomed
        .append_staged(|a| {
            a.append::<i32>(&[200]);
        })
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a dataset is staged at this path in the same commit, so an append through a handle onto the object the file holds there could only grow the object being replaced\nHINT: append through the handle that staged the creation, or commit first",
    );

    session.commit().unwrap();
    // Handles keep the session's exclusive lock alive, and that lock is
    // mandatory on Windows, so they go before the file is opened again.
    drop(doomed);
    session.close().unwrap();
    let file = fixture.reopen();
    assert_eq!(file.dataset("x").unwrap().read::<i32>().unwrap(), vec![100]);
}

#[test]
fn a_creation_colliding_with_a_surviving_link_is_refused_at_the_call() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_collision.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    // No `delete` beside it, so this creation collides with a link the commit
    // keeps, and `create_dataset` hands back a handle onto what it stages, so
    // the rejection has to come from the call, not from the commit. A
    // handle onto a creation that never lands would return the file's own
    // `original` while claiming to address the new dataset.
    let err = session
        .root()
        .create_dataset("original", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a link with this name already exists in the target group",
    );
    // The same rule when the creation would change the object's kind, which a
    // listing would otherwise report as a dataset becoming a group.
    let err = session.root().create_group("original").unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a link with this name already exists in the target group",
    );

    // Nothing was staged, so `original` still means the object in the file and
    // there is nothing left for the commit to reject.
    assert_eq!(
        session.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        session.root().datasets().unwrap(),
        vec!["original".to_owned()]
    );
    assert!(session.root().groups().unwrap().is_empty());
    assert!(!session.has_staged_edits());
    session.commit().unwrap();
    assert_eq!(
        session.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    session.close().unwrap();
}

#[test]
fn a_creation_under_a_deleted_group_does_not_hide_the_files_own_child() {
    // `delete("g")` and `create_dataset("g/other")` with nothing rebuilding `g`
    // is a batch the commit rejects, so until it does, `g`'s own children are
    // still what their names mean: the deletion hides nothing on its own
    // (issue #392).
    let fixture = EditFixture::from_builder("hdf5_pure_staged_prefix_delete.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2]);
        b.add_group(g.finish());
    });

    let session = fixture.open_rw();
    session.root().delete("g").unwrap();
    // Deleting `g` does not hand `g/inner` over to a creation there: only a
    // commit that builds `g` again could, and this one does not. So the name is
    // still taken, and staging over it is the collision it looks like.
    let err = session
        .root()
        .create_dataset("g/inner", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a link with this name already exists in the target group",
    );
    session
        .root()
        .create_dataset("g/other", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap();

    let g = session.group("g").unwrap();
    assert_eq!(
        g.dataset("inner").unwrap().read::<i32>().unwrap(),
        vec![1, 2],
        "a live, readable dataset must not be reported as staged"
    );
    assert_eq!(
        g.datasets().unwrap(),
        vec!["inner", "other"],
        "it must not vanish from its group's listing either"
    );
    // The batch itself is still the commit's to reject.
    test_util_hdf5::assertion::edit_unsupported(
        &session.commit().unwrap_err(),
        "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits",
    );
    drop(g);
    session.close().unwrap();
}

#[test]
fn deleting_a_staged_object_discards_it() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_discard.h5",
        support::write_starter,
    );
    let before = fixture.bytes();

    let session = fixture.open_rw();
    let root = session.root();
    let ds = root
        .create_dataset("added", |b| {
            b.with_data::<i32>(&[1, 2]);
        })
        .unwrap();
    let grp = root
        .create_group_with("nested", |g| {
            g.create_dataset("leaf", |b| {
                b.with_data::<i32>(&[3]);
            });
        })
        .unwrap();
    grp.set_attr("kind", AttrValue::I64(1)).unwrap();

    root.delete("added").unwrap();
    root.delete("nested").unwrap();
    assert!(!session.has_staged_edits(), "the creations were discarded");

    assert!(matches!(ds.read::<i32>(), Err(Error::CreationDiscarded(p)) if p == "added"));
    assert!(matches!(grp.attrs(), Err(Error::CreationDiscarded(p)) if p == "nested"));
    // Staging through a discarded creation must fail too, or the edit would land
    // under what the file holds at the path.
    assert!(matches!(
        grp.create_dataset("late", |b| {
            b.with_data::<i32>(&[1]);
        }),
        Err(Error::CreationDiscarded(p)) if p == "nested"
    ));
    assert!(matches!(
        grp.set_attr("kind", AttrValue::I64(2)),
        Err(Error::CreationDiscarded(p)) if p == "nested"
    ));
    assert!(matches!(
        grp.delete("leaf"),
        Err(Error::CreationDiscarded(p)) if p == "nested"
    ));
    assert!(!session.has_staged_edits(), "and none of them recorded");
    // A fresh lookup of the same name is a different query, and returns the
    // way a lookup of anything absent does.
    test_util_hdf5::assertion::path_not_found(session.dataset("added").unwrap_err(), "added");
    test_util_hdf5::assertion::path_not_found(session.group("nested").unwrap_err(), "nested");
    assert_eq!(
        session.root().datasets().unwrap(),
        vec!["original".to_owned()]
    );

    // A commit of nothing leaves the file byte-identical.
    session.commit().unwrap();
    // Handles keep the session's exclusive lock alive, and that lock is
    // mandatory on Windows, so they go before the file is opened again.
    drop(ds);
    drop(grp);
    drop(root);
    session.close().unwrap();
    assert_eq!(fixture.bytes(), before);
}

#[test]
fn deleting_a_staged_replacement_leaves_the_deletion_it_replaced() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_visible_discard_replacement.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    let root = session.root();
    root.delete("original").unwrap();
    let mut replacement = root
        .create_dataset("original", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap();
    assert_eq!(replacement.shape().unwrap(), vec![1], "the replacement's");
    // Changing one's mind about the replacement leaves the deletion that was
    // requested first.
    root.delete("original").unwrap();
    // The handle was made onto that creation, and the file's own `original` is
    // the object this session is *deleting*, so the handle reports the discard
    // (issue #392).
    assert!(
        matches!(replacement.shape(), Err(Error::CreationDiscarded(p)) if p == "original"),
        "got: {:?}",
        replacement.shape()
    );
    assert!(matches!(
        replacement.read::<f64>(),
        Err(Error::CreationDiscarded(p)) if p == "original"
    ));
    assert!(matches!(
        replacement.append_staged(|a| {
            a.append::<i32>(&[1]);
        }),
        Err(Error::CreationDiscarded(p)) if p == "original"
    ));
    assert!(matches!(
        replacement.write(&[1i32]),
        Err(Error::CreationDiscarded(p)) if p == "original"
    ));
    assert!(matches!(
        replacement.set_attr("kind", AttrValue::I64(1)),
        Err(Error::CreationDiscarded(p)) if p == "original"
    ));
    // A staged deletion hides nothing, so a fresh lookup still means the object
    // in the file until the commit removes it, the value it returned before the
    // replacement was staged.
    assert_eq!(
        session.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    session.commit().unwrap();
    // Handles keep the session's exclusive lock alive, and that lock is
    // mandatory on Windows, so they go before the file is opened again.
    drop(replacement);
    drop(root);
    session.close().unwrap();

    let file = fixture.reopen();
    assert!(file.root().datasets().unwrap().is_empty());
}

#[test]
fn dataset_metadata_getters_preserve_staged_and_committed_values() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_staged_metadata_getters.h5",
        support::write_starter,
    );

    let assert_chunked_metadata = |dataset: &hdf5_pure::Dataset| {
        assert_eq!(dataset.shape().unwrap(), vec![3]);
        assert_eq!(
            dataset.maxshape().unwrap(),
            Some(vec![MaxExtent::unlimited()])
        );
        assert!(dataset.is_chunked());
        assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![4]));
        assert_eq!(dataset.filters().unwrap(), vec![FilterId::Shuffle]);
        assert_eq!(
            dataset.layout().unwrap(),
            Layout::Chunked {
                chunk_shape: vec![4],
                index: ChunkIndex::ExtensibleArray,
                partial_edge_filtering: PartialEdgeFiltering::Apply,
            }
        );
        assert_eq!(
            dataset.chunk_index().unwrap(),
            Some(ChunkIndex::ExtensibleArray)
        );
        let pipeline = dataset.filter_pipeline().unwrap();
        assert_eq!(pipeline.len(), 1);
        assert_eq!(pipeline[0].id(), FilterId::Shuffle);
        assert_eq!(
            pipeline[0].parameters(),
            FilterParameters::Shuffle(NonZeroU32::new(4).unwrap())
        );
        assert_eq!(dataset.element_size().unwrap(), 4);
    };

    let session = fixture.open_rw();
    let staged = session
        .root()
        .create_dataset("series", |b| {
            b.with_data::<i32>(&[10, 20, 30])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[4])
                .with_shuffle();
        })
        .unwrap();

    assert_chunked_metadata(&staged);
    session.commit().unwrap();
    assert_chunked_metadata(&staged);
    assert_chunked_metadata(&staged);

    drop(staged);
    session.close().unwrap();

    let file = fixture.reopen();
    let committed = file.dataset("series").unwrap();
    assert_chunked_metadata(&committed);
    assert_chunked_metadata(&committed);
}

#[test]
fn dataset_metadata_getters_reject_discarded_creations() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_discarded_metadata_getters.h5",
        support::write_starter,
    );

    let session = fixture.open_rw();
    let root = session.root();
    let discarded = root
        .create_dataset("added", |b| {
            b.with_data::<i32>(&[1, 2])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[2])
                .with_shuffle();
        })
        .unwrap();
    root.delete("added").unwrap();

    let err = discarded.shape().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.maxshape().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    assert!(!discarded.is_chunked());
    let err = discarded.chunk_shape().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.filters().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.layout().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.chunk_index().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.filter_pipeline().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );
    let err = discarded.element_size().unwrap_err();
    assert!(
        matches!(&err, Error::CreationDiscarded(path) if path == "added"),
        "{err:?}"
    );

    drop(discarded);
    drop(root);
    session.close().unwrap();
}

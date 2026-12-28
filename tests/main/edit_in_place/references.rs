use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::CompoundTypeBuilder;
use hdf5_pure::DatasetBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::MaxExtent;
use hdf5_pure::Object;
use hdf5_pure::ReferenceKind;
use hdf5_pure::ReferenceType;
use hdf5_pure::VariableLengthType;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::dataset::{Filter, Unlimited};
use test_util_hdf5::session::EditFixture;

use super::support;

/// An object-reference dataset (issue #105) can be added in place, targeting
/// an object that already existed before this commit, resolved via the
/// pre-commit-file fallback in `resolve_reference_target` since the target is
/// untouched by this commit.
#[test]
fn add_reference_dataset_targeting_preexisting_object_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_preexisting.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["original"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

/// A reference dataset may target a sibling dataset added in the **same**
/// commit and the **same** group, regardless of which one was staged first.
/// the apply loop places every non-reference dataset in a group before any
/// reference dataset in that group (issue #105).
#[test]
fn add_reference_dataset_targeting_sibling_added_in_same_commit() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_ref_sibling.h5", support::write_starter);

    fixture.edit(|session| {
        // Stage the reference dataset BEFORE its target to prove placement
        // order is independent of `pending_datasets` staging order.
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["target"]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("target", |b| {
                b.with_data::<i32>(&[7, 8, 9]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![7, 8, 9]);
}

/// A path with no object anywhere (neither pre-existing nor added in this
/// commit) becomes an undefined reference, not an error, mirroring
/// the whole-file writer's resolution convention for the same builder type
/// (issue #105).
#[test]
fn add_reference_dataset_targeting_nonexistent_path_becomes_undefined() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_nonexistent.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["does/not/exist"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("refs").unwrap();
    let err = ds.dereference().unwrap_err();
    let Error::Format(actual) = err else {
        panic!("{err:?}");
    };
    assert_eq!(actual, FormatError::InvalidObjectReference(u64::MAX));
    assert_eq!(ds.read_raw().unwrap(), u64::MAX.to_le_bytes());
}

/// A reference targeting an **ancestor group of its own dataset** is rejected:
/// the ancestor's own address is not known until after all of its children
/// (including this reference dataset) are placed, so resolving it now would
/// require a stale or made-up address (issue #105).
#[test]
fn add_reference_dataset_targeting_unprocessed_ancestor_is_rejected_without_writing() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_ref_ancestor.h5", support::write_starter);
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&[""]);
            })
            .unwrap(); // root, its own parent
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// A reference targeting a same-depth sibling **group** that the deepest-first
/// apply order has not reached yet is rejected for the same reason as an
/// unprocessed ancestor: `"a"` sorts (and is therefore processed) before
/// `"b"`, so `"b"`'s address is not yet known when `"a/refs"` resolves
/// (issue #105).
#[test]
fn add_reference_dataset_targeting_unprocessed_sibling_group_is_rejected_without_writing() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_sibling_group.h5",
        support::write_starter,
    );
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.root().create_group("a").unwrap();
        session.root().create_group("b").unwrap();
        session
            .root()
            .create_dataset("a/refs", |b| {
                b.with_path_references(&["b"]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

#[rstest]
#[case::chunked(|builder: &mut DatasetBuilder| { builder.with_chunks(&[1]); })]
#[case::extensible(|builder: &mut DatasetBuilder| { builder.with_maxshape(&[MaxExtent::unlimited()]); })]
fn add_chunked_or_extensible_reference_dataset_is_rejected_without_writing(
    #[case] configure: fn(&mut DatasetBuilder),
) {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_chunked_ref.h5", support::write_starter);
    let before = fixture.bytes();

    fixture.edit(|session| {
        let err = session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["original"]);
                configure(b);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "chunked or extensible object-reference datasets cannot be added in place yet",
        );
        assert!(!session.has_staged_edits());
    });

    assert_eq!(fixture.bytes(), before);
}

/// Every element of a multi-element `with_path_references` array is resolved
/// independently and in order: repeating a target (element 0 and 2 both
/// point at `original`) also catches an indexing bug that a single-target
/// test cannot.
#[test]
fn add_reference_dataset_with_multiple_elements_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_multi_element.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("second", |b| {
                b.with_data::<i32>(&[42]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["original", "second", "original"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 3);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    let Object::Dataset(ds) = &targets[1] else {
        panic!("expected a dataset reference, got {:?}", targets[1]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![42]);
    let Object::Dataset(ds) = &targets[2] else {
        panic!("expected a dataset reference, got {:?}", targets[2]);
    };
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

/// A reference can resolve to a **group**, not just a dataset. The existing
/// positive reference tests only ever target a dataset, so `Object::Group`'s
/// arm of `dereference()`'s result was previously unexercised.
#[test]
fn add_reference_dataset_targeting_a_group_via_edit_session() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_ref_group.h5", |b| {
        b.create_dataset("original")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
        let mut g = b.create_group("grp");
        g.create_dataset("inner").with_data::<i32>(&[5, 6]);
        g.set_attr("tag", AttrValue::I64(7));
        b.add_group(g.finish());
    });

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["grp"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Group(g) = &targets[0] else {
        panic!("expected a group reference, got {:?}", targets[0]);
    };
    assert_eq!(
        g.dataset("inner").unwrap().read::<i32>().unwrap(),
        vec![5, 6]
    );
    assert_eq!(g.attrs().unwrap().get("tag"), Some(&AttrValue::I64(7)));
}

/// `with_path_references(&[])` is a valid degenerate case, consistent with
/// the empty-dataset and empty-vlen-string-dataset edge cases already
/// supported elsewhere in this #105 stack: no target needs resolving, and the
/// layout falls back to the same undefined-address value as any other
/// empty dataset.
#[test]
fn add_zero_element_reference_dataset_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_zero_element.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&[]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("refs").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![0]);
    assert_eq!(ds.dereference().unwrap().len(), 0);
}

/// Regression test: a reference targeting an object **deleted in the same
/// commit** must not resolve to that object's soon-to-be-freed pre-commit
/// address: `resolve_reference_target` must check `pending_deletes`, not
/// just `nodes`/`add_targets`/`write_targets`. A nested group/dataset is
/// staged first so it would already be durably written (deepest-first apply
/// order) before the root-level delete is even reached. The whole commit must
/// still leave the file untouched.
#[test]
fn add_reference_dataset_targeting_same_commit_delete_is_rejected_without_writing() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_deleted_target.h5",
        support::write_starter,
    );
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.root().create_group("grp").unwrap();
        session
            .root()
            .create_dataset("grp/inner", |b| {
                b.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        session.root().delete("original").unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["original"]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets an object this commit deletes, or one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// A deletion takes the whole subtree with it, so a reference to a *child* of
/// a deleted group dangles like a reference to the group itself does,
/// and that one was rejected while the child's was not, because the guard
/// matched the deleted path directly and not by prefix (issue #314).
///
/// The committed reference pointed at the freed header: measured on the
/// commit before the fix, the stored address landed inside a span the same
/// commit reported as reusable free space, and one later commit that reused
/// it turned a clean `dereference` into `InvalidObjectHeaderVersion(170)`:
/// the filler byte, decoded as an object header.
///
/// Both depths are checked. A direct child catches the exact-match guard the
/// bug shipped. A grandchild catches a fix that only descends one level.
#[rstest]
#[case::child("doomed/inner", None)]
#[case::grandchild_after_failed_child("doomed/sub/deep", Some("doomed/inner"))]
fn add_reference_dataset_targeting_a_child_of_a_same_commit_delete_is_rejected(
    #[case] target: &str,
    #[case] previous_target: Option<&str>,
) {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_ref_deleted_child.h5", |b| {
        let mut doomed = b.create_group("doomed");
        doomed.create_dataset("inner").with_data::<i32>(&[7, 7, 7]);
        let mut sub = doomed.create_group("sub");
        sub.create_dataset("deep").with_data::<i32>(&[8]);
        doomed.add_group(sub.finish());
        b.add_group(doomed.finish());
    });
    let before = fixture.bytes();

    if let Some(target) = previous_target {
        assert_deleted_child_reference_is_rejected(&fixture, target, &before);
    }
    assert_deleted_child_reference_is_rejected(&fixture, target, &before);
}

/// Asserts a deletion-conflict rejection for `target` and unchanged file bytes.
fn assert_deleted_child_reference_is_rejected(fixture: &EditFixture, target: &str, before: &[u8]) {
    {
        let session = fixture.open_rw();
        session.root().delete("doomed").unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&[target]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets an object this commit deletes, or one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before, "{target}");
}

/// The floor under the guard above: a delete in the commit must not stop an
/// unrelated reference from resolving. Without this, a guard that rejected
/// whenever *any* deletion was staged would pass every other reference test
/// in this file: none of them combines a delete with a reference that is
/// supposed to succeed.
#[test]
fn a_delete_elsewhere_does_not_block_an_unrelated_reference() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_ref_delete_elsewhere.h5", |b| {
        let mut doomed = b.create_group("doomed");
        doomed.create_dataset("inner").with_data::<i32>(&[7]);
        b.add_group(doomed.finish());
        let mut keep = b.create_group("keep");
        keep.create_dataset("survivor").with_data::<i32>(&[4, 5, 6]);
        b.add_group(keep.finish());
    });

    fixture.edit(|session| {
        session.root().delete("doomed").unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["keep/survivor"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![4, 5, 6]);
    drop(file);
}

/// The interaction with issue #305: when the commit puts the deleted path
/// *back*, a reference to the replacement's child resolves to the **new**
/// object. The deepest-first apply order places `g/inner` before the root
/// group that references it, so step 1 (`path_addr`) returns it and no guard is
/// consulted.
///
/// That is also this test's limitation, and it is worth stating explicitly, not
/// discovering: because the guard is never reached, no mutation of the delete
/// test makes this fail. It backs the documented positive claim and asserts
/// the resolved *value* (the replacement, not the object removed), which no
/// other test here does. It is not evidence that the guard is correct.
#[test]
fn a_reference_to_a_replaced_paths_new_child_resolves_to_the_replacement() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_ref_replaced_child.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[7, 7, 7]);
        b.add_group(g.finish());
    });

    fixture.edit(|session| {
        session.root().delete("g").unwrap();
        session.root().create_group("g").unwrap();
        session
            .root()
            .create_dataset("g/inner", |b| {
                b.with_data::<i32>(&[9, 9]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["g/inner"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    // The replacement, not the [7, 7, 7] the commit removed.
    assert_eq!(ds.read::<i32>().unwrap(), vec![9, 9]);
    drop(file);
}

/// The delete guard runs *after* the three "still writing" ones, so a
/// replacement the apply loop has merely not reached yet is reported as the
/// ordering problem it is, not as a deletion. `a` and `b` are both at
/// depth 1 and `a` sorts first, so `a/refs` resolves `b/inner` before `b` is
/// placed. Even though `b` is deleted and recreated in this same commit, the
/// object being referenced is one the commit *writes*, and saying it is being
/// deleted would send a reader looking for the wrong thing.
///
/// Both orderings reject, so this pins a diagnostic and not a correctness
/// property. It is here because the ordering is a deliberate choice that
/// nothing else in the suite would notice being undone.
///
/// The ordering is a better default, not a partition. A child of a replaced
/// path that the replacement does *not* recreate is genuinely doomed and also
/// reports "still writing", because `add_targets` claims the whole replaced
/// subtree by prefix. That case is deliberately left untested: the message it
/// gets is the wrong one, and a test asserting it would make the imprecision
/// harder to fix, not easier.
#[test]
fn a_reference_to_an_unplaced_replacement_reports_the_ordering_not_the_delete() {
    let fixture =
        EditFixture::from_builder("hdf5_pure_edit_add_ref_unplaced_replacement.h5", |b| {
            let mut a = b.create_group("a");
            a.create_dataset("seed").with_data::<i32>(&[0]);
            b.add_group(a.finish());
            let mut later = b.create_group("b");
            later.create_dataset("inner").with_data::<i32>(&[7]);
            b.add_group(later.finish());
        });

    let session = fixture.open_rw();
    session.root().delete("b").unwrap();
    session.root().create_group("b").unwrap();
    session
        .root()
        .create_dataset("b/inner", |b| {
            b.with_data::<i32>(&[9]);
        })
        .unwrap();
    session
        .root()
        .create_dataset("a/refs", |b| {
            b.with_path_references(&["b/inner"]);
        })
        .unwrap();
    let err = session.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
    );
    session.close().unwrap();
}

#[rstest]
#[case::later_sibling_parent("original", "b/copied", "a/references", "b/copied")]
#[case::shallower_parent("original", "copied", "a/references", "copied")]
#[case::copied_group_descendant("source_group", "copied_group", "references", "copied_group/child")]
fn reference_dataset_targeting_later_or_nested_copy_path_is_rejected_without_writing(
    #[case] copy_source: &str,
    #[case] copy_destination: &str,
    #[case] reference_dataset_path: &str,
    #[case] reference_target: &str,
) {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_ref_copy_dest.h5", |builder| {
        builder
            .create_dataset("original")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
        let mut group_a = builder.create_group("a");
        group_a.create_dataset("seed").with_data::<i32>(&[0]);
        builder.add_group(group_a.finish());
        let mut group_b = builder.create_group("b");
        group_b.create_dataset("seed").with_data::<i32>(&[0]);
        builder.add_group(group_b.finish());
        let mut source_group = builder.create_group("source_group");
        source_group
            .create_dataset("child")
            .with_data::<i32>(&[10, 20]);
        builder.add_group(source_group.finish());
    });
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.root().create_group("grp").unwrap();
        session
            .root()
            .create_dataset("grp/inner", |dataset| {
                dataset.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        session.copy(copy_source, copy_destination).unwrap();
        session
            .root()
            .create_dataset(reference_dataset_path, |dataset| {
                dataset.with_path_references(&[reference_target]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

#[rstest]
#[case::same_parent("copied", "references", false)]
#[case::same_parent_reference_staged_first("copied", "references", true)]
#[case::deeper_parent("a/copied", "references", false)]
#[case::earlier_sibling_parent("a/copied", "b/references", false)]
fn reference_dataset_targets_same_commit_copied_dataset(
    #[case] copy_destination: &str,
    #[case] reference_dataset_path: &str,
    #[case] stage_reference_first: bool,
) {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_same_file_copy_ds.h5", |builder| {
        let dataset = builder.create_dataset("original");
        dataset.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
        dataset.set_attr("tag", AttrValue::I64(42));
        builder
            .create_dataset("original_reference")
            .with_path_references(&["original"]);
        let mut group_a = builder.create_group("a");
        group_a.create_dataset("seed").with_data::<i32>(&[0]);
        builder.add_group(group_a.finish());
        let mut group_b = builder.create_group("b");
        group_b.create_dataset("seed").with_data::<i32>(&[0]);
        builder.add_group(group_b.finish());
    });

    fixture.edit(|session| {
        if stage_reference_first {
            session
                .root()
                .create_dataset(reference_dataset_path, |dataset| {
                    dataset.with_path_references(&[copy_destination]);
                })
                .unwrap();
            session.copy("original", copy_destination).unwrap();
        } else {
            session.copy("original", copy_destination).unwrap();
            session
                .root()
                .create_dataset(reference_dataset_path, |dataset| {
                    dataset.with_path_references(&[copy_destination]);
                })
                .unwrap();
        }
    });

    {
        let file = fixture.reopen();
        assert_ne!(
            file.dataset(reference_dataset_path)
                .unwrap()
                .read_raw()
                .unwrap(),
            file.dataset("original_reference")
                .unwrap()
                .read_raw()
                .unwrap()
        );
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        assert_eq!(targets.len(), 1);
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(dataset.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            dataset.attrs().unwrap().get("tag"),
            Some(&AttrValue::I64(42))
        );
        drop(targets);
        file.close().unwrap();
    }

    fixture.edit(|session| {
        session
            .dataset(copy_destination)
            .unwrap()
            .set_attr("tag", AttrValue::I64(99))
            .unwrap();
    });

    {
        let file = fixture.reopen();
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(
            dataset.attrs().unwrap().get("tag"),
            Some(&AttrValue::I64(99))
        );
        assert_eq!(
            file.dataset("original")
                .unwrap()
                .attrs()
                .unwrap()
                .get("tag"),
            Some(&AttrValue::I64(42))
        );
        drop(targets);
        file.close().unwrap();
    }
}

#[rstest]
#[case::same_parent("copied_group", "references")]
#[case::deeper_parent("a/copied_group", "references")]
fn reference_dataset_targets_same_commit_copied_group_root(
    #[case] copy_destination: &str,
    #[case] reference_dataset_path: &str,
) {
    let fixture =
        EditFixture::from_builder("hdf5_pure_edit_ref_same_file_copy_group.h5", |builder| {
            let mut source_group = builder.create_group("source_group");
            source_group.set_attr("label", AttrValue::I64(7));
            source_group
                .create_dataset("leaf")
                .with_data::<i32>(&[10, 20, 30]);
            builder.add_group(source_group.finish());
            builder
                .create_dataset("source_group_reference")
                .with_path_references(&["source_group"]);
            let mut group_a = builder.create_group("a");
            group_a.create_dataset("seed").with_data::<i32>(&[0]);
            builder.add_group(group_a.finish());
        });

    fixture.edit(|session| {
        session.copy("source_group", copy_destination).unwrap();
        session
            .root()
            .create_dataset(reference_dataset_path, |dataset| {
                dataset.with_path_references(&[copy_destination]);
            })
            .unwrap();
    });

    {
        let file = fixture.reopen();
        assert_ne!(
            file.dataset(reference_dataset_path)
                .unwrap()
                .read_raw()
                .unwrap(),
            file.dataset("source_group_reference")
                .unwrap()
                .read_raw()
                .unwrap()
        );
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        assert_eq!(targets.len(), 1);
        let Object::Group(group) = &targets[0] else {
            panic!("expected a group reference, got {:?}", targets[0]);
        };
        assert_eq!(
            group.attrs().unwrap().get("label"),
            Some(&AttrValue::I64(7))
        );
        assert_eq!(
            group.dataset("leaf").unwrap().read::<i32>().unwrap(),
            vec![10, 20, 30]
        );
        drop(targets);
        file.close().unwrap();
    }

    fixture.edit(|session| {
        session
            .group(copy_destination)
            .unwrap()
            .set_attr("label", AttrValue::I64(88))
            .unwrap();
    });

    {
        let file = fixture.reopen();
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        let Object::Group(group) = &targets[0] else {
            panic!("expected a group reference, got {:?}", targets[0]);
        };
        assert_eq!(
            group.attrs().unwrap().get("label"),
            Some(&AttrValue::I64(88))
        );
        assert_eq!(
            file.group("source_group")
                .unwrap()
                .attrs()
                .unwrap()
                .get("label"),
            Some(&AttrValue::I64(7))
        );
        drop(targets);
        file.close().unwrap();
    }
}

#[rstest]
#[case::same_parent("imported", "references")]
#[case::deeper_parent("a/imported", "references")]
fn reference_dataset_targets_same_commit_cross_file_copied_dataset(
    #[case] copy_destination: &str,
    #[case] reference_dataset_path: &str,
) {
    let source_fixture =
        EditFixture::from_builder("hdf5_pure_edit_ref_xcopy_src_ds.h5", |builder| {
            let dataset = builder.create_dataset("payload");
            dataset.with_data::<f64>(&[1.5, 2.5, 3.5]);
            dataset.set_attr("origin", AttrValue::I64(99));
        });
    let destination_fixture =
        EditFixture::from_builder("hdf5_pure_edit_ref_xcopy_dst_ds.h5", |builder| {
            builder
                .create_dataset("original")
                .with_data::<i32>(&[1, 2, 3]);
            let mut group_a = builder.create_group("a");
            group_a.create_dataset("seed").with_data::<i32>(&[0]);
            builder.add_group(group_a.finish());
        });

    {
        let source = source_fixture.reopen();
        destination_fixture.edit(|session| {
            session
                .copy_from(&source, "payload", copy_destination)
                .unwrap();
            session
                .root()
                .create_dataset(reference_dataset_path, |dataset| {
                    dataset.with_path_references(&[copy_destination]);
                })
                .unwrap();
        });
        source.close().unwrap();
    }

    {
        let file = destination_fixture.reopen();
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        assert_eq!(targets.len(), 1);
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(dataset.read::<f64>().unwrap(), vec![1.5, 2.5, 3.5]);
        assert_eq!(
            dataset.attrs().unwrap().get("origin"),
            Some(&AttrValue::I64(99))
        );
        drop(targets);
        file.close().unwrap();
    }

    destination_fixture.edit(|session| {
        session
            .dataset(copy_destination)
            .unwrap()
            .set_attr("origin", AttrValue::I64(100))
            .unwrap();
    });

    {
        let file = destination_fixture.reopen();
        let targets = file
            .dataset(reference_dataset_path)
            .unwrap()
            .dereference()
            .unwrap();
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(
            dataset.attrs().unwrap().get("origin"),
            Some(&AttrValue::I64(100))
        );
        drop(targets);
        file.close().unwrap();
    }
}

#[test]
fn reference_dataset_targets_same_commit_cross_file_copied_group_root() {
    let source_fixture =
        EditFixture::from_builder("hdf5_pure_edit_ref_xcopy_src_group.h5", |builder| {
            let mut template = builder.create_group("template");
            template.set_attr("version", AttrValue::I64(3));
            template.create_dataset("values").with_data::<i32>(&[5, 6]);
            builder.add_group(template.finish());
        });
    let destination_fixture = EditFixture::write_with(
        "hdf5_pure_edit_ref_xcopy_dst_group.h5",
        support::write_starter,
    );

    {
        let source = source_fixture.reopen();
        destination_fixture.edit(|session| {
            session
                .copy_from(&source, "template", "imported_group")
                .unwrap();
            session
                .root()
                .create_dataset("references", |dataset| {
                    dataset.with_path_references(&["imported_group"]);
                })
                .unwrap();
        });
        source.close().unwrap();
    }

    {
        let file = destination_fixture.reopen();
        let targets = file.dataset("references").unwrap().dereference().unwrap();
        assert_eq!(targets.len(), 1);
        let Object::Group(group) = &targets[0] else {
            panic!("expected a group reference, got {:?}", targets[0]);
        };
        assert_eq!(
            group.attrs().unwrap().get("version"),
            Some(&AttrValue::I64(3))
        );
        assert_eq!(
            group.dataset("values").unwrap().read::<i32>().unwrap(),
            vec![5, 6]
        );
        drop(targets);
        file.close().unwrap();
    }

    destination_fixture.edit(|session| {
        session
            .group("imported_group")
            .unwrap()
            .set_attr("version", AttrValue::I64(4))
            .unwrap();
    });

    {
        let file = destination_fixture.reopen();
        let targets = file.dataset("references").unwrap().dereference().unwrap();
        let Object::Group(group) = &targets[0] else {
            panic!("expected a group reference, got {:?}", targets[0]);
        };
        assert_eq!(
            group.attrs().unwrap().get("version"),
            Some(&AttrValue::I64(4))
        );
        drop(targets);
        file.close().unwrap();
    }
}

#[test]
fn reference_dataset_targets_same_commit_copy_replacing_existing_path() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_copy_replace.h5", |builder| {
        let slot = builder.create_dataset("slot");
        slot.with_data::<i32>(&[1, 2, 3]);
        slot.set_attr("generation", AttrValue::I64(1));
        let replacement = builder.create_dataset("replacement");
        replacement.with_data::<i32>(&[90, 91, 92]);
        replacement.set_attr("generation", AttrValue::I64(2));
        builder
            .create_dataset("replacement_reference")
            .with_path_references(&["replacement"]);
    });

    fixture.edit(|session| {
        session.root().delete("slot").unwrap();
        session.copy("replacement", "slot").unwrap();
        session
            .root()
            .create_dataset("references", |dataset| {
                dataset.with_path_references(&["slot"]);
            })
            .unwrap();
    });

    {
        let file = fixture.reopen();
        assert_ne!(
            file.dataset("references").unwrap().read_raw().unwrap(),
            file.dataset("replacement_reference")
                .unwrap()
                .read_raw()
                .unwrap()
        );
        let targets = file.dataset("references").unwrap().dereference().unwrap();
        assert_eq!(targets.len(), 1);
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(dataset.read::<i32>().unwrap(), vec![90, 91, 92]);
        assert_eq!(
            dataset.attrs().unwrap().get("generation"),
            Some(&AttrValue::I64(2))
        );
        drop(targets);
        file.close().unwrap();
    }

    fixture.edit(|session| {
        session
            .dataset("slot")
            .unwrap()
            .set_attr("generation", AttrValue::I64(3))
            .unwrap();
    });

    {
        let file = fixture.reopen();
        let targets = file.dataset("references").unwrap().dereference().unwrap();
        let Object::Dataset(dataset) = &targets[0] else {
            panic!("expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(
            dataset.attrs().unwrap().get("generation"),
            Some(&AttrValue::I64(3))
        );
        assert_eq!(
            file.dataset("replacement")
                .unwrap()
                .attrs()
                .unwrap()
                .get("generation"),
            Some(&AttrValue::I64(2))
        );
        drop(targets);
        file.close().unwrap();
    }
}

#[test]
fn reference_dataset_targets_same_commit_copy_inside_new_group() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_copy_new_group.h5", |builder| {
        builder
            .create_dataset("original")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
        builder
            .create_dataset("original_reference")
            .with_path_references(&["original"]);
    });

    fixture.edit(|session| {
        session.root().create_group("fresh").unwrap();
        session.copy("original", "fresh/copied").unwrap();
        session
            .root()
            .create_dataset("fresh/sibling_references", |dataset| {
                dataset.with_path_references(&["fresh/copied"]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("root_references", |dataset| {
                dataset.with_path_references(&["fresh/copied"]);
            })
            .unwrap();
    });

    {
        let file = fixture.reopen();
        let original_raw = file
            .dataset("original_reference")
            .unwrap()
            .read_raw()
            .unwrap();
        let sibling_raw = file
            .dataset("fresh/sibling_references")
            .unwrap()
            .read_raw()
            .unwrap();
        let root_raw = file.dataset("root_references").unwrap().read_raw().unwrap();
        assert_ne!(sibling_raw, original_raw);
        assert_eq!(sibling_raw, root_raw);
        for reference_dataset_path in ["fresh/sibling_references", "root_references"] {
            let targets = file
                .dataset(reference_dataset_path)
                .unwrap()
                .dereference()
                .unwrap();
            assert_eq!(targets.len(), 1, "{reference_dataset_path}");
            let Object::Dataset(dataset) = &targets[0] else {
                panic!(
                    "{reference_dataset_path}: expected a dataset reference, got {:?}",
                    targets[0]
                );
            };
            assert_eq!(
                dataset.read::<f64>().unwrap(),
                vec![1.0, 2.0, 3.0, 4.0],
                "{reference_dataset_path}"
            );
        }
        file.close().unwrap();
    }

    fixture.edit(|session| {
        session
            .dataset("fresh/copied")
            .unwrap()
            .set_attr("tag", AttrValue::I64(5))
            .unwrap();
    });

    {
        let file = fixture.reopen();
        for reference_dataset_path in ["fresh/sibling_references", "root_references"] {
            let targets = file
                .dataset(reference_dataset_path)
                .unwrap()
                .dereference()
                .unwrap();
            let Object::Dataset(dataset) = &targets[0] else {
                panic!(
                    "{reference_dataset_path}: expected a dataset reference, got {:?}",
                    targets[0]
                );
            };
            assert_eq!(
                dataset.attrs().unwrap().get("tag"),
                Some(&AttrValue::I64(5)),
                "{reference_dataset_path}"
            );
        }
        file.close().unwrap();
    }
}

/// Regression test: a reference targeting a `write_dataset` (value-overwrite)
/// target in the same commit is rejected, conservatively, regardless of
/// whether the overwrite would relocate the header or land in place, and,
/// again, an earlier-processed nested addition must not leak.
#[test]
fn add_reference_dataset_targeting_write_overwrite_target_is_rejected_without_writing() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_ref_write_target.h5",
        support::write_starter,
    );
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.root().create_group("grp").unwrap();
        session
            .root()
            .create_dataset("grp/inner", |b| {
                b.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[9.0, 9.0, 9.0, 9.0]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("refs", |b| {
                b.with_path_references(&["original"]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// The fixture the address-side reference tests below share (issue #317): a
/// dataset inside a group a commit can delete, and a reference dataset
/// referring to it by path. Returns the fixture and the address `refs` stores,
/// which is what a caller hands to `with_reference_data` to stage the *same*
/// reference as an address, the form `resolve_reference_target` never sees.
///
/// `inner` is deliberately large enough that the group's reclaimed span is wide
/// and unmistakable. The assertions below do not depend on its contents.
fn write_reference_fixture(name: &str) -> (EditFixture, u64) {
    let fixture = EditFixture::from_builder(name, |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner")
            .with_data::<i32>(&(0..512).collect::<Vec<i32>>());
        b.add_group(g.finish());
        b.create_dataset("refs").with_path_references(&["g/inner"]);
    });

    let file = fixture.reopen();
    let raw = file.dataset("refs").unwrap().read_raw().unwrap();
    let addr = u64::from_le_bytes(raw[..8].try_into().unwrap());
    file.close().unwrap();
    (fixture, addr)
}

/// A reference *added* as a resolved address, referring to an object the same commit
/// deletes, is rejected and not written (issue #317).
///
/// `with_reference_data` stages element bytes that are already addresses, so it
/// sets no `reference_targets` and never reaches `resolve_reference_target`:
/// the function carrying the by-name delete rejection that the identical target
/// gets when it is named as a path (issue #314). Before the screen this commit
/// returned `Ok`, leaving `added` pointing into the span the same commit had
/// just reported as reusable.
#[test]
fn an_added_reference_address_into_deleted_space_is_refused() {
    let (fixture, inner) = write_reference_fixture("hdf5_pure_edit_ref_addr_add.h5");
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added", |b| {
                b.with_reference_data(&[inner]);
            })
            .unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        assert!(!session.has_staged_edits());
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// The same address through the *overwrite* door, which reaches neither
/// `resolve_reference_target` nor `preflight_reference_targets`: a staged write
/// replaces an existing dataset's bytes without placing a new object, so it
/// is screened on its own (issue #317).
#[test]
fn an_overwritten_reference_address_into_deleted_space_is_refused() {
    let (fixture, inner) = write_reference_fixture("hdf5_pure_edit_ref_addr_write.h5");
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .dataset("refs")
            .unwrap()
            .write_staged(|b| {
                b.with_reference_data(&[inner]);
            })
            .unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// An address referring to an object the delete does not touch still commits, and
/// dereferences to it (issue #317).
///
/// This is what makes the screen a test of *where the address points*, not
/// of whether the commit deletes anything: `doomed` goes away in the same
/// commit that writes a reference to `keep/survivor`, and only the second fact
/// decides the verdict.
#[test]
fn a_reference_address_to_a_surviving_object_is_accepted_beside_a_delete() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_addr_survivor.h5", |b| {
        let mut doomed = b.create_group("doomed");
        doomed.create_dataset("inner").with_data::<i32>(&[7]);
        b.add_group(doomed.finish());
        let mut keep = b.create_group("keep");
        keep.create_dataset("survivor").with_data::<i32>(&[4, 5, 6]);
        b.add_group(keep.finish());
        b.create_dataset("refs")
            .with_path_references(&["keep/survivor"]);
    });

    let survivor = {
        let file = fixture.reopen();
        let raw = file.dataset("refs").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_reference_data(&[survivor]);
            })
            .unwrap();
        session.root().delete("doomed").unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("added").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![4, 5, 6]);
    drop(file);
}

/// An in-file copy re-emits its source's element bytes verbatim, which for an
/// object-reference dataset means re-emitting addresses. The copy of `refs`
/// would land pointing at `g/inner`, which the same commit deletes, so the
/// copied elements are screened exactly as a staged dataset's are and the
/// commit is rejected (issue #317).
#[test]
fn a_copy_of_a_reference_dataset_beside_a_delete_is_refused() {
    let (fixture, _) = write_reference_fixture("hdf5_pure_edit_ref_copy_delete.h5");
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.copy("refs", "refs_copy").unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// The other half of that rule: with nothing deleted there is no reclaimed
/// space to point into, so the same copy commits and both datasets dereference
/// to the same object (issue #317).
///
/// The companion to `copy_same_file_still_allows_variable_length_attribute`:
/// an in-file copy keeps addresses valid by sharing the file, and only a
/// removal in the same commit takes that away.
#[test]
fn a_copy_of_a_reference_dataset_without_a_delete_still_works() {
    let (fixture, _) = write_reference_fixture("hdf5_pure_edit_ref_copy_plain.h5");

    fixture.edit(|session| {
        session.copy("refs", "refs_copy").unwrap();
    });

    let file = fixture.reopen();
    for name in ["refs", "refs_copy"] {
        let targets = file.dataset(name).unwrap().dereference().unwrap();
        assert_eq!(targets.len(), 1, "{name}");
        let Object::Dataset(ds) = &targets[0] else {
            panic!("{name}: expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(ds.read::<i32>().unwrap().len(), 512, "{name}");
    }
    drop(file);
}

/// A copy of a reference dataset commits *beside* a delete when the reference
/// names something the delete does not take: `refs` points at `g/inner`, and
/// `scratch` is what goes away (issue #317).
///
/// This is what makes the copy screen a test of where the copied addresses
/// point, not of whether the commit deletes anything. The distinction is
/// not academic: every successful delete reclaims at least the deleted object's
/// own header, so a screen gated on "this commit deletes something" would
/// reject every copy of a reference dataset in any commit that removes
/// anything at all.
#[test]
fn a_copy_of_a_reference_dataset_is_allowed_beside_an_unrelated_delete() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_copy_unrelated.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
        b.create_dataset("refs").with_path_references(&["g/inner"]);
    });

    {
        let session = fixture.open_rw();
        session.root().create_group("scratch").unwrap();
        session.commit().unwrap();
        session.copy("refs", "refs_copy").unwrap();
        session.root().delete("scratch").unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    let file = fixture.reopen();
    let targets = file.dataset("refs_copy").unwrap().dereference().unwrap();
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![1, 2, 3]);
    drop(file);
}

#[test]
fn a_reference_address_to_an_edited_group_resolves_after_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_addr_edited_group.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
        b.create_dataset("refs").with_path_references(&["g"]);
    });

    let g_addr = {
        let file = fixture.reopen();
        let raw = file.dataset("refs").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added_raw", |b| {
                b.with_reference_data(&[g_addr]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("added_path", |b| {
                b.with_path_references(&["g"]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("g/newthing", |b| {
                b.with_data::<i32>(&[9]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    for ds_name in ["refs", "added_raw", "added_path"] {
        let target = &file.dataset(ds_name).unwrap().dereference().unwrap()[0];
        let Object::Group(g) = target else {
            panic!("{ds_name}: expected a group reference, got {target:?}");
        };
        let mut names = g.datasets().unwrap();
        names.sort();
        assert_eq!(
            names,
            vec!["inner".to_owned(), "newthing".to_owned()],
            "{ds_name}"
        );
    }
    drop(file);
}

#[test]
fn a_reference_address_to_a_dataset_with_edited_attributes_resolves_after_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_addr_edited_dataset.h5", |b| {
        b.create_dataset("d").with_data::<i32>(&[11, 22, 33]);
        b.create_dataset("refs").with_path_references(&["d"]);
    });

    let d_addr = {
        let file = fixture.reopen();
        let raw = file.dataset("refs").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added_path", |b| {
                b.with_path_references(&["d"]);
            })
            .unwrap();
        session
            .dataset("d")
            .unwrap()
            .set_attr("tag", AttrValue::I32(1))
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }
    assert_eq!(fixture.bytes(), before);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added_raw", |b| {
                b.with_reference_data(&[d_addr]);
            })
            .unwrap();
        session
            .dataset("d")
            .unwrap()
            .set_attr("tag", AttrValue::I32(1))
            .unwrap();
    });

    let file = fixture.reopen();
    for ds_name in ["refs", "added_raw"] {
        let target = &file.dataset(ds_name).unwrap().dereference().unwrap()[0];
        let Object::Dataset(ds) = target else {
            panic!("{ds_name}: expected a dataset reference, got {target:?}");
        };
        assert_eq!(ds.read::<i32>().unwrap(), vec![11, 22, 33], "{ds_name}");
        assert_eq!(ds.attrs().unwrap()["tag"], AttrValue::I32(1), "{ds_name}");
    }
    drop(file);
}

/// A datatype mixing an object reference this crate can locate with one it
/// cannot is rejected, not screened half-way (issue #317).
///
/// This is the shape that defeats a screen keyed on "did the walker find any
/// slots": the 8-byte member yields one, so the list is non-empty, and a screen
/// that took that for "this type is walkable" would write the other member's
/// address unexamined. `embedded_reference_slots` reports the whole datatype as
/// unaddressable instead, which is what its fall-through arm requests
/// `datatype_holds_object_reference` in order to know.
///
/// The variable-length half is what libhdf5 writes (`H5T_VLEN`
/// of `H5T_STD_REF_OBJ`), so a plain `copy` reaches it. The 16-byte reference is
/// this crate's own construction. Both arrive through `with_raw_data`, which
/// takes whatever `Datatype` it is given.
#[rstest]
#[case::wide_reference(Datatype::Reference(ReferenceType::new(const { NonZeroU32::new(16).unwrap() }, ReferenceKind::Object)))]
#[case::variable_length(Datatype::VariableLength(VariableLengthType::sequence(Datatype::Reference(ReferenceType::new(const { NonZeroU32::new(8).unwrap() }, ReferenceKind::Object)))))]
fn a_datatype_mixing_locatable_and_unlocatable_references_is_refused(#[case] second: Datatype) {
    let (fixture, inner) = write_reference_fixture("hdf5_pure_edit_ref_mixed.h5");
    let before = fixture.bytes();

    let dt: Datatype = CompoundTypeBuilder::with_size(const { NonZeroU32::new(24).unwrap() })
        .field(
            "locatable",
            0,
            Datatype::Reference(ReferenceType::new(
                const { NonZeroU32::new(8).unwrap() },
                ReferenceKind::Object,
            )),
        )
        .field("other", 8, second)
        .build()
        .unwrap()
        .into();
    // The locatable reference is null. The unsupported member contains the deleted object's address.
    let mut element = vec![0u8; 24];
    element[8..16].copy_from_slice(&inner.to_le_bytes());

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added", |b| {
                b.with_raw_data(dt.clone(), element.clone(), 1);
            })
            .unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes sits in a datatype whose addresses this screen cannot read — a width other than eight, a dataset-region reference, a variable length of them, or a compound holding one beside a reference it can read — so it cannot be checked against what this commit vacates\nHINT: supply 8-byte object references",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// A **dataset-region** reference is rejected beside a delete, like every other
/// reference whose address this screen cannot read (issue #317).
///
/// Its element bytes are a global-heap id, and the object address sits in the
/// heap object that id refers to: one indirection further out than the element
/// bytes this screen walks. So it is unreadable, not absent, which is why
/// `datatype_holds_object_address` counts it and the walker declines to map it.
/// Nothing in this crate builds one. `with_raw_data` and an in-file `copy` of a
/// C-written file are the doors.
#[test]
fn a_dataset_region_reference_is_refused_beside_a_delete() {
    let (fixture, inner) = write_reference_fixture("hdf5_pure_edit_ref_region.h5");
    let before = fixture.bytes();

    let mut element = vec![0u8; 12];
    element[..8].copy_from_slice(&inner.to_le_bytes());

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added", |b| {
                b.with_raw_data(
                    Datatype::Reference(ReferenceType::new(
                        const { NonZeroU32::new(12).unwrap() },
                        ReferenceKind::DatasetRegion,
                    )),
                    element.clone(),
                    1,
                );
            })
            .unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes sits in a datatype whose addresses this screen cannot read — a width other than eight, a dataset-region reference, a variable length of them, or a compound holding one beside a reference it can read — so it cannot be checked against what this commit vacates\nHINT: supply 8-byte object references",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

#[rstest]
#[case::refiltered(
    |session: &File| {
        let incompressible: Vec<i32> = (0..64)
            .map(|i: i32| i.wrapping_mul(0x9E37_79B1u32 as i32))
            .collect();
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&incompressible);
            })
            .unwrap();
    },
    (0..64)
        .map(|i: i32| i.wrapping_mul(0x9E37_79B1u32 as i32))
        .collect::<Vec<i32>>(),
)]
#[case::append(
    |session: &File| {
        session
            .dataset("d")
            .unwrap()
            .append_staged(|a| {
                a.append::<i32>(&[9]);
            })
            .unwrap();
    },
    [&[0i32; 64][..], &[9i32][..]].concat(),
)]
fn a_reference_address_to_a_written_dataset_resolves_after_commit(
    #[case] write_dataset: fn(&File),
    #[case] expected: Vec<i32>,
) {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_written.h5", |b| {
        Unlimited::new("d", &[0i32; 64], 16)
            .filters(&[Filter::Deflate(DeflateLevel::Six)])
            .add_to(b);
        b.create_dataset("refs").with_path_references(&["d"]);
    });

    let d_addr = {
        let file = fixture.reopen();
        let raw = file.dataset("refs").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added_path", |b| {
                b.with_path_references(&["d"]);
            })
            .unwrap();
        write_dataset(&session);
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset targets a path this commit is still writing\nHINT: use separate commits",
        );
        session.close().unwrap();
    }
    assert_eq!(fixture.bytes(), before);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_reference_data(&[d_addr]);
            })
            .unwrap();
        write_dataset(session);
    });

    let file = fixture.reopen();
    for ds_name in ["refs", "added"] {
        let target = &file.dataset(ds_name).unwrap().dereference().unwrap()[0];
        let Object::Dataset(ds) = target else {
            panic!("{ds_name}: expected a dataset reference, got {target:?}");
        };
        assert_eq!(ds.read::<i32>().unwrap(), expected, "{ds_name}");
    }
    drop(file);
}

/// An address referring to an object the commit leaves alone still commits, even
/// though the commit rewrites *something*: it rebuilds the root group, as every
/// commit does (issue #317).
///
/// This is what keeps the moved-header half a screen, not a ban: every
/// commit that reaches the screen has rebuilt its root group, so the list of
/// rewritten headers is never empty, and a gate on "does this commit rewrite
/// anything" would reject every supplied address there is.
#[test]
fn a_reference_address_to_an_object_this_commit_leaves_alone_is_accepted() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_addr_untouched.h5", |b| {
        b.create_dataset("d").with_data::<i32>(&[11, 22, 33]);
        b.create_dataset("refs").with_path_references(&["d"]);
    });

    let d_addr = {
        let file = fixture.reopen();
        let raw = file.dataset("refs").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_reference_data(&[d_addr]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let target = &file.dataset("added").unwrap().dereference().unwrap()[0];
    let Object::Dataset(ds) = target else {
        panic!("expected a dataset reference, got {target:?}");
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![11, 22, 33]);
    drop(file);
}

/// The screen reads every element, not just the first: here element 0 refers to a
/// survivor and element 1 refers to the deleted object (issue #317).
#[test]
fn a_hazardous_reference_past_the_first_element_is_found() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_addr_second_element.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
        let mut keep = b.create_group("keep");
        keep.create_dataset("survivor").with_data::<i32>(&[4, 5, 6]);
        b.add_group(keep.finish());
        b.create_dataset("probe")
            .with_path_references(&["keep/survivor", "g/inner"]);
    });

    let (survivor, inner) = {
        let file = fixture.reopen();
        let raw = file.dataset("probe").unwrap().read_raw().unwrap();
        (
            u64::from_le_bytes(raw[..8].try_into().unwrap()),
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
        )
    };
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("added", |b| {
                b.with_reference_data(&[survivor, inner]);
            })
            .unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// A copied *group* is screened through its whole subtree, not just at its root:
/// the reference dataset here is a child of the group being copied (issue #317).
#[test]
fn a_copied_groups_subtree_is_screened() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_copy_subtree.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
        let mut holder = b.create_group("holder");
        holder
            .create_dataset("refs")
            .with_path_references(&["g/inner"]);
        b.add_group(holder.finish());
    });
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.copy("holder", "holder_copy").unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// Build a file with a *chunked* object-reference dataset `crefs` holding two
/// references to `keep/survivor`, alongside a group `g` to delete.
fn write_chunked_reference_file(path: &Path) {
    let mut b = FileBuilder::new();
    let mut g = b.create_group("g");
    g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
    b.add_group(g.finish());
    let mut keep = b.create_group("keep");
    keep.create_dataset("survivor").with_data::<i32>(&[4, 5, 6]);
    b.add_group(keep.finish());
    b.create_dataset("crefs")
        .with_path_references(&["keep/survivor", "keep/survivor"])
        .with_chunks(&[1]);
    b.write(path).unwrap();
}

/// A copy of a *chunked* object-reference dataset is rejected beside a delete
/// even though the address it holds is fine, because this path cannot inspect it:
/// the copy carries `chunk_bytes` exactly as the source stored them, filters
/// and all, and never decodes them (issue #317).
///
/// `crefs` refers to `keep/survivor` and the delete takes `g`, so the rejection can
/// only be coming from the datatype. This is the one place the screen is
/// conservative, and it is the same limit that makes `repack` reject a chunked
/// object-reference dataset outright.
#[test]
fn a_chunked_reference_copy_beside_a_delete_is_refused() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_ref_copy_chunked.h5",
        write_chunked_reference_file,
    );
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.copy("crefs", "dup").unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a chunked object-reference dataset cannot be copied in a commit that also deletes objects: its addresses live inside chunks this path does not decode\nHINT: use separate commits",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// The chunked rejection above is gated on the commit reclaiming something: with
/// nothing deleted, a chunked object-reference dataset copies like any other
/// and both copies still dereference (issue #317).
///
/// Without that gate the screen would take a capability away from every commit
/// and not from the ones where an address could have gone stale.
#[test]
fn a_chunked_reference_copy_without_a_delete_still_works() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_ref_copy_chunked_ok.h5",
        write_chunked_reference_file,
    );

    fixture.edit(|session| {
        session.copy("crefs", "dup").unwrap();
    });

    let file = fixture.reopen();
    for name in ["crefs", "dup"] {
        let targets = file.dataset(name).unwrap().dereference().unwrap();
        assert_eq!(targets.len(), 2, "{name}");
        let Object::Dataset(ds) = &targets[0] else {
            panic!("{name}: expected a dataset reference, got {:?}", targets[0]);
        };
        assert_eq!(ds.read::<i32>().unwrap(), vec![4, 5, 6], "{name}");
    }
    drop(file);
}

/// Build a file whose `crefs` dataset holds one object reference to `g/inner`
/// through a **committed** (shared) datatype.
fn write_committed_reference_file(path: &Path) {
    let mut b = FileBuilder::new();
    b.commit_datatype(
        "reftype",
        Datatype::Reference(ReferenceType::new(
            const { NonZeroU32::new(8).unwrap() },
            ReferenceKind::Object,
        )),
    );
    let mut g = b.create_group("g");
    g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
    b.add_group(g.finish());
    b.create_dataset("crefs")
        .with_path_references(&["g/inner"])
        .with_committed_datatype("reftype");
    b.write(path).unwrap();
}

/// A committed (shared) datatype is *resolved* before the copy's elements are
/// screened, so a copy whose named type turns out to be an object reference is
/// caught by address like any other (issue #317).
///
/// Without the resolution step there is nothing to parse at a shared Datatype
/// message (its body is a pointer into the file's shared-message storage) and
/// this copy would go through unscreened.
#[test]
fn a_copy_of_a_committed_reference_datatype_is_screened() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_ref_copy_committed.h5",
        write_committed_reference_file,
    );
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.copy("crefs", "dup").unwrap();
        session.root().delete("g").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before);
}

/// The other side of that resolution: a committed datatype that is *not* a
/// reference is screened and passes, so a copy of an object with a named type
/// still commits beside a delete (issue #317).
///
/// Rejecting every committed datatype would have been the easy way to stay safe
/// at the shared Datatype message, and would have taken this with it.
///
/// The dataset carries a committed datatype *and* an attribute whose own
/// datatype is committed, which are two different indirections: the first is a
/// shared Datatype message, the second a shared field inside an ordinary
/// Attribute message. Both have to be followed for this copy to go through.
#[test]
fn a_copy_of_a_committed_ordinary_datatype_still_commits_beside_a_delete() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_ref_copy_committed_ok.h5", |b| {
        b.commit_datatype("mytype", Datatype::f64());
        b.commit_datatype("counttype", Datatype::i32());
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
        let ds = b.create_dataset("src");
        ds.with_data::<f64>(&[1.5, 2.5])
            .with_committed_datatype("mytype");
        ds.set_attr_committed("count", AttrValue::I32(7), "counttype");
    });

    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
        session.root().delete("g").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("dup").unwrap().read::<f64>().unwrap(),
        [1.5, 2.5]
    );
    // Compared against the source's, not against a literal: what
    // matters here is that the copy carried the attribute across, not how the
    // reader widens an `i32`.
    assert_eq!(
        file.dataset("dup").unwrap().attrs().unwrap(),
        file.dataset("src").unwrap().attrs().unwrap()
    );
    test_util_hdf5::assertion::path_not_found(file.group("g").unwrap_err(), "g");
    drop(file);
}

/// A group's added datasets are placed in staging order, which is the order
/// `preflight_reference_targets` replays.
///
/// Two *reference* datasets in one group sort together (`sort_by_key` is
/// stable), so staging order alone decides which is placed first and therefore
/// whether the second can resolve the first. That makes the agreement between
/// the preflight's replay and the apply loop's own placement observable: if
/// they disagreed, this commit would pass every guard and then fail with
/// "still writing" having already written part of itself.
#[test]
fn a_reference_datasets_placement_order_is_the_order_the_preflight_proved() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_ref_placement_order.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("first", |b| {
                b.with_path_references(&["original"]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("second", |b| {
                b.with_path_references(&["first"]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let via_second = file.dataset("second").unwrap().dereference().unwrap();
    assert_eq!(via_second.len(), 1);
    let Object::Dataset(ds) = &via_second[0] else {
        panic!("expected a dataset reference, got {:?}", via_second[0]);
    };
    let via_first = ds.dereference().unwrap();
    assert_eq!(via_first.len(), 1);
    let Object::Dataset(d) = &via_first[0] else {
        panic!("expected a dataset reference, got {:?}", via_first[0]);
    };
    assert_eq!(d.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

/// Patching the path references would overwrite the `u64` values (issue #321).
#[test]
fn replacing_a_builders_data_drops_the_reference_targets_that_described_it() {
    let path = temp::temp_path("hdf5_pure_edit_raw_data_drops_reference_targets.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("target").with_data::<i32>(&[7]);
    b.create_dataset("d")
        .with_path_references(&["target", "target"])
        .with_data::<u64>(&[0xAAAA_AAAA, 0xBBBB_BBBB]);
    b.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<u64>().unwrap(),
        vec![0xAAAA_AAAAu64, 0xBBBB_BBBB],
        "the dropped reference targets were patched over the staged values"
    );
}

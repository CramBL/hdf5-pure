use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::MaxExtent;
use test_util::temp;
use test_util_hdf5::session::{self, EditFixture};

use super::support;

// ---------------------------------------------------------------------------
// Replacing an object at its own path in one commit (issue #305)
// ---------------------------------------------------------------------------

/// A file holding one dataset and one populated group, both at the root, for the
/// replacement tests below to rotate.
fn write_rotation_starter(path: &Path) {
    let mut b = FileBuilder::new();
    b.create_dataset("slot").with_data::<f64>(&[1.0, 2.0, 3.0]);
    b.create_dataset("bystander").with_data::<i32>(&[42]);
    b.write(path).unwrap();

    let session = session::open_rw(path).unwrap();
    session.root().create_group("g").unwrap();
    session.root().create_group("g/sub").unwrap();
    session
        .root()
        .create_dataset("g/inner", |b| {
            b.with_data::<i32>(&[7, 8]);
        })
        .unwrap();
    session.commit().unwrap();
    session.close().unwrap();
}

#[test]
fn a_dataset_is_replaced_at_its_own_path_in_one_commit() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_replace_dataset.h5", write_rotation_starter);

    fixture.edit(|session| {
        session.root().delete("slot").unwrap();
        session
            .root()
            .create_dataset("slot", |b| {
                b.with_data::<i32>(&[9, 8, 7, 6]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    // The new object, not the old one, and not both: the datatype changed from
    // f64 to i32 and the length from 3 to 4, so a surviving original decodes with
    // the wrong shape, not as plausible data.
    let slot = file.dataset("slot").unwrap();
    assert_eq!(slot.shape().unwrap(), vec![4]);
    assert_eq!(slot.read::<i32>().unwrap(), vec![9, 8, 7, 6]);
    // Exactly one link named `slot`: a replacement removes the original's link
    // and does not add a second one beside it.
    assert_eq!(
        file.root()
            .iter_datasets()
            .unwrap()
            .filter(|(n, _)| n == "slot")
            .count(),
        1
    );
    assert_eq!(
        file.dataset("bystander").unwrap().read::<i32>().unwrap(),
        vec![42]
    );
    assert_eq!(
        file.dataset("g/inner").unwrap().read::<i32>().unwrap(),
        vec![7, 8]
    );
    drop(file);
}

#[test]
fn replacing_a_group_replaces_its_whole_subtree() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_replace_group.h5", write_rotation_starter);

    fixture.edit(|session| {
        session.root().delete("g").unwrap();
        session
            .root()
            .create_group_with("g", |g| {
                g.set_attr("generation", AttrValue::I64(2));
                g.create_dataset("fresh", |b| {
                    b.with_data::<i32>(&[1, 2, 3]);
                });
            })
            .unwrap();
    });

    let file = fixture.reopen();
    // The replacement is a new, empty group configured in the same commit: the
    // original's child is gone and not inherited.
    test_util_hdf5::assertion::path_not_found(file.dataset("g/inner").unwrap_err(), "g/inner");
    assert_eq!(
        file.dataset("g/fresh").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        file.group("g").unwrap().attrs().unwrap()["generation"],
        AttrValue::I64(2)
    );
    assert_eq!(
        file.root()
            .iter_groups()
            .unwrap()
            .filter(|(n, _)| n == "g")
            .count(),
        1
    );
    drop(file);
}

#[test]
fn a_dataset_is_replaced_below_the_root_too() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_replace_nested.h5", write_rotation_starter);

    fixture.edit(|session| {
        session.root().delete("g/inner").unwrap();
        session
            .root()
            .create_dataset("g/inner", |b| {
                b.with_data::<i32>(&[5, 5, 5]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("g/inner").unwrap().read::<i32>().unwrap(),
        vec![5, 5, 5]
    );
    drop(file);
}

#[test]
fn rotating_one_path_in_a_session_stops_growing_the_file() {
    let path = temp::temp_path("hdf5_pure_edit_rotation_bounded.h5");
    write_rotation_starter(&path);

    let mut sizes = Vec::new();
    {
        let session = File::open_rw(&path).unwrap();
        for round in 0..12u32 {
            session.root().delete("slot").unwrap();
            session
                .root()
                .create_dataset("slot", |b| {
                    b.with_data::<i32>(&vec![round as i32; 256]);
                })
                .unwrap();
            session.commit().unwrap();
            sizes.push(session.file_size());
        }
    }

    // The first two rounds establish reusable extents and aggregate reservations.
    let ceiling = sizes[..2].iter().copied().max().unwrap();
    assert!(
        sizes[2..].iter().all(|&s| s <= ceiling),
        "the file grew past its second-round size under rotation: {sizes:?}"
    );

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("slot").unwrap().read::<i32>().unwrap(),
        vec![11i32; 256]
    );
    drop(file);
}

#[test]
fn an_addition_below_a_path_needs_that_path_replaced_too() {
    // Replacing `g` makes an addition below it unambiguous: `g/added` is placed
    // in the group this commit builds, not in the one it removes.
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_replace_descendant_ok.h5",
        write_rotation_starter,
    );
    fixture.edit(|session| {
        session.root().delete("g").unwrap();
        session.root().create_group("g").unwrap();
        session
            .root()
            .create_dataset("g/added", |b| {
                b.with_data::<i32>(&[1, 2]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("g/added").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("g/inner").unwrap_err(), "g/inner");
    drop(file);

    // Without that replacement it is the ambiguity the rejection exists for: the
    // addition refers to a group whose own link this commit removes.
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_replace_descendant.h5",
        write_rotation_starter,
    );
    let before = fixture.bytes();
    let session = fixture.open_rw();
    session.root().delete("g").unwrap();
    session
        .root()
        .create_dataset("g/added", |b| {
            b.with_data::<i32>(&[1]);
        })
        .unwrap();
    let err = session.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits",
    );
    // The rejection is a preflight, so not a byte of the file changed.
    session.close().unwrap();
    assert_eq!(fixture.bytes(), before);
}

#[test]
fn a_group_and_a_dataset_replace_each_other() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_replace_kind_swap.h5",
        write_rotation_starter,
    );

    // A dataset over a group: the whole subtree goes with the link.
    fixture.edit(|session| {
        session.root().delete("g").unwrap();
        session
            .root()
            .create_dataset("g", |b| {
                b.with_data::<i32>(&[4, 5, 6]);
            })
            .unwrap();
    });
    {
        let file = fixture.reopen();
        assert_eq!(
            file.dataset("g").unwrap().read::<i32>().unwrap(),
            vec![4, 5, 6]
        );
        // `g` refers to a dataset now, so opening it as a group is rejected at the
        // lookup (issue #352) and not handed back as a handle whose calls
        // fail one at a time.
        assert!(
            matches!(file.group("g"), Err(Error::NotAGroup(p)) if p == "g"),
            "`g` still opens as a group"
        );
        let error = file.dataset("g/inner").unwrap_err();
        assert!(
            matches!(&error, Error::NotAGroup(path) if path == "g"),
            "{error:?}"
        );
        let error = file.group("g/sub").unwrap_err();
        assert!(
            matches!(&error, Error::NotAGroup(path) if path == "g"),
            "{error:?}"
        );
    }

    // And a group back over that dataset.
    fixture.edit(|session| {
        session.root().delete("g").unwrap();
        session
            .root()
            .create_group_with("g", |g| {
                g.create_dataset("back", |b| {
                    b.with_data::<i32>(&[7]);
                });
            })
            .unwrap();
    });
    let file = fixture.reopen();
    // The mirror of the rejection above, and the same shape: a kind, not an
    // absence.
    assert!(
        matches!(file.dataset("g"), Err(Error::NotADataset(p)) if p == "g"),
        "`g` still resolves as a dataset"
    );
    assert_eq!(
        file.dataset("g/back").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    drop(file);
}

#[test]
fn a_staged_edit_to_a_replaced_object_is_refused() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_replace_edited.h5", write_rotation_starter);

    // `g` is replaced by a *dataset*, so the group-attribute edit at the same
    // path can only mean the group being removed. A replacement makes every
    // path under it refer to the new object, and there is no new group here to
    // carry the attribute.
    let session = fixture.open_rw();
    // Taken before the replacement is staged: once it is, `g` refers to the staged
    // dataset, so this is the only way to hold the group being removed.
    let doomed = session.group("g").unwrap();
    session.root().delete("g").unwrap();
    session
        .root()
        .create_dataset("g", |b| {
            b.with_data::<i32>(&[1]);
        })
        .unwrap();
    assert!(
        matches!(session.group("g"), Err(Error::NotAGroup(p)) if p == "g"),
        "`g` names the staged dataset before the commit, not the group it replaces"
    );
    doomed.set_attr("generation", AttrValue::I64(1)).unwrap();
    let err = session.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a staged edit names a group at or under a replaced path that this commit does not itself create\nHINT: create it in the same commit, or use separate commits",
    );
    // A handle keeps the session (and its exclusive lock) alive until it is
    // dropped. On Windows that lock is mandatory, so the reopen below needs
    // both gone.
    drop(doomed);
    session.close().unwrap();
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("g/inner").unwrap().read::<i32>().unwrap(),
        vec![7, 8]
    );
    drop(file);

    // The same rule one level down: `g` is replaced by a group this time, but
    // `g/sub` refers to the *original's* subgroup, which the replacement does not
    // create. Rejected for the same reason and by the same guard.
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_replace_edited_child.h5",
        write_rotation_starter,
    );
    let before = fixture.bytes();
    let session = fixture.open_rw();
    session.root().delete("g").unwrap();
    session.root().create_group("g").unwrap();
    session
        .group("g/sub")
        .unwrap()
        .set_attr("generation", AttrValue::I64(1))
        .unwrap();
    let err = session.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a staged edit names a group at or under a replaced path that this commit does not itself create\nHINT: create it in the same commit, or use separate commits",
    );
    session.close().unwrap();
    assert_eq!(fixture.bytes(), before);
}

#[test]
fn a_copy_replaces_an_object_at_its_own_path() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_replace_by_copy.h5", write_rotation_starter);

    // A copy is linked into its parent by the same apply-loop step as a created
    // dataset, and after the same removal, so it replaces a path too.
    fixture.edit(|session| {
        session.root().delete("slot").unwrap();
        session.copy("g/inner", "slot").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("slot").unwrap().read::<i32>().unwrap(),
        vec![7, 8]
    );
    // The copy's source is untouched, and the replaced original is gone and not
    // shadowed: it held f64, so a surviving link decodes with the wrong type.
    assert_eq!(
        file.dataset("g/inner").unwrap().read::<i32>().unwrap(),
        vec![7, 8]
    );
    assert_eq!(file.dataset("slot").unwrap().shape().unwrap(), vec![2]);
    drop(file);
}

#[test]
fn a_copy_reading_from_a_replaced_path_is_refused() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_replace_copy_source.h5",
        write_rotation_starter,
    );
    let before = fixture.bytes();

    // A copy takes its bytes from the pre-commit file. Reading from a path this
    // same commit replaces would put the *original* at `backup` while the
    // replacement lands at `slot`, so one commit would produce two different
    // objects from one path with nothing to say so.
    {
        let session = fixture.open_rw();
        session.root().delete("slot").unwrap();
        session
            .root()
            .create_dataset("slot", |b| {
                b.with_data::<i32>(&[9, 9, 9, 9]);
            })
            .unwrap();
        session.copy("slot", "backup").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a copy in this commit reads from a path the same commit replaces\nHINT: use separate commits",
        );
        session.close().unwrap();
        assert_eq!(fixture.bytes(), before);
    }

    // Reading from inside a replaced *group* is the same conflict one level down.
    {
        let session = fixture.open_rw();
        session.root().delete("g").unwrap();
        session
            .root()
            .create_group_with("g", |g| {
                g.create_dataset("inner", |b| {
                    b.with_data::<i32>(&[7, 7, 7, 7, 7]);
                });
            })
            .unwrap();
        session.copy("g/inner", "backup").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a copy in this commit reads from a path the same commit replaces\nHINT: use separate commits",
        );
        session.close().unwrap();
        assert_eq!(fixture.bytes(), before);
    }

    // A source that is deleted but *not* replaced is unambiguous (that is a
    // move) and stays allowed.
    fixture.edit(|session| {
        session.copy("slot", "moved").unwrap();
        session.root().delete("slot").unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("moved").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("slot").unwrap_err(), "slot");
    drop(file);
}

/// A commit rejected for one pair of edits discards the valid edits staged
/// beside it.
///
/// Three of the five edits staged here are valid, and the deletion/addition
/// pair is rejected. A second `commit()` applies none of the three, so the
/// file keeps the bytes it started with.
#[test]
fn a_rejected_commit_discards_its_other_staged_edits() {
    let fixture = EditFixture::from_builder("hdf5_pure_refused_keeps_staged.h5", |b| {
        let mut g = b.create_group("g");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
    });
    let before = fixture.bytes();

    let session = fixture.open_rw();
    session
        .root()
        .create_dataset("added_a", |b| {
            b.with_data::<i32>(&[10]);
        })
        .unwrap();
    session.root().create_group("newgrp").unwrap();
    session
        .root()
        .set_attr("label", AttrValue::String("v1".into()))
        .unwrap();
    // The rejected pair: a deletion that overlaps an addition under it.
    session.root().delete("g").unwrap();
    session
        .root()
        .create_dataset("g/x", |b| {
            b.with_data::<i32>(&[1]);
        })
        .unwrap();

    let err = session.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits",
    );
    assert!(!session.has_staged_edits());
    session.commit().unwrap();

    session.close().unwrap();
    assert_eq!(
        fixture.bytes(),
        before,
        "a refused commit wrote to the file"
    );
}

/// A commit rejected in its *first* preflight loop must not leave the rest of
/// the batch staged for a later `commit()` to apply on its own (issue #316).
///
/// The overwrite below is rejected by the write preflight, which runs before
/// anything else. The later `commit()` has nothing staged, so the addition
/// beside the overwrite never reaches the file.
#[test]
fn a_commit_after_a_rejection_leaves_the_file_unchanged() {
    let fixture = EditFixture::from_builder("hdf5_pure_refused_no_partial_apply.h5", |b| {
        b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    });
    let before = fixture.bytes();

    let session = fixture.open_rw();
    session
        .root()
        .create_dataset("added_a", |b| {
            b.with_data::<i32>(&[10]);
        })
        .unwrap();
    // Rejected at commit: a value overwrite is not a reshape.
    session
        .dataset("keep")
        .unwrap()
        .write_staged(|b| {
            b.with_data::<i32>(&[1, 2, 3, 4, 5]);
        })
        .unwrap();

    test_util_hdf5::assertion::edit_unsupported(
        &session.commit().unwrap_err(),
        "dataset overwrite shape does not match the on-disk dataset (overwrite, not reshape)",
    );
    session.commit().unwrap();

    session.close().unwrap();
    assert_eq!(
        fixture.bytes(),
        before,
        "a refused commit wrote to the file"
    );
    let file = fixture.reopen();
    test_util_hdf5::assertion::path_not_found(file.dataset("added_a").unwrap_err(), "added_a");
}

/// A rejected commit discards *every* kind of staged edit.
///
/// Each case below stages exactly one edit of one kind, plus the deletion it
/// conflicts with, so the commit's rejection depends on that edit being
/// there. The second `commit()` leaves the file's bytes unchanged only if the
/// edit and the deletion were both discarded, since either one alone would
/// change the file.
#[rstest::rstest]
#[case::dataset_addition("dataset addition", |s: &File, _: &File| {
            s.root()
                .create_dataset("g/added", |b| {
                    b.with_data::<i32>(&[1]);
                })
                .unwrap();
        }, "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits")]
#[case::group_creation("group creation", |s: &File, _: &File| {
            s.root().create_group("g/sub").unwrap();
        }, "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits")]
#[case::group_attribute("group attribute", |s: &File, _: &File| {
            s.group("g")
                .unwrap()
                .set_attr("tag", AttrValue::I32(1))
                .unwrap();
        }, "a deletion overlaps a group-attribute edit in the same commit\nHINT: use separate commits")]
#[case::in_file_copy("in-file copy", |s: &File, _: &File| {
            s.copy("original", "g/copied").unwrap();
        }, "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits")]
#[case::cross_file_copy("cross-file copy", |s: &File, other: &File| {
            s.copy_from(other, "donor", "g/from_other").unwrap();
        }, "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits")]
#[case::value_overwrite("value overwrite", |s: &File, _: &File| {
            s.dataset("g/inner")
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<i32>(&[9, 9, 9, 9]);
                })
                .unwrap();
        }, "a deletion overlaps a staged edit to a dataset in the same commit\nHINT: use separate commits")]
#[case::dataset_attribute("dataset attribute", |s: &File, _: &File| {
            s.dataset("g/inner")
                .unwrap()
                .set_attr("tag", AttrValue::I32(1))
                .unwrap();
        }, "a deletion overlaps a staged edit to a dataset in the same commit\nHINT: use separate commits")]
#[case::append("append", |s: &File, _: &File| {
            s.dataset("g/inner")
                .unwrap()
                .append_staged(|b| {
                    b.append::<i32>(&[5, 6]);
                })
                .unwrap();
        }, "a deletion overlaps a staged edit to a dataset in the same commit\nHINT: use separate commits")]
#[case::second_deletion("second deletion", |s: &File, _: &File| {
            s.root().delete("g/inner").unwrap();
        }, "overlapping deletions in one commit\nHINT: delete the common parent only")]
fn a_rejected_commit_discards_every_kind_of_staged_edit(
    #[case] what: &str,
    #[case] stage: fn(&File, &File),
    #[case] reason: &str,
) {
    let donor_fixture = EditFixture::from_builder("hdf5_pure_restore_kinds_donor.h5", |b| {
        b.create_dataset("donor").with_data::<i32>(&[7]);
    });

    let fixture = EditFixture::from_builder(
        &format!("hdf5_pure_restore_{}.h5", what.replace(' ', "_")),
        |b| {
            b.create_dataset("original").with_data::<i32>(&[0]);
            let mut g = b.create_group("g");
            g.create_dataset("inner")
                .with_data::<i32>(&[1, 2, 3, 4])
                .with_chunks(&[2])
                .with_maxshape(&[MaxExtent::unlimited()]);
            b.add_group(g.finish());
        },
    );
    let before = fixture.bytes();

    {
        let donor = donor_fixture.reopen();
        let session = fixture.open_rw();
        session.root().delete("g").unwrap();
        stage(&session, &donor);

        test_util_hdf5::assertion::edit_unsupported(&session.commit().unwrap_err(), reason);
        assert!(!session.has_staged_edits());
        session.commit().unwrap();
        session.close().unwrap();
        donor.close().unwrap();
    }

    assert_eq!(
        fixture.bytes(),
        before,
        "[{what}] a rejected commit wrote to the file"
    );
}

/// A staging call that rejects stages nothing, even when it carries a batch.
///
/// `create_group_with` records a group, its attributes and its whole subtree in
/// one call, and each dataset is validated as it is staged, so the rejection
/// below arrives with three edits already recorded. They are dropped with it
/// (issue #316), leaving the session as the call found it.
#[test]
fn a_refused_staging_call_stages_none_of_its_batch() {
    let fixture =
        EditFixture::write_with("hdf5_pure_refused_staging_batch.h5", support::write_starter);
    let before = fixture.bytes();

    fixture.edit(|session| {
        // One edit staged beforehand: the rewind must not reach past the call
        // that failed.
        session
            .root()
            .create_dataset("kept", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();

        let err = session
            .root()
            .create_group_with("batch", |g| {
                g.set_attr("tag", AttrValue::I32(1));
                g.create_dataset("good", |b| {
                    b.with_data::<i32>(&[1, 2]);
                });
                // Data that does not match the shape: rejected as it is staged.
                g.create_dataset("bad", |b| {
                    b.with_data::<f64>(&[9.0, 9.0, 9.0]).with_shape(&[7]);
                });
            })
            .unwrap_err();
        let Error::Format(error) = err else {
            panic!("expected a structured shape error, got {err:?}");
        };
        assert_eq!(
            error,
            FormatError::LogicalShapeDataMismatch {
                expected: 56,
                actual: 24,
                element_size: NonZeroU32::new(8).unwrap().into(),
            }
        );
    });

    // Only the edit staged before the rejected call reached the file.
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("kept").unwrap().read::<i32>().unwrap(),
        vec![1]
    );
    test_util_hdf5::assertion::path_not_found(file.group("batch").unwrap_err(), "batch");
    test_util_hdf5::assertion::path_not_found(file.dataset("batch/good").unwrap_err(), "batch");
    drop(file);
    assert_ne!(fixture.bytes(), before);
}

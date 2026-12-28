use test_util_hdf5::session::EditFixture;

use super::support;

#[test]
fn delete_dataset_from_root() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_del_root.h5", |b| {
        b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
        b.create_dataset("remove").with_data::<i32>(&[9, 9]);
    });

    fixture.edit(|session| {
        session.root().delete("remove").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("remove").unwrap_err(), "remove");
}

#[test]
fn delete_nested_group_subtree() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_del_nested.h5", support::write_starter);
    fixture.edit(|session| {
        session.root().create_group("grp").unwrap();
        session
            .root()
            .create_dataset("grp/inner", |b| {
                b.with_data::<i32>(&[5, 6]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("sibling", |b| {
                b.with_data::<i32>(&[7]);
            })
            .unwrap();
    });

    // Delete the whole group `grp` (its subtree becomes unreachable).
    fixture.edit(|session| {
        session.root().delete("grp").unwrap();
    });

    let file = fixture.reopen();
    test_util_hdf5::assertion::path_not_found(file.group("grp").unwrap_err(), "grp");
    test_util_hdf5::assertion::path_not_found(file.dataset("grp/inner").unwrap_err(), "grp");
    // Siblings and original survive.
    assert_eq!(
        file.dataset("sibling").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let mut roots = file.root().datasets().unwrap();
    roots.sort();
    assert_eq!(roots, vec!["original".to_owned(), "sibling".to_owned()]);
    assert!(file.root().groups().unwrap().is_empty());
}

#[test]
fn delete_one_of_nested_then_keep_group() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_del_one.h5", support::write_starter);
    fixture.edit(|session| {
        session.root().create_group("g").unwrap();
        session
            .root()
            .create_dataset("g/a", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("g/b", |b| {
                b.with_data::<i32>(&[2]);
            })
            .unwrap();
    });
    fixture.edit(|session| {
        session.root().delete("g/a").unwrap(); // remove one member, keep the group and g/b
    });

    let file = fixture.reopen();
    test_util_hdf5::assertion::path_not_found(file.dataset("g/a").unwrap_err(), "g/a");
    assert_eq!(file.dataset("g/b").unwrap().read::<i32>().unwrap(), vec![2]);
    assert_eq!(
        file.group("g").unwrap().datasets().unwrap(),
        vec!["b".to_owned()]
    );
}

#[test]
fn add_and_delete_in_one_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_add_del.h5", |b| {
        b.create_dataset("old").with_data::<i32>(&[1]);
    });

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("new", |b| {
                b.with_data::<i32>(&[2]);
            })
            .unwrap();
        session.root().delete("old").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(file.root().datasets().unwrap(), vec!["new".to_owned()]);
    assert_eq!(file.dataset("new").unwrap().read::<i32>().unwrap(), vec![2]);
    test_util_hdf5::assertion::path_not_found(file.dataset("old").unwrap_err(), "old");
}

#[test]
fn delete_missing_or_overlapping_is_rejected() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_del_reject.h5", support::write_starter);
    let before = fixture.bytes();

    // Nothing to delete.
    {
        let session = fixture.open_rw();
        session.root().delete("ghost").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, "ghost");
    }
    assert_eq!(fixture.bytes(), before);

    // Delete /g while adding under it in the same commit → overlap rejected.
    fixture.edit(|session| {
        session.root().create_group("g").unwrap();
    });
    let mid = fixture.bytes();
    {
        let session = fixture.open_rw();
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
    }
    assert_eq!(fixture.bytes(), mid);
}

#[test]
fn the_root_group_cannot_be_deleted() {
    let fixture =
        EditFixture::write_with("hdf5_pure_staged_delete_root.h5", support::write_starter);

    fixture.edit(|session| {
        for name in ["", "/"] {
            let err = session.root().delete(name).unwrap_err();
            test_util_hdf5::assertion::edit_unsupported(
                &err,
                "a write needs a link name, and this path holds none",
            );
        }
        // Rejected when requested, so it cannot go on to make every staged
        // creation in the session look like a replacement of a file object.
        assert!(!session.has_staged_edits());
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        assert_eq!(
            session.dataset("original").unwrap().read::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    });
}

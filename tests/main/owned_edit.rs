//! Owned-handle write surface (issue #148, phase 2b): overwrite values, edit
//! attributes, create subgroups, and delete objects through owned handles on a
//! `File::open_rw` file, applied by `File::commit`. Immediate appends are covered
//! in `owned_append.rs`.

use hdf5_pure::{AttrValue, Error, File};

use test_util_hdf5::file_builder;

#[test]
fn write_overwrites_values_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = File::open_rw(&path).unwrap();
    {
        let mut ds = file.dataset("d").unwrap();
        ds.write(&[10i32, 20, 30]).unwrap(); // staged (same shape)
    }
    // Staged: not visible until commit.
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
}

#[test]
fn set_and_remove_attr() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = File::open_rw(&path).unwrap();
    {
        let mut ds = file.dataset("d").unwrap();
        ds.set_attr("count", AttrValue::I64(42)).unwrap();
        ds.set_attr("unit", AttrValue::String("m/s".into()))
            .unwrap();
    }
    file.commit().unwrap();
    let attrs = file.dataset("d").unwrap().attrs().unwrap();
    assert_eq!(attrs.get("count"), Some(&AttrValue::I64(42)));
    assert_eq!(attrs.get("unit"), Some(&AttrValue::String("m/s".into())));

    {
        let mut ds = file.dataset("d").unwrap();
        ds.remove_attr("count").unwrap();
    }
    file.commit().unwrap();
    assert!(
        !file
            .dataset("d")
            .unwrap()
            .attrs()
            .unwrap()
            .contains_key("count")
    );
}

#[test]
fn create_group_and_delete_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = File::open_rw(&path).unwrap();

    file.root().create_group("newgrp").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.group("newgrp").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );

    file.root().delete("d").unwrap();
    file.commit().unwrap();
    test_util_hdf5::assertion::path_not_found(file.dataset("d").unwrap_err(), "d");
}

#[test]
fn writes_on_readonly_file_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let bytes = std::fs::read(&path).unwrap();
    let file = File::from_bytes(bytes).unwrap();
    let mut ds = file.dataset("d").unwrap();
    assert!(matches!(ds.write(&[9i32]), Err(Error::ReadOnly)));
    assert!(matches!(
        ds.set_attr("x", AttrValue::I64(1)),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(file.commit(), Err(Error::ReadOnly)));
    assert!(matches!(
        file.root().create_group("g"),
        Err(Error::ReadOnly)
    ));
}

#[test]
fn create_dataset_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_dataset("new", |b| {
            b.with_data::<i32>(&[7, 8, 9]).with_shape(&[3]);
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("new").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9]
    );
}

#[test]
fn create_file_and_build_through_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("new.h5");
    let file = File::create(&path).unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_data::<i32>(&[1, 2, 3]).with_shape(&[3]);
        })
        .unwrap();
    file.root().create_group("grp").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        file.group("grp").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
    // Reopen read-only to confirm it persisted as a valid file.
    drop(file);
    let ro = File::open(&path).unwrap();
    assert_eq!(
        ro.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn copy_dataset_within_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = File::open_rw(&path).unwrap();
    file.copy("d", "d_copy").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d_copy").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    // Original is untouched.
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

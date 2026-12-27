#![cfg(all(feature = "__libhdf5-1.10", unix))]

use std::fs;

use hdf5_pure::{File, FileBuilder};
use libhdf5::{MajorErrorCode, MinorErrorCode, OpenMode};

use test_util_hdf5::assertion;
use test_util_hdf5::dataset::{self, Unlimited};

#[test]
fn libhdf5_rejects_editing_a_file_open_for_reading() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data(&[1i32, 2, 3]);
    builder.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let reader = File::open(&path).unwrap();
    let error = libhdf5::File::open_rw(&path).unwrap_err();
    assert!(error.contains_major(MajorErrorCode::File), "{error}");
    assert!(
        error.contains_minor(MinorErrorCode::CantLockFile),
        "{error}"
    );
    assert_eq!(fs::read(&path).unwrap(), before);

    drop(reader);
    libhdf5::File::open_rw(&path).unwrap().close().unwrap();
}

#[test]
fn open_rejects_a_file_libhdf5_has_open_for_editing() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    FileBuilder::new().write(&path).unwrap();

    let editor = libhdf5::File::open_rw(&path).unwrap();
    assertion::file_locked(File::open(&path).unwrap_err(), &path);

    editor.close().unwrap();
    File::open(&path).unwrap();
}

#[test]
fn both_libraries_read_one_file_at_the_same_time() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data(&[1i32, 2, 3]);
    builder.write(&path).unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    let pure = File::open(&path).unwrap();
    assert_eq!(
        native.dataset("values").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        pure.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
}

#[test]
fn open_swmr_writer_starts_beside_an_attached_libhdf5_swmr_reader() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    Unlimited::new("values", &[1i32, 2, 3], 1).pure_create(&path);

    let reader = libhdf5::File::open_as(&path, OpenMode::ReadSWMR).unwrap();
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("values")
        .unwrap()
        .append(&[4i32, 5])
        .unwrap();
    writer.close().unwrap();
    reader.close().unwrap();

    assert_eq!(
        dataset::read_libhdf5::<i32>(&path, "values"),
        [1, 2, 3, 4, 5]
    );
}

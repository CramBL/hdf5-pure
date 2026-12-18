#![cfg(all(feature = "__libhdf5-1.10", unix))]

use std::fs;

use hdf5_pure::{File, FileBuilder};
use rstest::rstest;

use test_util_hdf5::assertion;

#[rstest]
#[case::read_only(false)]
#[case::read_write(true)]
fn a_file_libhdf5_holds_open_is_rejected_and_keeps_its_bytes(#[case] writable: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();

    let holder = if writable {
        libhdf5::File::open_rw(&path)
    } else {
        libhdf5::File::open(&path)
    }
    .unwrap();
    let before = fs::read(&path).unwrap();

    assertion::file_locked(FileBuilder::new().write(&path).unwrap_err(), &path);
    assertion::file_locked(File::create(&path).unwrap_err(), &path);

    assert_eq!(fs::read(&path).unwrap(), before);
    holder.close().unwrap();
    FileBuilder::new().write(&path).unwrap();
    assert_eq!(
        libhdf5::File::open(&path).unwrap().member_names().unwrap(),
        Vec::<String>::new()
    );
}

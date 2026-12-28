//! OS advisory file-locking behavior of editors and readers (issue #73). Uses
//! only hdf5-pure (no reference C library), so it runs on every target.
//!
//! `File::open_rw` and the writers of a whole file, such as `File::create` and
//! `FileBuilder::write`, take an exclusive lock, and `File::open` takes a shared one.
//! `File::open_swmr`, `File::open_swmr_writer`, and `File::from_source` take none.
//!
//! The assertions hold on both Unix (advisory `flock`) and Windows (mandatory `LockFileEx`). No
//! test reads without a lock while an editor holds its lock, because Unix permits that read and
//! Windows blocks it.

use std::fs;
use std::path::PathBuf;

use hdf5_pure::{
    Error, File, FileAccessProperties, FileBuilder, FileLocking, ReadSeekSource, RepackOptions,
};
use rstest::rstest;

use test_util_hdf5::assertion;
use test_util_hdf5::dataset::Unlimited;

/// A plain, in-place-editable starter file.
fn write_starter(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    b.write(path).unwrap();
}

/// An unlimited Extensible-Array dataset the SWMR append writer can open.
fn write_appendable(path: &std::path::Path) {
    Unlimited::new("d", &[0i32, 1, 2, 3], 1).pure_create(path);
}

#[test]
fn editor_lock_blocks_a_second_editor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");
    write_starter(&path);

    let session = File::open_rw(&path).unwrap(); // holds the exclusive lock

    // A second editor cannot open the file while the first is alive.
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);

    drop(session); // releases the lock

    // Once the editor is gone, opening (for edit or read) succeeds again.
    File::open_rw(&path).expect("editor should open after the first is dropped");
    File::open(&path).expect("read should succeed after the editor is dropped");
}

#[test]
fn file_close_releases_lock_with_surviving_dataset_handle() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");
    write_starter(&path);

    let file = File::open_rw(&path).unwrap();
    let dataset = file.dataset("d").unwrap();
    file.close().unwrap();

    let err = dataset.read::<i32>().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    File::open(&path).unwrap().close().unwrap();
    File::open_rw(&path).unwrap().close().unwrap();
    drop(dataset);
}

#[test]
fn dataset_outliving_file_close_weak_holds_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");
    write_starter(&path);

    let file = File::open_rw(&path).unwrap();
    let dataset = file.dataset("d").unwrap();
    file.close_weak().unwrap();
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3]);

    drop(dataset);
    File::open_rw(&path).unwrap().close().unwrap();
}

#[test]
fn disabled_locking_takes_no_lock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");
    write_starter(&path);

    // With locking disabled the editor takes no lock at all, so others can still
    // open the file (true on every platform, since nothing is locked).
    let _editor = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();
    File::open(&path).expect("read should succeed: the Disabled editor took no lock");
    File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .expect("a second Disabled editor should open: neither took a lock");
}

#[test]
fn swmr_writer_does_not_lock_so_a_reader_can_follow_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr.h5");
    write_appendable(&path);

    let writer = File::open_swmr_writer(&path).unwrap(); // takes no lock
    writer
        .dataset("d")
        .unwrap()
        .append(&(4..20).collect::<Vec<_>>())
        .unwrap();

    // The writer is still alive: a SWMR reader opens and reads concurrently,
    // which only works because neither side holds an OS lock (on Windows a lock
    // would block the read outright).
    let reader = File::open_swmr(&path).expect("open_swmr should coexist with a live SWMR writer");
    assert_eq!(
        reader.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..20).collect::<Vec<_>>()
    );

    drop(writer);
}

#[test]
fn clear_status_flags_rejects_a_locked_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("locked.h5");
    write_starter(&path);
    let before = fs::read(&path).unwrap();
    let writer = File::open_rw(&path).unwrap();
    let err = File::clear_status_flags(&path).unwrap_err();
    assertion::file_locked(err, &path);
    writer.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
    File::clear_status_flags(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::open(File::open)]
#[case::open_with_options(|path| File::open_with_options(path, FileAccessProperties::new()))]
#[case::open_with_locking(|path| File::open_with_options(
    path,
    FileAccessProperties::new().with_locking(FileLocking::Enabled),
))]
fn open_rw_rejects_a_file_open_for_reading(#[case] open: impl Fn(PathBuf) -> Result<File, Error>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("a")
        .with_data(&[1i32; 1000])
        .with_chunks(&[100]);
    builder
        .create_dataset("b")
        .with_data(&[1i32; 1000])
        .with_chunks(&[100]);
    builder.write(&path).unwrap();

    let reader = open(path.clone()).unwrap();
    assert_eq!(
        reader.dataset("a").unwrap().read::<i32>().unwrap(),
        [1; 1000]
    );
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    assert_eq!(
        reader.dataset("b").unwrap().read::<i32>().unwrap(),
        [1; 1000]
    );

    drop(reader);
    File::open_rw(&path).unwrap().close().unwrap();
}

#[rstest]
#[case::open(|path| File::open(path).map(drop))]
#[case::open_with_options(
    |path| File::open_with_options(path, FileAccessProperties::new()).map(drop)
)]
#[case::repack(|path: PathBuf| {
    hdf5_pure::repack(&path, path.with_extension("repacked"), &RepackOptions::new())
})]
fn a_file_open_for_editing_is_rejected_for_reading(
    #[case] read: impl Fn(PathBuf) -> Result<(), Error>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");
    write_starter(&path);

    let editor = File::open_rw(&path).unwrap();
    assertion::file_locked(read(path.clone()).unwrap_err(), &path);
    editor.close().unwrap();

    read(path).unwrap();
}

#[test]
fn open_reports_a_lock_conflict_before_it_parses_the_superblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid.h5");
    fs::write(&path, b"not an HDF5 file").unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assertion::file_locked(File::open(&path).unwrap_err(), &path);
}

#[test]
fn two_readers_lock_a_file_until_both_are_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared.h5");
    write_starter(&path);

    let first = File::open(&path).unwrap();
    let second = File::open(&path).unwrap();
    assert_eq!(
        first.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        second.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );

    drop(first);
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    drop(second);
    File::open_rw(&path).unwrap().close().unwrap();
}

#[rstest]
#[case::dataset(|file: &File| file.dataset("d"))]
#[case::group(|file: &File| Ok(file.root()))]
fn a_handle_outliving_its_reader_holds_the_lock<T>(
    #[case] open_handle: impl Fn(&File) -> Result<T, Error>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("handle.h5");
    write_starter(&path);

    let reader = File::open(&path).unwrap();
    let handle = open_handle(&reader).unwrap();
    drop(reader);
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);

    drop(handle);
    File::open_rw(&path).unwrap().close().unwrap();
}

#[rstest]
#[case::locking_disabled(|path| File::open_with_options(
    path,
    FileAccessProperties::new().with_locking(FileLocking::Disabled),
))]
#[case::source(|path| {
    File::from_source(ReadSeekSource::new(fs::File::open(path).unwrap()).unwrap())
})]
#[case::swmr_reader(File::open_swmr)]
fn a_reader_without_a_lock_admits_an_editor(#[case] open: impl Fn(PathBuf) -> Result<File, Error>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unlocked.h5");
    write_starter(&path);

    let _reader = open(path.clone()).unwrap();
    File::open_rw(&path).unwrap().close().unwrap();
}

#[cfg(unix)]
#[rstest]
#[case::unset(FileAccessProperties::new())]
#[case::best_effort(FileAccessProperties::new().with_locking(FileLocking::BestEffort))]
#[case::enabled(FileAccessProperties::new().with_locking(FileLocking::Enabled))]
fn open_reads_a_read_only_file_in_a_read_only_directory(#[case] properties: FileAccessProperties) {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("read_only.h5");
    write_starter(&path);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o500)).unwrap();

    let values = File::open_with_options(&path, properties)
        .and_then(|file| file.dataset("d"))
        .and_then(|dataset| dataset.read::<i32>());

    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(values.unwrap(), [1, 2, 3]);
}

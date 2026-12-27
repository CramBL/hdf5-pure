use core::time::Duration;
use std::fs;
use std::path::Path;

use hdf5_pure_engine::File;
use hdf5_pure_engine::FileBuilder;
use rstest::rstest;

use test_util::process::{self, Fixture};

#[rstest]
#[case::file_builder_unset("file-builder", None)]
#[case::file_builder_true("file-builder", Some("TRUE"))]
#[case::file_builder_best_effort("file-builder", Some("BEST_EFFORT"))]
#[case::create_disabled_true("create-disabled", Some("TRUE"))]
#[case::create_disabled_best_effort("create-disabled", Some("BEST_EFFORT"))]
#[case::edit_disabled_true("edit-disabled", Some("TRUE"))]
#[case::edit_disabled_best_effort("edit-disabled", Some("BEST_EFFORT"))]
#[case::read_unset("read", None)]
#[case::read_true("read", Some("TRUE"))]
#[case::read_best_effort("read", Some("BEST_EFFORT"))]
#[case::read_disabled_true("read-disabled", Some("TRUE"))]
#[case::read_disabled_best_effort("read-disabled", Some("BEST_EFFORT"))]
#[case::read_snapshot_true("read-snapshot", Some("TRUE"))]
#[case::read_snapshot_best_effort("read-snapshot", Some("BEST_EFFORT"))]
fn a_locked_file_keeps_its_bytes_when_the_environment_allows_locking(
    #[case] operation: &str,
    #[case] variable: Option<&str>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    fs::write(&path, b"previous contents").unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assert_eq!(open_in_child(&path, operation, variable), "locked");
    drop(holder);

    assert_eq!(fs::read(&path).unwrap(), b"previous contents");
}

// `LockFileEx` locks are mandatory, so Windows rejects a write that skips the lock.
#[cfg(unix)]
#[rstest]
#[case::file_builder("file-builder")]
#[case::create_enabled("create-enabled")]
fn a_locked_file_is_overwritten_when_the_environment_disables_locking(#[case] operation: &str) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    fs::write(&path, b"previous contents").unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assert_eq!(open_in_child(&path, operation, Some("FALSE")), "opened");
    drop(holder);

    File::open(&path).unwrap();
}

// `LockFileEx` locks are mandatory, so Windows rejects a read that skips the lock.
#[cfg(unix)]
#[rstest]
#[case::unset("read-disabled", None)]
#[case::false_value("read", Some("FALSE"))]
fn a_locked_file_is_read_when_locking_is_disabled(
    #[case] operation: &str,
    #[case] variable: Option<&str>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    FileBuilder::new().write(&path).unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assert_eq!(open_in_child(&path, operation, variable), "opened");
}

#[rstest]
#[case::another_reader("read", "opened")]
#[case::create("create-enabled", "locked")]
#[case::editor("edit", "locked")]
#[case::file_builder("file-builder", "locked")]
fn a_file_open_for_reading_admits_only_readers_from_another_process(
    #[case] operation: &str,
    #[case] expected: &str,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    FileBuilder::new().write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let reader = File::open(&path).unwrap();
    assert_eq!(open_in_child(&path, operation, None), expected);
    drop(reader);

    assert_eq!(fs::read(&path).unwrap(), before);
}

fn open_in_child(path: &Path, operation: &str, variable: Option<&str>) -> String {
    let mut command = process::command(env!("CARGO_BIN_EXE_file-opener")).unwrap();
    command
        .arg(path)
        .arg(operation)
        .env_remove("HDF5_USE_FILE_LOCKING")
        .envs(variable.map(|value| ("HDF5_USE_FILE_LOCKING", value)));
    let output = Fixture::spawn(command, Duration::from_secs(30))
        .unwrap()
        .finish()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

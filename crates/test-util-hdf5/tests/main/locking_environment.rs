use std::fs;
use std::path::Path;
use std::time::Duration;

#[cfg(unix)]
use hdf5_pure_engine::File;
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
fn a_locked_file_keeps_its_bytes_when_the_environment_allows_locking(
    #[case] writer: &str,
    #[case] variable: Option<&str>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    fs::write(&path, b"previous contents").unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assert_eq!(overwrite(&path, writer, variable), "locked");
    drop(holder);

    assert_eq!(fs::read(&path).unwrap(), b"previous contents");
}

// `LockFileEx` locks are mandatory, so Windows rejects a write that skips the lock.
#[cfg(unix)]
#[rstest]
#[case::file_builder("file-builder")]
#[case::create_enabled("create-enabled")]
fn a_locked_file_is_overwritten_when_the_environment_disables_locking(#[case] writer: &str) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    fs::write(&path, b"previous contents").unwrap();
    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();

    assert_eq!(overwrite(&path, writer, Some("FALSE")), "overwritten");

    File::open(&path).unwrap();
}

fn overwrite(path: &Path, writer: &str, variable: Option<&str>) -> String {
    let mut command = process::command(env!("CARGO_BIN_EXE_file-overwriter")).unwrap();
    command
        .arg(path)
        .arg(writer)
        .env_remove("HDF5_USE_FILE_LOCKING")
        .envs(variable.map(|value| ("HDF5_USE_FILE_LOCKING", value)));
    let output = Fixture::spawn(command, Duration::from_secs(30))
        .unwrap()
        .finish()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

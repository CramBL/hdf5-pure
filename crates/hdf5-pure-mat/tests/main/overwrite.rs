use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_engine::{Error as Hdf5Error, File};
use hdf5_pure_mat::{Compression, MatBuilder, MatError, Options};
use rstest::rstest;

#[derive(Clone, Copy, Debug)]
enum Writer {
    MatBuilder,
    #[cfg(feature = "serde")]
    ToFile,
    #[cfg(feature = "serde")]
    ToFileWithOptions,
}

impl Writer {
    fn write(self, path: &Path) -> Result<(), MatError> {
        match self {
            Self::MatBuilder => {
                let mut builder = MatBuilder::new(Options::default());
                builder.write_scalar_f64("gain", 2.5).unwrap();
                builder.write(path)
            }
            #[cfg(feature = "serde")]
            Self::ToFile => hdf5_pure_mat::to_file(&Sample { gain: 2.5 }, path),
            #[cfg(feature = "serde")]
            Self::ToFileWithOptions => hdf5_pure_mat::to_file_with_options(
                &Sample { gain: 2.5 },
                path,
                &Options::with_modern_strings(),
            ),
        }
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize)]
struct Sample {
    gain: f64,
}

#[rstest]
#[case::mat_builder(Writer::MatBuilder)]
#[cfg_attr(feature = "serde", case::to_file(Writer::ToFile))]
#[cfg_attr(
    feature = "serde",
    case::to_file_with_options(Writer::ToFileWithOptions)
)]
fn a_locked_destination_is_rejected_and_keeps_its_bytes(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.mat");
    let before = vec![0xA5; 100_000];
    fs::write(&path, &before).unwrap();

    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();
    let error = writer.write(&path).unwrap_err();
    drop(holder);

    let MatError::Hdf5(error @ Hdf5Error::FileLocked(_)) = error else {
        panic!("expected FileLocked, got {error:?}");
    };
    test_util_hdf5::assertion::file_locked(error, &path);
    assert!(fs::read(&path).unwrap() == before, "the file changed");
}

#[rstest]
#[case::mat_builder(Writer::MatBuilder)]
#[cfg_attr(feature = "serde", case::to_file(Writer::ToFile))]
#[cfg_attr(
    feature = "serde",
    case::to_file_with_options(Writer::ToFileWithOptions)
)]
fn a_destination_open_for_reading_is_rejected_and_keeps_its_bytes(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.mat");
    writer.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let reader = File::open(&path).unwrap();
    let error = writer.write(&path).unwrap_err();
    let MatError::Hdf5(error @ Hdf5Error::FileLocked(_)) = error else {
        panic!("expected FileLocked, got {error:?}");
    };
    test_util_hdf5::assertion::file_locked(error, &path);
    drop(reader);

    assert_eq!(fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::mat_builder(Writer::MatBuilder)]
#[cfg_attr(feature = "serde", case::to_file(Writer::ToFile))]
#[cfg_attr(
    feature = "serde",
    case::to_file_with_options(Writer::ToFileWithOptions)
)]
fn an_unlocked_destination_is_overwritten_completely(
    #[case] writer: Writer,
    #[values(3, 100_000)] previous_len: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.mat");
    let fresh = directory.path().join("fresh.mat");
    fs::write(&path, vec![0xA5; previous_len]).unwrap();

    writer.write(&path).unwrap();
    writer.write(&fresh).unwrap();

    assert_eq!(fs::read(&path).unwrap(), fs::read(&fresh).unwrap());
    File::open(&path).unwrap();
}

#[cfg(feature = "serde")]
#[rstest]
#[case::to_file(Writer::ToFile)]
#[case::to_file_with_options(Writer::ToFileWithOptions)]
fn to_file_returns_an_io_error_for_a_missing_parent_directory(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let error = writer
        .write(&directory.path().join("missing").join("data.mat"))
        .unwrap_err();
    let MatError::Io(error) = error else {
        panic!("expected Io, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::NotFound);
}

#[test]
fn mat_builder_returns_an_hdf5_error_for_a_missing_parent_directory() {
    let directory = tempfile::tempdir().unwrap();
    let error = Writer::MatBuilder
        .write(&directory.path().join("missing").join("data.mat"))
        .unwrap_err();
    let MatError::Hdf5(Hdf5Error::Io(error)) = error else {
        panic!("expected Hdf5(Io), got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::NotFound);
}

#[cfg(all(target_os = "linux", feature = "serde"))]
#[rstest]
#[case::to_file(Writer::ToFile)]
#[case::to_file_with_options(Writer::ToFileWithOptions)]
fn to_file_returns_an_io_error_for_a_full_device(#[case] writer: Writer) {
    let error = writer.write(Path::new("/dev/full")).unwrap_err();
    let MatError::Io(error) = error else {
        panic!("expected Io, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::StorageFull);
}

#[cfg(target_os = "linux")]
#[test]
fn mat_builder_returns_an_hdf5_error_for_a_full_device() {
    let error = Writer::MatBuilder
        .write(Path::new("/dev/full"))
        .unwrap_err();
    let MatError::Hdf5(Hdf5Error::Io(error)) = error else {
        panic!("expected Hdf5(Io), got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::StorageFull);
}

#[test]
fn mat_builder_rejects_unsupported_compression_before_output() {
    let directory = tempfile::tempdir().unwrap();
    let existing = directory.path().join("existing.mat");
    let missing = directory.path().join("missing.mat");
    fs::write(&existing, b"previous contents").unwrap();
    let options = Options::default().with_compression(Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: false,
    });

    let error = MatBuilder::new(options).write(&existing).unwrap_err();
    assert!(
        matches!(error, MatError::CompressionNeedsNewerFormat),
        "{error:?}"
    );
    assert_eq!(fs::read(&existing).unwrap(), b"previous contents");

    let error = MatBuilder::new(options).write(&missing).unwrap_err();
    assert!(
        matches!(error, MatError::CompressionNeedsNewerFormat),
        "{error:?}"
    );
    assert!(!missing.exists());
}

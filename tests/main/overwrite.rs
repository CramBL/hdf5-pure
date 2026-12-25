use core::num::NonZeroU64;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use rstest::rstest;

use hdf5_pure::{
    Error, File, FileAccessProperties, FileBuilder, FileCreateProperties, FileLocking, FormatError,
    LibVer, MaxExtent, RepackOptions, SyncPolicy,
};

use test_util_hdf5::assertion;

#[derive(Clone, Copy, Debug)]
enum Writer {
    Create,
    CreateWithOptions,
    FileBuilder,
    Repack,
    RepackToPath,
}

impl Writer {
    fn write(self, path: &Path) -> Result<(), Error> {
        match self {
            Self::Create => File::create(path)?.close(),
            Self::CreateWithOptions => File::create_with_options(
                path,
                FileCreateProperties::new(),
                FileAccessProperties::new(),
            )?
            .close(),
            Self::FileBuilder => builder().write(path),
            Self::Repack => {
                let directory = tempfile::tempdir().unwrap();
                let source = directory.path().join("source.h5");
                builder().write(&source).unwrap();
                hdf5_pure::repack(&source, path, &RepackOptions::new())
            }
            Self::RepackToPath => hdf5_pure::repack_to_path(
                &File::from_bytes(builder().finish().unwrap()).unwrap(),
                path,
                &RepackOptions::new(),
            ),
        }
    }
}

fn builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    builder
}

#[rstest]
#[case::create(Writer::Create)]
#[case::create_with_options(Writer::CreateWithOptions)]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn a_locked_destination_is_rejected_and_keeps_its_bytes(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let before = vec![0xA5; 100_000];
    fs::write(&path, &before).unwrap();

    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();
    assertion::file_locked(writer.write(&path).unwrap_err(), &path);
    drop(holder);

    assert!(fs::read(&path).unwrap() == before, "the file changed");
}

#[rstest]
#[case::create(Writer::Create)]
#[case::create_with_options(Writer::CreateWithOptions)]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn a_destination_open_for_reading_is_rejected_and_keeps_its_bytes(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    writer.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let reader = File::open(&path).unwrap();
    assertion::file_locked(writer.write(&path).unwrap_err(), &path);
    drop(reader);

    assert_eq!(fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::create(Writer::Create)]
#[case::create_with_options(Writer::CreateWithOptions)]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn an_unlocked_destination_is_overwritten_completely(
    #[case] writer: Writer,
    #[values(3, 100_000)] previous_len: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let fresh = directory.path().join("fresh.h5");
    fs::write(&path, vec![0xA5; previous_len]).unwrap();

    writer.write(&path).unwrap();
    writer.write(&fresh).unwrap();

    assert_eq!(fs::read(&path).unwrap(), fs::read(&fresh).unwrap());
    File::open(&path).unwrap();
}

#[test]
fn file_builder_write_rejects_a_file_open_for_editing() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    builder().write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let editor = File::open_rw(&path).unwrap();
    assertion::file_locked(FileBuilder::new().write(&path).unwrap_err(), &path);
    drop(editor);

    assert_eq!(fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::inverted(
    LibVer::V114,
    LibVer::V18,
    FormatError::LibverBoundsUnsatisfiable {
        writes: "v1.10",
        requested_low: "v1.14",
        requested_high: "v1.8",
    },
)]
#[case::earliest_only(
    LibVer::Earliest,
    LibVer::Earliest,
    FormatError::LibverBoundsUnsatisfiable {
        writes: "v1.10",
        requested_low: "earliest",
        requested_high: "earliest",
    },
)]
fn create_rejects_unsatisfiable_access_bounds_before_output(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] expected: FormatError,
) {
    assert_rejected_before_output(
        |path| {
            File::create_with_options(
                path,
                FileCreateProperties::new(),
                FileAccessProperties::new().with_libver_bounds(low, high),
            )
            .map(drop)
        },
        |error| {
            let Error::Format(actual) = error else {
                panic!("expected a format error, got {error:?}");
            };
            assert_eq!(actual, expected);
        },
    );
}

#[test]
fn create_rejects_a_page_buffer_below_the_page_size_before_output() {
    assert_rejected_before_output(
        |path| {
            File::create_with_options(
                path,
                FileCreateProperties::new(),
                FileAccessProperties::new()
                    .with_sync_policy(SyncPolicy::OnClose)
                    .with_page_buffer_size(512),
            )
            .map(drop)
        },
        |error| {
            assertion::edit_unsupported(
                &error,
                "the page buffer is smaller than the file-space page size, so the file could be created but not opened\nHINT: use a larger page buffer",
            );
        },
    );
}

#[test]
fn file_builder_rejects_data_that_does_not_fill_its_shape_before_output() {
    assert_rejected_before_output(
        |path| {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("values")
                .with_data::<i32>(&[1, 2, 3])
                .with_shape(&[4]);
            builder.write(path)
        },
        |error| {
            let Error::Format(error) = error else {
                panic!("expected a format error, got {error:?}");
            };
            assert_eq!(
                error,
                FormatError::LogicalShapeDataMismatch {
                    expected: 16,
                    actual: 12,
                    element_size: NonZeroU64::new(4).unwrap(),
                }
            );
        },
    );
}

#[rstest]
#[case::repack(false)]
#[case::repack_to_path(true)]
fn repack_rejects_a_missing_drop_path_before_output(#[case] opened: bool) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.h5");
    builder().write(&source).unwrap();
    let options = RepackOptions::new().drop_path("missing");

    assert_rejected_before_output(
        |path| {
            if opened {
                hdf5_pure::repack_to_path(&File::open(&source).unwrap(), path, &options)
            } else {
                hdf5_pure::repack(&source, path, &options)
            }
        },
        |error| {
            assertion::repack_unsupported(
                error,
                "drop path does not exist in the source: \"missing\"",
            );
        },
    );
}

fn assert_rejected_before_output(
    write: impl Fn(&Path) -> Result<(), Error>,
    assert_error: impl Fn(Error),
) {
    let directory = tempfile::tempdir().unwrap();
    let existing = directory.path().join("existing.h5");
    fs::write(&existing, b"previous contents").unwrap();
    assert_error(write(&existing).unwrap_err());
    assert_eq!(fs::read(&existing).unwrap(), b"previous contents");

    let missing = directory.path().join("missing.h5");
    assert_error(write(&missing).unwrap_err());
    assert!(!missing.exists());
}

#[rstest]
#[case::create(Writer::Create)]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
fn a_missing_parent_directory_returns_not_found(#[case] writer: Writer) {
    let directory = tempfile::tempdir().unwrap();
    let error = writer
        .write(&directory.path().join("missing").join("data.h5"))
        .unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected Io, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::NotFound);
}

#[rstest]
#[case::enabled(FileLocking::Enabled)]
#[case::best_effort(FileLocking::BestEffort)]
fn create_under_a_locking_policy_rejects_a_locked_file_and_locks_the_new_file(
    #[case] locking: FileLocking,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    builder().write(&path).unwrap();
    let before = fs::read(&path).unwrap();
    let create = || {
        File::create_with_options(
            &path,
            FileCreateProperties::new(),
            FileAccessProperties::new().with_locking(locking),
        )
    };

    let holder = fs::File::options().write(true).open(&path).unwrap();
    holder.lock().unwrap();
    assertion::file_locked(create().unwrap_err(), &path);
    drop(holder);
    assert_eq!(fs::read(&path).unwrap(), before);

    let created = create().unwrap();
    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    created.close().unwrap();
}

// `LockFileEx` locks are mandatory, so Windows rejects a write that skips the lock.
#[cfg(unix)]
#[test]
fn create_with_locking_disabled_overwrites_a_locked_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    builder().write(&path).unwrap();
    let holder = fs::File::open(&path).unwrap();
    holder.lock().unwrap();

    let file = File::create_with_options(
        &path,
        FileCreateProperties::new(),
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();

    assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    file.close().unwrap();
}

#[test]
fn create_holds_the_lock_from_truncation_to_close() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    File::create(&path).unwrap().close().unwrap();
    let complete = fs::read(&path).unwrap();

    std::thread::scope(|scope| {
        let creator = scope.spawn(|| {
            for _ in 0..200 {
                match File::create(&path) {
                    Ok(file) => file.close().unwrap(),
                    Err(error) => assertion::file_locked(error, &path),
                }
            }
        });
        while !creator.is_finished() {
            let mut contender = fs::File::options()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            if contender.try_lock().is_ok() {
                let mut bytes = Vec::new();
                std::io::Read::read_to_end(&mut contender, &mut bytes).unwrap();
                assert_eq!(bytes, complete);
            }
        }
        creator.join().unwrap();
    });
}

#[rstest]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn the_null_device_accepts_a_whole_file(#[case] writer: Writer) {
    writer
        .write(Path::new(if cfg!(windows) { "NUL" } else { "/dev/null" }))
        .unwrap();
}

#[cfg(target_os = "linux")]
#[rstest]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn a_full_device_returns_storage_full(#[case] writer: Writer) {
    let error = writer.write(Path::new("/dev/full")).unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected Io, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::StorageFull);
}

#[cfg(target_os = "linux")]
#[test]
fn file_builder_writes_to_a_pipe_without_locking_it() {
    use std::io::Read as _;
    use std::os::fd::{AsRawFd as _, OwnedFd};

    let (reader, writer) = std::io::pipe().unwrap();
    let mut reader = fs::File::from(OwnedFd::from(reader));
    reader.lock().unwrap();
    let path = PathBuf::from(format!("/proc/self/fd/{}", writer.as_raw_fd()));

    builder().write(&path).unwrap();
    drop(writer);

    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, builder().finish().unwrap());
}

#[cfg(unix)]
#[rstest]
#[case::file_builder(Writer::FileBuilder)]
#[case::repack(Writer::Repack)]
#[case::repack_to_path(Writer::RepackToPath)]
fn a_destination_without_read_permission_is_overwritten(#[case] writer: Writer) {
    use std::os::unix::fs::PermissionsExt as _;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    fs::write(&path, b"previous contents").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o200)).unwrap();

    writer.write(&path).unwrap();

    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let fresh = directory.path().join("fresh.h5");
    writer.write(&fresh).unwrap();
    assert_eq!(fs::read(&path).unwrap(), fs::read(&fresh).unwrap());
}

#[cfg(unix)]
#[test]
fn file_builder_creates_the_target_of_a_dangling_symbolic_link() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target.h5");
    let link = directory.path().join("link.h5");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    builder().write(&link).unwrap();

    assert!(link.is_symlink());
    assert_eq!(fs::read(&target).unwrap(), builder().finish().unwrap());
}

#[derive(Clone, Copy, Debug)]
enum Spelling {
    HardLink,
    ParentComponents,
    Same,
    #[cfg(unix)]
    SymbolicLink,
}

impl Spelling {
    fn of(self, path: &Path) -> PathBuf {
        let directory = path.parent().unwrap();
        match self {
            Self::HardLink => {
                let link = directory.join("hard.h5");
                fs::hard_link(path, &link).unwrap();
                link
            }
            Self::ParentComponents => directory
                .join("..")
                .join(directory.file_name().unwrap())
                .join(path.file_name().unwrap()),
            Self::Same => path.to_path_buf(),
            #[cfg(unix)]
            Self::SymbolicLink => {
                let link = directory.join("symbolic.h5");
                std::os::unix::fs::symlink(path, &link).unwrap();
                link
            }
        }
    }
}

fn write_repack_source(path: &Path) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("keep")
        .with_data::<u64>(&(0..1000).collect::<Vec<_>>())
        .with_chunks(&[100])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("scratch")
        .with_data::<u64>(&vec![0; 4096]);
    builder.write(path).unwrap();
}

#[rstest]
#[case::hard_link(Spelling::HardLink)]
#[case::parent_components(Spelling::ParentComponents)]
#[case::same(Spelling::Same)]
#[cfg_attr(unix, case::symbolic_link(Spelling::SymbolicLink))]
fn repack_rejects_its_source_as_the_destination(
    #[case] spelling: Spelling,
    #[values(false, true)] opened: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("data.h5");
    write_repack_source(&source);
    let before = fs::read(&source).unwrap();
    let destination = spelling.of(&source);
    let options = RepackOptions::new().drop_path("scratch");

    let error = if opened {
        hdf5_pure::repack_to_path(&File::open(&source).unwrap(), &destination, &options)
    } else {
        hdf5_pure::repack(&source, &destination, &options)
    }
    .unwrap_err();

    assertion::repack_unsupported(
        error,
        &format!("the destination {destination:?} is the source file"),
    );
    assert_eq!(fs::read(&source).unwrap(), before);
    assert_eq!(
        File::open(&source)
            .unwrap()
            .dataset("keep")
            .unwrap()
            .read::<u64>()
            .unwrap(),
        (0..1000).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::read_write(File::open_rw)]
#[case::swmr_reader(File::open_swmr)]
#[case::swmr_writer(File::open_swmr_writer)]
fn repack_to_path_rejects_the_path_of_an_editing_or_swmr_source(
    #[case] open: impl Fn(PathBuf) -> Result<File, Error>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    write_repack_source(&path);
    let before = fs::read(&path).unwrap();

    let source = open(path.clone()).unwrap();
    let error = hdf5_pure::repack_to_path(&source, &path, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        error,
        &format!("the destination {path:?} is the source file"),
    );
    source.close().unwrap();

    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn repack_to_path_rejects_the_path_of_a_created_source() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    let source = File::create(&path).unwrap();

    let error = hdf5_pure::repack_to_path(&source, &path, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        error,
        &format!("the destination {path:?} is the source file"),
    );
    source.close().unwrap();
    File::open(&path).unwrap();
}

#[test]
fn repack_to_path_overwrites_the_file_an_in_memory_source_was_read_from() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.h5");
    write_repack_source(&path);
    let source = File::from_bytes(fs::read(&path).unwrap()).unwrap();

    hdf5_pure::repack_to_path(&source, &path, &RepackOptions::new().drop_path("scratch")).unwrap();

    assert_eq!(
        File::open(&path).unwrap().root().datasets().unwrap(),
        ["keep"]
    );
}

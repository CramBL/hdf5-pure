//! Editing sessions for tests of file contents and editing behavior.
//!
//! These helpers select [`SyncPolicy::OnClose`], which skips intermediate filesystem
//! synchronization and synchronizes when the session closes. Tests of durability semantics select
//! [`SyncPolicy::Always`] explicitly through [`File::open_rw_with_options`].

use std::fs;
use std::path::Path;

use hdf5_pure_engine::{Error, File, FileAccessProperties, FileBuilder, FileLocking, SyncPolicy};
use test_util::temp::{self, TempPath};

use crate::reader::ReadBackend;

#[derive(Debug)]
pub struct EditFixture {
    path: TempPath,
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test fixture helper is called only by workspace tests"
)]
impl EditFixture {
    #[track_caller]
    pub fn from_builder(name: &str, build: impl FnOnce(&mut FileBuilder)) -> Self {
        let path = temp::temp_path(name);
        let mut builder = FileBuilder::new();
        build(&mut builder);
        builder.write(&path).unwrap();
        Self { path }
    }

    #[track_caller]
    pub fn from_bytes(name: &str, bytes: &[u8]) -> Self {
        let path = temp::temp_path(name);
        fs::write(&path, bytes).unwrap();
        Self { path }
    }

    #[track_caller]
    pub fn from_copy(name: &str, source: &Path) -> Self {
        let path = temp::temp_path(name);
        fs::copy(source, &path).unwrap();
        Self { path }
    }

    #[track_caller]
    pub fn write_with(name: &str, write: impl FnOnce(&Path)) -> Self {
        let path = temp::temp_path(name);
        write(&path);
        assert!(path.is_file(), "fixture writer did not create {path:?}");
        Self { path }
    }

    #[track_caller]
    pub fn edit<T>(&self, stage: impl FnOnce(&File) -> T) -> T {
        let session = open_rw(&self.path).unwrap();
        let output = stage(&session);
        session.commit().unwrap();
        session.close().unwrap();
        output
    }

    #[track_caller]
    pub fn open_rw(&self) -> File {
        open_rw(&self.path).unwrap()
    }

    #[track_caller]
    pub fn reopen(&self) -> File {
        File::open(&self.path).unwrap()
    }

    #[track_caller]
    pub fn reopen_backend(&self, backend: ReadBackend) -> File {
        backend.open(&self.path).unwrap()
    }

    #[cfg(feature = "libhdf5")]
    #[track_caller]
    pub fn reopen_native(&self) -> libhdf5::File {
        libhdf5::File::open(&self.path).unwrap()
    }

    #[track_caller]
    pub fn bytes(&self) -> Vec<u8> {
        fs::read(&self.path).unwrap()
    }

    #[track_caller]
    pub fn file_size(&self) -> u64 {
        fs::metadata(&self.path).unwrap().len()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Writes `template` to `path` and opens that copy with [`open_rw`].
///
/// # Errors
///
/// Returns [`Error::Io`] if the file cannot be written, or an error documented in [`open_rw`].
pub fn open_rw_copy(path: &Path, template: &[u8]) -> Result<File, Error> {
    fs::write(path, template)?;
    open_rw(path)
}

/// Opens a file for editing with [`SyncPolicy::OnClose`].
///
/// # Errors
///
/// Returns [`Error::Io`] if opening or reading fails, or another error documented in
/// [`File::open_rw`].
pub fn open_rw(path: &Path) -> Result<File, Error> {
    File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
}

/// Returns access properties for a page-buffered editing session.
///
/// The page buffer is one mebibyte. Locking is disabled so tests
/// can inspect the file while it is open; OS locks are mandatory on Windows and would otherwise
/// block that observation.
pub fn page_buffered() -> FileAccessProperties {
    FileAccessProperties::new()
        .with_sync_policy(SyncPolicy::OnClose)
        .with_locking(FileLocking::Disabled)
        .with_page_buffer_size(1 << 20)
}

#[cfg(test)]
mod tests {
    use hdf5_pure_engine::FileBuilder;
    use rstest::rstest;
    use test_util::legacy;

    use crate::reader::ReadBackend;

    use super::EditFixture;

    #[test]
    fn from_builder_edit_commits_and_closes_explicitly() {
        let fixture = EditFixture::from_builder("builder.h5", |builder| {
            builder
                .create_dataset("initial")
                .with_data::<i32>(&[1, 2, 3]);
        });
        assert!(fixture.path().ends_with("builder.h5"));
        let initial_size = fixture.file_size();
        assert_eq!(fixture.bytes().len() as u64, initial_size);

        let returned = fixture.edit(|session| {
            session
                .root()
                .create_dataset("added", |builder| {
                    builder.with_data::<i32>(&[4, 5]);
                })
                .unwrap();
            42
        });
        assert_eq!(returned, 42);
        assert!(fixture.file_size() > initial_size);

        let reopened = fixture.reopen();
        assert_eq!(
            reopened.dataset("initial").unwrap().read::<i32>().unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            reopened.dataset("added").unwrap().read::<i32>().unwrap(),
            [4, 5]
        );
        reopened.close().unwrap();
    }

    #[rstest]
    fn reopen_backend_reads_committed_edit(
        #[values(
            ReadBackend::Buffered,
            ReadBackend::Bytes,
            ReadBackend::Source,
            ReadBackend::Streaming
        )]
        backend: ReadBackend,
    ) {
        let fixture = EditFixture::from_builder("backend.h5", |builder| {
            builder.create_dataset("data").with_data::<f64>(&[1.5, 2.5]);
        });
        fixture.edit(|session| {
            session
                .root()
                .create_dataset("extra", |builder| {
                    builder.with_data::<i32>(&[9]);
                })
                .unwrap();
        });

        let file = fixture.reopen_backend(backend);
        assert_eq!(
            file.dataset("data").unwrap().read::<f64>().unwrap(),
            [1.5, 2.5]
        );
        assert_eq!(file.dataset("extra").unwrap().read::<i32>().unwrap(), [9]);
        file.close().unwrap();
    }

    #[test]
    fn open_rw_drops_uncommitted_edits_without_modifying_file() {
        let fixture = EditFixture::from_bytes("uncommitted.h5", &legacy::simple_dataset());
        let before = fixture.bytes();

        {
            let session = fixture.open_rw();
            session
                .root()
                .create_dataset("discarded", |builder| {
                    builder.with_data::<i32>(&[7, 8]);
                })
                .unwrap();
        }

        assert_eq!(fixture.bytes(), before);
        let reopened = fixture.reopen();
        assert_eq!(reopened.root().datasets().unwrap(), ["data"]);
        reopened.close().unwrap();
    }

    #[test]
    fn from_copy_copies_existing_file_without_modifying_source() {
        let source = EditFixture::from_builder("source.h5", |builder| {
            builder.create_dataset("values").with_data::<i32>(&[10, 20]);
        });
        let source_bytes = source.bytes();

        let copy = EditFixture::from_copy("copy.h5", source.path());
        copy.edit(|session| {
            session
                .root()
                .create_dataset("extra", |builder| {
                    builder.with_data::<i32>(&[30]);
                })
                .unwrap();
        });

        assert_eq!(source.bytes(), source_bytes);
        let reopened = copy.reopen();
        assert_eq!(
            reopened.dataset("values").unwrap().read::<i32>().unwrap(),
            [10, 20]
        );
        assert_eq!(
            reopened.dataset("extra").unwrap().read::<i32>().unwrap(),
            [30]
        );
        reopened.close().unwrap();
    }

    #[test]
    fn write_with_creates_fixture_via_path_writer() {
        let fixture = EditFixture::write_with("custom.h5", |path| {
            let mut builder = FileBuilder::new();
            builder.create_dataset("seed").with_data::<u32>(&[5, 6]);
            builder.write(path).unwrap();
        });

        let reopened = fixture.reopen();
        assert_eq!(
            reopened.dataset("seed").unwrap().read::<u32>().unwrap(),
            [5, 6]
        );
        reopened.close().unwrap();
    }

    #[cfg(feature = "libhdf5")]
    #[test]
    fn reopen_native_reads_committed_edit() {
        let fixture = EditFixture::from_builder("native.h5", |builder| {
            builder.create_dataset("values").with_data::<i32>(&[1, 2]);
        });
        fixture.edit(|session| {
            session
                .root()
                .create_dataset("added", |builder| {
                    builder.with_data::<i32>(&[3, 4]);
                })
                .unwrap();
        });

        let native = fixture.reopen_native();
        assert_eq!(
            native.dataset("values").unwrap().read_raw::<i32>().unwrap(),
            [1, 2]
        );
        assert_eq!(
            native.dataset("added").unwrap().read_raw::<i32>().unwrap(),
            [3, 4]
        );
        native.close().unwrap();
    }
}

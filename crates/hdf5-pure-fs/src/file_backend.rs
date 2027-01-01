//! Operating-system file backend implementing [`StorageBackend`] and [`Source`] with positioned I/O.

use std::fs::{self, OpenOptions};
#[cfg(not(any(unix, windows)))]
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
#[cfg(any(unix, windows))]
use std::io::{self, Write as _};
#[cfg(unix)]
use std::os::unix::fs::FileExt as _;
#[cfg(windows)]
use std::os::windows::fs::FileExt as _;
use std::path::Path;
#[cfg(not(any(unix, windows)))]
use std::sync::{Mutex, PoisonError};

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private::{self as image_io, StorageBackend, StorageError};

use crate::error::FileError;
use crate::file_identity::FileIdentity;
use crate::file_input;
use crate::file_output;
use crate::lock::{self, LockMode};

/// An operating-system file implementing [`StorageBackend`] and [`Source`] with positioned I/O.
///
/// Performs positioned reads and writes on Unix and Windows, and falls back to seeking reads and
/// writes on other targets. On Unix, positioned reads and writes leave the [`fs::File`] cursor
/// unchanged. On Windows and other targets, they may move the cursor.
///
/// [`Source::len`] and [`Source::read_at`] use a cached byte length initialized from file metadata
/// at construction. [`StorageBackend::write_all_at`], [`StorageBackend::set_len`],
/// [`refresh_len`](Self::refresh_len), and [`try_refresh_len`](Self::try_refresh_len) update the
/// cached length. [`StorageBackend::len`] and [`live_len`](Self::live_len) query file metadata
/// directly.
#[derive(Debug)]
pub struct FileBackend {
    file: fs::File,
    len: u64,
    #[cfg(not(any(unix, windows)))]
    seek_lock: Mutex<()>,
}

impl FileBackend {
    /// Opens `path` in read-only mode, without a lock.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if opening `path` or reading its metadata fails.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_std(fs::File::open(path)?)
    }

    /// Opens `path` in read-only mode and takes a shared lock if it is a regular file.
    ///
    /// # Errors
    ///
    /// Returns [`FileError::WouldBlock`] if another handle holds a conflicting lock, and
    /// [`FileError::Io`] if opening, inspecting, or locking the file fails, subject to `mode`.
    pub fn open_shared(path: &Path, mode: LockMode) -> Result<Self, FileError<'_>> {
        Ok(Self::from_std(file_input::open_shared(path, mode)?)?)
    }

    /// Opens an existing file at `path` for reading and writing without truncating it.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if opening `path` or reading its metadata fails.
    pub fn open_rw(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_std(OpenOptions::new().read(true).write(true).open(path)?)
    }

    /// Opens an existing file at `path` for reading and writing, and locks it exclusively.
    ///
    /// The advisory lock uses `mode` resolved against `HDF5_USE_FILE_LOCKING`. The file is not
    /// truncated.
    ///
    /// # Errors
    ///
    /// Returns [`FileError::Io`] if opening `path` or reading its metadata fails, or if locking
    /// fails with an I/O error and the resolved mode is [`LockMode::Enabled`]. Returns
    /// [`FileError::WouldBlock`] if another handle holds a conflicting lock and the resolved mode
    /// is [`LockMode::Enabled`] or [`LockMode::BestEffort`].
    pub fn open_exclusive(path: &Path, mode: LockMode) -> Result<Self, FileError<'_>> {
        let file = Self::open_rw(path)?;
        lock::lock_exclusive(&file.file, path, mode)?;
        Ok(file)
    }

    /// Opens `path` for reading and writing, locks it exclusively, and then truncates it.
    ///
    /// Creates the file if it is missing. The advisory lock uses `mode` resolved against
    /// `HDF5_USE_FILE_LOCKING`. A device or a pipe is returned without a lock and without
    /// truncation.
    ///
    /// # Errors
    ///
    /// Returns [`FileError::WouldBlock`] if another handle holds a conflicting lock and the
    /// resolved mode is [`LockMode::Enabled`] or [`LockMode::BestEffort`], leaving the file
    /// unchanged. Returns [`FileError::Io`] if opening, inspecting, or truncating the file fails,
    /// or if locking fails with an I/O error and the resolved mode is [`LockMode::Enabled`].
    pub fn create_exclusive(path: &Path, mode: LockMode) -> Result<Self, FileError<'_>> {
        let file = file_output::open_and_truncate(path, true, mode, None)?;
        Ok(Self::from_std(file)?)
    }

    /// Wraps an open [`fs::File`] and records its current byte length from file metadata.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading `file`'s metadata fails.
    pub(crate) fn from_std(file: fs::File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            #[cfg(not(any(unix, windows)))]
            seek_lock: Mutex::new(()),
        })
    }

    /// Queries file metadata to update and return the cached byte length used by [`Source`].
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading the file's metadata fails.
    pub fn refresh_len(&mut self) -> io::Result<u64> {
        let len = self.file.metadata()?.len();
        self.len = len;
        Ok(len)
    }

    /// Queries file metadata and calls `validate` with a [`Source`] bounded by the updated length,
    /// committing the cached length only if `validate` returns `Ok`.
    ///
    /// When `validate` returns `Ok`, updates the cached length to the larger of the pre-validation
    /// length and a subsequent metadata query.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading the file's metadata fails.
    pub fn try_refresh_len<T, E>(
        &mut self,
        validate: impl FnOnce(&dyn Source) -> Result<T, E>,
    ) -> io::Result<Result<T, E>> {
        let len = self.file.metadata()?.len();
        let view = RefreshedLengthView { file: self, len };
        let result = validate(&view);
        if result.is_ok() {
            self.len = len.max(self.file.metadata()?.len());
        }
        Ok(result)
    }

    /// Returns the current file length from file metadata, falling back to the cached length on
    /// error.
    pub fn live_len(&self) -> u64 {
        StorageBackend::len(self).unwrap_or(self.len)
    }

    /// Reads into `buf` at `offset`, checking current file metadata when the range extends past
    /// the cached length without updating the cached length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + buf.len()` overflows [`u64`],
    /// [`FormatError::UnexpectedSourceEof`] if the range exceeds the current file length, or
    /// [`FormatError::Source`] if reading file metadata or bytes fails.
    pub fn read_at_live(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let len = self.live_bound_for(offset, buf.len())?;
        image_io::read_bounded(self, len, offset, buf).map_err(StorageError::into_format_error)
    }

    /// Reads `len` bytes at `offset` into a new vector, checking current file metadata when the
    /// range extends past the cached length without updating the cached length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + len` overflows [`u64`],
    /// [`FormatError::UnexpectedSourceEof`] if the range exceeds the current file length,
    /// [`FormatError::AllocationFailed`] if allocating the read buffer fails, or
    /// [`FormatError::Source`] if reading file metadata or bytes fails.
    pub fn read_exact_at_live(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        let available = self.live_bound_for(offset, len)?;
        image_io::checked_range_end(offset, len, available)?;
        let mut buf = core_private::zeroed_bytes(len)?;
        image_io::read_bounded(self, available, offset, &mut buf)
            .map_err(StorageError::into_format_error)?;
        Ok(buf)
    }

    /// Returns the identity of the open file, or `None` where [`FileIdentity::of`] returns `None`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if querying the file fails.
    pub fn identity(&self) -> io::Result<Option<FileIdentity>> {
        FileIdentity::of(&self.file)
    }

    fn live_bound_for(&self, offset: u64, len: usize) -> Result<u64, FormatError> {
        match image_io::checked_range_end(offset, len, self.len) {
            Ok(_) => Ok(self.len),
            Err(FormatError::UnexpectedSourceEof { .. }) => {
                StorageBackend::len(self).map_err(|error| FormatError::Source(error.to_string()))
            }
            Err(error) => Err(error),
        }
    }
}

impl StorageBackend for FileBackend {
    type Error = io::Error;

    fn len(&self) -> io::Result<u64> {
        self.file.metadata().map(|metadata| metadata.len())
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(windows)]
        {
            read_exact_loop(offset, buf, |chunk, pos| self.file.seek_read(chunk, pos))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _guard = self
                .seek_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut file = &self.file;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)
        }
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        match write_all_at_file(&self.file, offset, bytes) {
            Ok(()) => {
                if !bytes.is_empty() {
                    self.len = self.len.max(offset.saturating_add(bytes.len() as u64));
                }
                Ok(())
            }
            Err(error) => {
                if let Ok(metadata) = self.file.metadata() {
                    self.len = metadata.len();
                }
                Err(error)
            }
        }
    }

    fn set_len(&mut self, len: u64) -> io::Result<()> {
        self.file.set_len(len)?;
        self.len = len;
        Ok(())
    }

    fn sync_data(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.sync_data()
    }

    fn sync_all(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.sync_all()
    }
}

impl Source for FileBackend {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        image_io::read_bounded(self, self.len, offset, buf).map_err(StorageError::into_format_error)
    }
}

struct RefreshedLengthView<'a> {
    file: &'a FileBackend,
    len: u64,
}

impl Source for RefreshedLengthView<'_> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        image_io::read_bounded(self.file, self.len, offset, buf)
            .map_err(StorageError::into_format_error)
    }
}

#[cfg(unix)]
fn write_all_at_file(file: &fs::File, offset: u64, bytes: &[u8]) -> io::Result<()> {
    file.write_all_at(bytes, offset)
}

#[cfg(windows)]
fn write_all_at_file(file: &fs::File, offset: u64, bytes: &[u8]) -> io::Result<()> {
    write_all_loop(offset, bytes, |chunk, pos| file.seek_write(chunk, pos))
}

#[cfg(not(any(unix, windows)))]
fn write_all_at_file(mut file: &fs::File, offset: u64, bytes: &[u8]) -> io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(bytes)
}

#[cfg(any(windows, test))]
fn read_exact_loop(
    mut offset: u64,
    mut buf: &mut [u8],
    mut read_at: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !buf.is_empty() {
        match read_at(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(read) => {
                buf = buf.get_mut(read..).ok_or_else(|| {
                    io::Error::other("platform read returned more bytes than requested")
                })?;
                offset = offset.checked_add(read as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn write_all_loop(
    mut offset: u64,
    mut bytes: &[u8],
    mut write_at: impl FnMut(&[u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !bytes.is_empty() {
        match write_at(bytes, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(written) => {
                bytes = bytes.get(written..).ok_or_else(|| {
                    io::Error::other("platform write returned more bytes than provided")
                })?;
                offset = offset.checked_add(written as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{self, ErrorKind, Read as _, Seek as _, SeekFrom, Write};

    use hdf5_pure_core::{FormatError, Source};
    use hdf5_pure_io::__private::StorageBackend;

    use super::FileBackend;
    use crate::error::FileError;
    use crate::lock::LockMode;

    #[test]
    fn open_and_open_rw_reject_missing_paths_with_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.bin");

        let read_err = FileBackend::open(&missing).unwrap_err();
        assert_eq!(read_err.kind(), ErrorKind::NotFound);

        let rw_err = FileBackend::open_rw(&missing).unwrap_err();
        assert_eq!(rw_err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn open_reads_existing_bytes_and_rejects_writes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("readonly.bin");
        fs::write(&path, b"abcdef").unwrap();

        let mut backend = FileBackend::open(&path).unwrap();
        assert_eq!(Source::len(&backend), 6);
        assert_eq!(Source::read_exact_at(&backend, 1, 4).unwrap(), b"bcde");

        let err = backend.write_all_at(0, b"ZZ").unwrap_err();
        let expected = Write::write(&mut fs::File::open(&path).unwrap(), b"ZZ").unwrap_err();
        assert_eq!(err.kind(), expected.kind());
        assert_eq!(err.raw_os_error(), expected.raw_os_error());
        drop(backend);
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");
    }

    #[test]
    fn open_rw_preserves_existing_bytes_and_supports_in_place_updates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("editable.bin");
        fs::write(&path, b"abcdef").unwrap();

        let mut backend = FileBackend::open_rw(&path).unwrap();
        assert_eq!(Source::len(&backend), 6);
        assert_eq!(Source::read_exact_at(&backend, 0, 6).unwrap(), b"abcdef");

        backend.write_all_at(2, b"ZZ").unwrap();
        assert_eq!(Source::len(&backend), 6);
        drop(backend);

        assert_eq!(fs::read(&path).unwrap(), b"abZZef");
    }

    #[test]
    fn create_exclusive_creates_new_file_and_truncates_existing_file_read_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("created.bin");

        let mut created = FileBackend::create_exclusive(&path, LockMode::Enabled).unwrap();
        assert_eq!(Source::len(&created), 0);
        created.write_all_at(0, b"initial contents").unwrap();
        assert_eq!(Source::len(&created), 16);
        assert_eq!(
            Source::read_exact_at(&created, 0, 16).unwrap(),
            b"initial contents"
        );
        drop(created);

        let mut truncated = FileBackend::create_exclusive(&path, LockMode::Enabled).unwrap();
        assert_eq!(Source::len(&truncated), 0);
        assert_eq!(StorageBackend::len(&truncated).unwrap(), 0);
        truncated.write_all_at(0, b"short").unwrap();
        assert_eq!(Source::read_exact_at(&truncated, 0, 5).unwrap(), b"short");
        drop(truncated);

        assert_eq!(fs::read(&path).unwrap(), b"short");
    }

    #[test]
    fn storage_backend_reads_writes_resizes_syncs_and_updates_cached_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("store.bin");
        fs::write(&path, b"abcdef").unwrap();

        let mut store = FileBackend::open_rw(&path).unwrap();
        assert_eq!(StorageBackend::len(&store).unwrap(), 6);
        assert_eq!(Source::len(&store), 6);

        let mut buf = [0u8; 3];
        StorageBackend::read_exact_at(&store, 2, &mut buf).unwrap();
        assert_eq!(&buf, b"cde");

        store.write_all_at(1, b"ZZ").unwrap();
        assert_eq!(Source::len(&store), 6);

        store.write_all_at(10, b"").unwrap();
        assert_eq!(Source::len(&store), 6);
        assert_eq!(StorageBackend::len(&store).unwrap(), 6);

        store.write_all_at(6, b"gh").unwrap();
        assert_eq!(StorageBackend::len(&store).unwrap(), 8);
        assert_eq!(Source::len(&store), 8);
        store.sync_data().unwrap();

        store.set_len(5).unwrap();
        assert_eq!(StorageBackend::len(&store).unwrap(), 5);
        assert_eq!(Source::len(&store), 5);

        store.set_len(7).unwrap();
        assert_eq!(StorageBackend::len(&store).unwrap(), 7);
        assert_eq!(Source::len(&store), 7);
        assert_eq!(Source::read_exact_at(&store, 0, 7).unwrap(), b"aZZde\0\0");
        store.sync_all().unwrap();
        drop(store);

        assert_eq!(fs::read(&path).unwrap(), b"aZZde\0\0");
    }

    #[test]
    fn refresh_len_updates_source_length_after_external_growth_and_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("refresh.bin");
        fs::write(&path, b"abcd").unwrap();

        let mut backend = FileBackend::open(&path).unwrap();
        assert_eq!(Source::len(&backend), 4);

        fs::write(&path, b"abcdefgh").unwrap();
        assert_eq!(Source::len(&backend), 4);
        assert_eq!(backend.refresh_len().unwrap(), 8);
        assert_eq!(Source::len(&backend), 8);
        assert_eq!(Source::read_exact_at(&backend, 4, 4).unwrap(), b"efgh");

        fs::write(&path, b"ab").unwrap();
        assert_eq!(backend.refresh_len().unwrap(), 2);
        assert_eq!(Source::len(&backend), 2);
        assert_eq!(
            backend.read_at(0, &mut [0u8; 4]).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 4,
                available: 2,
            }
        );
        drop(backend);
    }

    #[test]
    fn try_refresh_len_commits_updated_length_only_on_success() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("try-refresh.bin");
        fs::write(&path, b"abcd").unwrap();

        let mut backend = FileBackend::open(&path).unwrap();
        assert_eq!(Source::len(&backend), 4);

        fs::write(&path, b"abcdefgh").unwrap();
        let rejected = backend
            .try_refresh_len(|view| -> Result<(), &'static str> {
                assert_eq!(view.len(), 8);
                assert_eq!(view.read_exact_at(4, 4).unwrap(), b"efgh");
                Err("validation failed")
            })
            .unwrap();
        assert_eq!(rejected, Err("validation failed"));
        assert_eq!(Source::len(&backend), 4);

        let accepted = backend
            .try_refresh_len(|view| -> Result<Vec<u8>, FormatError> {
                assert_eq!(view.len(), 8);
                fs::write(&path, b"abcdefghij").unwrap();
                view.read_exact_at(4, 4)
            })
            .unwrap();
        assert_eq!(accepted.unwrap(), b"efgh");
        assert_eq!(Source::len(&backend), 10);
        assert_eq!(Source::read_exact_at(&backend, 4, 6).unwrap(), b"efghij");
        drop(backend);
    }

    #[test]
    fn live_reads_observe_external_growth_without_updating_cached_len() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("live-read.bin");
        fs::write(&path, b"abcd").unwrap();

        let backend = FileBackend::open(&path).unwrap();
        assert_eq!(Source::len(&backend), 4);
        assert_eq!(backend.live_len(), 4);

        fs::write(&path, b"abcdefgh").unwrap();
        assert_eq!(backend.live_len(), 8);
        let mut buf = [0u8; 4];
        backend.read_at_live(4, &mut buf).unwrap();
        assert_eq!(&buf, b"efgh");
        assert_eq!(backend.read_exact_at_live(4, 4).unwrap(), b"efgh");
        assert_eq!(Source::len(&backend), 4);

        assert_eq!(
            backend.read_exact_at_live(6, 4).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 10,
                available: 8,
            }
        );
        assert_eq!(
            backend.read_at_live(u64::MAX, &mut [0u8; 1]).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
        drop(backend);
    }

    #[test]
    fn open_exclusive_rejects_locked_file_and_acquires_after_release() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("open-exclusive.bin");
        fs::write(&path, b"data").unwrap();

        let first = FileBackend::open_exclusive(&path, LockMode::Enabled).unwrap();
        let err = FileBackend::open_exclusive(&path, LockMode::Enabled).unwrap_err();
        assert!(
            matches!(err, FileError::WouldBlock(actual) if actual == path),
            "{err:?}"
        );

        drop(first);
        let second = FileBackend::open_exclusive(&path, LockMode::Enabled).unwrap();
        assert_eq!(Source::len(&second), 4);
        drop(second);
    }

    #[test]
    fn create_exclusive_truncates_only_after_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("create-exclusive.bin");
        fs::write(&path, b"original").unwrap();

        let held = FileBackend::open_exclusive(&path, LockMode::Enabled).unwrap();
        let err = FileBackend::create_exclusive(&path, LockMode::Enabled).unwrap_err();
        assert!(
            matches!(err, FileError::WouldBlock(actual) if actual == path),
            "{err:?}"
        );
        drop(held);
        assert_eq!(fs::read(&path).unwrap(), b"original");

        let mut created = FileBackend::create_exclusive(&path, LockMode::Enabled).unwrap();
        assert_eq!(Source::len(&created), 0);
        created.write_all_at(0, b"new").unwrap();
        drop(created);
        assert_eq!(fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn read_exact_at_past_eof_returns_unexpected_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.bin");
        fs::write(&path, b"ab").unwrap();

        let store = FileBackend::open_rw(&path).unwrap();
        let mut buf = [0u8; 4];
        let err = StorageBackend::read_exact_at(&store, 0, &mut buf).unwrap_err();
        drop(store);
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[test]
    fn source_read_at_enforces_overflow_eof_and_backing_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.bin");
        fs::write(&path, b"012345").unwrap();

        let backend = FileBackend::open(&path).unwrap();
        let mut empty = [];
        backend.read_at(6, &mut empty).unwrap();
        assert_eq!(
            backend.read_at(7, &mut empty).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 7,
                available: 6,
            }
        );

        let mut buf = [0u8; 4];
        assert_eq!(
            backend.read_at(4, &mut buf).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 8,
                available: 6,
            }
        );
        assert_eq!(
            backend.read_at(u64::MAX, &mut [0u8; 1]).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );

        fs::write(&path, b"01").unwrap();
        let err = backend.read_at(0, &mut buf).unwrap_err();
        let expected = StorageBackend::read_exact_at(&backend, 0, &mut buf).unwrap_err();
        drop(backend);
        assert_eq!(expected.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(err, FormatError::Source(expected.to_string()));
    }

    #[test]
    fn positioned_io_through_a_wrapped_handle_is_cursor_independent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cursor.bin");
        fs::write(&path, b"0123456789").unwrap();

        let mut handle = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        handle.seek(SeekFrom::Start(3)).unwrap();

        let mut backend = FileBackend::from_std(handle).unwrap();
        assert_eq!(Source::len(&backend), 10);

        let mut read_buf = [0u8; 3];
        StorageBackend::read_exact_at(&backend, 6, &mut read_buf).unwrap();
        assert_eq!(&read_buf, b"678");

        backend.write_all_at(1, b"AB").unwrap();

        let mut source_buf = [0u8; 4];
        backend.read_at(0, &mut source_buf).unwrap();
        assert_eq!(&source_buf, b"0AB3");

        let mut handle = backend.file;
        #[cfg(unix)]
        {
            assert_eq!(handle.stream_position().unwrap(), 3);
            let mut next = [0u8; 2];
            handle.read_exact(&mut next).unwrap();
            assert_eq!(&next, b"34");
        }
        handle.seek(SeekFrom::Start(0)).unwrap();
        let mut all = Vec::new();
        handle.read_to_end(&mut all).unwrap();
        drop(handle);
        assert_eq!(all, b"0AB3456789");
    }

    #[test]
    fn read_exact_loop_completes_partial_and_interrupted_reads_and_reports_errors() {
        let data = b"abcdef";
        let mut calls = 0usize;
        let mut out = [0u8; 4];
        super::read_exact_loop(1, &mut out, |buf, offset| {
            calls += 1;
            match calls {
                1 => {
                    assert_eq!(offset, 1);
                    buf[..2].copy_from_slice(&data[1..3]);
                    Ok(2)
                }
                2 => Err(io::Error::new(ErrorKind::Interrupted, "retry")),
                3 => {
                    assert_eq!(offset, 3);
                    buf[..2].copy_from_slice(&data[3..5]);
                    Ok(2)
                }
                _ => panic!("unexpected call {calls}"),
            }
        })
        .unwrap();
        assert_eq!(&out, b"bcde");

        let eof = super::read_exact_loop(0, &mut out, |_, _| Ok(0)).unwrap_err();
        assert_eq!(eof.kind(), ErrorKind::UnexpectedEof);

        let over = super::read_exact_loop(0, &mut out, |buf, _| Ok(buf.len() + 1)).unwrap_err();
        assert_eq!(over.kind(), ErrorKind::Other);

        let overflow = super::read_exact_loop(u64::MAX, &mut [0u8; 1], |_, _| Ok(1)).unwrap_err();
        assert_eq!(overflow.kind(), ErrorKind::InvalidInput);

        let denied = super::read_exact_loop(0, &mut out, |_, _| {
            Err(io::Error::new(ErrorKind::PermissionDenied, "denied"))
        })
        .unwrap_err();
        assert_eq!(denied.kind(), ErrorKind::PermissionDenied);
    }

    #[test]
    fn write_all_loop_completes_partial_and_interrupted_writes_and_reports_errors() {
        let mut recorded = Vec::new();
        let mut calls = 0usize;
        super::write_all_loop(10, b"wxyz", |buf, offset| {
            calls += 1;
            match calls {
                1 => {
                    assert_eq!(offset, 10);
                    recorded.extend_from_slice(&buf[..2]);
                    Ok(2)
                }
                2 => Err(io::Error::new(ErrorKind::Interrupted, "retry")),
                3 => {
                    assert_eq!(offset, 12);
                    recorded.extend_from_slice(buf);
                    Ok(buf.len())
                }
                _ => panic!("unexpected call {calls}"),
            }
        })
        .unwrap();
        assert_eq!(recorded, b"wxyz");

        let zero = super::write_all_loop(0, b"abc", |_, _| Ok(0)).unwrap_err();
        assert_eq!(zero.kind(), ErrorKind::WriteZero);

        let over = super::write_all_loop(0, b"abc", |buf, _| Ok(buf.len() + 1)).unwrap_err();
        assert_eq!(over.kind(), ErrorKind::Other);

        let overflow = super::write_all_loop(u64::MAX, b"a", |_, _| Ok(1)).unwrap_err();
        assert_eq!(overflow.kind(), ErrorKind::InvalidInput);

        let denied = super::write_all_loop(0, b"abc", |_, _| {
            Err(io::Error::new(ErrorKind::PermissionDenied, "denied"))
        })
        .unwrap_err();
        assert_eq!(denied.kind(), ErrorKind::PermissionDenied);
    }
}

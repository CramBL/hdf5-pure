//! Borrowed [`FileBackend`] adapter implementing [`Source`] with I/O error capture.

use core::cell::RefCell;
use std::io;

use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private::{self as image_io, ImageError};

use crate::file_backend::FileBackend;

/// A borrowed [`FileBackend`] implementing [`Source`] with I/O error capture.
///
/// Performs positioned reads through the borrowed [`FileBackend`] within the recorded byte length.
/// Call [`finish`](Self::finish) after a fallible traversal to recover any captured [`io::Error`].
pub struct BorrowedHandle<'a> {
    file: &'a FileBackend,
    len: u64,
    io_error: RefCell<Option<io::Error>>,
}

impl<'a> BorrowedHandle<'a> {
    /// Borrows `file` for reading up to `len` bytes.
    pub fn new(file: &'a FileBackend, len: u64) -> Self {
        Self {
            file,
            len,
            io_error: RefCell::new(None),
        }
    }

    /// Returns the borrowed [`FileBackend`] handle.
    pub fn file(&self) -> &'a FileBackend {
        self.file
    }

    /// Replaces a traversal failure with a captured I/O error if one was recorded.
    ///
    /// # Errors
    ///
    /// Returns `E` converted from the captured [`io::Error`] if `result` is `Err` and a read
    /// recorded one, clearing the stored error. Otherwise returns `result`'s error.
    pub fn finish<T, E>(&self, result: Result<T, E>) -> Result<T, E>
    where
        E: From<io::Error>,
    {
        result.map_err(|error| self.io_error.borrow_mut().take().map_or(error, E::from))
    }
}

impl Source for BorrowedHandle<'_> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let Self {
            file,
            len,
            io_error,
        } = self;
        image_io::read_bounded(*file, *len, offset, buf).map_err(|error| match error {
            ImageError::Format(error) => error,
            ImageError::Storage(error) => {
                let message = error.to_string();
                *io_error.borrow_mut() = Some(error);
                FormatError::Source(message)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, ErrorKind};

    use hdf5_pure_core::{FormatError, Source};
    use hdf5_pure_io::__private::ByteStore;

    use super::BorrowedHandle;
    use crate::file;
    use crate::file_backend::FileBackend;

    #[derive(Debug)]
    enum ProbeError {
        Format(FormatError),
        Io(io::Error),
    }

    impl From<FormatError> for ProbeError {
        fn from(error: FormatError) -> Self {
            Self::Format(error)
        }
    }

    impl From<io::Error> for ProbeError {
        fn from(error: io::Error) -> Self {
            Self::Io(error)
        }
    }

    #[test]
    fn reads_within_bounds_and_exposes_borrowed_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.bin");
        file::write_file(&path, b"01234567").unwrap();

        let backing = FileBackend::open(&path).unwrap();
        let handle = BorrowedHandle::new(&backing, 8);
        assert_eq!(handle.len(), 8);
        assert_eq!(ByteStore::len(handle.file()).unwrap(), 8);
        assert_eq!(handle.read_exact_at(2, 4).unwrap(), b"2345");
        drop(backing);
    }

    #[test]
    fn read_past_recorded_length_returns_unexpected_source_eof_without_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bounded.bin");
        file::write_file(&path, b"01234567").unwrap();

        let backing = FileBackend::open(&path).unwrap();
        let handle = BorrowedHandle::new(&backing, 4);
        let err = handle
            .finish(handle.read_exact_at(2, 4).map_err(ProbeError::from))
            .unwrap_err();
        drop(backing);

        let ProbeError::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = err
        else {
            panic!("expected UnexpectedSourceEof, got {err:?}");
        };
        assert_eq!((expected, available), (6, 4));
    }

    #[test]
    fn finish_restores_captured_io_error_once_on_short_backing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.bin");
        file::write_file(&path, b"ab").unwrap();

        let backing = FileBackend::open(&path).unwrap();
        let handle = BorrowedHandle::new(&backing, 8);
        let raw = handle.read_exact_at(0, 4);
        let err = handle.finish(raw.map_err(ProbeError::from)).unwrap_err();
        let ProbeError::Io(io_err) = err else {
            panic!("expected ProbeError::Io, got {err:?}");
        };
        assert_eq!(io_err.kind(), ErrorKind::UnexpectedEof);

        let follow_up = handle
            .finish::<(), ProbeError>(Err(ProbeError::Format(FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8,
            })))
            .unwrap_err();
        drop(backing);
        let ProbeError::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = follow_up
        else {
            panic!(
                "expected ProbeError::Format after captured I/O error was taken, got {follow_up:?}"
            );
        };
        assert_eq!((expected, available), (9, 8));
    }
}

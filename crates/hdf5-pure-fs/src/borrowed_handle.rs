//! Borrowed [`OsFile`] adapter implementing [`Source`] with I/O error capture.

use core::cell::RefCell;
use std::io;

use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private::{self as image_io, ImageError};

use crate::os_file::OsFile;

/// A borrowed file source for parsing before an editing image is built.
///
/// Reads through the shared file cursor. Call [`finish`](Self::finish) after a fallible
/// traversal to recover any captured I/O error. The caller must reposition the handle before
/// subsequent sequential reads.
pub struct BorrowedHandle<'a> {
    file: &'a OsFile,
    len: u64,
    io_error: RefCell<Option<io::Error>>,
}

impl<'a> BorrowedHandle<'a> {
    /// Borrows `file` for reading up to `len` bytes.
    pub fn new(file: &'a OsFile, len: u64) -> Self {
        Self {
            file,
            len,
            io_error: RefCell::new(None),
        }
    }

    /// Returns the borrowed [`OsFile`] handle.
    pub fn file(&self) -> &'a OsFile {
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

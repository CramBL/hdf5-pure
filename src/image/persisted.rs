//! Borrowed [`OsFile`] sources used while opening an editing session.

use std::cell::RefCell;
use std::io;

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private as image_io;

use crate::error::Error;
use crate::free_sections::{self, ManagerLocation};

use super::ImageError;
use super::os_file::OsFile;

/// A borrowed file source for parsing before an editing image is built.
///
/// Reads through the shared file cursor. Call [`finish`](Self::finish) after a fallible
/// traversal to recover any captured I/O error. The caller must reposition the handle before
/// subsequent sequential reads.
pub(crate) struct BorrowedHandle<'a> {
    file: &'a OsFile,
    len: u64,
    io_error: RefCell<Option<io::Error>>,
}

impl<'a> BorrowedHandle<'a> {
    /// Borrows `file` for reading up to `len` bytes.
    pub(crate) fn new(file: &'a OsFile, len: u64) -> Self {
        Self {
            file,
            len,
            io_error: RefCell::new(None),
        }
    }

    pub(crate) fn file(&self) -> &'a OsFile {
        self.file
    }

    /// Replaces a traversal failure with a captured I/O error if one was recorded.
    ///
    /// # Errors
    ///
    /// Converts a captured [`io::Error`] into `E` for a failed traversal. Otherwise, returns the
    /// traversal's error.
    pub(crate) fn finish<T, E>(&self, result: Result<T, E>) -> Result<T, E>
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

/// A borrowed physical manager source that preserves I/O causes.
pub(crate) struct PersistedHandle<'a> {
    file: &'a OsFile,
    len: u64,
}

impl<'a> PersistedHandle<'a> {
    /// Borrows the [`OsFile`] and recorded length from `source` for reading persisted free-space
    /// managers.
    pub(crate) fn from_borrowed(source: &BorrowedHandle<'a>) -> Self {
        Self {
            file: source.file(),
            len: source.len(),
        }
    }
}

impl free_sections::PersistedManagerSource for PersistedHandle<'_> {
    type Error = Error;

    fn len(&self) -> u64 {
        self.len
    }

    fn read(&self, range: FileRange) -> Result<Vec<u8>, Error> {
        let Self { file, len } = *self;
        if range.end().get() > len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: len,
            }
            .into());
        }
        let mut bytes = vec![0; ByteLength::new(range.length()).to_usize()?];
        image_io::read_bounded(file, len, range.start().get(), &mut bytes)?;
        Ok(bytes)
    }

    fn contextual_error(context: ManagerLocation, error: Error) -> Error {
        let ManagerLocation {
            slot,
            header_address,
            section_list_address,
            section,
        } = context;
        Error::PersistedFreeSpace {
            manager_slot: slot,
            header_address,
            section_list_address,
            section,
            source: Box::new(error),
        }
    }
}

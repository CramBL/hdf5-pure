use std::cell::RefCell;
use std::fs;
use std::io::{Read, Seek, SeekFrom};

#[cfg(test)]
use test_util::disk_log;

use hdf5_pure_core::__private::FileRange;

use crate::convert::Narrow;
use crate::error::{Error, FormatError};
use crate::free_sections::{self, ManagerLocation};
use crate::source::Source;

/// Reads a physical range and converts I/O failures to format errors.
///
/// The caller serializes access to the shared file cursor.
///
/// # Errors
///
/// Returns [`FormatError::Source`] for a seek or read failure,
/// [`FormatError::UnexpectedSourceEof`] if the end of the range exceeds `len`, or
/// [`FormatError::OffsetOverflow`] if its end overflows.
pub(crate) fn read_at_handle(
    handle: &fs::File,
    len: u64,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), FormatError> {
    read_at_handle_io(handle, len, offset, buf).map_err(|error| match error {
        Error::Format(error) => error,
        Error::Io(error) => FormatError::Source(std::format!("{error}")),
        error => FormatError::Internal(std::format!("unexpected handle read error: {error}")),
    })
}

/// Reads an exact physical range while retaining seek and read errors.
///
/// The caller serializes access to the shared file cursor.
///
/// # Errors
///
/// Returns [`Error::Io`] for a seek or read failure, including a short read within the recorded
/// source length. Returns [`Error::Format`] with [`FormatError::UnexpectedSourceEof`] if the
/// end of the range exceeds `len`, or [`FormatError::OffsetOverflow`] if its end overflows.
pub(crate) fn read_at_handle_io(
    handle: &fs::File,
    len: u64,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), Error> {
    let end = offset
        .checked_add(buf.len() as u64)
        .ok_or(FormatError::OffsetOverflow {
            offset,
            length: buf.len() as u64,
        })?;
    if end > len {
        return Err(FormatError::UnexpectedSourceEof {
            expected: end,
            available: len,
        }
        .into());
    }
    let mut h = handle;
    h.seek(SeekFrom::Start(offset))?;
    #[cfg(test)]
    disk_log::record_read_request(offset, buf.len());
    h.read_exact(buf)?;
    Ok(())
}

/// A borrowed file source for parsing before an editing image is built.
///
/// Reads through the shared file cursor. Call [`finish`](Self::finish) after a fallible
/// traversal to recover any captured I/O error. The caller must reposition the handle before
/// subsequent sequential reads.
pub(crate) struct BorrowedHandle<'a> {
    handle: &'a fs::File,
    len: u64,
    io_error: RefCell<Option<std::io::Error>>,
}

impl<'a> BorrowedHandle<'a> {
    pub(crate) fn new(handle: &'a fs::File, len: u64) -> Self {
        Self {
            handle,
            len,
            io_error: RefCell::new(None),
        }
    }

    /// Returns a manager source that retains I/O errors and decoded manager context.
    pub(crate) fn manager_source(&self) -> PersistedHandle<'_> {
        let Self {
            handle,
            len,
            io_error: _,
        } = *self;
        PersistedHandle::new(handle, len)
    }

    /// Converts a traversal failure while restoring a captured I/O error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for a failed traversal if an I/O error was captured. Otherwise,
    /// converts the traversal's error.
    pub(crate) fn finish<T>(&self, result: Result<T, impl Into<Error>>) -> Result<T, Error> {
        result.map_err(|error| {
            self.io_error
                .borrow_mut()
                .take()
                .map_or_else(|| error.into(), Error::Io)
        })
    }
}

impl Source for BorrowedHandle<'_> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let Self {
            handle,
            len,
            io_error,
        } = self;
        read_at_handle_io(handle, *len, offset, buf).map_err(|error| match error {
            Error::Format(error) => error,
            Error::Io(error) => {
                let message = error.to_string();
                *io_error.borrow_mut() = Some(error);
                FormatError::Source(message)
            }
            error => FormatError::Internal(format!("unexpected handle read error: {error}")),
        })
    }
}

/// A borrowed physical manager source that preserves I/O causes.
pub(crate) struct PersistedHandle<'a> {
    handle: &'a fs::File,
    len: u64,
}

impl<'a> PersistedHandle<'a> {
    pub(crate) fn new(handle: &'a fs::File, len: u64) -> Self {
        Self { handle, len }
    }
}

impl free_sections::PersistedManagerSource for PersistedHandle<'_> {
    type Error = Error;

    fn len(&self) -> u64 {
        self.len
    }

    fn read(&self, range: FileRange) -> Result<Vec<u8>, Error> {
        let Self { handle, len } = *self;
        if range.end().get() > len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: len,
            }
            .into());
        }
        let mut bytes = vec![0; range.length().to_usize()?];
        read_at_handle_io(handle, len, range.start().get(), &mut bytes)?;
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

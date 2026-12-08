//! Borrowed [`FileBackend`] manager source used while opening an editing session.
//!
//! [`PersistedHandle`] adapts the [`FileBackend`] and length from a [`ProbingSource`]
//! to [`free_sections::PersistedManagerSource`].

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private as image_io;

use crate::error::Error;
use crate::free_sections::{self, ManagerLocation};

use super::{FileBackend, ProbingSource};

/// A borrowed physical manager source that preserves I/O causes.
pub(crate) struct PersistedHandle<'a> {
    file: &'a FileBackend,
    len: u64,
}

impl<'a> PersistedHandle<'a> {
    /// Borrows the [`FileBackend`] and recorded length from `source` for reading persisted free-space
    /// managers.
    pub(crate) fn from_probing_source(source: &ProbingSource<'a, FileBackend>) -> Self {
        Self {
            file: source.backend(),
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

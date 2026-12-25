//! Borrowed [`StorageBackend`] manager source used while opening an editing session.
//!
//! [`PersistedHandle`] adapts the [`StorageBackend`] and length from a [`ProbingSource`]
//! to [`free_sections::PersistedManagerSource`].

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::{FormatError, Source as _};
use hdf5_pure_io::__private as image_io;

use crate::error::Error;
use crate::free_sections::{self, ManagerLocation};

use super::{ProbingSource, StorageBackend};

/// A borrowed physical manager source that preserves backend errors.
#[derive(Debug)]
pub struct PersistedHandle<'a, S> {
    backend: &'a S,
    len: u64,
}

impl<'a, S: StorageBackend> PersistedHandle<'a, S> {
    /// Borrows the [`StorageBackend`] and recorded length from `source` for reading persisted
    /// free-space managers.
    pub(crate) fn from_probing_source(source: &ProbingSource<'a, S>) -> Self {
        Self {
            backend: source.backend(),
            len: source.len(),
        }
    }
}

impl<S: StorageBackend> free_sections::PersistedManagerSource for PersistedHandle<'_, S>
where
    Error: From<S::Error>,
{
    type Error = Error;

    fn len(&self) -> u64 {
        self.len
    }

    fn read(&self, range: FileRange) -> Result<Vec<u8>, Error> {
        let Self { backend, len } = *self;
        if range.end().get() > len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: len,
            }
            .into());
        }
        let mut bytes = vec![0; ByteLength::new(range.length()).to_usize()?];
        image_io::read_bounded(backend, len, range.start().get(), &mut bytes)?;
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

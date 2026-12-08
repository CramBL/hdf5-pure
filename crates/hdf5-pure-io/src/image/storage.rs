//! Portable [`StorageBackend`] trait, [`StorageError`], and bounded read helpers.

use alloc::format;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::FormatError;

/// A random-access, mutable byte backing store.
///
/// Offsets are absolute byte positions measured from the start of the store. Implementations
/// supply positioned reads, writes, resizing, and durability barriers for
/// [`BufferedWrites`](super::BufferedWrites) and the
/// [`FileImage`](super::FileImage) backings.
#[expect(
    clippy::len_without_is_empty,
    reason = "StorageBackend::len queries the backing store's byte length, and callers do not \
              query emptiness separately"
)]
pub trait StorageBackend {
    /// The error type returned by storage operations.
    type Error: fmt::Display;

    /// Returns the current byte length of the store.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if querying the length fails.
    fn len(&self) -> Result<u64, Self::Error>;

    /// Reads `buf.len()` bytes from the store starting at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if reading fails or fewer than `buf.len()` bytes are available.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), Self::Error>;

    /// Writes all of `bytes` starting at `offset`.
    ///
    /// Extends the store if `offset + bytes.len()` exceeds its current length.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if writing fails.
    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Self::Error>;

    /// Resizes the store to `len` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if resizing fails.
    fn set_len(&mut self, len: u64) -> Result<(), Self::Error>;

    /// Synchronizes store data to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if synchronization fails.
    fn sync_data(&mut self) -> Result<(), Self::Error>;

    /// Synchronizes store data and metadata to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if synchronization fails.
    fn sync_all(&mut self) -> Result<(), Self::Error>;
}

/// An error from an editing image or its backing [`StorageBackend`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StorageError<E> {
    /// An error returned by the backing [`StorageBackend`].
    Backend(E),
    /// A [`FormatError`] from the image layer, including bounds checks and clean-gap reads.
    Format(FormatError),
}

impl<E: fmt::Display> StorageError<E> {
    /// Converts this error into a [`FormatError`], formatting [`StorageError::Backend`] into
    /// [`FormatError::Source`].
    pub fn into_format_error(self) -> FormatError {
        match self {
            Self::Backend(error) => FormatError::Source(format!("{error}")),
            Self::Format(error) => error,
        }
    }
}

impl<E> From<FormatError> for StorageError<E> {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl<E: fmt::Display> fmt::Display for StorageError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => fmt::Display::fmt(error, f),
            Self::Format(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl<E: CoreError + 'static> CoreError for StorageError<E> {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            Self::Backend(error) => Some(error),
            Self::Format(error) => Some(error),
        }
    }
}

/// Reads `buf` from `backend` at `offset` after checking that the range fits within `available`.
///
/// # Errors
///
/// Returns [`StorageError::Format`] if the range overflows `u64` or exceeds `available`. Returns
/// [`StorageError::Backend`] if [`StorageBackend::read_exact_at`] fails.
pub fn read_bounded<S: StorageBackend>(
    backend: &S,
    available: u64,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), StorageError<S::Error>> {
    checked_range_end(offset, buf.len(), available)?;
    backend
        .read_exact_at(offset, buf)
        .map_err(StorageError::Backend)
}

/// Computes `offset + len` and checks that it does not exceed `available`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `offset + len` overflows `u64`, or
/// [`FormatError::UnexpectedSourceEof`] if the end exceeds `available`.
pub fn checked_range_end(offset: u64, len: usize, available: u64) -> Result<u64, FormatError> {
    let end = offset
        .checked_add(len as u64)
        .ok_or(FormatError::OffsetOverflow {
            offset,
            length: len as u64,
        })?;
    if end > available {
        return Err(FormatError::UnexpectedSourceEof {
            expected: end,
            available,
        });
    }
    Ok(end)
}

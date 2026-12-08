//! Portable byte-store trait, image error type, and bounded read helpers.

use alloc::format;
use core::error::Error as CoreError;
use core::fmt;
#[cfg(feature = "std")]
use std::io;

use hdf5_pure_core::FormatError;

#[cfg(feature = "std")]
use crate::error::Error;

/// A random-access, mutable byte backing store.
///
/// Offsets are absolute byte positions measured from the start of the store. Implementations
/// supply positioned reads, writes, resizing, and durability barriers for
/// [`BufferedWrites`](super::buffer::BufferedWrites) and the
/// [`FileImage`](super::file_image::FileImage) backings.
pub(crate) trait ByteStore {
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

/// An error from an editing image or its backing [`ByteStore`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ImageError<E> {
    /// A [`FormatError`] from the image layer, including bounds checks and clean-gap reads.
    Format(FormatError),
    /// An error returned by the backing [`ByteStore`].
    Storage(E),
}

impl<E: fmt::Display> ImageError<E> {
    /// Converts this error into a [`FormatError`], formatting a storage error into
    /// [`FormatError::Source`].
    pub(crate) fn into_format_error(self) -> FormatError {
        match self {
            Self::Format(error) => error,
            Self::Storage(error) => FormatError::Source(format!("{error}")),
        }
    }
}

impl<E> From<FormatError> for ImageError<E> {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

#[cfg(feature = "std")]
impl From<ImageError<io::Error>> for Error {
    fn from(error: ImageError<io::Error>) -> Self {
        match error {
            ImageError::Format(error) => Self::Format(error),
            ImageError::Storage(error) => Self::Io(error),
        }
    }
}

impl<E: fmt::Display> fmt::Display for ImageError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(error) => fmt::Display::fmt(error, f),
            Self::Storage(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl<E: CoreError + 'static> CoreError for ImageError<E> {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            Self::Format(error) => Some(error),
            Self::Storage(error) => Some(error),
        }
    }
}

/// Reads `buf` from `store` at `offset` after checking that the range fits within `available`.
///
/// # Errors
///
/// Returns [`ImageError::Format`] if the range overflows `u64` or exceeds `available`. Returns
/// [`ImageError::Storage`] if [`ByteStore::read_exact_at`] fails.
pub(super) fn read_bounded<S: ByteStore>(
    store: &S,
    available: u64,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), ImageError<S::Error>> {
    checked_range_end(offset, buf.len(), available)?;
    store
        .read_exact_at(offset, buf)
        .map_err(ImageError::Storage)
}

/// Computes `offset + len` and checks that it does not exceed `available`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `offset + len` overflows `u64`, or
/// [`FormatError::UnexpectedSourceEof`] if the end exceeds `available`.
pub(super) fn checked_range_end(
    offset: u64,
    len: usize,
    available: u64,
) -> Result<u64, FormatError> {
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

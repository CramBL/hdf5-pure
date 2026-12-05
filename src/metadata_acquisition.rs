use hdf5_pure_core::__private::MetadataBytesExt;
use hdf5_pure_core::__private::{FileRange, MetadataFrame};
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;

use crate::address::{BaseAddress, BaseAddressExt};
use crate::convert;
use crate::convert::Narrow;
use crate::error::FormatError;
#[cfg(doc)]
use crate::source::{Source, StoredSource};

/// Metadata reads with requests in the coordinate system of `R`.
///
/// Returned [`MetadataBytes`] retain their physical ranges. Implementations for byte slices
/// and [`Source`] use [`FileRange`]. A [`StoredSource`] requires a checked stored-coordinate range.
pub(crate) trait RangeReader<R = FileRange> {
    /// Returns the bytes of `range`, borrowed from a byte slice or read from a [`Source`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the file ends inside `range`,
    /// [`FormatError::ValueTooLargeForPlatform`] if the range length exceeds [`usize::MAX`],
    /// [`FormatError::OffsetOverflow`] if resolving a stored start exceeds [`u64::MAX`], and
    /// errors from reading a [`Source`].
    fn read_range(&self, range: R) -> Result<MetadataBytes<'_>, FormatError>;
}

impl RangeReader for [u8] {
    fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
        MetadataBytes::borrowed(range, bytes_in(self, range)?)
    }
}

/// Borrows a base-relative slice with its physical origin.
///
/// # Errors
///
/// Returns the errors of [`frame`] and [`MetadataFrame::new`].
pub(crate) fn framed_metadata(
    bytes: &[u8],
    base: BaseAddress,
) -> Result<MetadataFrame<'_>, FormatError> {
    MetadataFrame::new(PhysicalAddress::new(base.get()), frame(bytes, base)?)
}

/// Returns the bytes of `range` in `bytes`, a buffer whose first byte is at address 0.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`] if `range` extends past `bytes`.
pub(crate) fn bytes_in(bytes: &[u8], range: FileRange) -> Result<&[u8], FormatError> {
    if range.end().get() > bytes.len().to_u64() {
        return Err(unexpected_eof(range, bytes.len().to_u64()));
    }
    bytes
        .get(convert::slice_range(range.start().get(), range.length())?)
        .ok_or_else(|| unexpected_eof(range, bytes.len().to_u64()))
}

/// Reports a request past a source's extent with its original positions.
///
/// `range` and `extent` are measured from the same source origin.
pub(crate) fn unexpected_eof(range: FileRange, extent: u64) -> FormatError {
    FormatError::UnexpectedSourceEof {
        expected: range.end().get(),
        available: extent,
    }
}

/// Borrows the bytes after `base` so stored addresses index the slice directly.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`] if `base` exceeds the length of `bytes`.
fn frame(bytes: &[u8], base: BaseAddress) -> Result<&[u8], FormatError> {
    if base.is_zero() {
        return Ok(bytes);
    }
    if base.get() > bytes.len().to_u64() {
        return Err(FormatError::UnexpectedSourceEof {
            expected: base.get(),
            available: bytes.len().to_u64(),
        });
    }
    bytes
        .get(base.get().to_usize()?..)
        .ok_or(FormatError::UnexpectedSourceEof {
            expected: base.get(),
            available: bytes.len().to_u64(),
        })
}

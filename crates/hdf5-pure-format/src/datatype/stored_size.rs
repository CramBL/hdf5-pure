//! Datatype element sizes and conversions to host-sized integers.

use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::Datatype;

use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// Returns the nonzero size in bytes of one value stored at `offset_width`.
///
/// # Errors
///
/// Propagates the errors of [`Datatype::stored_size`].
#[inline]
pub fn stored_element_size(
    datatype: &Datatype,
    offset_width: OffsetWidth,
) -> Result<NonZeroU32, FormatError> {
    datatype.stored_size(offset_width)
}

/// Returns the stored element size as a nonzero host-sized integer.
///
/// # Errors
///
/// Returns the errors of [`Datatype::stored_size`], or [`FormatError::ValueTooLargeForPlatform`]
/// if the size exceeds the target's [`usize`] range.
pub fn stored_element_size_usize(
    datatype: &Datatype,
    offset_width: OffsetWidth,
) -> Result<NonZeroUsize, FormatError> {
    datatype.stored_size(offset_width)?.narrow()
}

/// Converts a datatype element size to a positive byte count.
///
/// # Errors
///
/// Returns [`FormatError::ZeroSizedDatatype`] if `size` is zero.
pub(super) fn positive_size(class: u8, size: u32) -> Result<NonZeroU32, FormatError> {
    NonZeroU32::new(size).ok_or(FormatError::ZeroSizedDatatype { class })
}

/// Checks a declared enumeration size against its base datatype's stored size.
///
/// # Errors
///
/// Returns [`FormatError::EnumBaseSizeMismatch`] if the sizes differ.
pub(super) fn check_enum_base_size(size: u32, base_size: u32) -> Result<(), FormatError> {
    // `H5O__dtype_decode_helper` in `H5Odtype.c`, HDF5 1.14.6, checks that the sizes agree.
    if size != base_size {
        return Err(FormatError::EnumBaseSizeMismatch { size, base_size });
    }
    Ok(())
}

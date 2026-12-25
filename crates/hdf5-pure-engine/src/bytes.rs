//! Fallible byte-buffer resizing and copying.

use alloc::vec::Vec;

use crate::error::FormatError;

/// Sets the buffer length to `len`, zeroing added bytes and reusing its capacity.
///
/// # Errors
///
/// Returns [`FormatError::AllocationFailed`] if reserving space fails, leaving the buffer
/// unchanged.
pub fn resize_buffer(buffer: &mut Vec<u8>, len: usize) -> Result<(), FormatError> {
    buffer
        .try_reserve_exact(len.saturating_sub(buffer.len()))
        .map_err(|source| FormatError::AllocationFailed {
            values: len,
            source,
        })?;
    buffer.resize(len, 0);
    Ok(())
}

/// Copies `slice` into a new vector with exact capacity.
///
/// # Errors
///
/// Returns [`FormatError::AllocationFailed`] if reserving `slice.len()` bytes fails.
pub(crate) fn copy_slice(slice: &[u8]) -> Result<Vec<u8>, FormatError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(slice.len())
        .map_err(|source| FormatError::AllocationFailed {
            values: slice.len(),
            source,
        })?;
    buffer.extend_from_slice(slice);
    Ok(buffer)
}

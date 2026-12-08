use alloc::vec;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::FormatError;

/// Errors returned by [`emit_with_scratch`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "error type for emit_with_scratch; current library callers use emit"
    )
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ZeroEmitError<E> {
    /// The caller passed an empty scratch buffer for a nonempty range.
    EmptyScratch,
    /// The write callback returned an error.
    Write(E),
}

impl<E: fmt::Display> fmt::Display for ZeroEmitError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyScratch => f.write_str("zero emission requires a nonempty scratch buffer"),
            Self::Write(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl<E: CoreError + 'static> CoreError for ZeroEmitError<E> {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            Self::EmptyScratch => None,
            Self::Write(error) => Some(error),
        }
    }
}

/// Returns whether a nonempty range starts at the current image length.
///
/// Returns `false` for an empty range at any address.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`] if a nonempty range extends beyond `length`
/// without starting there.
pub(crate) fn appends(range: FileRange, length: u64) -> Result<bool, FormatError> {
    if range.length() == 0 {
        return Ok(false);
    }
    if range.start().get() == length {
        return Ok(true);
    }
    if range.end().get() > length {
        return Err(FormatError::UnexpectedSourceEof {
            expected: range.end().get(),
            available: length,
        });
    }
    Ok(false)
}

/// Writes consecutive zero batches through `write`, reusing at most 64 KiB of scratch.
///
/// Calls `write` with each batch's physical offset and bytes. An empty range requires no
/// allocation or callback. Offsets and the complete range length remain [`u64`] values.
///
/// # Errors
///
/// Returns the callback's error if writing a batch fails. Stops calling `write` after that error.
pub(crate) fn emit<E>(
    range: FileRange,
    write: impl FnMut(u64, &[u8]) -> Result<(), E>,
) -> Result<(), E> {
    if range.length() == 0 {
        return Ok(());
    }
    let zeros = vec![0; scratch_length(range)];
    emit_zeroed(range, &zeros, write)
}

/// Writes consecutive zero batches through `write`, reusing `scratch` without heap allocation.
///
/// Zeroes only the prefix of `scratch` needed for `range` and passes slices of it to `write`
/// with each batch's physical offset. For an empty range, returns `Ok(())` without modifying
/// `scratch` or calling `write`, even if `scratch` is empty.
///
/// # Errors
///
/// Returns [`ZeroEmitError::EmptyScratch`] if `range` is nonempty and `scratch` is empty.
/// Returns [`ZeroEmitError::Write`] if `write` returns an error, stopping after that batch.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "entry point for caller-supplied scratch buffers; current library callers use emit"
    )
)]
pub(crate) fn emit_with_scratch<E>(
    range: FileRange,
    scratch: &mut [u8],
    write: impl FnMut(u64, &[u8]) -> Result<(), E>,
) -> Result<(), ZeroEmitError<E>> {
    if range.length() == 0 {
        return Ok(());
    }
    if scratch.is_empty() {
        return Err(ZeroEmitError::EmptyScratch);
    }
    let batch_len = bounded_length(range.length(), scratch.len());
    let zeros = &mut scratch[..batch_len];
    zeros.fill(0);
    emit_zeroed(range, zeros, write).map_err(ZeroEmitError::Write)
}

/// Writes `range` in consecutive slices of the pre-zeroed buffer `zeros` through `write`.
///
/// Callers pass a nonempty buffer filled with zero bytes.
///
/// # Errors
///
/// Returns the error from `write` if writing a batch fails, stopping after that batch.
fn emit_zeroed<E>(
    range: FileRange,
    zeros: &[u8],
    mut write: impl FnMut(u64, &[u8]) -> Result<(), E>,
) -> Result<(), E> {
    debug_assert!(!zeros.is_empty(), "zero batch scratch must be nonempty");
    let mut offset = range.start().get();
    let end = range.end().get();
    while offset < end {
        let length = bounded_length(end - offset, zeros.len());
        write(offset, &zeros[..length])?;
        offset += length as u64;
    }
    Ok(())
}

/// Returns the smaller of the range length and the zero batch limit.
fn scratch_length(range: FileRange) -> usize {
    bounded_length(range.length(), ZERO_BATCH_BYTES)
}

/// Returns the smaller of `remaining` and `limit` as a `usize`.
fn bounded_length(remaining: u64, limit: usize) -> usize {
    usize::try_from(remaining).unwrap_or(limit).min(limit)
}

/// The maximum scratch buffer length allocated by [`emit`].
pub(crate) const ZERO_BATCH_BYTES: usize = 64 * 1024;

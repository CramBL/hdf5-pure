use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
#[cfg(test)]
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::RelativeAddress;
#[cfg(test)]
use hdf5_pure_core::{Datatype, LengthWidth, OffsetWidth};
use hdf5_pure_data::__private as read_execution;
#[cfg(test)]
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::{RawReadSpec, RawReadStorage, WholeReadPlan};
#[cfg(test)]
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FormatWidths;

use crate::bytes;
use crate::chunk_cache::ChunkCache;
use crate::chunked_read;
use crate::error::FormatError;
#[cfg(test)]
use crate::source;
use crate::source::StoredBytes;

#[cfg(test)]
pub(crate) fn read_raw_data(
    file_data: &[u8],
    layout: &DataLayout,
    dataspace: &Dataspace,
    datatype: &Datatype,
) -> Result<Vec<u8>, FormatError> {
    read_raw_data_full(
        source::zero_base_bytes(file_data),
        &RawReadSpec::parse(layout, dataspace, datatype, None, FillPattern::ZERO)?,
        TEST_WIDTHS,
    )
}

/// Reads raw dataset bytes using the supplied layout, filters, and field widths.
///
/// Reads payload and index bytes from `file_data` in stored coordinates.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for a nonempty dataset with virtual storage,
/// [`FormatError::AllocationFailed`] if reserving the output buffer fails, and errors from
/// [`RawReadSpec::byte_len`], [`StoredBytes::borrow_range`],
/// [`hdf5_pure_data::__private::FillPattern::buffer`], or `chunked_read::read_chunked_data`.
pub fn read_raw_data_full(
    file_data: StoredBytes<'_>,
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    match read_execution::plan_whole_read(spec)? {
        WholeReadPlan::Ready(bytes) => Ok(bytes),
        WholeReadPlan::Contiguous { range, .. } => {
            bytes::copy_slice(file_data.borrow_range(range)?)
        }
        WholeReadPlan::Chunked => chunked_read::read_chunked_data(file_data, spec, widths),
    }
}

/// Reads raw bytes with index and decoded-chunk caching.
///
/// The reader borrows payload bytes from `file_data` and reads its indexes in stored coordinates.
/// Compact and contiguous layouts use [`read_raw_data_full`].
///
/// # Errors
///
/// Returns the errors of [`read_raw_data_full`] and
/// [`chunked_read::read_chunked_data_cached`].
pub(crate) fn read_raw_data_cached(
    file_data: StoredBytes<'_>,
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    match spec.storage() {
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached(file_data, spec, widths, cache)
        }
        RawReadStorage::Compact { .. }
        | RawReadStorage::Contiguous { .. }
        | RawReadStorage::ContiguousUnallocated
        | RawReadStorage::Virtual => read_raw_data_full(file_data, spec, widths),
    }
}

/// Reads raw dataset bytes through a stored-coordinate source view.
///
/// This is the streaming counterpart of [`read_raw_data_full`].
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for a nonempty dataset with virtual storage,
/// [`FormatError::AllocationFailed`] if reserving a compact output buffer fails, and errors from
/// [`RawReadSpec::byte_len`], [`ReadAt::read_bytes`],
/// [`hdf5_pure_data::__private::FillPattern::buffer`], or
/// [`chunked_read::read_chunked_data_from_source`].
pub(super) fn read_raw_data_full_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    match read_execution::plan_whole_read(spec)? {
        WholeReadPlan::Ready(bytes) => Ok(bytes),
        WholeReadPlan::Contiguous { range, byte_len } => source.read_bytes(range.start(), byte_len),
        WholeReadPlan::Chunked => chunked_read::read_chunked_data_from_source(source, spec, widths),
    }
}

/// Reads raw dataset bytes through a stored-coordinate source view with index and
/// decoded-chunk caching.
///
/// # Errors
///
/// Returns the errors of [`read_raw_data_full_from_source`] and
/// [`chunked_read::read_chunked_data_cached_from_source`].
pub(crate) fn read_raw_data_cached_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    match spec.storage() {
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached_from_source(source, spec, widths, cache)
        }
        RawReadStorage::Compact { .. }
        | RawReadStorage::Contiguous { .. }
        | RawReadStorage::ContiguousUnallocated
        | RawReadStorage::Virtual => read_raw_data_full_from_source(source, spec, widths),
    }
}

#[cfg(test)]
pub(super) const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

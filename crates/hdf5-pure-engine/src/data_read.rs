//! Raw dataset byte readers over resident buffers and stored-coordinate sources.

use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::StoredAddress;
#[cfg(test)]
use hdf5_pure_core::{Datatype, LengthWidth, OffsetWidth};
use hdf5_pure_data::__private as read_execution;
#[cfg(test)]
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::{RawReadSpec, RawReadStorage, WholeReadPlan};
use hdf5_pure_format::__private::FormatWidths;
#[cfg(test)]
use hdf5_pure_format::__private::{DataLayout, Dataspace};

use crate::chunk_cache::ChunkCache;
use crate::chunked_read;
use crate::error::FormatError;
#[cfg(test)]
use crate::source;
use crate::source::StoredBytes;

pub(crate) use hdf5_pure_data::__private::{
    read_as_f32, read_as_f64, read_as_i8, read_as_i16, read_as_i32, read_as_i64, read_as_strings,
    read_as_u8, read_as_u16, read_as_u32, read_as_u64,
};

#[cfg(test)]
pub(crate) fn read_raw_data(
    file_data: &[u8],
    layout: &DataLayout,
    dataspace: &Dataspace,
    datatype: &Datatype,
) -> Result<Vec<u8>, FormatError> {
    read_raw_data_full(
        source::zero_base_bytes(file_data),
        RawReadSpec::parse(layout, dataspace, datatype, None, FillPattern::ZERO)?,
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
/// and errors from [`RawReadSpec::byte_len`], [`StoredBytes::borrow_range`],
/// [`hdf5_pure_data::__private::FillPattern::buffer`], or [`chunked_read::read_chunked_data`].
pub fn read_raw_data_full(
    file_data: StoredBytes<'_>,
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    match read_execution::plan_whole_read(spec)? {
        WholeReadPlan::Ready(bytes) => Ok(bytes),
        WholeReadPlan::Contiguous { range, .. } => Ok(file_data.borrow_range(range)?.to_vec()),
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
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    match spec.storage() {
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached(file_data, spec, widths, cache)
        }
        _ => read_raw_data_full(file_data, spec, widths),
    }
}

/// Reads raw dataset bytes through a stored-coordinate source view.
///
/// This is the streaming counterpart of [`read_raw_data_full`].
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for a nonempty dataset with virtual storage,
/// and errors from [`RawReadSpec::byte_len`], [`ReadAt::read_bytes`],
/// [`hdf5_pure_data::__private::FillPattern::buffer`], or [`chunked_read::read_chunked_data_from_source`].
pub fn read_raw_data_full_from_source(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    spec: RawReadSpec<'_>,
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
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    match spec.storage() {
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached_from_source(source, spec, widths, cache)
        }
        _ => read_raw_data_full_from_source(source, spec, widths),
    }
}

#[cfg(test)]
const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

//! Raw dataset byte readers over resident buffers and stored-coordinate sources.

use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{AddressRange, StoredAddress};

use crate::chunk_cache::ChunkCache;
use crate::chunked_read;
#[cfg(test)]
use crate::data_layout::DataLayout;
#[cfg(test)]
use crate::dataspace::Dataspace;
#[cfg(test)]
use crate::datatype::Datatype;
use crate::error::FormatError;
#[cfg(test)]
use crate::fill_value::FillPattern;
use crate::read_spec::{RawReadSpec, RawReadStorage};
#[cfg(test)]
use crate::source;
use crate::source::StoredBytes;
use crate::width::FormatWidths;

#[cfg(test)]
const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: crate::width::OffsetWidth::Eight,
    lengths: crate::width::LengthWidth::Eight,
};

/// Reads raw dataset bytes using 8-byte widths, no filters, and a zero fill pattern.
///
/// Wraps [`read_raw_data_full`] for tests.
///
/// # Errors
///
/// Returns the errors of [`RawReadSpec::parse`] and [`read_raw_data_full`].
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
/// [`crate::fill_value::FillPattern::buffer`], or [`chunked_read::read_chunked_data_cached`].
pub(crate) fn read_raw_data_full(
    file_data: StoredBytes<'_>,
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    let (dataspace, fill) = (spec.dataspace(), spec.fill());
    let expected_size = spec.byte_len()?;

    // Zero-element datasets have no data to read.
    if dataspace.is_empty() {
        return Ok(Vec::new());
    }

    match spec.storage() {
        RawReadStorage::Compact { data } => Ok(data.to_vec()),
        RawReadStorage::Contiguous { address } => Ok(file_data
            .borrow_range(AddressRange::new(address, spec.byte_len_u64())?)?
            .to_vec()),
        RawReadStorage::ContiguousUnallocated => fill.buffer(expected_size),
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached(file_data, spec, widths, &ChunkCache::new())
        }
        RawReadStorage::Virtual => Err(FormatError::UnsupportedVirtualLayout),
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
/// [`chunked_read::read_chunked_data_cached_framed`].
pub(crate) fn read_raw_data_cached(
    file_data: StoredBytes<'_>,
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    match spec.storage() {
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_cached_framed(file_data, spec, widths, cache)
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
/// [`crate::fill_value::FillPattern::buffer`], or [`chunked_read::read_chunked_data_from_source`].
pub(crate) fn read_raw_data_full_from_source(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    spec: RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    let (dataspace, fill) = (spec.dataspace(), spec.fill());
    let expected_size = spec.byte_len()?;

    if dataspace.is_empty() {
        return Ok(Vec::new());
    }

    match spec.storage() {
        RawReadStorage::Compact { data } => Ok(data.to_vec()),
        RawReadStorage::Contiguous { address } => source.read_bytes(address, expected_size),
        RawReadStorage::ContiguousUnallocated => fill.buffer(expected_size),
        RawReadStorage::Chunked { .. } => {
            chunked_read::read_chunked_data_from_source(source, spec, widths)
        }
        RawReadStorage::Virtual => Err(FormatError::UnsupportedVirtualLayout),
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

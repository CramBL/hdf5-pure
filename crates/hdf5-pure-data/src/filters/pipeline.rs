use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::{Datatype, FormatError, OffsetWidth};
use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_metadata::__private::FilterStepsRef;

use crate::scaleoffset;

/// Derives a [`ChunkContext`] from `datatype`, `chunk_dims`, and `offset_width`.
///
/// # Errors
///
/// Propagates errors from [`Datatype::stored_size`].
pub fn chunk_context_from_datatype<'a>(
    chunk_dims: &'a [u64],
    datatype: &Datatype,
    offset_width: OffsetWidth,
) -> Result<ChunkContext<'a>, FormatError> {
    Ok(chunk_context_from_stored_datatype(
        chunk_dims,
        datatype,
        datatype.stored_size(offset_width)?,
    ))
}

/// Builds a [`ChunkContext`] from `element_size` and derives filter-specific scalar types from
/// `datatype`.
pub fn chunk_context_from_stored_datatype<'a>(
    chunk_dims: &'a [u64],
    datatype: &Datatype,
    element_size: NonZeroU32,
) -> ChunkContext<'a> {
    ChunkContext {
        chunk_dims,
        element_size,
        element_type: super::zfp_element_type_from_datatype(datatype),
        scale_offset_type: scaleoffset::scale_offset_type_from_datatype(datatype),
    }
}

/// Returns `None` when the `zfp` feature is disabled.
#[cfg(not(feature = "zfp"))]
pub fn zfp_element_type_from_datatype(_: &Datatype) -> Option<core::convert::Infallible> {
    None
}

/// Reverses the active filters on a stored chunk using reusable scratch state.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFilter`] if an active filter has no decoder, or another
/// [`FormatError`] on malformed filter data or output beyond a decoder's size bound.
pub(crate) fn decompress_chunk_with(
    scratch: &mut FilterScratch,
    compressed: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
    filter_mask: u32,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_filter::__private::decompress_chunk_with(
        scratch,
        compressed,
        &FilterStepsRef::new(pipeline),
        ctx,
        filter_mask,
    )
    .map_err(FormatError::from)
}

/// Applies `pipeline` to `data` using reusable scratch state.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFilter`] if a filter has no encoder, or another
/// [`FormatError`] if filter parameters are invalid.
pub fn compress_chunk_with(
    scratch: &mut FilterScratch,
    data: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_filter::__private::compress_chunk_with(
        scratch,
        data,
        &FilterStepsRef::new(pipeline),
        ctx,
    )
    .map_err(FormatError::from)
}

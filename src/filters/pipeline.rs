use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

use crate::datatype::Datatype;
use crate::error::FormatError;
use crate::filter_pipeline::{self, FilterPipeline};
use crate::scaleoffset;

/// Creates a test chunk context without filter-specific scalar types.
///
/// # Panics
///
/// Panics if `element_size` is zero.
#[cfg(test)]
pub fn basic_chunk_context<'a>(chunk_dims: &'a [u64], element_size: u32) -> ChunkContext<'a> {
    ChunkContext {
        chunk_dims,
        element_size: NonZeroU32::new(element_size).expect("a test's element size is non-zero"),
        element_type: None,
        scale_offset_type: None,
    }
}

/// Derives a [`ChunkContext`] from `datatype` and `chunk_dims`.
///
/// # Errors
///
/// Returns [`FormatError::ZeroSizedDatatype`] if `datatype` occupies zero bytes per element.
pub fn chunk_context_from_datatype<'a>(
    chunk_dims: &'a [u64],
    datatype: &Datatype,
) -> Result<ChunkContext<'a>, FormatError> {
    Ok(chunk_context_from_stored_datatype(
        chunk_dims,
        datatype,
        datatype.element_size()?,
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

/// Reverses the active filters on a stored chunk using fresh scratch state.
///
/// # Errors
///
/// Returns [`hdf5_pure_filter::__private::Error::UnsupportedFilter`] if an active filter has no
/// decoder, or another [`hdf5_pure_filter::__private::Error`] on malformed filter data or output
/// beyond a decoder's size bound.
#[cfg(test)]
pub fn decompress_chunk(
    compressed: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
    filter_mask: u32,
) -> Result<Vec<u8>, hdf5_pure_filter::__private::Error> {
    hdf5_pure_filter::__private::decompress_chunk(
        compressed,
        &filter_pipeline::FilterStepsRef::new(pipeline),
        ctx,
        filter_mask,
    )
}

/// Reverses the active filters on a stored chunk using reusable scratch state.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFilter`] if an active filter has no decoder, or another
/// [`FormatError`] on malformed filter data or output beyond a decoder's size bound.
pub fn decompress_chunk_with(
    scratch: &mut FilterScratch,
    compressed: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
    filter_mask: u32,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_filter::__private::decompress_chunk_with(
        scratch,
        compressed,
        &filter_pipeline::FilterStepsRef::new(pipeline),
        ctx,
        filter_mask,
    )
    .map_err(FormatError::from)
}

/// Applies `pipeline` to `data` using fresh scratch state.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFilter`] if a filter has no encoder, or another
/// [`FormatError`] if filter parameters are invalid.
#[cfg(test)]
pub fn compress_chunk(
    data: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_filter::__private::compress_chunk_with(
        &mut FilterScratch::new(),
        data,
        &filter_pipeline::FilterStepsRef::new(pipeline),
        ctx,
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
        &filter_pipeline::FilterStepsRef::new(pipeline),
        ctx,
    )
    .map_err(FormatError::from)
}

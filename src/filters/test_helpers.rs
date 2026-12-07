use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

use crate::error::FormatError;
use crate::filter_pipeline::{self, FilterPipeline};

pub(crate) fn basic_chunk_context<'a>(
    chunk_dims: &'a [u64],
    element_size: u32,
) -> ChunkContext<'a> {
    ChunkContext {
        chunk_dims,
        element_size: NonZeroU32::new(element_size).expect("a test's element size is non-zero"),
        element_type: None,
        scale_offset_type: None,
    }
}

pub(crate) fn decompress_chunk(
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

pub(crate) fn compress_chunk(
    data: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_data::__private::compress_chunk_with(&mut FilterScratch::new(), data, pipeline, ctx)
}

use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_filter::__private as filter;
use hdf5_pure_filter::__private::{ChunkContext, FILTER_DEFLATE, FILTER_SHUFFLE, FilterScratch};
use hdf5_pure_format::__private::{FilterDescription, FilterPipeline};

use crate::filter_steps::FilterStepsRef;

pub(crate) fn filter_pipeline(filters: Vec<FilterDescription>) -> FilterPipeline {
    FilterPipeline::new(PIPELINE_VERSION_TWO, filters).unwrap()
}

pub(crate) fn deflate_pipeline() -> FilterPipeline {
    filter_pipeline(vec![FilterDescription {
        filter_id: FILTER_DEFLATE,
        name: None,
        flags: 0,
        client_data: vec![6],
    }])
}

pub(crate) fn shuffle(width: u32) -> FilterDescription {
    FilterDescription {
        filter_id: FILTER_SHUFFLE,
        name: None,
        flags: 0,
        client_data: vec![width],
    }
}

pub(crate) fn encode_block(block: &[u8], pipeline: &FilterPipeline) -> Vec<u8> {
    let dims = [u64::try_from(block.len()).unwrap()];
    let mut scratch = FilterScratch::new();
    filter::compress_chunk_with(
        &mut scratch,
        block,
        &FilterStepsRef::new(pipeline),
        ChunkContext {
            chunk_dims: &dims,
            element_size: NonZeroU32::MIN,
            element_type: None,
            scale_offset_type: None,
        },
    )
    .unwrap()
}

// "The Data Storage - Filter Pipeline Message" of the format specification, version 4.0, defines
// pipeline version 2.
const PIPELINE_VERSION_TWO: u8 = 2;
// The filter identifier bzip2 registers with The HDF Group, which this crate has no decoder for.
pub(crate) const FILTER_BZIP2: u16 = 307;
// The messages the deflate decoders of the `deflate` and `fast-deflate` features report for a
// stream without a zlib header.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
pub(crate) const DEFLATE_HEADER_ERRORS: [&str; 2] = [
    "deflate: deflate decompression error",
    "deflate: deflate decompression error: incorrect header check",
];

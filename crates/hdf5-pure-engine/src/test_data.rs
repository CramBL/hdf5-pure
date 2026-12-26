//! Filter pipeline fixtures, checksum helpers, and error messages used by the unit tests.
//!
//! Owner-local native crosschecks use the optional reference-library helpers in `test-util-hdf5`.
//! Tests without those capabilities use independent byte builders or committed fixtures.

use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::FormatError;
use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::filter_pipeline::FilterDescription;
use crate::filter_pipeline::FilterPipeline;

/// Returns a version 2 filter pipeline of `filters`.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
pub(crate) fn filter_pipeline(filters: Vec<FilterDescription>) -> FilterPipeline {
    FilterPipeline::new(PIPELINE_VERSION_TWO, filters).unwrap()
}

/// Returns a version 2 filter pipeline of one deflate filter at level 6.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
pub(crate) fn deflate_pipeline() -> FilterPipeline {
    filter_pipeline(vec![FilterDescription {
        filter_id: crate::filter_pipeline::FILTER_DEFLATE,
        name: None,
        flags: 0,
        client_data: vec![6],
    }])
}

/// Encodes `block` through `pipeline` as one chunk of one-byte elements.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
pub(crate) fn encode_block(block: &[u8], pipeline: &FilterPipeline) -> Vec<u8> {
    compress_chunk(
        block,
        pipeline,
        basic_chunk_context(&[u64::try_from(block.len()).unwrap()], 1),
    )
    .unwrap()
}

/// Builds a [`ChunkContext`] without datatype or scale-offset metadata.
///
/// # Panics
///
/// Panics if `element_size` is zero.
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

/// Compresses `data` through `pipeline` using a fresh [`FilterScratch`].
///
/// # Errors
///
/// Returns [`FormatError`] if encoding `data` fails.
pub(crate) fn compress_chunk(
    data: &[u8],
    pipeline: &FilterPipeline,
    ctx: ChunkContext<'_>,
) -> Result<Vec<u8>, FormatError> {
    hdf5_pure_data::__private::compress_chunk_with(&mut FilterScratch::new(), data, pipeline, ctx)
}

/// Writes the Jenkins lookup3 checksum into the last four bytes of `file[at..at + len]`.
pub(crate) fn write_trailing_checksum(file: &mut [u8], at: usize, len: usize) {
    let checksum = hdf5_pure_format::__private::jenkins_lookup3(&file[at..at + len - 4]);
    file[at + len - 4..at + len].copy_from_slice(&checksum.to_le_bytes());
}

/// Converts `value` into a [`NonZeroUsize`].
///
/// # Panics
///
/// Panics if `value` is zero.
pub(crate) fn nonzero_usize(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).expect("a test's element size is non-zero")
}

// "The Data Storage - Filter Pipeline Message" of the format specification, version 4.0, defines
// pipeline version 2.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
const PIPELINE_VERSION_TWO: u8 = 2;
// The messages the deflate decoders of the `deflate` and `fast-deflate` features report for a
// stream without a zlib header.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
pub(crate) const DEFLATE_HEADER_ERRORS: [&str; 2] = [
    "deflate: deflate decompression error",
    "deflate: deflate decompression error: incorrect header check",
];

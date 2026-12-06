//! Adapts HDF5 dataset types and filter messages to the chunk filter pipeline.

mod pipeline;
mod zfp;

pub use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

#[cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "only std callers and tests construct a chunk context without a stored element width"
    )
)]
pub(crate) use self::pipeline::chunk_context_from_datatype;
#[cfg(not(feature = "zfp"))]
pub(crate) use self::pipeline::zfp_element_type_from_datatype;
#[cfg(test)]
pub(crate) use self::pipeline::{basic_chunk_context, compress_chunk, decompress_chunk};
pub(crate) use self::pipeline::{
    chunk_context_from_stored_datatype, compress_chunk_with, decompress_chunk_with,
};
#[cfg(feature = "zfp")]
pub(crate) use self::zfp::zfp_element_type_from_datatype;

#[cfg(test)]
mod tests;

//! Dataset chunk contexts and filter-pipeline helpers.

mod pipeline;
#[cfg(feature = "zfp")]
mod zfp;

pub(crate) use self::pipeline::decompress_chunk_with;
#[cfg(not(feature = "zfp"))]
pub use self::pipeline::zfp_element_type_from_datatype;
pub use self::pipeline::{
    chunk_context_from_datatype, chunk_context_from_stored_datatype, compress_chunk_with,
};
#[cfg(feature = "zfp")]
pub use self::zfp::zfp_element_type_from_datatype;

#[cfg(test)]
mod tests;

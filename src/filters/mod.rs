//! Chunk filter pipeline types and dataset filter helpers.

#[cfg(test)]
mod test_helpers;

#[cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "only std callers and tests construct a chunk context without a stored element width"
    )
)]
pub(crate) use hdf5_pure_data::__private::chunk_context_from_datatype;
pub(crate) use hdf5_pure_data::__private::chunk_context_from_stored_datatype;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_data::__private::compress_chunk_with;
#[cfg(test)]
pub(crate) use hdf5_pure_data::__private::zfp_element_type_from_datatype;
pub use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

#[cfg(test)]
pub(crate) use self::test_helpers::{basic_chunk_context, compress_chunk, decompress_chunk};

#[cfg(test)]
mod tests;

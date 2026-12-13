//! Chunk filter pipeline types and dataset filter helpers.

#[cfg(test)]
mod test_helpers;

pub use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};

#[cfg(test)]
pub(crate) use self::test_helpers::{basic_chunk_context, compress_chunk, decompress_chunk};

#[cfg(test)]
mod tests;

//! Chunked dataset writing: chunk splitting, compression, index building.

#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_data::__private::ChunkTraversal;
pub(crate) use hdf5_pure_data::__private::StorageAllocation;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkMeta;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkOptions;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkProvider;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkedDataResult;
pub(crate) use hdf5_pure_engine::__private::chunked_write::CompressedChunkSet;
pub(crate) use hdf5_pure_engine::__private::chunked_write::FilterKind;
pub(crate) use hdf5_pure_engine::__private::chunked_write::VerbatimChunks;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::assemble_chunked_at;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::compress_chunks;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::measure_chunked_at;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::measure_chunked_header;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::split_into_chunks;
pub(crate) use hdf5_pure_engine::PartialEdgeFiltering;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;
#[cfg(test)]
mod tests;

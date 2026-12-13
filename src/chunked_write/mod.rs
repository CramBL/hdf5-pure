//! Chunked dataset writing: chunk splitting, compression, index building.

#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_data::__private::ChunkTraversal;
pub(crate) use hdf5_pure_data::__private::StorageAllocation;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::PartialEdgeFilteringExt;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ArrayMeasure;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkArrayGeometry;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkArrayKind;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkIndexKind;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkMeta;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkOptions;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkProvider;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkedDataResult;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkedHeader;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkedLayout;
pub(crate) use hdf5_pure_engine::__private::chunked_write::ChunkedMeasure;
pub(crate) use hdf5_pure_engine::__private::chunked_write::CompressedChunkSet;
pub(crate) use hdf5_pure_engine::__private::chunked_write::EmptyChunkIndex;
pub(crate) use hdf5_pure_engine::__private::chunked_write::FilterKind;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::FilterSpec;
pub(crate) use hdf5_pure_engine::__private::chunked_write::PlannedChunkIndex;
pub(crate) use hdf5_pure_engine::__private::chunked_write::VerbatimChunks;
pub(crate) use hdf5_pure_engine::__private::chunked_write::VerbatimLayout;
pub(crate) use hdf5_pure_engine::__private::chunked_write::VerbatimPayload;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::assemble_chunked_at;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::chunked_write::build_chunked_data_at_ext;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunked_write::chunk_index_len;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunked_write::chunked_data_len;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::compress_chunks;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunked_write::emit_chunked_data_verbatim;
pub(crate) use hdf5_pure_engine::__private::chunked_write::measure_chunked_at;
pub(crate) use hdf5_pure_engine::__private::chunked_write::measure_chunked_header;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunked_write::plan_chunked_at;
pub(crate) use hdf5_pure_engine::__private::chunked_write::plan_chunked_data_verbatim;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunked_write::plan_index_slots;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_engine::__private::chunked_write::split_into_chunks;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::PartialEdgeFiltering;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;
#[cfg(test)]
mod tests;

//! Chunk index lookup, enumeration, and storage-span discovery.
//!
//! Functions in this module walk chunk index layouts through stored-coordinate views without
//! reading chunk payloads, returning [`ChunkInfo`] descriptors or checked storage spans.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
pub(crate) use hdf5_pure_metadata::__private::chunk_index::{
    ChunkDimensions, ChunkFiltering, ChunkInfo, ChunkedExtent, collect_btree_v1_chunks,
    collect_chunks_for_layout, collect_resident_chunks_for_layout, extends_past_extent,
};
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::{
    chunk_index_spans, collect_chunked_storage_spans, enumerate_chunks,
};
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::{
    collect_chunk_btree_node_spans, collect_chunk_info, collect_chunk_info_from_slice,
};

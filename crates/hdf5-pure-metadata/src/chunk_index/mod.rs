//! Chunk index lookup, enumeration, and storage-span discovery.
//!
//! Functions in this module walk chunk index layouts through stored-coordinate views without
//! reading chunk payloads, returning [`ChunkInfo`] descriptors or checked storage spans.

mod descriptors;
mod traversal;

pub use self::descriptors::{
    ChunkDimensions, ChunkFiltering, ChunkInfo, ChunkedExtent, ChunkedStorageSpans,
    StoredChunkSize, extends_past_extent,
};
pub use self::traversal::{
    chunk_index_spans, collect_btree_v1_chunks, collect_chunk_btree_node_spans, collect_chunk_info,
    collect_chunk_info_from_slice, collect_chunked_storage_spans, collect_chunks_for_layout,
    collect_resident_chunks_for_layout, enumerate_chunks,
};

#[cfg(test)]
mod tests;

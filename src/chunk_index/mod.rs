//! Chunk index lookup, enumeration, and storage-span discovery.
//!
//! Functions in this module walk chunk index layouts through stored-coordinate views without
//! reading chunk payloads, returning [`ChunkInfo`] descriptors or checked storage spans.

mod descriptors;
mod traversal;

#[cfg(any(feature = "std", test))]
pub(crate) use self::descriptors::StoredChunkSize;
pub(crate) use self::descriptors::{
    ChunkDimensions, ChunkFiltering, ChunkInfo, extends_past_extent,
};
#[cfg(any(feature = "std", test))]
pub(crate) use self::traversal::{
    chunk_index_spans, collect_chunked_storage_spans, enumerate_chunks,
};
pub(crate) use self::traversal::{
    collect_btree_v1_chunks, collect_chunks_for_layout, collect_resident_chunks_for_layout,
};
#[cfg(test)]
pub(crate) use self::traversal::{
    collect_chunk_btree_node_spans, collect_chunk_info, collect_chunk_info_from_slice,
};

#[cfg(test)]
mod tests;

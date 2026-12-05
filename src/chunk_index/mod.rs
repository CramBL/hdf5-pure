//! Chunk index lookup, enumeration, and storage-span discovery.
//!
//! Walks chunk index layouts through stored-coordinate views without reading chunk payloads,
//! producing [`ChunkInfo`] descriptors and checked storage spans.

mod descriptors;
#[cfg(test)]
mod tests;
mod traversal;

#[cfg(any(feature = "std", test))]
pub(crate) use self::descriptors::StoredChunkSize;
pub(crate) use self::descriptors::{
    ChunkDimensions, ChunkFiltering, ChunkInfo, extends_past_extent,
};
#[cfg(any(feature = "std", test))]
pub(crate) use self::traversal::{
    chunk_index_spans_from_source, collect_chunked_storage_spans, enumerate_chunks_from_source,
};
#[cfg(test)]
pub(crate) use self::traversal::{
    collect_chunk_btree_node_spans, collect_chunk_info, collect_chunk_info_from_source,
};
pub(crate) use self::traversal::{
    collect_chunks_for_layout, collect_chunks_for_layout_from_source,
};

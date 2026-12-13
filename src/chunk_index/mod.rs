//! Chunk index lookup, enumeration, and storage-span discovery.
//!
//! Functions in this module walk chunk index layouts through stored-coordinate views without
//! reading chunk payloads, returning [`ChunkInfo`] descriptors or checked storage spans.

pub(crate) use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
pub(crate) use hdf5_pure_metadata::__private::chunk_index::collect_chunked_storage_spans;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::{
    ChunkFiltering, collect_chunks_for_layout,
};
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::chunk_index::{chunk_index_spans, enumerate_chunks};

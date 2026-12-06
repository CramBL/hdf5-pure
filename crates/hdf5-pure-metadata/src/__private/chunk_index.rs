//! Chunk index lookup, enumeration, and storage-span discovery.

pub use crate::chunk_index::ChunkDimensions;
pub use crate::chunk_index::ChunkFiltering;
pub use crate::chunk_index::ChunkInfo;
pub use crate::chunk_index::ChunkedExtent;
pub use crate::chunk_index::ChunkedStorageSpans;
pub use crate::chunk_index::StoredChunkSize;
pub use crate::chunk_index::chunk_index_spans;
pub use crate::chunk_index::collect_btree_v1_chunks;
pub use crate::chunk_index::collect_chunk_btree_node_spans;
pub use crate::chunk_index::collect_chunk_info;
pub use crate::chunk_index::collect_chunk_info_from_slice;
pub use crate::chunk_index::collect_chunked_storage_spans;
pub use crate::chunk_index::collect_chunks_for_layout;
pub use crate::chunk_index::collect_resident_chunks_for_layout;
pub use crate::chunk_index::enumerate_chunks;
pub use crate::chunk_index::extends_past_extent;

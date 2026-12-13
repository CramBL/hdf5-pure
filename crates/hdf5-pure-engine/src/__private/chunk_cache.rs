//! Dataset chunk cache and lock interfaces shared with the workspace.

pub use crate::chunk_cache::CacheInner;
pub use crate::chunk_cache::CacheLock;
pub use crate::chunk_cache::CachePass;
pub use crate::chunk_cache::ChunkCache;
#[cfg(not(feature = "std"))]
pub use crate::nosync::Mutex as NoSyncMutex;

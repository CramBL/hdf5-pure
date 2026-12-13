//! Per-dataset chunk cache configuration, statistics, and cache storage.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::chunk_cache::CachePass;
pub(crate) use hdf5_pure_engine::__private::chunk_cache::ChunkCache;
#[cfg(feature = "std")]
pub use hdf5_pure_engine::{ChunkCacheConfig, ChunkCacheStats};

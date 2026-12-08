//! Bounded least-recently-used caching for metadata reads.

mod cache;

pub use self::cache::LockedMetadataCache;
pub use self::cache::MetadataCachingSource;
pub use self::cache::MetadataReadCache;

#[cfg(test)]
mod tests;

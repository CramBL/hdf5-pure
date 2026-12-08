//! Random-access byte sources for the reader: the [`Source`] trait and its backends.
//!
//! [`BytesSource`] reads from a buffer that holds the whole file, and [`ReadSeekSource`] from a
//! reader that seeks. [`MetadataCachingSource`] wraps either with a bounded cache of the metadata
//! reads and passes a dataset's payload through to the inner source. Internal readers use
//! [`PhysicalView`] and [`StoredView`] for coordinate-specific reads.

mod backend;
mod original;
#[cfg(test)]
mod test_views;
#[cfg(test)]
mod view_tests;

#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::PhysicalBytes;
pub(crate) use hdf5_pure_metadata::__private::PhysicalView;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::RangeReader;
pub(crate) use hdf5_pure_metadata::__private::StoredBytes;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_metadata::__private::StoredView;

#[cfg(test)]
pub(crate) use backend::BaseOffsetSource;
pub(crate) use backend::BytesSource;
pub(crate) use backend::LockedMetadataCache;
#[cfg(feature = "std")]
pub use backend::ReadSeekSource;
pub use backend::Source;
pub(crate) use backend::SourceReader;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::ValidatedSource;
#[cfg(any(feature = "std", test, doc))]
pub use backend::{MetadataCacheConfig, MetadataCacheStats, MetadataCachingSource};

#[cfg(any(feature = "std", test, doc))]
pub(crate) use original::{OriginalSource, OriginalSourceReader};

#[cfg(test)]
pub(crate) use test_views::{physical_view, stored_view, zero_base_bytes, zero_base_source};

//! Random-access byte sources for the reader: the [`Source`] trait and its backends.
//!
//! [`BytesSource`] reads from a buffer that holds the whole file, and [`ReadSeekSource`] from a
//! reader that seeks. [`MetadataCachingSource`] wraps either with a bounded cache of the metadata
//! reads and passes a dataset's payload through to the inner source. Internal readers use
//! [`PhysicalView`] and [`StoredView`] for coordinate-specific reads.

#[cfg(feature = "std")]
mod backend;
mod opened;
mod original;
#[cfg(test)]
mod test_views;

#[cfg(any(feature = "std", test, doc))]
pub(crate) use hdf5_pure_core::MetadataCacheConfig;
pub(crate) use hdf5_pure_core::MetadataCacheStats;
pub(crate) use hdf5_pure_core::Source;
#[cfg(test)]
pub(crate) use hdf5_pure_io::__private::BaseOffsetSource;
pub(crate) use hdf5_pure_io::__private::BytesSource;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use hdf5_pure_io::__private::MetadataCachingSource;
pub(crate) use hdf5_pure_io::__private::SourceReader;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use hdf5_pure_io::__private::ValidatedSource;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::PhysicalBytes;
pub(crate) use hdf5_pure_metadata::__private::PhysicalView;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::RangeReader;
pub(crate) use hdf5_pure_metadata::__private::StoredBytes;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_metadata::__private::StoredView;

#[cfg(feature = "std")]
pub use backend::ReadSeekSource;

pub(crate) use opened::OpenedSource;
pub(crate) use original::OriginalSource;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use original::OriginalSourceReader;

#[cfg(test)]
pub(crate) use test_views::{physical_view, stored_view, zero_base_bytes, zero_base_source};

#[cfg(test)]
mod view_tests;

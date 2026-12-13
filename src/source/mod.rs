//! Random-access byte sources for the reader: the [`Source`] trait and its backends.

#[cfg(test)]
mod test_views;

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_core::MetadataCacheConfig;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_core::MetadataCacheStats;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use hdf5_pure_core::Source;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::source::OpenedSource;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::source::OriginalSource;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::source::OriginalSourceReader;
#[cfg(all(feature = "std", any(test, doc)))]
pub(crate) use hdf5_pure_engine::ReadSeekSource;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_io::__private::BytesSource;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_io::__private::MetadataCachingSource;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_io::__private::SourceReader;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_io::__private::ValidatedSource;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::PhysicalBytes;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::PhysicalView;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::RangeReader;
pub(crate) use hdf5_pure_metadata::__private::StoredBytes;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::StoredView;

#[cfg(test)]
pub(crate) use test_views::{physical_view, stored_view, zero_base_bytes, zero_base_source};

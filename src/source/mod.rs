//! Random-access byte sources for the reader: the [`Source`] trait and its backends.
//!
//! [`BytesSource`] reads from a buffer that holds the whole file, and [`ReadSeekSource`] from a
//! reader that seeks. [`MetadataCachingSource`] wraps either with a bounded cache of the metadata
//! reads and passes a dataset's payload through to the inner source. Internal readers use
//! [`PhysicalView`] and [`StoredView`] for coordinate-specific reads.

#[cfg(test)]
use crate::address::{AddressMap, BaseAddress, BaseAddressExt};

mod backend;
mod original;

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
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::BytesSource;
#[cfg(feature = "std")]
pub use backend::ReadSeekSource;
pub use backend::Source;
pub(crate) use backend::SourceReader;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::{LockedMetadataCache, ValidatedSource};
#[cfg(any(feature = "std", test, doc))]
pub use backend::{MetadataCacheConfig, MetadataCacheStats, MetadataCachingSource};

#[cfg(any(feature = "std", test, doc))]
pub(crate) use original::{OriginalSource, OriginalSourceReader};

/// Borrows a stored-coordinate view of a source whose effective base is zero.
#[cfg(test)]
pub(crate) fn zero_base_source<S: Source + ?Sized>(source: &S) -> StoredView<SourceReader<'_, S>> {
    SourceReader::stored_view(source, AddressMap::from_effective_base(BaseAddress::ZERO))
}

/// Borrows a resident stored-coordinate view of an image whose effective base is zero.
#[cfg(test)]
pub(crate) fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

#[cfg(test)]
mod view_tests;

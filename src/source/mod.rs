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
mod view;

pub(crate) use view::PhysicalBytes;
pub(crate) use view::PhysicalView;
pub(crate) use view::StoredBytes;
#[cfg(any(test, doc))]
pub(crate) use view::StoredView;

#[cfg(test)]
pub(crate) use backend::BaseOffsetSource;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::BytesSource;
pub(crate) use backend::RangeReader;
pub(crate) use backend::SourceReader;
pub use backend::{MetadataCacheConfig, MetadataCacheStats, Source};
#[cfg(feature = "std")]
pub use backend::{MetadataCachingSource, ReadSeekSource};
#[cfg(feature = "std")]
pub(crate) use backend::{MetadataReadCache, ValidatedSource};
pub(crate) use backend::{legacy_framed_region, legacy_stored_range};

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

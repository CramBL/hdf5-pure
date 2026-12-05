//! Random-access byte sources for the reader: the [`Source`] trait and its backends.
//!
//! [`BytesSource`] reads from a buffer that holds the whole file, and [`ReadSeekSource`] from a
//! reader that seeks. [`MetadataCachingSource`] wraps either with a bounded cache of the metadata
//! reads and passes a dataset's payload through to the inner source. Internal readers use
//! [`PhysicalSource`] and [`StoredSource`] for coordinate-specific reads.

#[cfg(test)]
use crate::address::AddressContext;
#[cfg(test)]
use crate::address::{BaseAddress, BaseAddressExt};

mod backend;
mod original;
mod view;

pub(crate) use view::PhysicalBytes;
pub(crate) use view::PhysicalSource;
#[cfg(any(test, doc))]
pub(crate) use view::StoredSource;
pub(crate) use view::{StoredBytes, StoredMetadata, StoredRead};

pub(crate) use crate::metadata_acquisition::RangeReader;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use crate::metadata_acquisition::{bytes_in, unexpected_eof};
#[cfg(test)]
pub(crate) use backend::BaseOffsetSource;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::BytesSource;
pub(crate) use backend::SourceAcquisition;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use backend::SourceMetadata;
pub use backend::{MetadataCacheConfig, MetadataCacheStats, Source};
#[cfg(feature = "std")]
pub use backend::{MetadataCachingSource, ReadSeekSource};
#[cfg(feature = "std")]
pub(crate) use backend::{MetadataReadCache, ValidatedSource};
pub(crate) use backend::{legacy_framed_region, legacy_stored_range};

#[cfg(any(feature = "std", test, doc))]
pub(crate) use original::OriginalSource;

/// Borrows a stored-coordinate view of a source whose effective base is zero.
#[cfg(test)]
pub(crate) fn zero_base_source<S: Source + ?Sized>(
    source: &S,
) -> StoredSource<SourceAcquisition<'_, S>> {
    PhysicalSource::for_test(
        source,
        AddressContext::from_effective_base(BaseAddress::ZERO),
    )
    .stored()
}

/// Borrows a resident stored-coordinate view of an image whose effective base is zero.
#[cfg(test)]
pub(crate) fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::for_test(
        bytes,
        AddressContext::from_effective_base(BaseAddress::ZERO),
    )
    .stored()
    .unwrap()
}

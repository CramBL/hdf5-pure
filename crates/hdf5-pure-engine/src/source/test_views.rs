//! Test helpers that construct physical and stored views over sources and byte slices.

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};

use super::{PhysicalBytes, PhysicalView, Source, SourceReader, StoredBytes, StoredView};

/// Pairs a borrowed [`Source`] with `format` in a [`PhysicalView`].
pub(crate) const fn physical_view<S: Source + ?Sized>(
    inner: &S,
    format: ImageFormat,
) -> PhysicalView<SourceReader<'_, S>> {
    PhysicalView::with_format(SourceReader::new(inner), format)
}

/// Borrows `inner` as a [`StoredView`] using [`FormatWidths::EIGHT`] and `address_map`.
pub(crate) const fn stored_view<S: Source + ?Sized>(
    inner: &S,
    address_map: AddressMap,
) -> StoredView<SourceReader<'_, S>> {
    physical_view(inner, ImageFormat::new(FormatWidths::EIGHT, address_map)).stored()
}

/// Borrows a stored-coordinate view of a source whose effective base is zero.
pub(crate) fn zero_base_source<S: Source + ?Sized>(source: &S) -> StoredView<SourceReader<'_, S>> {
    stored_view(source, AddressMap::from_effective_base(BaseAddress::ZERO))
}

/// Borrows a resident stored-coordinate view of an image whose effective base is zero.
pub(crate) fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

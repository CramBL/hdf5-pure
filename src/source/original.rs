use alloc::vec::Vec;

use hdf5_pure_core::__private::{ReadAt, ResidentReadAt};
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;

use crate::address::{AddressMap, ImageFormat};
use crate::error::FormatError;

use super::PhysicalView;
use super::Source;
use super::SourceReader;
#[cfg(test)]
use super::StoredView;
#[cfg(test)]
use crate::width::FormatWidths;

/// An opened backend in its original source coordinates, paired with its [`ImageFormat`].
///
/// Only the opened-file backend wrapper implements this sealed interface. Reads use offsets
/// from the beginning of the original source, and the format widths and address map belong to
/// the owning file or write engine. Resident bytes include the complete source and any
/// userblock prefix.
pub(crate) trait OriginalSource: sealed::Sealed + Source {
    /// Returns the owning image's format widths and effective stored-to-physical mapping.
    fn format(&self) -> ImageFormat;

    /// Returns the owning image's effective stored-to-physical mapping.
    fn address_map(&self) -> AddressMap {
        self.format().address_map()
    }

    /// Borrows the complete original image when the backend exposes resident bytes.
    fn resident_bytes(&self) -> Option<&[u8]>;
}

/// Adapts a borrowed [`OriginalSource`] to [`ReadAt`] and [`ResidentReadAt`].
///
/// Forwards reads to the wrapped [`Source`] and exposes its resident bytes when available.
pub(crate) struct OriginalSourceReader<'a, S: OriginalSource + ?Sized> {
    inner: &'a S,
}

impl<'a, S: OriginalSource + ?Sized> OriginalSourceReader<'a, S> {
    /// Wraps a borrowed [`OriginalSource`] as a [`ReadAt`] reader.
    pub(crate) const fn new(inner: &'a S) -> Self {
        Self { inner }
    }
}

impl<S: OriginalSource + ?Sized> ReadAt<PhysicalAddress> for OriginalSourceReader<'_, S> {
    fn len(&self) -> u64 {
        SourceReader::new(self.inner).len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        SourceReader::new(self.inner).read_into(address, buf)
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        SourceReader::new(self.inner).read_bytes(address, len)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        SourceReader::new(self.inner).read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        SourceReader::new(self.inner).metadata_origin()
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address.get(), len)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        self.inner.resident_bytes()
    }
}

impl<'a, S: OriginalSource + ?Sized> ResidentReadAt<'a> for OriginalSourceReader<'a, S> {
    fn borrow_resident(self) -> Option<&'a [u8]> {
        self.inner.resident_bytes()
    }
}

impl<S: OriginalSource + ?Sized> Clone for OriginalSourceReader<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: OriginalSource + ?Sized> Copy for OriginalSourceReader<'_, S> {}

impl<'a, S: OriginalSource + ?Sized> PhysicalView<OriginalSourceReader<'a, S>> {
    /// Borrows an opened backend and captures its format widths and effective address map.
    pub(crate) fn new(inner: &'a S) -> Self {
        Self::with_format(OriginalSourceReader::new(inner), inner.format())
    }
}

#[cfg(test)]
impl<'a, S: Source + ?Sized> PhysicalView<SourceReader<'a, S>> {
    /// Associates a test source with the supplied image format.
    pub(crate) const fn for_test(inner: &'a S, format: ImageFormat) -> Self {
        Self::with_format(SourceReader::new(inner), format)
    }
}

#[cfg(test)]
impl<'a, S: Source + ?Sized> StoredView<SourceReader<'a, S>> {
    /// Associates a test source with the supplied address map for stored-coordinate reads.
    pub(crate) const fn for_test(inner: &'a S, address_map: AddressMap) -> Self {
        PhysicalView::for_test(inner, ImageFormat::new(FormatWidths::EIGHT, address_map)).stored()
    }
}

mod sealed {
    #[cfg(feature = "std")]
    use crate::reader::OpenedSource;

    pub trait Sealed {}

    #[cfg(feature = "std")]
    impl Sealed for OpenedSource<'_> {}
}

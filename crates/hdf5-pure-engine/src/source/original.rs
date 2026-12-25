//! Sealed original-source trait and [`ReadAt`] adapter for opened backends.

use alloc::vec::Vec;

use hdf5_pure_core::__private::{ReadAt, ResidentReadAt};
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};

use super::PhysicalView;
use super::Source;
use super::SourceReader;

/// An opened backend in its original source coordinates, paired with its [`ImageFormat`].
///
/// Only the opened-file backend wrapper implements this sealed interface. Reads use offsets
/// from the beginning of the original source, and the format widths and address map belong to
/// the owning file or write engine. Resident bytes include the complete source and any
/// userblock prefix.
pub trait OriginalSource: sealed::Sealed + Source {
    /// Returns the owning image's format widths and effective stored-to-physical mapping.
    fn format(&self) -> ImageFormat;

    /// Returns the owning image's effective stored-to-physical mapping.
    fn address_map(&self) -> AddressMap {
        self.format().address_map()
    }

    /// Borrows the complete original image when the backend exposes resident bytes.
    fn resident_bytes(&self) -> Option<&[u8]>;

    /// Borrows this backend as a [`PhysicalView`] with its format widths and address map.
    fn physical_view(&self) -> PhysicalView<OriginalSourceReader<'_, Self>> {
        PhysicalView::with_format(OriginalSourceReader::new(self), self.format())
    }
}

/// Adapts a borrowed [`OriginalSource`] to [`ReadAt`] and [`ResidentReadAt`].
///
/// Forwards reads to the wrapped [`Source`] and exposes its resident bytes when available.
#[derive(Debug)]
pub struct OriginalSourceReader<'a, S: OriginalSource + ?Sized> {
    inner: &'a S,
}

impl<'a, S: OriginalSource + ?Sized> OriginalSourceReader<'a, S> {
    /// Wraps a borrowed [`OriginalSource`] as a [`ReadAt`] reader.
    pub const fn new(inner: &'a S) -> Self {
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

mod sealed {
    use super::super::OpenedSource;

    #[expect(
        unnameable_types,
        reason = "the private supertrait prevents implementations outside `OpenedSource`"
    )]
    pub trait Sealed {}

    impl Sealed for OpenedSource<'_> {}
}

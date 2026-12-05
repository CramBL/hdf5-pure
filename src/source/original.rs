use alloc::vec::Vec;

use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;

use crate::address::AddressContext;
use crate::error::FormatError;
use crate::metadata_acquisition::{BorrowedAcquisition, ByteAcquisition};

use super::PhysicalSource;
use super::Source;
use super::SourceAcquisition;

/// An opened backend in its original source coordinates, with its effective address context.
///
/// Only the opened-file backend wrapper implements this sealed interface. Reads use offsets
/// from the beginning of the original source, and the address context belongs to the owning
/// file or write engine. Resident bytes include the complete source and any userblock prefix.
pub(crate) trait OriginalSource: sealed::Sealed + Source {
    /// Returns the owning image's effective stored-to-physical mapping.
    fn addresses(&self) -> AddressContext;

    /// Borrows the complete original image when the backend exposes resident bytes.
    fn resident_bytes(&self) -> Option<&[u8]>;
}

/// Adapts a borrowed [`OriginalSource`] to [`ByteAcquisition`] and [`BorrowedAcquisition`].
///
/// Forwards reads to the wrapped [`Source`] and exposes its resident bytes when available.
pub(crate) struct OriginalSourceAcquisition<'a, S: OriginalSource + ?Sized> {
    inner: &'a S,
}

impl<'a, S: OriginalSource + ?Sized> OriginalSourceAcquisition<'a, S> {
    /// Wraps a borrowed [`OriginalSource`] for byte acquisition.
    pub(crate) const fn new(inner: &'a S) -> Self {
        Self { inner }
    }
}

impl<S: OriginalSource + ?Sized> ByteAcquisition for OriginalSourceAcquisition<'_, S> {
    fn len(&self) -> u64 {
        SourceAcquisition::new(self.inner).len()
    }

    fn read_at(&self, address: PhysicalAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        SourceAcquisition::new(self.inner).read_at(address, buffer)
    }

    fn read_exact_at(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        SourceAcquisition::new(self.inner).read_exact_at(address, length)
    }

    fn read_metadata_at(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        SourceAcquisition::new(self.inner).read_metadata_at(address, length)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        SourceAcquisition::new(self.inner).metadata_origin()
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address.get(), length)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        self.inner.resident_bytes()
    }
}

impl<'a, S: OriginalSource + ?Sized> BorrowedAcquisition<'a> for OriginalSourceAcquisition<'a, S> {
    fn borrow_resident(self) -> Option<&'a [u8]> {
        self.inner.resident_bytes()
    }
}

impl<S: OriginalSource + ?Sized> Clone for OriginalSourceAcquisition<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: OriginalSource + ?Sized> Copy for OriginalSourceAcquisition<'_, S> {}

impl<'a, S: OriginalSource + ?Sized> PhysicalSource<OriginalSourceAcquisition<'a, S>> {
    /// Borrows an opened backend and captures its effective address context.
    pub(crate) fn new(inner: &'a S) -> Self {
        Self::from_acquisition(OriginalSourceAcquisition::new(inner), inner.addresses())
    }
}

#[cfg(test)]
impl<'a, S: Source + ?Sized> PhysicalSource<SourceAcquisition<'a, S>> {
    /// Associates a test source with the supplied effective address context.
    pub(crate) const fn for_test(inner: &'a S, addresses: AddressContext) -> Self {
        Self::from_acquisition(SourceAcquisition::new(inner), addresses)
    }
}

mod sealed {
    #[cfg(feature = "std")]
    use crate::reader::OpenedSource;

    pub trait Sealed {}

    #[cfg(feature = "std")]
    impl Sealed for OpenedSource<'_> {}
}

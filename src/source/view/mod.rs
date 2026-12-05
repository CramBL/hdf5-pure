//! Borrowed source views with physical or stored address coordinates.

use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{AddressRange, MetadataBytes, PhysicalAddress, StoredAddress};

use crate::address::{AddressContext, MetadataContext};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::metadata_acquisition::{
    AcquisitionMetadata, BorrowedAcquisition, ByteAcquisition, RangeReader,
};

mod bytes;
mod read;

pub(crate) use bytes::StoredBytes;
pub(crate) use read::{StoredMetadata, StoredRead};

/// A byte acquisition addressed by physical positions paired with an address context.
///
/// Reads forward to the wrapped [`ByteAcquisition`]. Metadata reads retain the acquisition's
/// ownership and physical ranges, including any [`ByteAcquisition::metadata_origin`]. Call
/// [`stored`](Self::stored) to switch to stored-coordinate reads using the captured context.
#[derive(Clone, Copy)]
pub(crate) struct PhysicalSource<A: ByteAcquisition> {
    inner: A,
    addresses: AddressContext,
}

impl<A: ByteAcquisition> PhysicalSource<A> {
    /// Pairs a [`ByteAcquisition`] with an opened image's effective address context.
    pub(crate) const fn from_acquisition(inner: A, addresses: AddressContext) -> Self {
        Self { inner, addresses }
    }

    /// Pairs a [`ByteAcquisition`] with the address context of `context`.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "portable metadata context constructor currently exercised only in unit tests"
        )
    )]
    pub(crate) const fn with_context(inner: A, context: MetadataContext) -> Self {
        Self {
            inner,
            addresses: context.addresses(),
        }
    }

    /// Converts this physical view into a [`StoredSource`] using the captured address context.
    pub(crate) const fn stored(self) -> StoredSource<A> {
        StoredSource { physical: self }
    }

    /// Returns the captured effective address context.
    pub(crate) const fn addresses(&self) -> AddressContext {
        self.addresses
    }

    /// Borrows the wrapped [`ByteAcquisition`].
    pub(crate) const fn acquisition(&self) -> &A {
        &self.inner
    }

    /// Adapts the wrapped acquisition to [`MetadataSource`].
    ///
    /// [`MetadataSource`]: hdf5_pure_format::__private::MetadataSource
    pub(crate) const fn metadata(&self) -> AcquisitionMetadata<'_, A> {
        AcquisitionMetadata(&self.inner)
    }

    /// Returns the total readable byte length of the acquisition.
    pub(crate) fn len(&self) -> u64 {
        self.inner.len()
    }

    /// Reads `buffer.len()` bytes at physical `address` into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ByteAcquisition::read_at`].
    pub(crate) fn read_at(
        &self,
        address: PhysicalAddress,
        buffer: &mut [u8],
    ) -> Result<(), FormatError> {
        self.inner.read_at(address, buffer)
    }

    /// Reads `length` bytes at physical `address` into a new vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ByteAcquisition::read_exact_at`].
    pub(crate) fn read_exact_at(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_exact_at(address, length)
    }

    /// Reads `length` metadata bytes at physical `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ByteAcquisition::read_metadata_at`].
    pub(crate) fn read_metadata_at(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_at(address, length)
    }

    /// Reads `length` metadata bytes at physical `address` with a checked physical range.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ByteAcquisition::read_metadata`].
    pub(crate) fn read_metadata(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address, length)
    }

    /// Returns the physical file position corresponding to address zero of the acquisition.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ByteAcquisition::metadata_origin`].
    pub(crate) fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }
}

impl<'a, A: BorrowedAcquisition<'a>> PhysicalSource<A> {
    /// Borrows the complete resident image when the acquisition exposes resident bytes.
    pub(crate) fn resident(&self) -> Option<PhysicalBytes<'a>> {
        self.inner.borrow_resident().map(|bytes| PhysicalBytes {
            bytes,
            addresses: self.addresses,
        })
    }
}

impl<A: ByteAcquisition> RangeReader for PhysicalSource<A> {
    fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
        self.read_metadata(range.start(), range.length().to_usize()?)
    }
}

/// A complete resident image paired with its opened address context.
///
/// Readers obtain this view through [`PhysicalSource::resident`]. The borrowed image includes
/// any userblock prefix, and conversion to [`StoredBytes`] uses the captured effective base.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhysicalBytes<'a> {
    bytes: &'a [u8],
    addresses: AddressContext,
}

impl<'a> PhysicalBytes<'a> {
    /// Pairs a resident image slice with its effective address context.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "portable resident constructor currently exercised only in unit tests"
        )
    )]
    pub(crate) const fn new(bytes: &'a [u8], addresses: AddressContext) -> Self {
        Self { bytes, addresses }
    }

    /// Pairs a resident image slice with the address context of `context`.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "portable metadata context constructor currently exercised only in unit tests"
        )
    )]
    pub(crate) const fn with_context(bytes: &'a [u8], context: MetadataContext) -> Self {
        Self {
            bytes,
            addresses: context.addresses(),
        }
    }

    /// Borrows the complete original image, including any userblock prefix.
    pub(crate) const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the effective address context captured from the opened backend.
    pub(crate) const fn addresses(self) -> AddressContext {
        self.addresses
    }

    /// Associates a test image with the supplied effective address context.
    #[cfg(test)]
    pub(crate) fn for_test(bytes: &'a [u8], addresses: AddressContext) -> Self {
        Self::new(bytes, addresses)
    }

    /// Borrows the suffix beginning at the opened image's effective base.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the base exceeds the image's byte length,
    /// and errors from [`StoredBytes::new`].
    pub(crate) fn stored(self) -> Result<StoredBytes<'a>, FormatError> {
        StoredBytes::new(self)
    }
}

/// A byte acquisition addressed by stored coordinates relative to an effective base.
///
/// Each read adds the captured effective base to its [`StoredAddress`] before forwarding to the
/// wrapped [`PhysicalSource`]. Metadata reads retain the acquisition's ownership
/// and physical ranges.
#[derive(Clone, Copy)]
pub(crate) struct StoredSource<A: ByteAcquisition> {
    physical: PhysicalSource<A>,
}

#[expect(
    clippy::same_name_method,
    reason = "StoredRead delegates to these methods on StoredSource"
)]
impl<A: ByteAcquisition> StoredSource<A> {
    /// Returns the readable byte length from the effective base to the end of the acquisition.
    pub(crate) fn len(&self) -> u64 {
        self.physical
            .len()
            .saturating_sub(self.physical.addresses.effective_base().get())
    }

    /// Reads `buffer.len()` bytes at stored `address` into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if resolving `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalSource::read_at`].
    pub(crate) fn read_at(
        &self,
        address: StoredAddress,
        buffer: &mut [u8],
    ) -> Result<(), FormatError> {
        self.physical
            .read_at(self.physical.addresses.resolve(address)?, buffer)
    }

    /// Reads `length` bytes at stored `address` into a vector after checking the stored extent.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the stored end or resolved address exceeds
    /// [`u64::MAX`], [`FormatError::UnexpectedSourceEof`] if the stored end exceeds
    /// [`len`](Self::len), and errors from [`PhysicalSource::read_exact_at`].
    pub(crate) fn read_exact_at(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        let range = AddressRange::new(address, length.to_u64())?;
        if range.end().get() > self.len() {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: self.len(),
            });
        }
        self.physical
            .read_exact_at(self.physical.addresses.resolve(address)?, length)
    }

    /// Reads `length` metadata bytes at stored `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if resolving `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalSource::read_metadata_at`].
    pub(crate) fn read_metadata_at(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.physical
            .read_metadata_at(self.physical.addresses.resolve(address)?, length)
    }

    /// Reads `length` metadata bytes at stored `address` with a checked physical range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if resolving `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalSource::read_metadata`].
    pub(crate) fn read_metadata(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.physical
            .read_metadata(self.physical.addresses.resolve(address)?, length)
    }

    /// Returns the physical file position corresponding to stored address zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if adding the effective base to the acquisition's
    /// metadata origin exceeds [`u64::MAX`], and errors from [`PhysicalSource::metadata_origin`].
    pub(crate) fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.physical
            .metadata_origin()?
            .checked_add(self.physical.addresses.effective_base().get())
    }
}

impl<A: ByteAcquisition> RangeReader<AddressRange<StoredAddress>> for StoredSource<A> {
    fn read_range(
        &self,
        range: AddressRange<StoredAddress>,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.read_metadata(range.start(), range.length().to_usize()?)
    }
}

#[cfg(test)]
mod tests;

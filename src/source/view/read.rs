//! Read operations for source views with established stored-address coordinates.

use alloc::vec::Vec;

use hdf5_pure_core::AddressRange;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::MetadataSource;

use crate::address::StoredAddressExt;
use crate::error::FormatError;
use crate::metadata_acquisition::{ByteAcquisition, RangeReader};

use super::{StoredBytes, StoredSource};

/// A source view addressed in the opened image's stored coordinates.
///
/// Only [`StoredSource`] and [`StoredBytes`] implement this sealed trait. Payload reads use the
/// raw read path, and metadata reads retain the acquisition's physical ranges and ownership.
pub(crate) trait StoredRead:
    sealed::Sealed + RangeReader<AddressRange<StoredAddress>>
{
    /// Returns the readable byte length in the stored-coordinate frame.
    fn len(&self) -> u64;

    /// Returns the physical metadata position corresponding to stored address zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if adding the effective base to the acquisition's
    /// metadata origin exceeds [`u64::MAX`], and errors from [`ByteAcquisition::metadata_origin`].
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError>;

    /// Resolves `address` to a physical position relative to the acquisition's start.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `address` plus the effective base exceeds
    /// [`u64::MAX`].
    fn source_address(&self, address: StoredAddress) -> Result<PhysicalAddress, FormatError>;

    /// Reads `buffer.len()` bytes at stored `address` into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or endpoint arithmetic
    /// overflows, [`FormatError::UnexpectedSourceEof`] if the request extends past the source,
    /// and backend read errors.
    fn read_at(&self, address: StoredAddress, buffer: &mut [u8]) -> Result<(), FormatError>;

    /// Reads `length` bytes at stored `address` into a vector after checking [`len`](Self::len).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or endpoint arithmetic
    /// overflows, [`FormatError::UnexpectedSourceEof`] if the stored end exceeds
    /// [`len`](Self::len), and backend read errors.
    fn read_exact_at(&self, address: StoredAddress, length: usize) -> Result<Vec<u8>, FormatError>;

    /// Reads `length` metadata bytes at stored `address` with their original ownership and
    /// physical range.
    ///
    /// With [`StoredBytes`], the reader borrows the resident image. With [`StoredSource`], it
    /// forwards to the acquisition's metadata read, including any cache.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or the physical metadata
    /// range overflows, [`FormatError::UnexpectedSourceEof`] if the request extends past the
    /// source, and backend metadata errors.
    fn read_metadata(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError>;

    /// Reads `length` metadata bytes at stored `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Self::read_metadata`] or [`ByteAcquisition::read_metadata_at`].
    fn read_metadata_at(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError>;
}

impl<A: ByteAcquisition> StoredRead for StoredSource<A> {
    fn len(&self) -> u64 {
        Self::len(self)
    }
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Self::metadata_origin(self)
    }
    fn source_address(&self, address: StoredAddress) -> Result<PhysicalAddress, FormatError> {
        self.physical.addresses.resolve(address)
    }
    fn read_at(&self, address: StoredAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        Self::read_at(self, address, buffer)
    }
    fn read_exact_at(&self, address: StoredAddress, length: usize) -> Result<Vec<u8>, FormatError> {
        Self::read_exact_at(self, address, length)
    }
    fn read_metadata(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        Self::read_metadata(self, address, length)
    }
    fn read_metadata_at(
        &self,
        address: StoredAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        Self::read_metadata_at(self, address, length)
    }
}

/// Adapts a [`StoredRead`] view to the [`MetadataSource`] trait that format parsers take.
///
/// Interprets each `u64` offset as a [`StoredAddress`] and forwards reads to the wrapped view.
pub(crate) struct StoredMetadata<'a, R: StoredRead + ?Sized>(pub(crate) &'a R);

impl<R: StoredRead + ?Sized> MetadataSource for StoredMetadata<'_, R> {
    type Bytes<'a>
        = MetadataBytes<'a>
    where
        Self: 'a;

    fn read_metadata(&self, offset: u64, length: usize) -> Result<Self::Bytes<'_>, FormatError> {
        self.0.read_metadata(StoredAddress::new(offset), length)
    }

    fn len(&self) -> u64 {
        self.0.len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.0.read_at(StoredAddress::new(offset), buffer)
    }

    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.0.read_metadata_at(StoredAddress::new(offset), length)
    }
}

mod sealed {
    use crate::metadata_acquisition::ByteAcquisition;

    use super::{StoredBytes, StoredSource};

    pub trait Sealed {}
    impl<A: ByteAcquisition> Sealed for StoredSource<A> {}
    impl Sealed for StoredBytes<'_> {}
}

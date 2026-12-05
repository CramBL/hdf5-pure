//! Read operations for source views with established stored-address coordinates.

use alloc::vec::Vec;

use hdf5_pure_core::AddressRange;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::MetadataSource;

use crate::address::StoredAddressExt;
use crate::error::FormatError;
use crate::read_at::{RangeReader, ReadAt};

use super::{StoredBytes, StoredView};

/// A source view addressed in the opened image's stored coordinates.
///
/// Only [`StoredView`] and [`StoredBytes`] implement this sealed trait. Payload reads use the
/// raw read path, and metadata reads retain the reader's physical ranges and ownership.
pub(crate) trait StoredRead:
    sealed::Sealed + RangeReader<AddressRange<StoredAddress>>
{
    /// Returns the readable byte length in the stored-coordinate frame.
    fn len(&self) -> u64;

    /// Returns the physical metadata position corresponding to stored address zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if adding the effective base to the reader's
    /// metadata origin exceeds [`u64::MAX`], and errors from [`ReadAt::metadata_origin`].
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError>;

    /// Resolves `address` to a physical position relative to the reader's start.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `address` plus the effective base exceeds
    /// [`u64::MAX`].
    fn source_address(&self, address: StoredAddress) -> Result<PhysicalAddress, FormatError>;

    /// Reads `buf.len()` bytes at stored `address` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or endpoint arithmetic
    /// overflows, [`FormatError::UnexpectedSourceEof`] if the request extends past the source,
    /// and backend read errors.
    fn read_into(&self, address: StoredAddress, buf: &mut [u8]) -> Result<(), FormatError>;

    /// Reads `len` bytes at stored `address` into a vector after checking [`len`](Self::len).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or endpoint arithmetic
    /// overflows, [`FormatError::UnexpectedSourceEof`] if the stored end exceeds
    /// [`len`](Self::len), and backend read errors.
    fn read_bytes(&self, address: StoredAddress, len: usize) -> Result<Vec<u8>, FormatError>;

    /// Reads `len` metadata bytes at stored `address` with their original ownership and
    /// physical range.
    ///
    /// With [`StoredBytes`], the reader borrows the resident image. With [`StoredView`], it
    /// forwards to the reader's metadata read, including any cache.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution or the physical metadata
    /// range overflows, [`FormatError::UnexpectedSourceEof`] if the request extends past the
    /// source, and backend metadata errors.
    fn read_metadata(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError>;

    /// Reads `len` metadata bytes at stored `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Self::read_metadata`] or [`ReadAt::read_metadata_bytes`].
    fn read_metadata_bytes(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError>;
}

impl<R: ReadAt> StoredRead for StoredView<R> {
    fn len(&self) -> u64 {
        Self::len(self)
    }
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Self::metadata_origin(self)
    }
    fn source_address(&self, address: StoredAddress) -> Result<PhysicalAddress, FormatError> {
        self.physical.address_map().to_physical(address)
    }
    fn read_into(&self, address: StoredAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        Self::read_into(self, address, buf)
    }
    fn read_bytes(&self, address: StoredAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        Self::read_bytes(self, address, len)
    }
    fn read_metadata(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        Self::read_metadata(self, address, len)
    }
    fn read_metadata_bytes(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        Self::read_metadata_bytes(self, address, len)
    }
}

/// Adapts a [`StoredRead`] view to the [`MetadataSource`] trait that format parsers take.
///
/// Interprets each `u64` offset as a [`StoredAddress`] and forwards reads to the wrapped view.
pub(crate) struct StoredMetadataAdapter<'a, R: StoredRead + ?Sized>(pub(crate) &'a R);

impl<R: StoredRead + ?Sized> MetadataSource for StoredMetadataAdapter<'_, R> {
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
        self.0.read_into(StoredAddress::new(offset), buffer)
    }

    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.0
            .read_metadata_bytes(StoredAddress::new(offset), length)
    }
}

mod sealed {
    use crate::read_at::ReadAt;

    use super::{StoredBytes, StoredView};

    pub trait Sealed {}
    impl<A: ReadAt> Sealed for StoredView<A> {}
    impl Sealed for StoredBytes<'_> {}
}

//! Borrowed source views with physical or stored address coordinates.

use alloc::vec::Vec;

use hdf5_pure_core::__private::{FileRange, ReadAt, ResidentReadAt};
use hdf5_pure_core::{AddressRange, MetadataBytes, PhysicalAddress, StoredAddress};

use crate::address::{AddressMap, ImageFormat};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width::FormatWidths;

mod bytes;

pub(crate) use bytes::StoredBytes;

/// A [`ReadAt`] reader addressed by physical positions and paired with an [`ImageFormat`].
///
/// Reads forward to the wrapped [`ReadAt`]. Metadata reads retain the reader's
/// ownership and physical ranges, including any [`ReadAt::metadata_origin`]. Call
/// [`stored`](Self::stored) to switch to stored-coordinate reads using the captured address map.
#[derive(Clone, Copy)]
pub(crate) struct PhysicalView<R: ReadAt<PhysicalAddress>> {
    inner: R,
    format: ImageFormat,
}

impl<R: ReadAt<PhysicalAddress>> PhysicalView<R> {
    /// Pairs a [`ReadAt`] reader with an opened image's format widths and address mapping.
    pub(crate) const fn with_format(inner: R, format: ImageFormat) -> Self {
        Self { inner, format }
    }

    /// Converts this physical view into a [`StoredView`] using the captured image format.
    pub(crate) const fn stored(self) -> StoredView<R> {
        StoredView { physical: self }
    }

    /// Returns the captured format widths and address mapping.
    pub(crate) const fn format(&self) -> ImageFormat {
        self.format
    }

    /// Returns the captured offset and length widths.
    pub(crate) const fn widths(&self) -> FormatWidths {
        self.format.widths()
    }

    /// Returns the captured effective address map.
    pub(crate) const fn address_map(&self) -> AddressMap {
        self.format.address_map()
    }

    /// Borrows the wrapped [`ReadAt`] reader.
    pub(crate) const fn reader(&self) -> &R {
        &self.inner
    }
}

impl<'a, R: ResidentReadAt<'a>> PhysicalView<R> {
    /// Borrows the complete resident image when the reader exposes resident bytes.
    pub(crate) fn resident(&self) -> Option<PhysicalBytes<'a>> {
        self.inner.borrow_resident().map(|bytes| PhysicalBytes {
            bytes,
            addresses: self.format.address_map(),
        })
    }
}

impl<R: ReadAt<PhysicalAddress>> ReadAt<PhysicalAddress> for PhysicalView<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_bytes(address, len)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address, len)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        self.inner.resident_bytes()
    }
}

impl<'a, R: ResidentReadAt<'a>> ResidentReadAt<'a> for PhysicalView<R> {
    fn borrow_resident(self) -> Option<&'a [u8]> {
        self.inner.borrow_resident()
    }
}

/// Metadata reads with requests in the coordinate system of `R`.
///
/// Returned [`MetadataBytes`] retain their physical ranges. Readers implementing
/// [`ReadAt<PhysicalAddress>`] use [`FileRange`]. Readers implementing [`ReadAt<StoredAddress>`]
/// require a checked stored-coordinate range.
pub(crate) trait RangeReader<R = FileRange> {
    /// Returns the bytes of `range`, borrowed from a byte slice or read through a [`ReadAt`]
    /// reader.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the source ends inside `range`,
    /// [`FormatError::ValueTooLargeForPlatform`] if the range length exceeds [`usize::MAX`],
    /// [`FormatError::OffsetOverflow`] if resolving a stored start or physical range exceeds
    /// [`u64::MAX`], and errors from reading the source.
    fn read_range(&self, range: R) -> Result<MetadataBytes<'_>, FormatError>;
}

impl<R: ReadAt<PhysicalAddress> + ?Sized> RangeReader<FileRange> for R {
    fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
        self.read_metadata(range.start(), range.length().to_usize()?)
    }
}

impl<R: ReadAt<StoredAddress> + ?Sized> RangeReader<AddressRange<StoredAddress>> for R {
    fn read_range(
        &self,
        range: AddressRange<StoredAddress>,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.read_metadata(range.start(), range.length().to_usize()?)
    }
}

/// A complete resident image paired with its opened address map.
///
/// Readers obtain this view through [`PhysicalView::resident`]. The borrowed image includes
/// any userblock prefix, and conversion to [`StoredBytes`] uses the captured effective base.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhysicalBytes<'a> {
    bytes: &'a [u8],
    addresses: AddressMap,
}

impl<'a> PhysicalBytes<'a> {
    /// Borrows the complete original image, including any userblock prefix.
    pub(crate) const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the effective address map captured from the opened backend.
    pub(crate) const fn address_map(self) -> AddressMap {
        self.addresses
    }

    #[cfg(test)]
    pub(crate) const fn new(bytes: &'a [u8], addresses: AddressMap) -> Self {
        Self { bytes, addresses }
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

/// A byte reader addressed by stored coordinates relative to an effective base.
///
/// Each read adds the captured effective base to its [`StoredAddress`] before forwarding to the
/// wrapped [`PhysicalView`]. Metadata reads retain the reader's ownership
/// and physical ranges.
#[derive(Clone, Copy)]
pub(crate) struct StoredView<R: ReadAt<PhysicalAddress>> {
    physical: PhysicalView<R>,
}

impl<R: ReadAt<PhysicalAddress>> ReadAt<StoredAddress> for StoredView<R> {
    fn len(&self) -> u64 {
        self.physical
            .len()
            .saturating_sub(self.physical.address_map().effective_base().get())
    }

    fn read_into(&self, address: StoredAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.physical
            .read_into(self.physical.address_map().to_physical(address)?, buf)
    }

    fn read_bytes(&self, address: StoredAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        let range = AddressRange::new(address, len.to_u64())?;
        if range.end().get() > self.len() {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: self.len(),
            });
        }
        self.physical
            .read_bytes(self.physical.address_map().to_physical(address)?, len)
    }

    fn read_metadata_bytes(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.physical
            .read_metadata_bytes(self.physical.address_map().to_physical(address)?, len)
    }

    fn read_metadata(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.physical
            .read_metadata(self.physical.address_map().to_physical(address)?, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.physical
            .metadata_origin()?
            .checked_add(self.physical.address_map().effective_base().get())
    }
}

#[cfg(test)]
mod tests;

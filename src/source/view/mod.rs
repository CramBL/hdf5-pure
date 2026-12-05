//! Borrowed source views with physical or stored address coordinates.

use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{AddressRange, MetadataBytes, PhysicalAddress, StoredAddress};

use crate::address::{AddressMap, ImageFormat};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::read_at::{MetadataSourceAdapter, RangeReader, ReadAt, ResidentReadAt};
use crate::width::FormatWidths;

mod bytes;
mod read;

pub(crate) use bytes::StoredBytes;
pub(crate) use read::{StoredMetadataAdapter, StoredRead};

/// A [`ReadAt`] reader addressed by physical positions and paired with an [`ImageFormat`].
///
/// Reads forward to the wrapped [`ReadAt`]. Metadata reads retain the reader's
/// ownership and physical ranges, including any [`ReadAt::metadata_origin`]. Call
/// [`stored`](Self::stored) to switch to stored-coordinate reads using the captured address map.
#[derive(Clone, Copy)]
pub(crate) struct PhysicalView<R: ReadAt> {
    inner: R,
    format: ImageFormat,
}

impl<R: ReadAt> PhysicalView<R> {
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

    /// Adapts the wrapped reader to [`MetadataSource`].
    ///
    /// [`MetadataSource`]: hdf5_pure_format::__private::MetadataSource
    pub(crate) const fn metadata(&self) -> MetadataSourceAdapter<'_, R> {
        MetadataSourceAdapter(&self.inner)
    }

    /// Returns the total readable byte length of the reader.
    pub(crate) fn len(&self) -> u64 {
        self.inner.len()
    }

    /// Reads `buf.len()` bytes at physical `address` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ReadAt::read_into`].
    pub(crate) fn read_into(
        &self,
        address: PhysicalAddress,
        buf: &mut [u8],
    ) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)
    }

    /// Reads `len` bytes at physical `address` into a new vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ReadAt::read_bytes`].
    pub(crate) fn read_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_bytes(address, len)
    }

    /// Reads `len` metadata bytes at physical `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ReadAt::read_metadata_bytes`].
    pub(crate) fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_bytes(address, len)
    }

    /// Reads `length` metadata bytes at physical `address` with a checked physical range.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ReadAt::read_metadata`].
    pub(crate) fn read_metadata(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address, length)
    }

    /// Returns the physical file position corresponding to address zero of the reader.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ReadAt::metadata_origin`].
    pub(crate) fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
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

impl<R: ReadAt> RangeReader for PhysicalView<R> {
    fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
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

    /// Associates a test image with the supplied effective address map.
    #[cfg(test)]
    pub(crate) const fn for_test(bytes: &'a [u8], addresses: AddressMap) -> Self {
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
pub(crate) struct StoredView<R: ReadAt> {
    physical: PhysicalView<R>,
}

#[expect(
    clippy::same_name_method,
    reason = "StoredRead delegates to these methods on StoredView"
)]
impl<R: ReadAt> StoredView<R> {
    /// Returns the readable byte length from the effective base to the end of the reader.
    pub(crate) fn len(&self) -> u64 {
        self.physical
            .len()
            .saturating_sub(self.physical.address_map().effective_base().get())
    }

    /// Reads `buf.len()` bytes at stored `address` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if converting `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalView::read_into`].
    pub(crate) fn read_into(
        &self,
        address: StoredAddress,
        buf: &mut [u8],
    ) -> Result<(), FormatError> {
        self.physical
            .read_into(self.physical.address_map().to_physical(address)?, buf)
    }

    /// Reads `len` bytes at stored `address` into a vector after checking the stored extent.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the stored end or converted address exceeds
    /// [`u64::MAX`], [`FormatError::UnexpectedSourceEof`] if the stored end exceeds
    /// [`len`](Self::len), and errors from [`PhysicalView::read_bytes`].
    pub(crate) fn read_bytes(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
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

    /// Reads `len` metadata bytes at stored `address` into a vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if converting `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalView::read_metadata_bytes`].
    pub(crate) fn read_metadata_bytes(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.physical
            .read_metadata_bytes(self.physical.address_map().to_physical(address)?, len)
    }

    /// Reads `len` metadata bytes at stored `address` with a checked physical range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if converting `address` exceeds [`u64::MAX`], and
    /// errors from [`PhysicalView::read_metadata`].
    pub(crate) fn read_metadata(
        &self,
        address: StoredAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.physical
            .read_metadata(self.physical.address_map().to_physical(address)?, len)
    }

    /// Returns the physical file position corresponding to stored address zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if adding the effective base to the reader's
    /// metadata origin exceeds [`u64::MAX`], and errors from [`PhysicalView::metadata_origin`].
    pub(crate) fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.physical
            .metadata_origin()?
            .checked_add(self.physical.address_map().effective_base().get())
    }
}

impl<R: ReadAt> RangeReader<AddressRange<StoredAddress>> for StoredView<R> {
    fn read_range(
        &self,
        range: AddressRange<StoredAddress>,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.read_metadata(range.start(), range.length().to_usize()?)
    }
}

#[cfg(test)]
mod tests;

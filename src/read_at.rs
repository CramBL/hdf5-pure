//! Portable random-access byte and metadata reads for HDF5 readers.
//!
//! [`ReadAt`] provides physical-coordinate reads independent of `std` and [`Source`].
//! [`ResidentReadAt`] extends it for copyable handles that can borrow resident image bytes.
//! [`RangeReader`] reads checked coordinate ranges into [`MetadataBytes`].

use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::MetadataBytesExt;
use hdf5_pure_core::__private::{FileRange, MetadataFrame};
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::MetadataSource;

use crate::address::{BaseAddress, BaseAddressExt};
use crate::convert;
use crate::convert::Narrow;
use crate::error::FormatError;
#[cfg(doc)]
use crate::source::{Source, StoredView};

/// Random-access byte and metadata reads in physical coordinates.
///
/// Read addresses are byte positions measured from the beginning of the image.
/// Implementations fill the complete requested buffer or return an error.
///
/// Metadata parsers call [`read_metadata`](Self::read_metadata), which may borrow resident bytes
/// or share an immutable allocation. Its default reads through
/// [`read_metadata_bytes`](Self::read_metadata_bytes) and wraps the vector with a checked physical
/// range offset from [`metadata_origin`](Self::metadata_origin).
pub(crate) trait ReadAt {
    /// Returns the number of readable bytes in the image.
    fn len(&self) -> u64;

    /// Reads `buf.len()` bytes starting at `address` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the request extends past
    /// [`len`](Self::len), [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`], and
    /// backend read errors.
    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError>;

    /// Reads `len` bytes starting at `address` into a new vector.
    ///
    /// Checks the end position against [`len`](Self::len) before allocating the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`],
    /// [`FormatError::UnexpectedSourceEof`] if the request extends past [`len`](Self::len), and
    /// errors from [`read_into`](Self::read_into).
    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        let range = FileRange::new(address, len.to_u64())?;
        let available = self.len();
        if range.end().get() > available {
            return Err(unexpected_eof(range, available));
        }
        let mut buffer = vec![0u8; len];
        self.read_into(address, &mut buffer)?;
        Ok(buffer)
    }

    /// Reads `len` metadata bytes starting at `address` into a vector.
    ///
    /// The default delegates to [`read_bytes`](Self::read_bytes). Caching backends override
    /// this method to serve metadata through their cache while leaving raw payload reads uncached.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`read_bytes`](Self::read_bytes), or backend metadata errors.
    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.read_bytes(address, len)
    }

    /// Returns the physical file position corresponding to address zero of this reader.
    ///
    /// The default is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if computing the physical origin exceeds
    /// [`u64::MAX`], or backend origin errors.
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Ok(PhysicalAddress::new(0))
    }

    /// Reads `len` metadata bytes starting at `address` with a checked physical range.
    ///
    /// Returns [`MetadataBytes`] at physical position
    /// [`metadata_origin`](Self::metadata_origin) `+ address`. The default reads through
    /// [`read_metadata_bytes`](Self::read_metadata_bytes) and wraps the returned vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the physical range exceeds [`u64::MAX`],
    /// [`FormatError::FileRegionLengthMismatch`] if
    /// [`read_metadata_bytes`](Self::read_metadata_bytes) returns a different byte count, and
    /// errors from [`metadata_origin`](Self::metadata_origin) or
    /// [`read_metadata_bytes`](Self::read_metadata_bytes).
    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let range = physical_metadata_range(self.metadata_origin()?, address, len)?;
        let bytes = self.read_metadata_bytes(address, len)?;
        MetadataBytes::owned(range, bytes)
    }

    /// Borrows the complete resident image when the reader is backed by a contiguous slice.
    ///
    /// The default returns `None`.
    fn resident_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// A copyable [`ReadAt`] handle that can borrow resident bytes for lifetime `'a`.
pub(crate) trait ResidentReadAt<'a>: ReadAt + Copy {
    /// Borrows the complete resident image for lifetime `'a`, if available.
    ///
    /// The default returns `None`.
    fn borrow_resident(self) -> Option<&'a [u8]> {
        None
    }
}

impl<R: ReadAt + ?Sized> ReadAt for &R {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        (**self).read_into(address, buf)
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_bytes(address, len)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        (**self).read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        (**self).metadata_origin()
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        (**self).read_metadata(address, len)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        (**self).resident_bytes()
    }
}

impl<'a, R: ReadAt + ?Sized> ResidentReadAt<'a> for &'a R {
    fn borrow_resident(self) -> Option<&'a [u8]> {
        (*self).resident_bytes()
    }
}

impl ReadAt for [u8] {
    fn len(&self) -> u64 {
        self.len().to_u64()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(address, buf.len().to_u64())?;
        buf.copy_from_slice(bytes_in(self, range)?);
        Ok(())
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(address, len.to_u64())?;
        MetadataBytes::borrowed(range, bytes_in(self, range)?)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl ReadAt for MetadataFrame<'_> {
    fn len(&self) -> u64 {
        self.bytes().len().to_u64()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        ReadAt::read_into(self.bytes(), address, buf)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Ok(self.origin())
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let physical = physical_metadata_range(self.origin(), address, len)?;
        let local = FileRange::new(address, len.to_u64())?;
        MetadataBytes::borrowed(physical, bytes_in(self.bytes(), local)?)
    }
}

/// Metadata reads with requests in the coordinate system of `R`.
///
/// Returned [`MetadataBytes`] retain their physical ranges. Implementations for byte slices,
/// [`Source`], and physical source views use [`FileRange`]. A [`StoredView`] requires a checked
/// stored-coordinate range.
pub(crate) trait RangeReader<R = FileRange> {
    /// Returns the bytes of `range`, borrowed from a byte slice or read through a [`ReadAt`] or
    /// [`Source`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the source ends inside `range`,
    /// [`FormatError::ValueTooLargeForPlatform`] if the range length exceeds [`usize::MAX`],
    /// [`FormatError::OffsetOverflow`] if resolving a stored start or physical range exceeds
    /// [`u64::MAX`], and errors from reading the source.
    fn read_range(&self, range: R) -> Result<MetadataBytes<'_>, FormatError>;
}

impl RangeReader for [u8] {
    fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
        MetadataBytes::borrowed(range, bytes_in(self, range)?)
    }
}

/// Adapts a [`ReadAt`] to the [`MetadataSource`] trait that format parsers take.
///
/// Interprets each `u64` offset as a [`PhysicalAddress`] and forwards reads to the wrapped
/// [`ReadAt`] reader.
pub(crate) struct MetadataSourceAdapter<'a, R: ReadAt + ?Sized>(pub(crate) &'a R);

impl<R: ReadAt + ?Sized> MetadataSource for MetadataSourceAdapter<'_, R> {
    type Bytes<'a>
        = MetadataBytes<'a>
    where
        Self: 'a;

    fn read_metadata(&self, offset: u64, length: usize) -> Result<Self::Bytes<'_>, FormatError> {
        self.0.read_metadata(PhysicalAddress::new(offset), length)
    }

    fn len(&self) -> u64 {
        self.0.len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.0.read_into(PhysicalAddress::new(offset), buffer)
    }

    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.0
            .read_metadata_bytes(PhysicalAddress::new(offset), length)
    }
}

/// Borrows a base-relative slice with its physical origin.
///
/// # Errors
///
/// Returns the errors of [`frame`] and [`MetadataFrame::new`].
pub(crate) fn framed_metadata(
    bytes: &[u8],
    base: BaseAddress,
) -> Result<MetadataFrame<'_>, FormatError> {
    MetadataFrame::new(PhysicalAddress::new(base.get()), frame(bytes, base)?)
}

/// Computes the physical [`FileRange`] for a metadata read at `address` relative to `origin`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `origin + address` or the range end exceeds
/// [`u64::MAX`].
pub(crate) fn physical_metadata_range(
    origin: PhysicalAddress,
    address: PhysicalAddress,
    length: usize,
) -> Result<FileRange, FormatError> {
    FileRange::new(origin.checked_add(address.get())?, length.to_u64())
}

/// Returns the bytes of `range` in `bytes`, a buffer whose first byte is at address 0.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`] if `range` extends past `bytes`.
pub(crate) fn bytes_in(bytes: &[u8], range: FileRange) -> Result<&[u8], FormatError> {
    if range.end().get() > bytes.len().to_u64() {
        return Err(unexpected_eof(range, bytes.len().to_u64()));
    }
    bytes
        .get(convert::slice_range(range.start().get(), range.length())?)
        .ok_or_else(|| unexpected_eof(range, bytes.len().to_u64()))
}

/// Reports a request past a source's extent with its original positions.
///
/// `range` and `extent` are measured from the same source origin.
pub(crate) fn unexpected_eof(range: FileRange, extent: u64) -> FormatError {
    FormatError::UnexpectedSourceEof {
        expected: range.end().get(),
        available: extent,
    }
}

/// Borrows the bytes after `base` so stored addresses index the slice directly.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`] if `base` exceeds the length of `bytes`.
fn frame(bytes: &[u8], base: BaseAddress) -> Result<&[u8], FormatError> {
    if base.is_zero() {
        return Ok(bytes);
    }
    if base.get() > bytes.len().to_u64() {
        return Err(FormatError::UnexpectedSourceEof {
            expected: base.get(),
            available: bytes.len().to_u64(),
        });
    }
    bytes
        .get(base.get().to_usize()?..)
        .ok_or(FormatError::UnexpectedSourceEof {
            expected: base.get(),
            available: bytes.len().to_u64(),
        })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use hdf5_pure_core::PhysicalAddress;

    use super::ReadAt;
    use crate::error::FormatError;

    struct MismatchedMetadataReader {
        bytes: Vec<u8>,
        origin: PhysicalAddress,
        short_by: usize,
    }

    impl ReadAt for MismatchedMetadataReader {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            self.bytes.as_slice().read_into(address, buf)
        }

        fn read_metadata_bytes(
            &self,
            address: PhysicalAddress,
            len: usize,
        ) -> Result<Vec<u8>, FormatError> {
            let mut bytes = self.read_bytes(address, len)?;
            bytes.truncate(len.saturating_sub(self.short_by));
            Ok(bytes)
        }

        fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
            Ok(self.origin)
        }
    }

    #[test]
    fn byte_slice_read_at_borrows_metadata_and_exposes_resident_bytes() {
        use hdf5_pure_core::__private::FileRange;
        use hdf5_pure_core::__private::MetadataBytesExt;

        let data = [10u8, 20, 30, 40, 50];
        let slice = data.as_slice();
        assert_eq!(ReadAt::len(slice), 5);
        assert_eq!(
            slice.resident_bytes().map(<[u8]>::as_ptr),
            Some(data.as_ptr())
        );

        let mut buffer = [0u8; 2];
        slice
            .read_into(PhysicalAddress::new(1), &mut buffer)
            .unwrap();
        assert_eq!(buffer, [20, 30]);

        let metadata = slice.read_metadata(PhysicalAddress::new(2), 3).unwrap();
        assert_eq!(metadata.as_ref(), &[30, 40, 50]);
        assert_eq!(
            metadata.range(),
            FileRange::new(PhysicalAddress::new(2), 3).unwrap()
        );
        assert_eq!(metadata.as_ptr(), data[2..].as_ptr());
        assert!(metadata.shared().is_none());

        assert_eq!(
            slice.read_bytes(PhysicalAddress::new(4), 2).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 6,
                available: 5,
            }
        );
        assert_eq!(
            slice
                .read_bytes(PhysicalAddress::new(u64::MAX), 1)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
    }

    #[test]
    fn metadata_frame_read_at_borrows_with_physical_origin() {
        use hdf5_pure_core::__private::MetadataBytesExt;
        use hdf5_pure_core::__private::{FileRange, MetadataFrame};

        let data = [1u8, 2, 3, 4, 5, 6];
        let frame = MetadataFrame::new(PhysicalAddress::new(16), &data[2..]).unwrap();
        assert_eq!(frame.len(), 4);
        assert_eq!(frame.metadata_origin().unwrap(), PhysicalAddress::new(16));
        assert_eq!(frame.resident_bytes(), None);

        let metadata = frame.read_metadata(PhysicalAddress::new(1), 2).unwrap();
        assert_eq!(metadata.as_ref(), &[4, 5]);
        assert_eq!(
            metadata.range(),
            FileRange::new(PhysicalAddress::new(17), 2).unwrap()
        );
        assert_eq!(metadata.as_ptr(), data[3..].as_ptr());

        assert_eq!(
            frame
                .read_metadata(PhysicalAddress::new(u64::MAX), 1)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: 16,
                length: u64::MAX,
            }
        );
    }

    #[test]
    fn default_read_at_metadata_returns_typed_region_errors() {
        use alloc::vec;

        use hdf5_pure_core::__private::FileRange;
        use hdf5_pure_core::__private::MetadataBytesExt;

        let matching = MismatchedMetadataReader {
            bytes: vec![5, 6, 7, 8],
            origin: PhysicalAddress::new(64),
            short_by: 0,
        };
        let metadata = matching.read_metadata(PhysicalAddress::new(1), 3).unwrap();
        assert_eq!(metadata.as_ref(), &[6, 7, 8]);
        assert_eq!(
            metadata.range(),
            FileRange::new(PhysicalAddress::new(65), 3).unwrap()
        );
        assert!(metadata.shared().is_some());

        let short = MismatchedMetadataReader {
            bytes: vec![5, 6, 7, 8],
            origin: PhysicalAddress::new(64),
            short_by: 1,
        };
        assert_eq!(
            short.read_metadata(PhysicalAddress::new(1), 3).unwrap_err(),
            FormatError::FileRegionLengthMismatch {
                range_length: 3,
                bytes_length: 2,
            }
        );

        let overflowing_origin = MismatchedMetadataReader {
            bytes: vec![5, 6, 7, 8],
            origin: PhysicalAddress::new(u64::MAX),
            short_by: 0,
        };
        assert_eq!(
            overflowing_origin
                .read_metadata(PhysicalAddress::new(1), 1)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
    }
}

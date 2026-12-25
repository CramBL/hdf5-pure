//! Random-access byte and metadata reader traits.

use alloc::vec::Vec;

use crate::address::{Address, PhysicalAddress};
use crate::address_range::{AddressRange, AddressRangeExt as _};
use crate::error::FormatError;
use crate::metadata_bytes::{MetadataBytes, MetadataBytesExt as _, MetadataFrame};
use crate::region::FileRange;

/// Random-access reads of raw bytes and metadata addressed by `A`.
///
/// Metadata reads return [`MetadataBytes`] with physical file ranges anchored at
/// [`metadata_origin`](Self::metadata_origin). Workspace crates import this trait from the hidden
/// `__private` module, outside the supported public API.
#[expect(
    clippy::len_without_is_empty,
    reason = "ReadAt::len returns the readable byte extent of an image or view, and readers do not \
              query emptiness separately"
)]
pub trait ReadAt<A: Address> {
    /// Returns the readable byte length in the coordinate system of `A`.
    fn len(&self) -> u64;

    /// Reads `buf.len()` bytes starting at `address` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the request extends past
    /// [`len`](Self::len), [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`], and
    /// backend read errors.
    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError>;

    /// Reads `len` bytes starting at `address` into a new vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`],
    /// [`FormatError::UnexpectedSourceEof`] if the request extends past [`len`](Self::len),
    /// [`FormatError::AllocationFailed`] if reserving the output buffer fails, and errors from
    /// [`read_into`](Self::read_into).
    fn read_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        let range = AddressRange::new(address, len as u64)?;
        range.require_within(self.len())?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(len)
            .map_err(|source| FormatError::AllocationFailed {
                values: len,
                source,
            })?;
        buffer.resize(len, 0);
        self.read_into(address, &mut buffer)?;
        Ok(buffer)
    }

    /// Reads `len` metadata bytes starting at `address` into a new vector.
    ///
    /// Defaults to [`read_bytes`](Self::read_bytes). Backends with a metadata cache override this
    /// method to serve metadata reads through the cache.
    ///
    /// # Errors
    ///
    /// Returns errors from [`read_bytes`](Self::read_bytes) or backend metadata reads.
    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.read_bytes(address, len)
    }

    /// Returns the physical file address corresponding to address zero of this reader.
    ///
    /// Defaults to physical address `0`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if computing the physical origin exceeds
    /// [`u64::MAX`], or backend origin errors.
    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Ok(PhysicalAddress::new(0))
    }

    /// Reads `len` metadata bytes starting at `address` with their physical file range.
    ///
    /// The default implementation reads through
    /// [`read_metadata_bytes`](Self::read_metadata_bytes) and computes the physical range from
    /// [`metadata_origin`](Self::metadata_origin). Resident backends override this method to
    /// borrow bytes without copying.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the physical range exceeds [`u64::MAX`],
    /// [`FormatError::FileRegionLengthMismatch`] if
    /// [`read_metadata_bytes`](Self::read_metadata_bytes) returns a different byte count, and
    /// errors from [`metadata_origin`](Self::metadata_origin) or
    /// [`read_metadata_bytes`](Self::read_metadata_bytes).
    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(
            self.metadata_origin()?.checked_add(address.get())?,
            len as u64,
        )?;
        let bytes = self.read_metadata_bytes(address, len)?;
        MetadataBytes::owned(range, bytes)
    }

    /// Returns the complete backing byte slice when the image is resident in memory.
    ///
    /// Defaults to [`None`].
    fn resident_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// A copyable [`ReadAt`] reader that can borrow its resident backing slice for lifetime `'a`.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait ResidentReadAt<'a>: ReadAt<PhysicalAddress> + Copy {
    /// Returns the complete resident backing slice for lifetime `'a`, or [`None`] if the reader is
    /// not backed by a single in-memory slice.
    fn borrow_resident(self) -> Option<&'a [u8]> {
        None
    }
}

impl<A: Address, R: ReadAt<A> + ?Sized> ReadAt<A> for &R {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        (**self).read_into(address, buf)
    }

    fn read_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_bytes(address, len)
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        (**self).metadata_origin()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        (**self).read_metadata(address, len)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        (**self).resident_bytes()
    }
}

impl<'a, R: ReadAt<PhysicalAddress> + ?Sized> ResidentReadAt<'a> for &'a R {
    fn borrow_resident(self) -> Option<&'a [u8]> {
        (*self).resident_bytes()
    }
}

impl ReadAt<PhysicalAddress> for [u8] {
    fn len(&self) -> u64 {
        self.len() as u64
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(address, buf.len() as u64)?;
        buf.copy_from_slice(range.slice(self)?);
        Ok(())
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        let slice = FileRange::new(address, len as u64)?.slice(self)?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(slice.len())
            .map_err(|source| FormatError::AllocationFailed {
                values: slice.len(),
                source,
            })?;
        buffer.extend_from_slice(slice);
        Ok(buffer)
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(address, len as u64)?;
        MetadataBytes::borrowed(range, range.slice(self)?)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl ReadAt<PhysicalAddress> for MetadataFrame<'_> {
    fn len(&self) -> u64 {
        self.bytes().len() as u64
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        ReadAt::read_into(self.bytes(), address, buf)
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        ReadAt::read_bytes(self.bytes(), address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Ok(self.origin())
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let physical = FileRange::new(self.origin().checked_add(address.get())?, len as u64)?;
        let local = FileRange::new(address, len as u64)?;
        MetadataBytes::borrowed(physical, local.slice(self.bytes())?)
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{ReadAt, ResidentReadAt as _};
    use crate::address::PhysicalAddress;
    use crate::error::FormatError;
    use crate::metadata_bytes::{MetadataBytesExt as _, MetadataFrame};
    use crate::region::FileRange;

    struct MismatchedMetadataReader {
        bytes: Vec<u8>,
        origin: PhysicalAddress,
        short_by: usize,
    }

    impl ReadAt<PhysicalAddress> for MismatchedMetadataReader {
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
        let data = [10u8, 20, 30, 40, 50];
        let slice = data.as_slice();
        assert_eq!(ReadAt::len(slice), 5);
        assert_eq!(
            slice.resident_bytes().map(<[u8]>::as_ptr),
            Some(data.as_ptr())
        );
        assert_eq!(
            slice.borrow_resident().map(<[u8]>::as_ptr),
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
    fn slice_and_frame_read_bytes_return_exact_bytes_and_typed_errors() {
        let data = [10u8, 20, 30, 40, 50, 60];
        let slice = &data[1..5];
        let frame = MetadataFrame::new(PhysicalAddress::new(16), slice).unwrap();

        assert_eq!(
            slice.read_bytes(PhysicalAddress::new(1), 2).unwrap(),
            vec![30, 40]
        );
        assert_eq!(
            slice.read_bytes(PhysicalAddress::new(4), 0).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            slice.read_bytes(PhysicalAddress::new(3), 2).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 5,
                available: 4,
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

        assert_eq!(
            frame.read_bytes(PhysicalAddress::new(1), 2).unwrap(),
            vec![30, 40]
        );
        assert_eq!(
            frame.read_bytes(PhysicalAddress::new(4), 0).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            frame.read_bytes(PhysicalAddress::new(3), 2).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 5,
                available: 4,
            }
        );
        assert_eq!(
            frame
                .read_bytes(PhysicalAddress::new(u64::MAX), 1)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
    }

    #[test]
    fn default_read_at_metadata_returns_typed_region_errors() {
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

    #[test]
    fn default_read_bytes_reports_allocation_failure_for_unreservable_length() {
        struct UnboundedLengthReader;

        impl ReadAt<PhysicalAddress> for UnboundedLengthReader {
            fn len(&self) -> u64 {
                u64::MAX
            }

            fn read_into(
                &self,
                _address: PhysicalAddress,
                _buf: &mut [u8],
            ) -> Result<(), FormatError> {
                Err(FormatError::Internal(String::from(
                    "read_into called after unreservable length",
                )))
            }
        }

        let err = UnboundedLengthReader
            .read_bytes(PhysicalAddress::new(0), usize::MAX)
            .unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
    }
}

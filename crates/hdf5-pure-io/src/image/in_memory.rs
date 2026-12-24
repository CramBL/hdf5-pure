//! In-memory [`StorageBackend`] and [`Source`] backed by a [`Vec<u8>`].

use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, FileRange, MetadataBytesExt};
use hdf5_pure_core::{FormatError, MetadataBytes, PhysicalAddress, Source};

use crate::source;

use super::storage::StorageBackend;

/// An in-memory [`StorageBackend`] and [`Source`] backed by a [`Vec<u8>`].
///
/// [`StorageBackend::write_all_at`] reserves capacity fallibly and zero-fills any gap when
/// extending the buffer for a nonempty slice, and leaves the buffer unchanged for an empty slice.
/// [`StorageBackend::set_len`] truncates or zero-extends the buffer. [`StorageBackend::sync_data`]
/// and [`StorageBackend::sync_all`] are no-ops. [`Source::read_metadata`] borrows directly from
/// the buffer without copying.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct InMemoryBackend {
    bytes: Vec<u8>,
}

impl InMemoryBackend {
    /// Creates an empty in-memory backend.
    pub const fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    /// Wraps `bytes` in an in-memory backend.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// Returns the stored bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the backend and returns the underlying [`Vec<u8>`].
    pub fn into_vec(self) -> Vec<u8> {
        self.bytes
    }
}

impl StorageBackend for InMemoryBackend {
    type Error = FormatError;

    fn len(&self) -> Result<u64, FormatError> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(PhysicalAddress::new(offset), buf.len() as u64)?;
        buf.copy_from_slice(range.slice(&self.bytes)?);
        Ok(())
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), FormatError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let range = FileRange::new(PhysicalAddress::new(offset), bytes.len() as u64)?;
        let start = ByteLength::new(range.start().get()).to_usize()?;
        let end = ByteLength::new(range.end().get()).to_usize()?;
        if end > self.bytes.len() {
            let additional = end - self.bytes.len();
            self.bytes
                .try_reserve(additional)
                .map_err(|source| FormatError::AllocationFailed {
                    values: additional,
                    source,
                })?;
            self.bytes.resize(end, 0);
        }
        self.bytes[start..end].copy_from_slice(bytes);
        Ok(())
    }

    fn set_len(&mut self, len: u64) -> Result<(), FormatError> {
        let new_len = ByteLength::new(len).to_usize()?;
        if new_len > self.bytes.len() {
            let additional = new_len - self.bytes.len();
            self.bytes
                .try_reserve(additional)
                .map_err(|source| FormatError::AllocationFailed {
                    values: additional,
                    source,
                })?;
        }
        self.bytes.resize(new_len, 0);
        Ok(())
    }

    fn sync_data(&mut self) -> Result<(), FormatError> {
        Ok(())
    }

    fn sync_all(&mut self) -> Result<(), FormatError> {
        Ok(())
    }
}

impl Source for InMemoryBackend {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        StorageBackend::read_exact_at(self, offset, buf)
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = source::metadata_range(0, offset, len)?;
        MetadataBytes::borrowed(range, range.slice(&self.bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::{FormatError, MetadataCacheConfig, PhysicalAddress, Source};
    use rstest::rstest;

    use super::InMemoryBackend;
    use crate::image::{BufferedStorage, FileImage, StorageBackend, WriteBuffering};

    #[test]
    fn in_memory_backend_constructors_and_conversions_preserve_bytes() {
        let empty = InMemoryBackend::new();
        assert_eq!(empty.as_slice(), b"");
        assert_eq!(empty, InMemoryBackend::default());
        assert_eq!(empty.into_vec(), b"");

        let backend = InMemoryBackend::from_vec(b"abcdef".to_vec());
        assert_eq!(backend.as_slice(), b"abcdef");
        assert_eq!(backend.into_vec(), b"abcdef");
    }

    #[test]
    fn in_memory_backend_storage_reads_writes_extends_resizes_and_syncs() {
        let mut backend = InMemoryBackend::from_vec(b"abcdef".to_vec());
        assert_eq!(StorageBackend::len(&backend).unwrap(), 6);

        let mut buf = [0u8; 3];
        StorageBackend::read_exact_at(&backend, 2, &mut buf).unwrap();
        assert_eq!(&buf, b"cde");
        StorageBackend::read_exact_at(&backend, 6, &mut []).unwrap();

        backend.write_all_at(1, b"ZZ").unwrap();
        assert_eq!(backend.as_slice(), b"aZZdef");

        backend.write_all_at(10, b"").unwrap();
        assert_eq!(StorageBackend::len(&backend).unwrap(), 6);
        assert_eq!(backend.as_slice(), b"aZZdef");

        backend.write_all_at(8, b"gh").unwrap();
        assert_eq!(StorageBackend::len(&backend).unwrap(), 10);
        assert_eq!(backend.as_slice(), b"aZZdef\0\0gh");

        backend.set_len(5).unwrap();
        assert_eq!(StorageBackend::len(&backend).unwrap(), 5);
        assert_eq!(backend.as_slice(), b"aZZde");

        backend.set_len(7).unwrap();
        assert_eq!(StorageBackend::len(&backend).unwrap(), 7);
        assert_eq!(backend.as_slice(), b"aZZde\0\0");

        backend.sync_data().unwrap();
        backend.sync_all().unwrap();
    }

    #[rstest]
    #[case::past_end(4, 3, FormatError::UnexpectedSourceEof { expected: 7, available: 6 })]
    #[case::empty_past_end(7, 0, FormatError::UnexpectedSourceEof { expected: 7, available: 6 })]
    #[case::overflow(u64::MAX, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
    fn in_memory_backend_source_and_storage_reject_invalid_read_ranges(
        #[case] offset: u64,
        #[case] len: usize,
        #[case] expected: FormatError,
    ) {
        let backend = InMemoryBackend::from_vec(b"abcdef".to_vec());
        let mut buf = vec![0u8; len];
        assert_eq!(
            StorageBackend::read_exact_at(&backend, offset, &mut buf).unwrap_err(),
            expected
        );
        assert_eq!(backend.read_at(offset, &mut buf).unwrap_err(), expected);
        assert_eq!(backend.read_metadata(offset, len).unwrap_err(), expected);
    }

    #[test]
    fn in_memory_backend_rejects_unrepresentable_writes_and_resizes() {
        let mut backend = InMemoryBackend::from_vec(b"abcd".to_vec());
        assert_eq!(
            backend.write_all_at(u64::MAX, b"z").unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );

        let write_alloc = backend
            .write_all_at(usize::MAX as u64 - 1, b"z")
            .unwrap_err();
        let FormatError::AllocationFailed { values, .. } = write_alloc else {
            panic!("expected AllocationFailed, got {write_alloc:?}");
        };
        assert_eq!(values, usize::MAX - 4);

        let resize_alloc = backend.set_len(usize::MAX as u64).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = resize_alloc else {
            panic!("expected AllocationFailed, got {resize_alloc:?}");
        };
        assert_eq!(values, usize::MAX - 4);

        if let Some(above_usize) = (usize::MAX as u64).checked_add(1) {
            assert_eq!(
                backend.set_len(above_usize).unwrap_err(),
                FormatError::ValueTooLargeForPlatform {
                    value: above_usize,
                    target: "the address space",
                }
            );
            assert_eq!(
                backend.write_all_at(above_usize, b"z").unwrap_err(),
                FormatError::ValueTooLargeForPlatform {
                    value: above_usize,
                    target: "the address space",
                }
            );
        }

        assert_eq!(backend.as_slice(), b"abcd");
    }

    #[test]
    fn in_memory_backend_source_reads_and_borrows_metadata_within_bounds() {
        let backend = InMemoryBackend::from_vec(b"01234567".to_vec());
        assert_eq!(Source::len(&backend), 8);
        assert_eq!(Source::read_exact_at(&backend, 2, 4).unwrap(), b"2345");

        let metadata = backend.read_metadata(3, 4).unwrap();
        assert_eq!(metadata.offset(), 3);
        assert_eq!(metadata.as_ref(), b"3456");
        assert_eq!(metadata.as_ptr(), backend.as_slice()[3..].as_ptr());
    }

    #[test]
    fn buffered_storage_over_in_memory_backend_supports_buffered_edits_and_truncation() {
        let mut storage = BufferedStorage::new(
            InMemoryBackend::from_vec(b"abcdefgh".to_vec()),
            8,
            MetadataCacheConfig::new(4096),
        );
        storage
            .set_write_buffering(WriteBuffering::Operation {
                page_size: 16,
                max_bytes: 128,
            })
            .unwrap();

        storage.write_at(1, b"ZZ").unwrap();
        assert_eq!(storage.append(b"ijkl").unwrap(), 8);
        assert_eq!(storage.len(), 12);
        assert_eq!(storage.read_exact_at(0, 12).unwrap(), b"aZZdefghijkl");
        assert_eq!(storage.read_metadata(0, 6).unwrap().as_ref(), b"aZZdef");
        assert_eq!(storage.disk_bytes().unwrap(), b"abcdefgh");

        storage
            .fill_zeros(FileRange::new(PhysicalAddress::new(4), 2).unwrap())
            .unwrap();
        storage
            .fill_zeros(FileRange::new(PhysicalAddress::new(12), 4).unwrap())
            .unwrap();
        storage.ordering_barrier().unwrap();
        assert_eq!(storage.disk_bytes().unwrap(), b"aZZd\0\0ghijkl\0\0\0\0");

        storage.truncate(6).unwrap();
        assert_eq!(storage.len(), 6);
        assert_eq!(storage.disk_bytes().unwrap(), b"aZZd\0\0");
        storage.sync_data().unwrap();
        storage.sync_all().unwrap();
    }
}

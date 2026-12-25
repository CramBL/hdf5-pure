//! Public [`ReadSeekSource`] wrapper forwarding to `hdf5-pure-io`.

use alloc::vec::Vec;
use core::fmt;
use std::io::{Read, Seek};

use hdf5_pure_core::{FormatError, MetadataBytes, MetadataCacheStats, Source};
use hdf5_pure_io::__private::ReadSeekSource as IoReadSeekSource;

/// A [`Source`] that seeks before each read from a [`std::io::Read`] and [`std::io::Seek`] backend.
///
/// [`Source::read_at`] reads directly into the caller's buffer. Access to the backend is serialized
/// with a [`std::sync::Mutex`].
pub struct ReadSeekSource<R> {
    inner: IoReadSeekSource<R>,
}

impl<R: Read + Seek> ReadSeekSource<R> {
    /// Wraps a backend, measuring its length by seeking to the end.
    ///
    /// Leaves the cursor at the end. Each read seeks to its requested offset.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if seeking to the end fails.
    pub fn new(reader: R) -> Result<Self, FormatError> {
        Ok(Self {
            inner: IoReadSeekSource::new(reader)?,
        })
    }
}

impl<R: Read + Seek> Source for ReadSeekSource<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

impl<R> fmt::Debug for ReadSeekSource<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.inner, f)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use std::io::Cursor;

    use hdf5_pure_core::{FormatError, Source as _};

    use super::ReadSeekSource;

    #[test]
    fn read_seek_source_forwards_source_methods_and_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ReadSeekSource<Cursor<Vec<u8>>>>();

        let source = ReadSeekSource::new(Cursor::new(vec![10u8, 20, 30, 40])).unwrap();
        assert_eq!(source.len(), 4);

        let mut buf = [0u8; 2];
        source.read_at(1, &mut buf).unwrap();
        assert_eq!(buf, [20, 30]);
        assert_eq!(source.read_exact_at(2, 2).unwrap(), vec![30, 40]);
        assert_eq!(source.read_metadata_at(0, 2).unwrap(), vec![10, 20]);
        assert_eq!(source.metadata_origin().unwrap(), 0);
        assert_eq!(source.read_metadata(1, 2).unwrap().as_ref(), &[20, 30]);
        assert_eq!(source.metadata_cache_stats(), None);
        source.reset_metadata_cache_stats();

        let mut past_end = [0u8; 3];
        assert_eq!(
            source.read_at(2, &mut past_end).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 5,
                available: 4,
            }
        );
    }
}

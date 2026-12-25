//! An in-memory [`Source`] backed by an owned or borrowed byte buffer.

use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _};
use hdf5_pure_core::{FormatError, MetadataBytes, PhysicalAddress, Source};

/// A [`Source`] over an owned or borrowed byte buffer.
///
/// [`Source::read_metadata`] borrows directly from the buffer without copying. This backend is
/// available without the `std` feature.
#[derive(Clone, Copy, Debug)]
pub struct BytesSource<T>(pub T);

impl<T: AsRef<[u8]>> BytesSource<T> {
    /// Wraps an in-memory byte buffer.
    pub fn new(bytes: T) -> Self {
        Self(bytes)
    }
}

impl<T: AsRef<[u8]>> Source for BytesSource<T> {
    fn len(&self) -> u64 {
        self.0.as_ref().len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(PhysicalAddress::new(offset), buf.len() as u64)?;
        buf.copy_from_slice(range.slice(self.0.as_ref())?);
        Ok(())
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = super::metadata_range(0, offset, len)?;
        MetadataBytes::borrowed(range, range.slice(self.0.as_ref())?)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::{FormatError, PhysicalAddress, Source};
    use rstest::rstest;

    use super::BytesSource;

    #[test]
    fn bytes_source_reads_and_reports_len() {
        let data = (0u8..=255).collect::<Vec<u8>>();
        let src = BytesSource::new(data);
        assert_eq!(src.len(), 256);

        let mut buf = [0u8; 4];
        src.read_at(10, &mut buf).unwrap();
        assert_eq!(buf, [10, 11, 12, 13]);

        let owned = src.read_exact_at(250, 6).unwrap();
        assert_eq!(owned, vec![250, 251, 252, 253, 254, 255]);
    }

    #[test]
    fn bytes_source_short_read_is_eof() {
        let src = BytesSource::new(vec![1u8, 2, 3]);
        let mut buf = [0u8; 4];
        let err = src.read_at(0, &mut buf).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedSourceEof {
                expected: 4,
                available: 3
            }
        );
        let mut ok = [0u8; 3];
        src.read_at(0, &mut ok).unwrap();
        assert_eq!(ok, [1, 2, 3]);
    }

    #[test]
    fn bytes_source_reads_at_end_require_an_empty_buffer() {
        let src = BytesSource::new(vec![0u8; 8]);
        let mut buf = [0u8; 1];
        assert_eq!(
            src.read_at(8, &mut buf).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8
            }
        );
        src.read_at(8, &mut []).unwrap();
    }

    #[test]
    fn read_exact_at_rejects_oversized_len_without_allocating() {
        let src = BytesSource::new(vec![1u8, 2, 3, 4]);
        assert_eq!(
            src.read_exact_at(0, usize::MAX).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: usize::MAX as u64,
                available: 4
            }
        );
        assert_eq!(src.read_exact_at(1, 3).unwrap(), vec![2, 3, 4]);
    }

    #[rstest]
    #[case::small(4, 2, FormatError::UnexpectedSourceEof { expected: 6, available: 5 })]
    #[case::large(0x1_0000_00f0, 64, FormatError::UnexpectedSourceEof { expected: 4_294_967_600, available: 5 })]
    #[case::overflow(u64::MAX, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
    fn buffered_source_bounds_preserve_the_requested_position(
        #[case] offset: u64,
        #[case] length: usize,
        #[case] expected: FormatError,
    ) {
        let bytes = [0u8; 5];
        assert_eq!(
            BytesSource::new(bytes)
                .read_at(offset, &mut vec![0; length])
                .unwrap_err(),
            expected
        );
        let error = FileRange::new(PhysicalAddress::new(offset), length as u64)
            .and_then(|range| range.slice(&bytes));
        assert_eq!(error.unwrap_err(), expected);
    }

    #[test]
    fn source_references_forward_payload_reads() {
        let src = BytesSource::new(vec![9u8, 8, 7]);
        let r: &dyn Source = &src;
        let mut buf = [0u8; 2];
        r.read_at(1, &mut buf).unwrap();
        assert_eq!(buf, [8, 7]);
    }
}

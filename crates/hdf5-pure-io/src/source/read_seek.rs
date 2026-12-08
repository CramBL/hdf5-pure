//! A [`Source`] backed by a [`std::io::Read`] and [`std::io::Seek`] reader.

use alloc::format;
use alloc::string::String;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Mutex, PoisonError};

use hdf5_pure_core::{FormatError, Source};

/// A [`Source`] that seeks before each read from a [`std::io::Read`] and [`std::io::Seek`] backend.
///
/// [`Source::read_at`] reads directly into the caller's buffer. Access to the backend is serialized
/// with a [`std::sync::Mutex`].
pub struct ReadSeekSource<R> {
    inner: Mutex<R>,
    len: u64,
}

impl<R: Read + Seek> ReadSeekSource<R> {
    /// Wraps a backend, measuring its length by seeking to the end.
    ///
    /// Leaves the cursor at the end. Each read seeks to its requested offset.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if seeking to the end fails.
    pub fn new(mut reader: R) -> Result<Self, FormatError> {
        let len = reader
            .seek(SeekFrom::End(0))
            .map_err(|e| FormatError::Source(format_io(&e)))?;
        Ok(Self {
            inner: Mutex::new(reader),
            len,
        })
    }
}

impl<R: Read + Seek> Source for ReadSeekSource<R> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: buf.len() as u64,
            })?;
        if end > self.len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: end,
                available: self.len,
            });
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .seek(SeekFrom::Start(offset))
            .map_err(|e| FormatError::Source(format_io(&e)))?;
        guard
            .read_exact(buf)
            .map_err(|e| FormatError::Source(format_io(&e)))?;
        Ok(())
    }
}

fn format_io(error: &io::Error) -> String {
    format!("{error}")
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use std::io::{self, Cursor, Read, Seek, SeekFrom};

    use hdf5_pure_core::{FormatError, Source};
    use rstest::rstest;

    use super::ReadSeekSource;
    use crate::source::BytesSource;

    #[rstest]
    #[case::past_extent(0x1_0000_00f0, 64, FormatError::UnexpectedSourceEof { expected: 4_294_967_600, available: 4_294_967_552 })]
    #[case::overflow(u64::MAX, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
    fn seek_source_preflight_preserves_positions_without_backend_access(
        #[case] offset: u64,
        #[case] len: usize,
        #[case] expected: FormatError,
    ) {
        let source = ReadSeekSource::new(ReadSeekRecordingBackend {
            reads: 0,
            seeks: Vec::new(),
        })
        .unwrap();
        assert_eq!(source.len(), 4_294_967_552);
        assert_eq!(
            source.read_at(offset, &mut vec![0; len]).unwrap_err(),
            expected
        );
        let backing = source.inner.lock().unwrap();
        assert_eq!(backing.reads, 0);
        assert_eq!(backing.seeks, vec![SeekFrom::End(0)]);
    }

    struct ReadSeekRecordingBackend {
        reads: u32,
        seeks: Vec<SeekFrom>,
    }

    impl Read for ReadSeekRecordingBackend {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            self.reads += 1;
            Err(io::Error::other("unexpected backend read"))
        }
    }

    impl Seek for ReadSeekRecordingBackend {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.seeks.push(position);
            Ok(4_294_967_552)
        }
    }

    #[test]
    fn read_seek_source_matches_in_memory() {
        let data = (0u8..200).collect::<Vec<u8>>();
        let mem = BytesSource::new(data.clone());
        let seek = ReadSeekSource::new(Cursor::new(data)).unwrap();
        assert_eq!(seek.len(), mem.len());

        for &(off, len) in &[(0u64, 1usize), (5, 10), (199, 1), (100, 50)] {
            let a = mem.read_exact_at(off, len).unwrap();
            let b = seek.read_exact_at(off, len).unwrap();
            assert_eq!(a, b, "mismatch at offset {off} len {len}");
        }
    }

    #[test]
    fn read_seek_source_past_end_is_error() {
        let seek = ReadSeekSource::new(Cursor::new(vec![1u8, 2, 3, 4])).unwrap();
        let mut buf = [0u8; 3];
        assert_eq!(
            seek.read_at(2, &mut buf).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 5,
                available: 4
            }
        );
    }
}

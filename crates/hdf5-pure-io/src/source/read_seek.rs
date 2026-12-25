//! A [`Source`] backed by a [`std::io::Read`] and [`std::io::Seek`] reader.

use alloc::format;
use alloc::string::String;
use core::fmt;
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
    pub fn new(reader: R) -> Result<Self, FormatError> {
        Self::from_io(reader).map_err(|e| FormatError::Source(format_io(&e)))
    }

    /// Wraps `reader` as a [`ReadSeekSource`], measuring its length by seeking to the end.
    ///
    /// Leaves the cursor at the end. Each read seeks to its requested offset.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if seeking to the end fails.
    pub fn from_io(mut reader: R) -> io::Result<Self> {
        let len = reader.seek(SeekFrom::End(0))?;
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

impl<R> fmt::Debug for ReadSeekSource<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadSeekSource")
            .field("len", &self.len)
            .finish_non_exhaustive()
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

    use hdf5_pure_core::{FormatError, Source as _};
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

    #[test]
    fn from_io_preserves_seek_error_and_new_formats_source_error() {
        let Err(os_err) = ReadSeekSource::from_io(FailingSeekBackend::raw_os(29)) else {
            panic!("expected from_io to reject unseekable backend");
        };
        assert_eq!(os_err.raw_os_error(), Some(29));

        let Err(kind_err) = ReadSeekSource::from_io(FailingSeekBackend::unsupported()) else {
            panic!("expected from_io to reject unsupported seek backend");
        };
        assert_eq!(kind_err.kind(), io::ErrorKind::Unsupported);
        assert_eq!(kind_err.to_string(), "stream is not seekable");

        let Err(format_err) = ReadSeekSource::new(FailingSeekBackend::unsupported()) else {
            panic!("expected new to reject unsupported seek backend");
        };
        assert_eq!(
            format_err,
            FormatError::Source(String::from("stream is not seekable"))
        );
    }

    struct FailingSeekBackend {
        error: Option<io::Error>,
    }

    impl FailingSeekBackend {
        fn raw_os(code: i32) -> Self {
            Self {
                error: Some(io::Error::from_raw_os_error(code)),
            }
        }

        fn unsupported() -> Self {
            Self {
                error: Some(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "stream is not seekable",
                )),
            }
        }
    }

    impl Read for FailingSeekBackend {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("unexpected backend read"))
        }
    }

    impl Seek for FailingSeekBackend {
        fn seek(&mut self, _position: SeekFrom) -> io::Result<u64> {
            Err(self
                .error
                .take()
                .unwrap_or_else(|| io::Error::other("missing injected seek error")))
        }
    }
}

//! Sequential byte sinks for file assembly: the [`ByteSink`] trait and its implementations.
//!
//! [`Vec<u8>`] implements a buffered sink with [`Infallible`] writes and padding, and
//! [`WriteSink`] adapts any [`Write`] writer when the `std` feature is enabled.

use alloc::vec::Vec;
use core::convert::Infallible;
#[cfg(feature = "std")]
use std::io::Write;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;

/// Sequential output for buffered and streaming file assembly.
///
/// Writes and padding return the sink's associated error. Capacity reservation returns a
/// [`FormatError`] independently of the output error type. The buffered [`Vec<u8>`] implementation
/// uses [`Infallible`] for writes and padding.
pub(crate) trait ByteSink {
    /// The error from writing bytes or padding.
    type Error;
    /// Appends `bytes` to the output.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if writing the bytes fails.
    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
    /// Appends `n` zero bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if writing the padding fails.
    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error>;
    /// Returns the current physical position within the output image.
    fn position(&self) -> PhysicalAddress;

    /// Returns the byte distance from the current position to `end`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `end` precedes the current position.
    fn remaining_to(&self, end: PhysicalAddress) -> Result<ByteLength, FormatError> {
        end.checked_distance_from(self.position())
            .map(ByteLength::new)
            .ok_or_else(|| {
                FormatError::Internal("output padding ends before the sink position".into())
            })
    }
    /// Reserves capacity for additional output bytes when supported by the sink.
    ///
    /// Buffered sinks narrow the count when reserving memory. Streaming sinks may ignore it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if a buffered sink cannot represent the
    /// capacity as [`usize`].
    ///
    /// # Panics
    ///
    /// A buffered sink may panic if its capacity would exceed [`isize::MAX`].
    fn reserve(&mut self, _additional: ByteLength) -> Result<(), FormatError> {
        Ok(())
    }
}

impl ByteSink for Vec<u8> {
    type Error = Infallible;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.extend_from_slice(bytes);
        Ok(())
    }
    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
        self.resize(self.len() + n, 0u8);
        Ok(())
    }
    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.len() as u64)
    }
    fn reserve(&mut self, additional: ByteLength) -> Result<(), FormatError> {
        Vec::reserve(self, additional.to_usize()?);
        Ok(())
    }
}

/// A [`ByteSink`] backed by a [`Write`] writer.
///
/// Tracks the physical output position across writes, forwards bytes through [`Write::write_all`],
/// and writes zero padding in 4 KiB blocks without flushing the wrapped writer. [`ByteSink::put`]
/// and [`ByteSink::put_zeros`] return the underlying [`std::io::Error`] on failure.
#[cfg(feature = "std")]
pub(crate) struct WriteSink<W: Write> {
    inner: W,
    written: u64,
}

#[cfg(feature = "std")]
impl<W: Write> WriteSink<W> {
    /// Wraps `inner` as a [`ByteSink`] starting at position zero.
    pub(crate) fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }

    /// Consumes the sink and returns the wrapped writer.
    pub(crate) fn into_inner(self) -> W {
        self.inner
    }
}

#[cfg(feature = "std")]
impl<W: Write> ByteSink for WriteSink<W> {
    type Error = std::io::Error;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.inner.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
        // Emit padding in bounded blocks to avoid allocating a buffer sized to a
        // large userblock.
        const ZEROS: [u8; 4096] = [0u8; 4096];
        let mut remaining = n;
        while remaining > 0 {
            let take = remaining.min(ZEROS.len());
            self.put(&ZEROS[..take])?;
            remaining -= take;
        }
        Ok(())
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.written)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "std")]
    use alloc::vec;
    use alloc::vec::Vec;
    #[cfg(feature = "std")]
    use std::io::{self, Write};

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::PhysicalAddress;

    use super::ByteSink;
    #[cfg(feature = "std")]
    use super::WriteSink;

    #[test]
    fn vec_sink_appends_bytes_zeros_and_tracks_position() {
        let mut sink = Vec::new();
        assert_eq!(sink.position(), PhysicalAddress::new(0));

        sink.put(b"abc").unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(3));

        sink.put_zeros(0).unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(3));

        sink.put_zeros(4).unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(7));

        sink.put(b"xy").unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(9));
        assert_eq!(sink, b"abc\0\0\0\0xy");
    }

    #[test]
    fn vec_sink_remaining_to_returns_distance_and_rejects_earlier_end() {
        let mut sink = Vec::new();
        sink.put(b"abcd").unwrap();

        assert_eq!(
            sink.remaining_to(PhysicalAddress::new(4)).unwrap(),
            ByteLength::new(0)
        );
        assert_eq!(
            sink.remaining_to(PhysicalAddress::new(10)).unwrap(),
            ByteLength::new(6)
        );

        let err = sink.remaining_to(PhysicalAddress::new(3)).unwrap_err();
        assert_eq!(
            err,
            FormatError::Internal("output padding ends before the sink position".into())
        );
    }

    #[test]
    fn vec_sink_reserve_grows_capacity_without_changing_position() {
        let mut sink = Vec::new();
        sink.put(b"hi").unwrap();
        ByteSink::reserve(&mut sink, ByteLength::new(1_024)).unwrap();

        assert!(sink.capacity() >= 1_026);
        assert_eq!(sink.position(), PhysicalAddress::new(2));
        assert_eq!(sink, b"hi");
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_sink_writes_through_short_writes_without_flushing() {
        let mut sink = WriteSink::new(ShortWriter {
            bytes: Vec::new(),
            max_write: 3,
            flushes: 0,
        });
        assert_eq!(sink.position(), PhysicalAddress::new(0));

        sink.put(b"abcdefghij").unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(10));

        let inner = sink.into_inner();
        assert_eq!(inner.bytes, b"abcdefghij");
        assert_eq!(inner.flushes, 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_sink_put_zeros_emits_bounded_blocks_and_tracks_position() {
        let mut sink = WriteSink::new(BoundedZeroRecorder {
            bytes: Vec::new(),
            largest_write: 0,
        });

        sink.put_zeros(0).unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(0));

        let total = 4_096 * 2 + 13;
        sink.put_zeros(total).unwrap();
        assert_eq!(sink.position(), PhysicalAddress::new(total as u64));

        let inner = sink.into_inner();
        assert_eq!(inner.bytes, vec![0u8; total]);
        assert_eq!(inner.largest_write, 4_096);
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_sink_reserve_preserves_position_and_remaining_to_checks_end() {
        let mut sink = WriteSink::new(Vec::new());
        sink.put(b"12345").unwrap();
        sink.reserve(ByteLength::new(65_536)).unwrap();

        assert_eq!(sink.position(), PhysicalAddress::new(5));
        assert_eq!(
            sink.remaining_to(PhysicalAddress::new(8)).unwrap(),
            ByteLength::new(3)
        );
        let err = sink.remaining_to(PhysicalAddress::new(4)).unwrap_err();
        assert_eq!(
            err,
            FormatError::Internal("output padding ends before the sink position".into())
        );
        assert_eq!(sink.into_inner(), b"12345");
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_sink_put_preserves_io_error_and_position() {
        let mut sink = WriteSink::new(FailingWriter {
            remaining: 2,
            raw_os_error: 28,
        });
        let err = sink.put(b"abcdef").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(28));
        assert_eq!(sink.position(), PhysicalAddress::new(0));
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_sink_put_zeros_preserves_io_error_and_completed_position() {
        let mut sink = WriteSink::new(FailingWriter {
            remaining: 4_096,
            raw_os_error: 32,
        });
        let err = sink.put_zeros(4_096 + 64).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(32));
        assert_eq!(sink.position(), PhysicalAddress::new(4_096));
    }

    #[cfg(feature = "std")]
    struct ShortWriter {
        bytes: Vec<u8>,
        max_write: usize,
        flushes: usize,
    }

    #[cfg(feature = "std")]
    impl Write for ShortWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let take = buf.len().min(self.max_write);
            self.bytes.extend_from_slice(&buf[..take]);
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }

    #[cfg(feature = "std")]
    struct BoundedZeroRecorder {
        bytes: Vec<u8>,
        largest_write: usize,
    }

    #[cfg(feature = "std")]
    impl Write for BoundedZeroRecorder {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.largest_write = self.largest_write.max(buf.len());
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[cfg(feature = "std")]
    struct FailingWriter {
        remaining: usize,
        raw_os_error: i32,
    }

    #[cfg(feature = "std")]
    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Err(io::Error::from_raw_os_error(self.raw_os_error));
            }
            let take = buf.len().min(self.remaining);
            self.remaining -= take;
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}

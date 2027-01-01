//! Sequential byte writers for file assembly: the [`ByteWriter`] trait and its implementations.
//!
//! [`Vec<u8>`] implements a buffered writer with [`FormatError`] writes and padding, and
//! `IoWriter` adapts any `std::io::Write` implementation when the `std` feature is enabled.

use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::io::Write;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;

/// Sequential output for buffered and streaming file assembly.
///
/// Writes and padding return the writer's associated error. Capacity reservation returns a
/// [`FormatError`] independently of the output error type. The buffered [`Vec<u8>`] implementation
/// uses [`FormatError`] for writes and padding.
pub trait ByteWriter {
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
                FormatError::Internal("output padding ends before the writer position".into())
            })
    }
    /// Reserves capacity for additional output bytes when supported by the writer.
    ///
    /// Buffered writers narrow the count when reserving memory. Streaming writers may ignore it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if a buffered writer cannot represent the
    /// capacity as [`usize`], or [`FormatError::AllocationFailed`] if reserving buffer capacity
    /// fails.
    fn reserve(&mut self, _additional: ByteLength) -> Result<(), FormatError> {
        Ok(())
    }
}

impl ByteWriter for Vec<u8> {
    type Error = FormatError;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        core_private::extend_vec_from_slice(self, bytes)
    }
    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
        match self.len().checked_add(n) {
            Some(new_len) => core_private::resize_vec(self, new_len, 0u8),
            None => core_private::reserve_vec(self, n),
        }
    }
    #[inline]
    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.len() as u64)
    }
    fn reserve(&mut self, additional: ByteLength) -> Result<(), FormatError> {
        core_private::reserve_vec(self, additional.to_usize()?)
    }
}

/// A [`ByteWriter`] backed by a [`Write`] writer.
///
/// Tracks the physical output position across writes, forwards bytes through [`Write::write_all`],
/// and writes zero padding in 4 KiB blocks without flushing the wrapped writer. [`ByteWriter::put`]
/// and [`ByteWriter::put_zeros`] return the underlying [`std::io::Error`] on failure.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct IoWriter<W: Write> {
    inner: W,
    written: u64,
}

#[cfg(feature = "std")]
impl<W: Write> IoWriter<W> {
    /// Wraps `inner` as a [`ByteWriter`] starting at position zero.
    pub fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }

    /// Consumes this [`IoWriter`] and returns the wrapped writer.
    pub fn into_inner(self) -> W {
        self.inner
    }
}

#[cfg(feature = "std")]
impl<W: Write> ByteWriter for IoWriter<W> {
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

    use super::ByteWriter;
    #[cfg(feature = "std")]
    use super::IoWriter;

    #[test]
    fn vec_writer_appends_bytes_zeros_and_tracks_position() {
        let mut writer = Vec::new();
        assert_eq!(writer.position(), PhysicalAddress::new(0));

        writer.put(b"abc").unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(3));

        writer.put_zeros(0).unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(3));

        writer.put_zeros(4).unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(7));

        writer.put(b"xy").unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(9));
        assert_eq!(writer, b"abc\0\0\0\0xy");
    }

    #[test]
    fn vec_writer_remaining_to_returns_distance_and_rejects_earlier_end() {
        let mut writer = Vec::new();
        writer.put(b"abcd").unwrap();

        assert_eq!(
            writer.remaining_to(PhysicalAddress::new(4)).unwrap(),
            ByteLength::new(0)
        );
        assert_eq!(
            writer.remaining_to(PhysicalAddress::new(10)).unwrap(),
            ByteLength::new(6)
        );

        let err = writer.remaining_to(PhysicalAddress::new(3)).unwrap_err();
        assert_eq!(
            err,
            FormatError::Internal("output padding ends before the writer position".into())
        );
    }

    #[test]
    fn vec_writer_reserve_grows_capacity_without_changing_position() {
        let mut writer = Vec::new();
        writer.put(b"hi").unwrap();
        ByteWriter::reserve(&mut writer, ByteLength::new(1_024)).unwrap();

        assert!(writer.capacity() >= 1_026);
        assert_eq!(writer.position(), PhysicalAddress::new(2));
        assert_eq!(writer, b"hi");
    }

    #[test]
    fn vec_writer_rejects_unrepresentable_zero_padding_and_reservation() {
        let mut writer = Vec::new();
        writer.put(b"hi").unwrap();

        let err = writer.put_zeros(usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(writer, b"hi");

        let half = (usize::MAX / 2) + 1;
        let err = writer.put_zeros(half).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, 2 + half);
        assert_eq!(writer, b"hi");

        let err = ByteWriter::reserve(&mut writer, ByteLength::new(usize::MAX as u64)).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(writer, b"hi");
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_writes_through_short_writes_without_flushing() {
        let mut writer = IoWriter::new(ShortWriter {
            bytes: Vec::new(),
            max_write: 3,
            flushes: 0,
        });
        assert_eq!(writer.position(), PhysicalAddress::new(0));

        writer.put(b"abcdefghij").unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(10));

        let inner = writer.into_inner();
        assert_eq!(inner.bytes, b"abcdefghij");
        assert_eq!(inner.flushes, 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_put_zeros_emits_bounded_blocks_and_tracks_position() {
        let mut writer = IoWriter::new(BoundedZeroRecorder {
            bytes: Vec::new(),
            largest_write: 0,
        });

        writer.put_zeros(0).unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(0));

        let total = 4_096 * 2 + 13;
        writer.put_zeros(total).unwrap();
        assert_eq!(writer.position(), PhysicalAddress::new(total as u64));

        let inner = writer.into_inner();
        assert_eq!(inner.bytes, vec![0u8; total]);
        assert_eq!(inner.largest_write, 4_096);
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_reserve_preserves_position_and_remaining_to_checks_end() {
        let mut writer = IoWriter::new(Vec::new());
        writer.put(b"12345").unwrap();
        writer.reserve(ByteLength::new(65_536)).unwrap();

        assert_eq!(writer.position(), PhysicalAddress::new(5));
        assert_eq!(
            writer.remaining_to(PhysicalAddress::new(8)).unwrap(),
            ByteLength::new(3)
        );
        let err = writer.remaining_to(PhysicalAddress::new(4)).unwrap_err();
        assert_eq!(
            err,
            FormatError::Internal("output padding ends before the writer position".into())
        );
        assert_eq!(writer.into_inner(), b"12345");
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_put_preserves_io_error_and_position() {
        let mut writer = IoWriter::new(FailingWriter {
            remaining: 2,
            raw_os_error: 28,
        });
        let err = writer.put(b"abcdef").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(28));
        assert_eq!(writer.position(), PhysicalAddress::new(0));
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_put_zeros_preserves_io_error_and_completed_position() {
        let mut writer = IoWriter::new(FailingWriter {
            remaining: 4_096,
            raw_os_error: 32,
        });
        let err = writer.put_zeros(4_096 + 64).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(32));
        assert_eq!(writer.position(), PhysicalAddress::new(4_096));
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

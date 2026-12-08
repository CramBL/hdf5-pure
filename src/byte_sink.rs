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

use crate::convert::Narrow;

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
        PhysicalAddress::new(self.len().to_u64())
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

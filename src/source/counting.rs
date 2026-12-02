//! A test source that records the reads it serves.

use alloc::vec::Vec;
use core::cell::Cell;

use crate::error::FormatError;
use crate::source::{BytesSource, Source};

/// A source over `bytes` that records every read it serves: how many, how many bytes in all,
/// and the largest.
pub(crate) struct CountingSource {
    bytes: Vec<u8>,
    pub(crate) reads: Cell<usize>,
    pub(crate) bytes_read: Cell<usize>,
    pub(crate) largest: Cell<usize>,
}

impl CountingSource {
    /// A source of `len` bytes, each its offset modulo 256.
    pub(crate) fn new(len: usize) -> Self {
        Self::from_bytes((0..len).map(|i| i as u8).collect())
    }

    /// A source over `bytes`.
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            reads: Cell::new(0),
            bytes_read: Cell::new(0),
            largest: Cell::new(0),
        }
    }
}

impl Source for CountingSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.reads.set(self.reads.get() + 1);
        self.bytes_read.set(self.bytes_read.get() + buf.len());
        self.largest.set(self.largest.get().max(buf.len()));
        BytesSource::new(&self.bytes).read_at(offset, buf)
    }
}

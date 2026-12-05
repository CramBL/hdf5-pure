//! The [`PlacedSource`] the tests of the metadata readers share.

use alloc::vec::Vec;
use core::cell::RefCell;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;

use crate::address::AddressMap;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::address::ImageFormat;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::source::PhysicalView;
use crate::source::StoredView;
use crate::width::FormatWidths;

/// A source whose bytes start at address `start` and that records each metadata read.
pub(crate) struct PlacedSource {
    start: u64,
    bytes: Vec<u8>,
    /// The offset and the length of each metadata read, in the order of the reads.
    pub(crate) reads: RefCell<Vec<(u64, usize)>>,
}

impl PlacedSource {
    pub(crate) fn new(start: u64, bytes: Vec<u8>) -> Self {
        Self {
            start,
            bytes,
            reads: RefCell::new(Vec::new()),
        }
    }

    /// Borrows a physical-coordinate view with `start` as its effective base.
    pub(crate) fn physical(&self, widths: FormatWidths) -> PhysicalView<&Self> {
        PhysicalView::with_format(
            self,
            ImageFormat::new(
                widths,
                AddressMap::from_effective_base(BaseAddress::new(self.start)),
            ),
        )
    }

    /// Borrows a stored-coordinate view with `start` as its effective base.
    pub(crate) fn framed(&self) -> StoredView<&Self> {
        self.physical(FormatWidths::EIGHT).stored()
    }

    /// Returns the length of each metadata read, in the order of the reads.
    pub(crate) fn read_lengths(&self) -> Vec<u64> {
        self.reads
            .borrow()
            .iter()
            .map(|&(_, len)| len.to_u64())
            .collect()
    }
}

impl ReadAt<PhysicalAddress> for PlacedSource {
    fn len(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.bytes
            .as_slice()
            .read_into(PhysicalAddress::new(address.get() - self.start), buf)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.reads.borrow_mut().push((address.get(), len));
        self.read_bytes(address, len)
    }
}

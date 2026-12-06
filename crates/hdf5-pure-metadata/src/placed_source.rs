//! A test byte source placed at a caller-chosen physical start address.

use alloc::vec::Vec;
use core::cell::RefCell;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{BaseAddress, FormatError, PhysicalAddress};
use hdf5_pure_format::__private::{FormatWidths, Narrow};

use crate::address::{AddressMap, ImageFormat};
use crate::view::{PhysicalView, StoredView};

pub(crate) struct PlacedSource {
    start: u64,
    bytes: Vec<u8>,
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

    pub(crate) fn physical(&self, widths: FormatWidths) -> PhysicalView<&Self> {
        PhysicalView::with_format(
            self,
            ImageFormat::new(
                widths,
                AddressMap::from_effective_base(BaseAddress::new(self.start)),
            ),
        )
    }

    pub(crate) fn framed(&self) -> StoredView<&Self> {
        self.physical(FormatWidths::EIGHT).stored()
    }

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

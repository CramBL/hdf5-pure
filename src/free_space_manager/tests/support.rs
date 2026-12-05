#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::cell::RefCell;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;
use test_util::free_space;

use crate::error::FormatError;

pub(super) struct ManagerSource {
    pub(super) base: u64,
    pub(super) file_len: u64,
    pub(super) header: Vec<u8>,
    pub(super) sections: Vec<u8>,
    pub(super) reads: RefCell<Vec<(u64, usize)>>,
}

impl ReadAt<PhysicalAddress> for ManagerSource {
    fn len(&self) -> u64 {
        self.file_len
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        let offset = address.get();
        self.reads.borrow_mut().push((offset, buf.len()));
        let data = match offset.checked_sub(self.base) {
            Some(619) => &self.header,
            Some(701) => &self.sections,
            _ => {
                return Err(FormatError::UnexpectedEof {
                    expected: buf.len(),
                    available: 0,
                });
            }
        };
        buf.copy_from_slice(data.get(..buf.len()).ok_or(FormatError::UnexpectedEof {
            expected: buf.len(),
            available: data.len(),
        })?);
        Ok(())
    }
}

pub(super) fn manager_source(base: u64, allocated: u64, file_len: u64) -> ManagerSource {
    let mut header = free_space::single_section_header();
    header[70..78].copy_from_slice(&allocated.to_le_bytes());
    let len = header.len();
    test_util::checksum::restamp(&mut header, 0, len);
    ManagerSource {
        base,
        file_len,
        header,
        sections: free_space::single_section_info(),
        reads: RefCell::new(Vec::new()),
    }
}

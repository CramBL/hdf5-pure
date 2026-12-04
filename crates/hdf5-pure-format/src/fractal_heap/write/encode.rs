use alloc::vec;
use alloc::vec::Vec;

use crate::address::{StoredAddress, StoredAddressExt};
use crate::bytes::UnexpectedEof;
use crate::checksum;
use crate::codec::{Encode, Sealed};
use crate::fractal_heap::block::{CHECKSUM_LEN, DIRECT_SIGNATURE, INDIRECT_SIGNATURE, VERSION};
use crate::width::OffsetWidth;

use super::plan::{Child, ManagedHeapPlan};

/// A version 0 managed fractal-heap block with checked objects and addresses.
///
/// Yielded by [`ManagedHeapPlan::block_encodings`] and
/// [`ManagedHeapPlacement::block_encodings`](super::ManagedHeapPlacement::block_encodings). Its
/// [`Encode`] implementation writes a complete unfiltered direct (`FHDB`) or indirect (`FHIB`)
/// block, including its Jenkins lookup3 checksum.
///
/// Both block layouts are defined in "Fractal Heap" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
#[derive(Clone, Copy)]
pub enum ManagedHeapBlockEncoding<'a> {
    /// An unfiltered direct block (`FHDB`).
    Direct(ManagedHeapDirectBlockEncoding<'a>),
    /// An indirect block (`FHIB`).
    Indirect(ManagedHeapIndirectBlockEncoding<'a>),
}

impl<'a> ManagedHeapBlockEncoding<'a> {
    pub(super) fn from_checked(
        plan: &'a ManagedHeapPlan,
        index: usize,
        objects: &'a [&'a [u8]],
        owner: StoredAddress,
        addresses: CheckedBlockAddresses<'a>,
    ) -> Self {
        if index < plan.indirect_count() {
            Self::Indirect(ManagedHeapIndirectBlockEncoding {
                plan,
                addresses,
                owner,
                indirect_index: index,
            })
        } else {
            Self::Direct(ManagedHeapDirectBlockEncoding {
                plan,
                objects,
                owner,
                direct_index: index - plan.indirect_count(),
            })
        }
    }

    pub(super) fn to_bytes(self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for ManagedHeapBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the complete encoded block length in bytes, including its checksum and any unused
    /// direct-block data bytes.
    fn encoded_len(&self) -> usize {
        match self {
            Self::Direct(block) => block.encoded_len(),
            Self::Indirect(block) => block.encoded_len(),
        }
    }

    /// Writes the complete block and its checksum at the start of `output`, returning the byte
    /// count.
    ///
    /// Preserves any bytes in `output` after the block.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        match self {
            Self::Direct(block) => block.encode_into(output),
            Self::Indirect(block) => block.encode_into(output),
        }
    }
}

impl Sealed for ManagedHeapBlockEncoding<'_> {}

/// An unfiltered version 0 fractal-heap direct block with checked objects and owner address.
///
/// Yielded inside [`ManagedHeapBlockEncoding::Direct`]. Its [`Encode`] implementation writes the
/// `FHDB` prefix, the Jenkins lookup3 checksum, the planned object bytes, and zeroed trailing
/// data bytes. The caller sets the heap header's direct-block checksum flag.
///
/// The direct-block layout is defined in "Fractal Heap" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
#[derive(Clone, Copy)]
pub struct ManagedHeapDirectBlockEncoding<'a> {
    plan: &'a ManagedHeapPlan,
    objects: &'a [&'a [u8]],
    owner: StoredAddress,
    direct_index: usize,
}

impl ManagedHeapDirectBlockEncoding<'_> {
    /// Returns the block's offset in the heap's managed address space.
    pub fn heap_offset(&self) -> u64 {
        self.plan.direct_block(self.direct_index).heap_offset
    }

    /// Returns the owning heap header's stored address.
    pub fn owner(&self) -> StoredAddress {
        self.owner
    }
}

impl Encode for ManagedHeapDirectBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the complete direct-block length in bytes, including its header, checksum, and
    /// unused data space.
    fn encoded_len(&self) -> usize {
        self.plan.direct_block(self.direct_index).encoded_len
    }

    /// Writes the complete `FHDB` direct block and its checksum at the start of `output`,
    /// returning the byte count.
    ///
    /// Zeroes unused direct-block data bytes and preserves any bytes in `output` after the block.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let block_buf = output
            .get_mut(..required)
            .ok_or_else(|| UnexpectedEof::new(required, available))?;
        let block = self.plan.direct_block(self.direct_index);
        let checksum_at = {
            let mut writer = SliceWriter::new(block_buf);
            writer.write_prefix(
                &DIRECT_SIGNATURE,
                self.owner,
                self.plan.offset_width(),
                block.heap_offset,
                self.plan.block_offset_bytes(),
            );
            let checksum_at = required - writer.remaining.len();
            writer.write_bytes(&[0; CHECKSUM_LEN]);
            debug_assert_eq!(
                (required - writer.remaining.len()) as u64,
                self.plan.direct_header_size()
            );
            for &object_index in &block.objects {
                debug_assert_eq!(
                    block
                        .heap_offset
                        .checked_add((required - writer.remaining.len()) as u64),
                    Some(self.plan.heap_offset(object_index))
                );
                writer.write_bytes(self.objects[object_index]);
            }
            writer.fill_remaining(0);
            checksum_at
        };
        let checksum = checksum::jenkins_lookup3(block_buf);
        block_buf[checksum_at..checksum_at + CHECKSUM_LEN].copy_from_slice(&checksum.to_le_bytes());
        Ok(required)
    }
}

impl Sealed for ManagedHeapDirectBlockEncoding<'_> {}

/// A version 0 fractal-heap indirect block with checked child addresses and owner address.
///
/// Yielded inside [`ManagedHeapBlockEncoding::Indirect`]. Its [`Encode`] implementation writes
/// the `FHIB` prefix, the child block addresses (with undefined addresses for unallocated slots),
/// and the trailing Jenkins lookup3 checksum.
///
/// The indirect-block layout is defined in "Fractal Heap" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
#[derive(Clone, Copy)]
pub struct ManagedHeapIndirectBlockEncoding<'a> {
    plan: &'a ManagedHeapPlan,
    addresses: CheckedBlockAddresses<'a>,
    owner: StoredAddress,
    indirect_index: usize,
}

impl ManagedHeapIndirectBlockEncoding<'_> {
    /// Returns the block's offset in the heap's managed address space.
    pub fn heap_offset(&self) -> u64 {
        self.plan.indirect_block(self.indirect_index).heap_offset
    }

    /// Returns the owning heap header's stored address.
    pub fn owner(&self) -> StoredAddress {
        self.owner
    }

    /// Returns the number of rows in this indirect block.
    pub fn rows(&self) -> u16 {
        self.plan.indirect_block(self.indirect_index).nrows
    }
}

impl Encode for ManagedHeapIndirectBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the complete indirect-block length in bytes, including its header and checksum.
    fn encoded_len(&self) -> usize {
        self.plan.indirect_block(self.indirect_index).encoded_len
    }

    /// Writes the complete `FHIB` indirect block and its checksum at the start of `output`,
    /// returning the byte count.
    ///
    /// Preserves any bytes in `output` after the block.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let block_buf = output
            .get_mut(..required)
            .ok_or_else(|| UnexpectedEof::new(required, available))?;
        let block = self.plan.indirect_block(self.indirect_index);
        let (body, checksum_field) = block_buf.split_at_mut(required - CHECKSUM_LEN);
        let mut writer = SliceWriter::new(body);
        writer.write_prefix(
            &INDIRECT_SIGNATURE,
            self.owner,
            self.plan.offset_width(),
            block.heap_offset,
            self.plan.block_offset_bytes(),
        );
        let undefined = StoredAddress::undefined(self.plan.offset_width());
        let offset_width = usize::from(self.plan.offset_width().get());
        for entry in &block.entries {
            let address = match entry {
                Some(Child::Direct(index)) => self
                    .addresses
                    .address(self.plan, self.plan.indirect_count() + index),
                Some(Child::Indirect(index)) => self.addresses.address(self.plan, *index),
                None => undefined,
            };
            writer.write_uint_le(address.get(), offset_width);
        }
        debug_assert!(writer.remaining.is_empty());
        let checksum = checksum::jenkins_lookup3(body);
        checksum_field.copy_from_slice(&checksum.to_le_bytes());
        Ok(required)
    }
}

impl Sealed for ManagedHeapIndirectBlockEncoding<'_> {}

#[derive(Clone, Copy)]
pub(super) enum CheckedBlockAddresses<'a> {
    Contiguous(StoredAddress),
    Placed(&'a [StoredAddress]),
}

impl CheckedBlockAddresses<'_> {
    pub(super) fn address(self, plan: &ManagedHeapPlan, index: usize) -> StoredAddress {
        match self {
            Self::Contiguous(region_address) => {
                let offset = plan.block_offset(index);
                debug_assert!(region_address.get().checked_add(offset).is_some());
                StoredAddress::new(region_address.get() + offset)
            }
            Self::Placed(addresses) => addresses[index],
        }
    }
}

struct SliceWriter<'a> {
    remaining: &'a mut [u8],
}

impl<'a> SliceWriter<'a> {
    fn new(output: &'a mut [u8]) -> Self {
        Self { remaining: output }
    }

    fn write_prefix(
        &mut self,
        signature: &[u8; 4],
        owner: StoredAddress,
        offset_width: OffsetWidth,
        heap_offset: u64,
        block_offset_bytes: usize,
    ) {
        self.write_bytes(signature);
        self.write_byte(VERSION);
        self.write_uint_le(owner.get(), usize::from(offset_width.get()));
        self.write_uint_le(heap_offset, block_offset_bytes);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        let (head, tail) = core::mem::take(&mut self.remaining).split_at_mut(bytes.len());
        head.copy_from_slice(bytes);
        self.remaining = tail;
    }

    fn write_byte(&mut self, byte: u8) {
        self.write_bytes(&[byte]);
    }

    fn write_uint_le(&mut self, value: u64, width: usize) {
        debug_assert!(width <= core::mem::size_of::<u64>());
        debug_assert!(value.to_le_bytes()[width..].iter().all(|&byte| byte == 0));
        self.write_bytes(&value.to_le_bytes()[..width]);
    }

    fn fill_remaining(self, byte: u8) {
        self.remaining.fill(byte);
    }
}

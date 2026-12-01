use alloc::vec;
use alloc::vec::Vec;

use super::FixedArrayPlacement;
use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::bytes;
use crate::checksum;
use crate::chunk_record::ChunkElement;
use crate::chunk_record::IndexSlots;
use crate::codec::Encode;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::fixed_array::data_block::DATA_BLOCK_SIGNATURE;
use crate::fixed_array::emit;
use crate::fixed_array::framing::VERSION;
use crate::fixed_array::header::HEADER_SIGNATURE;

impl FixedArrayPlacement {
    /// Serializes the header and data block separately, with their reciprocal stored references.
    ///
    /// The returned buffers follow header, then data block order. Unallocated slots contain the
    /// undefined address. All pages are initialized, and the last page holds only its remaining
    /// entries. The writer computes all checksums regardless of the `checksum` feature.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FixedArrayEntryCount`] if the supplied slot count differs from
    /// the planned count, [`FormatError::DefinedAddressIsUndefined`] if a chunk address is
    /// undefined, [`FormatError::AddressTooLarge`] if a chunk address exceeds the address width,
    /// or [`FormatError::LengthTooLarge`] if a filtered chunk's stored size exceeds its field
    /// width. Returns [`FormatError::ValueTooLargeForPlatform`] if an output length does not fit
    /// [`usize`], or [`FormatError::AllocationFailed`] if an output buffer reservation fails.
    pub fn serialize_blocks(
        &self,
        slots: &IndexSlots<'_>,
    ) -> Result<[(StoredAddress, Vec<u8>); 2], FormatError> {
        let [header, data_block] = self.ranges();
        let geometry = self.plan().geometry();
        let actual = slots.len().to_u64();
        if actual != geometry.entries() {
            return Err(FormatError::FixedArrayEntryCount {
                expected: geometry.entries(),
                actual,
            });
        }
        for record in slots.records() {
            geometry.encoding().require_record_fits(record)?;
        }
        Ok([
            (header.start(), self.serialize_header()?),
            (data_block.start(), self.serialize_data_block(slots)?),
        ])
    }

    /// Serializes the version 0 header with the placed data-block address and its checksum.
    ///
    /// The caller obtains both blocks from [`Self::serialize_blocks`] or emits an empty data
    /// block with [`Self::emit_empty_data_block`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the header length exceeds
    /// [`usize::MAX`], or [`FormatError::AllocationFailed`] if its buffer reservation fails.
    /// Placement and planning check the encoded address and entry count.
    pub fn serialize_header(&self) -> Result<Vec<u8>, FormatError> {
        let [header, data_block] = self.ranges();
        let geometry = self.plan().geometry();
        let encoding = geometry.encoding();
        let mut bytes = emit::output_buffer(header.length())?;
        bytes.extend_from_slice(&HEADER_SIGNATURE);
        bytes.push(VERSION);
        bytes.push(encoding.client().id());
        bytes.push(encoding.stride().get());
        bytes.push(geometry.page_bits());
        bytes::try_write_length(&mut bytes, geometry.entries(), self.plan().widths().lengths)?;
        bytes::try_write_decoded_address(
            &mut bytes,
            DecodedStoredAddress::Defined(data_block.start()),
            encoding.offsets(),
        )?;
        let checksum = checksum::jenkins_lookup3(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        debug_assert_eq!(bytes.len().to_u64(), header.length());
        Ok(bytes)
    }

    fn serialize_data_block(&self, slots: &IndexSlots<'_>) -> Result<Vec<u8>, FormatError> {
        let [header, data_block] = self.ranges();
        let geometry = self.plan().geometry();
        let encoding = geometry.encoding();
        let mut bytes = emit::output_buffer(data_block.length())?;
        bytes.extend_from_slice(&DATA_BLOCK_SIGNATURE);
        bytes.push(VERSION);
        bytes.push(encoding.client().id());
        bytes::try_write_decoded_address(
            &mut bytes,
            DecodedStoredAddress::Defined(header.start()),
            encoding.offsets(),
        )?;
        let stride = encoding.element_size();
        match geometry.paging() {
            None => {
                let start = bytes.len();
                bytes.resize(start + slots.len() * stride, 0);
                for (slot, field) in bytes[start..].chunks_exact_mut(stride).enumerate() {
                    encoding
                        .prepare(ChunkElement::from_record(slots.at(slot).copied()))?
                        .encode_into(field)?;
                }
                let checksum = checksum::jenkins_lookup3(&bytes);
                bytes.extend_from_slice(&checksum.to_le_bytes());
            }
            Some(paging) => {
                let pages = paging.pages().to_usize()?;
                let mut bitmap = vec![0; paging.pages().div_ceil(8).to_usize()?];
                for page in 0..pages {
                    // Page 0 occupies the most significant bit. H5VM_bit_set uses this order
                    // in H5VMprivate.h, HDF5 2.2.0.
                    bitmap[page / 8] |= 1 << (7 - page % 8);
                }
                bytes.extend_from_slice(&bitmap);
                let checksum = checksum::jenkins_lookup3(&bytes);
                bytes.extend_from_slice(&checksum.to_le_bytes());
                let page_size = paging.page_entries().to_usize()?;
                for page in 0..pages {
                    let start = page * page_size;
                    let end = start.saturating_add(page_size).min(slots.len());
                    let page_start = bytes.len();
                    bytes.resize(page_start + (end - start) * stride, 0);
                    for (slot, field) in
                        (start..end).zip(bytes[page_start..].chunks_exact_mut(stride))
                    {
                        encoding
                            .prepare(ChunkElement::from_record(slots.at(slot).copied()))?
                            .encode_into(field)?;
                    }
                    let checksum = checksum::jenkins_lookup3(&bytes[page_start..]);
                    bytes.extend_from_slice(&checksum.to_le_bytes());
                }
            }
        }
        debug_assert_eq!(bytes.len().to_u64(), data_block.length());
        Ok(bytes)
    }
}

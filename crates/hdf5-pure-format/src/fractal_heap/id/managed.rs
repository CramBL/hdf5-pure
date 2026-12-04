use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::frame::{FractalHeapIdKind, FractalHeapIdType};
use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::fractal_heap::FractalHeapHeader;

/// A checked version 0 managed fractal-heap ID encoding.
///
/// After the version-and-type prefix byte, the encoding writes the heap offset and object length
/// as separate little-endian byte fields and fills any remaining bytes of the ID slot with zeros.
/// The fields are defined in "Fractal Heap" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ManagedHeapIdEncoding {
    layout: ManagedHeapIdLayout,
    heap_offset: u64,
    object_length: u64,
}

impl ManagedHeapIdEncoding {
    /// Prepares a managed heap ID for an object of `object_length` bytes at `heap_offset`.
    ///
    /// The offset width is [`FractalHeapHeader::max_heap_size`] rounded up to whole bytes. The
    /// length width is derived from the direct-block offset width and
    /// [`FractalHeapHeader::max_managed_object_size`]. `H5HF_hdr_finish_init_phase1` computes
    /// these widths in `H5HFhdr.c` (HDF5 1.10.11).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFractalHeapGeometry`] if `header` cannot describe the
    /// managed-ID fields. Returns [`FormatError::Internal`] if `heap_offset` requires more bits
    /// than [`FractalHeapHeader::max_heap_size`] or `object_length` does not fit its encoded
    /// field.
    pub fn new(
        header: &FractalHeapHeader,
        heap_offset: u64,
        object_length: u64,
    ) -> Result<Self, FormatError> {
        let layout =
            ManagedHeapIdLayout::new(header).ok_or(FormatError::InvalidFractalHeapGeometry)?;
        if !fits_bits(heap_offset, layout.offset_bits) {
            return Err(FormatError::Internal(format!(
                "heap offset {heap_offset} does not fit the heap's {}-bit offsets",
                layout.offset_bits
            )));
        }
        if layout.length_bytes < 8
            && !fits_bits(
                object_length,
                u32::try_from(layout.length_bytes * 8)
                    .map_err(|_conversion_error| FormatError::InvalidFractalHeapGeometry)?,
            )
        {
            return Err(FormatError::Internal(format!(
                "a managed object length does not fit a {}-byte heap ID",
                layout.encoded_len
            )));
        }
        Ok(Self {
            layout,
            heap_offset,
            object_length,
        })
    }
}

impl Encode for ManagedHeapIdEncoding {
    type Error = bytes::UnexpectedEof;

    /// Returns the heap's declared ID length in bytes.
    fn encoded_len(&self) -> usize {
        self.layout.encoded_len
    }

    /// Writes one complete managed heap ID at the start of `output` and returns its byte count.
    ///
    /// Writes zeros after the length field through the declared ID width and leaves any output
    /// suffix unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if `output` is shorter than the declared ID width,
    /// leaving `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let width = self.encoded_len();
        let available = output.len();
        let id = output
            .get_mut(..width)
            .ok_or_else(|| bytes::UnexpectedEof::new(width, available))?;
        let (first, rest) = id.split_at_mut(1);
        first[0] = FractalHeapIdType::Managed.first_byte();
        let (offset_dst, rest) = rest.split_at_mut(self.layout.offset_bytes);
        offset_dst.copy_from_slice(&self.heap_offset.to_le_bytes()[..self.layout.offset_bytes]);
        let (length_dst, padding) = rest.split_at_mut(self.layout.length_bytes);
        length_dst.copy_from_slice(&self.object_length.to_le_bytes()[..self.layout.length_bytes]);
        padding.fill(0);
        Ok(width)
    }
}

impl Sealed for ManagedHeapIdEncoding {}

impl FractalHeapHeader {
    /// Returns the heap ID of the managed object of `length` bytes at heap offset `heap_offset`.
    ///
    /// After its first byte, the ID stores the offset and length in separate little-endian byte
    /// fields. The offset width is [`max_heap_size`](Self::max_heap_size) rounded up to whole
    /// bytes. The length width is derived from the direct-block offset width and
    /// [`max_managed_object_size`](Self::max_managed_object_size), as `H5HF_hdr_finish_init_phase1`
    /// in `H5HFhdr.c` computes it (HDF5 1.10.11). Trailing ID padding is zeroed.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFractalHeapGeometry`] if the header cannot describe the
    /// managed-ID fields. Returns [`FormatError::Internal`] if `heap_offset` requires more bits
    /// than [`max_heap_size`](Self::max_heap_size) or `length` does not fit its encoded field.
    pub fn encode_managed_id(&self, heap_offset: u64, length: u64) -> Result<Vec<u8>, FormatError> {
        let encoding = ManagedHeapIdEncoding::new(self, heap_offset, length)?;
        let mut bytes = vec![0; encoding.encoded_len()];
        encoding.encode_into(&mut bytes)?;
        Ok(bytes)
    }
}

/// The encoded byte widths and offset bit count of a managed heap ID.
///
/// The length field follows the whole-byte offset field. libhdf5 computes these widths in
/// `H5HF_hdr_finish_init_phase1` in `H5HFhdr.c` (HDF5 1.10.11).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ManagedHeapIdLayout {
    encoded_len: usize,
    offset_bits: u32,
    offset_bytes: usize,
    length_bytes: usize,
}

impl ManagedHeapIdLayout {
    pub(super) fn new(header: &FractalHeapHeader) -> Option<Self> {
        if !(1..=64).contains(&header.max_heap_size)
            || !header.max_direct_block_size.is_power_of_two()
            || header.max_managed_object_size == 0
        {
            return None;
        }
        let offset_bits = header.max_heap_size;
        let offset_bytes = usize::from(offset_bits).div_ceil(8);
        // H5HF_hdr_finish_init_phase1 in H5HFhdr.c, HDF5 1.10.11, bounds the
        // length field by both the direct-block offset width and managed-object limit.
        let direct_bits = header.max_direct_block_size.trailing_zeros();
        let managed_bits = u32::BITS - header.max_managed_object_size.leading_zeros();
        let length_bytes =
            usize::try_from(direct_bits.div_ceil(8).min(managed_bits.div_ceil(8))).ok()?;
        let encoded_len = usize::from(header.heap_id_length);
        if length_bytes == 0
            || encoded_len < offset_bytes.checked_add(length_bytes)?.checked_add(1)?
        {
            return None;
        }
        Some(Self {
            encoded_len,
            offset_bits: u32::from(offset_bits),
            offset_bytes,
            length_bytes,
        })
    }

    pub(super) fn parse(&self, payload: &[u8]) -> Result<FractalHeapIdKind<'static>, FormatError> {
        let mut cursor = bytes::ByteCursor::new(payload);
        let heap_offset = cursor.uint(self.offset_bytes)?;
        if !fits_bits(heap_offset, self.offset_bits) {
            return Err(FormatError::InvalidFractalHeapGeometry);
        }
        Ok(FractalHeapIdKind::Managed {
            heap_offset,
            object_length: cursor.uint(self.length_bytes)?,
        })
    }
}

fn fits_bits(value: u64, bits: u32) -> bool {
    value.checked_shr(bits).is_none_or(|high| high == 0)
}

#[cfg(test)]
#[path = "tests/managed.rs"]
mod tests;

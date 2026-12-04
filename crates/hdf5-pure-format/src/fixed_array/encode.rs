use alloc::vec::Vec;
use core::mem;

use super::FixedArrayPlacement;
use super::data_block;
use super::data_block::DATA_BLOCK_SIGNATURE;
use super::emit;
use super::framing::CHECKSUM_LEN_USIZE;
use super::framing::VERSION;
use super::geometry::Geometry;
use super::header;
use super::header::HEADER_SIGNATURE;
use crate::address::StoredAddress;
use crate::bytes::UnexpectedEof;
use crate::checksum;
use crate::chunk_record::ChunkElement;
use crate::chunk_record::IndexSlots;
use crate::codec::Encode;
use crate::codec::Sealed;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width::FormatWidths;
use crate::width::OffsetWidth;

/// A version 0 Fixed Array header (`FAHD`) prepared for bounded encoding.
///
/// Created by [`FixedArrayPlacement::header_encoding`]. Its [`Encode`] implementation writes the
/// header fields, the placed data-block address, and the trailing Jenkins lookup3 checksum
/// regardless of the `checksum` feature.
///
/// The header layout is defined in "The Fixed Array Index" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_fixedarr
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedArrayHeaderEncoding {
    widths: FormatWidths,
    geometry: Geometry,
    data_block: StoredAddress,
    length: usize,
}

impl Encode for FixedArrayHeaderEncoding {
    type Error = UnexpectedEof;

    /// Returns the exact encoded length of the header in bytes, including its checksum.
    fn encoded_len(&self) -> usize {
        self.length
    }

    /// Writes the version 0 header and its checksum at the start of `output`, returning the byte
    /// count.
    ///
    /// Preserves any bytes in `output` after the header.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let Self {
            widths,
            geometry,
            data_block,
            length,
        } = *self;
        let available = output.len();
        let frame = output
            .get_mut(..length)
            .ok_or_else(|| UnexpectedEof::new(length, available))?;
        let (body, checksum_field) = frame.split_at_mut(length - CHECKSUM_LEN_USIZE);
        let encoding = geometry.encoding();
        let mut writer = SliceWriter::new(body);
        writer.write_bytes(&HEADER_SIGNATURE);
        writer.write_byte(VERSION);
        writer.write_byte(encoding.client().id());
        writer.write_byte(encoding.stride().get());
        writer.write_byte(geometry.page_bits());
        writer.write_uint_le(geometry.entries(), usize::from(widths.lengths.get()));
        writer.write_uint_le(data_block.get(), usize::from(widths.offsets.get()));
        debug_assert!(writer.remaining.is_empty());
        checksum_field.copy_from_slice(&checksum::jenkins_lookup3(body).to_le_bytes());
        Ok(length)
    }
}

impl Sealed for FixedArrayHeaderEncoding {}

/// A version 0 Fixed Array data block (`FADB`) prepared for bounded encoding.
///
/// Created by [`FixedArrayPlacement::data_block_encoding`]. Its [`Encode`] implementation writes
/// the prefix and either the unpaged elements with a trailing checksum or the page-init bitmap,
/// head checksum, and initialized pages with their checksums. Every checksum is written
/// regardless of the `checksum` feature.
///
/// The data block layout is defined in "The Fixed Array Index" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_fixedarr
#[derive(Clone, Copy)]
pub struct FixedArrayDataBlockEncoding<'a> {
    header: StoredAddress,
    geometry: Geometry,
    paging: Option<CheckedPaging>,
    slots: &'a IndexSlots<'a>,
    length: usize,
}

impl Encode for FixedArrayDataBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the exact encoded length of the data block in bytes, including any pages and
    /// checksums.
    fn encoded_len(&self) -> usize {
        self.length
    }

    /// Writes the version 0 data block, any pages, and their checksums at the start of `output`,
    /// returning the byte count.
    ///
    /// Preserves any bytes in `output` after the data block.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let Self {
            header,
            geometry,
            paging,
            slots,
            length,
        } = *self;
        let available = output.len();
        let frame = output
            .get_mut(..length)
            .ok_or_else(|| UnexpectedEof::new(length, available))?;
        let encoding = geometry.encoding();
        let prefix_len = data_block::data_block_prefix_len_usize(encoding.offsets());
        let stride = encoding.element_size();
        match paging {
            None => {
                let (body, checksum_field) = frame.split_at_mut(length - CHECKSUM_LEN_USIZE);
                let (prefix, elements) = body.split_at_mut(prefix_len);
                write_data_block_prefix(prefix, encoding.client().id(), header, encoding.offsets());
                for (slot, field) in elements.chunks_exact_mut(stride).enumerate() {
                    encoding.write_checked_element(
                        field,
                        ChunkElement::from_record(slots.at(slot).copied()),
                    );
                }
                checksum_field.copy_from_slice(&checksum::jenkins_lookup3(body).to_le_bytes());
            }
            Some(CheckedPaging {
                pages,
                bitmap_len,
                page_entries,
            }) => {
                let head_body_len = prefix_len + bitmap_len;
                let (head, mut rest) = frame.split_at_mut(head_body_len + CHECKSUM_LEN_USIZE);
                let (head_body, head_checksum) = head.split_at_mut(head_body_len);
                let (prefix, bitmap) = head_body.split_at_mut(prefix_len);
                write_data_block_prefix(prefix, encoding.client().id(), header, encoding.offsets());
                let full_bytes = pages / BITS_PER_BYTE;
                let trailing_bits = pages % BITS_PER_BYTE;
                bitmap[..full_bytes].fill(0xff);
                if trailing_bits != 0 {
                    // Page 0 occupies the most significant bit. `H5VM_bit_set` uses this order in
                    // `H5VMprivate.h`, HDF5 2.2.0.
                    bitmap[full_bytes] = 0xff_u8 << (BITS_PER_BYTE - trailing_bits);
                }
                head_checksum.copy_from_slice(&checksum::jenkins_lookup3(head_body).to_le_bytes());
                for page in 0..pages {
                    let start = page * page_entries;
                    let end = start.saturating_add(page_entries).min(slots.len());
                    let page_body_len = (end - start) * stride;
                    let (page_frame, next_rest) =
                        rest.split_at_mut(page_body_len + CHECKSUM_LEN_USIZE);
                    rest = next_rest;
                    let (page_body, page_checksum) = page_frame.split_at_mut(page_body_len);
                    for (slot, field) in (start..end).zip(page_body.chunks_exact_mut(stride)) {
                        encoding.write_checked_element(
                            field,
                            ChunkElement::from_record(slots.at(slot).copied()),
                        );
                    }
                    page_checksum
                        .copy_from_slice(&checksum::jenkins_lookup3(page_body).to_le_bytes());
                }
                debug_assert!(rest.is_empty());
            }
        }
        Ok(length)
    }
}

impl Sealed for FixedArrayDataBlockEncoding<'_> {}

impl FixedArrayPlacement {
    /// Prepares a bounded encoder for the version 0 header with the placed data-block address.
    ///
    /// Placement and planning check the data-block address and entry count, so construction is
    /// infallible.
    pub fn header_encoding(&self) -> FixedArrayHeaderEncoding {
        let [_, data_block] = self.ranges();
        let widths = self.plan().widths();
        FixedArrayHeaderEncoding {
            widths,
            geometry: self.plan().geometry(),
            data_block: data_block.start(),
            length: header::header_len_usize(widths),
        }
    }

    /// Prepares a bounded encoder for the version 0 data block and `slots`.
    ///
    /// Unallocated slots store the undefined address. When paged, all pages are marked
    /// initialized, and the last page holds only its remaining entries.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FixedArrayEntryCount`] if the slot count differs from the planned
    /// count, [`FormatError::DefinedAddressIsUndefined`] if a chunk address equals the undefined
    /// marker, [`FormatError::AddressTooLarge`] if a chunk address exceeds the offset width, or
    /// [`FormatError::LengthTooLarge`] if a filtered chunk's stored size exceeds its field width.
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the data block length or a paging
    /// count exceeds [`usize::MAX`].
    pub fn data_block_encoding<'a>(
        &self,
        slots: &'a IndexSlots<'a>,
    ) -> Result<FixedArrayDataBlockEncoding<'a>, FormatError> {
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
        let length = data_block.length().to_usize()?;
        let paging = geometry
            .paging()
            .map(|paging| {
                Ok::<_, FormatError>(CheckedPaging {
                    pages: paging.pages().to_usize()?,
                    bitmap_len: paging.pages().div_ceil(u64::from(u8::BITS)).to_usize()?,
                    page_entries: paging.page_entries().to_usize()?,
                })
            })
            .transpose()?;
        Ok(FixedArrayDataBlockEncoding {
            header: header.start(),
            geometry,
            paging,
            slots,
            length,
        })
    }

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
        let header_encoding = self.header_encoding();
        let data_block_encoding = self.data_block_encoding(slots)?;
        Ok([
            (header.start(), encode_to_vec(&header_encoding)?),
            (data_block.start(), encode_to_vec(&data_block_encoding)?),
        ])
    }

    /// Serializes the version 0 header with the placed data-block address and its checksum.
    ///
    /// The caller obtains both blocks from [`Self::serialize_blocks`] or emits an empty data
    /// block with [`Self::emit_empty_data_block`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if its buffer reservation fails. Placement and
    /// planning check the encoded address and entry count.
    pub fn serialize_header(&self) -> Result<Vec<u8>, FormatError> {
        encode_to_vec(&self.header_encoding())
    }
}

#[derive(Clone, Copy)]
struct CheckedPaging {
    pages: usize,
    bitmap_len: usize,
    page_entries: usize,
}

fn encode_to_vec(encoder: &impl Encode<Error = UnexpectedEof>) -> Result<Vec<u8>, FormatError> {
    let length = encoder.encoded_len();
    let mut bytes = emit::zeroed_output_buffer(length)?;
    let written = encoder.encode_into(&mut bytes)?;
    debug_assert_eq!(written, length);
    Ok(bytes)
}

fn write_data_block_prefix(
    output: &mut [u8],
    client_id: u8,
    header: StoredAddress,
    offsets: OffsetWidth,
) {
    let mut writer = SliceWriter::new(output);
    writer.write_bytes(&DATA_BLOCK_SIGNATURE);
    writer.write_byte(VERSION);
    writer.write_byte(client_id);
    writer.write_uint_le(header.get(), usize::from(offsets.get()));
    debug_assert!(writer.remaining.is_empty());
}

struct SliceWriter<'a> {
    remaining: &'a mut [u8],
}

impl<'a> SliceWriter<'a> {
    fn new(output: &'a mut [u8]) -> Self {
        Self { remaining: output }
    }

    fn write_byte(&mut self, byte: u8) {
        self.write_bytes(&[byte]);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        let (head, tail) = mem::take(&mut self.remaining).split_at_mut(bytes.len());
        head.copy_from_slice(bytes);
        self.remaining = tail;
    }

    fn write_uint_le(&mut self, value: u64, width: usize) {
        self.write_bytes(&value.to_le_bytes()[..width]);
    }
}

const BITS_PER_BYTE: usize = u8::BITS as usize;

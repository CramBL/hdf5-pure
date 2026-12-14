//! Decoded wire representations of Data Layout messages.

use alloc::vec::Vec;
use core::ops::Range;

use super::layout::{
    self, BTreeV2IndexParameters, CHUNK_INDEX_BTREE_V2, CHUNK_INDEX_EXTENSIBLE_ARRAY,
    CHUNK_INDEX_FIXED_ARRAY, CHUNK_INDEX_IMPLICIT, CHUNK_INDEX_SINGLE_CHUNK, COMPACT_DATA_OFFSET,
    ChunkDimensionWidth, ChunkIndexFields, ChunkIndexLayout, ChunkedLayoutFlags,
    EXTENSIBLE_ARRAY_INFO_LEN, FilteredSingleChunk, IndexAddressField, LAYOUT_CLASS_CHUNKED,
    LAYOUT_CLASS_COMPACT, LAYOUT_CLASS_CONTIGUOUS, LAYOUT_CLASS_VIRTUAL, LAYOUT_PROPERTIES_OFFSET,
    LayoutVersion, SingleChunkField,
};
use crate::address::{DecodedRelativeAddress, RelativeAddress};
use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::extensible_array::ExtensibleArrayCreationParameters;
use crate::width::{FormatWidths, OffsetWidth};

/// A decoded version 3 or version 4 compact, contiguous, or chunked data layout message.
///
/// Decodes through [`DecodePrefix`] and [`DecodeFrame`] with [`FormatWidths`] as context,
/// retaining the message version and any chunked layout wire metadata alongside the
/// storage layout. Rejects version 4 virtual layout messages with
/// [`FormatError::UnsupportedVirtualLayout`]. Use [`layout::DataLayout::inspect_prefix`] or
/// [`layout::DataLayout::inspect_body`] to recognize them.
#[derive(Clone, Debug, PartialEq)]
pub struct DataLayout {
    version: LayoutVersion,
    storage: LayoutStorage,
}

impl DataLayout {
    /// Returns the decoded message version.
    pub const fn version(&self) -> LayoutVersion {
        self.version
    }

    /// Returns the chunked layout details, or `None` for compact and contiguous layouts.
    pub fn chunked(&self) -> Option<&ChunkedLayout> {
        match &self.storage {
            LayoutStorage::Chunked(chunked) => Some(chunked),
            LayoutStorage::Compact { .. } | LayoutStorage::Contiguous { .. } => None,
        }
    }

    /// Returns the byte range of inline data within the message body for a compact layout,
    /// or `None` for other storage classes.
    pub fn compact_data_range(&self) -> Option<Range<usize>> {
        match &self.storage {
            LayoutStorage::Compact { data } => {
                Some(COMPACT_DATA_OFFSET..COMPACT_DATA_OFFSET + data.len())
            }
            LayoutStorage::Contiguous { .. } | LayoutStorage::Chunked(_) => None,
        }
    }

    /// Returns the writable chunk-index reference fields for a version 4 Single Chunk,
    /// Fixed Array, or Extensible Array layout, or `None` otherwise.
    pub fn index_fields(&self) -> Option<&ChunkIndexFields> {
        self.chunked().and_then(ChunkedLayout::index_fields)
    }

    /// Converts this decoded layout into a [`layout::DataLayout`], cloning any owned buffers.
    pub fn to_layout(&self) -> layout::DataLayout {
        match &self.storage {
            LayoutStorage::Compact { data } => layout::DataLayout::Compact { data: data.clone() },
            LayoutStorage::Contiguous { address, size } => layout::DataLayout::Contiguous {
                address: *address,
                size: *size,
            },
            LayoutStorage::Chunked(chunked) => layout::DataLayout::Chunked {
                flags: chunked.flags,
                chunk_dimensions: chunked.chunk_dimensions.clone(),
                index: chunked.index,
            },
        }
    }

    /// Consumes this decoded layout and returns its [`layout::DataLayout`].
    pub fn into_layout(self) -> layout::DataLayout {
        self.into_parts().0
    }

    /// Consumes this decoded layout and returns its [`layout::DataLayout`] and any writable
    /// chunk-index reference fields.
    pub fn into_parts(self) -> (layout::DataLayout, Option<ChunkIndexFields>) {
        match self.storage {
            LayoutStorage::Compact { data } => (layout::DataLayout::Compact { data }, None),
            LayoutStorage::Contiguous { address, size } => {
                (layout::DataLayout::Contiguous { address, size }, None)
            }
            LayoutStorage::Chunked(ChunkedLayout {
                flags,
                chunk_dimensions,
                index,
                index_fields,
                ..
            }) => (
                layout::DataLayout::Chunked {
                    flags,
                    chunk_dimensions,
                    index,
                },
                index_fields,
            ),
        }
    }
}

impl DecodePrefix<'_> for DataLayout {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a compact, contiguous, or chunked layout message at the start of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLayoutVersion`] if the version byte is neither 3 nor 4,
    /// [`FormatError::UnsupportedVirtualLayout`] if the message is a version 4 virtual layout,
    /// [`FormatError::InvalidLayoutClass`] if the class byte is outside the storage classes that
    /// version defines, [`FormatError::InvalidChunkIndexType`] if a version 4 chunked message
    /// stores an indexing type outside 1 to 5, [`FormatError::InvalidChunkGeometry`] if a version 4
    /// chunked message stores a dimension encoding length outside 1 to 8 bytes,
    /// [`FormatError::InvalidExtensibleArrayGeometry`] if Extensible Array creation parameters
    /// are outside the supported block and page geometry, or [`FormatError::UnexpectedEof`] if
    /// `input` ends inside a field.
    fn decode_prefix(input: &[u8], widths: FormatWidths) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let [raw_version, layout_class] = cursor.array::<LAYOUT_PROPERTIES_OFFSET>()?;
        let version = LayoutVersion::try_from(raw_version)?;
        let storage = match (version, layout_class) {
            (_, LAYOUT_CLASS_COMPACT) => decode_compact(&mut cursor)?,
            (_, LAYOUT_CLASS_CONTIGUOUS) => decode_contiguous(&mut cursor, widths)?,
            (LayoutVersion::Three, LAYOUT_CLASS_CHUNKED) => {
                LayoutStorage::Chunked(decode_v3_chunked(&mut cursor, widths.offsets)?)
            }
            (LayoutVersion::Four, LAYOUT_CLASS_CHUNKED) => {
                LayoutStorage::Chunked(decode_v4_chunked(&mut cursor, widths)?)
            }
            (LayoutVersion::Four, LAYOUT_CLASS_VIRTUAL) => {
                return Err(FormatError::UnsupportedVirtualLayout);
            }
            (_, other) => return Err(FormatError::InvalidLayoutClass(other)),
        };
        Ok(Parsed::from_cursor(Self { version, storage }, &cursor))
    }
}

impl DecodeFrame<'_> for DataLayout {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a compact, contiguous, or chunked layout message that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the message in `frame`.
    fn decode_frame(frame: &[u8], widths: FormatWidths) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, widths)?)
    }
}

impl Sealed for DataLayout {}

#[derive(Clone, Debug, PartialEq)]
enum LayoutStorage {
    Compact {
        data: Vec<u8>,
    },
    Contiguous {
        address: Option<RelativeAddress>,
        size: u64,
    },
    Chunked(ChunkedLayout),
}

/// Decoded properties of a version 3 or version 4 chunked data layout message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChunkedLayout {
    flags: ChunkedLayoutFlags,
    dimension_width: ChunkDimensionWidth,
    chunk_dimensions: Vec<u64>,
    index: ChunkIndexLayout,
    index_parameters: ChunkIndexParameters,
    index_fields: Option<ChunkIndexFields>,
}

impl ChunkedLayout {
    /// Returns the chunked layout feature flags, or [`ChunkedLayoutFlags::NONE`] for a
    /// version 3 message.
    pub const fn flags(&self) -> ChunkedLayoutFlags {
        self.flags
    }

    /// Returns the encoded byte width of each chunk dimension, always
    /// [`ChunkDimensionWidth::FOUR`] for a version 3 message.
    pub const fn dimension_width(&self) -> ChunkDimensionWidth {
        self.dimension_width
    }

    /// Returns the chunk dimension sizes followed by the element size in bytes.
    pub fn chunk_dimensions(&self) -> &[u64] {
        &self.chunk_dimensions
    }

    /// Returns the chunk indexing type and its stored address.
    pub const fn index(&self) -> ChunkIndexLayout {
        self.index
    }

    /// Returns the index-specific parameters decoded from the message.
    pub const fn index_parameters(&self) -> ChunkIndexParameters {
        self.index_parameters
    }

    /// Returns the writable chunk-index reference fields for a version 4 Single Chunk,
    /// Fixed Array, or Extensible Array index, or `None` otherwise.
    pub fn index_fields(&self) -> Option<&ChunkIndexFields> {
        self.index_fields.as_ref()
    }
}

/// Index-specific parameters stored in a chunked data layout message.
///
/// Defined in the Indexing Type Information tables of "The Data Layout Message" in the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkIndexParameters {
    /// Version 3 B-tree v1 index, which has only a root address.
    BTreeV1,
    /// Version 4 Single Chunk index. Any filtered size and mask are stored in
    /// [`ChunkIndexLayout::SingleChunk`].
    SingleChunk,
    /// Version 4 Implicit index, which has only a base address.
    Implicit,
    /// Version 4 Fixed Array index parameters.
    FixedArray {
        /// Base-2 logarithm of the maximum number of elements in a data block page.
        page_bits: u8,
    },
    /// Version 4 Extensible Array index parameters.
    ExtensibleArray {
        /// Checked creation parameters stored ahead of the Extensible Array header address.
        creation: ExtensibleArrayCreationParameters,
    },
    /// Version 4 B-tree v2 index parameters.
    BTreeV2(BTreeV2IndexParameters),
}

fn decode_compact(cursor: &mut ByteCursor<'_>) -> Result<LayoutStorage, FormatError> {
    let data_size = usize::from(cursor.u16()?);
    let data = cursor.take(data_size)?.to_vec();
    Ok(LayoutStorage::Compact { data })
}

fn decode_contiguous(
    cursor: &mut ByteCursor<'_>,
    widths: FormatWidths,
) -> Result<LayoutStorage, FormatError> {
    let address = read_optional_address(cursor, widths.offsets)?;
    let size = cursor.length(widths.lengths)?;
    Ok(LayoutStorage::Contiguous { address, size })
}

fn decode_v3_chunked(
    cursor: &mut ByteCursor<'_>,
    offsets: OffsetWidth,
) -> Result<ChunkedLayout, FormatError> {
    let dimensionality = usize::from(cursor.u8()?);
    let address = read_optional_address(cursor, offsets)?;
    let raw_dimensions = cursor.take_arrays::<4>(dimensionality)?;
    let chunk_dimensions = raw_dimensions
        .iter()
        .map(|bytes| u64::from(u32::from_le_bytes(*bytes)))
        .collect();
    Ok(ChunkedLayout {
        flags: ChunkedLayoutFlags::NONE,
        dimension_width: ChunkDimensionWidth::FOUR,
        chunk_dimensions,
        index: ChunkIndexLayout::BTreeV1 { address },
        index_parameters: ChunkIndexParameters::BTreeV1,
        index_fields: None,
    })
}

fn decode_v4_chunked(
    cursor: &mut ByteCursor<'_>,
    widths: FormatWidths,
) -> Result<ChunkedLayout, FormatError> {
    let [raw_flags, raw_dimensionality, raw_dimension_width] = cursor.array::<3>()?;
    let flags = ChunkedLayoutFlags::new(raw_flags);
    let dimensionality = usize::from(raw_dimensionality);
    let dimension_width = ChunkDimensionWidth::try_from(raw_dimension_width)?;
    let width = dimension_width.as_usize();
    let raw_dimensions = cursor.take(dimensionality * width)?;
    let mut chunk_dimensions = Vec::with_capacity(dimensionality);
    for chunk in raw_dimensions.chunks_exact(width) {
        let mut encoded = [0; 8];
        encoded[..width].copy_from_slice(chunk);
        chunk_dimensions.push(u64::from_le_bytes(encoded));
    }
    let (index, index_parameters, index_fields) = decode_v4_chunk_index(cursor, flags, widths)?;
    Ok(ChunkedLayout {
        flags,
        dimension_width,
        chunk_dimensions,
        index,
        index_parameters,
        index_fields,
    })
}

fn decode_v4_chunk_index(
    cursor: &mut ByteCursor<'_>,
    flags: ChunkedLayoutFlags,
    widths: FormatWidths,
) -> Result<
    (
        ChunkIndexLayout,
        ChunkIndexParameters,
        Option<ChunkIndexFields>,
    ),
    FormatError,
> {
    let index_type = cursor.u8()?;
    match index_type {
        CHUNK_INDEX_SINGLE_CHUNK => {
            let field_start = cursor.position();
            let filtered = if flags.single_index_with_filter() {
                let filtered_size = cursor.length(widths.lengths)?;
                let filter_mask = cursor.u32()?;
                Some(FilteredSingleChunk {
                    filtered_size,
                    filter_mask,
                })
            } else {
                None
            };
            let address = read_optional_address(cursor, widths.offsets)?;
            let field_end = cursor.position();
            Ok((
                ChunkIndexLayout::SingleChunk { filtered, address },
                ChunkIndexParameters::SingleChunk,
                Some(ChunkIndexFields::SingleChunk(SingleChunkField {
                    range: field_start..field_end,
                    widths,
                    filtered: filtered.is_some(),
                })),
            ))
        }
        CHUNK_INDEX_IMPLICIT => {
            let address = read_optional_address(cursor, widths.offsets)?;
            Ok((
                ChunkIndexLayout::Implicit { address },
                ChunkIndexParameters::Implicit,
                None,
            ))
        }
        CHUNK_INDEX_FIXED_ARRAY => {
            let page_bits = cursor.u8()?;
            let (address, address_field) = read_index_address_field(cursor, widths.offsets)?;
            Ok((
                ChunkIndexLayout::FixedArray { address },
                ChunkIndexParameters::FixedArray { page_bits },
                Some(ChunkIndexFields::FixedArray {
                    page_bits,
                    address: address_field,
                }),
            ))
        }
        CHUNK_INDEX_EXTENSIBLE_ARRAY => {
            let creation_bytes = cursor.take_array::<EXTENSIBLE_ARRAY_INFO_LEN>()?;
            let creation = ExtensibleArrayCreationParameters::parse(creation_bytes)?;
            let (address, address_field) = read_index_address_field(cursor, widths.offsets)?;
            Ok((
                ChunkIndexLayout::ExtensibleArray { creation, address },
                ChunkIndexParameters::ExtensibleArray { creation },
                Some(ChunkIndexFields::ExtensibleArray(address_field)),
            ))
        }
        CHUNK_INDEX_BTREE_V2 => {
            let node_size = cursor.u32()?;
            let split_percent = cursor.u8()?;
            let merge_percent = cursor.u8()?;
            let address = read_optional_address(cursor, widths.offsets)?;
            Ok((
                ChunkIndexLayout::BTreeV2 { address },
                ChunkIndexParameters::BTreeV2(BTreeV2IndexParameters {
                    node_size,
                    split_percent,
                    merge_percent,
                }),
                None,
            ))
        }
        other => Err(FormatError::InvalidChunkIndexType(other)),
    }
}

fn read_optional_address(
    cursor: &mut ByteCursor<'_>,
    offsets: OffsetWidth,
) -> Result<Option<RelativeAddress>, FormatError> {
    Ok(match cursor.decoded_address(offsets)? {
        DecodedRelativeAddress::Defined(address) => Some(address),
        DecodedRelativeAddress::Undefined => None,
    })
}

fn read_index_address_field(
    cursor: &mut ByteCursor<'_>,
    offsets: OffsetWidth,
) -> Result<(Option<RelativeAddress>, IndexAddressField), FormatError> {
    let start = cursor.position();
    let address = read_optional_address(cursor, offsets)?;
    let end = cursor.position();
    Ok((
        address,
        IndexAddressField {
            range: start..end,
            offsets,
        },
    ))
}

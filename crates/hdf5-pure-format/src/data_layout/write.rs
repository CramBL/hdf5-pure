use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use super::layout::{
    BTREE_V2_INFO_LEN, BTreeV2IndexParameters, CHUNK_INDEX_BTREE_V2, CHUNK_INDEX_EXTENSIBLE_ARRAY,
    CHUNK_INDEX_FIXED_ARRAY, CHUNK_INDEX_IMPLICIT, CHUNK_INDEX_SINGLE_CHUNK, CHUNKED_V4_HEADER_LEN,
    COMPACT_DATA_OFFSET, ChunkDimensionWidth, ChunkIndexFields, ChunkedLayoutFlags,
    EXTENSIBLE_ARRAY_INFO_LEN, FILTER_MASK_LEN, FIXED_ARRAY_INFO_LEN, FilteredSingleChunk,
    IndexAddressField, LAYOUT_CLASS_CHUNKED, LAYOUT_CLASS_COMPACT, LAYOUT_CLASS_CONTIGUOUS,
    LAYOUT_PROPERTIES_OFFSET, LayoutVersion, MAX_INDEX_REFERENCE_LEN, SingleChunkField,
};
use crate::address::{DecodedStoredAddress, StoredAddress};
use crate::bytes::{self, UnexpectedEof};
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::extensible_array::ExtensibleArrayCreationParameters;
use crate::message_type::MessageType;
use crate::width::{FormatWidths, OffsetWidth};

/// A checked data layout message body ready to encode.
///
/// Constructors check lengths, addresses, chunk dimensions, and index parameters up front and
/// retain the exact encoded size. A caller encodes the body through [`Encode`],
/// [`HeaderMessage::new`][message], [`Self::write_into`], or
/// [`Self::to_bytes`].
///
/// The message body is defined in "The Data Layout Message" of the
/// [format specification, version 4.0][spec].
///
/// # Examples
///
/// Writes a version 4 contiguous layout message into a bounded slice:
///
/// ```
/// use hdf5_pure_core::StoredAddress;
/// use hdf5_pure_core::__private::StoredAddressExt;
/// use hdf5_pure_format::{__private as format, FormatError};
///
/// let widths = format::FormatWidths::from_sizes(4, 2)?;
/// let prepared = format::PreparedDataLayout::contiguous(
///     format::LayoutVersion::Four,
///     Some(StoredAddress::new(0x1000)),
///     256,
///     widths,
/// )?;
/// let mut output = [0xff; 9];
/// let written = prepared.write_into(&mut output)?;
///
/// assert_eq!(written, prepared.encoded_size());
/// assert_eq!(output, [4, 1, 0x00, 0x10, 0x00, 0x00, 0x00, 0x01, 0xff]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [message]: crate::object_header::v2::HeaderMessage::new
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedDataLayout<'a> {
    version: LayoutVersion,
    storage: PreparedLayoutStorage<'a>,
    len: usize,
}

impl<'a> PreparedDataLayout<'a> {
    /// Prepares a compact data layout message that borrows `data` as its inline payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if the encoded message exceeds
    /// [`OBJECT_HEADER_MESSAGE_MAX`].
    pub fn compact(version: LayoutVersion, data: &'a [u8]) -> Result<Self, FormatError> {
        let len = COMPACT_DATA_OFFSET.saturating_add(data.len());
        if len > OBJECT_HEADER_MESSAGE_MAX {
            return Err(FormatError::ObjectHeaderMessageTooLarge {
                message_type: MessageType::DATA_LAYOUT.to_u16(),
                size: len,
            });
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the data is shorter than the message, which the check above bounds to the \
                      2-byte message size field"
        )]
        let data_size = data.len() as u16;
        Ok(Self {
            version,
            storage: PreparedLayoutStorage::Compact { data_size, data },
            len,
        })
    }

    /// Prepares a contiguous data layout message for `size` bytes at `address`.
    ///
    /// An `address` of `None` encodes the undefined address for `widths.offsets`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if a defined `address` exceeds `widths.offsets`,
    /// [`FormatError::DefinedAddressIsUndefined`] if a defined `address` equals the undefined
    /// address for `widths.offsets`, or [`FormatError::LengthTooLarge`] if `size` exceeds
    /// `widths.lengths`.
    pub fn contiguous(
        version: LayoutVersion,
        address: Option<StoredAddress>,
        size: u64,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        let address = check_optional_address(address, widths.offsets)?;
        bytes::require_length(size, widths.lengths)?;
        let len = LAYOUT_PROPERTIES_OFFSET
            + usize::from(widths.offsets.get())
            + usize::from(widths.lengths.get());
        Ok(Self {
            version,
            storage: PreparedLayoutStorage::Contiguous {
                address,
                size,
                widths,
            },
            len,
        })
    }

    /// Prepares a version 4 chunked data layout message for `chunk_dims` elements of
    /// `element_size` bytes.
    ///
    /// Encodes every chunk dimension and `element_size` in the narrowest [`ChunkDimensionWidth`]
    /// that represents the largest of them. Stores `flags` with
    /// [`SINGLE_INDEX_WITH_FILTER`][super::layout::SINGLE_INDEX_WITH_FILTER] set
    /// when `index` is a filtered Single Chunk index and clear otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_dims` is empty, has more than 254
    /// dimensions, or contains zero, if `element_size` is zero, or if `index` is
    /// [`ChunkIndexV4::BTreeV2`] with a zero node size or a split or merge percent outside
    /// `1..=100`. Returns [`FormatError::InvalidFixedArrayGeometry`] if `index` is
    /// [`ChunkIndexV4::FixedArray`] with `page_bits` of 64 or more,
    /// [`FormatError::LengthTooLarge`] if `index` is a filtered [`ChunkIndexV4::SingleChunk`]
    /// whose `filtered_size` exceeds `widths.lengths`, or [`FormatError::AddressTooLarge`] or
    /// [`FormatError::DefinedAddressIsUndefined`] if a defined index address does not fit
    /// `widths.offsets` or equals its undefined address.
    pub fn chunked(
        flags: ChunkedLayoutFlags,
        chunk_dims: &'a [u32],
        element_size: u32,
        index: ChunkIndexV4,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        if chunk_dims.is_empty() {
            return Err(FormatError::InvalidChunkGeometry(
                "chunked layout requires at least one chunk dimension",
            ));
        }
        let dimensionality: u8 = chunk_dims
            .len()
            .checked_add(1)
            .and_then(|count| u8::try_from(count).ok())
            .ok_or(FormatError::InvalidChunkGeometry(
                "a chunked layout message stores at most 254 chunk dimensions",
            ))?;
        if chunk_dims.contains(&0) {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk dimensions must be nonzero",
            ));
        }
        if element_size == 0 {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk element size must be nonzero",
            ));
        }
        let max_dim = chunk_dims.iter().copied().fold(element_size, u32::max);
        let dimension_width = ChunkDimensionWidth::smallest_for(u64::from(max_dim));
        Self::prepare_chunked_v4(
            flags,
            dimensionality,
            dimension_width,
            PreparedChunkDimensions::SpatialAndElement {
                spatial: chunk_dims,
                element_size,
            },
            index,
            widths,
        )
    }

    /// Prepares a version 4 chunked data layout message from `chunk_dimensions`, which ends with
    /// the element size in bytes.
    ///
    /// Encodes each entry in `dimension_width`, or in the narrowest [`ChunkDimensionWidth`] that
    /// represents the largest entry when `dimension_width` is `None`. Stores `flags` with
    /// [`SINGLE_INDEX_WITH_FILTER`][super::layout::SINGLE_INDEX_WITH_FILTER] set when `index` is a
    /// filtered Single Chunk index and clear otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_dimensions` has fewer than 2 or
    /// more than 255 entries, contains zero, or has an entry that exceeds `dimension_width`, or
    /// if `index` is [`ChunkIndexV4::BTreeV2`] with a zero node size or a split or merge percent
    /// outside `1..=100`. Returns [`FormatError::InvalidFixedArrayGeometry`] if `index` is
    /// [`ChunkIndexV4::FixedArray`] with `page_bits` of 64 or more,
    /// [`FormatError::LengthTooLarge`] if `index` is a filtered [`ChunkIndexV4::SingleChunk`]
    /// whose `filtered_size` exceeds `widths.lengths`, or [`FormatError::AddressTooLarge`] or
    /// [`FormatError::DefinedAddressIsUndefined`] if a defined index address does not fit
    /// `widths.offsets` or equals its undefined address.
    pub fn chunked_v4(
        flags: ChunkedLayoutFlags,
        chunk_dimensions: &'a [u64],
        dimension_width: Option<ChunkDimensionWidth>,
        index: ChunkIndexV4,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        if chunk_dimensions.len() < 2 {
            return Err(FormatError::InvalidChunkGeometry(
                "chunked layout requires at least one chunk dimension and an element size",
            ));
        }
        let dimensionality: u8 = chunk_dimensions.len().narrow_or_else(|| {
            FormatError::InvalidChunkGeometry(
                "a chunked layout message stores at most 255 dimension entries",
            )
        })?;
        if chunk_dimensions.contains(&0) {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk dimensions must be nonzero",
            ));
        }
        let max_dim = chunk_dimensions.iter().copied().fold(0_u64, u64::max);
        let dimension_width = match dimension_width {
            Some(width) => {
                if !width.holds(max_dim) {
                    return Err(FormatError::InvalidChunkGeometry(
                        "chunk dimension exceeds the selected dimension encoding width",
                    ));
                }
                width
            }
            None => ChunkDimensionWidth::smallest_for(max_dim),
        };
        Self::prepare_chunked_v4(
            flags,
            dimensionality,
            dimension_width,
            PreparedChunkDimensions::Dimensions(chunk_dimensions),
            index,
            widths,
        )
    }

    /// Returns the message version.
    pub const fn version(&self) -> LayoutVersion {
        self.version
    }

    /// Returns the exact message body length in bytes.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Returns the byte range of inline data within the encoded message body for a compact
    /// layout, or `None` for other storage classes.
    pub fn compact_data_range(&self) -> Option<Range<usize>> {
        match self.storage {
            PreparedLayoutStorage::Compact { data, .. } => {
                Some(COMPACT_DATA_OFFSET..COMPACT_DATA_OFFSET + data.len())
            }
            _ => None,
        }
    }

    /// Returns the writable chunk-index reference fields for a version 4 Single Chunk,
    /// Fixed Array, or Extensible Array layout, or `None` otherwise.
    pub fn index_fields(&self) -> Option<ChunkIndexFields> {
        let PreparedLayoutStorage::ChunkedV4 {
            dimensionality,
            dimension_width,
            index,
            widths,
            ..
        } = self.storage
        else {
            return None;
        };
        let info_start =
            CHUNKED_V4_HEADER_LEN + usize::from(dimensionality) * dimension_width.as_usize() + 1;
        match index {
            PreparedChunkIndexV4::SingleChunk { filtered, .. } => {
                Some(ChunkIndexFields::SingleChunk(SingleChunkField {
                    range: info_start..self.len,
                    widths,
                    filtered: filtered.is_some(),
                }))
            }
            PreparedChunkIndexV4::FixedArray { page_bits, .. } => {
                let address_start = info_start + FIXED_ARRAY_INFO_LEN;
                Some(ChunkIndexFields::FixedArray {
                    page_bits,
                    address: IndexAddressField {
                        range: address_start..self.len,
                        offsets: widths.offsets,
                    },
                })
            }
            PreparedChunkIndexV4::ExtensibleArray { .. } => {
                let address_start = info_start + EXTENSIBLE_ARRAY_INFO_LEN;
                Some(ChunkIndexFields::ExtensibleArray(IndexAddressField {
                    range: address_start..self.len,
                    offsets: widths.offsets,
                }))
            }
            PreparedChunkIndexV4::Implicit { .. } | PreparedChunkIndexV4::BTreeV2 { .. } => None,
        }
    }

    /// Writes the message body at the start of `output` and returns the number of bytes written.
    ///
    /// Leaves bytes after the body unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than [`Self::encoded_size`],
    /// leaving `output` unchanged.
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        Ok(self.encode_into(output)?)
    }

    /// Encodes the message body into a newly allocated vector of [`Self::encoded_size`] bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut output = vec![0; self.encoded_len()];
        assert_eq!(
            self.encode_into(&mut output),
            Ok(self.encoded_len()),
            "allocated output matches the prepared layout length"
        );
        output
    }

    fn prepare_chunked_v4(
        flags: ChunkedLayoutFlags,
        dimensionality: u8,
        dimension_width: ChunkDimensionWidth,
        dimensions: PreparedChunkDimensions<'a>,
        index: ChunkIndexV4,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        const {
            let max_len =
                CHUNKED_V4_HEADER_LEN + (u8::MAX as usize) * 8 + 1 + MAX_INDEX_REFERENCE_LEN;
            assert!(max_len <= OBJECT_HEADER_MESSAGE_MAX);
        };
        let stored_flags = flags.stored_with_v4(index);
        let (prepared_index, index_info_len) = index.prepare(widths)?;
        let len = CHUNKED_V4_HEADER_LEN
            + usize::from(dimensionality) * dimension_width.as_usize()
            + 1
            + index_info_len
            + usize::from(widths.offsets.get());
        Ok(Self {
            version: LayoutVersion::Four,
            storage: PreparedLayoutStorage::ChunkedV4 {
                flags: stored_flags,
                dimensionality,
                dimension_width,
                dimensions,
                index: prepared_index,
                widths,
            },
            len,
        })
    }
}

impl Encode for PreparedDataLayout<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let available = output.len();
        let target = output
            .get_mut(..self.len)
            .ok_or_else(|| UnexpectedEof::new(self.len, available))?;
        let mut writer = SliceWriter::new(target);
        writer.write_byte(self.version.get());
        match &self.storage {
            PreparedLayoutStorage::Compact { data_size, data } => {
                writer.write_byte(LAYOUT_CLASS_COMPACT);
                writer.write_bytes(&data_size.to_le_bytes());
                writer.write_bytes(data);
            }
            PreparedLayoutStorage::Contiguous {
                address,
                size,
                widths,
            } => {
                writer.write_byte(LAYOUT_CLASS_CONTIGUOUS);
                writer.write_width(address.get(), usize::from(widths.offsets.get()));
                writer.write_width(*size, usize::from(widths.lengths.get()));
            }
            PreparedLayoutStorage::ChunkedV4 {
                flags,
                dimensionality,
                dimension_width,
                dimensions,
                index,
                widths,
            } => {
                writer.write_byte(LAYOUT_CLASS_CHUNKED);
                writer.write_byte(*flags);
                writer.write_byte(*dimensionality);
                writer.write_byte(dimension_width.get());
                dimensions.write_into(&mut writer, *dimension_width);
                index.write_into(&mut writer, *widths);
            }
        }
        debug_assert!(writer.is_empty());
        Ok(self.len)
    }
}

impl Sealed for PreparedDataLayout<'_> {}

/// The chunk indexing type, its parameters, and its optional address for a version 4 chunked
/// data layout message.
///
/// An `address` of `None` encodes the undefined address. The five indexing types are defined in
/// "The Data Layout Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkIndexV4 {
    /// The dataset fits in one chunk.
    SingleChunk {
        /// The chunk's stored size and filter mask, or `None` for an unfiltered chunk.
        filtered: Option<FilteredSingleChunk>,
        /// Base-relative address of the chunk, or `None` if unallocated.
        address: Option<StoredAddress>,
    },
    /// The chunks occupy one contiguous array in coordinate order.
    Implicit {
        /// Base-relative address of the chunk array, or `None` if unallocated.
        address: Option<StoredAddress>,
    },
    /// Fixed Array index for a dataspace of fixed maximum dimensions.
    FixedArray {
        /// Base-2 logarithm of the maximum number of elements in a data block page. Must be less
        /// than 64.
        page_bits: u8,
        /// Base-relative address of the Fixed Array header, or `None` if unallocated.
        address: Option<StoredAddress>,
    },
    /// Extensible Array index for a dataspace with one unlimited dimension.
    ExtensibleArray {
        /// Creation parameters stored ahead of the Extensible Array header address.
        creation: ExtensibleArrayCreationParameters,
        /// Base-relative address of the Extensible Array header, or `None` if unallocated.
        address: Option<StoredAddress>,
    },
    /// Version 2 B-tree index for a dataspace with multiple unlimited dimensions.
    BTreeV2 {
        /// Node size and split and merge percentages stored ahead of the B-tree header address.
        parameters: BTreeV2IndexParameters,
        /// Base-relative address of the B-tree header, or `None` if unallocated.
        address: Option<StoredAddress>,
    },
}

impl ChunkIndexV4 {
    fn prepare(self, widths: FormatWidths) -> Result<(PreparedChunkIndexV4, usize), FormatError> {
        match self {
            Self::SingleChunk { filtered, address } => {
                let info_len = if let Some(FilteredSingleChunk { filtered_size, .. }) = filtered {
                    bytes::require_length(filtered_size, widths.lengths)?;
                    usize::from(widths.lengths.get()) + FILTER_MASK_LEN
                } else {
                    0
                };
                let address = check_optional_address(address, widths.offsets)?;
                Ok((
                    PreparedChunkIndexV4::SingleChunk { filtered, address },
                    info_len,
                ))
            }
            Self::Implicit { address } => {
                let address = check_optional_address(address, widths.offsets)?;
                Ok((PreparedChunkIndexV4::Implicit { address }, 0))
            }
            Self::FixedArray { page_bits, address } => {
                if page_bits >= 64 {
                    return Err(FormatError::InvalidFixedArrayGeometry);
                }
                let address = check_optional_address(address, widths.offsets)?;
                Ok((
                    PreparedChunkIndexV4::FixedArray { page_bits, address },
                    FIXED_ARRAY_INFO_LEN,
                ))
            }
            Self::ExtensibleArray { creation, address } => {
                let address = check_optional_address(address, widths.offsets)?;
                Ok((
                    PreparedChunkIndexV4::ExtensibleArray { creation, address },
                    EXTENSIBLE_ARRAY_INFO_LEN,
                ))
            }
            Self::BTreeV2 {
                parameters:
                    parameters @ BTreeV2IndexParameters {
                        node_size,
                        split_percent,
                        merge_percent,
                    },
                address,
            } => {
                if node_size == 0
                    || split_percent == 0
                    || split_percent > 100
                    || merge_percent == 0
                    || merge_percent > 100
                {
                    return Err(FormatError::InvalidChunkGeometry(
                        "invalid B-tree v2 chunk index parameters",
                    ));
                }
                let address = check_optional_address(address, widths.offsets)?;
                Ok((
                    PreparedChunkIndexV4::BTreeV2 {
                        parameters,
                        address,
                    },
                    BTREE_V2_INFO_LEN,
                ))
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum PreparedLayoutStorage<'a> {
    Compact {
        data_size: u16,
        data: &'a [u8],
    },
    Contiguous {
        address: StoredAddress,
        size: u64,
        widths: FormatWidths,
    },
    ChunkedV4 {
        flags: u8,
        dimensionality: u8,
        dimension_width: ChunkDimensionWidth,
        dimensions: PreparedChunkDimensions<'a>,
        index: PreparedChunkIndexV4,
        widths: FormatWidths,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PreparedChunkDimensions<'a> {
    Dimensions(&'a [u64]),
    SpatialAndElement {
        spatial: &'a [u32],
        element_size: u32,
    },
}

impl PreparedChunkDimensions<'_> {
    fn write_into(self, writer: &mut SliceWriter<'_>, width: ChunkDimensionWidth) {
        let dim_width = width.as_usize();
        match self {
            Self::Dimensions(dims) => {
                for &dim in dims {
                    writer.write_width(dim, dim_width);
                }
            }
            Self::SpatialAndElement {
                spatial,
                element_size,
            } => {
                for &dim in spatial {
                    writer.write_width(u64::from(dim), dim_width);
                }
                writer.write_width(u64::from(element_size), dim_width);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PreparedChunkIndexV4 {
    SingleChunk {
        filtered: Option<FilteredSingleChunk>,
        address: StoredAddress,
    },
    Implicit {
        address: StoredAddress,
    },
    FixedArray {
        page_bits: u8,
        address: StoredAddress,
    },
    ExtensibleArray {
        creation: ExtensibleArrayCreationParameters,
        address: StoredAddress,
    },
    BTreeV2 {
        parameters: BTreeV2IndexParameters,
        address: StoredAddress,
    },
}

impl PreparedChunkIndexV4 {
    fn write_into(self, writer: &mut SliceWriter<'_>, widths: FormatWidths) {
        let address = match self {
            Self::SingleChunk { filtered, address } => {
                writer.write_byte(CHUNK_INDEX_SINGLE_CHUNK);
                if let Some(FilteredSingleChunk {
                    filtered_size,
                    filter_mask,
                }) = filtered
                {
                    writer.write_width(filtered_size, usize::from(widths.lengths.get()));
                    writer.write_bytes(&filter_mask.to_le_bytes());
                }
                address
            }
            Self::Implicit { address } => {
                writer.write_byte(CHUNK_INDEX_IMPLICIT);
                address
            }
            Self::FixedArray { page_bits, address } => {
                writer.write_byte(CHUNK_INDEX_FIXED_ARRAY);
                writer.write_byte(page_bits);
                address
            }
            Self::ExtensibleArray { creation, address } => {
                writer.write_byte(CHUNK_INDEX_EXTENSIBLE_ARRAY);
                writer.write_bytes(&creation.encode());
                address
            }
            Self::BTreeV2 {
                parameters:
                    BTreeV2IndexParameters {
                        node_size,
                        split_percent,
                        merge_percent,
                    },
                address,
            } => {
                writer.write_byte(CHUNK_INDEX_BTREE_V2);
                writer.write_bytes(&node_size.to_le_bytes());
                writer.write_byte(split_percent);
                writer.write_byte(merge_percent);
                address
            }
        };
        writer.write_width(address.get(), usize::from(widths.offsets.get()));
    }
}

fn check_optional_address(
    address: Option<StoredAddress>,
    offsets: OffsetWidth,
) -> Result<StoredAddress, FormatError> {
    match address {
        Some(address) => DecodedStoredAddress::Defined(address),
        None => DecodedStoredAddress::Undefined,
    }
    .to_stored(offsets)
}

struct SliceWriter<'a> {
    remaining: &'a mut [u8],
}

impl<'a> SliceWriter<'a> {
    fn new(remaining: &'a mut [u8]) -> Self {
        Self { remaining }
    }

    fn write_byte(&mut self, byte: u8) {
        self.write_bytes(&[byte]);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        let remaining = core::mem::take(&mut self.remaining);
        let (head, tail) = remaining.split_at_mut(bytes.len());
        head.copy_from_slice(bytes);
        self.remaining = tail;
    }

    fn write_width(&mut self, value: u64, width: usize) {
        self.write_bytes(&value.to_le_bytes()[..width]);
    }

    fn is_empty(&self) -> bool {
        self.remaining.is_empty()
    }
}

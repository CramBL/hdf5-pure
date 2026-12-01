//! The Data Layout message (type 0x0008): a dataset's storage class and the
//! properties of that class.
//!
//! [`DecodedDataLayout`] decodes version 3 and version 4 compact, contiguous, and
//! chunked messages through [`DecodePrefix`] and [`DecodeFrame`].
//! [`DataLayout::inspect_prefix`] and [`DataLayout::inspect_body`] also separate
//! a version 4 virtual layout header from a complete decoded layout, while
//! [`DataLayout::parse`] returns a [`DataLayout`] directly.
//! [`PreparedDataLayout`] prepares version 3 and version 4 compact and contiguous
//! messages, and version 4 chunked messages, for encoding through [`Encode`], while
//! [`DataLayout::encode_compact`], [`DataLayout::encode_contiguous`], and
//! [`DataLayout::encode_chunked`] return the encoded body bytes directly. The
//! message is defined in "The Data Layout Message" of the
//! [format specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout

use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU8, NonZeroUsize};
use core::ops::Range;

#[cfg(test)]
use crate::address::StoredAddressExt;
use crate::address::{DecodedStoredAddress, StoredAddress};
use crate::bytes::{self, ByteCursor, UnexpectedEof};
use crate::chunk_record::ChunkRecord;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::extensible_array::ExtensibleArrayCreationParameters;
use crate::fixed_array::FIXED_ARRAY_PAGE_BITS;
use crate::message_type::MessageType;
use crate::object_header::{BorrowedBody, TypedBody};
use crate::width::{self, FormatWidths, LengthWidth, OffsetWidth};

/// Parsed HDF5 data layout message.
#[derive(Debug, Clone, PartialEq)]
pub enum DataLayout {
    /// Compact: data stored inline in the message.
    Compact {
        /// The inline raw data bytes.
        data: Vec<u8>,
    },
    /// Contiguous: data stored at a single address in the file.
    Contiguous {
        /// File address of the data, or `None` if undefined (all 0xFF).
        address: Option<StoredAddress>,
        /// Size of the data in bytes.
        size: u64,
    },
    /// Chunked: data stored in chunks located through a chunk index.
    Chunked {
        /// The chunked layout feature flags, from the message's Flags byte. A
        /// version 3 message has no such byte, and its layout holds
        /// [`ChunkedLayoutFlags::NONE`].
        flags: ChunkedLayoutFlags,
        /// Chunk dimension sizes, one per dataset dimension and then the
        /// element size in bytes.
        chunk_dimensions: Vec<u64>,
        /// The indexing type the message stores, and the address stored with it.
        index: ChunkIndexLayout,
    },
    /// Virtual dataset layout (v4 only).
    Virtual,
}

impl DataLayout {
    /// Parses a data layout message from its body.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidOffsetSize`] or [`FormatError::InvalidLengthSize`] if a width
    /// is not 2, 4, or 8, and otherwise returns the errors
    /// [`parse_with_widths`](Self::parse_with_widths) returns.
    pub fn parse(data: &[u8], offset_size: u8, length_size: u8) -> Result<DataLayout, FormatError> {
        Self::parse_with_widths(data, FormatWidths::from_sizes(offset_size, length_size)?)
    }

    /// Parses a data layout message using the file's validated format widths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLayoutVersion`] if the version byte is neither 3 nor 4,
    /// [`FormatError::InvalidLayoutClass`] if the class byte is outside the storage classes that
    /// version defines, [`FormatError::InvalidChunkIndexType`] if a version 4 chunked message
    /// stores an indexing type outside 1 to 5, [`FormatError::InvalidChunkGeometry`] if a version 4
    /// chunked message stores a dimension encoding length outside 1 to 8 bytes,
    /// [`FormatError::InvalidExtensibleArrayGeometry`] if Extensible Array creation parameters
    /// are outside the supported block and page geometry, or [`FormatError::UnexpectedEof`] if
    /// the message body ends inside a field.
    pub fn parse_with_widths(data: &[u8], widths: FormatWidths) -> Result<DataLayout, FormatError> {
        Self::parse_with_ea_address(data, widths).map(|(layout, _)| layout)
    }

    /// Parses a layout and locates its Extensible Array header-address field.
    ///
    /// The range is relative to `data` and includes the field when its address is undefined.
    /// Returns `None` for other layouts and chunk index types.
    ///
    /// # Errors
    ///
    /// Returns the layout errors described by [`parse_with_widths`](Self::parse_with_widths).
    pub fn parse_with_ea_address(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<(DataLayout, Option<Range<usize>>), FormatError> {
        Self::parse_with_index_fields(data, widths).map(|(layout, fields)| {
            let address = match fields {
                Some(ChunkIndexFields::ExtensibleArray(field)) => Some(field.range()),
                _ => None,
            };
            (layout, address)
        })
    }

    pub fn decode_prefix(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<Parsed<DecodedDataLayout>, FormatError> {
        DecodedDataLayout::decode_prefix(data, widths)
    }

    pub fn decode_frame(
        frame: &[u8],
        widths: FormatWidths,
    ) -> Result<DecodedDataLayout, FormatError> {
        DecodedDataLayout::decode_frame(frame, widths)
    }

    /// Decodes a layout prefix or recognizes a version 4 virtual layout header.
    ///
    /// Returns [`DataLayoutInspection::Complete`] for compact, contiguous, and
    /// chunked messages. For a version 4 virtual layout message, reads only the
    /// two-byte version and class header and returns
    /// [`DataLayoutInspection::VirtualHeader`], without reading any virtual storage
    /// properties that follow.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DecodedDataLayout::decode_prefix`], except
    /// [`FormatError::UnsupportedVirtualLayout`].
    pub fn inspect_prefix(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<DataLayoutInspection, FormatError> {
        match DecodedDataLayout::decode_prefix(data, widths) {
            Ok(parsed) => Ok(DataLayoutInspection::Complete(parsed)),
            Err(FormatError::UnsupportedVirtualLayout) => Ok(DataLayoutInspection::VirtualHeader(
                VirtualLayoutHeader::new(),
            )),
            Err(error) => Err(error),
        }
    }

    /// Decodes a borrowed layout message body or recognizes a version 4 virtual
    /// layout header.
    ///
    /// Applies the framing rule of `body`'s origin to compact, contiguous, and
    /// chunked messages, returning [`DataLayoutBody::Complete`]. For a version 4
    /// virtual layout message, reads only the two-byte version and class header
    /// and returns [`DataLayoutBody::VirtualHeader`], without checking any bytes
    /// that follow.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`BorrowedBody::decode`] for [`DecodedDataLayout`],
    /// except [`FormatError::UnsupportedVirtualLayout`].
    pub fn inspect_body<'a>(
        body: BorrowedBody<'a>,
        widths: FormatWidths,
    ) -> Result<DataLayoutBody<'a>, FormatError> {
        match body.decode::<DecodedDataLayout>(widths) {
            Ok(decoded) => Ok(DataLayoutBody::Complete(decoded)),
            Err(FormatError::UnsupportedVirtualLayout) => {
                Ok(DataLayoutBody::VirtualHeader(VirtualLayoutHeader::new()))
            }
            Err(error) => Err(error),
        }
    }

    /// Parses a layout and locates its writable chunk-index reference fields.
    ///
    /// Returns fields for Single Chunk, Fixed Array, and Extensible Array indexes in version 4
    /// messages, including undefined references. Ranges are relative to `data`. Returns `None`
    /// for other indexes and storage classes, and for version 3 messages.
    ///
    /// The fields are defined in "The Data Layout Message" of the
    /// [format specification, version 4.0][spec]. Encoding a field does not establish allocation
    /// ownership or update the containing object header's checksum.
    ///
    /// # Errors
    ///
    /// Returns the layout errors of [`Self::parse_with_widths`].
    ///
    /// # Examples
    ///
    /// Replacing a filtered Single Chunk reference at independent address and length widths:
    ///
    /// ```
    /// use hdf5_pure_core::StoredAddress;
    /// use hdf5_pure_core::__private::StoredAddressExt;
    /// use hdf5_pure_format::{__private as format, FormatError, LengthWidth, OffsetWidth};
    ///
    /// let widths = format::FormatWidths::from_sizes(2, 4)?;
    /// let info = format::ChunkIndexInfo::SingleChunk {
    ///     filtered: Some(format::FilteredSingleChunk { filtered_size: 0, filter_mask: 0 }),
    /// };
    /// let mut body = format::DataLayout::encode_chunked(
    ///     format::ChunkedLayoutFlags::NONE, &[4], 4, info,
    ///     StoredAddress::undefined(OffsetWidth::Two), OffsetWidth::Two, LengthWidth::Four,
    /// )?;
    /// let (_, fields) = format::DataLayout::parse_with_index_fields(&body, widths)?;
    /// let Some(format::ChunkIndexFields::SingleChunk(field)) = fields else {
    ///     panic!("expected a Single Chunk reference");
    /// };
    /// let encoded = field.encode(Some(format::ChunkRecord {
    ///     address: StoredAddress::new(0x1234), stored_size: 70_000, filter_mask: 3,
    /// }))?;
    /// assert_eq!(encoded.as_bytes(), &[0x70, 0x11, 1, 0, 3, 0, 0, 0, 0x34, 0x12]);
    /// body[field.range()].copy_from_slice(encoded.as_bytes());
    /// let parsed = format::DataLayout::parse_with_widths(&body, widths)?;
    /// assert!(matches!(parsed, format::DataLayout::Chunked {
    ///     index: format::ChunkIndexLayout::SingleChunk { address: Some(_), .. }, ..
    /// }));
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// Replacing an array's header address, preserving its creation parameters:
    ///
    /// ```
    /// use hdf5_pure_core::StoredAddress;
    /// use hdf5_pure_core::__private::StoredAddressExt;
    /// use hdf5_pure_format::{__private as format, FormatError, LengthWidth, OffsetWidth};
    ///
    /// let widths = format::FormatWidths::from_sizes(4, 2)?;
    /// let mut body = format::DataLayout::encode_chunked(
    ///     format::ChunkedLayoutFlags::NONE, &[4], 4, format::ChunkIndexInfo::FixedArray,
    ///     StoredAddress::undefined(OffsetWidth::Four), OffsetWidth::Four, LengthWidth::Two,
    /// )?;
    /// let (_, fields) = format::DataLayout::parse_with_index_fields(&body, widths)?;
    /// let Some(format::ChunkIndexFields::FixedArray { page_bits, address }) = fields else {
    ///     panic!("expected a Fixed Array reference");
    /// };
    /// assert_eq!(page_bits, 10);
    /// let encoded = address.encode(Some(StoredAddress::new(512)))?;
    /// body[address.range()].copy_from_slice(encoded.as_bytes());
    /// assert_eq!(format::DataLayout::parse_with_widths(&body, widths)?,
    ///     format::DataLayout::Chunked {
    ///         flags: format::ChunkedLayoutFlags::NONE, chunk_dimensions: vec![4, 4],
    ///         index: format::ChunkIndexLayout::FixedArray {
    ///             address: Some(StoredAddress::new(512)),
    ///         },
    ///     });
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
    pub fn parse_with_index_fields(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<(DataLayout, Option<ChunkIndexFields>), FormatError> {
        match Self::inspect_prefix(data, widths)? {
            DataLayoutInspection::Complete(parsed) => Ok(parsed.into_value().into_parts()),
            DataLayoutInspection::VirtualHeader(_) => Ok((Self::Virtual, None)),
        }
    }

    /// Returns the body of a compact data layout message whose inline data is
    /// `data`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if the message is
    /// longer than [`OBJECT_HEADER_MESSAGE_MAX`], the largest size a message
    /// record stores.
    pub fn encode_compact(version: LayoutVersion, data: &[u8]) -> Result<Vec<u8>, FormatError> {
        Ok(PreparedDataLayout::compact(version, data)?.to_bytes())
    }

    /// Returns the body of a contiguous data layout message for `size` bytes of
    /// data at `address`.
    ///
    /// A dataset with no storage allocated has the undefined address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `address` exceeds `offset_width` and is not
    /// [`u64::MAX`], or [`FormatError::LengthTooLarge`] if `size` exceeds `length_width`.
    pub fn encode_contiguous(
        version: LayoutVersion,
        address: StoredAddress,
        size: u64,
        offset_width: OffsetWidth,
        length_width: LengthWidth,
    ) -> Result<Vec<u8>, FormatError> {
        let widths = FormatWidths {
            offsets: offset_width,
            lengths: length_width,
        };
        Ok(PreparedDataLayout::contiguous(
            version,
            legacy_optional_address(address, offset_width),
            size,
            widths,
        )?
        .to_bytes())
    }

    /// Returns the body of a version 4 chunked data layout message, for chunks of
    /// `chunk_dims` elements of `element_size` bytes indexed by `index` at
    /// `address`.
    ///
    /// The message stores `flags` in its Flags field, with the
    /// [`SINGLE_INDEX_WITH_FILTER`] bit set where `index` is a Single Chunk
    /// index of a filtered chunk and clear for every other index.
    ///
    /// The message stores every chunk dimension and the element size in the
    /// fewest bytes, from 1 through 4, that hold the largest of them. A Fixed Array
    /// and an Extensible Array index store the creation parameters the writer
    /// gives the header of that array. For a Single Chunk index, `address` is the
    /// address of the chunk.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_dims` is empty, has more
    /// than 254 dimensions, or contains zero, or if `element_size` is zero. Returns
    /// [`FormatError::AddressTooLarge`] if `address` exceeds `offset_width` and is not
    /// [`u64::MAX`], or [`FormatError::LengthTooLarge`] if a filtered single chunk's
    /// stored size exceeds `length_width`.
    pub fn encode_chunked(
        flags: ChunkedLayoutFlags,
        chunk_dims: &[u32],
        element_size: u32,
        index: ChunkIndexInfo,
        address: StoredAddress,
        offset_width: OffsetWidth,
        length_width: LengthWidth,
    ) -> Result<Vec<u8>, FormatError> {
        let widths = FormatWidths {
            offsets: offset_width,
            lengths: length_width,
        };
        let index =
            ChunkIndexV4::from_index_info(index, legacy_optional_address(address, offset_width));
        Ok(PreparedDataLayout::chunked(flags, chunk_dims, element_size, index, widths)?.to_bytes())
    }
}

/// Result of inspecting a data layout message prefix with [`DataLayout::inspect_prefix`].
#[derive(Debug, PartialEq)]
pub enum DataLayoutInspection {
    /// A compact, contiguous, or chunked layout decoded with its consumed byte count.
    Complete(Parsed<DecodedDataLayout>),
    /// The two-byte header of a version 4 virtual layout message.
    VirtualHeader(VirtualLayoutHeader),
}

/// Result of inspecting a borrowed data layout message body with [`DataLayout::inspect_body`].
#[derive(Debug, PartialEq)]
pub enum DataLayoutBody<'a> {
    /// A compact, contiguous, or chunked layout decoded under the body's framing rule.
    Complete(TypedBody<'a, DecodedDataLayout>),
    /// The two-byte header of a version 4 virtual layout message.
    VirtualHeader(VirtualLayoutHeader),
}

/// Header bytes inspected for a version 4 virtual data layout message.
///
/// [`DataLayout::inspect_prefix`] and [`DataLayout::inspect_body`] return this
/// value when the message has version 4 and layout class 3 (virtual storage),
/// without decoding the virtual storage properties that follow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VirtualLayoutHeader {
    inspected_len: usize,
}

impl VirtualLayoutHeader {
    const fn new() -> Self {
        Self {
            inspected_len: LAYOUT_PROPERTIES_OFFSET,
        }
    }

    /// Returns the number of header bytes inspected, always [`LAYOUT_PROPERTIES_OFFSET`].
    pub const fn inspected_len(self) -> usize {
        self.inspected_len
    }
}

/// A decoded version 3 or version 4 compact, contiguous, or chunked data layout message.
///
/// Decodes through [`DecodePrefix`] and [`DecodeFrame`] with [`FormatWidths`] as context,
/// retaining the message version and any chunked layout wire metadata alongside the
/// storage layout. Rejects version 4 virtual layout messages with
/// [`FormatError::UnsupportedVirtualLayout`]. Use [`DataLayout::inspect_prefix`] or
/// [`DataLayout::inspect_body`] to recognize them.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedDataLayout {
    version: LayoutVersion,
    storage: DecodedLayoutStorage,
}

impl DecodedDataLayout {
    /// Returns the decoded message version.
    pub const fn version(&self) -> LayoutVersion {
        self.version
    }

    /// Returns the chunked layout details, or `None` for compact and contiguous layouts.
    pub fn chunked(&self) -> Option<&DecodedChunkedLayout> {
        match &self.storage {
            DecodedLayoutStorage::Chunked(chunked) => Some(chunked),
            _ => None,
        }
    }

    /// Returns the byte range of inline data within the message body for a compact layout,
    /// or `None` for other storage classes.
    pub fn compact_data_range(&self) -> Option<Range<usize>> {
        match &self.storage {
            DecodedLayoutStorage::Compact { data } => {
                Some(COMPACT_DATA_OFFSET..COMPACT_DATA_OFFSET + data.len())
            }
            _ => None,
        }
    }

    /// Returns the writable chunk-index reference fields for a version 4 Single Chunk,
    /// Fixed Array, or Extensible Array layout, or `None` otherwise.
    pub fn index_fields(&self) -> Option<&ChunkIndexFields> {
        self.chunked().and_then(DecodedChunkedLayout::index_fields)
    }

    /// Converts this decoded layout into a [`DataLayout`], cloning any owned buffers.
    pub fn to_layout(&self) -> DataLayout {
        match &self.storage {
            DecodedLayoutStorage::Compact { data } => DataLayout::Compact { data: data.clone() },
            DecodedLayoutStorage::Contiguous { address, size } => DataLayout::Contiguous {
                address: *address,
                size: *size,
            },
            DecodedLayoutStorage::Chunked(chunked) => DataLayout::Chunked {
                flags: chunked.flags,
                chunk_dimensions: chunked.chunk_dimensions.clone(),
                index: chunked.index,
            },
        }
    }

    /// Consumes this decoded layout and returns its [`DataLayout`].
    pub fn into_layout(self) -> DataLayout {
        self.into_parts().0
    }

    /// Consumes this decoded layout and returns its [`DataLayout`] and any writable
    /// chunk-index reference fields.
    pub fn into_parts(self) -> (DataLayout, Option<ChunkIndexFields>) {
        match self.storage {
            DecodedLayoutStorage::Compact { data } => (DataLayout::Compact { data }, None),
            DecodedLayoutStorage::Contiguous { address, size } => {
                (DataLayout::Contiguous { address, size }, None)
            }
            DecodedLayoutStorage::Chunked(DecodedChunkedLayout {
                flags,
                chunk_dimensions,
                index,
                index_fields,
                ..
            }) => (
                DataLayout::Chunked {
                    flags,
                    chunk_dimensions,
                    index,
                },
                index_fields,
            ),
        }
    }
}

impl DecodePrefix<'_> for DecodedDataLayout {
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
                DecodedLayoutStorage::Chunked(decode_v3_chunked(&mut cursor, widths.offsets)?)
            }
            (LayoutVersion::Four, LAYOUT_CLASS_CHUNKED) => {
                DecodedLayoutStorage::Chunked(decode_v4_chunked(&mut cursor, widths)?)
            }
            (LayoutVersion::Four, LAYOUT_CLASS_VIRTUAL) => {
                return Err(FormatError::UnsupportedVirtualLayout);
            }
            (_, other) => return Err(FormatError::InvalidLayoutClass(other)),
        };
        Ok(Parsed::from_cursor(Self { version, storage }, &cursor))
    }
}

impl DecodeFrame<'_> for DecodedDataLayout {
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

impl Sealed for DecodedDataLayout {}

/// A checked data layout message body ready to encode.
///
/// Constructors check lengths, addresses, chunk dimensions, and index parameters up front and
/// retain the exact encoded size. A caller encodes the body through [`Encode`],
/// [`MessageRecordLayout::prepare_record`][prepare_record], [`Self::write_into`], or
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
/// [prepare_record]: crate::object_header::MessageRecordLayout::prepare_record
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
    /// that represents the largest of them. Stores `flags` with [`SINGLE_INDEX_WITH_FILTER`] set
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
    /// [`SINGLE_INDEX_WITH_FILTER`] set when `index` is a filtered Single Chunk index and clear
    /// otherwise.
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
    fn from_index_info(index: ChunkIndexInfo, address: Option<StoredAddress>) -> Self {
        match index {
            ChunkIndexInfo::SingleChunk { filtered } => Self::SingleChunk { filtered, address },
            ChunkIndexInfo::FixedArray => Self::FixedArray {
                page_bits: FIXED_ARRAY_PAGE_BITS,
                address,
            },
            ChunkIndexInfo::ExtensibleArray => Self::ExtensibleArray {
                creation: ExtensibleArrayCreationParameters::canonical(),
                address,
            },
        }
    }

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

#[derive(Clone, Debug, PartialEq)]
enum DecodedLayoutStorage {
    Compact {
        data: Vec<u8>,
    },
    Contiguous {
        address: Option<StoredAddress>,
        size: u64,
    },
    Chunked(DecodedChunkedLayout),
}

/// Decoded properties of a version 3 or version 4 chunked data layout message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedChunkedLayout {
    flags: ChunkedLayoutFlags,
    dimension_width: ChunkDimensionWidth,
    chunk_dimensions: Vec<u64>,
    index: ChunkIndexLayout,
    index_parameters: DecodedChunkIndexParameters,
    index_fields: Option<ChunkIndexFields>,
}

impl DecodedChunkedLayout {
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
    pub const fn index_parameters(&self) -> DecodedChunkIndexParameters {
        self.index_parameters
    }

    /// Returns the writable chunk-index reference fields for a version 4 Single Chunk,
    /// Fixed Array, or Extensible Array index, or `None` otherwise.
    pub fn index_fields(&self) -> Option<&ChunkIndexFields> {
        self.index_fields.as_ref()
    }
}

/// The byte width of each encoded chunk dimension in a chunked layout message, from 1 through 8.
///
/// Version 3 messages encode every dimension in 4 bytes ([`Self::FOUR`]). Version 4 messages store
/// the width in the "Dimension Size Encoded Length" byte of "The Data Layout Message" in the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkDimensionWidth(NonZeroU8);

impl ChunkDimensionWidth {
    /// Returns the narrowest width, from 1 through 8 bytes, that represents `value`.
    pub const fn smallest_for(value: u64) -> Self {
        let width = width::encoded_unsigned_width(value);
        Self(NonZeroU8::MIN.saturating_add(width - 1))
    }

    /// Returns `true` if `value` fits in this width.
    pub const fn holds(self, value: u64) -> bool {
        self.get() >= width::encoded_unsigned_width(value)
    }

    /// Returns the width in bytes as a `u8`.
    pub const fn get(self) -> u8 {
        self.0.get()
    }

    /// Returns the width in bytes as a `usize`.
    pub const fn as_usize(self) -> usize {
        self.0.get() as usize
    }

    /// The fixed four-byte width of chunk dimensions in a version 3 layout message.
    pub const FOUR: Self = Self(NonZeroU8::MIN.saturating_add(3));
}

impl TryFrom<u8> for ChunkDimensionWidth {
    type Error = FormatError;

    /// Parses a chunk dimension encoding width in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `width` is not in `1..=8`.
    fn try_from(width: u8) -> Result<Self, FormatError> {
        match width {
            1..=8 => Ok(Self(NonZeroU8::new(width).ok_or(
                FormatError::InvalidChunkGeometry(
                    "chunk dimension encoding length must be between 1 and 8 bytes",
                ),
            )?)),
            _ => Err(FormatError::InvalidChunkGeometry(
                "chunk dimension encoding length must be between 1 and 8 bytes",
            )),
        }
    }
}

/// Index-specific parameters stored in a chunked data layout message.
///
/// Defined in the Indexing Type Information tables of "The Data Layout Message" in the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecodedChunkIndexParameters {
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

/// Parameters stored for a version 2 B-tree chunk index in a version 4 layout message.
///
/// Defined in "Version 2 B-tree Indexing Information" of "The Data Layout Message" in the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BTreeV2IndexParameters {
    /// Size in bytes of a B-tree node.
    pub node_size: u32,
    /// Percentage full at which a B-tree node splits.
    pub split_percent: u8,
    /// Percentage full at which a B-tree node merges.
    pub merge_percent: u8,
}

/// The reference fields of a version 4 chunked layout message.
///
/// [`DataLayout::parse_with_index_fields`] returns these fields with the parsed layout. Each
/// field holds its encoded widths, including when the reference is undefined.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChunkIndexFields {
    /// The chunk address and, for a filtered chunk, its stored size and filter mask.
    SingleChunk(SingleChunkField),
    /// The Fixed Array header address and its page-size parameter.
    FixedArray {
        /// The base 2 logarithm of the maximum number of entries per page.
        page_bits: u8,
        /// The field that stores the header's base-relative address.
        address: IndexAddressField,
    },
    /// The Extensible Array header address, excluding its creation parameters.
    ExtensibleArray(IndexAddressField),
}

/// The checked range and encoding widths of a Single Chunk reference.
///
/// The range includes the address and any filtered-size and filter-mask fields. See
/// [`DataLayout::parse_with_index_fields`] for an example of replacing a reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingleChunkField {
    range: Range<usize>,
    widths: FormatWidths,
    filtered: bool,
}

impl SingleChunkField {
    /// Returns the field range relative to the layout message body's start.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Encodes a chunk reference at the widths read from its layout message.
    ///
    /// Encodes `None` as the undefined address with zero size and mask fields, where present.
    /// Omits the size and mask for an unfiltered reference.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if the address exceeds the offset width,
    /// [`FormatError::DefinedAddressIsUndefined`] if a defined address equals the undefined
    /// marker, or [`FormatError::LengthTooLarge`] if a filtered size exceeds the length width.
    pub fn encode(&self, record: Option<ChunkRecord>) -> Result<EncodedIndexField, FormatError> {
        let Self {
            range,
            widths,
            filtered,
        } = self;
        let mut field = EncodedIndexField::new(range.len())?;
        let address_offset = if *filtered {
            bytes::write_length_at(
                &mut field.bytes,
                0,
                record.map_or(0, |record| record.stored_size),
                widths.lengths,
            )?;
            let offset = usize::from(widths.lengths.get());
            field.bytes[offset..offset + FILTER_MASK_LEN]
                .copy_from_slice(&record.map_or(0, |record| record.filter_mask).to_le_bytes());
            offset + FILTER_MASK_LEN
        } else {
            0
        };
        field.write_address(
            address_offset,
            record.map(|record| record.address),
            widths.offsets,
        )?;
        Ok(field)
    }
}

/// The checked range and offset width of an array header address in a layout message.
///
/// See [`DataLayout::parse_with_index_fields`] for an example of replacing the address.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexAddressField {
    range: Range<usize>,
    offsets: OffsetWidth,
}

impl IndexAddressField {
    /// Returns the address field's range relative to the layout message body's start.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Encodes a base-relative address, or the undefined marker for `None`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if the address exceeds the offset width, or
    /// [`FormatError::DefinedAddressIsUndefined`] if a defined address equals its undefined marker.
    pub fn encode(&self, address: Option<StoredAddress>) -> Result<EncodedIndexField, FormatError> {
        let Self { range, offsets } = self;
        let mut field = EncodedIndexField::new(range.len())?;
        field.write_address(0, address, *offsets)?;
        Ok(field)
    }
}

/// Encoded layout reference bytes, stored in a fixed-size buffer.
///
/// [`SingleChunkField::encode`] and [`IndexAddressField::encode`] check the values before
/// returning these bytes. Implements [`Encode`] for writing into a bounded slice, and
/// [`Self::as_bytes`] borrows the encoded bytes directly. The caller updates the containing
/// object header and its checksum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EncodedIndexField {
    bytes: [u8; MAX_INDEX_REFERENCE_LEN],
    length: NonZeroUsize,
}

impl EncodedIndexField {
    fn new(length: usize) -> Result<Self, FormatError> {
        let length = NonZeroUsize::new(length)
            .filter(|length| length.get() <= MAX_INDEX_REFERENCE_LEN)
            .ok_or_else(|| {
                FormatError::Internal("an index field has an invalid encoded length".into())
            })?;
        Ok(Self {
            bytes: [0; MAX_INDEX_REFERENCE_LEN],
            length,
        })
    }

    /// Returns only the encoded field bytes, excluding unused buffer capacity.
    pub fn as_bytes(&self) -> &[u8] {
        let Self { bytes, length } = self;
        &bytes[..length.get()]
    }

    fn write_address(
        &mut self,
        position: usize,
        address: Option<StoredAddress>,
        offsets: OffsetWidth,
    ) -> Result<(), FormatError> {
        match address {
            Some(address) => {
                bytes::write_defined_stored_address_at(&mut self.bytes, position, address, offsets)
            }
            None => bytes::write_stored_address_at(
                &mut self.bytes,
                position,
                StoredAddress::undefined(offsets),
                offsets,
            ),
        }
    }
}

impl Encode for EncodedIndexField {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.length.get()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let bytes = self.as_bytes();
        let available = output.len();
        let target = output
            .get_mut(..bytes.len())
            .ok_or_else(|| UnexpectedEof::new(bytes.len(), available))?;
        target.copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

impl Sealed for EncodedIndexField {}

// "The Data Layout Message", format specification version 4.0, defines a version 4 filtered
// Single Chunk reference's length, mask, and address fields.
const MAX_INDEX_REFERENCE_LEN: usize =
    LengthWidth::Eight.get() as usize + FILTER_MASK_LEN + OffsetWidth::Eight.get() as usize;

/// The chunked layout feature flags, the Flags byte of a version 4 message's
/// chunked property description.
///
/// Each bit the Flags table of "The Data Layout Message" in the [format
/// specification, version 4.0][spec] defines has its predicate here.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkedLayoutFlags(u8);

impl ChunkedLayoutFlags {
    /// Wraps the Flags byte of a chunked property description.
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Returns `true` if a chunk that extends past the dataset's extent is
    /// stored with the filter pipeline skipped,
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`].
    pub const fn partial_edge_chunks_stored_raw(self) -> bool {
        self.0 & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0
    }

    /// Returns `true` if the Single Chunk indexing information stores a
    /// filtered chunk's size and filter mask, [`SINGLE_INDEX_WITH_FILTER`].
    const fn single_index_with_filter(self) -> bool {
        self.0 & SINGLE_INDEX_WITH_FILTER != 0
    }

    /// Returns the Flags byte a message stores beside `index`, with the
    /// [`SINGLE_INDEX_WITH_FILTER`] bit taken from `index`.
    const fn stored_with_v4(self, index: ChunkIndexV4) -> u8 {
        let flags = self.0 & !SINGLE_INDEX_WITH_FILTER;
        match index {
            ChunkIndexV4::SingleChunk {
                filtered: Some(_), ..
            } => flags | SINGLE_INDEX_WITH_FILTER,
            _ => flags,
        }
    }

    /// Flags with no bit set.
    pub const NONE: Self = Self(0);
}

/// The index a chunked dataset's chunks are located through, and the address
/// the message stores for it.
///
/// A version 3 message indexes every chunked dataset with a version 1 B-tree. A
/// version 4 message stores one of the five types the Chunk Indexing Type table
/// of "The Data Layout Message" lists, in the [format specification, version
/// 4.0][spec]. libhdf5 picks between them by the dataset's shape, its unlimited
/// dimensions, its allocation time, and its filters
/// (`H5D__layout_set_latest_indexing` in `H5Dlayout.c`, HDF5 1.14.6). An address
/// is `None` where the message stores the undefined address, which is storage
/// that was never allocated.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkIndexLayout {
    /// A version 1 B-tree indexes the chunks, the index of every version 3
    /// message, which is what libhdf5 writes for a chunked dataset outside the
    /// latest format bounds.
    BTreeV1 {
        /// Address of the B-tree's root node.
        address: Option<StoredAddress>,
    },
    /// One chunk holds the whole dataset, and the message stores the address of
    /// that chunk itself.
    SingleChunk {
        /// The chunk's stored size and filter mask, present where the layout
        /// flags mark the chunk as filtered.
        filtered: Option<FilteredSingleChunk>,
        /// Address of the single chunk.
        address: Option<StoredAddress>,
    },
    /// The chunks lie in one array in the order of their coordinates, and a
    /// reader computes a chunk's address from its position.
    Implicit {
        /// Base address of the array of chunks.
        address: Option<StoredAddress>,
    },
    /// A fixed array indexes the chunks of a dataspace of fixed maximum
    /// dimensions.
    FixedArray {
        /// Address of the fixed array header.
        address: Option<StoredAddress>,
    },
    /// An extensible array indexes the chunks of a dataspace with one unlimited
    /// dimension.
    ExtensibleArray {
        /// The checked creation parameters stored before the header address.
        creation: ExtensibleArrayCreationParameters,
        /// Address of the extensible array header.
        address: Option<StoredAddress>,
    },
    /// A version 2 B-tree indexes the chunks of a dataspace with more than one
    /// unlimited dimension.
    BTreeV2 {
        /// Address of the B-tree's header.
        address: Option<StoredAddress>,
    },
}

impl ChunkIndexLayout {
    /// Returns the address stored with the index, whichever index it is.
    pub fn address(self) -> Option<StoredAddress> {
        match self {
            ChunkIndexLayout::BTreeV1 { address }
            | ChunkIndexLayout::SingleChunk { address, .. }
            | ChunkIndexLayout::Implicit { address }
            | ChunkIndexLayout::FixedArray { address }
            | ChunkIndexLayout::ExtensibleArray { address, .. }
            | ChunkIndexLayout::BTreeV2 { address } => address,
        }
    }

    /// Returns `true` if the in-place editor can rebuild this index after enumerating its chunks.
    ///
    /// The reader can enumerate a version 2 B-tree, but the editor does not create or mutate one,
    /// so that index remains `false`.
    pub fn enumerable(self) -> bool {
        !matches!(self, ChunkIndexLayout::BTreeV2 { .. })
    }
}

/// The Single Chunk indexing information of a filtered chunk.
///
/// The message stores both fields or neither, under the
/// [`SINGLE_INDEX_WITH_FILTER`] flag, so a caller that has one has the other.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FilteredSingleChunk {
    /// The chunk's size as stored, after its filters ran.
    pub filtered_size: u64,
    /// The filters skipped for this chunk, one bit per pipeline entry, counted
    /// from the first filter.
    pub filter_mask: u32,
}

/// The index of the chunks a [`DataLayout::encode_chunked`] message stores, with
/// the indexing information that depends on the chunks.
///
/// [`ChunkIndexLayout`] has the six indexes a reader meets, and this type the
/// three the writer builds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkIndexInfo {
    /// One chunk holds the whole dataset.
    SingleChunk {
        /// The stored size and filter mask of a filtered chunk, or `None` for a
        /// dataset without filters.
        filtered: Option<FilteredSingleChunk>,
    },
    /// A Fixed Array indexes the chunks of a dataspace of fixed maximum
    /// dimensions.
    FixedArray,
    /// An Extensible Array indexes the chunks of a dataspace with one unlimited
    /// dimension.
    ExtensibleArray,
}

/// The version of a data layout message, of the two [`DataLayout::parse`] reads.
///
/// Both versions encode a compact and a contiguous layout alike.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayoutVersion {
    /// Version 3, used by libhdf5 1.6.3 and later.
    Three,
    /// Version 4, used by libhdf5 1.10.0 and later, which adds the chunk indexing
    /// type and the virtual storage class.
    Four,
}

impl LayoutVersion {
    /// Returns the version byte of the message.
    pub const fn get(self) -> u8 {
        match self {
            Self::Three => LAYOUT_VERSION_3,
            Self::Four => LAYOUT_VERSION_4,
        }
    }
}

impl TryFrom<u8> for LayoutVersion {
    type Error = FormatError;

    /// Parses the version byte of a data layout message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLayoutVersion`] if `version` is neither 3
    /// nor 4.
    fn try_from(version: u8) -> Result<Self, FormatError> {
        match version {
            LAYOUT_VERSION_3 => Ok(Self::Three),
            LAYOUT_VERSION_4 => Ok(Self::Four),
            other => Err(FormatError::InvalidLayoutVersion(other)),
        }
    }
}

fn decode_compact(cursor: &mut ByteCursor<'_>) -> Result<DecodedLayoutStorage, FormatError> {
    let data_size = usize::from(cursor.u16()?);
    let data = cursor.take(data_size)?.to_vec();
    Ok(DecodedLayoutStorage::Compact { data })
}

fn decode_contiguous(
    cursor: &mut ByteCursor<'_>,
    widths: FormatWidths,
) -> Result<DecodedLayoutStorage, FormatError> {
    let address = read_optional_address(cursor, widths.offsets)?;
    let size = cursor.length(widths.lengths)?;
    Ok(DecodedLayoutStorage::Contiguous { address, size })
}

fn decode_v3_chunked(
    cursor: &mut ByteCursor<'_>,
    offsets: OffsetWidth,
) -> Result<DecodedChunkedLayout, FormatError> {
    let dimensionality = usize::from(cursor.u8()?);
    let address = read_optional_address(cursor, offsets)?;
    let raw_dimensions = cursor.take_arrays::<4>(dimensionality)?;
    let chunk_dimensions = raw_dimensions
        .iter()
        .map(|bytes| u64::from(u32::from_le_bytes(*bytes)))
        .collect();
    Ok(DecodedChunkedLayout {
        flags: ChunkedLayoutFlags::NONE,
        dimension_width: ChunkDimensionWidth::FOUR,
        chunk_dimensions,
        index: ChunkIndexLayout::BTreeV1 { address },
        index_parameters: DecodedChunkIndexParameters::BTreeV1,
        index_fields: None,
    })
}

fn decode_v4_chunked(
    cursor: &mut ByteCursor<'_>,
    widths: FormatWidths,
) -> Result<DecodedChunkedLayout, FormatError> {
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
    Ok(DecodedChunkedLayout {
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
        DecodedChunkIndexParameters,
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
                DecodedChunkIndexParameters::SingleChunk,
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
                DecodedChunkIndexParameters::Implicit,
                None,
            ))
        }
        CHUNK_INDEX_FIXED_ARRAY => {
            let page_bits = cursor.u8()?;
            let (address, address_field) = read_index_address_field(cursor, widths.offsets)?;
            Ok((
                ChunkIndexLayout::FixedArray { address },
                DecodedChunkIndexParameters::FixedArray { page_bits },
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
                DecodedChunkIndexParameters::ExtensibleArray { creation },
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
                DecodedChunkIndexParameters::BTreeV2(BTreeV2IndexParameters {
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
) -> Result<Option<StoredAddress>, FormatError> {
    Ok(match cursor.decoded_address(offsets)? {
        DecodedStoredAddress::Defined(address) => Some(address),
        DecodedStoredAddress::Undefined => None,
    })
}

fn read_index_address_field(
    cursor: &mut ByteCursor<'_>,
    offsets: OffsetWidth,
) -> Result<(Option<StoredAddress>, IndexAddressField), FormatError> {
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

fn legacy_optional_address(address: StoredAddress, offsets: OffsetWidth) -> Option<StoredAddress> {
    if address.get() == u64::MAX || address.is_undefined(offsets) {
        None
    } else {
        Some(address)
    }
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

/// Byte offset of a layout message's class-specific property description, past
/// the version and layout class bytes the message opens with. From "The Data
/// Layout Message", version 4.0.
pub const LAYOUT_PROPERTIES_OFFSET: usize = 2;

/// Byte offset of a compact layout's inline data within the layout message
/// body: the property description, past its two-byte data size field. Version 3
/// and version 4 encode the compact class identically, so one constant covers
/// both.
///
/// Exported because the data is addressed in the *file* as well as parsed out
/// of it (repointing a stored object reference writes over these bytes in
/// place, issue #324), and a second derivation of the same offset would be
/// free to drift from the parser's.
pub const COMPACT_DATA_OFFSET: usize = LAYOUT_PROPERTIES_OFFSET + 2;

/// The layout message version libhdf5 1.6.3 and later write outside the latest
/// format bounds, from the Version table of "The Data Layout Message", version
/// 4.0.
const LAYOUT_VERSION_3: u8 = 3;

/// The layout message version whose chunked property description stores an
/// indexing type, and the first that defines the virtual storage class, from the
/// same table as [`LAYOUT_VERSION_3`].
const LAYOUT_VERSION_4: u8 = 4;

/// Compact storage, from the Layout Class table of "The Data Layout Message",
/// version 4.0.
pub const LAYOUT_CLASS_COMPACT: u8 = 0;

/// Contiguous storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
const LAYOUT_CLASS_CONTIGUOUS: u8 = 1;

/// Chunked storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
const LAYOUT_CLASS_CHUNKED: u8 = 2;

/// Virtual storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
const LAYOUT_CLASS_VIRTUAL: u8 = 3;

/// The Single Chunk indexing type, from the Chunk Indexing Type table of "The
/// Data Layout Message", version 4.0.
const CHUNK_INDEX_SINGLE_CHUNK: u8 = 1;

/// The Implicit indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
const CHUNK_INDEX_IMPLICIT: u8 = 2;

/// The Fixed Array indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
const CHUNK_INDEX_FIXED_ARRAY: u8 = 3;

/// The Extensible Array indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
const CHUNK_INDEX_EXTENSIBLE_ARRAY: u8 = 4;

/// The version 2 B-tree indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
const CHUNK_INDEX_BTREE_V2: u8 = 5;

/// The chunked layout flag under which a chunk that extends past the dataset's
/// current extent is stored with the filter pipeline skipped.
///
/// Bit 0 of the Flags table of "The Data Layout Message", version 4.0.
/// `H5Pset_chunk_opts` sets it from `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS`
/// (`H5Pdcpl.c`), and `H5D__chunk_cacheable` reads it to decide whether the
/// dataset's filters apply to such a chunk (`H5Dchunk.c`), HDF5 1.14.6.
pub const DONT_FILTER_PARTIAL_BOUND_CHUNKS: u8 = 0x01;

/// The chunked layout flag under which the message stores a filtered chunk's
/// size and filter mask ahead of a Single Chunk index's address.
///
/// The Flags table of "The Data Layout Message", version 4.0, names bit 1
/// `SINGLE_INDEX_WITH_FILTER`, while its Single Chunk paragraph points at bit 0.
/// libhdf5 writes and reads bit 1: `H5O_LAYOUT_CHUNK_SINGLE_INDEX_WITH_FILTER`
/// in `H5Oprivate.h`, and `H5O__layout_decode` in `H5Olayout.c`, HDF5 1.14.6.
pub const SINGLE_INDEX_WITH_FILTER: u8 = 0x02;

/// Width of the Filters for chunk field of the Single Chunk indexing
/// information, and of a chunk record's filter mask everywhere else.
const FILTER_MASK_LEN: usize = 4;

/// Width of the fixed prefix of a version 4 chunked data layout message: version,
/// class, flags, dimensionality, and dimension encoding width, from "The Data Layout
/// Message", version 4.0.
const CHUNKED_V4_HEADER_LEN: usize = LAYOUT_PROPERTIES_OFFSET + 3;

/// Width of the Fixed Array indexing information: the Page Bits parameter.
const FIXED_ARRAY_INFO_LEN: usize = 1;

/// Width of the Extensible Array indexing information: the Max Bits, Index
/// Elements, Min Pointers, Min Elements and Page Bits parameters.
const EXTENSIBLE_ARRAY_INFO_LEN: usize = 5;

/// Width of the version 2 B-tree indexing information: Node Size (4 bytes),
/// Split Percent (1 byte), and Merge Percent (1 byte), from "The Data Layout
/// Message", version 4.0.
const BTREE_V2_INFO_LEN: usize = 6;

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use test_util::data_layout;

    use super::*;
    use crate::message_flags::MessageFlags;
    use crate::object_header::MessageRecordLayout;

    #[test]
    fn v3_compact() {
        let mut buf = vec![3u8, 0]; // version=3, class=0 (compact)
        buf.extend_from_slice(&5u16.to_le_bytes()); // data_size=5
        buf.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]); // data
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Compact {
                data: vec![0xAA, 0xBB, 0xCC, 0xDD, 0xEE]
            }
        );
    }

    #[test]
    fn v3_contiguous() {
        let mut buf = vec![3u8, 1]; // version=3, class=1 (contiguous)
        buf.extend_from_slice(&0x1000u64.to_le_bytes()); // address
        buf.extend_from_slice(&256u64.to_le_bytes()); // size
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x1000)),
                size: 256,
            }
        );
    }

    #[test]
    fn v3_contiguous_undefined_address() {
        let mut buf = vec![3u8, 1];
        buf.extend_from_slice(&[0xFF; 8]); // undefined address
        buf.extend_from_slice(&0u64.to_le_bytes()); // size
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Contiguous {
                address: None,
                size: 0,
            }
        );
    }

    #[test]
    fn v3_chunked() {
        let mut buf = vec![3u8, 2]; // version=3, class=2 (chunked)
        buf.push(3); // dimensionality=3 (rank+1)
        buf.extend_from_slice(&0x2000u64.to_le_bytes()); // btree address
        // 3 chunk dim sizes × 4 bytes
        buf.extend_from_slice(&100u32.to_le_bytes());
        buf.extend_from_slice(&200u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // last = element size
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![100, 200, 8],
                index: ChunkIndexLayout::BTreeV1 {
                    address: Some(StoredAddress::new(0x2000))
                },
            }
        );
    }

    #[test]
    fn v4_compact() {
        let mut buf = vec![4u8, 0]; // version=4, class=0
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&[1, 2, 3]);
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Compact {
                data: vec![1, 2, 3]
            }
        );
    }

    #[test]
    fn v4_contiguous() {
        let mut buf = vec![4u8, 1];
        buf.extend_from_slice(&0x5000u64.to_le_bytes());
        buf.extend_from_slice(&512u64.to_le_bytes());
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x5000)),
                size: 512,
            }
        );
    }

    #[rstest]
    #[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
    #[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
    #[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
    #[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
    #[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
    #[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
    #[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
    #[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
    #[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
    fn single_chunk_fields_preserve_independent_widths(
        #[case] offsets: OffsetWidth,
        #[case] lengths: LengthWidth,
        #[values(false, true)] filtered: bool,
        #[values(false, true)] allocated: bool,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let fixture_widths =
            test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
        let original = test_util::data_layout::single_chunk(
            fixture_widths,
            filtered.then_some(test_util::data_layout::FilteredChunk {
                size: 0x1234,
                mask: 0x5566_7788,
            }),
            Some(0x3456),
        );
        let (_, Some(ChunkIndexFields::SingleChunk(field))) =
            DataLayout::parse_with_index_fields(&original, widths).unwrap()
        else {
            panic!("expected Single Chunk fields");
        };
        let start = test_util::data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET;
        assert_eq!(
            field.range(),
            start
                ..start
                    + usize::from(offsets.get())
                    + if filtered {
                        usize::from(lengths.get()) + FILTER_MASK_LEN
                    } else {
                        0
                    }
        );
        let record = allocated.then_some(ChunkRecord {
            address: StoredAddress::new(0x4567),
            stored_size: 0x2345,
            filter_mask: 0x3344_aabb,
        });
        let encoded = field.encode(record).unwrap();
        let expected = test_util::data_layout::single_chunk(
            fixture_widths,
            filtered.then_some(test_util::data_layout::FilteredChunk {
                size: if allocated { 0x2345 } else { 0 },
                mask: if allocated { 0x3344_aabb } else { 0 },
            }),
            allocated.then_some(0x4567),
        );
        assert_eq!(encoded.as_bytes(), &expected[start..]);
        let mut output = original.clone();
        output[field.range()].copy_from_slice(encoded.as_bytes());
        assert_eq!(output, expected);
        assert_eq!(&output[..start], &original[..start]);
        assert!(
            DataLayout::parse_with_ea_address(&original, widths)
                .unwrap()
                .1
                .is_none()
        );
    }

    #[rstest]
    #[case::fixed(test_util::data_layout::ArrayIndex::Fixed { page_bits: 9 }, FIXED_ARRAY_INFO_LEN)]
    #[case::extensible(test_util::data_layout::ArrayIndex::Extensible { parameters: [32, 4, 4, 16, 10] }, EXTENSIBLE_ARRAY_INFO_LEN)]
    fn array_address_fields_preserve_selected_offset_width(
        #[case] index: test_util::data_layout::ArrayIndex,
        #[case] info_length: usize,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(false, true)] allocated: bool,
    ) {
        let widths = FormatWidths {
            offsets,
            lengths: LengthWidth::Two,
        };
        let fixture_widths = test_util::widths::Widths::new(usize::from(offsets.get()), 2);
        let original = test_util::data_layout::array_chunk(fixture_widths, index, None);
        let (_, fields) = DataLayout::parse_with_index_fields(&original, widths).unwrap();
        let field = match fields.unwrap() {
            ChunkIndexFields::FixedArray { page_bits, address } => {
                assert_eq!(page_bits, 9);
                address
            }
            ChunkIndexFields::ExtensibleArray(address) => {
                assert_eq!(
                    DataLayout::parse_with_ea_address(&original, widths)
                        .unwrap()
                        .1,
                    Some(address.range())
                );
                address
            }
            fields => panic!("expected array fields, got {fields:?}"),
        };
        let start = test_util::data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET + info_length;
        assert_eq!(field.range(), start..start + usize::from(offsets.get()));
        let encoded = field
            .encode(allocated.then_some(StoredAddress::new(0x3456)))
            .unwrap();
        let expected =
            test_util::data_layout::array_chunk(fixture_widths, index, allocated.then_some(0x3456));
        let mut output = original;
        output[field.range()].copy_from_slice(encoded.as_bytes());
        assert_eq!(output, expected);
    }

    #[rstest]
    #[case::two(OffsetWidth::Two, LengthWidth::Two, u64::from(u16::MAX) - 1, u64::from(u16::MAX))]
    #[case::four(OffsetWidth::Four, LengthWidth::Four, u64::from(u32::MAX) - 1, u64::from(u32::MAX))]
    #[case::eight(OffsetWidth::Eight, LengthWidth::Eight, u64::MAX - 1, u64::MAX)]
    fn single_chunk_fields_encode_exact_width_limits(
        #[case] offsets: OffsetWidth,
        #[case] lengths: LengthWidth,
        #[case] address: u64,
        #[case] size: u64,
    ) {
        let fixture_widths =
            test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
        let fixture = test_util::data_layout::single_chunk(
            fixture_widths,
            Some(test_util::data_layout::FilteredChunk { size: 0, mask: 0 }),
            None,
        );
        let (_, Some(ChunkIndexFields::SingleChunk(field))) =
            DataLayout::parse_with_index_fields(&fixture, FormatWidths { offsets, lengths })
                .unwrap()
        else {
            panic!("expected Single Chunk fields");
        };
        let encoded = field
            .encode(Some(ChunkRecord {
                address: StoredAddress::new(address),
                stored_size: size,
                filter_mask: u32::MAX,
            }))
            .unwrap();
        let expected = test_util::data_layout::single_chunk(
            fixture_widths,
            Some(test_util::data_layout::FilteredChunk {
                size,
                mask: u32::MAX,
            }),
            Some(address),
        );
        assert_eq!(
            encoded.as_bytes(),
            &expected[test_util::data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET..]
        );
    }

    #[rstest]
    #[case::address_sentinel(OffsetWidth::Two, LengthWidth::Eight, 65_535, 1, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
    #[case::address_overflow(OffsetWidth::Two, LengthWidth::Eight, 65_536, 1, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
    #[case::length_overflow(OffsetWidth::Eight, LengthWidth::Two, 32, 65_536, FormatError::LengthTooLarge { length: 65_536, length_size: 2 })]
    #[case::four_length_overflow(OffsetWidth::Two, LengthWidth::Four, 32, 4_294_967_296, FormatError::LengthTooLarge { length: 4_294_967_296, length_size: 4 })]
    fn single_chunk_fields_reject_unrepresentable_records(
        #[case] offsets: OffsetWidth,
        #[case] lengths: LengthWidth,
        #[case] address: u64,
        #[case] stored_size: u64,
        #[case] expected: FormatError,
    ) {
        let fixture = test_util::data_layout::single_chunk(
            test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
            Some(test_util::data_layout::FilteredChunk { size: 1, mask: 0 }),
            None,
        );
        let (_, Some(ChunkIndexFields::SingleChunk(field))) =
            DataLayout::parse_with_index_fields(&fixture, FormatWidths { offsets, lengths })
                .unwrap()
        else {
            panic!("expected Single Chunk fields");
        };
        let Err(error) = field.encode(Some(ChunkRecord {
            address: StoredAddress::new(address),
            stored_size,
            filter_mask: 0,
        })) else {
            panic!("expected an unrepresentable record");
        };
        assert_eq!(error, expected);
    }

    fn v4_chunked(flags: u8, index_type: u8, info: &[u8]) -> Vec<u8> {
        v4_chunked_with_dims(flags, index_type, 4, &[64], info)
    }

    fn v4_chunked_with_dims(
        flags: u8,
        index_type: u8,
        dim_size_encoded_length: u8,
        dims: &[u64],
        info: &[u8],
    ) -> Vec<u8> {
        let mut buf = vec![4u8, 2]; // version=4, class=2 (chunked)
        buf.push(flags);
        buf.push(u8::try_from(dims.len()).unwrap());
        buf.push(dim_size_encoded_length);
        for dim in dims {
            let bytes = dim.to_le_bytes();
            buf.extend_from_slice(&bytes[..usize::from(dim_size_encoded_length)]);
        }
        buf.push(index_type);
        buf.extend_from_slice(info);
        buf.extend_from_slice(&0x3000u64.to_le_bytes()); // address
        buf
    }

    #[rstest]
    #[case::one(1, 0x7f)]
    #[case::two(2, 0x7fff)]
    #[case::three(3, 0x7f_ffff)]
    #[case::four(4, 0x7fff_ffff)]
    #[case::legacy_four_byte_encoding(4, 65_536)]
    #[case::five(5, 0x7f_ffff_ffff)]
    #[case::six(6, 0x7fff_ffff_ffff)]
    #[case::seven(7, 0x7f_ffff_ffff_ffff)]
    #[case::eight(8, 0x7fff_ffff_ffff_ffff)]
    fn v4_chunked_dimension_width_is_preserved(
        #[case] dim_size_encoded_length: u8,
        #[case] dim: u64,
    ) {
        let layout = DataLayout::parse(
            &v4_chunked_with_dims(0, 2, dim_size_encoded_length, &[dim], &[]),
            8,
            8,
        )
        .unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![dim],
                index: ChunkIndexLayout::Implicit {
                    address: Some(StoredAddress::new(0x3000))
                },
            }
        );
    }

    #[rstest]
    #[case::plain_layout(0, false)]
    #[case::skip_partial_filtering(DONT_FILTER_PARTIAL_BOUND_CHUNKS, true)]
    #[case::filtered_single_index(SINGLE_INDEX_WITH_FILTER, false)]
    #[case::both_flags(DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER, true)]
    fn v4_chunked_flags_reach_the_parsed_layout(#[case] raw: u8, #[case] stored_raw: bool) {
        let layout = DataLayout::parse(&v4_chunked(raw, CHUNK_INDEX_IMPLICIT, &[]), 8, 8).unwrap();
        let DataLayout::Chunked { flags, .. } = layout else {
            panic!("expected a chunked layout, got {layout:?}");
        };
        assert_eq!(flags, ChunkedLayoutFlags::new(raw));
        assert_eq!(flags.partial_edge_chunks_stored_raw(), stored_raw);
    }

    #[test]
    fn v4_chunked_single_chunk_no_filters() {
        let layout = DataLayout::parse(&v4_chunked(0, 1, &[]), 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::SingleChunk {
                    filtered: None,
                    address: Some(StoredAddress::new(0x3000)),
                },
            }
        );
    }

    #[test]
    fn v4_chunked_single_chunk_with_filters() {
        let mut info = 1024u64.to_le_bytes().to_vec();
        info.extend_from_slice(&0x0000_0003u32.to_le_bytes());
        let layout = DataLayout::parse(
            &v4_chunked(SINGLE_INDEX_WITH_FILTER, CHUNK_INDEX_SINGLE_CHUNK, &info),
            8,
            8,
        )
        .unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::SingleChunk {
                    filtered: Some(FilteredSingleChunk {
                        filtered_size: 1024,
                        filter_mask: 3,
                    }),
                    address: Some(StoredAddress::new(0x3000)),
                },
            }
        );
    }

    #[test]
    fn v4_chunked_implicit_index_ignores_the_filter_flag() {
        let layout = DataLayout::parse(
            &v4_chunked(SINGLE_INDEX_WITH_FILTER, CHUNK_INDEX_IMPLICIT, &[]),
            8,
            8,
        )
        .unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::Implicit {
                    address: Some(StoredAddress::new(0x3000))
                },
            }
        );
    }

    #[test]
    fn v4_chunked_fixed_array_skips_page_bits() {
        let layout = DataLayout::parse(&v4_chunked(0, 3, &[10]), 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::FixedArray {
                    address: Some(StoredAddress::new(0x3000))
                },
            }
        );
    }

    #[test]
    fn v4_chunked_extensible_array_retains_creation_parameters() {
        let layout = DataLayout::parse(&v4_chunked(0, 4, &[32, 4, 4, 16, 10]), 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::ExtensibleArray {
                    creation: ExtensibleArrayCreationParameters::canonical(),
                    address: Some(StoredAddress::new(0x3000))
                },
            }
        );
    }

    #[rstest]
    fn extensible_array_address_framing_tracks_dimension_width(
        #[values(1_u8, 2, 3, 4, 5, 6, 7, 8)] dimension_width: u8,
        #[values(2_u8, 4, 8)] address_width: u8,
    ) {
        let mut bytes = vec![4, 2, 0, 2, dimension_width];
        bytes.extend_from_slice(&4_u64.to_le_bytes()[..usize::from(dimension_width)]);
        bytes.extend_from_slice(&4_u64.to_le_bytes()[..usize::from(dimension_width)]);
        bytes.extend_from_slice(&[4, 32, 4, 4, 16, 10]);
        let start = bytes.len();
        bytes.extend_from_slice(&0x1234_u64.to_le_bytes()[..usize::from(address_width)]);
        let widths = FormatWidths::from_sizes(address_width, 8).unwrap();
        let (layout, range) = DataLayout::parse_with_ea_address(&bytes, widths).unwrap();
        assert_eq!(range, Some(start..bytes.len()));
        let DataLayout::Chunked {
            chunk_dimensions,
            index: ChunkIndexLayout::ExtensibleArray { address, .. },
            ..
        } = layout
        else {
            panic!("expected Extensible Array layout");
        };
        assert_eq!(chunk_dimensions, [4, 4]);
        assert_eq!(address, Some(StoredAddress::new(0x1234)));
        let error =
            DataLayout::parse_with_ea_address(&bytes[..bytes.len() - 1], widths).unwrap_err();
        assert_eq!(
            error,
            FormatError::UnexpectedEof {
                expected: bytes.len(),
                available: bytes.len() - 1,
            }
        );
    }

    #[test]
    fn v4_chunked_btree_v2_skips_node_parameters() {
        let mut info = 2048u32.to_le_bytes().to_vec();
        info.extend_from_slice(&[100, 40]);
        let layout = DataLayout::parse(&v4_chunked(0, 5, &info), 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::BTreeV2 {
                    address: Some(StoredAddress::new(0x3000))
                },
            }
        );
    }

    #[test]
    fn v4_chunked_undefined_index_address_parses_as_none() {
        let mut buf = v4_chunked(0, 4, &[32, 4, 4, 16, 10]);
        let addr_at = buf.len() - 8;
        buf[addr_at..].copy_from_slice(&[0xFF; 8]);
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(
            layout,
            DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![64],
                index: ChunkIndexLayout::ExtensibleArray {
                    creation: ExtensibleArrayCreationParameters::canonical(),
                    address: None
                },
            }
        );
    }

    #[test]
    fn v4_chunked_unknown_index_type_is_rejected() {
        let err = DataLayout::parse(&v4_chunked(0, 6, &[]), 8, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidChunkIndexType(6));
    }

    #[test]
    fn v4_chunked_truncated_index_type_reports_eof() {
        let buf = vec![4u8, 2, 0, 1, 4, 64, 0, 0, 0];
        let err = DataLayout::parse(&buf, 8, 8).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: 10,
                available: 9,
            }
        );
    }

    #[test]
    fn invalid_version() {
        let buf = vec![5u8, 0, 0, 0];
        let err = DataLayout::parse(&buf, 8, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidLayoutVersion(5));
    }

    #[test]
    fn invalid_class_v3() {
        let buf = vec![3u8, 5];
        let err = DataLayout::parse(&buf, 8, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidLayoutClass(5));
    }

    #[test]
    fn invalid_class_v4() {
        let buf = vec![4u8, 7];
        let err = DataLayout::parse(&buf, 8, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidLayoutClass(7));
    }

    #[test]
    fn v3_contiguous_4byte_offsets() {
        let mut buf = vec![3u8, 1];
        buf.extend_from_slice(&0x800u32.to_le_bytes());
        buf.extend_from_slice(&24u32.to_le_bytes());
        let layout = DataLayout::parse(&buf, 4, 4).unwrap();
        assert_eq!(
            layout,
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x800)),
                size: 24,
            }
        );
    }

    #[test]
    fn v4_virtual() {
        let buf = vec![4u8, 3];
        let layout = DataLayout::parse(&buf, 8, 8).unwrap();
        assert_eq!(layout, DataLayout::Virtual);
    }

    #[rstest]
    #[case::one_byte_max(0xff, 4, 1, &[0xff, 4])]
    #[case::two_byte_min(0x100, 4, 2, &[0, 1, 4, 0])]
    #[case::two_byte_max(0xffff, 8, 2, &[0xff, 0xff, 8, 0])]
    #[case::three_byte_min(0x1_0000, 4, 3, &[0, 0, 1, 4, 0, 0])]
    #[case::three_byte_max(0xff_ffff, 8, 3, &[0xff, 0xff, 0xff, 8, 0, 0])]
    #[case::four_byte_min(0x100_0000, 4, 4, &[0, 0, 0, 1, 4, 0, 0, 0])]
    #[case::four_byte_max(u32::MAX, 8, 4, &[0xff, 0xff, 0xff, 0xff, 8, 0, 0, 0])]
    #[case::element_size(2, 0x1_0000, 3, &[2, 0, 0, 0, 0, 1])]
    fn a_chunked_layout_uses_the_minimum_width_of_its_largest_dimension(
        #[case] dimension: u32,
        #[case] element_size: u32,
        #[case] width: u8,
        #[case] encoded: &[u8],
    ) {
        let message = DataLayout::encode_chunked(
            ChunkedLayoutFlags::NONE,
            &[dimension],
            element_size,
            ChunkIndexInfo::SingleChunk { filtered: None },
            StoredAddress::new(0x1000),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
        let mut expected = vec![
            data_layout::VERSION_FOUR,
            data_layout::CHUNKED_CLASS,
            data_layout::NO_CHUNKED_FLAGS,
            2,
            width,
        ];
        expected.extend_from_slice(encoded);
        expected.push(data_layout::SINGLE_CHUNK_INDEX);
        expected.extend_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(message, expected);
    }

    #[rstest]
    #[case::zero(0)]
    #[case::nine(9)]
    #[case::maximum(u8::MAX)]
    fn a_chunked_layout_rejects_an_unrepresentable_dimension_width(#[case] width: u8) {
        let err = DataLayout::parse(
            &[
                data_layout::VERSION_FOUR,
                data_layout::CHUNKED_CLASS,
                data_layout::NO_CHUNKED_FLAGS,
                2,
                width,
            ],
            8,
            8,
        )
        .unwrap_err();
        let FormatError::InvalidChunkGeometry(reason) = err else {
            panic!("expected InvalidChunkGeometry, got {err:?}");
        };
        assert_eq!(
            reason,
            "chunk dimension encoding length must be between 1 and 8 bytes"
        );
    }

    #[rstest]
    #[case::three(3)]
    #[case::five(5)]
    #[case::six(6)]
    #[case::seven(7)]
    fn a_chunked_layout_reports_truncated_dimensions(#[case] width: u8) {
        let err = DataLayout::parse(
            &[
                data_layout::VERSION_FOUR,
                data_layout::CHUNKED_CLASS,
                data_layout::NO_CHUNKED_FLAGS,
                2,
                width,
                1,
            ],
            8,
            8,
        )
        .unwrap_err();
        let FormatError::UnexpectedEof {
            expected,
            available,
        } = err
        else {
            panic!("expected UnexpectedEof, got {err:?}");
        };
        assert_eq!(expected, 5 + 2 * usize::from(width));
        assert_eq!(available, 6);
    }

    #[rstest]
    #[case::single_chunk(
        ChunkIndexInfo::SingleChunk { filtered: None },
        ChunkedLayoutFlags::NONE,
        ChunkIndexLayout::SingleChunk { filtered: None, address: Some(StoredAddress::new(0x1000)) }
    )]
    #[case::filtered_single_chunk(
        ChunkIndexInfo::SingleChunk { filtered: Some(FILTERED) },
        ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
        ChunkIndexLayout::SingleChunk { filtered: Some(FILTERED), address: Some(StoredAddress::new(0x1000)) }
    )]
    #[case::fixed_array(
        ChunkIndexInfo::FixedArray,
        ChunkedLayoutFlags::NONE,
        ChunkIndexLayout::FixedArray { address: Some(StoredAddress::new(0x1000)) }
    )]
    #[case::extensible_array(
        ChunkIndexInfo::ExtensibleArray,
        ChunkedLayoutFlags::NONE,
        ChunkIndexLayout::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(StoredAddress::new(0x1000)) }
    )]
    fn an_encoded_chunked_layout_parses_back_to_its_index(
        #[values(OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
        #[case] info: ChunkIndexInfo,
        #[case] flags: ChunkedLayoutFlags,
        #[case] index: ChunkIndexLayout,
    ) {
        let message = DataLayout::encode_chunked(
            ChunkedLayoutFlags::NONE,
            &[20],
            8,
            info,
            StoredAddress::new(0x1000),
            offset_width,
            LengthWidth::Four,
        )
        .unwrap();
        assert_eq!(
            DataLayout::parse_with_widths(
                &message,
                FormatWidths {
                    offsets: offset_width,
                    lengths: LengthWidth::Four
                }
            )
            .unwrap(),
            DataLayout::Chunked {
                flags,
                chunk_dimensions: vec![20, 8],
                index,
            }
        );
    }

    #[rstest]
    #[case::extensible_array_with_raw_partial_chunks(
        ChunkIndexInfo::ExtensibleArray,
        DONT_FILTER_PARTIAL_BOUND_CHUNKS,
        DONT_FILTER_PARTIAL_BOUND_CHUNKS
    )]
    #[case::extensible_array_with_a_single_index_flag(
        ChunkIndexInfo::ExtensibleArray,
        DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER,
        DONT_FILTER_PARTIAL_BOUND_CHUNKS
    )]
    #[case::unfiltered_single_chunk_with_a_single_index_flag(
        ChunkIndexInfo::SingleChunk { filtered: None },
        SINGLE_INDEX_WITH_FILTER,
        0
    )]
    #[case::filtered_single_chunk_with_raw_partial_chunks(
        ChunkIndexInfo::SingleChunk { filtered: Some(FILTERED) },
        DONT_FILTER_PARTIAL_BOUND_CHUNKS,
        DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER
    )]
    fn a_chunked_layout_stores_the_given_flags_and_the_single_index_flag_of_its_index(
        #[case] info: ChunkIndexInfo,
        #[case] given: u8,
        #[case] stored: u8,
    ) {
        let message = DataLayout::encode_chunked(
            ChunkedLayoutFlags::new(given),
            &[20],
            8,
            info,
            StoredAddress::new(0x1000),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
        assert_eq!(message[LAYOUT_PROPERTIES_OFFSET], stored);
        let DataLayout::Chunked { flags, .. } = DataLayout::parse(&message, 8, 8).unwrap() else {
            panic!("expected a chunked layout");
        };
        assert_eq!(flags, ChunkedLayoutFlags::new(stored));
    }

    #[rstest]
    #[case::fixed_array(ChunkIndexInfo::FixedArray, &[CHUNK_INDEX_FIXED_ARRAY, FIXED_ARRAY_PAGE_BITS])]
    #[case::extensible_array(ChunkIndexInfo::ExtensibleArray, &[CHUNK_INDEX_EXTENSIBLE_ARRAY, 32, 4, 4, 16, 10])]
    fn an_array_layout_stores_the_parameters_the_array_header_does(
        #[case] info: ChunkIndexInfo,
        #[case] indexing: &[u8],
    ) {
        let message = DataLayout::encode_chunked(
            ChunkedLayoutFlags::NONE,
            &[10],
            8,
            info,
            StoredAddress::new(0x4000),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
        let mut expected = vec![4, LAYOUT_CLASS_CHUNKED, 0, 2, 1, 10, 8];
        expected.extend_from_slice(indexing);
        expected.extend_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(message, expected);
    }

    #[rstest]
    #[case::one_byte(255, 1)]
    #[case::two_bytes(256, 2)]
    #[case::three_bytes(65_536, 3)]
    #[case::four_bytes(16_777_216, 4)]
    fn a_dimension_takes_the_narrowest_width_that_holds_the_largest(
        #[case] largest: u32,
        #[case] width: u8,
    ) {
        let message = DataLayout::encode_chunked(
            ChunkedLayoutFlags::NONE,
            &[1, largest],
            1,
            ChunkIndexInfo::FixedArray,
            StoredAddress::new(0),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
        assert_eq!(message[4], width);
        let DataLayout::Chunked {
            chunk_dimensions, ..
        } = DataLayout::parse(&message, 8, 8).unwrap()
        else {
            panic!("expected a chunked layout");
        };
        assert_eq!(chunk_dimensions, vec![1, u64::from(largest), 1]);
    }

    #[test]
    fn a_chunked_layout_of_more_dimensions_than_its_field_holds_is_an_error() {
        let err = DataLayout::encode_chunked(
            ChunkedLayoutFlags::NONE,
            &[1; 255],
            1,
            ChunkIndexInfo::FixedArray,
            StoredAddress::new(0),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry(
                "a chunked layout message stores at most 254 chunk dimensions"
            )
        );
    }

    #[rstest]
    fn an_encoded_contiguous_layout_parses_back_to_its_address_and_size(
        #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
        #[values(OffsetWidth::Two, OffsetWidth::Eight)] offset_width: OffsetWidth,
        #[values(LengthWidth::Four, LengthWidth::Eight)] length_width: LengthWidth,
    ) {
        let message = DataLayout::encode_contiguous(
            version,
            StoredAddress::new(0x800),
            24,
            offset_width,
            length_width,
        )
        .unwrap();
        assert_eq!(message[0], version.get());
        assert_eq!(
            DataLayout::parse_with_widths(
                &message,
                FormatWidths {
                    offsets: offset_width,
                    lengths: length_width
                }
            )
            .unwrap(),
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x800)),
                size: 24,
            }
        );
    }

    #[test]
    fn an_undefined_contiguous_address_parses_back_as_none() {
        let message = DataLayout::encode_contiguous(
            LayoutVersion::Four,
            StoredAddress::undefined(OffsetWidth::Four),
            0,
            OffsetWidth::Four,
            LengthWidth::Eight,
        )
        .unwrap();
        assert_eq!(
            DataLayout::parse(&message, 4, 8).unwrap(),
            DataLayout::Contiguous {
                address: None,
                size: 0,
            }
        );
    }

    #[rstest]
    fn an_encoded_compact_layout_parses_back_to_its_data(
        #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
    ) {
        let message = DataLayout::encode_compact(version, &[1, 2, 3]).unwrap();
        assert_eq!(message[0], version.get());
        assert_eq!(
            DataLayout::parse(&message, 8, 8).unwrap(),
            DataLayout::Compact {
                data: vec![1, 2, 3]
            }
        );
    }

    #[rstest]
    #[case::at_the_limit(
        OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET,
        Ok(OBJECT_HEADER_MESSAGE_MAX)
    )]
    #[case::past_the_limit(
        OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET + 1,
        Err(FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::DATA_LAYOUT.to_u16(),
            size: OBJECT_HEADER_MESSAGE_MAX + 1,
        })
    )]
    fn a_compact_layout_is_an_error_only_past_the_message_size_field(
        #[case] data_len: usize,
        #[case] expected: Result<usize, FormatError>,
    ) {
        assert_eq!(
            DataLayout::encode_compact(LayoutVersion::Four, &vec![0; data_len]).map(|m| m.len()),
            expected
        );
    }

    const FILTERED: FilteredSingleChunk = FilteredSingleChunk {
        filtered_size: 500,
        filter_mask: 3,
    };

    #[rstest]
    #[case::v3(LayoutVersion::Three)]
    #[case::v4(LayoutVersion::Four)]
    fn compact_decode_prefix_and_frame_track_exact_consumed_bytes(#[case] version: LayoutVersion) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let exact = DataLayout::encode_compact(version, &[0xaa, 0xbb, 0xcc]).unwrap();
        let mut with_tail = exact.clone();
        with_tail.extend_from_slice(&[0xde, 0xad]);

        let parsed = DecodedDataLayout::decode_prefix(&with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        let decoded = parsed.into_value();
        assert_eq!(decoded.version(), version);
        assert_eq!(decoded.compact_data_range(), Some(4..7));
        assert_eq!(decoded.chunked(), None);
        assert_eq!(decoded.index_fields(), None);
        assert_eq!(
            decoded.to_layout(),
            DataLayout::Compact {
                data: vec![0xaa, 0xbb, 0xcc],
            }
        );

        let framed = DecodedDataLayout::decode_frame(&exact, widths).unwrap();
        assert_eq!(framed, decoded);
        assert_eq!(
            DecodedDataLayout::decode_frame(&with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    }

    #[rstest]
    fn contiguous_decode_prefix_and_frame_track_exact_consumed_bytes(
        #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let exact = DataLayout::encode_contiguous(
            version,
            StoredAddress::new(0x1200),
            96,
            offsets,
            lengths,
        )
        .unwrap();
        let mut with_tail = exact.clone();
        with_tail.push(0x5a);

        let parsed = DecodedDataLayout::decode_prefix(&with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        let decoded = parsed.into_value();
        assert_eq!(decoded.version(), version);
        assert_eq!(decoded.compact_data_range(), None);
        assert_eq!(decoded.chunked(), None);
        assert_eq!(
            decoded.to_layout(),
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x1200)),
                size: 96,
            }
        );

        assert_eq!(
            DecodedDataLayout::decode_frame(&exact, widths).unwrap(),
            decoded
        );
        assert_eq!(
            DecodedDataLayout::decode_frame(&with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    }

    #[rstest]
    fn v3_chunked_decode_prefix_and_frame_retain_wire_facts(
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let mut exact = vec![LAYOUT_VERSION_3, LAYOUT_CLASS_CHUNKED, 3];
        exact.extend_from_slice(&0x2400_u64.to_le_bytes()[..usize::from(offsets.get())]);
        exact.extend_from_slice(&16_u32.to_le_bytes());
        exact.extend_from_slice(&32_u32.to_le_bytes());
        exact.extend_from_slice(&8_u32.to_le_bytes());
        let mut with_tail = exact.clone();
        with_tail.extend_from_slice(&[0xff, 0x00]);

        let parsed = DecodedDataLayout::decode_prefix(&with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        let decoded = parsed.into_value();
        assert_eq!(decoded.version(), LayoutVersion::Three);
        let chunked = decoded.chunked().unwrap();
        assert_eq!(chunked.flags(), ChunkedLayoutFlags::NONE);
        assert_eq!(chunked.dimension_width(), ChunkDimensionWidth::FOUR);
        assert_eq!(chunked.chunk_dimensions(), &[16, 32, 8]);
        assert_eq!(
            chunked.index(),
            ChunkIndexLayout::BTreeV1 {
                address: Some(StoredAddress::new(0x2400)),
            }
        );
        assert_eq!(
            chunked.index_parameters(),
            DecodedChunkIndexParameters::BTreeV1
        );
        assert_eq!(chunked.index_fields(), None);

        assert_eq!(
            DecodedDataLayout::decode_frame(&exact, widths).unwrap(),
            decoded
        );
        assert_eq!(
            DecodedDataLayout::decode_frame(&with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    }

    #[rstest]
    #[case::single_unfiltered(0, CHUNK_INDEX_SINGLE_CHUNK, false)]
    #[case::single_filtered(SINGLE_INDEX_WITH_FILTER, CHUNK_INDEX_SINGLE_CHUNK, true)]
    #[case::implicit(0, CHUNK_INDEX_IMPLICIT, false)]
    #[case::fixed_array(0, CHUNK_INDEX_FIXED_ARRAY, false)]
    #[case::extensible_array(0, CHUNK_INDEX_EXTENSIBLE_ARRAY, false)]
    #[case::btree_v2(0, CHUNK_INDEX_BTREE_V2, false)]
    fn v4_chunked_decode_prefix_and_frame_cover_all_index_types_and_widths(
        #[case] flags: u8,
        #[case] index_type: u8,
        #[case] filtered: bool,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
        #[values(1_u8, 2, 3, 4, 5, 6, 7, 8)] dimension_width: u8,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let dim_w = usize::from(dimension_width);
        let mut exact = vec![
            LAYOUT_VERSION_4,
            LAYOUT_CLASS_CHUNKED,
            flags,
            2,
            dimension_width,
        ];
        exact.extend_from_slice(&12_u64.to_le_bytes()[..dim_w]);
        exact.extend_from_slice(&8_u64.to_le_bytes()[..dim_w]);
        exact.push(index_type);
        let info_start = exact.len();
        match index_type {
            CHUNK_INDEX_SINGLE_CHUNK if filtered => {
                exact.extend_from_slice(&0x1234_u64.to_le_bytes()[..usize::from(lengths.get())]);
                exact.extend_from_slice(&0x0000_0005_u32.to_le_bytes());
            }
            CHUNK_INDEX_SINGLE_CHUNK | CHUNK_INDEX_IMPLICIT => {}
            CHUNK_INDEX_FIXED_ARRAY => exact.push(11),
            CHUNK_INDEX_EXTENSIBLE_ARRAY => exact.extend_from_slice(&[32, 4, 4, 16, 10]),
            CHUNK_INDEX_BTREE_V2 => {
                exact.extend_from_slice(&2048_u32.to_le_bytes());
                exact.extend_from_slice(&[100, 40]);
            }
            other => panic!("unexpected index type {other}"),
        }
        let address_start = exact.len();
        exact.extend_from_slice(&0x3400_u64.to_le_bytes()[..usize::from(offsets.get())]);
        let mut with_tail = exact.clone();
        with_tail.extend_from_slice(&[0xaa, 0xbb]);

        let parsed = DecodedDataLayout::decode_prefix(&with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        let decoded = parsed.into_value();
        assert_eq!(decoded.version(), LayoutVersion::Four);
        let chunked = decoded.chunked().unwrap();
        assert_eq!(chunked.dimension_width().get(), dimension_width);
        assert_eq!(chunked.chunk_dimensions(), &[12, 8]);
        assert_eq!(chunked.index().address(), Some(StoredAddress::new(0x3400)));

        match index_type {
            CHUNK_INDEX_SINGLE_CHUNK => {
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::SingleChunk
                );
                let Some(ChunkIndexFields::SingleChunk(field)) = chunked.index_fields() else {
                    panic!("expected SingleChunk field");
                };
                assert_eq!(field.range(), info_start..exact.len());
            }
            CHUNK_INDEX_IMPLICIT => {
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::Implicit
                );
                assert_eq!(chunked.index_fields(), None);
            }
            CHUNK_INDEX_FIXED_ARRAY => {
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::FixedArray { page_bits: 11 }
                );
                let Some(ChunkIndexFields::FixedArray { page_bits, address }) =
                    chunked.index_fields()
                else {
                    panic!("expected FixedArray field");
                };
                assert_eq!(*page_bits, 11);
                assert_eq!(address.range(), address_start..exact.len());
            }
            CHUNK_INDEX_EXTENSIBLE_ARRAY => {
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::ExtensibleArray {
                        creation: ExtensibleArrayCreationParameters::canonical(),
                    }
                );
                let Some(ChunkIndexFields::ExtensibleArray(address)) = chunked.index_fields()
                else {
                    panic!("expected ExtensibleArray field");
                };
                assert_eq!(address.range(), address_start..exact.len());
            }
            CHUNK_INDEX_BTREE_V2 => {
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::BTreeV2(BTreeV2IndexParameters {
                        node_size: 2048,
                        split_percent: 100,
                        merge_percent: 40,
                    })
                );
                assert_eq!(chunked.index_fields(), None);
            }
            other => panic!("unexpected index type {other}"),
        }

        assert_eq!(
            DecodedDataLayout::decode_frame(&exact, widths).unwrap(),
            decoded
        );
        assert_eq!(
            DecodedDataLayout::decode_frame(&with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    }

    #[test]
    fn virtual_layout_is_rejected_by_complete_codecs_and_separated_by_inspection() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let header_only = [LAYOUT_VERSION_4, LAYOUT_CLASS_VIRTUAL];
        let with_vds_body = [
            LAYOUT_VERSION_4,
            LAYOUT_CLASS_VIRTUAL,
            0x00,
            0x10,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x01,
            0x00,
            0x00,
            0x00,
        ];

        for bytes in [&header_only[..], &with_vds_body[..]] {
            assert_eq!(
                DecodedDataLayout::decode_prefix(bytes, widths).unwrap_err(),
                FormatError::UnsupportedVirtualLayout
            );
            assert_eq!(
                DecodedDataLayout::decode_frame(bytes, widths).unwrap_err(),
                FormatError::UnsupportedVirtualLayout
            );
            let DataLayoutInspection::VirtualHeader(header) =
                DataLayout::inspect_prefix(bytes, widths).unwrap()
            else {
                panic!("expected VirtualHeader inspection");
            };
            assert_eq!(header.inspected_len(), LAYOUT_PROPERTIES_OFFSET);
            let DataLayoutBody::VirtualHeader(body_header) =
                DataLayout::inspect_body(BorrowedBody::exact_object(bytes), widths).unwrap()
            else {
                panic!("expected VirtualHeader body inspection");
            };
            assert_eq!(body_header.inspected_len(), LAYOUT_PROPERTIES_OFFSET);
        }
    }

    #[test]
    fn object_header_record_layout_body_retains_allocated_tail_while_exact_object_rejects_it() {
        let widths = FormatWidths::from_sizes(4, 4).unwrap();
        let exact = DataLayout::encode_contiguous(
            LayoutVersion::Four,
            StoredAddress::new(0x400),
            64,
            widths.offsets,
            widths.lengths,
        )
        .unwrap();
        let mut allocated = exact.clone();
        allocated.extend_from_slice(&[0xaa, 0xbb, 0xcc]);

        let record_layout = MessageRecordLayout::PLAIN;
        let record_bytes = record_layout
            .prepare_raw_record(MessageType::DATA_LAYOUT, MessageFlags::NONE, 0, &allocated)
            .unwrap()
            .to_bytes()
            .unwrap();
        let record = record_layout
            .next_message(&record_bytes, 0)
            .unwrap()
            .unwrap();

        let DataLayoutBody::Complete(typed) =
            DataLayout::inspect_body(record.body_with_origin(), widths).unwrap()
        else {
            panic!("expected Complete layout body");
        };
        assert_eq!(typed.consumed(), exact.len());
        assert_eq!(typed.tail(), &[0xaa, 0xbb, 0xcc]);
        assert_eq!(typed.tail_range(), exact.len()..allocated.len());
        assert_eq!(
            typed.value().to_layout(),
            DataLayout::Contiguous {
                address: Some(StoredAddress::new(0x400)),
                size: 64,
            }
        );

        let exact_body =
            DataLayout::inspect_body(BorrowedBody::exact_object(&exact), widths).unwrap();
        let DataLayoutBody::Complete(exact_typed) = exact_body else {
            panic!("expected Complete exact layout body");
        };
        assert!(exact_typed.tail().is_empty());

        assert_eq!(
            DataLayout::inspect_body(BorrowedBody::exact_object(&allocated), widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: allocated.len(),
            }
        );
    }

    #[rstest]
    #[case::v3_empty(LayoutVersion::Three, &[])]
    #[case::v3_nonempty(LayoutVersion::Three, &[0x11, 0x22, 0x33])]
    #[case::v4_empty(LayoutVersion::Four, &[])]
    #[case::v4_nonempty(LayoutVersion::Four, &[0xaa, 0xbb, 0xcc, 0xdd])]
    fn prepared_compact_layout_encodes_into_bounded_slice_and_round_trips(
        #[case] version: LayoutVersion,
        #[case] payload: &[u8],
    ) {
        let prepared = PreparedDataLayout::compact(version, payload).unwrap();
        let len = prepared.encoded_len();
        assert_eq!(len, COMPACT_DATA_OFFSET + payload.len());
        assert_eq!(prepared.encoded_size(), len);
        assert_eq!(prepared.version(), version);
        assert_eq!(
            prepared.compact_data_range(),
            Some(COMPACT_DATA_OFFSET..len)
        );
        assert_eq!(prepared.index_fields(), None);

        let mut short = vec![0xa5; len - 1];
        assert_eq!(
            prepared.encode_into(&mut short),
            Err(UnexpectedEof::new(len, len - 1))
        );
        assert!(short.iter().all(|&byte| byte == 0xa5));

        let mut output = vec![0x5a; len + 1];
        assert_eq!(prepared.encode_into(&mut output), Ok(len));
        assert_eq!(output[len], 0x5a);
        assert_eq!(&output[..len], prepared.to_bytes().as_slice());

        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let decoded = DecodedDataLayout::decode_frame(&output[..len], widths).unwrap();
        assert_eq!(decoded.version(), version);
        assert_eq!(decoded.compact_data_range(), prepared.compact_data_range());
        assert_eq!(
            decoded.into_layout(),
            DataLayout::Compact {
                data: payload.to_vec(),
            }
        );
    }

    #[rstest]
    #[case::at_limit(
        OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET,
        Ok(OBJECT_HEADER_MESSAGE_MAX)
    )]
    #[case::past_limit(
        OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET + 1,
        Err(FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::DATA_LAYOUT.to_u16(),
            size: OBJECT_HEADER_MESSAGE_MAX + 1,
        })
    )]
    fn prepared_compact_layout_rejects_payloads_past_message_limit(
        #[case] data_len: usize,
        #[case] expected: Result<usize, FormatError>,
    ) {
        let payload = vec![0_u8; data_len];
        assert_eq!(
            PreparedDataLayout::compact(LayoutVersion::Four, &payload)
                .map(|layout| layout.encoded_len()),
            expected
        );
    }

    #[rstest]
    fn prepared_contiguous_layout_encodes_into_bounded_slice_and_round_trips(
        #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
        #[values(None, Some(StoredAddress::new(0x1234)))] address: Option<StoredAddress>,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let size = if address.is_some() { 0x0456 } else { 0 };
        let prepared = PreparedDataLayout::contiguous(version, address, size, widths).unwrap();
        let len = prepared.encoded_len();
        assert_eq!(
            len,
            LAYOUT_PROPERTIES_OFFSET + usize::from(offsets.get()) + usize::from(lengths.get())
        );
        assert_eq!(prepared.version(), version);
        assert_eq!(prepared.compact_data_range(), None);
        assert_eq!(prepared.index_fields(), None);

        let mut short = vec![0xa5; len - 1];
        assert_eq!(
            prepared.encode_into(&mut short),
            Err(UnexpectedEof::new(len, len - 1))
        );
        assert!(short.iter().all(|&byte| byte == 0xa5));

        let mut output = vec![0x5a; len + 1];
        assert_eq!(prepared.encode_into(&mut output), Ok(len));
        assert_eq!(output[len], 0x5a);
        assert_eq!(&output[..len], prepared.to_bytes().as_slice());

        let decoded = DecodedDataLayout::decode_frame(&output[..len], widths).unwrap();
        assert_eq!(decoded.version(), version);
        assert_eq!(
            decoded.into_layout(),
            DataLayout::Contiguous { address, size }
        );
    }

    #[rstest]
    #[case::two_address_overflow(
        OffsetWidth::Two,
        LengthWidth::Eight,
        Some(StoredAddress::new(0x1_0000)),
        1,
        FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
    )]
    #[case::four_address_overflow(
        OffsetWidth::Four,
        LengthWidth::Eight,
        Some(StoredAddress::new(0x1_0000_0000)),
        1,
        FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 }
    )]
    #[case::two_defined_undefined(
        OffsetWidth::Two,
        LengthWidth::Eight,
        Some(StoredAddress::new(0xffff)),
        1,
        FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 }
    )]
    #[case::four_defined_undefined(
        OffsetWidth::Four,
        LengthWidth::Eight,
        Some(StoredAddress::new(0xffff_ffff)),
        1,
        FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 }
    )]
    #[case::eight_defined_undefined(
        OffsetWidth::Eight,
        LengthWidth::Eight,
        Some(StoredAddress::new(u64::MAX)),
        1,
        FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 }
    )]
    #[case::two_length_overflow(
        OffsetWidth::Eight,
        LengthWidth::Two,
        Some(StoredAddress::new(0x100)),
        0x1_0000,
        FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
    )]
    #[case::four_length_overflow(
        OffsetWidth::Eight,
        LengthWidth::Four,
        Some(StoredAddress::new(0x100)),
        0x1_0000_0000,
        FormatError::LengthTooLarge { length: 0x1_0000_0000, length_size: 4 }
    )]
    fn prepared_contiguous_layout_rejects_unrepresentable_addresses_and_lengths(
        #[case] offsets: OffsetWidth,
        #[case] lengths: LengthWidth,
        #[case] address: Option<StoredAddress>,
        #[case] size: u64,
        #[case] expected: FormatError,
    ) {
        let widths = FormatWidths { offsets, lengths };
        assert_eq!(
            PreparedDataLayout::contiguous(LayoutVersion::Four, address, size, widths).unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::single_unfiltered(ChunkIndexV4::SingleChunk {
        filtered: None,
        address: Some(StoredAddress::new(0x2400)),
    })]
    #[case::single_filtered(ChunkIndexV4::SingleChunk {
        filtered: Some(FilteredSingleChunk {
            filtered_size: 0x1234,
            filter_mask: 5,
        }),
        address: Some(StoredAddress::new(0x2400)),
    })]
    #[case::single_unallocated(ChunkIndexV4::SingleChunk {
        filtered: Some(FilteredSingleChunk {
            filtered_size: 0,
            filter_mask: 0,
        }),
        address: None,
    })]
    #[case::implicit(ChunkIndexV4::Implicit {
        address: Some(StoredAddress::new(0x2400)),
    })]
    #[case::fixed_array(ChunkIndexV4::FixedArray {
        page_bits: 11,
        address: Some(StoredAddress::new(0x2400)),
    })]
    #[case::extensible_array(ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: Some(StoredAddress::new(0x2400)),
    })]
    #[case::btree_v2(ChunkIndexV4::BTreeV2 {
        parameters: BTreeV2IndexParameters {
            node_size: 2048,
            split_percent: 100,
            merge_percent: 40,
        },
        address: Some(StoredAddress::new(0x2400)),
    })]
    fn prepared_chunked_v4_layout_round_trips_across_index_types_and_widths(
        #[case] index: ChunkIndexV4,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
        #[values(1_u8, 2, 3, 4, 5, 6, 7, 8)] raw_dim_width: u8,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let dim_width = ChunkDimensionWidth::try_from(raw_dim_width).unwrap();
        let largest = 1_u64 << (8 * (usize::from(raw_dim_width) - 1));
        let dims = [largest, 8];
        let prepared = PreparedDataLayout::chunked_v4(
            ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
            &dims,
            Some(dim_width),
            index,
            widths,
        )
        .unwrap();
        let len = prepared.encoded_len();

        let mut short = vec![0xa5; len - 1];
        assert_eq!(
            prepared.encode_into(&mut short),
            Err(UnexpectedEof::new(len, len - 1))
        );
        assert!(short.iter().all(|&byte| byte == 0xa5));

        let mut output = vec![0x5a; len + 1];
        assert_eq!(prepared.encode_into(&mut output), Ok(len));
        assert_eq!(output[len], 0x5a);
        assert_eq!(&output[..len], prepared.to_bytes().as_slice());

        let decoded = DecodedDataLayout::decode_frame(&output[..len], widths).unwrap();
        assert_eq!(decoded.version(), LayoutVersion::Four);
        let chunked = decoded.chunked().unwrap();
        assert_eq!(chunked.dimension_width(), dim_width);
        assert_eq!(chunked.chunk_dimensions(), &dims);
        assert_eq!(prepared.index_fields().as_ref(), chunked.index_fields());

        match index {
            ChunkIndexV4::SingleChunk { filtered, address } => {
                assert_eq!(
                    chunked.index(),
                    ChunkIndexLayout::SingleChunk { filtered, address }
                );
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::SingleChunk
                );
            }
            ChunkIndexV4::Implicit { address } => {
                assert_eq!(chunked.index(), ChunkIndexLayout::Implicit { address });
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::Implicit
                );
            }
            ChunkIndexV4::FixedArray { page_bits, address } => {
                assert_eq!(chunked.index(), ChunkIndexLayout::FixedArray { address });
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::FixedArray { page_bits }
                );
            }
            ChunkIndexV4::ExtensibleArray { creation, address } => {
                assert_eq!(
                    chunked.index(),
                    ChunkIndexLayout::ExtensibleArray { creation, address }
                );
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::ExtensibleArray { creation }
                );
            }
            ChunkIndexV4::BTreeV2 {
                parameters,
                address,
            } => {
                assert_eq!(chunked.index(), ChunkIndexLayout::BTreeV2 { address });
                assert_eq!(
                    chunked.index_parameters(),
                    DecodedChunkIndexParameters::BTreeV2(parameters)
                );
            }
        }
    }

    #[test]
    fn prepared_chunked_layout_rejects_invalid_dimensions_parameters_and_addresses() {
        let widths = FormatWidths::from_sizes(2, 2).unwrap();
        let implicit = ChunkIndexV4::Implicit { address: None };

        assert_eq!(
            PreparedDataLayout::chunked(ChunkedLayoutFlags::NONE, &[], 4, implicit, widths)
                .unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "chunked layout requires at least one chunk dimension"
            )
        );
        assert_eq!(
            PreparedDataLayout::chunked(ChunkedLayoutFlags::NONE, &[1; 255], 4, implicit, widths)
                .unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "a chunked layout message stores at most 254 chunk dimensions"
            )
        );
        assert_eq!(
            PreparedDataLayout::chunked(ChunkedLayoutFlags::NONE, &[0], 4, implicit, widths)
                .unwrap_err(),
            FormatError::InvalidChunkGeometry("chunk dimensions must be nonzero")
        );
        assert_eq!(
            PreparedDataLayout::chunked(ChunkedLayoutFlags::NONE, &[4], 0, implicit, widths)
                .unwrap_err(),
            FormatError::InvalidChunkGeometry("chunk element size must be nonzero")
        );

        assert_eq!(
            PreparedDataLayout::chunked_v4(ChunkedLayoutFlags::NONE, &[4], None, implicit, widths)
                .unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "chunked layout requires at least one chunk dimension and an element size"
            )
        );
        assert_eq!(
            PreparedDataLayout::chunked_v4(
                ChunkedLayoutFlags::NONE,
                &[1; 256],
                None,
                implicit,
                widths
            )
            .unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "a chunked layout message stores at most 255 dimension entries"
            )
        );
        assert_eq!(
            PreparedDataLayout::chunked_v4(
                ChunkedLayoutFlags::NONE,
                &[4, 0],
                None,
                implicit,
                widths
            )
            .unwrap_err(),
            FormatError::InvalidChunkGeometry("chunk dimensions must be nonzero")
        );
        assert_eq!(
            PreparedDataLayout::chunked_v4(
                ChunkedLayoutFlags::NONE,
                &[0x100, 4],
                Some(ChunkDimensionWidth::try_from(1).unwrap()),
                implicit,
                widths
            )
            .unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "chunk dimension exceeds the selected dimension encoding width"
            )
        );

        assert_eq!(
            PreparedDataLayout::chunked(
                ChunkedLayoutFlags::NONE,
                &[4],
                4,
                ChunkIndexV4::FixedArray {
                    page_bits: 64,
                    address: None,
                },
                widths
            )
            .unwrap_err(),
            FormatError::InvalidFixedArrayGeometry
        );
        for parameters in [
            BTreeV2IndexParameters {
                node_size: 0,
                split_percent: 100,
                merge_percent: 40,
            },
            BTreeV2IndexParameters {
                node_size: 512,
                split_percent: 0,
                merge_percent: 40,
            },
            BTreeV2IndexParameters {
                node_size: 512,
                split_percent: 101,
                merge_percent: 40,
            },
            BTreeV2IndexParameters {
                node_size: 512,
                split_percent: 100,
                merge_percent: 0,
            },
            BTreeV2IndexParameters {
                node_size: 512,
                split_percent: 100,
                merge_percent: 101,
            },
        ] {
            assert_eq!(
                PreparedDataLayout::chunked(
                    ChunkedLayoutFlags::NONE,
                    &[4],
                    4,
                    ChunkIndexV4::BTreeV2 {
                        parameters,
                        address: None,
                    },
                    widths
                )
                .unwrap_err(),
                FormatError::InvalidChunkGeometry("invalid B-tree v2 chunk index parameters")
            );
        }

        assert_eq!(
            PreparedDataLayout::chunked(
                ChunkedLayoutFlags::NONE,
                &[4],
                4,
                ChunkIndexV4::SingleChunk {
                    filtered: Some(FilteredSingleChunk {
                        filtered_size: 0x1_0000,
                        filter_mask: 0,
                    }),
                    address: Some(StoredAddress::new(0x100)),
                },
                widths
            )
            .unwrap_err(),
            FormatError::LengthTooLarge {
                length: 0x1_0000,
                length_size: 2,
            }
        );
        assert_eq!(
            PreparedDataLayout::chunked(
                ChunkedLayoutFlags::NONE,
                &[4],
                4,
                ChunkIndexV4::Implicit {
                    address: Some(StoredAddress::new(0xffff)),
                },
                widths
            )
            .unwrap_err(),
            FormatError::DefinedAddressIsUndefined {
                address: 0xffff,
                offset_size: 2,
            }
        );
        assert_eq!(
            PreparedDataLayout::chunked(
                ChunkedLayoutFlags::NONE,
                &[4],
                4,
                ChunkIndexV4::Implicit {
                    address: Some(StoredAddress::new(0x1_0000)),
                },
                widths
            )
            .unwrap_err(),
            FormatError::AddressTooLarge {
                address: 0x1_0000,
                offset_size: 2,
            }
        );
    }

    #[rstest]
    #[case::single_unfiltered(ChunkIndexV4::SingleChunk { filtered: None, address: None })]
    #[case::single_filtered(ChunkIndexV4::SingleChunk {
        filtered: Some(FilteredSingleChunk {
            filtered_size: 0,
            filter_mask: 0,
        }),
        address: None,
    })]
    #[case::fixed_array(ChunkIndexV4::FixedArray { page_bits: 10, address: None })]
    #[case::extensible_array(ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: None,
    })]
    fn encoded_index_field_writes_bounded_bytes_and_leaves_short_buffer_unchanged(
        #[case] index: ChunkIndexV4,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    ) {
        let widths = FormatWidths { offsets, lengths };
        let prepared =
            PreparedDataLayout::chunked(ChunkedLayoutFlags::NONE, &[8], 4, index, widths).unwrap();
        let mut body = prepared.to_bytes();
        let fields = prepared.index_fields().unwrap();
        let new_address = StoredAddress::new(0x2345);

        let (range, encoded) = match fields {
            ChunkIndexFields::SingleChunk(field) => (
                field.range(),
                field
                    .encode(Some(ChunkRecord {
                        address: new_address,
                        stored_size: 0x0567,
                        filter_mask: 3,
                    }))
                    .unwrap(),
            ),
            ChunkIndexFields::FixedArray { address, .. }
            | ChunkIndexFields::ExtensibleArray(address) => {
                (address.range(), address.encode(Some(new_address)).unwrap())
            }
        };

        assert_eq!(encoded.encoded_len(), range.len());
        let mut short = vec![0xaa; range.len() - 1];
        assert_eq!(
            encoded.encode_into(&mut short),
            Err(UnexpectedEof::new(range.len(), range.len() - 1))
        );
        assert!(short.iter().all(|&byte| byte == 0xaa));

        assert_eq!(
            encoded.encode_into(&mut body[range.clone()]),
            Ok(range.len())
        );
        assert_eq!(&body[range], encoded.as_bytes());

        let decoded = DecodedDataLayout::decode_frame(&body, widths).unwrap();
        assert_eq!(
            decoded.chunked().unwrap().index().address(),
            Some(new_address)
        );
    }

    #[test]
    fn data_layout_decode_entry_points_delegate_to_decoded_data_layout() {
        let widths = FormatWidths::from_sizes(4, 2).unwrap();
        let exact = PreparedDataLayout::contiguous(
            LayoutVersion::Four,
            Some(StoredAddress::new(0x1000)),
            256,
            widths,
        )
        .unwrap()
        .to_bytes();
        let mut with_tail = exact.clone();
        with_tail.extend_from_slice(&[0xaa, 0xbb]);

        assert_eq!(
            DataLayout::decode_prefix(&with_tail, widths).unwrap(),
            DecodedDataLayout::decode_prefix(&with_tail, widths).unwrap()
        );
        assert_eq!(
            DataLayout::decode_frame(&exact, widths).unwrap(),
            DecodedDataLayout::decode_frame(&exact, widths).unwrap()
        );
        assert_eq!(
            DataLayout::decode_frame(&with_tail, widths),
            Err(FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            })
        );
    }
}

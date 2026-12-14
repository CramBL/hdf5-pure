use alloc::vec::Vec;
use core::num::{NonZeroU8, NonZeroUsize};
use core::ops::Range;

use super::read;
use super::write::ChunkIndexV4;
use crate::address::RelativeAddress;
use crate::bytes::{self, UnexpectedEof};
use crate::chunk_record::ChunkRecord;
use crate::codec::{DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;
use crate::extensible_array::ExtensibleArrayCreationParameters;
use crate::object_header::{BorrowedBody, TypedBody};
use crate::width::{self, FormatWidths, LengthWidth, OffsetWidth};

/// Parsed HDF5 data layout message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DataLayout {
    /// Compact: data stored inline in the message.
    Compact {
        /// The inline raw data bytes.
        data: Vec<u8>,
    },
    /// Contiguous: data stored at a single address in the file.
    Contiguous {
        /// File address of the data, or `None` if undefined (all 0xFF).
        address: Option<RelativeAddress>,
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
    /// Decodes a compact, contiguous, or chunked layout message at the start of `data`.
    ///
    /// Delegates to [`read::DataLayout::decode_prefix`]. Use [`Self::inspect_prefix`] to
    /// recognize version 4 virtual layout messages without rejecting them.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`read::DataLayout::decode_prefix`].
    pub fn decode_prefix(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<Parsed<read::DataLayout>, FormatError> {
        read::DataLayout::decode_prefix(data, widths)
    }

    /// Decodes a compact, contiguous, or chunked layout message that occupies all of `frame`.
    ///
    /// Delegates to [`read::DataLayout::decode_frame`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`read::DataLayout::decode_frame`].
    pub fn decode_frame(
        frame: &[u8],
        widths: FormatWidths,
    ) -> Result<read::DataLayout, FormatError> {
        read::DataLayout::decode_frame(frame, widths)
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
    /// Returns the errors of [`read::DataLayout::decode_prefix`], except
    /// [`FormatError::UnsupportedVirtualLayout`].
    pub fn inspect_prefix(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<DataLayoutInspection, FormatError> {
        match read::DataLayout::decode_prefix(data, widths) {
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
    /// Returns the errors of [`BorrowedBody::decode`] for [`read::DataLayout`],
    /// except [`FormatError::UnsupportedVirtualLayout`].
    pub fn inspect_body<'a>(
        body: BorrowedBody<'a>,
        widths: FormatWidths,
    ) -> Result<DataLayoutBody<'a>, FormatError> {
        match body.decode::<read::DataLayout>(widths) {
            Ok(decoded) => Ok(DataLayoutBody::Complete(decoded)),
            Err(FormatError::UnsupportedVirtualLayout) => {
                Ok(DataLayoutBody::VirtualHeader(VirtualLayoutHeader::new()))
            }
            Err(error) => Err(error),
        }
    }
}

/// Result of inspecting a data layout message prefix with [`DataLayout::inspect_prefix`].
#[derive(Debug, PartialEq)]
pub enum DataLayoutInspection {
    /// A compact, contiguous, or chunked layout decoded with its consumed byte count.
    Complete(Parsed<read::DataLayout>),
    /// The two-byte header of a version 4 virtual layout message.
    VirtualHeader(VirtualLayoutHeader),
}

/// Result of inspecting a borrowed data layout message body with [`DataLayout::inspect_body`].
#[derive(Debug, PartialEq)]
pub enum DataLayoutBody<'a> {
    /// A compact, contiguous, or chunked layout decoded under the body's framing rule.
    Complete(TypedBody<'a, read::DataLayout>),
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
/// [`read::DataLayout::index_fields`] and
/// [`write::DataLayout::index_fields`][super::write::DataLayout::index_fields] return
/// these fields. Each field holds its encoded widths, including when the reference is undefined.
///
/// # Examples
///
/// Replacing a filtered Single Chunk reference at independent address and length widths:
///
/// ```
/// use hdf5_pure_core::RelativeAddress;
/// use hdf5_pure_core::__private::RelativeAddressExt;
/// use hdf5_pure_format::{__private as format, FormatError};
/// use format::Encode;
///
/// let widths = format::FormatWidths::from_sizes(2, 4)?;
/// let index = format::ChunkIndexV4::SingleChunk {
///     filtered: Some(format::FilteredSingleChunk { filtered_size: 0, filter_mask: 0 }),
///     address: None,
/// };
/// let mut body = format::write::DataLayout::chunked(
///     format::ChunkedLayoutFlags::NONE, &[4], 4, index, widths,
/// )?.to_bytes()?;
/// let decoded = format::DataLayout::decode_frame(&body, widths)?;
/// let Some(format::ChunkIndexFields::SingleChunk(field)) = decoded.index_fields() else {
///     panic!("expected a Single Chunk reference");
/// };
/// let encoded = field.encode(Some(format::ChunkRecord {
///     address: RelativeAddress::new(0x1234), stored_size: 70_000, filter_mask: 3,
/// }))?;
/// assert_eq!(encoded.as_bytes(), &[0x70, 0x11, 1, 0, 3, 0, 0, 0, 0x34, 0x12]);
/// body[field.range()].copy_from_slice(encoded.as_bytes());
/// let parsed = format::DataLayout::decode_frame(&body, widths)?.into_layout();
/// assert!(matches!(parsed, format::DataLayout::Chunked {
///     index: format::ChunkIndexLayout::SingleChunk { address: Some(_), .. }, ..
/// }));
/// # Ok::<(), FormatError>(())
/// ```
///
/// Replacing an array's header address, preserving its creation parameters:
///
/// ```
/// use hdf5_pure_core::RelativeAddress;
/// use hdf5_pure_core::__private::RelativeAddressExt;
/// use hdf5_pure_format::{__private as format, FormatError};
/// use format::Encode;
///
/// let widths = format::FormatWidths::from_sizes(4, 2)?;
/// let mut body = format::write::DataLayout::chunked(
///     format::ChunkedLayoutFlags::NONE,
///     &[4],
///     4,
///     format::ChunkIndexV4::FixedArray { page_bits: 10, address: None },
///     widths,
/// )?.to_bytes()?;
/// let decoded = format::DataLayout::decode_frame(&body, widths)?;
/// let Some(format::ChunkIndexFields::FixedArray { page_bits, address }) = decoded.index_fields() else {
///     panic!("expected a Fixed Array reference");
/// };
/// assert_eq!(*page_bits, 10);
/// let encoded = address.encode(Some(RelativeAddress::new(512)))?;
/// body[address.range()].copy_from_slice(encoded.as_bytes());
/// assert_eq!(format::DataLayout::decode_frame(&body, widths)?.into_layout(),
///     format::DataLayout::Chunked {
///         flags: format::ChunkedLayoutFlags::NONE, chunk_dimensions: vec![4, 4],
///         index: format::ChunkIndexLayout::FixedArray {
///             address: Some(RelativeAddress::new(512)),
///         },
///     });
/// # Ok::<(), FormatError>(())
/// ```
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
/// [`ChunkIndexFields`] for an example of replacing a reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingleChunkField {
    pub(super) range: Range<usize>,
    pub(super) widths: FormatWidths,
    pub(super) filtered: bool,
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
    pub fn encode(&self, record: Option<ChunkRecord>) -> Result<IndexFieldBytes, FormatError> {
        let Self {
            range,
            widths,
            filtered,
        } = self;
        let mut field = IndexFieldBytes::new(range.len())?;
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
/// See [`ChunkIndexFields`] for an example of replacing the address.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexAddressField {
    pub(super) range: Range<usize>,
    pub(super) offsets: OffsetWidth,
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
    pub fn encode(&self, address: Option<RelativeAddress>) -> Result<IndexFieldBytes, FormatError> {
        let Self { range, offsets } = self;
        let mut field = IndexFieldBytes::new(range.len())?;
        field.write_address(0, address, *offsets)?;
        Ok(field)
    }
}

/// Encoded layout reference bytes, stored in a fixed-size buffer.
///
/// [`SingleChunkField::encode`] and [`IndexAddressField::encode`] check the values before
/// returning this buffer. It implements [`Encode`] for writing into a bounded slice, and
/// [`Self::as_bytes`] returns the encoded bytes. The caller updates the containing object header
/// and its checksum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexFieldBytes {
    bytes: [u8; MAX_INDEX_REFERENCE_LEN],
    length: NonZeroUsize,
}

impl IndexFieldBytes {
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
        address: Option<RelativeAddress>,
        offsets: OffsetWidth,
    ) -> Result<(), FormatError> {
        match address {
            Some(address) => {
                bytes::write_defined_stored_address_at(&mut self.bytes, position, address, offsets)
            }
            None => bytes::write_stored_address_at(
                &mut self.bytes,
                position,
                RelativeAddress::undefined(offsets),
                offsets,
            ),
        }
    }
}

impl Encode for IndexFieldBytes {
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

impl Sealed for IndexFieldBytes {}

// "The Data Layout Message", format specification version 4.0, defines a version 4 filtered
// Single Chunk reference's length, mask, and address fields.
pub(super) const MAX_INDEX_REFERENCE_LEN: usize =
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
    pub const fn partial_edge_chunks_stored_unfiltered(self) -> bool {
        self.0 & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0
    }

    /// Returns `true` if the Single Chunk indexing information stores a
    /// filtered chunk's size and filter mask, [`SINGLE_INDEX_WITH_FILTER`].
    pub(super) const fn single_index_with_filter(self) -> bool {
        self.0 & SINGLE_INDEX_WITH_FILTER != 0
    }

    /// Returns the Flags byte a message stores beside `index`, with the
    /// [`SINGLE_INDEX_WITH_FILTER`] bit taken from `index`.
    pub(super) const fn stored_with_v4(self, index: ChunkIndexV4) -> u8 {
        let flags = self.0 & !SINGLE_INDEX_WITH_FILTER;
        match index {
            ChunkIndexV4::SingleChunk {
                filtered: Some(_), ..
            } => flags | SINGLE_INDEX_WITH_FILTER,
            ChunkIndexV4::SingleChunk { filtered: None, .. }
            | ChunkIndexV4::Implicit { .. }
            | ChunkIndexV4::FixedArray { .. }
            | ChunkIndexV4::ExtensibleArray { .. }
            | ChunkIndexV4::BTreeV2 { .. } => flags,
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
        address: Option<RelativeAddress>,
    },
    /// One chunk holds the whole dataset, and the message stores the address of
    /// that chunk itself.
    SingleChunk {
        /// The chunk's stored size and filter mask, present where the layout
        /// flags mark the chunk as filtered.
        filtered: Option<FilteredSingleChunk>,
        /// Address of the single chunk.
        address: Option<RelativeAddress>,
    },
    /// The chunks lie in one array in the order of their coordinates, and a
    /// reader computes a chunk's address from its position.
    Implicit {
        /// Base address of the array of chunks.
        address: Option<RelativeAddress>,
    },
    /// A fixed array indexes the chunks of a dataspace of fixed maximum
    /// dimensions.
    FixedArray {
        /// Address of the fixed array header.
        address: Option<RelativeAddress>,
    },
    /// An extensible array indexes the chunks of a dataspace with one unlimited
    /// dimension.
    ExtensibleArray {
        /// The checked creation parameters stored before the header address.
        creation: ExtensibleArrayCreationParameters,
        /// Address of the extensible array header.
        address: Option<RelativeAddress>,
    },
    /// A version 2 B-tree indexes the chunks of a dataspace with more than one
    /// unlimited dimension.
    BTreeV2 {
        /// Address of the B-tree's header.
        address: Option<RelativeAddress>,
    },
}

impl ChunkIndexLayout {
    /// Returns the address stored with the index, whichever index it is.
    pub fn address(self) -> Option<RelativeAddress> {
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

/// The version of a data layout message, of the two [`read::DataLayout`] reads.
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
pub(super) const LAYOUT_VERSION_3: u8 = 3;

/// The layout message version whose chunked property description stores an
/// indexing type, and the first that defines the virtual storage class, from the
/// same table as [`LAYOUT_VERSION_3`].
pub(super) const LAYOUT_VERSION_4: u8 = 4;

/// Compact storage, from the Layout Class table of "The Data Layout Message",
/// version 4.0.
pub const LAYOUT_CLASS_COMPACT: u8 = 0;

/// Contiguous storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
pub(super) const LAYOUT_CLASS_CONTIGUOUS: u8 = 1;

/// Chunked storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
pub(super) const LAYOUT_CLASS_CHUNKED: u8 = 2;

/// Virtual storage, from the same table as [`LAYOUT_CLASS_COMPACT`].
pub(super) const LAYOUT_CLASS_VIRTUAL: u8 = 3;

/// The Single Chunk indexing type, from the Chunk Indexing Type table of "The
/// Data Layout Message", version 4.0.
pub(super) const CHUNK_INDEX_SINGLE_CHUNK: u8 = 1;

/// The Implicit indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
pub(super) const CHUNK_INDEX_IMPLICIT: u8 = 2;

/// The Fixed Array indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
pub(super) const CHUNK_INDEX_FIXED_ARRAY: u8 = 3;

/// The Extensible Array indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
pub(super) const CHUNK_INDEX_EXTENSIBLE_ARRAY: u8 = 4;

/// The version 2 B-tree indexing type, from the same table as
/// [`CHUNK_INDEX_SINGLE_CHUNK`].
pub(super) const CHUNK_INDEX_BTREE_V2: u8 = 5;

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
pub(super) const FILTER_MASK_LEN: usize = 4;

/// Width of the fixed prefix of a version 4 chunked data layout message: version,
/// class, flags, dimensionality, and dimension encoding width, from "The Data Layout
/// Message", version 4.0.
pub(super) const CHUNKED_V4_HEADER_LEN: usize = LAYOUT_PROPERTIES_OFFSET + 3;

/// Width of the Fixed Array indexing information: the Page Bits parameter.
pub(super) const FIXED_ARRAY_INFO_LEN: usize = 1;

/// Width of the Extensible Array indexing information: the Max Bits, Index
/// Elements, Min Pointers, Min Elements and Page Bits parameters.
pub(super) const EXTENSIBLE_ARRAY_INFO_LEN: usize = 5;

/// Width of the version 2 B-tree indexing information: Node Size (4 bytes),
/// Split Percent (1 byte), and Merge Percent (1 byte), from "The Data Layout
/// Message", version 4.0.
pub(super) const BTREE_V2_INFO_LEN: usize = 6;

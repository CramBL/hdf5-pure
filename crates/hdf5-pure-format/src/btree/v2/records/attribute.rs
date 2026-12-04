use alloc::vec::Vec;
use core::num::NonZeroU16;

use super::raw::NAME_HASH_LEN;
use crate::btree::v2::BTreeV2Record;
use crate::bytes;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;
use crate::fractal_heap::{FractalHeapIdLayout, FractalHeapIdView};
use crate::message_flags::MessageFlags;
use crate::shared_message::FHEAP_ID_LEN;

impl BTreeV2Record {
    /// Returns the heap ID that opens a type 8 or type 9 record of an attribute index, or `None`
    /// if the record is shorter than `heap_id_length` bytes.
    pub fn attribute_heap_id(&self, heap_id_length: u16) -> Option<&[u8]> {
        self.data.get(..usize::from(heap_id_length))
    }

    /// Returns the creation order in a type 8 or type 9 record of an attribute index, past a heap
    /// ID of `heap_id_length` bytes and the message flags, or `None` if the record ends before it.
    pub fn attribute_creation_order(&self, heap_id_length: u16) -> Option<u32> {
        let at = usize::from(heap_id_length) + usize::from(MESSAGE_FLAGS_LEN);
        self.data
            .get(at..)
            .and_then(|rest| rest.first_chunk())
            .map(|&bytes| u32::from_le_bytes(bytes))
    }
}

/// A record of a version 2 B-tree that indexes the attributes of an object in dense storage, type
/// 8 in the name index and type 9 in the creation-order index.
///
/// A type 9 record stores the three fields, and a type 8 record adds the hash of the attribute
/// name. Both are defined in "Version 2 B-trees" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttributeRecord<'a> {
    /// The heap ID of the Attribute message. The [`flags`](Self::flags) field specifies the
    /// file's shared-message heap for a shared message, or the object's attribute heap otherwise.
    pub heap_id: &'a [u8],
    /// The object header message flags of the Attribute message.
    pub flags: MessageFlags,
    /// The creation order of the attribute.
    pub creation_order: u32,
}

impl<'a> AttributeRecord<'a> {
    /// Returns the length in bytes of a type 8 record whose heap ID is `heap_id_length` bytes
    /// long.
    pub const fn name_record_size(heap_id_length: u16) -> u16 {
        Self::creation_order_record_size(heap_id_length) + NAME_HASH_LEN
    }

    /// Returns the length in bytes of a type 9 record whose heap ID is `heap_id_length` bytes
    /// long.
    pub const fn creation_order_record_size(heap_id_length: u16) -> u16 {
        heap_id_length + MESSAGE_FLAGS_LEN + ATTRIBUTE_CREATION_ORDER_LEN
    }

    /// Returns a bounded [`Encode`] value for the type 8 record of the attribute, with `name_hash`
    /// as the hash of its name.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if [`heap_id`](Self::heap_id) is empty or
    /// the complete type 8 record exceeds [`u16::MAX`] bytes.
    pub fn name_record(&self, name_hash: u32) -> Result<AttributeNameRecord<'a>, FormatError> {
        AttributeNameRecord::new(self.heap_id, self.flags, self.creation_order, name_hash)
    }

    /// Returns a bounded [`Encode`] value for the type 9 record of the attribute.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if [`heap_id`](Self::heap_id) is empty or
    /// the complete type 9 record exceeds [`u16::MAX`] bytes.
    pub fn creation_order_record(&self) -> Result<AttributeCreationOrderRecord<'a>, FormatError> {
        AttributeCreationOrderRecord::new(self.heap_id, self.flags, self.creation_order)
    }

    /// Appends the type 8 record of the attribute to `buf`, with `name_hash` as the hash of its
    /// name.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if [`heap_id`](Self::heap_id) is empty or
    /// the complete type 8 record exceeds [`u16::MAX`] bytes, leaving `buf` unchanged.
    pub fn encode_name_record(&self, buf: &mut Vec<u8>, name_hash: u32) -> Result<(), FormatError> {
        let record = self.name_record(name_hash)?;
        append_encoded(buf, &record)
    }

    /// Appends the type 9 record of the attribute to `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if [`heap_id`](Self::heap_id) is empty or
    /// the complete type 9 record exceeds [`u16::MAX`] bytes, leaving `buf` unchanged.
    pub fn encode_creation_order_record(&self, buf: &mut Vec<u8>) -> Result<(), FormatError> {
        let record = self.creation_order_record()?;
        append_encoded(buf, &record)
    }
}

/// A checked type 8 dense attribute name-index record prepared for bounded encoding.
///
/// Stores a nonempty fractal-heap ID, message flags, creation order, and four-byte name hash whose
/// combined encoded length fits in [`u16::MAX`] bytes. Defined in "Version 2 B-trees" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttributeNameRecord<'a> {
    heap_id: &'a [u8],
    flags: MessageFlags,
    creation_order: u32,
    name_hash: u32,
}

impl<'a> AttributeNameRecord<'a> {
    /// Creates a type 8 attribute name-index record after checking the heap ID length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `heap_id` is empty or the complete
    /// record exceeds [`u16::MAX`] bytes.
    pub fn new(
        heap_id: &'a [u8],
        flags: MessageFlags,
        creation_order: u32,
        name_hash: u32,
    ) -> Result<Self, FormatError> {
        let heap_id_length =
            u16::try_from(heap_id.len()).map_err(|_error| FormatError::InvalidBTreeV2Signature)?;
        DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_NAME, heap_id_length)?;
        Ok(Self {
            heap_id,
            flags,
            creation_order,
            name_hash,
        })
    }
}

impl Encode for AttributeNameRecord<'_> {
    type Error = bytes::UnexpectedEof;

    /// Returns the exact encoded length of the type 8 record in bytes.
    fn encoded_len(&self) -> usize {
        self.heap_id.len()
            + usize::from(MESSAGE_FLAGS_LEN)
            + usize::from(ATTRIBUTE_CREATION_ORDER_LEN)
            + usize::from(NAME_HASH_LEN)
    }

    /// Writes the heap ID, message flags, little-endian creation order, and little-endian name
    /// hash at the start of `output`, returning the byte count.
    ///
    /// Preserves any bytes in `output` after the record.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`],
    /// leaving `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let record = output
            .get_mut(..required)
            .ok_or_else(|| bytes::UnexpectedEof::new(required, available))?;
        let (heap_id, rest) = record.split_at_mut(self.heap_id.len());
        heap_id.copy_from_slice(self.heap_id);
        let (flags, rest) = rest.split_at_mut(usize::from(MESSAGE_FLAGS_LEN));
        flags[0] = self.flags.get();
        let (creation_order, name_hash) =
            rest.split_at_mut(usize::from(ATTRIBUTE_CREATION_ORDER_LEN));
        creation_order.copy_from_slice(&self.creation_order.to_le_bytes());
        name_hash.copy_from_slice(&self.name_hash.to_le_bytes());
        Ok(required)
    }
}

impl Sealed for AttributeNameRecord<'_> {}

/// A checked type 9 dense attribute creation-order record prepared for bounded encoding.
///
/// Stores a nonempty fractal-heap ID, message flags, and creation order whose combined encoded
/// length fits in [`u16::MAX`] bytes. Defined in "Version 2 B-trees" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttributeCreationOrderRecord<'a> {
    heap_id: &'a [u8],
    flags: MessageFlags,
    creation_order: u32,
}

impl<'a> AttributeCreationOrderRecord<'a> {
    /// Creates a type 9 attribute creation-order record after checking the heap ID length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `heap_id` is empty or the complete
    /// record exceeds [`u16::MAX`] bytes.
    pub fn new(
        heap_id: &'a [u8],
        flags: MessageFlags,
        creation_order: u32,
    ) -> Result<Self, FormatError> {
        let heap_id_length =
            u16::try_from(heap_id.len()).map_err(|_error| FormatError::InvalidBTreeV2Signature)?;
        DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_CREATION_ORDER, heap_id_length)?;
        Ok(Self {
            heap_id,
            flags,
            creation_order,
        })
    }
}

impl Encode for AttributeCreationOrderRecord<'_> {
    type Error = bytes::UnexpectedEof;

    /// Returns the exact encoded length of the type 9 record in bytes.
    fn encoded_len(&self) -> usize {
        self.heap_id.len()
            + usize::from(MESSAGE_FLAGS_LEN)
            + usize::from(ATTRIBUTE_CREATION_ORDER_LEN)
    }

    /// Writes the heap ID, message flags, and little-endian creation order at the start of
    /// `output`, returning the byte count.
    ///
    /// Preserves any bytes in `output` after the record.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`],
    /// leaving `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let record = output
            .get_mut(..required)
            .ok_or_else(|| bytes::UnexpectedEof::new(required, available))?;
        let (heap_id, rest) = record.split_at_mut(self.heap_id.len());
        heap_id.copy_from_slice(self.heap_id);
        let (flags, creation_order) = rest.split_at_mut(usize::from(MESSAGE_FLAGS_LEN));
        flags[0] = self.flags.get();
        creation_order.copy_from_slice(&self.creation_order.to_le_bytes());
        Ok(required)
    }
}

impl Sealed for AttributeCreationOrderRecord<'_> {}

fn append_encoded(
    buf: &mut Vec<u8>,
    record: &impl Encode<Error = bytes::UnexpectedEof>,
) -> Result<(), FormatError> {
    let start = buf.len();
    buf.resize(start + record.encoded_len(), 0);
    record.encode_into(&mut buf[start..])?;
    Ok(())
}

/// The index type and record size needed to decode a [`DenseAttributeRecord`].
///
/// Types 8 and 9 store a nonempty fractal-heap ID, message flags, and a creation order, and type 8
/// also stores a four-byte name hash. The complete record fits in at most [`u16::MAX`] bytes.
///
/// The record layouts are defined in "Version 2 B-trees" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseAttributeRecordContext {
    kind: DenseAttributeIndexKind,
    heap_id_length: NonZeroU16,
    record_size: u16,
}

impl DenseAttributeRecordContext {
    /// Creates a context for a type 8 or type 9 dense attribute index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if `tree_type` is not 8 or 9, and
    /// [`FormatError::InvalidBTreeV2Signature`] if `heap_id_length` is zero or the complete
    /// record size exceeds [`u16::MAX`].
    pub fn new(tree_type: u8, heap_id_length: u16) -> Result<Self, FormatError> {
        let kind = match tree_type {
            BTREE_V2_ATTRIBUTE_NAME => DenseAttributeIndexKind::Name,
            BTREE_V2_ATTRIBUTE_CREATION_ORDER => DenseAttributeIndexKind::CreationOrder,
            other => return Err(FormatError::InvalidBTreeNodeType(other)),
        };
        let heap_id_length =
            NonZeroU16::new(heap_id_length).ok_or(FormatError::InvalidBTreeV2Signature)?;
        let suffix = match kind {
            DenseAttributeIndexKind::Name => NAME_HASH_LEN,
            DenseAttributeIndexKind::CreationOrder => 0,
        };
        let record_size = heap_id_length
            .get()
            .checked_add(MESSAGE_FLAGS_LEN)
            .and_then(|size| size.checked_add(ATTRIBUTE_CREATION_ORDER_LEN))
            .and_then(|size| size.checked_add(suffix))
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        Ok(Self {
            kind,
            heap_id_length,
            record_size,
        })
    }

    /// Returns the B-tree client type, [`BTREE_V2_ATTRIBUTE_NAME`] or
    /// [`BTREE_V2_ATTRIBUTE_CREATION_ORDER`].
    pub const fn tree_type(self) -> u8 {
        match self.kind {
            DenseAttributeIndexKind::Name => BTREE_V2_ATTRIBUTE_NAME,
            DenseAttributeIndexKind::CreationOrder => BTREE_V2_ATTRIBUTE_CREATION_ORDER,
        }
    }

    /// Returns the length of the fractal-heap ID in bytes.
    pub const fn heap_id_length(self) -> u16 {
        self.heap_id_length.get()
    }

    /// Returns the exact encoded size of one record in bytes.
    pub const fn record_size(self) -> usize {
        self.record_size as usize
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DenseAttributeIndexKind {
    Name,
    CreationOrder,
}

/// The common fields of a dense attribute name or creation-order record.
///
/// The record borrows the heap ID bytes. Call [`target`](Self::target) to select the
/// private or shared-message heap using the message flags.
///
/// Types 8 and 9 are defined in "Version 2 B-trees" of the [format specification, version
/// 4.0][spec]. libhdf5 selects the shared-message heap when the shared flag is set
/// (`H5A__dense_btree2_name_compare` in `H5Abtree2.c`, HDF5 2.2.0).
///
/// # Examples
///
/// ```
/// # use hdf5_pure_format::__private::{
/// #     AttributeRecord, BTREE_V2_ATTRIBUTE_NAME, DenseAttributeRecord, DenseAttributeTarget,
/// #     FractalHeapHeader, FractalHeapIdLayout, LengthWidth, MessageFlags, OffsetWidth,
/// # };
/// # use hdf5_pure_format::FormatError;
/// # use test_util::{fractal_heap, widths::Widths};
/// # let mut heap = FractalHeapHeader::parse_bytes(
/// #     &fractal_heap::Header::new(256).build(Widths::EIGHT),
/// #     OffsetWidth::Eight,
/// #     LengthWidth::Eight,
/// # )?;
/// # heap.heap_id_length = 8;
/// # let layout = FractalHeapIdLayout::new(&heap, OffsetWidth::Eight, LengthWidth::Eight);
/// let mut bytes = Vec::new();
/// AttributeRecord {
///     heap_id: &[0xFF; 8],
///     flags: MessageFlags::SHARED,
///     creation_order: 42,
/// }
/// .encode_name_record(&mut bytes, 0)?;
/// let record = DenseAttributeRecord::parse(&bytes, BTREE_V2_ATTRIBUTE_NAME, 8)?;
/// assert_eq!(record.flags(), MessageFlags::SHARED);
/// let DenseAttributeTarget::Shared(target) = record.target(&layout)? else {
///     panic!("expected a shared target");
/// };
/// assert_eq!(target.bytes(), &[0xFF; 8]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseAttributeRecord<'a> {
    heap_id: &'a [u8],
    flags: MessageFlags,
    creation_order: u32,
}

impl<'a> DenseAttributeRecord<'a> {
    /// Reads a type 8 or type 9 record with the owner's `heap_id_length`.
    ///
    /// A type 8 record includes a trailing name hash, which is checked for completeness and
    /// omitted from the parsed fields.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if `tree_type` is not 8 or 9,
    /// [`FormatError::InvalidBTreeV2Signature`] if `heap_id_length` is zero or the complete
    /// record size exceeds [`u16::MAX`], and [`FormatError::UnexpectedEof`] if the record is
    /// truncated.
    pub fn parse(data: &'a [u8], tree_type: u8, heap_id_length: u16) -> Result<Self, FormatError> {
        let context = DenseAttributeRecordContext::new(tree_type, heap_id_length)?;
        Self::decode_prefix(data, context).map(Parsed::into_value)
    }

    /// Returns the Attribute message flags used to select its heap.
    pub const fn flags(self) -> MessageFlags {
        self.flags
    }

    /// Returns the attribute creation order stored in the record.
    pub const fn creation_order(self) -> u32 {
        self.creation_order
    }

    /// Returns the attribute target for the heap selected by the message flags.
    ///
    /// Private IDs are parsed with `private_layout`. Shared IDs are copied into an array of
    /// [`FHEAP_ID_LEN`] bytes for the shared-message heap reader.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFractalHeapIdLength`] if a shared ID is not
    /// [`FHEAP_ID_LEN`] bytes long, or the error from [`FractalHeapIdLayout::parse`] for an
    /// invalid private ID.
    pub fn target(
        self,
        private_layout: &FractalHeapIdLayout,
    ) -> Result<DenseAttributeTarget<'a>, FormatError> {
        Ok(if self.flags.is_shared() {
            DenseAttributeTarget::Shared(SharedAttributeId {
                bytes: self.heap_id.try_into().map_err(|_error| {
                    FormatError::InvalidFractalHeapIdLength {
                        expected: FHEAP_ID_LEN,
                        actual: self.heap_id.len(),
                    }
                })?,
            })
        } else {
            DenseAttributeTarget::Private(PrivateAttributeId {
                id: private_layout.parse(self.heap_id)?,
            })
        })
    }
}

impl<'input> DecodePrefix<'input> for DenseAttributeRecord<'input> {
    type Context = DenseAttributeRecordContext;
    type Error = FormatError;

    /// Decodes a type 8 or type 9 dense attribute record at the start of `input`.
    ///
    /// Reads `context.record_size()` bytes, including the four-byte trailing name hash for a type
    /// 8 record, omits the name hash from the returned value, and ignores trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than
    /// `context.record_size()` bytes.
    fn decode_prefix(
        input: &'input [u8],
        context: DenseAttributeRecordContext,
    ) -> Result<Parsed<Self>, FormatError> {
        let required = context.record_size();
        let record = input.get(..required).ok_or(FormatError::UnexpectedEof {
            expected: required,
            available: input.len(),
        })?;
        let mut cursor = bytes::ByteCursor::new(record);
        let heap_id = cursor.take(usize::from(context.heap_id_length()))?;
        let flags = MessageFlags::new(cursor.u8()?);
        let creation_order = cursor.u32()?;
        if context.kind == DenseAttributeIndexKind::Name {
            let _name_hash = cursor.u32()?;
        }
        Ok(Parsed::from_cursor(
            Self {
                heap_id,
                flags,
                creation_order,
            },
            &cursor,
        ))
    }
}

impl<'input> DecodeFrame<'input> for DenseAttributeRecord<'input> {
    type Context = DenseAttributeRecordContext;
    type Error = FormatError;

    /// Decodes a dense attribute record that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the record in `frame`.
    fn decode_frame(
        frame: &'input [u8],
        context: DenseAttributeRecordContext,
    ) -> Result<Self, FormatError> {
        codec::decode_exact(frame, context).map_err(FormatError::from)
    }
}

impl Sealed for DenseAttributeRecord<'_> {}

/// A parsed private attribute ID or the eight bytes of a shared attribute ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseAttributeTarget<'a> {
    /// An Attribute message in the object's attribute heap.
    Private(PrivateAttributeId<'a>),
    /// An Attribute message in the file's shared-message heap.
    Shared(SharedAttributeId),
}

/// An attribute ID parsed against the owner's [`FractalHeapIdLayout`].
///
/// Constructed by [`DenseAttributeRecord::target`] for a private record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrivateAttributeId<'a> {
    id: FractalHeapIdView<'a>,
}

impl<'a> PrivateAttributeId<'a> {
    /// Returns the parsed ID for the owner's heap reader.
    pub const fn id(self) -> FractalHeapIdView<'a> {
        self.id
    }
}

/// An eight-byte attribute ID for the file's shared-message heap.
///
/// Constructed by [`DenseAttributeRecord::target`] for a shared record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedAttributeId {
    bytes: [u8; FHEAP_ID_LEN],
}

impl SharedAttributeId {
    /// Returns the raw heap ID for the shared-message heap reader.
    pub const fn bytes(&self) -> &[u8; FHEAP_ID_LEN] {
        &self.bytes
    }
}

/// The type of a version 2 B-tree that indexes the attribute names of an object, from the same
/// table as [`BTREE_V2_HUGE_OBJECT`](super::BTREE_V2_HUGE_OBJECT).
pub const BTREE_V2_ATTRIBUTE_NAME: u8 = 8;

/// The type of a version 2 B-tree that indexes the attribute creation order of an object, from
/// the same table as [`BTREE_V2_HUGE_OBJECT`](super::BTREE_V2_HUGE_OBJECT).
pub const BTREE_V2_ATTRIBUTE_CREATION_ORDER: u8 = 9;

/// The width of the message flags in a type 8 or type 9 record.
const MESSAGE_FLAGS_LEN: u16 = 1;

/// The width of the creation order in a type 8 or type 9 record.
const ATTRIBUTE_CREATION_ORDER_LEN: u16 = 4;

#[cfg(test)]
#[path = "tests/attribute.rs"]
mod tests;

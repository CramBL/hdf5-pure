use alloc::vec::Vec;

use super::raw::NAME_HASH_LEN;
use crate::btree::v2::BTreeV2Header;
use crate::btree::v2::BTreeV2Layout;
use crate::btree::v2::BTreeV2Record;
use crate::bytes;
use crate::codec::{DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;
use crate::fractal_heap::id::write::HeapId;
use crate::width::OffsetWidth;

/// The creation order or name hash preceding the heap ID in a dense link index record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LinkIndexKey {
    CreationOrder(u64),
    NameHash(u32),
}

impl LinkIndexKey {
    /// Appends the little-endian key followed by the original encoded heap ID.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `id` is empty or the key and heap ID
    /// together exceed [`u16::MAX`] bytes, leaving `output` unchanged.
    pub(crate) fn append_record(
        self,
        output: &mut Vec<u8>,
        id: HeapId<'_>,
    ) -> Result<(), FormatError> {
        let record = LinkIndexRecord::from_key(self, id)?;
        let start = output.len();
        output.resize(start + record.encoded_len(), 0);
        record.encode_into(&mut output[start..])?;
        Ok(())
    }

    const fn encoded_len(self) -> usize {
        match self {
            Self::CreationOrder(_) => LINK_CREATION_ORDER_LEN,
            Self::NameHash(_) => NAME_HASH_LEN as usize,
        }
    }
}

/// A checked type 5 or type 6 dense link-index record prepared for bounded encoding.
///
/// Stores a four-byte name hash (type 5) or an eight-byte creation order (type 6) followed by a
/// nonempty fractal-heap ID whose combined encoded length fits in [`u16::MAX`] bytes. Defined in
/// "Version 2 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinkIndexRecord<'a> {
    key: LinkIndexKey,
    heap_id: &'a [u8],
}

impl<'a> LinkIndexRecord<'a> {
    /// Creates a type 5 link name-index record after checking the heap ID length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `heap_id` is empty or the name hash
    /// and heap ID together exceed [`u16::MAX`] bytes.
    pub fn name(name_hash: u32, heap_id: &'a [u8]) -> Result<Self, FormatError> {
        let heap_id_length =
            u16::try_from(heap_id.len()).map_err(|_error| FormatError::InvalidBTreeV2Signature)?;
        BTreeV2LinkRecordContext::new(BTREE_V2_LINK_NAME, heap_id_length)?;
        Ok(Self {
            key: LinkIndexKey::NameHash(name_hash),
            heap_id,
        })
    }

    /// Creates a type 6 link creation-order record after checking the heap ID length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `heap_id` is empty or the creation
    /// order and heap ID together exceed [`u16::MAX`] bytes.
    pub fn creation_order(creation_order: u64, heap_id: &'a [u8]) -> Result<Self, FormatError> {
        let heap_id_length =
            u16::try_from(heap_id.len()).map_err(|_error| FormatError::InvalidBTreeV2Signature)?;
        BTreeV2LinkRecordContext::new(BTREE_V2_LINK_CREATION_ORDER, heap_id_length)?;
        Ok(Self {
            key: LinkIndexKey::CreationOrder(creation_order),
            heap_id,
        })
    }

    pub(crate) fn from_key(key: LinkIndexKey, id: HeapId<'a>) -> Result<Self, FormatError> {
        match key {
            LinkIndexKey::CreationOrder(order) => Self::creation_order(order, id.bytes()),
            LinkIndexKey::NameHash(hash) => Self::name(hash, id.bytes()),
        }
    }
}

impl Encode for LinkIndexRecord<'_> {
    type Error = bytes::UnexpectedEof;

    /// Returns the exact encoded length of the link-index record in bytes.
    fn encoded_len(&self) -> usize {
        self.key.encoded_len() + self.heap_id.len()
    }

    /// Writes the little-endian key followed by the heap ID at the start of `output`, returning
    /// the byte count.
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
        let (key, heap_id) = record.split_at_mut(self.key.encoded_len());
        match self.key {
            LinkIndexKey::CreationOrder(order) => key.copy_from_slice(&order.to_le_bytes()),
            LinkIndexKey::NameHash(hash) => key.copy_from_slice(&hash.to_le_bytes()),
        }
        heap_id.copy_from_slice(self.heap_id);
        Ok(required)
    }
}

impl Sealed for LinkIndexRecord<'_> {}

impl BTreeV2Record {
    /// Returns a borrowed heap ID after checking the link-index type and complete record prefix.
    ///
    /// The heap ID follows the four-byte name hash in a type 5 record and the eight-byte creation
    /// order in a type 6 record. Bytes after the heap ID are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if `tree_type` is neither 5 nor 6, and
    /// [`FormatError::InvalidBTreeV2Signature`] if the heap ID length is zero, the combined key and
    /// ID length exceeds [`u16::MAX`], or the record ends before the complete heap ID.
    pub fn link_heap_id(&self, tree_type: u8, heap_id_length: u16) -> Result<&[u8], FormatError> {
        BTreeV2LinkRecordContext::new(tree_type, heap_id_length)?
            .record(&self.data)
            .map(|record| record.heap_id)
    }
}

/// A checked heap-ID range for type 5 and type 6 link-index records.
///
/// A nonempty heap ID and its preceding key fit in a record of at most [`u16::MAX`] bytes. The
/// caller supplies individual record bytes to [`record`](Self::record), then parses the ID for
/// its fractal heap.
///
/// The record layouts are defined in "Version 2 B-trees" of the [format specification,
/// version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::__private::{BTREE_V2_LINK_NAME, BTreeV2LinkRecordContext};
///
/// let context = BTreeV2LinkRecordContext::new(BTREE_V2_LINK_NAME, 7)?;
/// let bytes = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7];
/// let record = context.record(&bytes)?;
/// assert_eq!(record.heap_id(), &[1, 2, 3, 4, 5, 6, 7]);
/// # Ok::<(), hdf5_pure_format::FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BTreeV2LinkRecordContext {
    key_len: usize,
    heap_id_len: usize,
}

impl BTreeV2LinkRecordContext {
    /// Checks the key width and heap-ID length for a name or creation-order index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if `tree_type` is neither 5 nor 6, and
    /// [`FormatError::InvalidBTreeV2Signature`] if `heap_id_length` is zero or the key and ID
    /// together exceed [`u16::MAX`] bytes.
    pub fn new(tree_type: u8, heap_id_length: u16) -> Result<Self, FormatError> {
        let kind = match tree_type {
            BTREE_V2_LINK_NAME => LinkIndexKind::Name,
            BTREE_V2_LINK_CREATION_ORDER => LinkIndexKind::CreationOrder,
            other => return Err(FormatError::InvalidBTreeNodeType(other)),
        };
        if heap_id_length == 0 {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let key_len = match kind {
            LinkIndexKind::Name => usize::from(NAME_HASH_LEN),
            LinkIndexKind::CreationOrder => LINK_CREATION_ORDER_LEN,
        };
        let heap_id_len = usize::from(heap_id_length);
        key_len
            .checked_add(heap_id_len)
            .filter(|&end| end <= usize::from(u16::MAX))
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        Ok(Self {
            key_len,
            heap_id_len,
        })
    }

    /// Checks a name-index header's client type and minimum record width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if the header's type is not 5, and
    /// [`FormatError::InvalidBTreeV2Signature`] if the heap ID length is zero or the declared
    /// record size is too small for the name hash and heap ID.
    pub fn for_name_index(
        header: &BTreeV2Header,
        heap_id_length: u16,
    ) -> Result<Self, FormatError> {
        if header.tree_type != BTREE_V2_LINK_NAME {
            return Err(FormatError::InvalidBTreeNodeType(header.tree_type));
        }
        let context = Self::new(header.tree_type, heap_id_length)?;
        context.require_record_size(header.record_size)?;
        Ok(context)
    }

    /// Checks that the declared record size includes the complete key and heap ID.
    ///
    /// Additional trailing fields are accepted.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `record_size` is too small.
    pub fn require_record_size(&self, record_size: u16) -> Result<(), FormatError> {
        if usize::from(record_size) < self.prefix_len() {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        Ok(())
    }

    /// Borrows the complete heap ID from `bytes` using the checked key width.
    ///
    /// Bytes after the heap ID are ignored. The caller parses the ID for its fractal heap.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `bytes` ends before the heap ID.
    pub fn record<'a>(&self, bytes: &'a [u8]) -> Result<BTreeV2LinkRecord<'a>, FormatError> {
        BTreeV2LinkRecord::decode_prefix(bytes, *self).map(Parsed::into_value)
    }

    const fn prefix_len(self) -> usize {
        self.key_len + self.heap_id_len
    }
}

#[derive(Debug)]
enum LinkIndexKind {
    Name,
    CreationOrder,
}

/// A borrowed view of a link-index record's complete heap ID.
///
/// Obtained from [`BTreeV2LinkRecordContext::record`] or [`DecodePrefix::decode_prefix`]. The
/// caller parses the ID for the owning fractal heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BTreeV2LinkRecord<'a> {
    heap_id: &'a [u8],
}

impl<'a> BTreeV2LinkRecord<'a> {
    /// Returns the heap ID without copying its bytes.
    pub fn heap_id(self) -> &'a [u8] {
        self.heap_id
    }
}

impl<'input> DecodePrefix<'input> for BTreeV2LinkRecord<'input> {
    type Context = BTreeV2LinkRecordContext;
    type Error = FormatError;

    /// Decodes the key and heap-ID prefix of a type 5 or type 6 link-index record at the start of
    /// `input`.
    ///
    /// Reads the key and heap ID, omits the key from the returned view, and ignores trailing
    /// bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `input` ends before the complete key
    /// and heap ID.
    fn decode_prefix(
        input: &'input [u8],
        context: BTreeV2LinkRecordContext,
    ) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = bytes::ByteCursor::new(input);
        let _key = cursor
            .take(context.key_len)
            .map_err(|_eof| FormatError::InvalidBTreeV2Signature)?;
        let heap_id = cursor
            .take(context.heap_id_len)
            .map_err(|_eof| FormatError::InvalidBTreeV2Signature)?;
        Ok(Parsed::from_cursor(Self { heap_id }, &cursor))
    }
}

impl Sealed for BTreeV2LinkRecord<'_> {}

/// The validated node geometry and record fields of a type 5 link-name index.
///
/// Each record contains a name hash followed by the link's fractal-heap ID. The heap ID has a
/// positive length, and both fields fit within the declared record size.
///
/// The record is defined in "Version 2 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
pub struct BTreeV2LinkNameIndex {
    nodes: BTreeV2Layout,
    records: BTreeV2LinkRecordContext,
}

impl BTreeV2LinkNameIndex {
    /// Creates a link-name index context from the tree header and the heap's ID length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeNodeType`] if the tree type is not 5, and
    /// [`FormatError::InvalidBTreeV2Signature`] if the heap ID length is zero, the record is too
    /// short for its hash and heap ID, or the node geometry is invalid.
    pub fn new(
        header: &BTreeV2Header,
        offset_width: OffsetWidth,
        heap_id_length: u16,
    ) -> Result<Self, FormatError> {
        let records = BTreeV2LinkRecordContext::for_name_index(header, heap_id_length)?;
        Ok(Self {
            nodes: BTreeV2Layout::new(header, offset_width)?,
            records,
        })
    }

    /// Returns the node layout with the tree's validated record-count widths.
    pub fn nodes(&self) -> &BTreeV2Layout {
        &self.nodes
    }

    /// Returns the name hash and a borrowed heap ID from the record bytes.
    ///
    /// Bytes after the heap ID are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `bytes` is too short for the hash and
    /// heap ID.
    pub fn record<'a>(&self, bytes: &'a [u8]) -> Result<(u32, &'a [u8]), FormatError> {
        let hash = bytes
            .get(..usize::from(NAME_HASH_LEN))
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        let heap_id = self.records.record(bytes)?.heap_id();
        Ok((hash, heap_id))
    }
}

/// The type of a version 2 B-tree that indexes the link names of a group, from the same table as
/// [`BTREE_V2_HUGE_OBJECT`](super::BTREE_V2_HUGE_OBJECT).
pub const BTREE_V2_LINK_NAME: u8 = 5;

/// The type of a version 2 B-tree that indexes the link creation order of a group, from the same
/// table as [`BTREE_V2_HUGE_OBJECT`](super::BTREE_V2_HUGE_OBJECT).
pub const BTREE_V2_LINK_CREATION_ORDER: u8 = 6;

/// The width of the creation order that opens a type 6 record, from the same section as
/// [`BTREE_V2_HUGE_OBJECT`](super::BTREE_V2_HUGE_OBJECT).
const LINK_CREATION_ORDER_LEN: usize = 8;

#[cfg(test)]
#[path = "tests/link.rs"]
mod tests;

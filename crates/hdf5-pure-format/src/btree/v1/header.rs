use crate::address::{DecodedRelativeAddress, RelativeAddress};
use crate::bytes;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// The decoded header of a version 1 B-tree node.
///
/// The header is defined in "Version 1 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BTreeV1NodeHeader {
    node_type: BTreeV1NodeType,
    node_level: u8,
    entries_used: u16,
    left_sibling: Option<RelativeAddress>,
    right_sibling: Option<RelativeAddress>,
}

impl BTreeV1NodeHeader {
    /// Returns the size in bytes of a version 1 B-tree node header, the offset of the node's first
    /// key.
    ///
    /// The header is the 8-byte prefix and the left and right sibling addresses at `offset_width`.
    pub const fn encoded_len(offset_width: OffsetWidth) -> usize {
        BTREE_V1_NODE_PREFIX_LEN + (offset_width.get() as usize) * 2
    }

    /// Returns the node type, selecting group symbol table keys or dataset chunk keys.
    pub const fn node_type(&self) -> BTreeV1NodeType {
        self.node_type
    }

    /// Returns the level of the node in the tree, 0 for a leaf.
    pub const fn node_level(&self) -> u8 {
        self.node_level
    }

    /// Returns the number of children the node points to.
    pub const fn entries_used(&self) -> u16 {
        self.entries_used
    }

    /// Returns the left sibling address, or `None` if the node stores the undefined address.
    pub const fn left_sibling(&self) -> Option<RelativeAddress> {
        self.left_sibling
    }

    /// Returns the right sibling address, or `None` if the node stores the undefined address.
    pub const fn right_sibling(&self) -> Option<RelativeAddress> {
        self.right_sibling
    }
}

impl DecodePrefix<'_> for BTreeV1NodeHeader {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a version 1 B-tree node header at the start of `input`.
    ///
    /// Reads the complete header, including both sibling addresses at `offset_width`, before
    /// checking the signature and node type. Returns the decoded header with its consumed byte
    /// count and ignores trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the header for
    /// `offset_width`, [`FormatError::InvalidBTreeSignature`] if the header does not begin with
    /// `TREE`, or [`FormatError::InvalidBTreeNodeType`] if the node type is not 0 or 1.
    fn decode_prefix(input: &[u8], offset_width: OffsetWidth) -> Result<Parsed<Self>, Self::Error> {
        let header_len = Self::encoded_len(offset_width);
        let mut cursor = bytes::ByteCursor::new(input);
        let header_bytes = cursor.take(header_len)?;
        let mut header = bytes::ByteCursor::new(header_bytes);
        if header.array::<{ BTREE_V1_SIGNATURE.len() }>()? != *BTREE_V1_SIGNATURE {
            return Err(FormatError::InvalidBTreeSignature);
        }
        let node_type = BTreeV1NodeType::try_from(header.u8()?)?;
        let node_level = header.u8()?;
        let entries_used = header.u16()?;
        let left_sibling = optional_address(header.decoded_address(offset_width)?);
        let right_sibling = optional_address(header.decoded_address(offset_width)?);
        Ok(Parsed::from_cursor(
            Self {
                node_type,
                node_level,
                entries_used,
                left_sibling,
                right_sibling,
            },
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for BTreeV1NodeHeader {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a version 1 B-tree node header that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the header in `frame`.
    fn decode_frame(frame: &[u8], offset_width: OffsetWidth) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, offset_width)?)
    }
}

impl Sealed for BTreeV1NodeHeader {}

/// The node type stored in a version 1 B-tree node header.
///
/// The node types are defined in "Version 1 B-trees" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BTreeV1NodeType {
    /// Node type 0: a group B-tree indexing symbol table nodes.
    Group,
    /// Node type 1: a dataset B-tree indexing raw data chunks.
    Chunk,
}

impl TryFrom<u8> for BTreeV1NodeType {
    type Error = FormatError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            NODE_TYPE_GROUP => Ok(Self::Group),
            NODE_TYPE_CHUNK => Ok(Self::Chunk),
            other => Err(FormatError::InvalidBTreeNodeType(other)),
        }
    }
}

impl From<BTreeV1NodeType> for u8 {
    fn from(value: BTreeV1NodeType) -> Self {
        match value {
            BTreeV1NodeType::Group => NODE_TYPE_GROUP,
            BTreeV1NodeType::Chunk => NODE_TYPE_CHUNK,
        }
    }
}

pub(super) fn remap_eof_offset(error: FormatError, offset: usize, available: usize) -> FormatError {
    if let FormatError::UnexpectedEof { expected, .. } = error {
        FormatError::UnexpectedEof {
            expected: offset.saturating_add(expected),
            available,
        }
    } else {
        error
    }
}

fn optional_address(decoded: DecodedRelativeAddress) -> Option<RelativeAddress> {
    match decoded {
        DecodedRelativeAddress::Defined(address) => Some(address),
        DecodedRelativeAddress::Undefined => None,
    }
}

/// The size in bytes of the prefix of a version 1 B-tree node that does not depend on the
/// offset width: the signature (4), the node type (1), the node level (1), and the entries
/// used (2). The two sibling addresses that follow each have width [`OffsetWidth`]. See
/// [`BTreeV1NodeHeader::encoded_len`]. The node is defined in "Version 1 B-trees" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
const BTREE_V1_NODE_PREFIX_LEN: usize = 8;

/// The signature of a version 1 B-tree node, defined in "Version 1 B-trees" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
const BTREE_V1_SIGNATURE: &[u8; 4] = b"TREE";

// Defined in "Version 1 B-trees" of the format specification, version 4.0.
const NODE_TYPE_GROUP: u8 = 0;
const NODE_TYPE_CHUNK: u8 = 1;

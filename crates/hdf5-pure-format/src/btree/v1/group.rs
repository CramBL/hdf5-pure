use alloc::vec::Vec;

use super::header::{self, BTreeV1NodeHeader, BTreeV1NodeType};
use crate::address::StoredAddress;
use crate::bytes;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::metadata_source::MetadataSource;
use crate::width::FormatWidths;

/// A version 1 B-tree node, parsed with the keys of node type 0.
///
/// A group that stores its links in a symbol table indexes its symbol table nodes with a tree of
/// node type 0. A leaf, at level 0, points to symbol table nodes, and a node at a higher level to
/// nodes one level down.
///
/// The node is defined in "Version 1 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BTreeV1Node {
    /// The level of the node in the tree, 0 for a leaf.
    pub node_level: u8,
    /// The number of children the node points to.
    pub entries_used: u16,
    /// Address of the left sibling, or `None` where the node stores the undefined address.
    pub left_sibling: Option<StoredAddress>,
    /// Address of the right sibling, or `None` where the node stores the undefined address.
    pub right_sibling: Option<StoredAddress>,
    /// The `entries_used + 1` local heap offsets that delimit the child name ranges.
    /// For child `i`, key `i + 1` points to the greatest link name in its subtree.
    pub keys: Vec<u64>,
    /// The `entries_used` child addresses: symbol table nodes where the node is a leaf, and B-tree
    /// nodes one level down where it is not.
    pub children: Vec<StoredAddress>,
}

impl BTreeV1Node {
    /// Parses the version 1 B-tree node at `offset` in `file_data`.
    ///
    /// Reads each key as a type 0 key, a length of `length_size` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the node header or the keys and children in use
    /// run past the end of `file_data`, [`FormatError::InvalidBTreeSignature`] if the node does
    /// not begin with `TREE`, [`FormatError::InvalidBTreeNodeType`] if the node type is not 0,
    /// and [`FormatError::InvalidOffsetSize`] or [`FormatError::InvalidLengthSize`] if a width is
    /// not 2, 4, or 8.
    pub fn parse(
        file_data: &[u8],
        offset: usize,
        offset_size: u8,
        length_size: u8,
    ) -> Result<BTreeV1Node, FormatError> {
        Self::parse_with_widths(
            file_data,
            offset,
            FormatWidths::from_sizes(offset_size, length_size)?,
        )
    }

    /// Parses the version 1 B-tree node at `offset` with validated file widths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the node header or the keys and children in use
    /// run past the end of `file_data`, [`FormatError::InvalidBTreeSignature`] if the node does
    /// not begin with `TREE`, or [`FormatError::InvalidBTreeNodeType`] if the node type is not 0.
    pub fn parse_with_widths(
        file_data: &[u8],
        offset: usize,
        widths: FormatWidths,
    ) -> Result<BTreeV1Node, FormatError> {
        let header_len = header::btree_v1_node_header_size(widths.offsets.get());
        let Some(slice) = file_data.get(offset..) else {
            return Err(FormatError::UnexpectedEof {
                expected: offset.saturating_add(header_len),
                available: file_data.len(),
            });
        };
        Self::decode_prefix(slice, widths)
            .map(Parsed::into_value)
            .map_err(|error| header::remap_eof_offset(error, offset, file_data.len()))
    }

    /// Parses the version 1 B-tree node at `address` in `source`.
    ///
    /// Reads the complete header, including both sibling addresses, before checking the signature
    /// and node type. Then reads the node through its last key in use and decodes it as an exact
    /// frame.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidOffsetSize`] or [`FormatError::InvalidLengthSize`] if a
    /// width is not 2, 4, or 8, and propagates the errors of
    /// [`parse_from_source_with_widths`](Self::parse_from_source_with_widths).
    pub fn parse_from_source(
        source: &(impl MetadataSource + ?Sized),
        address: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Result<BTreeV1Node, FormatError> {
        Self::parse_from_source_with_widths(
            source,
            address,
            FormatWidths::from_sizes(offset_size, length_size)?,
        )
    }

    /// Parses the version 1 B-tree node at `address` with validated file widths.
    ///
    /// Reads the complete header before checking the signature and node type, then reads the node
    /// through its last key in use and decodes it with [`Self::decode_frame`].
    ///
    /// # Errors
    ///
    /// Returns the errors [`Self::decode_frame`] returns, [`FormatError::OffsetOverflow`] if the
    /// node length does not fit `usize`, and the error `source` returns if a read fails.
    pub fn parse_from_source_with_widths(
        source: &(impl MetadataSource + ?Sized),
        address: u64,
        widths: FormatWidths,
    ) -> Result<BTreeV1Node, FormatError> {
        let header_size = header::btree_v1_node_header_size(widths.offsets.get());
        let header_bytes = source.read_metadata(address, header_size)?;
        let header = BTreeV1NodeHeader::decode_frame(&header_bytes, widths.offsets)?;
        if header.node_type() != BTreeV1NodeType::Group {
            return Err(FormatError::InvalidBTreeNodeType(u8::from(
                header.node_type(),
            )));
        }
        let total = group_node_len(header.entries_used(), widths)?;
        let buf = source.read_metadata(address, total)?;
        Self::decode_frame(&buf, widths)
    }

    fn decode_body(
        header: BTreeV1NodeHeader,
        body: &[u8],
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        let entries_used = usize::from(header.entries_used());
        let mut cursor = bytes::ByteCursor::new(body);
        let mut keys = Vec::with_capacity(entries_used + 1);
        let mut children = Vec::with_capacity(entries_used);
        for _ in 0..entries_used {
            keys.push(cursor.length(widths.lengths)?);
            children.push(cursor.address(widths.offsets)?);
        }
        keys.push(cursor.length(widths.lengths)?);
        Ok(Self {
            node_level: header.node_level(),
            entries_used: header.entries_used(),
            left_sibling: header.left_sibling(),
            right_sibling: header.right_sibling(),
            keys,
            children,
        })
    }
}

impl DecodePrefix<'_> for BTreeV1Node {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a version 1 B-tree group node at the start of `input`.
    ///
    /// Decodes the complete header with [`BTreeV1NodeHeader::decode_prefix`], checks that the
    /// node type is [`BTreeV1NodeType::Group`], and then reads the `entries_used` key-child pairs
    /// and trailing key at `widths`. Returns the decoded node with its consumed byte count and
    /// ignores trailing bytes, including unused node capacity.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the header or the keys and children in use run
    /// past the end of `input`, [`FormatError::InvalidBTreeSignature`] if the header does not
    /// begin with `TREE`, [`FormatError::InvalidBTreeNodeType`] if the node type is not 0, or
    /// [`FormatError::OffsetOverflow`] if the body length does not fit `usize`.
    fn decode_prefix(input: &[u8], widths: FormatWidths) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = bytes::ByteCursor::new(input);
        let (header, header_len) =
            BTreeV1NodeHeader::decode_prefix(cursor.remaining(), widths.offsets)?.into_parts();
        cursor.take(header_len)?;
        if header.node_type() != BTreeV1NodeType::Group {
            return Err(FormatError::InvalidBTreeNodeType(u8::from(
                header.node_type(),
            )));
        }
        let body_len = group_body_len(header.entries_used(), widths)?;
        let body = cursor.take(body_len)?;
        let node = Self::decode_body(header, body, widths)?;
        Ok(Parsed::from_cursor(node, &cursor))
    }
}

impl DecodeFrame<'_> for BTreeV1Node {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a version 1 B-tree group node that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the trailing key in `frame`.
    fn decode_frame(frame: &[u8], widths: FormatWidths) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, widths)?)
    }
}

impl Sealed for BTreeV1Node {}

fn group_node_len(entries_used: u16, widths: FormatWidths) -> Result<usize, FormatError> {
    let header_len = header::btree_v1_node_header_size(widths.offsets.get());
    let body_len = group_body_len(entries_used, widths)?;
    header_len
        .checked_add(body_len)
        .ok_or(FormatError::OffsetOverflow {
            offset: header_len.to_u64(),
            length: body_len.to_u64(),
        })
}

fn group_body_len(entries_used: u16, widths: FormatWidths) -> Result<usize, FormatError> {
    let key_len = usize::from(widths.lengths.get());
    let child_len = usize::from(widths.offsets.get());
    let entry_len = key_len + child_len;
    usize::from(entries_used)
        .checked_mul(entry_len)
        .and_then(|entries| entries.checked_add(key_len))
        .ok_or(FormatError::OffsetOverflow {
            offset: u64::from(entries_used),
            length: entry_len.to_u64(),
        })
}

#[cfg(test)]
#[path = "tests/group.rs"]
mod tests;

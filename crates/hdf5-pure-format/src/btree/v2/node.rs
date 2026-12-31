use core::cmp::Ordering;
use core::num::NonZeroU16;

use super::geometry::{self, BTreeV2CollectionInfo, BTreeV2Geometry};
use crate::address::RelativeAddress;
use crate::btree::v2::BTreeV2Header;
use crate::btree::v2::BTreeV2NodeInfo;
use crate::btree::v2::integer;
use crate::bytes;
use crate::checksum;
use crate::codec::{DecodeFrame, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// The node geometry and child-pointer count widths of a version 2 B-tree.
///
/// The caller obtains the root from [`root`](Self::root), supplies node bytes to
/// [`BTreeV2Node::parse`], and follows children through [`BTreeV2NodeView::child`].
///
/// The version 0 node layouts are defined in "Version 2 B-trees" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Debug)]
pub struct BTreeV2Layout {
    tree_type: u8,
    node_size: usize,
    record_size: usize,
    offset_width: OffsetWidth,
    geometry: BTreeV2Geometry,
    root: BTreeV2RootState,
}

impl BTreeV2Layout {
    /// Creates a node layout from the header and the file's address width.
    ///
    /// Uses [`BTreeV2NodeInfo`] to compute record-count widths for every depth.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if the sizes, depth, root address, or
    /// record counts are inconsistent or exceed the supported node geometry.
    pub fn new(header: &BTreeV2Header, offset_width: OffsetWidth) -> Result<Self, FormatError> {
        let BTreeV2Header {
            tree_type,
            node_size,
            record_size,
            depth,
            root_node_address: _,
            num_records_in_root: _,
            total_records: _,
        } = *header;
        if node_size < NODE_OVERHEAD
            || record_size == 0
            || u32::from(depth) >= u64::BITS
            || geometry::max_records_leaf(node_size, record_size) > u64::from(u16::MAX)
        {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let info = BTreeV2NodeInfo::compute(node_size, record_size, offset_width, depth);
        if (0..=depth).any(|depth| info.max_nrec(depth) == 0) {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let root = BTreeV2RootState::parse(header, offset_width, LegacyEmptyRoot::Reject)?;
        let layout = Self {
            tree_type,
            node_size: u64::from(node_size).to_usize()?,
            record_size: usize::from(record_size),
            offset_width,
            geometry: BTreeV2Geometry::Indexed(info),
            root,
        };
        if let Some(root) = root.frame() {
            layout.node_geometry(root)?;
        }
        Ok(layout)
    }

    /// Creates a collection layout with checked root fields and bounded count geometry.
    ///
    /// Accepts undefined empty roots and, for compatibility, defined zero-record roots at depth
    /// zero. A nonempty root must have positive root and total counts. Positive subtree totals
    /// are retained as supplied, and records and child pointers must fit the node allocation.
    /// [`new`](Self::new) applies the stricter count and depth constraints used for indexed lookup.
    ///
    /// Count geometry is retained through the declared depth or the first stable capacity and
    /// width state. The reader uses the final stable widths for deeper levels.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_format::__private::{
    /// #     BTreeV2CollectionRoot, BTreeV2Header, BTreeV2Layout, BTREE_V2_LINK_NAME, DecodeFrame,
    /// #     FormatWidths, LengthWidth, OffsetWidth,
    /// # };
    /// # use hdf5_pure_format::FormatError;
    /// # use test_util::{btree::v2 as btree_v2, widths::Widths};
    /// # let header_bytes = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 512, 0)
    /// #     .build(Widths::EIGHT);
    /// # let header = BTreeV2Header::decode_frame(
    /// #     &header_bytes,
    /// #     FormatWidths {
    /// #         offsets: OffsetWidth::Eight,
    /// #         lengths: LengthWidth::Eight,
    /// #     },
    /// # )?;
    /// # let node_bytes = btree_v2::leaf(BTREE_V2_LINK_NAME, &[]);
    /// let layout = BTreeV2Layout::for_collection(&header, OffsetWidth::Eight)?;
    /// assert!(matches!(layout.collection_root(), BTreeV2CollectionRoot::LegacyEmpty));
    /// let root = layout.root().unwrap();
    /// let node = root.parse(&node_bytes)?;
    /// assert_eq!(node.record_count(), 0);
    /// assert_eq!(node.child(0)?, None);
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if the record size is zero, the node
    /// allocation is too small, the root address exceeds the offset width, the root fields
    /// disagree about emptiness, or the records and child pointers exceed the node allocation.
    pub fn for_collection(
        header: &BTreeV2Header,
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        Self::for_collection_with_policy(header, offset_width, LegacyEmptyRoot::Allow)
    }

    fn for_collection_with_policy(
        header: &BTreeV2Header,
        offset_width: OffsetWidth,
        empty_policy: LegacyEmptyRoot,
    ) -> Result<Self, FormatError> {
        let BTreeV2Header {
            tree_type,
            node_size,
            record_size,
            depth,
            root_node_address: _,
            num_records_in_root: _,
            total_records: _,
        } = *header;
        if node_size < NODE_OVERHEAD || record_size == 0 {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let root = BTreeV2RootState::parse(header, offset_width, empty_policy)?;
        let layout = Self {
            tree_type,
            node_size: u64::from(node_size).to_usize()?,
            record_size: usize::from(record_size),
            offset_width,
            geometry: BTreeV2Geometry::Collection((depth != 0).then(|| {
                BTreeV2CollectionInfo::compute(node_size, record_size, offset_width, depth)
            })),
            root,
        };
        if let Some(frame) = root.frame() {
            layout.node_geometry(frame)?;
        }
        Ok(layout)
    }

    /// Returns the root's inherited counts and stored address.
    ///
    /// Returns `None` for an undefined empty root. A layout constructed with
    /// [`for_collection`](Self::for_collection) may return a defined zero-record root accepted
    /// for compatibility.
    pub fn root(&self) -> Option<BTreeV2Node<'_>> {
        self.root.frame().map(|frame| BTreeV2Node {
            layout: self,
            frame,
        })
    }

    /// Returns the empty-root classification or nonempty root for record collection.
    ///
    /// Distinguishes undefined empty roots from the defined zero-record roots accepted by
    /// [`for_collection`](Self::for_collection).
    pub fn collection_root(&self) -> BTreeV2CollectionRoot<'_> {
        match self.root {
            BTreeV2RootState::Empty => BTreeV2CollectionRoot::Empty,
            BTreeV2RootState::LegacyEmpty(_) => BTreeV2CollectionRoot::LegacyEmpty,
            BTreeV2RootState::NonEmpty(frame) => BTreeV2CollectionRoot::NonEmpty(BTreeV2Node {
                layout: self,
                frame,
            }),
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private B-tree layout rebind behind #[doc(hidden)] __private"
    )]
    pub fn node(&self, handle: BTreeV2NodeHandle) -> Result<BTreeV2Node<'_>, FormatError> {
        self.node_geometry(handle.frame)?;
        Ok(BTreeV2Node {
            layout: self,
            frame: handle.frame,
        })
    }

    pub fn node_size(&self) -> usize {
        self.node_size
    }

    pub fn record_size(&self) -> usize {
        self.record_size
    }

    pub fn offset_width(&self) -> OffsetWidth {
        self.offset_width
    }

    pub fn is_indexed(&self) -> bool {
        matches!(self.geometry, BTreeV2Geometry::Indexed(_))
    }

    /// Returns the end offsets of the records and child pointers, respectively.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if the node's inherited counts or address
    /// are inconsistent with this layout.
    fn node_geometry(&self, node: BTreeV2NodeFrame) -> Result<(usize, usize), FormatError> {
        let Self {
            tree_type: _,
            node_size,
            record_size,
            offset_width,
            geometry,
            root: _,
        } = self;
        let BTreeV2NodeFrame {
            address,
            kind,
            records,
            total_records,
        } = node;
        if address.get() > RelativeAddress::undefined(*offset_width).get() {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let depth = kind.depth();
        if let BTreeV2Geometry::Indexed(info) = geometry {
            let (capacity, subtree_capacity) = info.capacities(depth)?;
            let minimum = u64::from(records)
                .checked_add(1)
                .and_then(|children| children.checked_mul((1u64 << depth) - 1))
                .and_then(|descendants| descendants.checked_add(u64::from(records)))
                .ok_or(FormatError::InvalidBTreeV2Signature)?;
            if records == 0
                || total_records == 0
                || address.get() >= RelativeAddress::undefined(*offset_width).get()
                || u64::from(records) > capacity
                || total_records < minimum
                || total_records > subtree_capacity
                || (depth == 0 && total_records != u64::from(records))
            {
                return Err(FormatError::InvalidBTreeV2Signature);
            }
        }
        let records_end = usize::from(records)
            .checked_mul(*record_size)
            .and_then(|length| NODE_PREFIX_LEN.checked_add(length))
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        let pointer_size = if depth == 0 {
            0
        } else {
            geometry.count_widths(depth)?.pointer_size(*offset_width)
        };
        let children_end = (usize::from(records) + 1)
            .checked_mul(pointer_size)
            .and_then(|length| records_end.checked_add(length))
            .filter(|end| *end <= *node_size - NODE_CHECKSUM_LEN)
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        Ok((records_end, children_end))
    }
}

/// A version 2 B-tree root classified for record collection.
///
/// Returned by [`BTreeV2Layout::collection_root`].
#[derive(Debug)]
pub enum BTreeV2CollectionRoot<'a> {
    /// An undefined root with zero depth and record counts.
    Empty,
    /// A defined root with zero depth and record counts, accepted for compatibility.
    LegacyEmpty,
    /// A defined root with positive declared record counts.
    NonEmpty(BTreeV2Node<'a>),
}

/// A reference to a version 2 B-tree node and its owning layout.
///
/// Obtained from [`BTreeV2Layout::root`] or [`BTreeV2NodeView::child`]. The stored address, depth,
/// and record counts come from the header or a parsed parent. Records and child-pointer fields
/// fit the allocation size of the borrowed [`BTreeV2Layout`].
#[derive(Clone, Copy)]
pub struct BTreeV2Node<'a> {
    layout: &'a BTreeV2Layout,
    frame: BTreeV2NodeFrame,
}

impl<'a> BTreeV2Node<'a> {
    /// Parses the node using its owner's geometry and inherited record counts.
    ///
    /// `bytes` starts at the node's signature and includes its checksum field. Unused allocation
    /// bytes may follow it. Verifies the checksum over the prefix, records, and child-pointer
    /// fields after checking the signature, version, and owner type.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_format::__private::{
    /// #     BTreeV2Header, BTreeV2Layout, BTREE_V2_ATTRIBUTE_NAME, DecodeFrame, FormatWidths,
    /// #     LengthWidth, OffsetWidth,
    /// # };
    /// # use hdf5_pure_format::FormatError;
    /// # use test_util::{btree::v2 as btree_v2, widths::Widths};
    /// # let header_bytes = btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, 17, 512, 1)
    /// #     .build(Widths::EIGHT);
    /// # let header = BTreeV2Header::decode_frame(
    /// #     &header_bytes,
    /// #     FormatWidths {
    /// #         offsets: OffsetWidth::Eight,
    /// #         lengths: LengthWidth::Eight,
    /// #     },
    /// # )?;
    /// # let node_bytes = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[vec![0; 17]]);
    /// let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight)?;
    /// let root = layout.root().unwrap();
    /// let node = root.parse(&node_bytes)?;
    /// assert_eq!(node.record_count(), 1);
    /// assert_eq!(node.record(0)?, &[0; 17]);
    /// assert_eq!(node.child(0)?, None);
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] for an invalid signature or node geometry,
    /// [`FormatError::InvalidBTreeV2Version`] for a version other than 0,
    /// [`FormatError::InvalidBTreeNodeType`] for a type that differs from the header,
    /// [`FormatError::UnexpectedEof`] for truncated node contents, and
    /// [`FormatError::ChecksumMismatch`] if checksum verification fails.
    pub fn parse<'b>(self, bytes: &'b [u8]) -> Result<BTreeV2NodeView<'a, 'b>, FormatError> {
        let encoded_len = self.encoded_len()?;
        let frame = bytes.get(..encoded_len).ok_or(FormatError::UnexpectedEof {
            expected: encoded_len,
            available: bytes.len(),
        })?;
        BTreeV2NodeView::decode_frame(frame, self)
    }

    /// Returns the length through the node's checksum, excluding unused allocation bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if the node's inherited counts or address
    /// are inconsistent with its owning layout.
    pub fn encoded_len(self) -> Result<usize, FormatError> {
        self.layout.node_geometry(self.frame).and_then(|(_, end)| {
            end.checked_add(NODE_CHECKSUM_LEN)
                .ok_or(FormatError::InvalidBTreeV2Signature)
        })
    }

    /// Returns the base-relative address for the caller to resolve before reading the node.
    pub fn address(self) -> RelativeAddress {
        self.frame.address
    }

    /// Returns the record count for this node and all its descendants.
    pub fn total_records(self) -> u64 {
        self.frame.total_records
    }

    pub fn handle(self) -> BTreeV2NodeHandle {
        BTreeV2NodeHandle { frame: self.frame }
    }
}

impl PartialEq for BTreeV2Node<'_> {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self.layout, other.layout) && self.frame == other.frame
    }
}

impl Eq for BTreeV2Node<'_> {}

impl core::fmt::Debug for BTreeV2Node<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.frame.fmt(f)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BTreeV2NodeHandle {
    frame: BTreeV2NodeFrame,
}

impl BTreeV2NodeHandle {
    pub fn address(self) -> RelativeAddress {
        self.frame.address
    }

    pub fn total_records(self) -> u64 {
        self.frame.total_records
    }
}

/// The borrowed records and child-pointer bytes of a validated version 2 B-tree node.
///
/// Obtained from [`BTreeV2Node::parse`] or [`DecodeFrame::decode_frame`]. The signature, version,
/// owner type, and complete encoded extent have been checked. [`record`](Self::record) returns
/// slices of the supplied node bytes. [`child`](Self::child) decodes and validates one selected
/// pointer using the same owner.
#[derive(Debug)]
pub struct BTreeV2NodeView<'a, 'b> {
    node: BTreeV2Node<'a>,
    records: &'b [u8],
    children: &'b [u8],
}

impl<'a, 'b> BTreeV2NodeView<'a, 'b> {
    /// Returns the number of records inherited from the node's parent or header.
    pub fn record_count(&self) -> usize {
        usize::from(self.node.frame.records)
    }

    pub fn records_bytes(&self) -> &'b [u8] {
        self.records
    }

    /// Returns the encoded record at the zero-based `index` without copying it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `index` is outside the records.
    pub fn record(&self, index: usize) -> Result<&'b [u8], FormatError> {
        let start = index
            .checked_mul(self.node.layout.record_size)
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        start
            .checked_add(self.node.layout.record_size)
            .and_then(|end| self.records.get(start..end))
            .ok_or(FormatError::InvalidBTreeV2Signature)
    }

    /// Decodes the selected child pointer, or returns `None` for a leaf.
    ///
    /// In an internal node, child `index` precedes record `index`. The last child follows the
    /// last record, so `index` may equal [`record_count`](Self::record_count).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if `index` is outside an internal node's
    /// children, the child's encoded extent exceeds its allocation, or its address or counts
    /// violate the selected layout's constraints.
    pub fn child(&self, index: usize) -> Result<Option<BTreeV2Node<'a>>, FormatError> {
        let Self {
            node,
            records: _,
            children,
        } = self;
        let BTreeV2Node { layout, frame } = *node;
        let BTreeV2NodeFrame {
            address: _,
            kind,
            records: parent_records,
            total_records: parent_total,
        } = frame;
        let BTreeV2NodeKind::Internal(depth) = kind else {
            return Ok(None);
        };
        let depth = depth.get();
        if index > usize::from(parent_records) {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let widths = layout.geometry.count_widths(depth)?;
        let width = widths.pointer_size(layout.offset_width);
        let start = index
            .checked_mul(width)
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        let address = RelativeAddress::new(bytes::read_offset_width(
            children,
            start,
            layout.offset_width,
        )?);
        let count_at = start + usize::from(layout.offset_width.get());
        let records = u16::try_from(integer::read_var_uint(children, count_at, widths.direct())?)
            .map_err(|_error| FormatError::InvalidBTreeV2Signature)?;
        let total_width = widths.subtree();
        let total_records = if total_width == 0 {
            u64::from(records)
        } else {
            integer::read_var_uint(children, count_at + widths.direct(), total_width)?
        };
        let frame = BTreeV2NodeFrame {
            address,
            kind: BTreeV2NodeKind::from_depth(depth - 1),
            records,
            total_records,
        };
        layout.node_geometry(frame)?;
        if matches!(layout.geometry, BTreeV2Geometry::Indexed(_))
            && total_records > parent_total - u64::from(parent_records)
        {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        Ok(Some(BTreeV2Node { layout, frame }))
    }
}

impl<'layout, 'input> DecodeFrame<'input> for BTreeV2NodeView<'layout, 'input> {
    type Context = BTreeV2Node<'layout>;
    type Error = FormatError;

    /// Decodes a version 2 B-tree leaf or internal node from an exact-length `frame`.
    ///
    /// `frame` must match [`BTreeV2Node::encoded_len`], covering the six-byte prefix, records,
    /// child-pointer fields, and four-byte checksum, without trailing unused allocation bytes.
    /// Checks the node geometry, `BTLF` or `BTIN` signature, version 0, and tree type, then
    /// borrows the record and child-pointer slices. Individual child pointers are decoded and
    /// validated by [`Self::child`]. Verifies the trailing checksum after checking the prefix
    /// fields.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeV2Signature`] if the node geometry is inconsistent with
    /// the layout or the signature does not match the node kind, [`FormatError::UnexpectedEof`]
    /// if `frame` is shorter than [`BTreeV2Node::encoded_len`],
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the checksum in `frame`,
    /// [`FormatError::InvalidBTreeV2Version`] if the node version is not 0,
    /// [`FormatError::InvalidBTreeNodeType`] if the tree type differs from the header, or
    /// [`FormatError::ChecksumMismatch`] if checksum verification fails.
    fn decode_frame(frame: &'input [u8], node: BTreeV2Node<'layout>) -> Result<Self, FormatError> {
        let (records_end, children_end) = node.layout.node_geometry(node.frame)?;
        let encoded_len = children_end
            .checked_add(NODE_CHECKSUM_LEN)
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        match frame.len().cmp(&encoded_len) {
            Ordering::Less => {
                return Err(FormatError::UnexpectedEof {
                    expected: encoded_len,
                    available: frame.len(),
                });
            }
            Ordering::Greater => {
                return Err(FormatError::TrailingMetadataBytes {
                    consumed: encoded_len,
                    frame_len: frame.len(),
                });
            }
            Ordering::Equal => {}
        }
        let signature = match node.frame.kind {
            BTreeV2NodeKind::Leaf => LEAF_SIGNATURE,
            BTreeV2NodeKind::Internal(_) => INTERNAL_SIGNATURE,
        };
        let mut cursor = bytes::ByteCursor::new(frame);
        if cursor.take_array()? != signature {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let version = cursor.u8()?;
        if version != NODE_VERSION {
            return Err(FormatError::InvalidBTreeV2Version(version));
        }
        let tree_type = cursor.u8()?;
        if tree_type != node.layout.tree_type {
            return Err(FormatError::InvalidBTreeNodeType(tree_type));
        }
        let records = cursor.take(records_end - NODE_PREFIX_LEN)?;
        let children = cursor.take(children_end - records_end)?;
        checksum::verify_trailing(frame)?;
        Ok(Self {
            node,
            records,
            children,
        })
    }
}

impl Sealed for BTreeV2NodeView<'_, '_> {}

/// Header root fields checked for address width and agreement on zero counts.
#[derive(Clone, Copy, Debug)]
enum BTreeV2RootState {
    Empty,
    LegacyEmpty(BTreeV2NodeFrame),
    NonEmpty(BTreeV2NodeFrame),
}

impl BTreeV2RootState {
    fn parse(
        header: &BTreeV2Header,
        offset_width: OffsetWidth,
        policy: LegacyEmptyRoot,
    ) -> Result<Self, FormatError> {
        let BTreeV2Header {
            tree_type: _,
            node_size: _,
            record_size: _,
            depth,
            root_node_address,
            num_records_in_root,
            total_records,
        } = *header;
        let maximum = RelativeAddress::undefined(offset_width).get();
        if root_node_address.get() > maximum {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let frame = BTreeV2NodeFrame {
            address: root_node_address,
            kind: BTreeV2NodeKind::from_depth(depth),
            records: num_records_in_root,
            total_records,
        };
        let undefined = root_node_address.is_undefined(offset_width);
        Ok(match (total_records, num_records_in_root, undefined) {
            (0, 0, true) if depth == 0 => Self::Empty,
            (0, 0, false) if depth == 0 && matches!(policy, LegacyEmptyRoot::Allow) => {
                Self::LegacyEmpty(frame)
            }
            (1.., 1.., false) => Self::NonEmpty(frame),
            _ => return Err(FormatError::InvalidBTreeV2Signature),
        })
    }

    fn frame(self) -> Option<BTreeV2NodeFrame> {
        match self {
            Self::Empty => None,
            Self::LegacyEmpty(frame) | Self::NonEmpty(frame) => Some(frame),
        }
    }
}

/// Whether collection accepts a defined zero-record root at depth zero.
#[derive(Clone, Copy, Debug)]
enum LegacyEmptyRoot {
    Allow,
    Reject,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BTreeV2NodeFrame {
    address: RelativeAddress,
    kind: BTreeV2NodeKind,
    records: u16,
    total_records: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BTreeV2NodeKind {
    Internal(NonZeroU16),
    Leaf,
}

impl BTreeV2NodeKind {
    fn from_depth(depth: u16) -> Self {
        match NonZeroU16::new(depth) {
            None => Self::Leaf,
            Some(depth) => Self::Internal(depth),
        }
    }

    fn depth(self) -> u16 {
        match self {
            Self::Leaf => 0,
            Self::Internal(depth) => depth.get(),
        }
    }
}

// "Version 2 B-trees" in the format specification, version 4.0, defines the version 0 node
// signatures, six-byte prefix, and four-byte trailing checksum.
pub(super) const NODE_PREFIX_LEN: usize = 6;
pub(super) const NODE_CHECKSUM_LEN: usize = 4;
pub(super) const NODE_OVERHEAD: u32 = 10;
pub(super) const NODE_VERSION: u8 = 0;
pub(super) const LEAF_SIGNATURE: &[u8; 4] = b"BTLF";
pub(super) const INTERNAL_SIGNATURE: &[u8; 4] = b"BTIN";

#[cfg(test)]
#[path = "tests/node.rs"]
mod tests;

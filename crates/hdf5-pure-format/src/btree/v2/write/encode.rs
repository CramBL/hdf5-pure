use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::btree::v2;
use crate::btree::v2::header::HEADER_SIGNATURE;
use crate::btree::v2::header::HEADER_VERSION;
use crate::btree::v2::node::INTERNAL_SIGNATURE;
use crate::btree::v2::node::LEAF_SIGNATURE;
use crate::btree::v2::node::NODE_CHECKSUM_LEN;
use crate::btree::v2::node::NODE_VERSION;
use crate::bytes::UnexpectedEof;
use crate::checksum;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width;
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

use super::checked::{self, CheckedNodeEncoding};
use super::placement::BTreeV2Placement;
use super::plan::{BTreeV2Plan, CheckedRecords};

/// A serialized version 2 B-tree: the header, and the nodes it points to.
pub struct BTreeV2Image {
    /// The header, signature `BTHD`.
    pub header: Vec<u8>,
    /// The nodes back to back, each `node_size` bytes, with the root last.
    pub nodes: Vec<u8>,
}

/// A version 2 B-tree's version 0 header with checked field widths and root address.
///
/// Created by [`BTreeV2Placement::header_encoding`]. Its [`Encode`] implementation writes the
/// `BTHD` header and its trailing Jenkins lookup3 checksum.
///
/// The header layout is defined in "Version 2 B-trees" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy, Debug)]
pub struct BTreeV2HeaderEncoding {
    tree_type: u8,
    node_size: u32,
    record_size: NonZeroU16,
    depth: u16,
    root_address: StoredAddress,
    root_records: u16,
    total_records: u64,
    widths: FormatWidths,
}

impl BTreeV2HeaderEncoding {
    fn from_checked(
        nodes: &CheckedNodeEncoding<'_>,
        root_address: Option<StoredAddress>,
        length_width: LengthWidth,
    ) -> Result<Self, FormatError> {
        let plan = nodes.plan();
        if !width::length_width_holds(length_width, plan.total_records()) {
            return Err(FormatError::LengthTooLarge {
                length: plan.total_records(),
                length_size: length_width.get(),
            });
        }
        let root_address = if let Some(address) = root_address {
            plan.block_end(address, 0)?;
            address
        } else {
            StoredAddress::undefined(plan.offset_width())
        };
        Ok(Self {
            tree_type: plan.tree_type(),
            node_size: plan.node_size(),
            record_size: plan.record_size(),
            depth: plan.depth(),
            root_address,
            root_records: nodes.root_records(),
            total_records: plan.total_records(),
            widths: FormatWidths {
                offsets: plan.offset_width(),
                lengths: length_width,
            },
        })
    }

    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for BTreeV2HeaderEncoding {
    type Error = UnexpectedEof;

    /// Returns the exact encoded length of the header in bytes, including its checksum.
    fn encoded_len(&self) -> usize {
        v2::btree_v2_header_size(self.widths.offsets, self.widths.lengths)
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
        let required = self.encoded_len();
        let available = output.len();
        let header = output
            .get_mut(..required)
            .ok_or_else(|| UnexpectedEof::new(required, available))?;
        let (body, checksum_field) = header.split_at_mut(required - NODE_CHECKSUM_LEN);
        let mut writer = SliceWriter::new(body);
        writer.write_bytes(HEADER_SIGNATURE);
        writer.write_byte(HEADER_VERSION);
        writer.write_byte(self.tree_type);
        writer.write_bytes(&self.node_size.to_le_bytes());
        writer.write_bytes(&self.record_size.get().to_le_bytes());
        writer.write_bytes(&self.depth.to_le_bytes());
        writer.write_byte(SPLIT_PERCENT);
        writer.write_byte(MERGE_PERCENT);
        writer.write_uint_le(
            self.root_address.get(),
            usize::from(self.widths.offsets.get()),
        );
        writer.write_bytes(&self.root_records.to_le_bytes());
        writer.write_uint_le(self.total_records, usize::from(self.widths.lengths.get()));
        debug_assert!(writer.remaining.is_empty());
        checksum_field.copy_from_slice(&checksum::jenkins_lookup3(body).to_le_bytes());
        Ok(required)
    }
}

impl Sealed for BTreeV2HeaderEncoding {}

/// A version 2 B-tree's version 0 node with checked records, child addresses, and counts.
///
/// Yielded by [`BTreeV2Placement::node_encodings`]. Its [`Encode`] implementation writes a
/// complete `node_size`-byte leaf (`BTLF`) or internal (`BTIN`) node, including its Jenkins
/// lookup3 checksum and trailing zero padding.
///
/// The node layouts are defined in "Version 2 B-trees" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy)]
pub struct BTreeV2NodeEncoding<'a> {
    encoding: &'a CheckedNodeEncoding<'a>,
    records: CheckedRecords<'a>,
    addresses: CheckedNodeAddresses<'a>,
    index: usize,
}

impl BTreeV2NodeEncoding<'_> {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for BTreeV2NodeEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the full node allocation size in bytes, including the checksum and trailing zero
    /// padding.
    fn encoded_len(&self) -> usize {
        self.encoding.node_size()
    }

    /// Writes the complete node, its checksum, and any trailing zero padding at the start of
    /// `output`, returning the byte count.
    ///
    /// Preserves any bytes in `output` after the node.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let node_buf = output
            .get_mut(..required)
            .ok_or_else(|| UnexpectedEof::new(required, available))?;
        let plan = self.encoding.plan();
        let node = &plan.nodes()[self.index];
        let record_size = usize::from(plan.record_size().get());
        let used_len = {
            let mut writer = SliceWriter::new(node_buf);
            writer.write_bytes(if node.depth() == 0 {
                LEAF_SIGNATURE
            } else {
                INTERNAL_SIGNATURE
            });
            writer.write_byte(NODE_VERSION);
            writer.write_byte(plan.tree_type());
            for &record in node.records() {
                writer.write_bytes(
                    &self.records.bytes()[record * record_size..(record + 1) * record_size],
                );
            }
            for &child in node.children() {
                writer.write_uint_le(
                    self.addresses.address(child).get(),
                    usize::from(plan.offset_width().get()),
                );
                writer.write_uint_le(
                    plan.nodes()[child].records().len().to_u64(),
                    plan.info().max_nrec_size(),
                );
                writer.write_uint_le(
                    self.encoding.subtree_total(child),
                    plan.info().total_nrec_size(node.depth()),
                );
            }
            required - writer.remaining.len()
        };
        let (used, tail) = node_buf.split_at_mut(used_len);
        let (checksum_field, padding) = tail.split_at_mut(NODE_CHECKSUM_LEN);
        checksum_field.copy_from_slice(&checksum::jenkins_lookup3(used).to_le_bytes());
        padding.fill(0);
        Ok(required)
    }
}

impl Sealed for BTreeV2NodeEncoding<'_> {}

impl BTreeV2Plan {
    /// Serializes the tree, with its nodes from `nodes_address` on.
    ///
    /// `records` holds the records back to back in their sort order, `record_count * record_size`
    /// bytes. For a tree with nodes, the header points to the root, the last node. For an empty
    /// tree planned with [`Self::new_with_undefined_empty_root`], the root address is undefined and
    /// `nodes_address` is unused.
    ///
    /// Checks the record buffer, node geometry, counts, and address ranges before encoding the
    /// header or nodes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `offset_width` differs from the plan's address width,
    /// the record buffer length is incorrect, or the plan's geometry or counts are inconsistent.
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the total node size or exclusive end exceeds
    /// [`u64::MAX`]. For a tree with nodes, this check precedes the address-width checks.
    /// Returns [`FormatError::DefinedAddressIsUndefined`] if the nodes start at the undefined
    /// address, or [`FormatError::AddressTooLarge`] if the starting address or exclusive end
    /// exceeds `offset_width`. The exclusive end may equal the undefined address value.
    ///
    /// Returns [`FormatError::LengthTooLarge`] if the record count exceeds `length_width`, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the total node size exceeds [`usize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::StoredAddressExt;
    /// use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, StoredAddress};
    /// use hdf5_pure_format::__private::{
    ///     BTreeV2Plan, BTREE_V2_ATTRIBUTE_NAME, BTREE_V2_NODE_SIZE,
    /// };
    ///
    /// let plan = BTreeV2Plan::new(
    ///     BTREE_V2_ATTRIBUTE_NAME, 2, 17, BTREE_V2_NODE_SIZE, OffsetWidth::Eight,
    /// ).unwrap();
    /// let records = [0; 34];
    /// let image = plan.serialize(
    ///     &records, StoredAddress::new(96), OffsetWidth::Eight, LengthWidth::Eight,
    /// )?;
    /// assert_eq!(image.nodes.len(), usize::try_from(BTREE_V2_NODE_SIZE).unwrap());
    /// let error = plan.serialize(
    ///     &records, StoredAddress::new(u64::MAX), OffsetWidth::Eight, LengthWidth::Eight,
    /// ).err().unwrap();
    /// assert_eq!(error, FormatError::OffsetOverflow {
    ///     offset: u64::MAX,
    ///     length: u64::from(BTREE_V2_NODE_SIZE),
    /// });
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn serialize(
        &self,
        records: &[u8],
        nodes_address: StoredAddress,
        offset_width: OffsetWidth,
        length_width: LengthWidth,
    ) -> Result<BTreeV2Image, FormatError> {
        if offset_width != self.offset_width() {
            return Err(FormatError::Internal(
                "B-tree serialization address width differs from the plan".into(),
            ));
        }
        let length = self
            .checked_nodes_size()
            .ok_or(FormatError::OffsetOverflow {
                offset: nodes_address.get(),
                length: u64::MAX,
            })?;
        if !self.nodes().is_empty() {
            nodes_address.checked_add(length)?;
            self.block_end(nodes_address, length)?;
        }
        let records = self.check_records(records)?;
        let encoding = CheckedNodeEncoding::new(self)?;
        let addresses = CheckedNodeAddresses::Contiguous {
            start: nodes_address,
            node_size: self.node_size(),
        };
        let root_address = self
            .nodes()
            .len()
            .checked_sub(1)
            .map(|index| addresses.address(index));
        let header = BTreeV2HeaderEncoding::from_checked(&encoding, root_address, length_width)?;
        let mut nodes = vec![0; length.to_usize()?];
        let header = header.to_bytes();
        let mut offset = 0;
        for index in 0..self.nodes().len() {
            let node = BTreeV2NodeEncoding {
                encoding: &encoding,
                records,
                addresses,
                index,
            };
            let written = node.encode_into(&mut nodes[offset..])?;
            offset += written;
        }
        debug_assert_eq!(offset, nodes.len());
        Ok(BTreeV2Image { header, nodes })
    }
}

impl BTreeV2Placement<'_> {
    /// Returns a bounded [`Encode`] value for the header with the placed root address.
    ///
    /// For an empty tree planned with [`BTreeV2Plan::new_with_undefined_empty_root`], the root
    /// address is undefined.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if the planned record count exceeds `length_width`.
    pub fn header_encoding(
        &self,
        length_width: LengthWidth,
    ) -> Result<BTreeV2HeaderEncoding, FormatError> {
        BTreeV2HeaderEncoding::from_checked(
            self.encoding(),
            self.addresses().last().copied(),
            length_width,
        )
    }

    /// Returns a bounded [`Encode`] value for each node in placement order.
    ///
    /// Each item pairs the node's stored address with a [`BTreeV2NodeEncoding`] in the same order
    /// as [`Self::blocks`].
    ///
    /// Pass the records back to back in their sort order, with the count and size used to build
    /// the plan. The record buffer length is checked before the iterator is returned.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the supplied byte length differs from the planned
    /// length, or the planned byte length exceeds [`u64::MAX`].
    pub fn node_encodings<'a>(
        &'a self,
        records: &'a [u8],
    ) -> Result<
        impl ExactSizeIterator<Item = (StoredAddress, BTreeV2NodeEncoding<'a>)> + 'a,
        FormatError,
    > {
        let records = self.encoding().plan().check_records(records)?;
        let addresses = CheckedNodeAddresses::Placed(self.addresses());
        Ok(self
            .addresses()
            .iter()
            .copied()
            .enumerate()
            .map(move |(index, address)| {
                (
                    address,
                    BTreeV2NodeEncoding {
                        encoding: self.encoding(),
                        records,
                        addresses,
                        index,
                    },
                )
            }))
    }

    /// Serializes the header with the placed root address.
    ///
    /// For an empty tree planned with [`BTreeV2Plan::new_with_undefined_empty_root`], the root
    /// address is undefined.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if the planned record count exceeds `length_width`.
    pub fn serialize_header(&self, length_width: LengthWidth) -> Result<Vec<u8>, FormatError> {
        self.header_encoding(length_width)
            .map(BTreeV2HeaderEncoding::to_bytes)
    }

    /// Serializes one complete node per iterator step, in placement order.
    ///
    /// Each item contains the node's stored address and encoded bytes, including its checksum
    /// and trailing zero padding. The order is the same as [`Self::blocks`].
    ///
    /// Pass the records back to back in their sort order, with the count and size used to build
    /// the plan. The record buffer length is checked before the iterator is returned. See
    /// [`BTreeV2Plan::place`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the supplied byte length differs from the planned
    /// length, or the planned byte length exceeds [`u64::MAX`].
    pub fn serialize_nodes<'a>(
        &'a self,
        records: &'a [u8],
    ) -> Result<
        impl ExactSizeIterator<Item = Result<(StoredAddress, Vec<u8>), FormatError>> + 'a,
        FormatError,
    > {
        Ok(self
            .node_encodings(records)?
            .map(|(address, node)| Ok((address, node.to_bytes()))))
    }
}

/// Node-address lookup for contiguous or independently placed allocations.
#[derive(Clone, Copy)]
enum CheckedNodeAddresses<'a> {
    Contiguous {
        start: StoredAddress,
        node_size: u32,
    },
    Placed(&'a [StoredAddress]),
}

impl CheckedNodeAddresses<'_> {
    fn address(self, index: usize) -> StoredAddress {
        match self {
            Self::Contiguous { start, node_size } => {
                let offset = index.to_u64() * u64::from(node_size);
                debug_assert!(start.get().checked_add(offset).is_some());
                StoredAddress::new(start.get() + offset)
            }
            Self::Placed(addresses) => addresses[index],
        }
    }
}

struct SliceWriter<'a> {
    remaining: &'a mut [u8],
}

impl<'a> SliceWriter<'a> {
    fn new(output: &'a mut [u8]) -> Self {
        Self { remaining: output }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        let (head, tail) = core::mem::take(&mut self.remaining).split_at_mut(bytes.len());
        head.copy_from_slice(bytes);
        self.remaining = tail;
    }

    fn write_byte(&mut self, byte: u8) {
        self.write_bytes(&[byte]);
    }

    fn write_uint_le(&mut self, value: u64, width: usize) {
        debug_assert!(width == 0 || checked::count_fits(value, width));
        self.write_bytes(&value.to_le_bytes()[..width]);
    }
}

/// The split percentage of the header, 100 in `H5A_NAME_BT2_SPLIT_PERC` and
/// `H5HF_HUGE_BT2_SPLIT_PERC` (HDF5 2.2.0).
const SPLIT_PERCENT: u8 = 100;

/// The merge percentage of the header, 40 in `H5A_NAME_BT2_MERGE_PERC` and
/// `H5HF_HUGE_BT2_MERGE_PERC` (HDF5 2.2.0).
const MERGE_PERCENT: u8 = 40;

#[cfg(test)]
#[path = "tests/encode.rs"]
mod tests;

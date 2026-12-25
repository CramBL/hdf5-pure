use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use crate::address::{DecodedRelativeAddress, RelativeAddress};
use crate::attribute_info::{AttributeCreationOrderIndex, AttributeInfoMessage};
use crate::btree::v2::write::{BTreeV2HeaderEncoding, BTreeV2NodeEncoding, BTreeV2Placement};
use crate::btree::v2::{HugeObjectDirectRecord, HugeObjectRecord};
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::fractal_heap::write::{ManagedHeapBlockEncoding, ManagedHeapPlacement};
use crate::fractal_heap::{
    FractalHeapHeader, FractalHeapHeaderEncoding, FractalHeapIdLayout, HugeHeapIdEncoding,
    ManagedHeapIdEncoding,
};
use crate::width::LengthWidth;

use super::DenseAttrPlan;
use super::encode::AttributeIndexRecords;
use super::geometry::DENSE_ATTR_HEAP_ID_LENGTH;

/// Dense attribute storage with checked, independent block addresses.
///
/// The complete block ranges are disjoint and have defined start addresses and representable
/// exclusive ends. [`DenseAttrPlan::place`] constructs the placement in
/// [`DenseAttrPlan::block_lengths`] order. Alignment and page boundaries are chosen by the caller.
#[derive(Debug)]
pub struct DenseAttrPlacement<'a> {
    plan: &'a DenseAttrPlan,
    addresses: Vec<RelativeAddress>,
    managed: Vec<&'a [u8]>,
    heap: ManagedHeapPlacement<'a>,
    header: FractalHeapHeader,
    name: PlacedIndex<'a>,
    creation: Option<PlacedIndex<'a>>,
    huge_index: Option<PlacedIndex<'a>>,
    huge: Vec<&'a [u8]>,
    info: AttributeInfoMessage,
}

impl<'a> DenseAttrPlacement<'a> {
    pub(super) fn new(
        plan: &'a DenseAttrPlan,
        addresses: &[RelativeAddress],
    ) -> Result<Self, FormatError> {
        let attributes = plan.attributes();
        let geometry = plan.geometry();
        let widths = geometry.widths();
        let info = plan.placement_info(addresses)?;
        let heap_end = 1 + geometry.managed_plan().block_lengths().len();
        let heap = geometry.managed_plan().place(&addresses[1..heap_end])?;
        let mut cursor = heap_end;
        let name_end = cursor + 1 + geometry.name_plan().block_lengths().len();
        let mut name = PlacedIndex {
            address: addresses[cursor],
            placement: geometry
                .name_plan()
                .place(&addresses[cursor + 1..name_end])?,
            records: Vec::new(),
        };
        cursor = name_end;
        let mut creation = geometry
            .corder_plan()
            .map(|tree| {
                let end = cursor + 1 + tree.block_lengths().len();
                let placed = PlacedIndex {
                    address: addresses[cursor],
                    placement: tree.place(&addresses[cursor + 1..end])?,
                    records: Vec::new(),
                };
                cursor = end;
                Ok::<_, FormatError>(placed)
            })
            .transpose()?;
        let mut huge_index = geometry
            .huge_plan()
            .map(|tree| {
                let end = cursor + 1 + tree.block_lengths().len();
                let placed = PlacedIndex {
                    address: addresses[cursor],
                    placement: tree.place(&addresses[cursor + 1..end])?,
                    records: Vec::new(),
                };
                cursor = end;
                Ok::<_, FormatError>(placed)
            })
            .transpose()?;
        let huge_addresses = &addresses[cursor..];
        let header = plan.heap_header(
            heap.root_address(),
            huge_index
                .as_ref()
                .map_or(RelativeAddress::undefined(widths.offsets), |index| {
                    index.address
                }),
        );
        let ids = FractalHeapIdLayout::new(&header, widths.offsets, widths.lengths);
        let mut managed = Vec::with_capacity(attributes.len() - geometry.huge_count());
        let mut huge = Vec::with_capacity(geometry.huge_count());
        let mut heap_ids = Vec::with_capacity(attributes.len());
        let direct = header.huge_ids_direct_with_widths(widths);
        let huge_record_size = if direct {
            HugeObjectDirectRecord::size(widths.offsets, widths.lengths)
        } else {
            HugeObjectRecord::size(widths.offsets, widths.lengths)
        };
        let mut huge_records =
            Vec::with_capacity(geometry.huge_count() * usize::from(huge_record_size));
        let mut direct_records = Vec::with_capacity(if direct { geometry.huge_count() } else { 0 });
        for (attribute, huge_id) in attributes.iter().zip(geometry.huge_id_of()) {
            let mut id = [0u8; DENSE_ATTR_HEAP_ID_LENGTH as usize];
            if let Some(huge_id) = huge_id {
                let address = huge_addresses[huge.len()];
                let length = attribute.bytes().len().to_u64();
                huge.push(attribute.bytes());
                if direct {
                    direct_records.push(HugeObjectDirectRecord { address, length });
                    HugeHeapIdEncoding::direct(&header, widths, address, length)?
                        .encode_into(&mut id)?;
                } else {
                    HugeObjectRecord {
                        address,
                        length,
                        id: *huge_id,
                    }
                    .encode(
                        &mut huge_records,
                        widths.offsets,
                        widths.lengths,
                    )?;
                    HugeHeapIdEncoding::indirect(&header, widths, *huge_id)?
                        .encode_into(&mut id)?;
                }
            } else {
                ManagedHeapIdEncoding::new(
                    &header,
                    geometry.managed_plan().heap_offset(managed.len()),
                    attribute.bytes().len().to_u64(),
                )?
                .encode_into(&mut id)?;
                managed.push(attribute.bytes());
            }
            heap_ids.push(id);
        }
        if direct {
            direct_records.sort_unstable_by_key(|record| record.address);
            for record in direct_records {
                record.encode(&mut huge_records, widths.offsets, widths.lengths)?;
            }
        }
        let records = AttributeIndexRecords::new(plan, &ids, &heap_ids)?;
        name.records = records.name_records()?;
        if let Some(index) = &mut creation {
            index.records = records.creation_records()?;
        }
        if let Some(index) = &mut huge_index {
            index.records = huge_records;
        }
        Ok(Self {
            plan,
            addresses: addresses.to_vec(),
            managed,
            heap,
            header,
            name,
            creation,
            huge_index,
            huge,
            info,
        })
    }

    /// Returns complete block addresses and lengths in serialization order.
    ///
    /// The order matches [`DenseAttrPlan::block_lengths`].
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (RelativeAddress, u64)> + '_ {
        self.addresses
            .iter()
            .copied()
            .zip(self.plan.block_lengths())
    }

    /// Returns the object-header metadata with the placed heap and index addresses.
    pub fn attribute_info(&self) -> &AttributeInfoMessage {
        &self.info
    }

    /// Returns a bounded [`Encode`] value for each placed block in placement order.
    ///
    /// Each item pairs a block's stored address with a [`DenseAttrBlockEncoding`] in the order
    /// returned by [`Self::blocks`]. Headers, managed payloads, and index record buffers are
    /// checked before the iterator is returned. Huge-object variants borrow their payload bytes
    /// from the plan, which callers can access with
    /// [`DenseAttrBlockEncoding::borrowed_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the managed object count or an index record buffer
    /// length differs from the plan, [`FormatError::DataSizeMismatch`] if a managed payload's
    /// length differs from its planned size, [`FormatError::LengthTooLarge`] if a heap or index
    /// field exceeds the encoded length width, [`FormatError::AddressTooLarge`] if a header
    /// address exceeds the encoded address width, and [`FormatError::DefinedAddressIsUndefined`]
    /// if the heap header address equals that width's undefined value.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::FormatError;
    /// use hdf5_pure_format::__private::{dense_attrs_plan, DenseAttrCreationOrder, Encode};
    ///
    /// let plan = dense_attrs_plan(&[], DenseAttrCreationOrder::Untracked)?;
    /// let mut cursor = 0x8000;
    /// let addresses: Vec<_> = plan
    ///     .block_lengths()
    ///     .map(|length| {
    ///         let address = RelativeAddress::new(cursor);
    ///         cursor += length + 64;
    ///         address
    ///     })
    ///     .collect();
    /// let placement = plan.place(&addresses)?;
    /// let mut buffer = Vec::new();
    /// for ((expected_address, expected_len), (address, block)) in
    ///     placement.blocks().zip(placement.block_encodings()?)
    /// {
    ///     assert_eq!(address, expected_address);
    ///     if let Some(bytes) = block.borrowed_bytes() {
    ///         assert_eq!(bytes.len() as u64, expected_len);
    ///     } else {
    ///         buffer.resize(block.encoded_len(), 0);
    ///         let written = block.encode_into(&mut buffer).unwrap();
    ///         assert_eq!(written as u64, expected_len);
    ///     }
    /// }
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn block_encodings(
        &self,
    ) -> Result<
        impl ExactSizeIterator<Item = (RelativeAddress, DenseAttrBlockEncoding<'_>)> + '_,
        FormatError,
    > {
        let Self {
            plan,
            addresses,
            managed,
            heap,
            header,
            name,
            creation,
            huge_index,
            huge,
            info: _,
        } = self;
        let widths = plan.geometry().widths();
        let heap_address = addresses[0];
        let heap_header = FractalHeapHeaderEncoding::new(header, widths)?;
        let heap_blocks = heap
            .block_encodings(managed, heap_address)?
            .map(|(address, block)| (address, DenseAttrBlockEncoding::HeapBlock(block)));
        let name_blocks = name.block_encodings(widths.lengths)?;
        let creation_blocks = creation
            .as_ref()
            .map(|index| index.block_encodings(widths.lengths))
            .transpose()?;
        let huge_index_blocks = huge_index
            .as_ref()
            .map(|index| index.block_encodings(widths.lengths))
            .transpose()?;
        let huge_start = addresses.len() - huge.len();
        let huge_blocks = addresses[huge_start..]
            .iter()
            .copied()
            .zip(huge.iter().copied())
            .map(|(address, bytes)| (address, DenseAttrBlockEncoding::HugeObject(bytes)));
        let inner = core::iter::once((
            heap_address,
            DenseAttrBlockEncoding::HeapHeader(heap_header),
        ))
        .chain(heap_blocks)
        .chain(name_blocks)
        .chain(creation_blocks.into_iter().flatten())
        .chain(huge_index_blocks.into_iter().flatten())
        .chain(huge_blocks);
        Ok(ExactBlockIter {
            inner,
            remaining: addresses.len(),
        })
    }

    /// Serializes complete blocks in placement order.
    ///
    /// The order matches [`Self::blocks`]. Metadata bytes are owned, and huge-object bytes are
    /// borrowed from the plan. Headers, managed payloads, and index record buffers are checked
    /// before the iterator is returned, and each metadata block is encoded as the iterator
    /// advances. See [`DenseAttrPlan::place`] for an example.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::block_encodings`].
    pub fn serialize_blocks(
        &self,
    ) -> Result<
        impl ExactSizeIterator<Item = Result<DenseAttrBlock<'_>, FormatError>> + '_,
        FormatError,
    > {
        Ok(self.block_encodings()?.map(|(address, block)| {
            Ok(DenseAttrBlock {
                address,
                bytes: block.to_cow_bytes(),
            })
        }))
    }
}

impl DenseAttrPlan {
    pub(super) fn placement_info(
        &self,
        addresses: &[RelativeAddress],
    ) -> Result<AttributeInfoMessage, FormatError> {
        let lengths = self.block_lengths();
        let expected = lengths.len();
        if addresses.len() != expected {
            return Err(FormatError::DenseAttributeBlockCount {
                expected,
                actual: addresses.len(),
            });
        }
        let mut ranges = Vec::with_capacity(expected);
        for (index, (&address, length)) in addresses.iter().zip(lengths).enumerate() {
            let end = self.block_end(address, length)?;
            ranges.push((address.get(), end, index));
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(FormatError::DenseAttributeBlockOverlap {
                    first: pair[0].2,
                    second: pair[1].2,
                });
            }
        }
        let geometry = self.geometry();
        let name = 1 + geometry.managed_plan().block_lengths().len();
        let creation = name + 1 + geometry.name_plan().block_lengths().len();
        AttributeInfoMessage::new(
            geometry.widths().offsets,
            geometry.indexes().next_index(),
            DecodedRelativeAddress::Defined(addresses[0]),
            DecodedRelativeAddress::Defined(addresses[name]),
            if geometry.indexes().indexed() {
                AttributeCreationOrderIndex::Defined(addresses[creation])
            } else {
                AttributeCreationOrderIndex::Absent
            },
        )
    }
}

/// One placed dense-attribute block ready to encode into a caller-supplied buffer.
///
/// Yielded by [`DenseAttrPlacement::block_encodings`]. Its [`Encode`] implementation writes a
/// complete metadata block, including its checksum and any unused block space, or copies a
/// huge-object payload. Use [`Self::borrowed_bytes`] to read a huge-object payload without
/// copying.
#[derive(Clone, Copy, Debug)]
pub enum DenseAttrBlockEncoding<'a> {
    /// A version 2 B-tree header (`BTHD`) for the name, creation-order, or huge-object index.
    BTreeHeader(BTreeV2HeaderEncoding),
    /// A version 2 B-tree leaf (`BTLF`) or internal (`BTIN`) node.
    BTreeNode(BTreeV2NodeEncoding<'a>),
    /// A managed fractal-heap direct (`FHDB`) or indirect (`FHIB`) block.
    HeapBlock(ManagedHeapBlockEncoding<'a>),
    /// A version 0 fractal-heap header (`FRHP`).
    HeapHeader(FractalHeapHeaderEncoding),
    /// A huge-object attribute message stored outside the managed heap blocks.
    HugeObject(&'a [u8]),
}

impl<'a> DenseAttrBlockEncoding<'a> {
    /// Returns the borrowed payload slice for [`Self::HugeObject`], or `None` for metadata blocks.
    pub fn borrowed_bytes(&self) -> Option<&'a [u8]> {
        match self {
            Self::HugeObject(bytes) => Some(bytes),
            Self::BTreeHeader(_)
            | Self::BTreeNode(_)
            | Self::HeapBlock(_)
            | Self::HeapHeader(_) => None,
        }
    }

    fn to_cow_bytes(self) -> Cow<'a, [u8]> {
        match self {
            Self::HugeObject(bytes) => Cow::Borrowed(bytes),
            Self::BTreeHeader(_)
            | Self::BTreeNode(_)
            | Self::HeapBlock(_)
            | Self::HeapHeader(_) => {
                let mut bytes = vec![0; self.encoded_len()];
                assert!(
                    self.encode_into(&mut bytes).is_ok(),
                    "allocated buffer matches encoded_len"
                );
                Cow::Owned(bytes)
            }
        }
    }
}

impl Encode for DenseAttrBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the complete encoded block length in bytes, including any checksum and unused
    /// block space.
    fn encoded_len(&self) -> usize {
        match self {
            Self::BTreeHeader(header) => header.encoded_len(),
            Self::BTreeNode(node) => node.encoded_len(),
            Self::HeapBlock(block) => block.encoded_len(),
            Self::HeapHeader(header) => header.encoded_len(),
            Self::HugeObject(bytes) => bytes.len(),
        }
    }

    /// Writes the complete block at the start of `output`, returning the byte count.
    ///
    /// Preserves any bytes in `output` after the block.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        match self {
            Self::BTreeHeader(header) => header.encode_into(output),
            Self::BTreeNode(node) => node.encode_into(output),
            Self::HeapBlock(block) => block.encode_into(output),
            Self::HeapHeader(header) => header.encode_into(output),
            Self::HugeObject(bytes) => {
                let required = bytes.len();
                let available = output.len();
                let target = output
                    .get_mut(..required)
                    .ok_or_else(|| UnexpectedEof::new(required, available))?;
                target.copy_from_slice(bytes);
                Ok(required)
            }
        }
    }
}

impl Sealed for DenseAttrBlockEncoding<'_> {}

/// One complete serialized dense-attribute block at its stored address.
///
/// Metadata bytes are owned. Huge-object bytes are borrowed from the [`DenseAttrPlan`].
#[derive(Debug)]
pub struct DenseAttrBlock<'a> {
    /// The block's stored file address.
    pub address: RelativeAddress,
    /// The complete encoded block, including framing where present.
    pub bytes: Cow<'a, [u8]>,
}

#[derive(Debug)]
struct PlacedIndex<'a> {
    address: RelativeAddress,
    placement: BTreeV2Placement<'a>,
    records: Vec<u8>,
}

impl PlacedIndex<'_> {
    fn block_encodings(
        &self,
        length_width: LengthWidth,
    ) -> Result<impl Iterator<Item = (RelativeAddress, DenseAttrBlockEncoding<'_>)> + '_, FormatError>
    {
        let header = self.placement.header_encoding(length_width)?;
        let nodes = self
            .placement
            .node_encodings(&self.records)?
            .map(|(address, node)| (address, DenseAttrBlockEncoding::BTreeNode(node)));
        Ok(
            core::iter::once((self.address, DenseAttrBlockEncoding::BTreeHeader(header)))
                .chain(nodes),
        )
    }
}

struct ExactBlockIter<I> {
    inner: I,
    remaining: usize,
}

impl<I: Iterator> Iterator for ExactBlockIter<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some(item) => {
                self.remaining -= 1;
                Some(item)
            }
            None => {
                debug_assert_eq!(self.remaining, 0);
                None
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<I: Iterator> ExactSizeIterator for ExactBlockIter<I> {}

#[cfg(test)]
#[path = "tests/placement.rs"]
mod tests;

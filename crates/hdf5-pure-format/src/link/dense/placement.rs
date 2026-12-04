use alloc::vec;
use alloc::vec::Vec;

use super::plan::DenseLinkPlan;
use crate::address::StoredAddress;
use crate::btree::v2::write::{BTreeV2HeaderEncoding, BTreeV2NodeEncoding, BTreeV2Placement};
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::fractal_heap::FractalHeapHeaderEncoding;
use crate::fractal_heap::write::{ManagedHeapBlockEncoding, ManagedHeapPlacement};
use crate::link::info::{LinkInfoAddressField, LinkInfoMessage};

/// A dense-link plan with checked, disjoint stored ranges for its heap and indexes.
///
/// Created by [`DenseLinkPlan::place`]. Includes the heap and index headers and all their blocks.
/// The caller allocates storage and writes each serialized block at its stored address.
pub struct DenseLinkPlacement<'a> {
    plan: &'a DenseLinkPlan,
    addresses: Vec<StoredAddress>,
    objects: Vec<&'a [u8]>,
    heap: ManagedHeapPlacement<'a>,
    name: BTreeV2Placement<'a>,
    creation_index: Option<BTreeV2Placement<'a>>,
    info: LinkInfoMessage,
}

impl<'a> DenseLinkPlacement<'a> {
    pub(super) fn new(
        plan: &'a DenseLinkPlan,
        addresses: &[StoredAddress],
    ) -> Result<Self, FormatError> {
        let expected = plan.block_count();
        if addresses.len() != expected {
            return Err(FormatError::DenseLinkBlockCount {
                expected,
                actual: addresses.len(),
            });
        }
        let heap_end = 1 + plan.heap().block_lengths().len();
        let name_end = heap_end + 1 + plan.name_index().tree().block_lengths().len();
        let mut header_fields = [
            (0, LinkInfoAddressField::Heap),
            (heap_end, LinkInfoAddressField::NameIndex),
            (name_end, LinkInfoAddressField::CreationIndex),
        ]
        .into_iter()
        .take(2 + usize::from(plan.creation_index().is_some()))
        .peekable();
        let mut info = plan.compact_info();
        let mut ranges = Vec::with_capacity(expected);
        for (index, (&address, length)) in addresses.iter().zip(plan.block_lengths()).enumerate() {
            if let Some((_, field)) = header_fields.next_if(|(position, _)| *position == index) {
                info.set_defined_address(field, address)?;
            } else {
                plan.address(address, 0)?;
            }
            let end = address
                .get()
                .checked_add(length)
                .ok_or(FormatError::OffsetOverflow {
                    offset: address.get(),
                    length,
                })?;
            if end > StoredAddress::undefined(plan.widths().offsets).get() {
                return Err(FormatError::AddressTooLarge {
                    address: end,
                    offset_size: plan.widths().offsets.get(),
                });
            }
            ranges.push((address.get(), end, index));
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(FormatError::DenseLinkBlockOverlap {
                    first: pair[0].2,
                    second: pair[1].2,
                });
            }
        }
        let heap = plan.heap().place(&addresses[1..heap_end])?;
        let name = plan
            .name_index()
            .tree()
            .place(&addresses[heap_end + 1..name_end])?;
        let creation_placement = plan
            .creation_index()
            .map(|index| index.tree().place(&addresses[name_end + 1..]))
            .transpose()?;
        Ok(DenseLinkPlacement {
            plan,
            addresses: addresses.to_vec(),
            objects: plan.objects(),
            heap,
            name,
            creation_index: creation_placement,
            info,
        })
    }

    /// Returns each block's stored address and complete serialized length in placement order.
    ///
    /// The order is the same as [`DenseLinkPlan::block_lengths`].
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (StoredAddress, u64)> + '_ {
        self.addresses
            .iter()
            .copied()
            .zip(self.plan.block_lengths())
    }

    /// Returns Link Info metadata with the placed heap and index header addresses.
    ///
    /// Preserves the plan's creation-order policy and next-index counter.
    pub fn link_info(&self) -> &LinkInfoMessage {
        &self.info
    }

    /// Returns a bounded [`Encode`] value for each placed block in placement order.
    ///
    /// Each item pairs a block's stored address with a [`DenseLinkBlockEncoding`] in the order
    /// returned by [`Self::blocks`]. Headers, object counts, object lengths, and index record
    /// buffers are checked before the iterator is returned.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the object count or an index record buffer length
    /// differs from the plan, [`FormatError::DataSizeMismatch`] if an object's length differs from
    /// its planned size, [`FormatError::LengthTooLarge`] if a heap or index field exceeds the
    /// encoded length width, [`FormatError::AddressTooLarge`] if a header address exceeds the
    /// encoded address width, and [`FormatError::DefinedAddressIsUndefined`] if the heap header
    /// address equals that width's undefined value.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::StoredAddressExt;
    /// use hdf5_pure_core::StoredAddress;
    /// use hdf5_pure_format::{CharacterSet, LengthWidth, OffsetWidth};
    /// use hdf5_pure_format::__private::{
    ///     DenseLinkPlan, DenseLinkPlanError, Encode, GroupLinkStorage, LinkInfoMessage,
    ///     OwnedLink, OwnedLinkTarget,
    /// };
    ///
    /// let links = vec![OwnedLink::new(
    ///     b"alias".to_vec(),
    ///     CharacterSet::Ascii,
    ///     OwnedLinkTarget::soft(b"/data".to_vec()),
    ///     None,
    /// )?];
    /// let info = LinkInfoMessage::compact(OffsetWidth::Eight, None, false);
    /// let plan = DenseLinkPlan::new(GroupLinkStorage::new(&info, links)?, LengthWidth::Eight)?;
    /// let mut cursor = 4096;
    /// let addresses: Vec<_> = plan
    ///     .block_lengths()
    ///     .map(|length| {
    ///         let address = StoredAddress::new(cursor);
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
    ///     buffer.resize(block.encoded_len(), 0);
    ///     let written = block.encode_into(&mut buffer).unwrap();
    ///     assert_eq!(written as u64, expected_len);
    /// }
    /// # Ok::<(), DenseLinkPlanError>(())
    /// ```
    pub fn block_encodings(
        &self,
    ) -> Result<
        impl ExactSizeIterator<Item = (StoredAddress, DenseLinkBlockEncoding<'_>)> + '_,
        FormatError,
    > {
        let Self {
            plan,
            addresses,
            objects,
            heap,
            name,
            creation_index,
            info: _,
        } = self;
        let widths = plan.widths();
        let mut header = plan.header().clone();
        header.root_block_address = heap.root_address();
        let heap_address = addresses[0];
        let heap_header = FractalHeapHeaderEncoding::new(&header, widths)?;
        let heap_blocks = heap
            .block_encodings(objects, heap_address)?
            .map(|(address, block)| (address, DenseLinkBlockEncoding::HeapBlock(block)));
        let name_header = name.header_encoding(widths.lengths)?;
        let name_address = addresses[1 + plan.heap().block_lengths().len()];
        let name_nodes = name
            .node_encodings(plan.name_index().records())?
            .map(|(address, node)| (address, DenseLinkBlockEncoding::BTreeNode(node)));
        let creation = creation_index
            .as_ref()
            .zip(plan.creation_index())
            .map(|(placement, index)| {
                let header = placement.header_encoding(widths.lengths)?;
                let address = addresses[2
                    + plan.heap().block_lengths().len()
                    + plan.name_index().tree().block_lengths().len()];
                let nodes = placement
                    .node_encodings(index.records())?
                    .map(|(address, node)| (address, DenseLinkBlockEncoding::BTreeNode(node)));
                Ok::<_, FormatError>(
                    core::iter::once((address, DenseLinkBlockEncoding::BTreeHeader(header)))
                        .chain(nodes),
                )
            })
            .transpose()?;
        let inner = core::iter::once((
            heap_address,
            DenseLinkBlockEncoding::HeapHeader(heap_header),
        ))
        .chain(heap_blocks)
        .chain(core::iter::once((
            name_address,
            DenseLinkBlockEncoding::BTreeHeader(name_header),
        )))
        .chain(name_nodes)
        .chain(creation.into_iter().flatten());
        Ok(ExactBlockIter {
            inner,
            remaining: addresses.len(),
        })
    }

    /// Serializes the placed heap and indexes into separate block buffers.
    ///
    /// Each item contains a stored address and its encoded bytes, including checksums and unused
    /// block space, in the order returned by [`Self::blocks`]. Headers, object counts, object
    /// lengths, and index record buffers are checked before the iterator is returned, and each
    /// block is encoded as the iterator advances. See [`DenseLinkPlan`] for an example.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::block_encodings`].
    pub fn serialize_blocks(
        &self,
    ) -> Result<
        impl ExactSizeIterator<Item = Result<(StoredAddress, Vec<u8>), FormatError>> + '_,
        FormatError,
    > {
        Ok(self
            .block_encodings()?
            .map(|(address, block)| Ok((address, block.to_bytes()))))
    }
}

/// One placed dense-link block ready to encode into a caller-supplied buffer.
///
/// Yielded by [`DenseLinkPlacement::block_encodings`]. Its [`Encode`] implementation writes the
/// complete block, including its checksum and any unused block space.
#[derive(Clone, Copy)]
pub enum DenseLinkBlockEncoding<'a> {
    /// A version 2 B-tree header (`BTHD`) for the name or creation-order index.
    BTreeHeader(BTreeV2HeaderEncoding),
    /// A version 2 B-tree leaf (`BTLF`) or internal (`BTIN`) node.
    BTreeNode(BTreeV2NodeEncoding<'a>),
    /// A managed fractal-heap direct (`FHDB`) or indirect (`FHIB`) block.
    HeapBlock(ManagedHeapBlockEncoding<'a>),
    /// A version 0 fractal-heap header (`FRHP`).
    HeapHeader(FractalHeapHeaderEncoding),
}

impl DenseLinkBlockEncoding<'_> {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for DenseLinkBlockEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the complete encoded block length in bytes, including its checksum and any unused
    /// block space.
    fn encoded_len(&self) -> usize {
        match self {
            Self::BTreeHeader(header) => header.encoded_len(),
            Self::BTreeNode(node) => node.encoded_len(),
            Self::HeapBlock(block) => block.encoded_len(),
            Self::HeapHeader(header) => header.encoded_len(),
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
        }
    }
}

impl Sealed for DenseLinkBlockEncoding<'_> {}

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

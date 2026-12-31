use alloc::vec::{IntoIter, Vec};
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{MetadataBytesExt as _, ReadAt};
use hdf5_pure_core::{
    FormatError, Link, MetadataBytes, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    BTreeV1Node, FormatWidths, LocalHeap, Narrow as _, SymbolTableEntry, SymbolTableMessage,
};

use super::read;
use crate::address::AddressMap;
use crate::btree_v1::visit::{V1NodeLevel, V1TreeVisitState};
use crate::view::{PhysicalBytes, PhysicalView, RangeReader};

/// An owned incremental cursor over the links of a version 1 symbol-table group.
#[derive(Debug)]
pub struct V1GroupLinkCursor {
    sym_table_msg: SymbolTableMessage,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    heap: Option<CachedLocalHeap>,
    visits: V1TreeVisitState,
    leaf_snods: IntoIter<RelativeAddress>,
    current_snod: IntoIter<SymbolTableEntry>,
    finished: bool,
}

impl V1GroupLinkCursor {
    /// Creates a cursor for the version 1 group `sym_table_msg` describes.
    pub fn new(
        sym_table_msg: SymbolTableMessage,
        widths: FormatWidths,
        group_leaf_node_k: Option<NonZeroU16>,
    ) -> Self {
        let visits = V1TreeVisitState::new(sym_table_msg.btree_address, widths.offsets);
        Self {
            sym_table_msg,
            widths,
            group_leaf_node_k,
            heap: None,
            visits,
            leaf_snods: Vec::new().into_iter(),
            current_snod: Vec::new().into_iter(),
            finished: false,
        }
    }

    /// Creates a cursor with a B-tree traversal work limit of `limit` units.
    pub fn with_work_limit(
        sym_table_msg: SymbolTableMessage,
        widths: FormatWidths,
        group_leaf_node_k: Option<NonZeroU16>,
        limit: u64,
    ) -> Self {
        let visits =
            V1TreeVisitState::with_limit(sym_table_msg.btree_address, widths.offsets, limit);
        Self {
            sym_table_msg,
            widths,
            group_leaf_node_k,
            heap: None,
            visits,
            leaf_snods: Vec::new().into_iter(),
            current_snod: Vec::new().into_iter(),
            finished: false,
        }
    }

    /// Returns the next link from `source`, or [`None`] once finished or after an error.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private v1 group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_link(
        &mut self,
        source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    ) -> Result<Option<Link>, FormatError> {
        debug_assert_eq!(self.widths, source.widths());
        let widths = self.widths;
        let stored = source.stored();
        self.step(&source, source.address_map(), |address| {
            BTreeV1Node::parse_from_source(&stored, address, widths)
        })
    }

    /// Returns the next link from `physical`, or [`None`] once finished or after an error.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private v1 group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_link_from_bytes(
        &mut self,
        physical: PhysicalBytes<'_>,
    ) -> Result<Option<Link>, FormatError> {
        let widths = self.widths;
        self.step(physical.bytes(), physical.address_map(), |address| {
            BTreeV1Node::parse_at(
                physical.bytes(),
                physical
                    .address_map()
                    .to_physical(address)?
                    .get()
                    .to_usize()?,
                widths,
            )
        })
    }

    /// Returns the number of entries buffered from the current symbol-table node, or 0 once
    /// finished.
    pub fn buffered_len(&self) -> usize {
        if self.finished {
            0
        } else {
            self.current_snod.len()
        }
    }

    fn step(
        &mut self,
        file: &(impl RangeReader + ?Sized),
        addresses: AddressMap,
        read_btree_node: impl FnMut(RelativeAddress) -> Result<BTreeV1Node, FormatError>,
    ) -> Result<Option<Link>, FormatError> {
        if self.finished {
            return Ok(None);
        }
        let result = self.step_inner(file, addresses, read_btree_node);
        if matches!(result, Ok(None) | Err(_)) {
            self.finished = true;
        }
        result
    }

    fn step_inner(
        &mut self,
        file: &(impl RangeReader + ?Sized),
        addresses: AddressMap,
        mut read_btree_node: impl FnMut(RelativeAddress) -> Result<BTreeV1Node, FormatError>,
    ) -> Result<Option<Link>, FormatError> {
        let heap = match &self.heap {
            Some(heap) => heap,
            None => self.heap.insert(CachedLocalHeap::load(
                file,
                &self.sym_table_msg,
                self.widths,
                addresses,
            )?),
        };
        loop {
            if let Some(entry) = self.current_snod.next() {
                return heap
                    .decode_link(file, &entry, self.widths.offsets)
                    .map(Some);
            }
            if let Some(snod_address) = self.leaf_snods.next() {
                let (_, _, node) = read::read_symbol_table_node(
                    file,
                    self.widths,
                    addresses,
                    self.group_leaf_node_k,
                    snod_address,
                )?;
                self.current_snod = node.entries.into_iter();
                continue;
            }
            let Some(admitted) = self.visits.next()? else {
                return Ok(None);
            };
            let raw = read_btree_node(admitted.address())?;
            match admitted.parse_level(raw.node_level)? {
                V1NodeLevel::Internal(parent) => {
                    self.visits
                        .push_children(parent, raw.children.into_iter().map(Ok))?;
                }
                V1NodeLevel::Leaf => {
                    self.leaf_snods = raw.children.into_iter();
                }
            }
        }
    }
}

#[derive(Debug)]
struct CachedLocalHeap {
    heap: LocalHeap,
    bytes: Option<MetadataBytes<'static>>,
}

impl CachedLocalHeap {
    fn load(
        file: &(impl RangeReader + ?Sized),
        sym_table_msg: &SymbolTableMessage,
        widths: FormatWidths,
        addresses: AddressMap,
    ) -> Result<Self, FormatError> {
        let (_, heap) = read::read_local_heap(file, sym_table_msg, widths, addresses)?;
        let bytes = file.read_range(heap.data_segment_range())?.shared();
        Ok(Self { heap, bytes })
    }

    fn decode_link(
        &self,
        file: &(impl RangeReader + ?Sized),
        entry: &SymbolTableEntry,
        offset_width: OffsetWidth,
    ) -> Result<Link, FormatError> {
        let loaded;
        let region = match &self.bytes {
            Some(cached) => cached.region(),
            None => {
                loaded = file.read_range(self.heap.data_segment_range())?;
                loaded.region()
            }
        };
        let names = self.heap.data_segment(region)?;
        read::decode_link(names, entry, offset_width)
    }
}

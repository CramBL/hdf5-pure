//! Collects the storage a commit frees, with the [`FreeClass`] of each span.
//!
//! A commit frees an object's storage when it deletes the object's last hard link, a global heap
//! collection when the objects it deletes are the only ones that refer to the collection, and the
//! storage of a dense attribute set or a chunk index when it replaces one. The walk returns a span
//! only once it accounts for every allocation of the structure the span belongs to, and leaves a
//! structure it cannot account for in full allocated.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::{AddressRange, PhysicalAddress};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutInspection;
use hdf5_pure_format::__private::DataspaceFormatExt;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkMessageView;
use hdf5_pure_format::__private::LinkTargetView;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::ObjectTraversal;
use hdf5_pure_metadata::__private::TraversalBudget;
use hdf5_pure_metadata::__private::chunk_index;
use hdf5_pure_metadata::__private::fractal_heap_storage;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapAllocation;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorageError;
use hdf5_pure_metadata::__private::global_heap;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageClassEvidence;
use hdf5_pure_space::__private::PageType;

use super::GlobalHeapLiveness;
#[cfg(doc)]
use super::analysis::AnalysisPhase;
use super::analysis::CompleteTopology;
use super::copy::ObjModel;
use super::group;
use super::object_header::ObjectHeaderChunks;
use super::{MAX_LINK_GRAPH_NODES, OhRegion, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpacePageSize;
use crate::source::OriginalSource;
use crate::source::{Source, SourceReader};

#[cfg(test)]
#[cfg(feature = "std")]
pub(super) mod test_util;

/// The recognized object shape after collecting its supported storage.
///
/// Ownership completeness and retirement eligibility require separate evidence.
#[derive(Debug, Eq, PartialEq)]
pub(super) enum ObjectStorageKind {
    Dataset,
    Group,
}

pub(super) struct DyingObject {
    pub(super) spans: Vec<(FileRange, FreeClass)>,
    pub(super) child_hard_links: Vec<PhysicalAddress>,
}

struct ChunkedStorageParts {
    data: Vec<FileRange>,
    index: Vec<FileRange>,
    index_layout: ChunkIndexLayout,
}

/// Reachable header identities from a complete analysis of disjoint storage.
pub(super) struct ExclusiveChunkOwners {
    headers: BTreeSet<ObjectId>,
}

impl ExclusiveChunkOwners {
    /// Checks that `header` belongs to the analyzed reachable object graph.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if the header is absent.
    pub(super) fn require(&self, header: ObjectId) -> Result<(), Error> {
        if !self.headers.contains(&header) {
            return Err(Error::AppendUnsupported(
                "chunk storage has no reachable ownership proof",
            ));
        }
        Ok(())
    }
}

impl WriteEngine {
    /// Checks the storage extents before using a fresh PAGE boundary.
    ///
    /// # Errors
    ///
    /// Propagates the metadata, geometry, and overlap errors of [`Self::checked_ownership`].
    pub(super) fn check_space_ownership(&self) -> Result<(), Error> {
        self.checked_ownership(None).map(|_| ())
    }

    /// Analyzes complete storage ownership and retains reachable object-header identities.
    ///
    /// Collects global-heap references during the ownership traversal.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if analysis is incomplete. Propagates the metadata,
    /// geometry, and overlap errors of [`Self::checked_ownership`].
    pub(super) fn exclusive_chunk_owners(&self) -> Result<ExclusiveChunkOwners, Error> {
        let mut headers = BTreeSet::new();
        if !self.checked_ownership(Some(&mut headers))? {
            return Err(Error::AppendUnsupported(
                "chunk storage ownership analysis is incomplete",
            ));
        }
        Ok(ExclusiveChunkOwners { headers })
    }

    /// Checks the identified byte ownership of a committed file.
    ///
    /// The editor visits each reachable object once, including objects with several hard
    /// links or cycles. The identified storage includes the userblock, the superblock, its
    /// extension, persisted free-space managers, reusable free extents, and the global heap
    /// collections that reachable objects refer to. Unsupported storage or a traversal limit makes
    /// the analysis incomplete, as does a [`GlobalHeapLiveness`] analysis that is incomplete.
    ///
    /// When recording headers, collects global-heap references during the same object walk.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if supported reachable metadata, a variable-length element, or a
    /// global heap collection that a reachable object refers to cannot be parsed. Returns
    /// [`Error::MissingMessage`] if a dataset lacks its datatype or dataspace message. Returns
    /// [`Error::InvalidFractalHeapStorage`] if a heap has inconsistent allocation geometry.
    /// Returns [`Error::InvalidSpaceOwnershipExtent`] if identified extents overlap or exceed
    /// the logical end of file.
    fn checked_ownership(&self, headers: Option<&mut BTreeSet<ObjectId>>) -> Result<bool, Error> {
        let physical_size = self.image.len();
        let logical_size = self.context.superblock().eof_address().get();
        if logical_size > physical_size {
            return Err(FormatError::TruncatedFile {
                expected_eof: logical_size,
                actual_len: physical_size,
            }
            .into());
        }

        let mut live_raw_space = Vec::new();
        let mut live_metadata_space = Vec::new();
        let root = self
            .context
            .address_map()
            .to_physical(self.context.superblock().root_group_address())?;
        let root = ObjectId::new(root);
        let mut liveness = headers.as_ref().map(|_| GlobalHeapLiveness {
            referenced_collections: BTreeSet::new(),
            analysis_complete: true,
        });
        let mut analysis_complete = self.collect_owned_spans(
            root,
            &mut live_raw_space,
            &mut live_metadata_space,
            headers,
            liveness.as_mut(),
        )?;
        let GlobalHeapLiveness {
            referenced_collections,
            analysis_complete: collections_complete,
        } = match liveness {
            Some(liveness) => liveness,
            None => self.global_heap_liveness()?,
        };
        analysis_complete &= collections_complete;
        for collection in referenced_collections {
            live_raw_space.push(self.collection_span(collection)?);
        }
        let userblock_space = (self.context.signature().get() > 0)
            .then(|| FileRange::new(PhysicalAddress::new(0), self.context.signature().get()))
            .transpose()?;

        let superblock_len =
            write::Superblock::new(self.context.superblock())?.encoded_size() as u64;
        live_metadata_space.push(FileRange::new(self.context.signature(), superblock_len)?);

        if let Some(extension) = self.context.superblock().superblock_extension_address()
            && !extension.is_undefined(self.widths().offsets)
        {
            let extension = self.context.address_map().to_physical(extension)?;
            let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
                &SourceReader::new(&self.image()),
                AccessMode::ReadWrite,
                extension.get(),
                self.widths(),
                self.context.address_map().effective_base(),
            )?;
            live_metadata_space.extend(self.oh_chunk_spans(extension)?);
            analysis_complete &= header.messages.iter().all(|message| {
                !message.flags.is_shared()
                    && matches!(
                        message.msg_type,
                        MessageType::NIL
                            | MessageType::OBJECT_HEADER_CONTINUATION
                            | MessageType::FILE_SPACE_INFO
                            | MessageType::B_TREE_K_VALUES
                    )
            });
        }

        let mut free_space_manager_space = Vec::new();
        if let Some((_, info)) = Self::extension_fsinfo(&self.image(), &self.context)? {
            if info.persist() {
                let (_, blocks) = crate::free_space_manager::read_persisted_sections(
                    self.opened_source().physical_view(),
                    info.manager_addrs(),
                )?;
                free_space_manager_space.extend(blocks);
            }
        }

        let mut reusable_free_space = self
            .reusable_ranges()
            .map(|range| {
                let range = range?;
                FileRange::new(range.start(), range.length())
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        if self.aggregation.is_some() && !self.space.is_enabled() {
            reusable_free_space.sort_unstable();
        }
        let mut claimed = userblock_space
            .iter()
            .chain(&live_raw_space)
            .chain(&live_metadata_space)
            .chain(&free_space_manager_space)
            .chain(&reusable_free_space)
            .copied()
            .collect::<Vec<_>>();
        claimed.sort_unstable_by_key(|range| range.start());
        let mut previous_end = PhysicalAddress::new(0);
        for range in &claimed {
            if range.start() < previous_end || range.end() > PhysicalAddress::new(logical_size) {
                return Err(Error::InvalidSpaceOwnershipExtent {
                    address: range.start().get(),
                    length: range.length(),
                    previous_end: previous_end.get(),
                    logical_size,
                });
            }
            previous_end = range.end();
        }
        Ok(analysis_complete)
    }

    /// Returns the complete physical range of the global heap collection at `address`.
    ///
    /// The walk parses every object header of the collection, so a collection that is malformed
    /// past its header is an error.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`global_heap::walk_collection`].
    pub(super) fn collection_span(&self, address: u64) -> Result<FileRange, FormatError> {
        global_heap::walk_collection(
            &SourceReader::new(self.image()),
            self.widths().lengths,
            PhysicalAddress::new(address),
            |_| {},
        )
    }

    /// Returns the complete physical ranges of an object's header chunks.
    ///
    /// The spans include the prefix, continuation signatures, and trailing checksums. The caller
    /// uses them to reclaim storage only after the complete traversal succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the header cannot be traversed. Propagates
    /// parsing and source-read errors from [`super::object_header::read_oh_chunks`].
    pub(super) fn oh_chunk_spans(&self, addr: PhysicalAddress) -> Result<Vec<FileRange>, Error> {
        Ok(super::object_header::read_oh_chunks(
            &self.image(),
            addr,
            self.context.address_map(),
            self.context.widths(),
        )?
        .into_iter()
        .map(|chunk| chunk.span)
        .collect())
    }

    /// Returns the storage of the dense attribute set that the Attribute Info message in `region`
    /// names: its version 2 B-tree indexes, and its fractal heap where the heap's ownership is
    /// proven.
    ///
    /// The set is checked against the object header chunks in `header_spans`, as
    /// [`dense_storage_spans`](Self::dense_storage_spans) describes. An object without dense
    /// attributes has an empty set. A replacement header cannot overlap the returned spans: the
    /// commit gathers them in `to_free`, places every replacement, and only then adds `to_free` to
    /// the session's free space.
    ///
    /// Returns `None`, and leaves the whole set allocated, if `region` cannot be read, holds more
    /// than one Attribute Info message, or the indexes cannot be accounted for.
    pub(super) fn dense_attribute_storage_spans(
        &self,
        region: &OhRegion,
        header_spans: &[FileRange],
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let mut attr_info = None;
        let mut p = 0;
        while let Some((msg_type, body, body_end)) = region.next_message(p).ok()? {
            if msg_type == MessageType::ATTRIBUTE_INFO {
                if attr_info.is_some() {
                    return None;
                }
                attr_info = Some(
                    AttributeInfoMessage::decode_prefix(
                        &region[body..body_end],
                        self.widths().offsets,
                    )
                    .ok()?
                    .into_value(),
                );
            }
            p = body_end;
        }
        let Some(attr_info) = attr_info else {
            return Some(Vec::new());
        };
        let Some(heap_address) = attr_info.fractal_heap_address() else {
            return Some(Vec::new());
        };

        let opened = self.opened_source();
        let stored = opened.physical_view().stored();
        let index = hdf5_pure_metadata::__private::attribute::collect_dense_attribute_index_storage_extents(
            &stored,
            &attr_info,
            self.widths(),
        )
        .ok()?;
        self.dense_storage_spans(header_spans, heap_address, &index)
    }

    /// Returns the storage of the dense link set that `link_info` names: its type 5 name index, its
    /// optional type 6 creation-order index, and its fractal heap where the heap's ownership is
    /// proven.
    ///
    /// The set is checked against the group's header chunks in `header_spans` and its dense
    /// attribute storage in `attribute_storage`, as
    /// [`dense_storage_spans`](Self::dense_storage_spans) describes. A group with compact link
    /// storage has an empty set.
    ///
    /// Returns `None`, and leaves the whole set allocated, if the indexes cannot be accounted for.
    pub(super) fn dense_group_storage_spans(
        &self,
        header_spans: &[FileRange],
        attribute_storage: Option<&[(FileRange, FreeClass)]>,
        link_info: &LinkInfoMessage,
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let Some(heap_address) = link_info.fractal_heap_address() else {
            return Some(Vec::new());
        };
        let index =
            hdf5_pure_metadata::__private::group::v2::collect_dense_group_index_storage_extents(
                &self.opened_source().physical_view().stored(),
                link_info,
                self.widths(),
            )
            .ok()?;
        let owned: Vec<FileRange> = header_spans
            .iter()
            .copied()
            .chain(
                attribute_storage
                    .into_iter()
                    .flatten()
                    .map(|&(range, _)| range),
            )
            .collect();
        self.dense_storage_spans(&owned, heap_address, &index)
    }

    pub(super) fn symbol_table_storage_spans(
        &self,
        header_spans: &[FileRange],
        attribute_storage: Option<&[(FileRange, FreeClass)]>,
        storage_ranges: &[FileRange],
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        if storage_ranges.is_empty() {
            return Some(Vec::new());
        }
        let eof = self.image.len();
        let mut proven: Vec<FileRange> = header_spans
            .iter()
            .copied()
            .chain(
                attribute_storage
                    .into_iter()
                    .flatten()
                    .map(|&(range, _)| range),
            )
            .chain(storage_ranges.iter().copied())
            .collect();
        if !super::spans_disjoint_in_bounds(&mut proven, eof) {
            return None;
        }
        self.object_header_free_spans(storage_ranges).ok()
    }

    /// Returns the `index` blocks of a dense set as metadata, followed by the allocations of the
    /// fractal heap at `heap_address` where the heap's ownership is proven.
    ///
    /// The heap joins the set only if every allocation of it lies in the file and overlaps neither
    /// `owned` nor the index, and is left allocated otherwise.
    ///
    /// Returns `None` if an index block lies outside the file or overlaps another index block or a
    /// span in `owned`.
    fn dense_storage_spans(
        &self,
        owned: &[FileRange],
        heap_address: RelativeAddress,
        index: &[NonEmptyRange<RelativeAddress>],
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let base = self.context.address_map();
        let eof = self.image.len();
        let index_spans = index
            .iter()
            .map(|extent| {
                FileRange::new(
                    base.to_physical(extent.start()).ok()?,
                    extent.length().get(),
                )
                .ok()
            })
            .collect::<Option<Vec<_>>>()?;
        let mut proven = owned.to_vec();
        proven.extend(index_spans.iter().copied());
        if !super::spans_disjoint_in_bounds(&mut proven, eof) {
            return None;
        }

        let mut storage: Vec<(FileRange, FreeClass)> = meta_spans(index_spans).collect();
        if let Some(heap_spans) = self.fractal_heap_spans(heap_address) {
            proven.extend(heap_spans.iter().map(|&(range, _)| range));
            if super::spans_disjoint_in_bounds(&mut proven, eof) {
                storage.extend(heap_spans);
            }
        }
        Some(storage)
    }

    /// Returns every allocation of the fractal heap at `heap_address` as an absolute span, with
    /// the free class [`fractal_heap_free_spans`] gives it.
    ///
    /// Returns `None` if
    /// [`collect_fractal_heap_storage_from_source`](
    ///     fractal_heap_storage::collect_fractal_heap_storage_from_source
    /// )
    /// cannot prove the heap's ownership, as for a managed block with an active filter this crate
    /// does not decode, inconsistent huge-object accounting, or invalid manager metadata.
    fn fractal_heap_spans(
        &self,
        heap_address: RelativeAddress,
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let base = self.context.address_map();
        let storage = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &self.opened_source().physical_view().stored(),
            heap_address,
            self.widths(),
        )
        .ok()?;
        let allocations: Vec<_> = storage
            .allocations()
            .iter()
            .map(|&(extent, kind)| (extent.start(), ByteLength::new(extent.length().get()), kind))
            .collect();
        fractal_heap_free_spans(self.space.page_size(), &allocations)
            .into_iter()
            .map(|(addr, len, class)| {
                Some((
                    FileRange::new(base.to_physical(addr).ok()?, len.get()).ok()?,
                    class,
                ))
            })
            .collect()
    }

    /// Discovers the current root's hard-link topology for incoming-link checks.
    ///
    /// Enumerates group links through [`group_v2::resolve_group_entries`]. Returns
    /// `None` if complete discovery fails. The caller supplies the topology to
    /// [`Self::collect_free_spans`] to require one incoming hard link before reclamation.
    pub(super) fn count_incoming_hard_links(&self) -> Option<CompleteTopology<'_>> {
        CompleteTopology::discover(self).ok()
    }

    /// Appends supported storage selected by the single-incoming-link deletion policy.
    ///
    /// Requires a count of one in `incoming` before collecting an object's storage. For a
    /// recognized group, visits children in topology order, stopping at [`MAX_LINK_WALK_DEPTH`].
    /// Counts describe the root-reachable topology, and the caller establishes deletion and
    /// publication conditions.
    ///
    /// Uses [`Self::collect_object_storage`] for each eligible object's physical allocations and
    /// free classes. The caller screens shared global heap collections separately through
    /// [`AnalysisPhase::unreferenced_collection_spans`].
    pub(super) fn collect_free_spans(
        &self,
        addr: ObjectId,
        depth: u32,
        incoming: &CompleteTopology<'_>,
        out: &mut Vec<(FileRange, FreeClass)>,
    ) {
        // `addr` and the topology keys retain object identities throughout the walk.
        // `collect_object_storage` resolves stored contiguous-data addresses before bounds
        // checks and records physical allocation ranges.
        if depth >= MAX_LINK_WALK_DEPTH {
            return;
        }
        // Reclaim only when this delete removes the object's last hard link. A
        // count other than 1 (it has surviving links, or the graph walk could
        // not account for it) means the object and a group's whole subtree stay live and must
        // not be freed.
        if incoming.incoming(addr) != Some(1) {
            return;
        }
        if self.collect_object_storage(addr, out) == Some(ObjectStorageKind::Group) {
            for child in incoming.children(addr) {
                self.collect_free_spans(child, depth + 1, incoming, out);
            }
        }
    }

    pub(super) fn collect_dying_object_storage(
        &self,
        chunks: &ObjectHeaderChunks,
        region: &OhRegion,
    ) -> Result<DyingObject, Error> {
        let widths = self.context.widths();
        let base = self.context.address_map();
        let mut symbol_table_range = None;
        let mut repeated_symbol_table = false;
        let mut has_group_links = false;
        let mut repeated_link_info = false;
        let mut link_info_range = None;
        let mut compact_children = Vec::new();
        let mut has_external_storage = false;
        let mut layout_msg = None;
        let mut dataspace_msg = None;
        let mut pos = 0;

        while let Some(record) = region.next_record(pos)? {
            match record.msg_type() {
                MessageType::SYMBOL_TABLE => {
                    if !record.flags().difference(MessageFlags::CONSTANT).is_empty() {
                        return Err(Error::EditUnsupported(
                            "a group's link metadata has object-header flags this editor cannot \
                             reproduce",
                        ));
                    }
                    if symbol_table_range.replace(record.body_range()).is_some() {
                        repeated_symbol_table = true;
                    }
                }
                MessageType::LINK_INFO => {
                    has_group_links = true;
                    if link_info_range.replace(record.body_range()).is_some() {
                        repeated_link_info = true;
                    }
                }
                MessageType::LINK => {
                    has_group_links = true;
                    if let Some((_, target)) =
                        LinkMessage::discover_hard_link(record.body(), widths.offsets)?
                    {
                        if target.is_undefined(widths.offsets) {
                            return Err(FormatError::DefinedAddressIsUndefined {
                                address: target.get(),
                                offset_size: widths.offsets.get(),
                            }
                            .into());
                        }
                        compact_children.push(base.to_physical(target)?);
                    }
                }
                MessageType::EXTERNAL_DATA_FILES => has_external_storage = true,
                MessageType::DATA_LAYOUT => layout_msg = Some(record.body_range()),
                MessageType::DATASPACE if !record.flags().is_shared() => {
                    dataspace_msg = Some(record.body_range());
                }
                _ => {}
            }
            pos = record.range().end;
        }

        let header_spans = chunks.spans();
        if let Some(sym_range) = symbol_table_range {
            if has_group_links {
                return Err(Error::EditUnsupported(
                    "a group mixes symbol-table storage with modern link storage",
                ));
            }
            if repeated_symbol_table {
                return Err(Error::EditUnsupported(
                    "a group has repeated symbol-table messages",
                ));
            }
            let sym_table = group::decode_symbol_table_body(
                region.is_v1(),
                &region[sym_range],
                widths.offsets,
            )?;
            let k = group_v1::group_leaf_node_k(self.context.superblock());
            let opened = self.opened_source();
            let physical = opened.physical_view();
            let (entries, storage_ranges) = match physical.resident() {
                Some(bytes) => group_v1::resolve_v1_group_entries_with_storage_from_bytes(
                    bytes, &sym_table, widths, k,
                ),
                None => group_v1::resolve_v1_group_entries_with_storage(physical, &sym_table, k),
            }?;
            let mut child_hard_links = Vec::with_capacity(entries.len());
            for entry in entries {
                if entry.object_header_address.is_undefined(widths.offsets) {
                    return Err(FormatError::DefinedAddressIsUndefined {
                        address: entry.object_header_address.get(),
                        offset_size: widths.offsets.get(),
                    }
                    .into());
                }
                child_hard_links.push(base.to_physical(entry.object_header_address)?);
            }

            let mut spans = self.object_header_free_spans(&header_spans)?;
            let attr_spans = self.dense_attribute_storage_spans(region, &header_spans);
            if let Some(attrs) = &attr_spans {
                spans.extend(attrs.iter().copied());
            }
            if let Some(sym_spans) = self.symbol_table_storage_spans(
                &header_spans,
                attr_spans.as_deref(),
                &storage_ranges,
            ) {
                spans.extend(sym_spans);
            }
            return Ok(DyingObject {
                spans,
                child_hard_links,
            });
        }

        if has_group_links {
            if repeated_link_info {
                return Err(Error::EditUnsupported(
                    "a group has repeated link-info messages",
                ));
            }
            let link_info = link_info_range
                .map(|range| {
                    LinkInfoMessage::decode_prefix(&region[range], widths.offsets)
                        .map(hdf5_pure_format::__private::Parsed::into_value)
                })
                .transpose()?;
            let child_hard_links = if let Some(info) = &link_info
                && let Some(heap_addr) = info.fractal_heap_address()
            {
                if !compact_children.is_empty() {
                    return Err(Error::EditUnsupported(
                        "a group mixes compact and dense links",
                    ));
                }
                let entries = group_v2::resolve_dense_entries_from_source(
                    &self.opened_source().physical_view().stored(),
                    AccessMode::ReadWrite,
                    info,
                    heap_addr,
                    widths,
                    group_v2::GroupEntryProjection::Discovery,
                )?;
                let mut children = Vec::with_capacity(entries.len());
                for entry in entries {
                    if entry.object_header_address.is_undefined(widths.offsets) {
                        return Err(FormatError::DefinedAddressIsUndefined {
                            address: entry.object_header_address.get(),
                            offset_size: widths.offsets.get(),
                        }
                        .into());
                    }
                    children.push(base.to_physical(entry.object_header_address)?);
                }
                children
            } else {
                compact_children
            };

            let mut spans = self.object_header_free_spans(&header_spans)?;
            let attr_spans = self.dense_attribute_storage_spans(region, &header_spans);
            if let Some(attrs) = &attr_spans {
                spans.extend(attrs.iter().copied());
            }
            if let Some(info) = &link_info
                && let Some(link_spans) =
                    self.dense_group_storage_spans(&header_spans, attr_spans.as_deref(), info)
            {
                spans.extend(link_spans);
            }
            return Ok(DyingObject {
                spans,
                child_hard_links,
            });
        }

        if has_external_storage {
            return Ok(DyingObject {
                spans: Vec::new(),
                child_hard_links: Vec::new(),
            });
        }

        let Some(layout_range) = layout_msg else {
            return Ok(DyingObject {
                spans: Vec::new(),
                child_hard_links: Vec::new(),
            });
        };
        let attr_spans = self.dense_attribute_storage_spans(region, &header_spans);

        let Ok(parsed_layout) = DataLayout::decode_prefix(&region[layout_range], widths) else {
            return Ok(DyingObject {
                spans: Vec::new(),
                child_hard_links: Vec::new(),
            });
        };
        let spans = match parsed_layout.into_value().into_layout() {
            DataLayout::Compact { .. } => {
                let mut spans = self.object_header_free_spans(&header_spans)?;
                if let Some(attrs) = attr_spans {
                    spans.extend(attrs);
                }
                spans
            }
            DataLayout::Contiguous { address, size } => {
                let mut spans = self.object_header_free_spans(&header_spans)?;
                if let Some(attrs) = attr_spans {
                    spans.extend(attrs);
                }
                if let Some(address) = address
                    && size > 0
                    && let Ok(range) = base
                        .to_physical(address)
                        .and_then(|physical| FileRange::new(physical, size))
                    && range.end() <= PhysicalAddress::new(self.image.len())
                    && !header_spans.iter().any(|span| span.overlaps(range))
                {
                    spans.push((range, FreeClass::Page(PageType::Raw)));
                }
                spans
            }
            layout @ DataLayout::Chunked { .. } => {
                let Some(dataspace_range) = dataspace_msg else {
                    return Ok(DyingObject {
                        spans: Vec::new(),
                        child_hard_links: Vec::new(),
                    });
                };
                let Ok(dataspace) =
                    Dataspace::from_record(&region[dataspace_range], widths.lengths)
                else {
                    return Ok(DyingObject {
                        spans: Vec::new(),
                        child_hard_links: Vec::new(),
                    });
                };
                let Some(storage) = self
                    .chunked_storage_spans_for_layout(&layout, &dataspace)
                    .filter(|spans| {
                        spans.iter().all(|(range, _)| {
                            !header_spans.iter().any(|span| span.overlaps(*range))
                        })
                    })
                else {
                    return Ok(DyingObject {
                        spans: Vec::new(),
                        child_hard_links: Vec::new(),
                    });
                };
                let mut spans = self.object_header_free_spans(&header_spans)?;
                if let Some(attrs) = attr_spans {
                    spans.extend(attrs);
                }
                spans.extend(storage);
                spans
            }
            DataLayout::Virtual => Vec::new(),
        };
        Ok(DyingObject {
            spans,
            child_hard_links: Vec::new(),
        })
    }

    /// Appends supported complete physical allocations owned by one object.
    ///
    /// Retains allocation boundaries and free classes in the caller's batch. Collects the
    /// object's own header, dataset storage, and independently proven dense metadata allocations.
    /// Group children and referenced global heap collections are handled separately by the caller.
    /// Incoming-link counts, reference completeness, and publication conditions require separate
    /// proofs before retirement.
    ///
    /// Returns the recognized [`ObjectStorageKind`], which may accompany partial storage. For
    /// example, dense indexes can be collected while heap ownership remains unproven. Returns
    /// `None` without appending if the object is unsupported, its header allocations cannot be
    /// read, or its chunk storage cannot be fully enumerated.
    pub(super) fn collect_object_storage(
        &self,
        object: ObjectId,
        out: &mut Vec<(FileRange, FreeClass)>,
    ) -> Option<ObjectStorageKind> {
        let addr = object.header_address();
        let base = self.context.address_map();
        let file_len = self.image().len();
        // The header's own chunks. If they cannot be mapped, account for nothing.
        let spans = self.oh_chunk_spans(addr).ok()?;
        let region = Self::gather_oh_messages(
            &self.image(),
            addr,
            self.context.address_map(),
            self.context.widths(),
        )
        .ok();
        let attribute_storage = region
            .as_ref()
            .and_then(|region| self.dense_attribute_storage_spans(region, &spans));
        if let Some(link_info) = region
            .as_ref()
            .and_then(|region| self.dense_group_info(region))
        {
            let link_storage =
                self.dense_group_storage_spans(&spans, attribute_storage.as_deref(), &link_info);
            self.append_object_metadata_spans(out, &spans, attribute_storage.as_deref());
            out.extend(link_storage.into_iter().flatten());
            return Some(ObjectStorageKind::Group);
        }
        match Self::read_object(
            &self.opened_source(),
            AccessMode::ReadWrite,
            object,
            self.context.widths(),
        ) {
            Ok(ObjModel::DatasetVerbatim { .. }) => {
                self.append_object_metadata_spans(out, &spans, attribute_storage.as_deref());
                Some(ObjectStorageKind::Dataset)
            }
            Ok(ObjModel::DatasetContiguous {
                data_addr,
                data_size,
                ..
            }) => {
                self.append_object_metadata_spans(out, &spans, attribute_storage.as_deref());
                // A defined, in-bounds contiguous data block is owned outright.
                // An empty dataset stores the undefined address and owns none. Its
                // absolute file offset is what this bounds-checks and records.
                if !data_addr.is_undefined(self.widths().offsets) && data_size > 0 {
                    if let Ok(range) = base
                        .to_physical(data_addr)
                        .and_then(|address| FileRange::new(address, data_size))
                    {
                        if range.end() <= PhysicalAddress::new(file_len) {
                            out.push((range, FreeClass::Page(PageType::Raw)));
                        }
                    }
                }
                Some(ObjectStorageKind::Dataset)
            }
            Ok(ObjModel::Group { .. }) => {
                self.append_object_metadata_spans(out, &spans, attribute_storage.as_deref());
                Some(ObjectStorageKind::Group)
            }
            // A chunked dataset: reclaim its chunk index and chunk data blocks
            // alongside its header. `chunked_storage_spans` returns `None` for
            // anything it cannot account for exhaustively (an index type with no
            // walker, an undefined index address, or spans that fail the
            // bounds/overlap check), leaving the whole dataset as dead bytes and not freeing a
            // region that might still be in use.
            Ok(ObjModel::DatasetChunked { .. }) => {
                let storage = self.chunked_storage_spans(object)?;
                self.append_object_metadata_spans(out, &spans, attribute_storage.as_deref());
                // Already page-typed: chunk data is raw, and the index class follows its
                // format allocation type or proven physical placement.
                out.extend(storage);
                Some(ObjectStorageKind::Dataset)
            }
            // A truly unsupported object (one `read_object` cannot model): leave
            // its bytes in place because its extent is unknown.
            //
            // An externally stored dataset lands here as of #336, where before it
            // was modelled as the contiguous dataset it structurally is and had
            // its header chunks reclaimed. Deleting one therefore leaves those
            // chunks behind: measured on the fixture in
            // `crates/crosscheck/tests/main/external_storage.rs`, a commit that deletes it
            // reports 147 B reusable where it reported 431 B. That is a leak and
            // not a hazard. `oh_chunk_spans` never covered the local heap the
            // External Data Files message names either, so neither the old
            // behaviour nor this one accounted for the whole object. This leak is
            // the price of stating the rejection once, in the one function both the
            // copy planner and this walk read objects through.
            Err(_) => None,
        }
    }

    /// Appends classified header chunks and independently enumerated attribute storage to `out`.
    ///
    /// Skips the headers if any chunk address lies below the effective base. Attribute spans
    /// retain their supplied free classes.
    fn append_object_metadata_spans(
        &self,
        out: &mut Vec<(FileRange, FreeClass)>,
        header_spans: &[FileRange],
        attribute_storage: Option<&[(FileRange, FreeClass)]>,
    ) {
        if let Ok(headers) = self.object_header_free_spans(header_spans) {
            out.extend(headers);
        }
        out.extend(attribute_storage.into_iter().flatten().copied());
    }

    /// Returns independently classified object-header chunks at their physical offsets.
    ///
    /// The caller passes complete chunks from [`Self::oh_chunk_spans`]. Classification uses
    /// stored addresses, while the returned spans retain their original physical offsets for
    /// the reclamation walk.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if a chunk starts below the effective base.
    pub(super) fn object_header_free_spans(
        &self,
        spans: &[FileRange],
    ) -> Result<Vec<(FileRange, FreeClass)>, FormatError> {
        spans
            .iter()
            .map(|&range| {
                let stored = self.context.address_map().to_stored(range.start())?;
                Ok((
                    range,
                    self.space
                        .object_header_free_class(stored, ByteLength::new(range.length())),
                ))
            })
            .collect()
    }

    /// Returns a dense group's Link Info message from `region`.
    ///
    /// Returns `None` for malformed message records, absent or repeated Link Info messages, or
    /// an undefined fractal-heap address.
    fn dense_group_info(&self, region: &OhRegion) -> Option<LinkInfoMessage> {
        let mut link_info = None;
        let mut p = 0;
        while let Some((msg_type, body, body_end)) = region.next_message(p).ok()? {
            if msg_type == MessageType::LINK_INFO {
                if link_info.is_some() {
                    return None;
                }
                link_info = Some(
                    LinkInfoMessage::decode_prefix(&region[body..body_end], self.widths().offsets)
                        .ok()?
                        .into_value(),
                );
            }
            p = body_end;
        }
        let link_info = link_info?;
        link_info.fractal_heap_address()?;
        Some(link_info)
    }

    /// Returns every on-disk block a *chunked* dataset at `addr` owns: its
    /// chunk index structure (B-tree v1 nodes, or fixed- / extensible-array
    /// header, index, super, and data blocks) plus every allocated chunk data
    /// block.
    ///
    /// The object-header chunks are freed by the caller
    /// ([`collect_free_spans`](Self::collect_free_spans)). This returns only the
    /// storage the data-layout message points at.
    ///
    /// Returns `None` and contributes nothing, leaving the object as dead bytes whenever the
    /// dataset cannot be enumerated *exhaustively* and safely: a
    /// header that does not parse or is not a chunked dataset, an undefined index address (an
    /// empty, never-written dataset), or any resulting span that
    /// falls outside the file image or overlaps another. This upholds the
    /// editor's invariant that reclaimed space is never a region still in use:
    /// under-reclaiming only wastes space, while over-reclaiming would corrupt.
    ///
    /// Chunk data addresses and sizes come from the same index walkers the
    /// reader uses, so they match the bytes the writer laid down exactly. The
    /// per-layout enumeration lives in
    /// [`chunk_index::collect_chunked_storage_spans`].
    /// This method only locates the layout and dataspace messages and validates
    /// the result. The global heap collections that the chunks refer to are
    /// excluded, as in [`collect_free_spans`](Self::collect_free_spans).
    pub(super) fn chunked_storage_spans(
        &self,
        addr: ObjectId,
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let region = Self::gather_oh_messages(
            &self.image(),
            addr.header_address(),
            self.context.address_map(),
            self.context.widths(),
        )
        .ok()?;
        let mut layout_msg: Option<(usize, usize)> = None;
        let mut dataspace_msg: Option<(usize, usize)> = None;
        let mut p = 0;
        loop {
            match region.next_message(p) {
                Ok(Some((msg_type, body, body_end))) => {
                    match msg_type {
                        MessageType::DATA_LAYOUT => layout_msg = Some((body, body_end)),
                        MessageType::DATASPACE => dataspace_msg = Some((body, body_end)),
                        _ => {}
                    }
                    p = body_end;
                }
                Ok(None) => break,
                Err(_) => return None,
            }
        }
        let (lb, le) = layout_msg?;
        let (db, de) = dataspace_msg?;
        let layout = DataLayout::decode_prefix(&region[lb..le], self.widths())
            .ok()?
            .into_value()
            .into_layout();
        let dataspace = Dataspace::from_record(&region[db..de], self.widths().lengths).ok()?;
        self.chunked_storage_spans_for_layout(&layout, &dataspace)
    }

    /// Returns the chunk data and chunk index spans for `layout` and `dataspace`, or `None` when
    /// the storage cannot be enumerated safely.
    pub(super) fn chunked_storage_spans_for_layout(
        &self,
        layout: &DataLayout,
        dataspace: &Dataspace,
    ) -> Option<Vec<(FileRange, FreeClass)>> {
        let split = self.chunked_storage_parts_for_layout(layout, dataspace)?;
        let mut spans: Vec<_> = split
            .data
            .iter()
            .map(|&range| (range, FreeClass::Page(PageType::Raw)))
            .collect();
        self.collect_chunk_index_free_spans(
            &split.data,
            split.index,
            chunk_index_free_class(split.index_layout, false),
            &mut spans,
        );
        Some(spans)
    }

    /// Appends complete index allocations and their free classes in physical address order.
    ///
    /// The caller supplies nonempty, disjoint allocations from the same source content phase and
    /// establishes their ownership separately. Each original range is appended intact. Supplied
    /// PAGE classes are preserved. Without PAGE, an unclassified allocation is tagged raw.
    ///
    /// For unclassified PAGE allocations with checked stored coordinates, the current admitted
    /// snapshot is queried once per original allocation. A known class is used unless raw adjacency
    /// contradicts metadata evidence. Conflicting evidence remains [`FreeClass::Dead`]. The snapshot
    /// is borrowed during this call, and source consistency is the caller's responsibility.
    ///
    /// Independent raw inference requires
    /// [`whole_index_is_eligible_for_raw`](Self::whole_index_is_eligible_for_raw).
    /// Each complete allocation must be smaller than a page and wholly contained in it. Adjacent
    /// allocations share a run witness when they occupy the same page and have matching snapshot
    /// evidence. The joining chunk data endpoint must lie inside that page. Other unknown
    /// allocations remain [`FreeClass::Dead`], with whole free pages available to the existing
    /// promotion policy.
    ///
    /// Before indexing chunk endpoints for raw inference, checks for a small contained allocation,
    /// whole index eligibility, and a permissible chunk data endpoint. Single-run lookup borrows
    /// the summaries, and multiple eligible runs share one index.
    pub(super) fn collect_chunk_index_free_spans(
        &self,
        data: &[FileRange],
        mut index: Vec<FileRange>,
        known_class: FreeClass,
        classified: &mut Vec<(FileRange, FreeClass)>,
    ) {
        if !index
            .windows(2)
            .all(|pair| pair[0].start() <= pair[1].start())
        {
            index.sort_unstable_by_key(|range| range.start());
        }
        let Some(page_size) = self
            .space
            .page_size()
            .filter(|_| known_class == FreeClass::Dead)
        else {
            let class = match known_class {
                FreeClass::Dead => FreeClass::Page(PageType::Raw),
                class => class,
            };
            classified.extend(index.into_iter().map(|range| (range, class)));
            return;
        };
        let addresses = self.context.address_map();
        let permits = |boundary| {
            addresses
                .to_stored(boundary)
                .is_ok_and(|stored| !stored.get().is_multiple_of(page_size.get()))
        };
        let borrowed = ChunkDataBoundaries::new(data, false);
        let raw_eligible = index
            .iter()
            .any(|&range| PageAllocation::new(addresses, page_size, range).is_some())
            && self.whole_index_is_eligible_for_raw(&borrowed, &index)
            && data.iter().any(|range| {
                range.length() > 0 && (permits(range.start()) || permits(range.end()))
            });
        let multiple = raw_eligible
            && index.windows(2).any(|pair| {
                pair[0].end() != pair[1].start()
                    || PageAllocation::new(addresses, page_size, pair[0])
                        .map(|allocation| allocation.page)
                        != PageAllocation::new(addresses, page_size, pair[1])
                            .map(|allocation| allocation.page)
            });
        let data = if multiple {
            ChunkDataBoundaries::new(data, true)
        } else {
            borrowed
        };
        let snapshot = self.space.admitted_snapshot();
        let mut allocations = index
            .iter()
            .enumerate()
            .map(|(position, &range)| {
                let class = addresses
                    .to_stored(range.start())
                    .ok()
                    .and_then(|start| Extent::new(start, ByteLength::new(range.length())))
                    .map_or(PageClassEvidence::Unknown, |extent| {
                        snapshot.partial_page_class(extent)
                    });
                (
                    position,
                    PageAllocation::new(addresses, page_size, range),
                    class,
                )
            })
            .peekable();
        while let Some((start, first, evidence)) = allocations.next() {
            let mut end = start + 1;
            while raw_eligible
                && evidence != PageClassEvidence::Conflict
                && allocations.peek().is_some_and(|&(_, next, next_evidence)| {
                    evidence == next_evidence
                        && first.is_some_and(|first| {
                            next.is_some_and(|PageAllocation { range, page }| {
                                first.page == page && index[end - 1].end() == range.start()
                            })
                        })
                })
            {
                allocations.next();
                end += 1;
            }
            let run = &index[start..end];
            let raw = raw_eligible && first.is_some() && data.abuts_index(run, permits);
            let class = match (evidence, raw) {
                (PageClassEvidence::Conflict, _)
                | (PageClassEvidence::Known(PageType::Meta), true)
                | (PageClassEvidence::Unknown, false) => FreeClass::Dead,
                (PageClassEvidence::Known(class), false) => FreeClass::Page(class),
                (PageClassEvidence::Known(PageType::Raw) | PageClassEvidence::Unknown, true) => {
                    FreeClass::Page(PageType::Raw)
                }
            };
            classified.extend(run.iter().map(|&range| (range, class)));
        }
    }

    fn chunked_storage_parts_for_layout(
        &self,
        layout: &DataLayout,
        dataspace: &Dataspace,
    ) -> Option<ChunkedStorageParts> {
        let DataLayout::Chunked {
            index: index_layout,
            ..
        } = *layout
        else {
            return None;
        };

        // Delegate the per-index-type enumeration to the chunked reader (the
        // single owner of chunk-storage layout knowledge), then validate: every
        // span must lie inside the current file image and be pairwise disjoint,
        // or the free list would later hand out live bytes (and a debug build
        // would panic on the double-free). On any error or violation, leave the
        // whole dataset unreclaimed because freeing a region still in use is unsafe.
        //
        // Enumerate stored-coordinate ranges through a view framed at the effective base.
        // Resolve each range for physical ownership checks before converting it to an allocator
        // extent during reclamation.
        let base = self.context.address_map();
        let split = hdf5_pure_metadata::__private::chunk_index::collect_chunked_storage_spans(
            &self.opened_source().physical_view().stored(),
            layout,
            dataspace,
            self.widths(),
        )
        .ok()?;
        // Chunk data is raw under every writer, so its spans are raw outright. A version 2
        // B-tree is metadata by the format's allocation taxonomy. Other index structures are
        // classified through admitted typed fragments or proven adjacency to chunk data. An index
        // with an unproven PAGE type is recorded as dead.
        let physical = |range: AddressRange<RelativeAddress>| base.to_physical_range(range).ok();
        let data = split
            .data
            .into_iter()
            .map(physical)
            .collect::<Option<Vec<_>>>()?;
        let index = split
            .index
            .into_iter()
            .map(physical)
            .collect::<Option<Vec<_>>>()?;
        let mut plain: Vec<_> = data.iter().chain(&index).copied().collect();
        if !physical_ranges_disjoint_in_bounds(&mut plain, self.image.len()) {
            return None;
        }
        Some(ChunkedStorageParts {
            data,
            index,
            index_layout,
        })
    }

    /// Returns whether the whole index passes the shared eligibility checks for raw pages.
    ///
    /// On PAGE files, a nonempty index must have a nonempty chunk data allocation touching either
    /// edge of its enclosing range. Every index allocation must resolve to stored coordinates
    /// outside page zero, where the superblock occupies a metadata page. Adjacency at a page
    /// boundary satisfies the endpoint check.
    ///
    /// [`collect_chunk_index_free_spans`](Self::collect_chunk_index_free_spans) requires this
    /// eligibility result and an independent witness for each contiguous run. Known class evidence
    /// is applied separately.
    ///
    /// An empty index passes this screen. A non-PAGE file has no restriction on page classes.
    pub(super) fn whole_index_is_eligible_for_raw(
        &self,
        data: &ChunkDataBoundaries<'_>,
        index: &[FileRange],
    ) -> bool {
        match self.space.page_size() {
            None => true,
            Some(page_size) => {
                let bounds = index
                    .iter()
                    .map(|range| range.start())
                    .min()
                    .zip(index.iter().map(|range| range.end()).max());
                index.iter().all(|range| {
                    self.context
                        .address_map()
                        .to_stored(range.start())
                        .is_ok_and(|stored| {
                            !touches_page_zero(
                                page_size,
                                [(stored, ByteLength::new(range.length()))],
                            )
                        })
                }) && bounds.is_none_or(|(start, end)| data.abuts(start, end))
            }
        }
    }

    /// Returns every on-disk byte span of a chunked dataset's *index structure
    /// only* (not its chunk data), for reclaiming the old index after a
    /// relocating append ([`super::MovingWrite::AppendedChunks`]) that keeps the chunk
    /// data in place.
    ///
    /// This is the index-only counterpart of
    /// [`chunked_storage_spans`](Self::chunked_storage_spans), delegating to
    /// [`chunk_index::chunk_index_spans`], which enumerates the index structure's
    /// own blocks (B-tree v1/v2 nodes, or fixed- / extensible-array header, index,
    /// super, and data blocks) and never a chunk data address, so the shared
    /// kept chunk data is never freed. Base-aware and validated
    /// disjoint/in-bounds. Returns `None` (leave unreclaimed) on any error or
    /// violation.
    pub(super) fn chunked_index_spans(&self, addr: ObjectId) -> Option<Vec<FileRange>> {
        let region = Self::gather_oh_messages(
            &self.image(),
            addr.header_address(),
            self.context.address_map(),
            self.context.widths(),
        )
        .ok()?;
        let mut layout_msg: Option<(usize, usize)> = None;
        let mut p = 0;
        loop {
            match region.next_message(p) {
                Ok(Some((msg_type, body, body_end))) => {
                    if msg_type == MessageType::DATA_LAYOUT {
                        layout_msg = Some((body, body_end));
                    }
                    p = body_end;
                }
                Ok(None) => break,
                Err(_) => return None,
            }
        }
        let (lb, le) = layout_msg?;
        let layout = DataLayout::decode_prefix(&region[lb..le], self.widths())
            .ok()?
            .into_value()
            .into_layout();
        self.chunked_index_spans_for_layout(&layout)
    }

    /// Returns validated physical index-block ranges for `layout`, or `None` if unreadable.
    pub(super) fn chunked_index_spans_for_layout(
        &self,
        layout: &DataLayout,
    ) -> Option<Vec<FileRange>> {
        if !matches!(layout, DataLayout::Chunked { .. }) {
            return None;
        }
        let base = self.context.address_map();
        let stored = chunk_index::chunk_index_spans(
            &self.opened_source().physical_view().stored(),
            layout,
            self.widths(),
        )
        .ok()?;
        let mut spans = stored
            .into_iter()
            .map(|range| base.to_physical_range(range).ok())
            .collect::<Option<Vec<_>>>()?;
        if !physical_ranges_disjoint_in_bounds(&mut spans, self.image.len()) {
            return None;
        }
        Some(spans)
    }
    /// Appends reachable raw and metadata extents, returning whether traversal is complete.
    ///
    /// Each object is visited once. Unsupported storage and traversal limits are reported
    /// through the return value, and parser failures are returned as errors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if supported metadata cannot be parsed. Returns
    /// [`Error::MissingMessage`] if a chunked dataset lacks its dataspace. Returns
    /// [`Error::InvalidFractalHeapStorage`] if a heap has inconsistent allocation geometry.
    fn collect_owned_spans(
        &self,
        root: ObjectId,
        raw: &mut Vec<FileRange>,
        metadata: &mut Vec<FileRange>,
        mut headers: Option<&mut BTreeSet<ObjectId>>,
        mut liveness: Option<&mut GlobalHeapLiveness>,
    ) -> Result<bool, Error> {
        self.walk_reachable_objects([root], |addr, header, child| {
            if header.version != ObjectHeaderVersion::Two {
                return Ok(false);
            }
            if let Some(headers) = &mut headers {
                headers.insert(addr);
            }
            if let Some(liveness) = &mut liveness {
                liveness.analysis_complete &=
                    self.collect_object_collections(header, &mut liveness.referenced_collections)?;
            }
            metadata.extend(self.oh_chunk_spans(addr.header_address())?);
            self.collect_object_owned_spans(header, raw, metadata, Some(child))
        })
    }

    /// Visits each object reachable from the object headers in `roots` once, and returns whether
    /// the walk is complete.
    ///
    /// `visit` receives an [`ObjectId`], the parsed header, and a callback for adding child identities.
    /// The walk is incomplete if `visit` returns `false` for an object, or if the walk skips an object
    /// [`MAX_LINK_WALK_DEPTH`] links from a root or after visiting [`MAX_LINK_GRAPH_NODES`] objects.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if an object header is malformed, and any error `visit` returns.
    pub(super) fn walk_reachable_objects(
        &self,
        roots: impl IntoIterator<Item = ObjectId>,
        mut visit: impl FnMut(ObjectId, &ObjectHeader, &mut dyn FnMut(ObjectId)) -> Result<bool, Error>,
    ) -> Result<bool, Error> {
        let mut complete = true;
        let mut traversal = ObjectTraversal::new(
            roots,
            TraversalBudget::new(MAX_LINK_GRAPH_NODES as usize, usize::MAX),
            MAX_LINK_WALK_DEPTH,
        );
        while let Some((id, depth)) = traversal.next() {
            let addr = id.header_address().get();
            let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
                &SourceReader::new(&self.image()),
                AccessMode::ReadWrite,
                addr,
                self.widths(),
                self.context.address_map().effective_base(),
            )?;
            complete &= visit(id, &header, &mut |child| {
                traversal.push_child(child, depth);
            })?;
        }
        Ok(complete && traversal.complete())
    }

    /// Appends local storage and optionally visits physical hard-link targets.
    ///
    /// With `child`, parses supported link records and dense entries to visit their targets.
    /// Without `child`, skips link record and dense entry parsing. Topology and reference
    /// completeness require separate analysis.
    ///
    /// Returns `false` for shared or unrecognized messages, or storage the layout, link, or
    /// attribute collectors cannot classify.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if supported metadata cannot be parsed. Returns
    /// [`Error::MissingMessage`] if a chunked dataset lacks its dataspace. Returns
    /// [`Error::InvalidFractalHeapStorage`] if a heap has inconsistent allocation geometry.
    pub(super) fn collect_object_owned_spans(
        &self,
        header: &ObjectHeader,
        raw: &mut Vec<FileRange>,
        metadata: &mut Vec<FileRange>,
        mut child: Option<&mut dyn FnMut(ObjectId)>,
    ) -> Result<bool, Error> {
        let mut complete = true;
        let messages = &header.messages;
        for HeaderMessage {
            msg_type,
            flags,
            data,
            ..
        } in messages
        {
            if flags.is_shared() {
                complete = false;
                continue;
            }
            match *msg_type {
                MessageType::DATA_LAYOUT => {
                    complete &= self.collect_layout_owned_spans(messages, data, raw, metadata)?
                }
                MessageType::LINK => {
                    if let Some(child) = &mut child {
                        let link = LinkMessageView::parse_prefix(data, self.widths().offsets)?;
                        if let LinkTargetView::Hard {
                            object_header_address,
                            ..
                        } = link.target()
                        {
                            child(ObjectId::resolve(
                                self.context.address_map(),
                                object_header_address,
                            )?);
                        }
                    }
                }
                MessageType::LINK_INFO => {
                    complete &= self.collect_group_owned_spans(data, metadata, &mut child)?
                }
                MessageType::ATTRIBUTE_INFO => {
                    complete &= self.collect_attribute_owned_spans(data, metadata)?
                }
                MessageType::NIL
                | MessageType::DATASPACE
                | MessageType::DATATYPE
                | MessageType::FILL_VALUE_OLD
                | MessageType::FILL_VALUE
                | MessageType::GROUP_INFO
                | MessageType::FILTER_PIPELINE
                | MessageType::ATTRIBUTE
                | MessageType::OBJECT_HEADER_CONTINUATION
                | MessageType::OBJECT_MODIFICATION_TIME
                | MessageType::OBJECT_REFERENCE_COUNT => {}
                _ => complete = false,
            }
        }
        Ok(complete)
    }

    /// Appends dataset payload and chunk-index extents identified by the layout.
    ///
    /// Returns `false` for virtual storage or a chunked dataset with a shared dataspace.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the layout, dataspace, or chunk storage cannot be parsed.
    /// Returns [`Error::MissingMessage`] if a chunked dataset lacks its dataspace.
    fn collect_layout_owned_spans(
        &self,
        messages: &[HeaderMessage],
        data: &[u8],
        raw: &mut Vec<FileRange>,
        metadata: &mut Vec<FileRange>,
    ) -> Result<bool, Error> {
        let mut complete = true;
        let layout = match DataLayout::inspect_prefix(data, self.widths())? {
            DataLayoutInspection::Complete(parsed) => parsed.into_value().into_layout(),
            DataLayoutInspection::VirtualHeader(_) => return Ok(false),
        };
        match &layout {
            DataLayout::Compact { .. } => {}
            DataLayout::Contiguous { address, size } => {
                if let Some(address) = address
                    && *size > 0
                {
                    raw.push(FileRange::new(
                        self.context.address_map().to_physical(*address)?,
                        *size,
                    )?);
                }
            }
            DataLayout::Chunked { .. } => {
                let space = messages
                    .iter()
                    .find(|m| m.msg_type == MessageType::DATASPACE)
                    .ok_or(Error::MissingMessage(MessageType::DATASPACE))?;
                if space.flags.is_shared() {
                    return Ok(false);
                }
                let dataspace = Dataspace::from_record(&space.data, self.widths().lengths)?;
                let storage =
                    hdf5_pure_metadata::__private::chunk_index::collect_chunked_storage_spans(
                        &self.opened_source().physical_view().stored(),
                        &layout,
                        &dataspace,
                        self.widths(),
                    )?;
                raw.extend(
                    self.absolute_owned_spans(
                        storage
                            .data
                            .into_iter()
                            .map(|range| (range.start(), ByteLength::new(range.length()))),
                    )?,
                );
                metadata.extend(
                    self.absolute_owned_spans(
                        storage
                            .index
                            .into_iter()
                            .map(|range| (range.start(), ByteLength::new(range.length()))),
                    )?,
                );
            }
            DataLayout::Virtual => complete = false,
        }

        Ok(complete)
    }

    /// Appends dense link allocations and optionally visits physical hard-link targets.
    ///
    /// Parses dense entries only when `child` is present.
    ///
    /// Returns `false` when the group's heap ownership is unsupported.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the link information, index, heap, or requested entries cannot
    /// be parsed.
    /// Returns [`Error::InvalidFractalHeapStorage`] if the heap has inconsistent allocation geometry.
    fn collect_group_owned_spans(
        &self,
        data: &[u8],
        metadata: &mut Vec<FileRange>,
        child: &mut Option<&mut dyn FnMut(ObjectId)>,
    ) -> Result<bool, Error> {
        let info = LinkInfoMessage::decode_prefix(data, self.widths().offsets)?.into_value();
        if let Some(heap) = info.fractal_heap_address() {
            let opened = self.opened_source();
            let source = opened.physical_view().stored();
            let index = hdf5_pure_metadata::__private::group::v2::collect_dense_group_index_storage_extents(
                &source,
                &info,
                self.widths(),
            )?;
            metadata.extend(
                self.absolute_owned_spans(
                    index
                        .iter()
                        .map(|extent| (extent.start(), ByteLength::new(extent.length().get()))),
                )?,
            );
            if !self.collect_owned_heap(heap, metadata)? {
                return Ok(false);
            }
            if let Some(child) = child {
                let entries =
                    hdf5_pure_metadata::__private::group::v2::resolve_dense_entries_from_source(
                        &source,
                        AccessMode::ReadWrite,
                        &info,
                        heap,
                        self.widths(),
                        hdf5_pure_metadata::__private::group::v2::GroupEntryProjection::Text,
                    )?;
                for entry in entries {
                    child(ObjectId::resolve(
                        self.context.address_map(),
                        entry.object_header_address,
                    )?);
                }
            }
        }

        Ok(true)
    }

    /// Appends dense-attribute storage and returns whether it can be classified completely.
    ///
    /// Returns `false` if the ownership of the fractal heap is unsupported or a record in the
    /// storage is shared.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if supported attribute metadata cannot be parsed. Returns
    /// [`Error::InvalidFractalHeapStorage`] if the heap has inconsistent allocation geometry.
    fn collect_attribute_owned_spans(
        &self,
        data: &[u8],
        metadata: &mut Vec<FileRange>,
    ) -> Result<bool, Error> {
        let info = AttributeInfoMessage::decode_prefix(data, self.widths().offsets)?.into_value();
        let Some(heap) = info.fractal_heap_address() else {
            return Ok(true);
        };
        let opened = self.opened_source();
        let source = opened.physical_view().stored();
        let index = hdf5_pure_metadata::__private::attribute::collect_dense_attribute_index_storage_extents(
            &source,
            &info,
            self.widths(),
        )?;
        metadata.extend(
            self.absolute_owned_spans(
                index
                    .iter()
                    .map(|extent| (extent.start(), ByteLength::new(extent.length().get()))),
            )?,
        );
        if !self.collect_owned_heap(heap, metadata)? {
            return Ok(false);
        }
        let mut shared_records = false;
        hdf5_pure_metadata::__private::attribute::visit_dense_attribute_messages_from_source(
            &source,
            AccessMode::ReadWrite,
            &info,
            heap,
            self.widths(),
            None,
            |flags| {
                shared_records |= flags.is_shared();
                !flags.is_shared()
            },
            |_data, _creation_index| Ok(()),
        )?;
        Ok(!shared_records)
    }

    fn absolute_owned_spans(
        &self,
        spans: impl IntoIterator<Item = (RelativeAddress, ByteLength)>,
    ) -> Result<Vec<FileRange>, Error> {
        spans
            .into_iter()
            .map(|(addr, len)| {
                Ok(FileRange::new(
                    self.context.address_map().to_physical(addr)?,
                    len.get(),
                )?)
            })
            .collect()
    }

    /// Appends every heap allocation, returning whether ownership is supported.
    ///
    /// Returns `false` for a managed block with an active filter this crate does not decode.
    /// Huge-object ownership uses tracker metadata and complete encoded extents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the heap cannot be parsed. Returns
    /// [`Error::InvalidFractalHeapStorage`] if the heap has inconsistent allocation geometry.
    fn collect_owned_heap(
        &self,
        heap: RelativeAddress,
        metadata: &mut Vec<FileRange>,
    ) -> Result<bool, Error> {
        let storage = match fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &self.opened_source().physical_view().stored(),
            heap,
            self.widths(),
        ) {
            Ok(storage) => storage,
            Err(FractalHeapStorageError::UnsupportedFilter(_)) => return Ok(false),
            Err(FractalHeapStorageError::Format(error)) => return Err(error.into()),
            Err(FractalHeapStorageError::Layout(_) | FractalHeapStorageError::InvalidStorage) => {
                return Err(Error::InvalidFractalHeapStorage {
                    address: heap.get(),
                });
            }
        };
        for &(extent, _) in storage.allocations() {
            metadata.push(FileRange::new(
                self.context.address_map().to_physical(extent.start())?,
                extent.length().get(),
            )?);
        }
        Ok(true)
    }
}

/// A nonempty physical range shorter than a page and contained in one page.
///
/// The caller supplies the complete allocation and establishes its ownership. This geometry
/// establishes containment, with the PAGE class determined separately.
#[derive(Clone, Copy)]
struct PageAllocation {
    /// The original complete physical allocation range.
    range: FileRange,
    /// The page number relative to the file's address base.
    page: u64,
}

impl PageAllocation {
    /// Checks containment using the stored coordinates of the first and last byte.
    ///
    /// Returns `None` for an empty range, a range of at least one page, an address below the
    /// file's base, or endpoints in different pages. Ownership and PAGE class are established
    /// by the caller.
    fn new(addresses: AddressMap, page_size: FileSpacePageSize, range: FileRange) -> Option<Self> {
        if range.length() == 0 || range.length() >= page_size.get() {
            return None;
        }
        let start = addresses.to_stored(range.start()).ok()?.get();
        let last = addresses
            .to_stored(PhysicalAddress::new(range.end().get().checked_sub(1)?))
            .ok()?
            .get();
        let page = start / page_size.get();
        (page == last / page_size.get()).then_some(Self { range, page })
    }
}

/// Returns the PAGE free-space class of a chunk index after its physical placement is known.
///
/// Version 2 B-tree headers and nodes are metadata allocations. Other supported source indexes
/// are classified as raw only where `provably_raw` establishes that placement.
/// An index with no established page type remains dead until its whole page becomes free.
pub(super) fn chunk_index_free_class(index: ChunkIndexLayout, provably_raw: bool) -> FreeClass {
    match index {
        ChunkIndexLayout::BTreeV2 { .. } => FreeClass::Page(PageType::Meta),
        _ if provably_raw => FreeClass::Page(PageType::Raw),
        _ => FreeClass::Dead,
    }
}

/// Physical chunk data endpoints for one classification call.
///
/// Endpoint membership establishes adjacency. The caller establishes allocation ownership and
/// keeps the lookup within the source content phase of those facts.
pub(super) enum ChunkDataBoundaries<'a> {
    Borrowed(&'a [FileRange]),
    Indexed {
        starts: BTreeSet<PhysicalAddress>,
        ends: BTreeSet<PhysicalAddress>,
    },
}

impl<'a> ChunkDataBoundaries<'a> {
    /// Borrows `data`, or indexes the endpoints of its nonempty allocations when `indexed` is true.
    ///
    /// In the indexed form, each start and end address is stored once for repeated run queries.
    pub(super) fn new(data: &'a [FileRange], indexed: bool) -> Self {
        if !indexed {
            return Self::Borrowed(data);
        }
        Self::Indexed {
            starts: data
                .iter()
                .filter(|range| range.length() > 0)
                .map(|range| range.start())
                .collect(),
            ends: data
                .iter()
                .filter(|range| range.length() > 0)
                .map(|range| range.end())
                .collect(),
        }
    }

    /// Returns whether every contiguous index run has a chunk data endpoint witness.
    ///
    /// Each run must begin at the end of a nonempty data allocation or end at its start, and
    /// `permits` must accept the joining physical address. Empty or overlapping index ranges
    /// return `false`. An empty index returns `true`.
    ///
    /// Ordered input is queried directly. Unordered input is copied and sorted. The caller
    /// checks complete allocation geometry, whole index eligibility, and page zero separately.
    pub(super) fn abuts_index(
        &self,
        index: &[FileRange],
        permits: impl Fn(PhysicalAddress) -> bool,
    ) -> bool {
        if index.is_empty() {
            return true;
        }
        if index.iter().any(|range| range.length() == 0) {
            return false;
        }
        let mut ordered = Vec::new();
        let index = if index
            .windows(2)
            .all(|pair| pair[0].start() <= pair[1].start())
        {
            index
        } else {
            ordered.extend_from_slice(index);
            ordered.sort_unstable_by_key(|range| range.start());
            &ordered
        };
        if index.windows(2).any(|pair| pair[0].end() > pair[1].start()) {
            return false;
        }
        let mut start = index[0].start();
        for pair in index.windows(2) {
            if pair[0].end() == pair[1].start() {
                continue;
            }
            if !self.abuts_where(start, pair[0].end(), &permits) {
                return false;
            }
            start = pair[1].start();
        }
        self.abuts_where(start, index[index.len() - 1].end(), &permits)
    }

    fn abuts(&self, start: PhysicalAddress, end: PhysicalAddress) -> bool {
        self.abuts_where(start, end, |_| true)
    }

    fn abuts_where(
        &self,
        start: PhysicalAddress,
        end: PhysicalAddress,
        permits: impl Fn(PhysicalAddress) -> bool,
    ) -> bool {
        let before = permits(start);
        let after = permits(end);
        match self {
            Self::Borrowed(data) => data.iter().any(|range| {
                range.length() > 0
                    && ((before && range.end() == start) || (after && range.start() == end))
            }),
            Self::Indexed { starts, ends } => {
                (before && ends.contains(&start)) || (after && starts.contains(&end))
            }
        }
    }
}

fn physical_ranges_disjoint_in_bounds(ranges: &mut [FileRange], length: u64) -> bool {
    if ranges
        .iter()
        .any(|range| range.length() == 0 || range.end() > PhysicalAddress::new(length))
    {
        return false;
    }
    ranges.sort_unstable_by_key(|range| range.start());
    ranges.windows(2).all(|pair| pair[0].precedes(pair[1]))
}

/// Returns the PAGE free-space class of a global heap collection of `len` bytes at the stored
/// address `stored` that a delete frees.
///
/// A collection is raw data. On a paged file, a collection with a byte in page 0 or of a page or
/// more is [dead](FreeClass::Dead).
///
/// `H5HG_remove` (`H5HG.c`, libhdf5 2.2.0) frees a collection whole once its last object is
/// removed, as `H5FD_MEM_GHEAP` space, which the `H5FD_FLMAP_DICHOTOMY` free-list map
/// (`H5FDdevelop.h`) files with raw data. On a paged file, `H5MF_xfree` (`H5MF.c`, libhdf5 2.2.0)
/// files freed space of a page or more in the generic large manager by its size alone, whatever
/// its type.
pub(super) fn collection_free_class(
    page_size: Option<FileSpacePageSize>,
    stored: RelativeAddress,
    len: u64,
) -> FreeClass {
    let len = ByteLength::new(len);
    match page_size {
        Some(page_size) if touches_page_zero(page_size, [(stored, len)]) => FreeClass::Dead,
        Some(page_size) if len >= ByteLength::new(page_size.get()) => FreeClass::Dead,
        _ => FreeClass::Page(PageType::Raw),
    }
}

/// Returns whether any byte of `spans`, in stored addresses, lies in page 0 of a paged file.
///
/// Page 0 begins at the base address with the superblock, so it is a metadata page.
///
/// [`WriteEngine::whole_index_is_eligible_for_raw`], whose doc gives the reasoning, screens a chunk
/// index with it. [`huge_object_free_class`] screens a run of huge objects with it, and
/// [`collection_free_class`] a global heap collection.
pub(super) fn touches_page_zero(
    page_size: FileSpacePageSize,
    spans: impl IntoIterator<Item = (RelativeAddress, ByteLength)>,
) -> bool {
    spans
        .into_iter()
        .any(|(addr, len)| !len.is_zero() && addr.get() < page_size.get())
}

/// Returns the allocation class for a separately allocated fractal heap structure.
///
/// Paged reclamation also checks surrounding allocations through [`fractal_heap_free_spans`]
/// when a huge payload occupies a metadata page.
// libhdf5 2.2.0 allocates the header and indirect blocks as `H5FD_MEM_OHDR`, direct blocks
// as `H5FD_MEM_LHEAP`, and huge objects as `H5FD_MEM_DRAW` (the `H5FD_MEM_FHEAP_*` aliases in
// `H5FDdevelop.h`), and the huge-object B-tree as `H5FD_MEM_BTREE` (`H5B2hdr.c`,
// `H5B2internal.c`, `H5B2leaf.c`). The sec2 driver's `H5FD_FLMAP_DICHOTOMY` map
// (`H5FDsec2.c`) puts an `H5FD_MEM_DRAW` allocation smaller than a page in raw-data pages and
// the other types in metadata pages. `H5MF__alloc_to_fs_type` (`H5MF.c`) gives a larger
// allocation the generic large-page type. `H5FS_create` and `H5FS_alloc_sect` (`H5FS.c`,
// HDF5 2.2.0) allocate `FSHD` and `FSSE` with the metadata aliases `H5FD_MEM_FSPACE_HDR` and
// `H5FD_MEM_FSPACE_SINFO`.
pub(super) fn fractal_heap_allocation_class(kind: FractalHeapAllocation) -> AllocationClass {
    match kind {
        FractalHeapAllocation::Header
        | FractalHeapAllocation::DirectBlock
        | FractalHeapAllocation::IndirectBlock
        | FractalHeapAllocation::HugeObjectIndex
        | FractalHeapAllocation::ManagedFsmHeader
        | FractalHeapAllocation::ManagedFsmSectionList => AllocationClass::Metadata,
        FractalHeapAllocation::HugeObject => AllocationClass::Raw,
    }
}

/// Tags each fractal heap allocation with the free class of the page it occupies.
///
/// `allocations` holds stored addresses sorted by address, as [`FractalHeapStorage::allocations`]
/// returns them. Without `page_size`, each allocation takes
/// [`fractal_heap_allocation_class`]. On a paged file an allocation of a page or more that
/// begins on a page boundary is dead, since the C library allocates it as whole pages of neither
/// type. Of the rest, the header, the managed blocks, and the huge-object index are metadata, and
/// a huge object takes the class [`huge_object_free_class`] gives the run of adjoining allocations
/// around it.
///
/// [`FractalHeapStorage::allocations`]: hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorage::allocations
fn fractal_heap_free_spans(
    page_size: Option<FileSpacePageSize>,
    allocations: &[(RelativeAddress, ByteLength, FractalHeapAllocation)],
) -> Vec<(RelativeAddress, ByteLength, FreeClass)> {
    let Some(page_size) = page_size else {
        return allocations
            .iter()
            .map(|&(addr, len, kind)| {
                (
                    addr,
                    len,
                    FreeClass::Page(fractal_heap_allocation_class(kind).into()),
                )
            })
            .collect();
    };
    allocations
        .chunk_by(|&(addr, len, _), &(next, _, _)| addr.checked_add(len.get()).ok() == Some(next))
        .flat_map(|run| {
            let huge_object_class = huge_object_free_class(page_size, run);
            run.iter().map(move |&(addr, len, kind)| {
                let class = match kind {
                    // `H5MF__alloc_to_fs_type` (`H5MF.c`, libhdf5 2.2.0) gives an allocation of a
                    // page or more to the generic large manager whatever its type, and
                    // `H5MF__alloc_pagefs` starts it on a page boundary and files the rest of its
                    // last page in that manager, so no small allocation belongs in that page.
                    _ if len >= ByteLength::new(page_size.get())
                        && addr.get() % page_size.get() == 0 =>
                    {
                        FreeClass::Dead
                    }
                    FractalHeapAllocation::Header
                    | FractalHeapAllocation::DirectBlock
                    | FractalHeapAllocation::IndirectBlock
                    | FractalHeapAllocation::HugeObjectIndex
                    | FractalHeapAllocation::ManagedFsmHeader
                    | FractalHeapAllocation::ManagedFsmSectionList => {
                        FreeClass::Page(fractal_heap_allocation_class(kind).into())
                    }
                    FractalHeapAllocation::HugeObject => huge_object_class,
                };
                (addr, len, class)
            })
        })
        .collect()
}

/// Returns the free class of the huge objects in `run`, fractal heap allocations that each begin
/// where the one before ends.
///
/// A run of huge objects alone is raw data, or dead if a byte of it lies in page 0, which holds
/// the superblock. A huge object that adjoins heap metadata inside a page shares that
/// metadata page, and every huge object of its run is metadata. A run whose huge objects adjoin
/// heap metadata only on page boundaries is dead, as the page type of those huge objects is
/// unproven.
fn huge_object_free_class(
    page_size: FileSpacePageSize,
    run: &[(RelativeAddress, ByteLength, FractalHeapAllocation)],
) -> FreeClass {
    let is_huge_object = |&(_, _, kind): &(RelativeAddress, ByteLength, FractalHeapAllocation)| {
        kind == FractalHeapAllocation::HugeObject
    };
    if run.iter().all(is_huge_object) {
        return if touches_page_zero(page_size, run.iter().map(|&(addr, len, _)| (addr, len))) {
            FreeClass::Dead
        } else {
            FreeClass::Page(fractal_heap_allocation_class(FractalHeapAllocation::HugeObject).into())
        };
    }
    // `H5MF__alloc_pagefs` (`H5MF.c`, libhdf5 2.2.0) keeps small raw-data and metadata
    // allocations in separate pages and starts each large allocation on a page boundary, so a
    // huge object joined to heap metadata inside a page shares an allocation with that metadata,
    // as in the blob `place_dense_attrs` writes.
    let joined_inside_a_page = run.windows(2).any(|pair| {
        is_huge_object(&pair[0]) != is_huge_object(&pair[1])
            && pair[1].0.get() % page_size.get() != 0
    });
    if joined_inside_a_page {
        FreeClass::Page(PageType::Meta)
    } else {
        FreeClass::Dead
    }
}

/// Tags each span as metadata for reclamation.
pub(super) fn meta_spans(spans: Vec<FileRange>) -> impl Iterator<Item = (FileRange, FreeClass)> {
    spans
        .into_iter()
        .map(|range| (range, FreeClass::Page(PageType::Meta)))
}

/// The depth, in hard links from a root, at which a reclaim walk stops descending.
pub(super) const MAX_LINK_WALK_DEPTH: u32 = 1000;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use rstest::rstest;

    use super::*;

    mod single_object;

    #[rstest]
    #[case::huge_objects_apart_from_metadata_are_raw(
        &[(0x1000, 0x100, HEADER), (0x1200, 0x200, DIRECT), (0x3000, 0x80, HUGE), (0x3080, 0x40, HUGE)],
        &[(0x1000, 0x100, META), (0x1200, 0x200, META), (0x3000, 0x80, RAW), (0x3080, 0x40, RAW)],
    )]
    #[case::a_huge_object_in_page_zero_is_dead(
        &[(0x0f80, 0x100, HUGE), (0x1000, 0x100, HEADER)],
        &[(0x0f80, 0x100, FreeClass::Dead), (0x1000, 0x100, META)],
    )]
    #[case::huge_objects_joined_to_metadata_inside_a_page_are_metadata(
        &[(0x1000, 0x100, HEADER), (0x1100, 0x200, INDEX), (0x1300, 0x80, HUGE), (0x1380, 0x2000, HUGE)],
        &[(0x1000, 0x100, META), (0x1100, 0x200, META), (0x1300, 0x80, META), (0x1380, 0x2000, META)],
    )]
    #[case::a_huge_object_joined_to_metadata_on_a_page_boundary_is_dead(
        &[(0x1000, 0x100, HEADER), (0x1e00, 0x200, INDEX), (0x2000, 0x80, HUGE)],
        &[(0x1000, 0x100, META), (0x1e00, 0x200, META), (0x2000, 0x80, FreeClass::Dead)],
    )]
    #[case::page_aligned_allocations_of_a_page_or_more_are_dead(
        &[(0x1000, 0x100, HEADER), (0x2000, 0x1000, DIRECT), (0x4000, 0x1800, HUGE), (0x6000, 0x1000, INDEX)],
        &[(0x1000, 0x100, META), (0x2000, 0x1000, FreeClass::Dead), (0x4000, 0x1800, FreeClass::Dead), (0x6000, 0x1000, FreeClass::Dead)],
    )]
    #[case::allocations_of_a_page_or_more_joined_to_metadata_off_a_page_boundary_are_metadata(
        &[(0x1000, 0x100, HEADER), (0x1100, 0x1000, DIRECT), (0x2100, 0x1800, HUGE)],
        &[(0x1000, 0x100, META), (0x1100, 0x1000, META), (0x2100, 0x1800, META)],
    )]
    #[case::a_huge_object_of_a_page_or_more_apart_from_metadata_off_a_page_boundary_is_raw(
        &[(0x1000, 0x100, HEADER), (0x3100, 0x1800, HUGE)],
        &[(0x1000, 0x100, META), (0x3100, 0x1800, RAW)],
    )]
    fn fractal_heap_allocations_return_to_the_pages_they_occupy(
        #[case] allocations: &[(u64, u64, FractalHeapAllocation)],
        #[case] expected: &[(u64, u64, FreeClass)],
    ) {
        let page_size = FileSpacePageSize::try_from(0x1000).unwrap();

        let allocations: Vec<_> = allocations
            .iter()
            .map(|&(address, length, kind)| {
                (RelativeAddress::new(address), ByteLength::new(length), kind)
            })
            .collect();
        let expected: Vec<_> = expected
            .iter()
            .map(|&(address, length, class)| {
                (
                    RelativeAddress::new(address),
                    ByteLength::new(length),
                    class,
                )
            })
            .collect();
        assert_eq!(
            fractal_heap_free_spans(Some(page_size), &allocations),
            expected
        );
    }

    #[test]
    fn without_pages_each_fractal_heap_allocation_takes_its_libhdf5_page_type() {
        let allocations = [
            (RelativeAddress::new(0x0f80), ByteLength::new(0x80), HUGE),
            (RelativeAddress::new(0x1000), ByteLength::new(0x100), HEADER),
            (RelativeAddress::new(0x1100), ByteLength::new(0x80), HUGE),
        ];

        assert_eq!(
            fractal_heap_free_spans(None, &allocations),
            [
                (RelativeAddress::new(0x0f80), ByteLength::new(0x80), RAW),
                (RelativeAddress::new(0x1000), ByteLength::new(0x100), META),
                (RelativeAddress::new(0x1100), ByteLength::new(0x80), RAW)
            ]
        );
    }

    #[rstest]
    #[case::without_pages(None, 0x0800, 0x1000, RAW)]
    #[case::below_a_page(Some(0x2000), 0x2000, 0x1000, RAW)]
    #[case::a_page_or_more_off_a_page_boundary(Some(0x1000), 0x1800, 0x1000, FreeClass::Dead)]
    #[case::a_page_or_more_on_a_page_boundary(Some(0x1000), 0x1000, 0x1000, FreeClass::Dead)]
    #[case::in_page_zero(Some(0x2000), 0x0800, 0x1000, FreeClass::Dead)]
    #[case::across_the_end_of_page_zero(Some(0x2000), 0x1f00, 0x1000, FreeClass::Dead)]
    fn a_collection_is_raw_data_below_a_page_and_outside_page_zero(
        #[case] page_size: Option<u64>,
        #[case] stored: u64,
        #[case] len: u64,
        #[case] expected: FreeClass,
    ) {
        let page_size = page_size.map(|size| FileSpacePageSize::try_from(size).unwrap());

        assert_eq!(
            collection_free_class(page_size, RelativeAddress::new(stored), len),
            expected
        );
    }

    #[rstest]
    #[case::header(FractalHeapAllocation::Header, AllocationClass::Metadata)]
    #[case::direct(FractalHeapAllocation::DirectBlock, AllocationClass::Metadata)]
    #[case::indirect(FractalHeapAllocation::IndirectBlock, AllocationClass::Metadata)]
    #[case::huge_index(FractalHeapAllocation::HugeObjectIndex, AllocationClass::Metadata)]
    #[case::manager_header(FractalHeapAllocation::ManagedFsmHeader, AllocationClass::Metadata)]
    #[case::manager_sections(
        FractalHeapAllocation::ManagedFsmSectionList,
        AllocationClass::Metadata
    )]
    #[case::huge_payload(FractalHeapAllocation::HugeObject, AllocationClass::Raw)]
    fn heap_metadata_and_huge_payloads_have_distinct_allocation_classes(
        #[case] kind: FractalHeapAllocation,
        #[case] class: AllocationClass,
    ) {
        assert_eq!(fractal_heap_allocation_class(kind), class);
    }

    const HEADER: FractalHeapAllocation = FractalHeapAllocation::Header;
    const DIRECT: FractalHeapAllocation = FractalHeapAllocation::DirectBlock;
    const INDEX: FractalHeapAllocation = FractalHeapAllocation::HugeObjectIndex;
    const HUGE: FractalHeapAllocation = FractalHeapAllocation::HugeObject;
    const META: FreeClass = FreeClass::Page(PageType::Meta);
    const RAW: FreeClass = FreeClass::Page(PageType::Raw);
}

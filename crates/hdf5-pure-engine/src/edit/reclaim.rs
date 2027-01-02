//! Collects the storage a commit frees, with the [`FreeClass`] of each span.
//!
//! A commit frees an object's storage when it deletes the object's last hard link and the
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
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_metadata::__private::AddressMap;
#[cfg(test)]
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::chunk_index;
use hdf5_pure_metadata::__private::fractal_heap_storage;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapAllocation;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageClassEvidence;
use hdf5_pure_space::__private::PageType;

use super::committed_datatypes::{self, RecordCommittedDatatypeRef};
use super::group;
use super::object_header::ObjectHeaderChunks;
use super::{OhRegion, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpacePageSize;
use crate::source::OriginalSource as _;

#[cfg(test)]
#[cfg(feature = "std")]
pub(super) mod test_util;

#[derive(Debug)]
pub(super) struct DyingObject {
    pub(super) spans: Vec<(FileRange, FreeClass)>,
    pub(super) child_hard_links: Vec<PhysicalAddress>,
    pub(super) committed_datatype_refs: Vec<PhysicalAddress>,
}

struct ChunkedStorageParts {
    data: Vec<FileRange>,
    index: Vec<FileRange>,
    index_layout: ChunkIndexLayout,
}

impl WriteEngine {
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
        let index = attribute::collect_dense_attribute_index_storage_extents(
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

    pub(super) fn collect_dying_object_storage(
        &self,
        chunks: &ObjectHeaderChunks,
        region: &OhRegion,
    ) -> Result<DyingObject, Error> {
        let widths = self.context.widths();
        let base = self.context.address_map();
        let mut symbol_table_range = None;
        let mut repeated_symbol_table = false;
        let mut has_modern_group = false;
        let mut repeated_link_info = false;
        let mut link_info_range = None;
        let mut compact_children = Vec::new();
        let mut committed_datatype_refs = Vec::new();
        let mut attribute_info_range = None;
        let mut repeated_attribute_info = false;
        let mut has_external_storage = false;
        let mut layout_msg = None;
        let mut dataspace_msg = None;
        let mut non_shared_datatype_count = 0usize;
        let mut only_empty_group_messages = true;
        let mut only_committed_datatype_messages = true;
        let mut pos = 0;

        while let Some(record) = region.next_record(pos)? {
            match committed_datatypes::inspect_record_committed_datatype(
                record.msg_type(),
                record.flags(),
                record.body(),
                widths,
            )? {
                RecordCommittedDatatypeRef::None
                | RecordCommittedDatatypeRef::SharedNonDatatypeObjectHeader => {}
                RecordCommittedDatatypeRef::Referenced(address) => {
                    committed_datatype_refs.push(base.to_physical(address)?);
                }
                RecordCommittedDatatypeRef::UndefinedTarget(address) => {
                    return Err(FormatError::DefinedAddressIsUndefined {
                        address: address.get(),
                        offset_size: widths.offsets.get(),
                    }
                    .into());
                }
                RecordCommittedDatatypeRef::UninspectableShared => {
                    return Err(Error::EditUnsupported(
                        "a dying object has a shared header message whose committed-datatype \
                         references cannot be verified",
                    ));
                }
                RecordCommittedDatatypeRef::UnknownNonShared => {
                    only_empty_group_messages = false;
                    only_committed_datatype_messages = false;
                }
            }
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
                    only_committed_datatype_messages = false;
                }
                MessageType::LINK_INFO => {
                    has_modern_group = true;
                    if link_info_range.replace(record.body_range()).is_some() {
                        repeated_link_info = true;
                    }
                    only_committed_datatype_messages = false;
                }
                MessageType::LINK => {
                    has_modern_group = true;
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
                    only_committed_datatype_messages = false;
                }
                MessageType::GROUP_INFO => {
                    has_modern_group = true;
                    only_committed_datatype_messages = false;
                }
                MessageType::EXTERNAL_DATA_FILES => {
                    has_external_storage = true;
                    only_empty_group_messages = false;
                    only_committed_datatype_messages = false;
                }
                MessageType::DATA_LAYOUT => {
                    layout_msg = Some(record.body_range());
                    only_empty_group_messages = false;
                    only_committed_datatype_messages = false;
                }
                MessageType::DATASPACE => {
                    if !record.flags().is_shared() {
                        dataspace_msg = Some(record.body_range());
                    }
                    only_empty_group_messages = false;
                    only_committed_datatype_messages = false;
                }
                MessageType::DATATYPE => {
                    only_empty_group_messages = false;
                    if record.flags().is_shared() {
                        only_committed_datatype_messages = false;
                    } else {
                        non_shared_datatype_count += 1;
                    }
                }
                MessageType::ATTRIBUTE_INFO => {
                    if record.flags().is_shared() {
                        return Err(Error::EditUnsupported(
                            "a dying object has a shared attribute-info message whose \
                             committed-datatype references cannot be verified",
                        ));
                    }
                    if attribute_info_range.replace(record.body_range()).is_some() {
                        repeated_attribute_info = true;
                    }
                }
                MessageType::NIL
                | MessageType::ATTRIBUTE
                | MessageType::OBJECT_MODIFICATION_TIME_OLD
                | MessageType::OBJECT_HEADER_CONTINUATION
                | MessageType::OBJECT_MODIFICATION_TIME
                | MessageType::OBJECT_REFERENCE_COUNT => {}
                _ => {
                    only_empty_group_messages = false;
                    only_committed_datatype_messages = false;
                }
            }
            pos = record.range().end;
        }

        if !repeated_attribute_info && let Some(attr_info_range) = attribute_info_range {
            self.collect_dense_committed_datatype_refs(
                &region[attr_info_range],
                &mut committed_datatype_refs,
            )?;
        }

        let header_spans = chunks.spans();
        if let Some(sym_range) = symbol_table_range {
            if has_modern_group {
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
                committed_datatype_refs,
            });
        }

        if has_modern_group {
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
                committed_datatype_refs,
            });
        }

        if has_external_storage {
            return Ok(DyingObject {
                spans: Vec::new(),
                child_hard_links: Vec::new(),
                committed_datatype_refs,
            });
        }

        let Some(layout_range) = layout_msg else {
            let is_reclaimable_empty_v2_group = !region.is_v1() && only_empty_group_messages;
            let is_reclaimable_committed_datatype =
                non_shared_datatype_count == 1 && only_committed_datatype_messages;
            let spans = if is_reclaimable_empty_v2_group || is_reclaimable_committed_datatype {
                let mut spans = self.object_header_free_spans(&header_spans)?;
                if let Some(attrs) = self.dense_attribute_storage_spans(region, &header_spans) {
                    spans.extend(attrs);
                }
                spans
            } else {
                Vec::new()
            };
            return Ok(DyingObject {
                spans,
                child_hard_links: Vec::new(),
                committed_datatype_refs,
            });
        };
        let attr_spans = self.dense_attribute_storage_spans(region, &header_spans);

        let Ok(parsed_layout) = DataLayout::decode_prefix(&region[layout_range], widths) else {
            return Ok(DyingObject {
                spans: Vec::new(),
                child_hard_links: Vec::new(),
                committed_datatype_refs,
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
                        committed_datatype_refs,
                    });
                };
                let Ok(dataspace) =
                    Dataspace::from_record(&region[dataspace_range], widths.lengths)
                else {
                    return Ok(DyingObject {
                        spans: Vec::new(),
                        child_hard_links: Vec::new(),
                        committed_datatype_refs,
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
                        committed_datatype_refs,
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
            committed_datatype_refs,
        })
    }

    fn collect_dense_committed_datatype_refs(
        &self,
        info_bytes: &[u8],
        committed_datatype_refs: &mut Vec<PhysicalAddress>,
    ) -> Result<(), Error> {
        let widths = self.context.widths();
        let base = self.context.address_map();
        let Ok(parsed_info) = AttributeInfoMessage::decode_prefix(info_bytes, widths.offsets)
        else {
            return Ok(());
        };
        let info = parsed_info.into_value();
        let Some(heap_addr) = info.fractal_heap_address() else {
            return Ok(());
        };
        let mut dense_refs = Vec::new();
        let mut inspect_error = None;
        let walk_result = attribute::visit_dense_attribute_messages_from_source(
            &self.opened_source().physical_view().stored(),
            AccessMode::ReadWrite,
            &info,
            heap_addr,
            widths,
            None,
            |_| true,
            |data, _creation_index| {
                let result = (|| -> Result<(), FormatError> {
                    if let Some(shared_ref) =
                        AttributeMessage::shared_datatype_reference(data, widths)?
                        && let Some(target) = shared_ref.object_header_address()
                    {
                        if target.is_undefined(widths.offsets) {
                            return Err(FormatError::DefinedAddressIsUndefined {
                                address: target.get(),
                                offset_size: widths.offsets.get(),
                            });
                        }
                        dense_refs.push(base.to_physical(target)?);
                    }
                    Ok(())
                })();
                if let Err(err) = result {
                    inspect_error = Some(err);
                    return Err(FormatError::Internal(
                        "dense attribute inspection stopped on error".into(),
                    ));
                }
                Ok(())
            },
        );
        if let Some(err) = inspect_error {
            return Err(err.into());
        }
        match walk_result {
            Ok(()) => committed_datatype_refs.extend(dense_refs),
            Err(err @ (FormatError::Source(_) | FormatError::UnsupportedSohmReference)) => {
                return Err(err.into());
            }
            Err(_) => {}
        }
        Ok(())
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

    #[cfg(test)]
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
        let split = chunk_index::collect_chunked_storage_spans(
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
    /// On paged files, a nonempty index must have a nonempty chunk data allocation touching either
    /// edge of its enclosing range. Every index allocation must resolve to stored coordinates
    /// outside page zero, where the superblock occupies a metadata page. Adjacency at a page
    /// boundary satisfies the endpoint check.
    ///
    /// [`collect_chunk_index_free_spans`](Self::collect_chunk_index_free_spans) requires this
    /// eligibility result and an independent witness for each contiguous run. Known class evidence
    /// is applied separately.
    ///
    /// An empty index passes this screen. A non-paged file has no restriction on page classes.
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
    /// staged append that keeps the chunk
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
    #[cfg(test)]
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
        ChunkIndexLayout::BTreeV1 { .. }
        | ChunkIndexLayout::SingleChunk { .. }
        | ChunkIndexLayout::Implicit { .. }
        | ChunkIndexLayout::FixedArray { .. }
        | ChunkIndexLayout::ExtensibleArray { .. } => {
            if provably_raw {
                FreeClass::Page(PageType::Raw)
            } else {
                FreeClass::Dead
            }
        }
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

pub(super) fn any_sorted_range_overlaps(sorted_ranges: &[FileRange], range: FileRange) -> bool {
    if range.length() == 0 {
        return false;
    }
    let index = sorted_ranges.partition_point(|span| span.end() <= range.start());
    sorted_ranges
        .get(index)
        .is_some_and(|span| span.overlaps(range))
}

/// Returns whether any byte of `spans`, in stored addresses, lies in page 0 of a paged file.
///
/// Page 0 begins at the base address with the superblock, so it is a metadata page.
///
/// [`WriteEngine::whole_index_is_eligible_for_raw`], whose doc gives the reasoning, screens a chunk
/// index with it, and [`huge_object_free_class`] screens a run of huge objects with it.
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
    #[case::a_single_metadata_and_huge_object_joined_inside_a_page_are_metadata(
        &[(0x1000, 0x100, HEADER), (0x1100, 0x80, HUGE)],
        &[(0x1000, 0x100, META), (0x1100, 0x80, META)],
    )]
    #[case::adjacent_metadata_inside_a_page_leaves_a_boundary_huge_object_dead(
        &[(0x1d00, 0x100, HEADER), (0x1e00, 0x200, INDEX), (0x2000, 0x80, HUGE)],
        &[(0x1d00, 0x100, META), (0x1e00, 0x200, META), (0x2000, 0x80, FreeClass::Dead)],
    )]
    #[case::adjacent_huge_objects_inside_a_page_after_boundary_metadata_are_dead(
        &[(0x1e00, 0x200, INDEX), (0x2000, 0x80, HUGE), (0x2080, 0x80, HUGE)],
        &[(0x1e00, 0x200, META), (0x2000, 0x80, FreeClass::Dead), (0x2080, 0x80, FreeClass::Dead)],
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

    #[rstest]
    #[case::empty_sorted_list(&[], (10, 10), false)]
    #[case::empty_candidate_inside_span(&[(10, 10), (30, 10), (50, 10)], (15, 0), false)]
    #[case::disjoint_before_first(&[(10, 10), (30, 10), (50, 10)], (0, 5), false)]
    #[case::disjoint_between_spans(&[(10, 10), (30, 10), (50, 10)], (22, 6), false)]
    #[case::disjoint_after_last(&[(10, 10), (30, 10), (50, 10)], (70, 10), false)]
    #[case::touching_before_first(&[(10, 10), (30, 10), (50, 10)], (5, 5), false)]
    #[case::touching_after_first(&[(10, 10), (30, 10), (50, 10)], (20, 5), false)]
    #[case::touching_both_sides_of_gap(&[(10, 10), (30, 10), (50, 10)], (20, 10), false)]
    #[case::touching_after_last(&[(10, 10), (30, 10), (50, 10)], (60, 10), false)]
    #[case::partial_overlap_left_of_first(&[(10, 10), (30, 10), (50, 10)], (5, 6), true)]
    #[case::partial_overlap_right_of_first(&[(10, 10), (30, 10), (50, 10)], (19, 6), true)]
    #[case::partial_overlap_left_of_middle(&[(10, 10), (30, 10), (50, 10)], (25, 6), true)]
    #[case::partial_overlap_right_of_middle(&[(10, 10), (30, 10), (50, 10)], (39, 6), true)]
    #[case::partial_overlap_left_of_last(&[(10, 10), (30, 10), (50, 10)], (45, 6), true)]
    #[case::partial_overlap_right_of_last(&[(10, 10), (30, 10), (50, 10)], (59, 6), true)]
    #[case::contained_inside_middle(&[(10, 10), (30, 10), (50, 10)], (32, 4), true)]
    #[case::containing_middle(&[(10, 10), (30, 10), (50, 10)], (25, 20), true)]
    #[case::containing_all_spans(&[(10, 10), (30, 10), (50, 10)], (0, 100), true)]
    #[case::exact_match_first(&[(10, 10), (30, 10), (50, 10)], (10, 10), true)]
    #[case::exact_match_middle(&[(10, 10), (30, 10), (50, 10)], (30, 10), true)]
    #[case::exact_match_last(&[(10, 10), (30, 10), (50, 10)], (50, 10), true)]
    #[case::adjacent_spans_overlap_second(&[(10, 10), (20, 10)], (20, 5), true)]
    #[case::adjacent_spans_straddle_boundary(&[(10, 10), (20, 10)], (19, 2), true)]
    #[case::near_u64_max_overlap(&[(u64::MAX - 20, 10)], (u64::MAX - 15, 10), true)]
    #[case::near_u64_max_touching(&[(u64::MAX - 20, 10)], (u64::MAX - 10, 10), false)]
    fn any_sorted_range_overlaps_checks_sorted_disjoint_ranges(
        #[case] sorted: &[(u64, u64)],
        #[case] candidate: (u64, u64),
        #[case] expected: bool,
    ) {
        let sorted_ranges: Vec<FileRange> = sorted
            .iter()
            .map(|&(start, len)| FileRange::new(PhysicalAddress::new(start), len).unwrap())
            .collect();
        let candidate = FileRange::new(PhysicalAddress::new(candidate.0), candidate.1).unwrap();
        assert_eq!(
            any_sorted_range_overlaps(&sorted_ranges, candidate),
            expected
        );
    }

    #[rstest]
    #[case::empty_slice(&[], 100, true)]
    #[case::disjoint_unsorted_up_to_exact_bound(&[(50, 50), (10, 20), (30, 20)], 100, true)]
    #[case::empty_range_in_bounds(&[(20, 0)], 100, false)]
    #[case::nonempty_range_exceeding_bound(&[(60, 41)], 100, false)]
    #[case::overlapping_ranges(&[(10, 30), (39, 10)], 100, false)]
    #[case::duplicate_ranges(&[(10, 20), (10, 20)], 100, false)]
    fn physical_ranges_disjoint_in_bounds_rejects_empty_out_of_bounds_and_overlapping_ranges(
        #[case] ranges: &[(u64, u64)],
        #[case] length: u64,
        #[case] expected: bool,
    ) {
        let mut ranges: Vec<FileRange> = ranges
            .iter()
            .map(|&(start, len)| FileRange::new(PhysicalAddress::new(start), len).unwrap())
            .collect();
        assert_eq!(
            physical_ranges_disjoint_in_bounds(&mut ranges, length),
            expected
        );
    }

    const HEADER: FractalHeapAllocation = FractalHeapAllocation::Header;
    const DIRECT: FractalHeapAllocation = FractalHeapAllocation::DirectBlock;
    const INDEX: FractalHeapAllocation = FractalHeapAllocation::HugeObjectIndex;
    const HUGE: FractalHeapAllocation = FractalHeapAllocation::HugeObject;
    const META: FreeClass = FreeClass::Page(PageType::Meta);
    const RAW: FreeClass = FreeClass::Page(PageType::Raw);
}

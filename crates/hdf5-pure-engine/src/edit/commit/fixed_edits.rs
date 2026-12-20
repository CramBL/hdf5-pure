use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{DataspaceExt, FileRange};
use hdf5_pure_core::{DecodedRelativeAddress, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private as datatype;
use hdf5_pure_format::__private::{
    AccessMode, AttributeCreationOrderIndex, AttributeInfoMessage, DataLayout,
    DataLayoutInspection, DataspaceRecord, FormatWidths, LayoutVersion, MessageFlags, write,
};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::{AllocationClass, FreeClass, PageType};

use super::fixed_header::{FixedHeaderPhaseOne, FixedHeaderSwitches, LiveWrite};
use super::plan::{InvalidatedAddresses, OverwriteId, OverwritePayloads};
use crate::chunked_write::ChunkedLayout;
use crate::dataset_request::ValueOverwrite;
use crate::edit::WriteEngine;
use crate::edit::attributes::{self, AttrOp, EditedAttrs};
use crate::edit::dataset::{self, ChunkedOverwrite, OverwriteHeaderInspection, OverwriteLayout};
use crate::edit::object_header::fixed_v2::{
    AnchorRetention, PreparedV2HeaderUpdate, V2HeaderUpdatePlan,
};
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::edit::staging::StagedEdits;
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::{OpenedSource, OriginalSource};

pub(super) enum FixedEditRouting {
    FallbackToLegacy,
    FixedHeader(FixedHeaderEditPlan),
}

/// Prepared fixed-header attribute and dataset-overwrite updates for one commit.
pub(super) struct FixedHeaderEditPlan {
    timestamp_update: TimestampUpdate,
    invalidates_heap_provenance: bool,
    objects: Vec<PlannedObjectUpdate>,
}

#[derive(Default)]
struct StagedObjectOps<'a> {
    attr_ops: Vec<&'a AttrOp>,
    writes: Vec<(OverwriteId, &'a ObjectPathBuf, &'a ValueOverwrite)>,
}

struct PlannedChunkedWrite {
    overwrite: ChunkedOverwrite,
    pipeline_message: Option<Vec<u8>>,
    source: OverwriteId,
    deferred: bool,
    old_chunk_spans: Vec<(FileRange, FreeClass)>,
    superseded_paths: Vec<ObjectPathBuf>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "boxing ReadyHeader would add an allocation to single-sector Option A commits, and \
              the size difference stays below clippy's threshold on 32-bit targets"
)]
enum PlannedObjectUpdate {
    DataOnly(ContiguousInPlaceWrite),
    NeedsPlacement(Box<NeedsPlacementUpdate>),
    ReadyHeader {
        prepared: PreparedV2HeaderUpdate,
        contiguous_write: Option<ContiguousInPlaceWrite>,
        old_dense_spans: Vec<(FileRange, FreeClass)>,
    },
}

struct NeedsPlacementUpdate {
    chunks: Vec<OhChunk>,
    base_region: OhRegion,
    attrs: Option<EditedAttrs>,
    write: DeferredHeaderWrite,
    retention: AnchorRetention,
    old_dense_spans: Vec<(FileRange, FreeClass)>,
}

struct ContiguousInPlaceWrite {
    data_addr: PhysicalAddress,
    size: u64,
    source: OverwriteId,
    deferred: bool,
    superseded_paths: Vec<ObjectPathBuf>,
}

enum PlannedDatasetWrite<'a> {
    Chunked {
        write: Box<PlannedChunkedWrite>,
        placeholder: Box<ChunkedLayout<'static>>,
    },
    CompactDeferred {
        source: OverwriteId,
        dry_run_raw: &'a [u8],
        superseded_paths: Vec<ObjectPathBuf>,
    },
    CompactReady(&'a [u8]),
    ContiguousAllocate {
        version: LayoutVersion,
        source: OverwriteId,
        raw_len: u64,
        old_extent: Option<FileRange>,
        superseded_paths: Vec<ObjectPathBuf>,
    },
    ContiguousInPlace(ContiguousInPlaceWrite),
    None,
}

enum DeferredHeaderWrite {
    Chunked(Box<PlannedChunkedWrite>),
    CompactDeferred {
        source: OverwriteId,
        superseded_paths: Vec<ObjectPathBuf>,
    },
    ContiguousAllocate {
        version: LayoutVersion,
        source: OverwriteId,
        old_extent: Option<FileRange>,
        superseded_paths: Vec<ObjectPathBuf>,
    },
    ContiguousInPlace(ContiguousInPlaceWrite),
    None,
}

enum DryRunLayout<'a> {
    Chunked(Box<ChunkedLayout<'static>>),
    Compact(&'a [u8]),
    Contiguous {
        version: LayoutVersion,
        raw_len: u64,
    },
}

impl WriteEngine {
    /// Plans attribute edits and dataset overwrites over fixed-address version 2 object headers.
    pub(super) fn plan_fixed_header_edits(&self) -> Result<FixedEditRouting, Error> {
        let grouped = self.group_staged_ops_by_object()?;
        let widths = self.context.widths();
        let base = self.context.address_map();
        let opened = self.opened_source();
        let timestamp_update = TimestampUpdate::resolved_now();
        let invalidates_heap_provenance = !self.vl_overwrite_heaps.is_empty()
            && self.staged.writes().iter().any(|(_, values)| {
                values.elements_resolved() && datatype::datatype_holds_file_address(&values.dt)
            });

        let mut planned = Vec::with_capacity(grouped.len());
        let mut edited_addresses = Vec::with_capacity(grouped.len());
        let mut removed = Vec::new();

        for (addr, ops) in grouped {
            let chunks = match object_header::read_oh_chunks(&self.image(), addr, base, widths) {
                Ok(chunks) => chunks,
                Err(Error::EditUnsupported(reason))
                    if reason == object_header::VERSION_TWO_REQUIRED =>
                {
                    return Ok(FixedEditRouting::FallbackToLegacy);
                }
                Err(error) => return Err(error),
            };
            let original_region = gather_region_from_chunks(&chunks, widths)?;
            let retention = anchor_retention_for_region(&original_region, widths);

            let planned_write =
                self.plan_dataset_write_for_object(&chunks, &original_region, ops.writes)?;

            let (mut base_region, mut edited_attrs, old_dense_spans) = if !ops.attr_ops.is_empty() {
                let edits = attributes::plan_attr_ops_with_target(
                    &opened,
                    &original_region,
                    &ops.attr_ops,
                    self.libver_target,
                )?;
                let old_dense_spans = if edits.replaces_dense_storage {
                    let header_spans: Vec<FileRange> =
                        chunks.iter().map(|chunk| chunk.span).collect();
                    self.dense_attribute_storage_spans(&original_region, &header_spans)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                removed.extend(old_dense_spans.iter().map(|&(range, _)| range));
                (edits.region, Some(edits.attrs), old_dense_spans)
            } else {
                (original_region, None, Vec::new())
            };

            let timestamps_change =
                timestamp_update.update_prefix(chunks[0].props()) != chunks[0].props();
            let layout_changes = matches!(
                planned_write,
                PlannedDatasetWrite::CompactReady(_)
                    | PlannedDatasetWrite::CompactDeferred { .. }
                    | PlannedDatasetWrite::ContiguousAllocate { .. }
                    | PlannedDatasetWrite::Chunked { .. }
            );
            let needs_header_update = edited_attrs.is_some() || layout_changes || timestamps_change;

            if !needs_header_update {
                if let PlannedDatasetWrite::ContiguousInPlace(write) = planned_write {
                    planned.push(PlannedObjectUpdate::DataOnly(write));
                }
                continue;
            }

            let mut ready_contiguous = None;
            let mut dry_run_placeholder: Option<DryRunLayout<'_>> = None;
            let deferred_write = match planned_write {
                PlannedDatasetWrite::None => DeferredHeaderWrite::None,
                PlannedDatasetWrite::CompactReady(raw) => {
                    base_region = object_header::rebuild_compact_layout_region(&base_region, raw)?;
                    DeferredHeaderWrite::None
                }
                PlannedDatasetWrite::CompactDeferred {
                    source,
                    dry_run_raw,
                    superseded_paths,
                } => {
                    let _ =
                        object_header::rebuild_compact_layout_region(&base_region, dry_run_raw)?;
                    dry_run_placeholder = Some(DryRunLayout::Compact(dry_run_raw));
                    DeferredHeaderWrite::CompactDeferred {
                        source,
                        superseded_paths,
                    }
                }
                PlannedDatasetWrite::ContiguousInPlace(write) => {
                    ready_contiguous = Some(write);
                    DeferredHeaderWrite::None
                }
                PlannedDatasetWrite::ContiguousAllocate {
                    version,
                    source,
                    raw_len,
                    old_extent,
                    superseded_paths,
                } => {
                    removed.extend(old_extent);
                    dry_run_placeholder = Some(DryRunLayout::Contiguous { version, raw_len });
                    DeferredHeaderWrite::ContiguousAllocate {
                        version,
                        source,
                        old_extent,
                        superseded_paths,
                    }
                }
                PlannedDatasetWrite::Chunked { write, placeholder } => {
                    removed.extend(write.old_chunk_spans.iter().map(|&(range, _)| range));
                    dry_run_placeholder = Some(DryRunLayout::Chunked(placeholder));
                    DeferredHeaderWrite::Chunked(write)
                }
            };

            let has_attr_edits = edited_attrs.is_some();
            let attrs_need_placement = match edited_attrs.take() {
                None => None,
                Some(EditedAttrs::Compact) => None,
                Some(EditedAttrs::RebuildCompact(compact)) => match compact.into_ready_records() {
                    Ok(records) => {
                        base_region.push_bytes(&records);
                        None
                    }
                    Err(compact) => Some(EditedAttrs::RebuildCompact(compact)),
                },
                Some(EditedAttrs::Dense(dense)) => Some(EditedAttrs::Dense(dense)),
            };

            let write_needs_placement = !matches!(deferred_write, DeferredHeaderWrite::None);
            let update = if !write_needs_placement && attrs_need_placement.is_none() {
                let Some(prepared) = plan_ready_header(
                    &chunks,
                    base_region,
                    has_attr_edits,
                    retention,
                    timestamp_update,
                    &mut removed,
                )?
                else {
                    return Ok(FixedEditRouting::FallbackToLegacy);
                };
                PlannedObjectUpdate::ReadyHeader {
                    prepared,
                    contiguous_write: ready_contiguous,
                    old_dense_spans,
                }
            } else {
                let mut dry_run = base_region.clone();
                match dry_run_placeholder {
                    Some(DryRunLayout::Compact(raw)) => {
                        dry_run = object_header::rebuild_compact_layout_region(&dry_run, raw)?;
                    }
                    Some(DryRunLayout::Contiguous { version, raw_len }) => {
                        let stored = (raw_len > 0).then_some(RelativeAddress::ZERO);
                        let layout =
                            write::DataLayout::contiguous(version, stored, raw_len, widths)?;
                        let splice = dry_run.splice_first(MessageType::DATA_LAYOUT)?.ok_or(
                            Error::EditUnsupported("contiguous dataset header has no data layout"),
                        )?;
                        dry_run = dry_run.with_bytes(splice.replace_typed_body(layout)?);
                    }
                    Some(DryRunLayout::Chunked(placeholder)) => {
                        dry_run =
                            dataset::replace_layout_message(&dry_run, placeholder.as_prepared())?;
                    }
                    None => {}
                }
                match &attrs_need_placement {
                    Some(EditedAttrs::RebuildCompact(compact)) => {
                        dry_run.push_bytes(compact.records());
                    }
                    Some(EditedAttrs::Dense(_)) => {
                        dry_run.push_message(
                            placeholder_dense_attribute_info(&dry_run)?,
                            MessageFlags::NONE,
                            0,
                        )?;
                    }
                    Some(EditedAttrs::Compact) | None => {}
                }
                if plan_ready_header(
                    &chunks,
                    dry_run,
                    has_attr_edits,
                    retention,
                    timestamp_update,
                    &mut removed,
                )?
                .is_none()
                {
                    return Ok(FixedEditRouting::FallbackToLegacy);
                }

                let final_write = match (deferred_write, ready_contiguous) {
                    (DeferredHeaderWrite::None, Some(contiguous)) => {
                        DeferredHeaderWrite::ContiguousInPlace(contiguous)
                    }
                    (deferred, _) => deferred,
                };
                let final_attrs = match attrs_need_placement {
                    Some(attrs) => Some(attrs),
                    None if has_attr_edits => Some(EditedAttrs::Compact),
                    None => None,
                };
                PlannedObjectUpdate::NeedsPlacement(Box::new(NeedsPlacementUpdate {
                    chunks,
                    base_region,
                    attrs: final_attrs,
                    write: final_write,
                    retention,
                    old_dense_spans,
                }))
            };

            edited_addresses.push(addr);
            planned.push(update);
        }

        let mut invalidated = InvalidatedAddresses {
            removed,
            moved: Vec::new(),
            base,
        };
        for (_, values) in self.staged.writes() {
            crate::edit::screen_resolved_references(&values.dt, values.raw(), &invalidated)?;
        }
        invalidated.moved = edited_addresses;
        self.screen_shared_message_index(&invalidated)?;

        Ok(FixedEditRouting::FixedHeader(FixedHeaderEditPlan {
            timestamp_update,
            invalidates_heap_provenance,
            objects: planned,
        }))
    }

    /// Applies a planned fixed-header commit in ordered phases.
    pub(super) fn commit_fixed_header_edits(
        &mut self,
        plan: FixedHeaderEditPlan,
        staged: StagedEdits,
    ) -> Result<(), Error> {
        let FixedHeaderEditPlan {
            timestamp_update,
            invalidates_heap_provenance,
            objects,
        } = plan;
        let mut overwrites = OverwritePayloads::new(staged.into_writes());
        let pre_phase_one_len = self.image.len();
        self.execute_fixed_header_commit_prepared(|phase_one| {
            if invalidates_heap_provenance {
                phase_one.engine_mut().vl_overwrite_heaps.clear();
            }
            let mut switches = FixedHeaderSwitches::default();
            for object in objects {
                match object {
                    PlannedObjectUpdate::DataOnly(write) => {
                        queue_contiguous_in_place_write(
                            phase_one,
                            &mut overwrites,
                            write,
                            &mut switches,
                        )?;
                    }
                    PlannedObjectUpdate::ReadyHeader {
                        prepared,
                        contiguous_write,
                        old_dense_spans,
                    } => {
                        if let Some(write) = contiguous_write {
                            queue_contiguous_in_place_write(
                                phase_one,
                                &mut overwrites,
                                write,
                                &mut switches,
                            )?;
                        }
                        prepared
                            .write_phase_one(phase_one)?
                            .extend_switches(&mut switches);
                        switches.freed.extend(old_dense_spans);
                    }
                    PlannedObjectUpdate::NeedsPlacement(update) => {
                        let NeedsPlacementUpdate {
                            chunks,
                            mut base_region,
                            attrs,
                            write,
                            retention,
                            old_dense_spans,
                        } = *update;
                        match write {
                            DeferredHeaderWrite::None => {}
                            DeferredHeaderWrite::ContiguousInPlace(contiguous) => {
                                queue_contiguous_in_place_write(
                                    phase_one,
                                    &mut overwrites,
                                    contiguous,
                                    &mut switches,
                                )?;
                            }
                            DeferredHeaderWrite::CompactDeferred {
                                source,
                                superseded_paths,
                            } => {
                                let engine = phase_one.engine_mut();
                                retire_superseded_vl_paths(engine, &superseded_paths);
                                let raw =
                                    engine.resolve_overwrite_bytes(overwrites.take(source))?;
                                base_region = object_header::rebuild_compact_layout_region(
                                    &base_region,
                                    &raw,
                                )?;
                            }
                            DeferredHeaderWrite::ContiguousAllocate {
                                version,
                                source,
                                old_extent,
                                superseded_paths,
                            } => {
                                let engine = phase_one.engine_mut();
                                retire_superseded_vl_paths(engine, &superseded_paths);
                                let raw =
                                    engine.resolve_overwrite_bytes(overwrites.take(source))?;
                                let stored_addr = if raw.is_empty() {
                                    None
                                } else {
                                    let new_data_addr =
                                        engine.alloc_or_append_typed(&raw, AllocationClass::Raw)?;
                                    Some(
                                        engine
                                            .context
                                            .address_map()
                                            .to_stored(PhysicalAddress::new(new_data_addr))?,
                                    )
                                };
                                let layout = write::DataLayout::contiguous(
                                    version,
                                    stored_addr,
                                    raw.len() as u64,
                                    base_region.widths(),
                                )?;
                                let splice = base_region
                                    .splice_first(MessageType::DATA_LAYOUT)?
                                    .ok_or(Error::EditUnsupported(
                                        "contiguous dataset header has no data layout",
                                    ))?;
                                base_region =
                                    base_region.with_bytes(splice.replace_typed_body(layout)?);
                                if let Some(extent) = old_extent {
                                    switches
                                        .freed
                                        .push((extent, FreeClass::Page(PageType::Raw)));
                                }
                            }
                            DeferredHeaderWrite::Chunked(chunked) => {
                                let PlannedChunkedWrite {
                                    overwrite,
                                    pipeline_message,
                                    source,
                                    deferred,
                                    old_chunk_spans,
                                    superseded_paths,
                                } = *chunked;
                                let engine = phase_one.engine_mut();
                                let raw = if deferred {
                                    retire_superseded_vl_paths(engine, &superseded_paths);
                                    engine.resolve_overwrite_bytes(overwrites.take(source))?
                                } else {
                                    overwrites.take(source).into_prepared()?
                                };
                                let encoded = overwrite.prepare_chunks(&raw)?;
                                drop(raw);
                                let layout = engine.place_chunked_overwrite_layout(
                                    &overwrite,
                                    pipeline_message.as_deref(),
                                    &encoded,
                                )?;
                                drop(encoded);
                                base_region = dataset::replace_layout_message(
                                    &base_region,
                                    layout.as_prepared(),
                                )?;
                                switches.freed.extend(old_chunk_spans);
                            }
                        }

                        if let Some(attrs) = attrs {
                            let engine = phase_one.engine_mut();
                            engine.place_edited_attrs(&mut base_region, attrs)?;
                            attributes::ensure_attribute_info(&mut base_region)?;
                        }
                        let prepared = match V2HeaderUpdatePlan::plan(
                            &chunks,
                            &base_region,
                            retention,
                            timestamp_update,
                        )? {
                            V2HeaderUpdatePlan::Ready(prepared) => prepared,
                            V2HeaderUpdatePlan::UndersizedFirstBlock { .. } => {
                                return Err(FormatError::Internal(
                                    "placed object header unexpectedly requires relocating an \
                                     undersized first block"
                                        .into(),
                                )
                                .into());
                            }
                        };
                        prepared
                            .write_phase_one(phase_one)?
                            .extend_switches(&mut switches);
                        switches.freed.extend(old_dense_spans);
                    }
                }
            }
            if !phase_one.engine().superseded_heaps.is_empty() {
                let engine = phase_one.engine_mut();
                switches.freed.extend(
                    engine
                        .superseded_heaps
                        .drain(..)
                        .map(|range| (range, FreeClass::Page(PageType::Raw))),
                );
            }
            crate::edit::retain_disjoint_in_bounds(&mut switches.freed, pre_phase_one_len);
            Ok(switches)
        })
    }

    fn plan_dataset_write_for_object<'a>(
        &self,
        chunks: &[OhChunk],
        original_region: &OhRegion,
        mut writes: Vec<(OverwriteId, &'a ObjectPathBuf, &'a ValueOverwrite)>,
    ) -> Result<PlannedDatasetWrite<'a>, Error> {
        let Some((last_id, last_path, last_values)) = writes.pop() else {
            return Ok(PlannedDatasetWrite::None);
        };
        let widths = self.context.widths();
        let base = self.context.address_map();
        let inspection = OverwriteHeaderInspection::parse(original_region, widths)?;
        for (_, _, values) in &writes {
            inspection.require_compatible(values)?;
        }
        inspection.require_compatible(last_values)?;
        let superseded_paths: Vec<ObjectPathBuf> = writes
            .into_iter()
            .filter(|(_, path, _)| *path != last_path)
            .map(|(_, path, _)| path.clone())
            .collect();

        let (version, decoded_layout) = inspection.decode_layout(original_region, widths)?;
        match decoded_layout {
            OverwriteLayout::Compact => {
                if last_values.elements_resolved() {
                    Ok(PlannedDatasetWrite::CompactReady(last_values.raw()))
                } else {
                    Ok(PlannedDatasetWrite::CompactDeferred {
                        source: last_id,
                        dry_run_raw: last_values.raw(),
                        superseded_paths,
                    })
                }
            }
            OverwriteLayout::Contiguous {
                address: data_addr,
                size: data_size,
            } => {
                let same_length_addr = data_addr.and_then(|stored| {
                    if data_size != last_values.raw().len() as u64 {
                        return None;
                    }
                    let start = base.to_physical(stored).ok()?;
                    start
                        .checked_add(data_size)
                        .is_ok_and(|end| end.get() <= self.image.len())
                        .then_some(start)
                });
                if let Some(data_addr) = same_length_addr {
                    return Ok(PlannedDatasetWrite::ContiguousInPlace(
                        ContiguousInPlaceWrite {
                            data_addr,
                            size: data_size,
                            source: last_id,
                            deferred: !last_values.elements_resolved(),
                            superseded_paths,
                        },
                    ));
                }

                let old_extent = data_addr
                    .filter(|_| data_size > 0)
                    .map(|address| FileRange::new(base.to_physical(address)?, data_size))
                    .transpose()?
                    .filter(|extent| {
                        extent.end().get() <= self.image.len()
                            && !chunks.iter().any(|chunk| chunk.span.overlaps(*extent))
                    });
                Ok(PlannedDatasetWrite::ContiguousAllocate {
                    version,
                    source: last_id,
                    raw_len: last_values.raw().len() as u64,
                    old_extent,
                    superseded_paths,
                })
            }
            OverwriteLayout::Chunked(dl) => {
                let (overwrite, pipeline_message) =
                    inspection.prepare_chunked(original_region, &dl, &last_values.dt, widths)?;
                if let Some(target) = self.libver_target
                    && version == LayoutVersion::Three
                {
                    target.require_chunked_storage()?;
                }
                if inspection.dataspace().dimensions().contains(&0) {
                    return Ok(PlannedDatasetWrite::None);
                }

                let placeholder =
                    overwrite.placeholder_layout(widths, pipeline_message.is_some())?;
                let old_chunk_spans = self
                    .chunked_storage_spans_for_layout(&dl, inspection.dataspace())
                    .filter(|spans| {
                        spans.iter().all(|(range, _)| {
                            !chunks.iter().any(|chunk| chunk.span.overlaps(*range))
                        })
                    })
                    .unwrap_or_default();

                Ok(PlannedDatasetWrite::Chunked {
                    write: Box::new(PlannedChunkedWrite {
                        overwrite,
                        pipeline_message,
                        source: last_id,
                        deferred: !last_values.elements_resolved(),
                        old_chunk_spans,
                        superseded_paths,
                    }),
                    placeholder: Box::new(placeholder),
                })
            }
        }
    }

    fn group_staged_ops_by_object(
        &self,
    ) -> Result<BTreeMap<PhysicalAddress, StagedObjectOps<'_>>, Error> {
        for (path, _) in self.staged.dataset_attrs() {
            if path.is_empty() {
                return Err(Error::EditUnsupported(
                    "cannot set a dataset attribute on the root group; use set_group_attr",
                ));
            }
        }
        for (path, _) in self.staged.writes() {
            if path.split_leaf().is_none() {
                return Err(Error::EditUnsupported("cannot overwrite the root group"));
            }
        }

        let opened = self.opened_source();
        let superblock = self.context.superblock();
        let widths = self.context.widths();
        let mut path_addresses: BTreeMap<&ObjectPathBuf, PhysicalAddress> = BTreeMap::new();
        let mut grouped: BTreeMap<PhysicalAddress, StagedObjectOps<'_>> = BTreeMap::new();

        for (path, op) in self
            .staged
            .group_attrs()
            .iter()
            .chain(self.staged.dataset_attrs().iter())
        {
            let addr = resolve_cached_path(&mut path_addresses, path, &opened, superblock, widths)?;
            grouped.entry(addr).or_default().attr_ops.push(op);
        }

        for (index, (path, values)) in self.staged.writes().iter().enumerate() {
            let addr = resolve_cached_path(&mut path_addresses, path, &opened, superblock, widths)?;
            grouped
                .entry(addr)
                .or_default()
                .writes
                .push((OverwriteId::new(index), path, values));
        }

        Ok(grouped)
    }
}

fn queue_contiguous_in_place_write(
    phase_one: &mut FixedHeaderPhaseOne<'_>,
    overwrites: &mut OverwritePayloads,
    write: ContiguousInPlaceWrite,
    switches: &mut FixedHeaderSwitches,
) -> Result<(), Error> {
    let ContiguousInPlaceWrite {
        data_addr,
        size,
        source,
        deferred,
        superseded_paths,
    } = write;
    if size == 0 {
        return Ok(());
    }
    let raw = if deferred {
        let engine = phase_one.engine_mut();
        retire_superseded_vl_paths(engine, &superseded_paths);
        engine.resolve_overwrite_bytes(overwrites.take(source))?
    } else {
        overwrites.take(source).into_prepared()?
    };
    switches
        .object_and_link_switches
        .push(LiveWrite::new(data_addr, raw)?);
    Ok(())
}

fn retire_superseded_vl_paths(engine: &mut WriteEngine, paths: &[ObjectPathBuf]) {
    for path in paths {
        if let Some(ranges) = engine.vl_overwrite_heaps.remove(path) {
            engine.superseded_heaps.extend(ranges);
        }
    }
}

fn resolve_cached_path<'a>(
    cache: &mut BTreeMap<&'a ObjectPathBuf, PhysicalAddress>,
    path: &'a ObjectPathBuf,
    opened: &OpenedSource<'_>,
    superblock: &hdf5_pure_core::Superblock,
    widths: FormatWidths,
) -> Result<PhysicalAddress, Error> {
    if let Some(&addr) = cache.get(path) {
        return Ok(addr);
    }
    let physical = opened.physical_view();
    let resolved = match physical.resident() {
        Some(bytes) => group_v2::resolve_path_any_from_bytes(
            bytes,
            AccessMode::ReadWrite,
            superblock,
            widths,
            &path.as_path(),
        ),
        None => {
            group_v2::resolve_path_any(physical, AccessMode::ReadWrite, superblock, &path.as_path())
        }
    }?;
    let addr = PhysicalAddress::new(resolved);
    cache.insert(path, addr);
    Ok(addr)
}

fn gather_region_from_chunks(chunks: &[OhChunk], widths: FormatWidths) -> Result<OhRegion, Error> {
    let root = chunks
        .first()
        .ok_or_else(|| FormatError::Internal("object header has no root chunk".into()))?;
    let mut region = OhRegion::empty(widths, root.props());
    for chunk in chunks {
        let (bytes, mut position) = chunk.message_region();
        while let Some(record) = chunk.next_record(position)? {
            let range = record.range();
            if record.msg_type() != MessageType::OBJECT_HEADER_CONTINUATION {
                region.push_bytes(&bytes[range.clone()]);
            }
            position = range.end;
        }
    }
    Ok(region)
}

fn anchor_retention_for_region(region: &OhRegion, widths: FormatWidths) -> AnchorRetention {
    let mut extensible_dataspace = false;
    let mut chunked_layout = false;
    let mut seen_dataspace = false;
    let mut seen_layout = false;
    let mut position = 0;

    while let Ok(Some(record)) = region.next_record(position) {
        position = record.range().end;
        match record.msg_type() {
            MessageType::DATASPACE if !seen_dataspace => {
                seen_dataspace = true;
                if !record.flags().is_shared()
                    && let Ok(parsed) =
                        DataspaceRecord::decode(record.body_with_origin(), widths.lengths)
                {
                    extensible_dataspace = parsed.shape().extensible_max_dimensions().is_some();
                }
            }
            MessageType::DATA_LAYOUT if !seen_layout => {
                seen_layout = true;
                if !record.flags().is_shared()
                    && let Ok(DataLayoutInspection::Complete(parsed)) =
                        DataLayout::inspect_prefix(record.body(), widths)
                {
                    chunked_layout = matches!(
                        parsed.into_value().into_layout(),
                        DataLayout::Chunked { .. }
                    );
                }
            }
            _ => {}
        }
        if seen_dataspace && seen_layout {
            break;
        }
    }

    if extensible_dataspace && chunked_layout {
        AnchorRetention::FirstMessage(MessageType::DATASPACE)
    } else {
        AnchorRetention::None
    }
}

fn placeholder_dense_attribute_info(
    region: &OhRegion,
) -> Result<AttributeInfoMessage, FormatError> {
    let layout = region.layout();
    let tracked = layout.tracks_creation_order();
    let max_creation_index = tracked.then_some(0);
    let creation_order_index = if tracked && layout.indexes_creation_order() {
        AttributeCreationOrderIndex::Defined(RelativeAddress::ZERO)
    } else {
        AttributeCreationOrderIndex::Absent
    };
    AttributeInfoMessage::new(
        region.widths().offsets,
        max_creation_index,
        DecodedRelativeAddress::Defined(RelativeAddress::ZERO),
        DecodedRelativeAddress::Defined(RelativeAddress::ZERO),
        creation_order_index,
    )
}

fn plan_ready_header(
    chunks: &[OhChunk],
    mut region: OhRegion,
    ensure_attr_info: bool,
    retention: AnchorRetention,
    timestamp_update: TimestampUpdate,
    removed: &mut Vec<FileRange>,
) -> Result<Option<PreparedV2HeaderUpdate>, Error> {
    if ensure_attr_info {
        attributes::ensure_attribute_info(&mut region)?;
    }
    let V2HeaderUpdatePlan::Ready(prepared) =
        V2HeaderUpdatePlan::plan(chunks, &region, retention, timestamp_update)?
    else {
        return Ok(None);
    };
    collect_superseded_header_spans(&prepared, removed);
    Ok(Some(prepared))
}

fn collect_superseded_header_spans(
    prepared: &PreparedV2HeaderUpdate,
    removed: &mut Vec<FileRange>,
) {
    if let PreparedV2HeaderUpdate::AnchorSwitch(plan) = prepared {
        removed.extend(plan.superseded_continuations().iter().copied());
        removed.extend(plan.reclaimed_tail());
    }
}

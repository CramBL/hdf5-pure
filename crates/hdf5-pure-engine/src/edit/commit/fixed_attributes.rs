use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{DataspaceExt, FileRange};
use hdf5_pure_core::{DecodedRelativeAddress, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    AccessMode, AttributeCreationOrderIndex, AttributeInfoMessage, DataLayout,
    DataLayoutInspection, DataspaceRecord, FormatWidths, MessageFlags,
};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::FreeClass;

use super::fixed_header::FixedHeaderSwitches;
use super::plan::InvalidatedAddresses;
use crate::edit::WriteEngine;
use crate::edit::attributes::{self, AttrOp, EditedAttrs};
use crate::edit::object_header::fixed_v2::{
    AnchorRetention, PreparedV2HeaderUpdate, V2HeaderUpdatePlan,
};
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::OriginalSource;

pub(super) enum FixedAttributeRouting {
    FallbackToLegacy,
    FixedHeader(FixedHeaderAttributePlan),
}

pub(super) struct FixedHeaderAttributePlan {
    timestamp_update: TimestampUpdate,
    objects: Vec<PlannedObjectAttrUpdate>,
}

enum PlannedObjectAttrUpdate {
    NeedsPlacement {
        chunks: Vec<OhChunk>,
        base_region: OhRegion,
        attrs: EditedAttrs,
        retention: AnchorRetention,
        old_dense_spans: Vec<(FileRange, FreeClass)>,
    },
    Ready {
        prepared: PreparedV2HeaderUpdate,
        old_dense_spans: Vec<(FileRange, FreeClass)>,
    },
}

impl WriteEngine {
    /// Plans an attribute-only commit for version 2 object headers, or requests legacy fallback.
    pub(super) fn plan_fixed_header_attributes(&self) -> Result<FixedAttributeRouting, Error> {
        let grouped = self.group_staged_attribute_ops_by_object()?;
        let widths = self.context.widths();
        let base = self.context.address_map();
        let opened = self.opened_source();
        let timestamp_update = TimestampUpdate::resolved_now();

        let mut planned = Vec::with_capacity(grouped.len());
        let mut edited_addresses = Vec::with_capacity(grouped.len());
        let mut removed = Vec::new();

        for (addr, ops) in grouped {
            let chunks = match object_header::read_oh_chunks(&self.image(), addr, base, widths) {
                Ok(chunks) => chunks,
                Err(Error::EditUnsupported(reason))
                    if reason == object_header::VERSION_TWO_REQUIRED =>
                {
                    return Ok(FixedAttributeRouting::FallbackToLegacy);
                }
                Err(error) => return Err(error),
            };
            let original_region = gather_region_from_chunks(&chunks, widths)?;
            let edits = attributes::plan_attr_ops_with_target(
                &opened,
                &original_region,
                &ops,
                self.libver_target,
            )?;
            let retention = anchor_retention_for_region(&original_region, widths);
            let old_dense_spans = if edits.replaces_dense_storage {
                let header_spans: Vec<FileRange> = chunks.iter().map(|chunk| chunk.span).collect();
                self.dense_attribute_storage_spans(&original_region, &header_spans)
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            removed.extend(old_dense_spans.iter().map(|&(range, _)| range));

            let update = match edits.attrs {
                EditedAttrs::Compact => {
                    let Some(prepared) = plan_ready_header(
                        &chunks,
                        edits.region,
                        retention,
                        timestamp_update,
                        &mut removed,
                    )?
                    else {
                        return Ok(FixedAttributeRouting::FallbackToLegacy);
                    };
                    PlannedObjectAttrUpdate::Ready {
                        prepared,
                        old_dense_spans,
                    }
                }
                EditedAttrs::RebuildCompact(compact) => match compact.into_ready_records() {
                    Ok(records) => {
                        let mut updated_region = edits.region;
                        updated_region.push_bytes(&records);
                        let Some(prepared) = plan_ready_header(
                            &chunks,
                            updated_region,
                            retention,
                            timestamp_update,
                            &mut removed,
                        )?
                        else {
                            return Ok(FixedAttributeRouting::FallbackToLegacy);
                        };
                        PlannedObjectAttrUpdate::Ready {
                            prepared,
                            old_dense_spans,
                        }
                    }
                    Err(compact) => {
                        let mut dry_run = edits.region.clone();
                        dry_run.push_bytes(compact.records());
                        if plan_ready_header(
                            &chunks,
                            dry_run,
                            retention,
                            timestamp_update,
                            &mut removed,
                        )?
                        .is_none()
                        {
                            return Ok(FixedAttributeRouting::FallbackToLegacy);
                        }
                        PlannedObjectAttrUpdate::NeedsPlacement {
                            chunks,
                            base_region: edits.region,
                            attrs: EditedAttrs::RebuildCompact(compact),
                            retention,
                            old_dense_spans,
                        }
                    }
                },
                EditedAttrs::Dense(dense) => {
                    let mut dry_run = edits.region.clone();
                    dry_run.push_message(
                        placeholder_dense_attribute_info(&dry_run)?,
                        MessageFlags::NONE,
                        0,
                    )?;
                    if plan_ready_header(
                        &chunks,
                        dry_run,
                        retention,
                        timestamp_update,
                        &mut removed,
                    )?
                    .is_none()
                    {
                        return Ok(FixedAttributeRouting::FallbackToLegacy);
                    }
                    PlannedObjectAttrUpdate::NeedsPlacement {
                        chunks,
                        base_region: edits.region,
                        attrs: EditedAttrs::Dense(dense),
                        retention,
                        old_dense_spans,
                    }
                }
            };

            edited_addresses.push(addr);
            planned.push(update);
        }

        let invalidated = InvalidatedAddresses {
            removed,
            moved: edited_addresses,
            base,
        };
        self.screen_shared_message_index(&invalidated)?;

        Ok(FixedAttributeRouting::FixedHeader(
            FixedHeaderAttributePlan {
                timestamp_update,
                objects: planned,
            },
        ))
    }

    pub(super) fn commit_fixed_header_attributes(
        &mut self,
        plan: FixedHeaderAttributePlan,
    ) -> Result<(), Error> {
        let FixedHeaderAttributePlan {
            timestamp_update,
            objects,
        } = plan;
        self.execute_fixed_header_commit_prepared(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            for object in objects {
                match object {
                    PlannedObjectAttrUpdate::Ready {
                        prepared,
                        old_dense_spans,
                    } => {
                        prepared
                            .write_phase_one(phase_one)?
                            .extend_switches(&mut switches);
                        switches.freed.extend(old_dense_spans);
                    }
                    PlannedObjectAttrUpdate::NeedsPlacement {
                        chunks,
                        mut base_region,
                        attrs,
                        retention,
                        old_dense_spans,
                    } => {
                        let engine = phase_one.engine_mut();
                        engine.place_edited_attrs(&mut base_region, attrs)?;
                        attributes::ensure_attribute_info(&mut base_region)?;
                        let prepared = match V2HeaderUpdatePlan::plan(
                            &chunks,
                            &base_region,
                            retention,
                            timestamp_update,
                        )? {
                            V2HeaderUpdatePlan::Ready(prepared) => prepared,
                            V2HeaderUpdatePlan::UndersizedFirstBlock { .. } => {
                                return Err(FormatError::Internal(
                                    "placed attribute header unexpectedly requires relocating an \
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
            let image_len = phase_one.engine().image.len();
            crate::edit::retain_disjoint_in_bounds(&mut switches.freed, image_len);
            Ok(switches)
        })
    }

    fn group_staged_attribute_ops_by_object(
        &self,
    ) -> Result<BTreeMap<PhysicalAddress, Vec<&AttrOp>>, Error> {
        for (path, _) in self.staged.dataset_attrs() {
            if path.is_empty() {
                return Err(Error::EditUnsupported(
                    "cannot set a dataset attribute on the root group; use set_group_attr",
                ));
            }
        }

        let opened = self.opened_source();
        let physical = opened.physical_view();
        let superblock = self.context.superblock();
        let widths = self.context.widths();
        let mut path_addresses: BTreeMap<&ObjectPathBuf, PhysicalAddress> = BTreeMap::new();
        let mut grouped: BTreeMap<PhysicalAddress, Vec<&AttrOp>> = BTreeMap::new();

        for (path, op) in self
            .staged
            .group_attrs()
            .iter()
            .chain(self.staged.dataset_attrs().iter())
        {
            let addr = match path_addresses.get(path) {
                Some(&addr) => addr,
                None => {
                    let resolved = match physical.resident() {
                        Some(bytes) => group_v2::resolve_path_any_from_bytes(
                            bytes,
                            AccessMode::ReadWrite,
                            superblock,
                            widths,
                            &path.as_path(),
                        ),
                        None => group_v2::resolve_path_any(
                            physical,
                            AccessMode::ReadWrite,
                            superblock,
                            &path.as_path(),
                        ),
                    }?;
                    let addr = PhysicalAddress::new(resolved);
                    path_addresses.insert(path, addr);
                    addr
                }
            };
            grouped.entry(addr).or_default().push(op);
        }

        Ok(grouped)
    }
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

/// Retains the dataspace message in chunk 0 when the region describes an extensible chunked dataset.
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

/// Builds a placeholder dense Attribute Info message for sizing an anchor switch before heap placement.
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

/// Appends compact Attribute Info metadata if absent and plans a ready version 2 header update.
fn plan_ready_header(
    chunks: &[OhChunk],
    mut region: OhRegion,
    retention: AnchorRetention,
    timestamp_update: TimestampUpdate,
    removed: &mut Vec<FileRange>,
) -> Result<Option<PreparedV2HeaderUpdate>, Error> {
    attributes::ensure_attribute_info(&mut region)?;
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

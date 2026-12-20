use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{Dataspace, MessageType, PhysicalAddress};
use hdf5_pure_format::__private::{DataLayout, DataspaceFormatExt};
use hdf5_pure_space::__private::{FreeClass, PageType};

use crate::edit::WriteEngine;
use crate::edit::group;
use crate::edit::group_links;
use crate::edit::object_header::fixed_v2_counts::V2ReferenceCountError;
use crate::edit::object_header::{OhChunk, OhRegion, reference_count};
use crate::edit::staging::StagedEdits;
use crate::error::Error;
use crate::object_path::ObjectPathBuf;

pub(super) enum DyingTargetClassification {
    FallbackToLegacy,
    Leaf(Vec<(FileRange, FreeClass)>),
}

pub(super) fn validate_replacement_conflicts(
    staged: &StagedEdits,
    new_groups: &BTreeSet<ObjectPathBuf>,
    add_targets: &[ObjectPathBuf],
) -> Result<(), Error> {
    let delete_targets = staged.deletes();
    for (i, deleted) in delete_targets.iter().enumerate() {
        if deleted.split_leaf().is_none() {
            return Err(Error::EditUnsupported("cannot delete the root group"));
        }
        for (j, other) in delete_targets.iter().enumerate() {
            if i != j && other.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "overlapping deletions in one commit; delete the common parent only",
                ));
            }
        }
    }

    for deleted in delete_targets {
        for path in staged.groups() {
            for len in 1..path.len() {
                let ancestor = path.prefix(len);
                if ancestor.starts_with(deleted) && !new_groups.contains(&ancestor) {
                    return Err(Error::EditUnsupported(
                        "a staged edit names a group at or under a replaced path that this \
                         commit does not itself create; create it in the same commit, or use \
                         separate commits",
                    ));
                }
            }
        }
        for (parent, _) in staged.datasets() {
            for len in 1..=parent.len() {
                let ancestor = parent.prefix(len);
                if ancestor.starts_with(deleted) && !new_groups.contains(&ancestor) {
                    return Err(Error::EditUnsupported(
                        "a staged edit names a group at or under a replaced path that this \
                         commit does not itself create; create it in the same commit, or use \
                         separate commits",
                    ));
                }
            }
        }
        for (path, _) in staged.group_attrs() {
            for len in 1..=path.len() {
                let ancestor = path.prefix(len);
                if ancestor.starts_with(deleted) && !new_groups.contains(&ancestor) {
                    return Err(Error::EditUnsupported(
                        "a staged edit names a group at or under a replaced path that this \
                         commit does not itself create; create it in the same commit, or use \
                         separate commits",
                    ));
                }
            }
        }
        for added in add_targets {
            if added.starts_with(deleted) {
                continue;
            }
            if deleted.starts_with(added) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps an addition in the same commit; \
                     replace the path instead, or use separate commits",
                ));
            }
        }
        for entry in staged.writes() {
            if entry.path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit; use separate commits",
                ));
            }
        }
        for entry in staged.appends() {
            if !entry.op.raw().is_empty() && entry.path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit; use separate commits",
                ));
            }
        }
        for (path, _) in staged.dataset_attrs() {
            if path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit; use separate commits",
                ));
            }
        }
    }

    Ok(())
}

pub(super) fn require_single_link_for_relocation(chunks: &[OhChunk]) -> Result<(), Error> {
    let stored =
        reference_count::reference_count_in_chunks(chunks).map_err(V2ReferenceCountError::from)?;
    if stored == 0 {
        return Err(V2ReferenceCountError::ZeroStoredCount.into());
    }
    if stored > 1 {
        return Err(Error::EditUnsupported(
            "cannot relocate an undersized object header with multiple hard links",
        ));
    }
    Ok(())
}

pub(super) fn classify_dying_v2_target(
    engine: &WriteEngine,
    chunks: &[OhChunk],
    region: &OhRegion,
) -> Result<DyingTargetClassification, Error> {
    let widths = engine.context.widths();
    let base = engine.context.address_map();
    let mut has_symbol_table = false;
    let mut has_group_links = false;
    let mut has_external_storage = false;
    let mut layout_msg: Option<(usize, usize)> = None;
    let mut dataspace_msg: Option<(usize, usize)> = None;
    let mut pos = 0;

    while let Some((msg_type, body, body_end)) = region.next_message(pos)? {
        match msg_type {
            MessageType::SYMBOL_TABLE => has_symbol_table = true,
            MessageType::LINK_INFO | MessageType::LINK => has_group_links = true,
            MessageType::EXTERNAL_DATA_FILES => has_external_storage = true,
            MessageType::DATA_LAYOUT => layout_msg = Some((body, body_end)),
            MessageType::DATASPACE => dataspace_msg = Some((body, body_end)),
            _ => {}
        }
        pos = body_end;
    }

    if has_symbol_table {
        return Ok(DyingTargetClassification::FallbackToLegacy);
    }

    let header_spans: Vec<FileRange> = chunks.iter().map(|chunk| chunk.span).collect();
    if has_group_links {
        let Ok(storage) = group_links::inspect(&engine.opened_source(), widths, region) else {
            return Ok(DyingTargetClassification::FallbackToLegacy);
        };
        if !storage.links().is_empty() {
            return Ok(DyingTargetClassification::FallbackToLegacy);
        }
        let mut spans = engine.object_header_free_spans(&header_spans)?;
        let attr_spans = engine.dense_attribute_storage_spans(region, &header_spans);
        if let Some(attrs) = &attr_spans {
            spans.extend(attrs.iter().copied());
        }
        if let Some((_, _, info)) = group::find_link_info(region)?
            && let Some(link_spans) =
                engine.dense_group_storage_spans(&header_spans, attr_spans.as_deref(), &info)
        {
            spans.extend(link_spans);
        }
        return Ok(DyingTargetClassification::Leaf(spans));
    }

    if has_external_storage {
        return Ok(DyingTargetClassification::Leaf(Vec::new()));
    }

    let attr_spans = engine.dense_attribute_storage_spans(region, &header_spans);
    let Some((lb, le)) = layout_msg else {
        let mut spans = engine.object_header_free_spans(&header_spans)?;
        if let Some(attrs) = attr_spans {
            spans.extend(attrs);
        }
        return Ok(DyingTargetClassification::Leaf(spans));
    };

    let Ok(parsed_layout) = DataLayout::decode_prefix(&region[lb..le], widths) else {
        return Ok(DyingTargetClassification::Leaf(Vec::new()));
    };
    match parsed_layout.into_value().into_layout() {
        DataLayout::Compact { .. } => {
            let mut spans = engine.object_header_free_spans(&header_spans)?;
            if let Some(attrs) = attr_spans {
                spans.extend(attrs);
            }
            Ok(DyingTargetClassification::Leaf(spans))
        }
        DataLayout::Contiguous { address, size } => {
            let mut spans = engine.object_header_free_spans(&header_spans)?;
            if let Some(attrs) = attr_spans {
                spans.extend(attrs);
            }
            if let Some(address) = address
                && size > 0
                && let Ok(range) = base
                    .to_physical(address)
                    .and_then(|physical| FileRange::new(physical, size))
                && range.end() <= PhysicalAddress::new(engine.image.len())
                && !header_spans.iter().any(|span| span.overlaps(range))
            {
                spans.push((range, FreeClass::Page(PageType::Raw)));
            }
            Ok(DyingTargetClassification::Leaf(spans))
        }
        layout @ DataLayout::Chunked { .. } => {
            let Some((db, de)) = dataspace_msg else {
                return Ok(DyingTargetClassification::Leaf(Vec::new()));
            };
            let Ok(dataspace) = Dataspace::from_record(&region[db..de], widths.lengths) else {
                return Ok(DyingTargetClassification::Leaf(Vec::new()));
            };
            let Some(storage) = engine
                .chunked_storage_spans_for_layout(&layout, &dataspace)
                .filter(|spans| {
                    spans
                        .iter()
                        .all(|(range, _)| !header_spans.iter().any(|span| span.overlaps(*range)))
                })
            else {
                return Ok(DyingTargetClassification::Leaf(Vec::new()));
            };
            let mut spans = engine.object_header_free_spans(&header_spans)?;
            if let Some(attrs) = attr_spans {
                spans.extend(attrs);
            }
            spans.extend(storage);
            Ok(DyingTargetClassification::Leaf(spans))
        }
        DataLayout::Virtual => Ok(DyingTargetClassification::Leaf(Vec::new())),
    }
}

use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_space::__private::FreeClass;

use crate::edit::WriteEngine;
use crate::edit::object_header::fixed_v2_counts::V2ReferenceCountError;
use crate::edit::object_header::{OhChunk, OhRegion, reference_count};
use crate::edit::reclaim::DyingV2Object;
use crate::error::Error;

pub(in crate::edit::commit) enum DeletionWorklistOutcome {
    FallbackToLegacy,
    Planned(PlannedDeletions),
}

pub(in crate::edit::commit) struct PlannedDeletions {
    pub(in crate::edit::commit) dying_objects: BTreeSet<PhysicalAddress>,
    pub(in crate::edit::commit) dying_spans: Vec<(FileRange, FreeClass)>,
    pub(in crate::edit::commit) surviving_decrements: Vec<(PhysicalAddress, u32, Vec<OhChunk>)>,
}

enum NodeState {
    Expanded,
    Live(Vec<OhChunk>),
}

struct WorklistNode {
    state: NodeState,
    peak: u32,
    remaining: u32,
    decrements: u32,
}

pub(in crate::edit::commit) fn plan_deleted_subtrees<'a>(
    engine: &WriteEngine,
    root_addr: PhysicalAddress,
    initial_targets: &[PhysicalAddress],
    stage_3a_increments: &BTreeMap<PhysicalAddress, u32>,
    is_edited: impl Fn(PhysicalAddress) -> bool,
    cached_chunks: impl Fn(PhysicalAddress) -> Option<&'a [OhChunk]>,
) -> Result<DeletionWorklistOutcome, Error> {
    let widths = engine.context.widths();
    let mut nodes: BTreeMap<PhysicalAddress, WorklistNode> = BTreeMap::new();
    let mut dying_queue: VecDeque<PhysicalAddress> = VecDeque::new();
    let mut dying_objects: BTreeSet<PhysicalAddress> = BTreeSet::new();
    let mut dying_spans: Vec<(FileRange, FreeClass)> = Vec::new();

    for &target in initial_targets {
        if !decrement_target(
            engine,
            target,
            stage_3a_increments,
            &cached_chunks,
            &mut nodes,
            &mut dying_queue,
        )? {
            return Ok(DeletionWorklistOutcome::FallbackToLegacy);
        }
    }

    while let Some(addr) = dying_queue.pop_front() {
        if addr == root_addr {
            return Err(Error::EditUnsupported("cannot delete the root group"));
        }
        if is_edited(addr) {
            return Err(Error::EditUnsupported(
                "a deleted object cannot be both edited and reclaimed in the same commit",
            ));
        }

        let Some(node) = nodes.get_mut(&addr) else {
            continue;
        };
        let NodeState::Live(chunks) = core::mem::replace(&mut node.state, NodeState::Expanded)
        else {
            continue;
        };
        let region = OhRegion::from_chunks(&chunks, widths)?;
        match engine.collect_dying_v2_object_storage(&chunks, &region)? {
            DyingV2Object::SymbolTable => {
                return Ok(DeletionWorklistOutcome::FallbackToLegacy);
            }
            DyingV2Object::Collected {
                spans,
                child_hard_links,
            } => {
                dying_objects.insert(addr);
                dying_spans.extend(spans);
                for child in child_hard_links {
                    if !decrement_target(
                        engine,
                        child,
                        stage_3a_increments,
                        &cached_chunks,
                        &mut nodes,
                        &mut dying_queue,
                    )? {
                        return Ok(DeletionWorklistOutcome::FallbackToLegacy);
                    }
                }
            }
        }
    }

    let surviving_decrements = nodes
        .into_iter()
        .filter_map(|(addr, node)| match node.state {
            NodeState::Live(chunks) if node.remaining > 0 && node.decrements > 0 => {
                Some((addr, node.decrements, chunks))
            }
            NodeState::Live(_) | NodeState::Expanded => None,
        })
        .collect();

    Ok(DeletionWorklistOutcome::Planned(PlannedDeletions {
        dying_objects,
        dying_spans,
        surviving_decrements,
    }))
}

fn decrement_target<'a>(
    engine: &WriteEngine,
    addr: PhysicalAddress,
    stage_3a_increments: &BTreeMap<PhysicalAddress, u32>,
    cached_chunks: &impl Fn(PhysicalAddress) -> Option<&'a [OhChunk]>,
    nodes: &mut BTreeMap<PhysicalAddress, WorklistNode>,
    dying_queue: &mut VecDeque<PhysicalAddress>,
) -> Result<bool, Error> {
    let node = match nodes.entry(addr) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let chunks = match cached_chunks(addr) {
                Some(cached) => cached.to_vec(),
                None => match engine.read_v2_chunks_or_fallback(addr)? {
                    Some(chunks) => chunks,
                    None => return Ok(false),
                },
            };
            if super::chunks_have_symbol_table(&chunks)? {
                return Ok(false);
            }
            let stored = reference_count::reference_count_in_chunks(&chunks)
                .map_err(V2ReferenceCountError::from)?;
            if stored == 0 {
                return Err(V2ReferenceCountError::ZeroStoredCount.into());
            }
            let increment = stage_3a_increments.get(&addr).copied().unwrap_or(0);
            let peak = stored
                .checked_add(increment)
                .ok_or(V2ReferenceCountError::Overflow { stored, increment })?;
            entry.insert(WorklistNode {
                state: NodeState::Live(chunks),
                peak,
                remaining: peak,
                decrements: 0,
            })
        }
    };
    if node.remaining == 0 {
        return Err(V2ReferenceCountError::Underflow {
            peak: node.peak,
            decrement: node.decrements.saturating_add(1),
        }
        .into());
    }
    node.remaining -= 1;
    node.decrements += 1;
    if node.remaining == 0 && matches!(node.state, NodeState::Live(_)) {
        dying_queue.push_back(addr);
    }
    Ok(true)
}

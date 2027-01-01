//! Allocator snapshots for rollback and aggregate recovery.

#[cfg(test)]
use alloc::collections::BTreeMap;
#[cfg(test)]
use alloc::vec::Vec;

#[cfg(test)]
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::FormatError;
#[cfg(test)]
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_space::__private::PagedPaddingSnapshot;
use hdf5_pure_space::__private::SessionAppendSnapshot;
#[cfg(test)]
use hdf5_pure_space::__private::SessionSpaceSnapshot;

use super::PublicationState;
use crate::edit::WriteEngine;
use crate::edit::aggregation::AggregateSpace;

/// A saved persistence state for pre-publication rollback.
pub(in crate::edit) struct PersistSnapshot {
    image_len: u64,
    space: PersistSpaceSnapshot,
    aggregation: Option<AggregateSpace>,
    fsm_dirty: bool,
}

/// A saved allocator state for rollback or retention after uncertain publication.
#[cfg(test)]
pub(in crate::edit) struct FreeSnapshot {
    space: SessionSpaceSnapshot,
    aggregation: Option<AggregateSpace>,
    /// Pending manager publication for previously confirmed immediate retirements.
    fsm_dirty: bool,
    /// Whether the session had committed. A rollback restores it, so a handle dereferenced after
    /// the rolled-back commit can append unless the session committed earlier.
    committed: bool,
    /// Heap collections recorded for variable-length value replacements in this session.
    vl_overwrite_heaps: BTreeMap<PhysicalAddress, Vec<FileRange>>,
}

impl WriteEngine {
    /// Restores persistence state after a pre-publication failure, or marks the session uncertain
    /// if truncation fails.
    pub(in crate::edit) fn rollback_persist(&mut self, snapshot: PersistSnapshot) {
        let PersistSnapshot {
            image_len,
            space,
            aggregation,
            fsm_dirty,
        } = snapshot;
        self.image.discard_operation_writes();
        let truncate_failed =
            self.image.len() > image_len && self.image.truncate(image_len).is_err();
        if truncate_failed {
            self.make_allocation_uncertain();
            self.publication = PublicationState::Uncertain;
        } else {
            match space {
                PersistSpaceSnapshot::Full(space) => self.space.restore_append(space),
                PersistSpaceSnapshot::PagedPadding {
                    padding,
                    reused_allocations,
                } => {
                    debug_assert_eq!(
                        self.space.reused_allocations(),
                        reused_allocations,
                        "persistent PAGE rollback expects no pre-publication reuse mutations"
                    );
                    self.space.restore_paged_padding(padding);
                }
            }
            self.aggregation = aggregation;
            self.fsm_dirty = fsm_dirty;
            self.publication = PublicationState::Ready;
        }
    }

    /// Captures persistence state for pre-publication rollback.
    pub(in crate::edit) fn snapshot_persist(&self) -> Result<PersistSnapshot, FormatError> {
        let space = match self.space.paged_padding_snapshot() {
            Some(padding) => PersistSpaceSnapshot::PagedPadding {
                padding,
                reused_allocations: self.space.reused_allocations(),
            },
            None => PersistSpaceSnapshot::Full(self.space.append_snapshot()?),
        };
        Ok(PersistSnapshot {
            image_len: self.image.len(),
            space,
            aggregation: self.aggregation,
            fsm_dirty: self.fsm_dirty,
        })
    }

    /// Captures allocator state, heap allocation records, and the committed flag at the current
    /// placement boundary.
    #[cfg(test)]
    pub(in crate::edit) fn snapshot_free(&self) -> FreeSnapshot {
        FreeSnapshot {
            space: self.space.allocation_snapshot().unwrap(),
            aggregation: self.aggregation,
            fsm_dirty: self.fsm_dirty,
            committed: self.committed,
            vl_overwrite_heaps: self.vl_overwrite_heaps.clone(),
        }
    }

    /// Restores allocator reservations, recorded heap ownership, and the committed flag.
    #[cfg(test)]
    pub(in crate::edit) fn restore_free(&mut self, snapshot: FreeSnapshot) {
        self.vl_overwrite_heaps = snapshot.vl_overwrite_heaps;
        self.space.restore_allocation(snapshot.space);
        self.aggregation = snapshot.aggregation;
        self.fsm_dirty = snapshot.fsm_dirty;
        self.committed = snapshot.committed;
    }
}

enum PersistSpaceSnapshot {
    Full(SessionAppendSnapshot),
    PagedPadding {
        padding: PagedPaddingSnapshot,
        reused_allocations: u64,
    },
}

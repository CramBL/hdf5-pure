//! Allocator snapshots for rollback and aggregate recovery.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_space::__private::SessionSpaceSnapshot;

use crate::edit::WriteEngine;
use crate::edit::aggregation::AggregateSpace;

/// A saved allocator state for rollback or retention after uncertain publication.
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
    /// Captures allocator state, heap allocation records, and the committed flag at the current
    /// placement boundary.
    pub(in crate::edit) fn snapshot_free(&self) -> FreeSnapshot {
        FreeSnapshot {
            space: self.space.allocation_snapshot(),
            aggregation: self.aggregation,
            fsm_dirty: self.fsm_dirty,
            committed: self.committed,
            vl_overwrite_heaps: self.vl_overwrite_heaps.clone(),
        }
    }

    /// Restores allocator reservations, recorded heap ownership, and the committed flag.
    pub(in crate::edit) fn restore_free(&mut self, snapshot: FreeSnapshot) {
        self.vl_overwrite_heaps = snapshot.vl_overwrite_heaps;
        self.space.restore_allocation(snapshot.space);
        self.aggregation = snapshot.aggregation;
        self.fsm_dirty = snapshot.fsm_dirty;
        self.committed = snapshot.committed;
    }
}

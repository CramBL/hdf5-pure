//! Allocator snapshots and restoration of value writes from the undo journal.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_space::__private::SessionSpaceSnapshot;

use crate::edit::WriteEngine;
use crate::edit::aggregation::AggregateSpace;
use crate::error::Error;
use crate::error::FormatError;
use crate::object_path::ObjectPathBuf;

pub(super) mod scoped;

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
    vl_overwrite_heaps: BTreeMap<ObjectPathBuf, Vec<FileRange>>,
}

impl WriteEngine {
    /// Restores prior values and allocation state, and discards the staged edits.
    ///
    /// The caller must establish that publication has not been attempted.
    ///
    /// Returns `error` after successful restoration, or [`Error::CommitPartiallyApplied`] with
    /// both failures if restoring prior values fails.
    pub(super) fn rollback_commit(&mut self, snapshot: FreeSnapshot, error: Error) -> Error {
        let restored = self.undo_inplace_writes();
        self.restore_free(snapshot);
        self.discard_staged_edits();
        match restored {
            Ok(()) => error,
            Err(restore) => Error::CommitPartiallyApplied {
                refusal: Box::new(error),
                restore: Box::new(restore),
            },
        }
    }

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
    ///
    /// For rollback, the caller restores values from the undo journal first and establishes that
    /// publication has not been attempted. After uncertain publication, the caller uses a snapshot
    /// taken after placement, in which every possibly referenced allocation remains allocated.
    pub(in crate::edit) fn restore_free(&mut self, snapshot: FreeSnapshot) {
        self.vl_overwrite_heaps = snapshot.vl_overwrite_heaps;
        self.space.restore_allocation(snapshot.space);
        self.aggregation = snapshot.aggregation;
        self.fsm_dirty = snapshot.fsm_dirty;
        self.committed = snapshot.committed;
    }

    /// Records prior values before overwriting an existing dataset range.
    ///
    /// Planning must establish that `raw` fits the existing value range.
    ///
    /// # Errors
    ///
    /// Returns the read or write error if the prior values cannot be read or the replacement
    /// cannot be written. The journal entry is retained after a write error.
    pub(in crate::edit) fn write_inplace_journaled(
        &mut self,
        at: PhysicalAddress,
        raw: &[u8],
    ) -> Result<(), Error> {
        let prior = self.image().read_exact_at(at.get(), raw.len())?;
        self.inplace_undo.push((at, prior));
        self.write_at(at.get(), raw)
    }

    /// Restores values recorded in the undo journal in reverse write order and clears the journal.
    ///
    /// Every restoration is attempted, including after a write error. A nonempty successful
    /// restoration ends with a data barrier to order the restored bytes before subsequent writes.
    ///
    /// # Errors
    ///
    /// Returns the first restoration error, or the barrier error if every restoration succeeds.
    pub(in crate::edit) fn undo_inplace_writes(&mut self) -> Result<(), Error> {
        self.undo_inplace_since(0)
    }

    /// Restores and removes the journal suffix starting at `checkpoint`, retaining earlier entries.
    ///
    /// Attempts every restoration in reverse write order. A nonempty successful restoration ends
    /// with a data barrier. At checkpoint zero, releases journal capacity before that barrier.
    /// An empty suffix returns without a barrier.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `checkpoint` exceeds the journal length. Returns the
    /// first restoration error, or the barrier error if every restoration succeeds.
    fn undo_inplace_since(&mut self, checkpoint: usize) -> Result<(), Error> {
        if checkpoint > self.inplace_undo.len() {
            return Err(
                FormatError::Internal("an undo checkpoint exceeds its journal".into()).into(),
            );
        }
        let mut journal = core::mem::take(&mut self.inplace_undo);
        let restore = journal.len() > checkpoint;
        let mut failed = None;
        // Different hard-link paths can overwrite the same value range. Restore the most
        // recent entry first so the original bytes are written last.
        for (at, prior) in journal.drain(checkpoint..).rev() {
            if let Err(e) = self.write_at(at.get(), &prior) {
                failed.get_or_insert(e);
            }
        }
        if checkpoint > 0 {
            self.inplace_undo = journal;
        } else {
            drop(journal);
        }
        if !restore {
            return Ok(());
        }
        match failed {
            Some(e) => Err(e),
            // Restore ordering requires a barrier even though the file length is unchanged.
            None => self.barrier_data(),
        }
    }
}

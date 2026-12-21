//! Staged transaction planning, application, publication, and recovery.
//!
//! A commit takes the staged edits from the session, so a failed commit leaves none staged.
//! Planning borrows the staged edits. Application consumes them after preparation succeeds.
//! Rollback restores values recorded in the undo journal and allocator state only before
//! publication is attempted.
//! Publication and recovery use [`PublicationState`] to preserve that boundary after I/O errors.

use hdf5_pure_space::__private::ReturnedExtents;

use self::fixed_edits::FixedEditRouting;
use self::heap::{HeapMutationFailure, HeapMutationState};
pub(in crate::edit) use self::plan::CountProjectionError;
pub(in crate::edit) use self::plan::CountProjectionProof;
pub(in crate::edit) use self::plan::inventory::storage::{
    OriginalStorage, SpaceClaim, StorageConflict,
};
use self::plan::inventory::{InventoryPreparation, PreparedEditInventory};
pub(in crate::edit) use self::publish::PagePublicationSuperblocks;
pub(in crate::edit) use self::publish::PublicationError;
pub(super) use self::publish::PublishedTree;
use self::rollback::FreeSnapshot;
pub(super) use self::rollback::scoped::JournalScope;
use super::SyncPolicy;
use super::WriteEngine;
use super::staging::StagedEdits;
use crate::error::Error;

mod apply;
mod fixed_edits;
pub(in crate::edit) mod fixed_header;
pub(in crate::edit) mod heap;
pub(super) mod plan;
mod publish;
mod rollback;

/// Selects manager sizing and buffering for allocation or staged publication.
#[derive(Clone, Copy)]
pub(in crate::edit) enum PublicationPurpose {
    /// Drains every buffering mode before confirming immediate allocation ownership.
    Allocation,
    /// Uses the staged commit's synchronization and buffering policy.
    Commit,
}

/// Records the outcome of the latest superblock publication attempt.
///
/// The publisher enters [`Uncertain`](Self::Uncertain) before writing and enters
/// [`Published`](Self::Published) after the write and its policy-dependent barrier succeed.
/// Both states prevent rollback because the file may reference the new allocations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PublicationState {
    /// The publication write and its barrier completed successfully.
    Published,
    /// Publication has not been attempted since the state was reset.
    Ready,
    /// Publication was attempted, with completion unconfirmed.
    Uncertain,
}

impl PublicationState {
    /// Returns whether rollback must preserve the allocations used by this attempt.
    pub(super) fn attempted(self) -> bool {
        !matches!(self, Self::Ready)
    }
}

/// Distinguishes a completed tree publication from other commit results.
enum CommitOutcome {
    /// Planning failed, application consumed the staged inputs, or the staged set was empty.
    Applied(Result<(), Error>),
    /// A completed tree publication and its independent collection-completion result.
    Published(Result<(), HeapMutationFailure>),
}

impl WriteEngine {
    /// Issues pending writes, synchronizes the file, completes pending PAGE publication, and drains
    /// deferred frees.
    ///
    /// The synchronization barrier is durable under every [`SyncPolicy`]. Publication recovery
    /// verifies issued bytes before adopting the superblock and leaves later staged edits pending.
    /// Outside recoverable nonpersistent PAGE publication, the editor discards queued writes and
    /// marks the session uncertain after a failed synchronization.
    ///
    /// # Errors
    ///
    /// Returns the image error if writing or synchronization fails. Returns the publication
    /// recovery error if the issued superblock cannot be read or verified.
    /// Returns [`Error::HeapCompactionFailed`] with the completed collection prefix and restoration
    /// state if member compaction fails. Failed restoration prevents subsequent allocation.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    /// Returns [`hdf5_pure_core::FormatError::Internal`] if an allocation batch remains provisional.
    pub(crate) fn force_sync(&mut self) -> Result<(), Error> {
        self.sync_durable_superblock()?;
        self.drain_deferred_frees()
    }

    pub(in crate::edit) fn sync_durable_superblock(&mut self) -> Result<(), Error> {
        self.context.allocations.before_reference()?;
        let result = self
            .image
            .sync_all()
            .and_then(|()| self.complete_page_publication());
        if result.is_err() && self.fresh_page_boundary.is_none() {
            self.make_allocation_uncertain();
        }
        result?;
        self.record_durable_eof();
        Ok(())
    }

    pub(crate) fn close_session(&mut self, swmr: bool) -> Result<(), Error> {
        if !swmr {
            if self.space.has_deferred_frees() {
                self.force_sync()?;
            }
            self.finalize_for_close()?;
        }
        self.force_sync()?;
        self.release_status_flags()
    }

    fn finalize_for_close(&mut self) -> Result<(), Error> {
        let saved_policy = self.sync_policy;
        self.sync_policy = SyncPolicy::Always;
        let result = self.finalize_persist();
        self.sync_policy = saved_policy;
        result
    }

    /// Publishes pending free-space state and releases unused aggregate tails.
    ///
    /// In a persistent session, the editor rewrites stale free-space managers and releases unused
    /// aggregate spare through those managers. With classic aggregation, it releases unused space
    /// at EOA after publishing the shorter EOA with the current root. Uncertain publication
    /// prevents aggregate cleanup. Non-persisting sessions without classic aggregation require no
    /// finalization. Pending immediate retirements require manager publication even when EOF is
    /// unchanged.
    /// After a failed publication attempt, the editor discards queued writes and marks the session
    /// uncertain, except for recoverable nonpersistent PAGE publication.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if metadata serialization, aggregate planning, or address
    /// resolution fails. Returns the image error if writing, synchronizing, or truncating fails.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    /// Returns [`hdf5_pure_core::FormatError::Internal`] if an allocation batch remains provisional.
    pub(crate) fn finalize_persist(&mut self) -> Result<(), Error> {
        self.context.allocations.before_reference()?;
        if self.fresh_page_boundary.is_none() {
            self.publication = PublicationState::Ready;
        }
        let result = self.finalize_persist_inner();
        if result.is_err() && self.publication.attempted() && self.fresh_page_boundary.is_none() {
            self.make_allocation_uncertain();
        }
        result
    }

    /// Applies staged edits using the session's file-space strategy and synchronization policy.
    ///
    /// [`commit`](Self::commit) routes staged edits without copies over version 1 and version 2
    /// object headers through the fixed-header path (excluding creations, deletions, and
    /// undersized relocations under non-persistent `Page` allocation). The editor updates
    /// anchor-sized headers at their existing addresses without rebuilding untouched ancestor groups,
    /// converts symbol-table groups on link changes behind their existing headers when
    /// single-linked (clearing cached symbol-table entries in parent symbol-table nodes or version
    /// 0/1 superblock root entries before the switch and reclaiming superseded B-tree, local-heap, and `SNOD` spans), and relocates only undersized single-link
    /// headers along with their parent links. Chunked overwrites and staged appends write new
    /// chunks and chunk indexes before updating dataspace and layout messages, and same-length
    /// contiguous overwrites write directly into the existing allocation during live mutation without
    /// an undo journal. Hard-link deletions unlink removed links, decrement surviving reference
    /// counts after live switches, and reclaim dying objects' storage and session-local global heap
    /// collections. A failure before live publication or mutation begins rolls back allocator state
    /// and truncates file growth.
    ///
    /// For commits with copies, or creations, deletions, or undersized relocations under
    /// non-persistent `Page` allocation, the editor falls back to rebuilding affected headers along
    /// the edited path and publishing the new root through the superblock. Dataset value writes on
    /// that path update existing contiguous storage with an undo journal. On success, the staged
    /// set is cleared. With no staged edits, finalizes pending manager changes from immediate tail
    /// retirement. Same-file copies and legacy hard-link deletions use checked count planning,
    /// writing reference count increases before publication and decreases after publication.
    ///
    /// A failed attempt clears the staged edits, whether planning rejected them or application
    /// consumed them. Writes into reusable or newly allocated space may remain unreferenced after
    /// a failure.
    ///
    /// On a relocating commit that fails before root publication is attempted, the editor restores
    /// allocator state and attempts to restore prior values from the undo journal. Rollback is
    /// disabled once publication is attempted because a failed publication write may already have
    /// changed the file.
    ///
    /// After publication, reference patching, source reference count decreases, optional
    /// root-header reclamation, or heap-member compaction can fail. Each collection is compacted
    /// with a separate undo checkpoint. A failed collection is restored before later editing is
    /// allowed. Completed collections and published values are preserved.
    /// The committed tree retains the batch's values, including its in-place overwrites.
    /// Outside recoverable nonpersistent PAGE publication, the editor discards queued writes and
    /// marks the session uncertain if an operation fails after attempted publication.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if an edit or an encountered file structure cannot
    /// be reproduced. Returns [`Error::InconsistentReferenceCount`] before applying staged edits if
    /// an original declared count is below its known reference minimum. Other preparation and I/O
    /// errors propagate from planning, writing, or synchronizing the file.
    /// Returns [`Error::CommitInterrupted`] if a fixed-header commit fails after live publication
    /// or in-place mutation begins.
    /// Returns [`Error::CommitPartiallyApplied`] if restoring prior
    /// values from the undo journal fails, with both the original failure and the restore error.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    /// Returns [`hdf5_pure_core::FormatError::Internal`] if an allocation batch remains provisional.
    pub fn commit(&mut self) -> Result<(), Error> {
        self.complete_previous_attempt()
            .inspect_err(|_| self.discard_staged_edits())?;
        if self.staged.is_fixed_header_eligible() {
            match self.plan_fixed_header_edits() {
                Ok(FixedEditRouting::FixedHeader(plan)) => {
                    let staged = core::mem::take(&mut self.staged);
                    return self.commit_fixed_header_edits(*plan, staged);
                }
                Ok(FixedEditRouting::FallbackToLegacy) => {}
                Err(error) => {
                    self.discard_staged_edits();
                    return Err(error);
                }
            }
        }
        let snapshot = self.snapshot_free();
        self.publication = PublicationState::Ready;
        self.page_publication_superblocks = None;
        self.inplace_undo.clear();
        let staged = core::mem::take(&mut self.staged);
        let outcome = self.commit_inner(staged);
        self.finish_commit(snapshot, outcome)
    }

    /// Completes the publication of an earlier attempt before a commit begins.
    ///
    /// Checks that allocation is permitted, completes the publication barrier and PAGE recovery of
    /// an attempted publication, and synchronizes the aggregate state. [`commit`](Self::commit)
    /// discards the staged edits if this fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome is
    /// uncertain, or the error from the barrier, the publication recovery, or the aggregate
    /// synchronization. Returns [`hdf5_pure_core::FormatError::Internal`] if an allocation batch
    /// remains provisional.
    fn complete_previous_attempt(&mut self) -> Result<(), Error> {
        self.context.allocations.before_reference()?;
        if self.fresh_page_boundary.is_some() && self.publication.attempted() {
            self.barrier()?;
            self.complete_page_publication()?;
        }
        self.synchronize_aggregates()
    }

    /// Finalizes an attempt according to its publication outcome and current allocation state.
    ///
    /// Rolls back failures before publication, which discards the staged edits. Preserves
    /// published values after a collection failure. Keeps aggregate and PAGE publication confirmed
    /// for a checked [`CommitOutcome::Published`] with successful or restored compaction
    /// and available allocation publication. Marks allocation state uncertain for other failures
    /// after attempted publication, except for recoverable nonpersistent PAGE publication.
    ///
    /// # Errors
    ///
    /// Returns the operation or allocation-publication error. Returns
    /// [`Error::HeapCompactionFailed`] for a failed collection operation, with uncertain state if
    /// allocation permission is unavailable. Returns [`Error::CommitPartiallyApplied`] if
    /// pre-publication rollback fails.
    fn finish_commit(
        &mut self,
        snapshot: FreeSnapshot,
        outcome: CommitOutcome,
    ) -> Result<(), Error> {
        let completed = matches!(
            &outcome,
            CommitOutcome::Published(Ok(()))
                | CommitOutcome::Published(Err(HeapMutationFailure {
                    state: HeapMutationState::Restored,
                    ..
                }))
        ) && self.context.allocations.available().is_ok();
        let result = match outcome {
            CommitOutcome::Applied(Err(error)) if !self.publication.attempted() => {
                Err(self.rollback_commit(snapshot, error))
            }
            CommitOutcome::Applied(result) => {
                self.staged_generation += 1;
                result
            }
            CommitOutcome::Published(mut result) => {
                let permission = self.context.allocations.available();
                if permission.is_err() {
                    if let Err(failure) = &mut result {
                        failure.state = HeapMutationState::Uncertain;
                    }
                }
                if permission.is_err()
                    || matches!(
                        &result,
                        Err(HeapMutationFailure {
                            state: HeapMutationState::Uncertain,
                            ..
                        })
                    )
                {
                    self.make_allocation_uncertain();
                }
                self.staged_generation += 1;
                result.map_err(Error::from).and(permission)
            }
        };
        if self.publication.attempted()
            && let Some(aggregation) = &mut self.aggregation
        {
            aggregation.publication_confirmed = result.is_ok() || completed;
        }
        self.inplace_undo.clear();
        if self.fresh_page_boundary.is_some() && self.publication.attempted() {
            if result.is_ok() || completed {
                self.publication = PublicationState::Ready;
                self.page_publication_superblocks = None;
            } else {
                // A failed barrier can leave the new root on disk. Pending writes and uncertain
                // bytes remain owned until a later commit completes the barrier and recovery.
                self.recover_page_publication().ok();
            }
        }
        if result.is_err()
            && !completed
            && self.publication.attempted()
            && self.fresh_page_boundary.is_none()
        {
            self.make_allocation_uncertain();
        }
        if result.is_ok() {
            self.maybe_sync_deferred_frees()?;
        }
        result
    }

    /// Publishes pending manager state or releases unused aggregate tails.
    ///
    /// # Errors
    ///
    /// Propagates aggregate-finalization and persistent-publication errors.
    fn finalize_persist_inner(&mut self) -> Result<(), Error> {
        if self.aggregation.is_some() {
            if self.persist.is_some() {
                return self.finalize_persistent_aggregates();
            }
            return self.finalize_aggregates();
        }
        if self.persist.is_none() || (self.image.len() == self.fsm_len && !self.fsm_dirty) {
            return Ok(());
        }
        self.commit_persisting_releasing_reserve(
            self.context
                .address_map()
                .to_physical(self.context.superblock().root_group_address())?,
            ReturnedExtents::default(),
        )
    }

    /// Prepares edits and transfers their ownership to application after planning succeeds.
    fn commit_inner(&mut self, staged: StagedEdits) -> CommitOutcome {
        if staged.is_empty() {
            return CommitOutcome::Applied(if self.fsm_dirty {
                self.finalize_persist()
            } else {
                Ok(())
            });
        }
        self.begin_commit(&staged);
        match PreparedEditInventory::prepare(self, staged) {
            Err(error) => CommitOutcome::Applied(Err(error)),
            Ok(InventoryPreparation::Direct(prepared)) => {
                CommitOutcome::Applied(self.apply_commit(prepared))
            }
            Ok(InventoryPreparation::Tree(prepared)) => match prepared.apply_excluding(self) {
                Ok(pending) => match pending.publish_compacting_members() {
                    Ok(mutation) => CommitOutcome::Published(mutation),
                    Err(error) => CommitOutcome::Applied(Err(error)),
                },
                Err(error) => CommitOutcome::Applied(Err(error)),
            },
        }
    }

    /// Clears attempt state and cached append geometry.
    fn begin_commit(&mut self, staged: &StagedEdits) {
        self.superseded_heaps.clear();
        self.invalidate_heap_provenance(staged);

        self.located.clear();
        self.chunk_ownership.take();
        self.resolved.clear();
        self.committed = true;
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

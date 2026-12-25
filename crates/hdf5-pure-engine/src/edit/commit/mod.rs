//! Staged transaction planning, application, publication, and recovery.
//!
//! A commit takes the staged edits from the session, so a failed commit leaves none staged.
//! Planning borrows the staged edits. Application consumes them after preparation succeeds.
//! Rollback restores allocator state and file length only before live publication or mutation
//! begins.
//! Publication and recovery use [`PublicationState`] to preserve that boundary after I/O errors.

use hdf5_pure_space::__private::ReturnedExtents;

pub(in crate::edit) use self::fixed_edits::InvalidatedAddresses;
#[cfg(test)]
pub(in crate::edit) use self::fixed_edits::ReferenceTarget;
use super::SyncPolicy;
use super::WriteEngine;
use crate::error::Error;

pub(in crate::edit) mod fixed_edits;
pub(in crate::edit) mod fixed_header;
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

impl WriteEngine {
    /// Issues pending writes, synchronizes the file, and drains deferred frees.
    ///
    /// The synchronization barrier is durable under every [`SyncPolicy`]. The editor discards
    /// queued writes and marks the session uncertain after a failed synchronization.
    ///
    /// # Errors
    ///
    /// Returns the image error if writing or synchronization fails.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    /// Returns [`hdf5_pure_core::FormatError::Internal`] if an allocation batch remains provisional.
    pub(crate) fn force_sync(&mut self) -> Result<(), Error> {
        self.sync_durable_superblock()?;
        self.drain_deferred_frees()
    }

    pub(in crate::edit) fn sync_durable_superblock(&mut self) -> Result<(), Error> {
        self.context.allocations.before_reference()?;
        let result = self.image.sync_all();
        if result.is_err() {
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

    /// Publishes pending free-space state and releases reclaimable trailing space.
    ///
    /// In a persistent session, the editor rewrites stale free-space managers and releases unused
    /// aggregate spare through those managers. In a non-persisting session other than PAGE, it
    /// releases trailing free space and unused aggregate space at EOA after publishing the shorter
    /// EOF with the current root. Uncertain publication prevents aggregate cleanup. Non-persisting
    /// PAGE sessions require no finalization. Pending immediate retirements require manager
    /// publication even when EOF is unchanged.
    /// After a failed publication attempt, the editor discards queued writes and marks the session
    /// uncertain.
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
        self.publication = PublicationState::Ready;
        let result = self.finalize_persist_inner();
        if result.is_err() && self.publication.attempted() {
            self.make_allocation_uncertain();
        }
        result
    }

    /// Publishes the staged edits, discarding them if the commit fails.
    ///
    /// # Errors
    ///
    /// Returns an error if the staged edits cannot be planned, written or synchronized.
    pub fn commit(&mut self) -> Result<(), Error> {
        self.complete_previous_attempt()
            .inspect_err(|_| self.discard_staged_edits())?;
        if self.staged.is_empty() {
            if self.fsm_dirty {
                self.finalize_persist()?;
            }
            self.maybe_sync_deferred_frees()?;
            return Ok(());
        }
        let plan = match self.plan_fixed_header_edits() {
            Ok(plan) => plan,
            Err(error) => {
                self.discard_staged_edits();
                return Err(error);
            }
        };
        let staged = core::mem::take(&mut self.staged);
        self.commit_fixed_header_edits(plan, staged)
    }

    fn complete_previous_attempt(&mut self) -> Result<(), Error> {
        self.context.allocations.before_reference()?;
        self.synchronize_aggregates()
    }

    /// Publishes pending manager state or releases non-persistent trailing space.
    ///
    /// # Errors
    ///
    /// Propagates tail-finalization and persistent-publication errors.
    fn finalize_persist_inner(&mut self) -> Result<(), Error> {
        if self.persist.is_none() {
            return self.finalize_non_persistent_tail();
        }
        if self.aggregation.is_some() {
            return self.finalize_persistent_aggregates();
        }
        if self.image.len() == self.fsm_len && !self.fsm_dirty {
            return Ok(());
        }
        self.commit_persisting_releasing_reserve(
            self.context
                .address_map()
                .to_physical(self.context.superblock().root_group_address())?,
            ReturnedExtents::default(),
        )
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

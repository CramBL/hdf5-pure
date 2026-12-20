//! Ordered commit-phase execution for in-place fixed-header edits.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::{Extent, FreeClass, ReturnedExtents, SessionAppendSnapshot};

use super::{PublicationPurpose, PublicationState};
use crate::edit::aggregation::AggregateSpace;
use crate::edit::{SyncPolicy, TailPlacement, WriteEngine};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;

/// A nonempty byte write queued for one live-mutation stage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::edit) struct LiveWrite {
    range: FileRange,
    bytes: Vec<u8>,
}

impl LiveWrite {
    pub(in crate::edit) fn new(
        offset: PhysicalAddress,
        bytes: Vec<u8>,
    ) -> Result<Self, FormatError> {
        if bytes.is_empty() {
            return Err(FormatError::Internal(
                "a fixed-header live write must not be empty".into(),
            ));
        }
        let range = FileRange::new(offset, bytes.len().to_u64())?;
        Ok(Self { range, bytes })
    }

    pub(in crate::edit) fn range(&self) -> FileRange {
        self.range
    }

    pub(in crate::edit) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum SwitchStage {
    ObjectAndLink,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by unit tests in this crate")
    )]
    ReferenceCountDecrement,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by unit tests in this crate")
    )]
    ReferenceCountIncrement,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by unit tests in this crate")
    )]
    Unlink,
}

/// Ordered live-mutation stages and reclaimed extents produced by Phase 1.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(in crate::edit) struct FixedHeaderSwitches {
    pub(in crate::edit) reference_count_increments: Vec<LiveWrite>,
    pub(in crate::edit) reference_count_increment_timestamps: Vec<LiveWrite>,
    pub(in crate::edit) scratch_pad_cache_type_clears: Vec<LiveWrite>,
    pub(in crate::edit) scratch_pad_payload_clears: Vec<LiveWrite>,
    pub(in crate::edit) object_and_link_switches: Vec<LiveWrite>,
    pub(in crate::edit) object_and_link_timestamps: Vec<LiveWrite>,
    pub(in crate::edit) relocated_root: Option<PhysicalAddress>,
    pub(in crate::edit) unlink_switches: Vec<LiveWrite>,
    pub(in crate::edit) unlink_timestamps: Vec<LiveWrite>,
    pub(in crate::edit) reference_count_decrements: Vec<LiveWrite>,
    pub(in crate::edit) reference_count_decrement_timestamps: Vec<LiveWrite>,
    pub(in crate::edit) relocations: BTreeMap<ObjectId, ObjectId>,
    pub(in crate::edit) freed: Vec<(FileRange, FreeClass)>,
}

impl FixedHeaderSwitches {
    pub(in crate::edit) fn push_stage_writes(
        &mut self,
        stage: SwitchStage,
        primary: Option<LiveWrite>,
        root_timestamp: Option<LiveWrite>,
    ) {
        let (primary_slot, timestamp_slot) = match stage {
            SwitchStage::ReferenceCountIncrement => (
                &mut self.reference_count_increments,
                &mut self.reference_count_increment_timestamps,
            ),
            SwitchStage::ObjectAndLink => (
                &mut self.object_and_link_switches,
                &mut self.object_and_link_timestamps,
            ),
            SwitchStage::Unlink => (&mut self.unlink_switches, &mut self.unlink_timestamps),
            SwitchStage::ReferenceCountDecrement => (
                &mut self.reference_count_decrements,
                &mut self.reference_count_decrement_timestamps,
            ),
        };
        if let Some(write) = primary {
            primary_slot.push(write);
        }
        if let Some(write) = root_timestamp {
            timestamp_slot.push(write);
        }
    }

    fn pre_root_stages(&self) -> [&[LiveWrite]; 6] {
        [
            &self.reference_count_increments,
            &self.reference_count_increment_timestamps,
            &self.scratch_pad_cache_type_clears,
            &self.scratch_pad_payload_clears,
            &self.object_and_link_switches,
            &self.object_and_link_timestamps,
        ]
    }

    fn post_root_stages(&self) -> [&[LiveWrite]; 4] {
        [
            &self.unlink_switches,
            &self.unlink_timestamps,
            &self.reference_count_decrements,
            &self.reference_count_decrement_timestamps,
        ]
    }

    fn stages(&self) -> [&[LiveWrite]; 10] {
        [
            &self.reference_count_increments,
            &self.reference_count_increment_timestamps,
            &self.scratch_pad_cache_type_clears,
            &self.scratch_pad_payload_clears,
            &self.object_and_link_switches,
            &self.object_and_link_timestamps,
            &self.unlink_switches,
            &self.unlink_timestamps,
            &self.reference_count_decrements,
            &self.reference_count_decrement_timestamps,
        ]
    }
}

pub(in crate::edit) struct FixedHeaderPhaseOne<'a> {
    engine: &'a mut WriteEngine,
    snapshot: &'a mut FixedHeaderSnapshot,
}

impl FixedHeaderPhaseOne<'_> {
    pub(in crate::edit) fn engine_mut(&mut self) -> &mut WriteEngine {
        self.snapshot.capture_allocations_once(self.engine);
        self.engine
    }

    pub(in crate::edit) fn engine(&self) -> &WriteEngine {
        self.engine
    }
}

struct AllocationSnapshot {
    space: SessionAppendSnapshot,
    vl_overwrite_heaps: BTreeMap<ObjectPathBuf, Vec<FileRange>>,
}

struct FixedHeaderSnapshot {
    allocations: Option<AllocationSnapshot>,
    aggregation: Option<AggregateSpace>,
    fsm_dirty: bool,
    committed: bool,
    proved_free_of_references: bool,
    image_len: u64,
    reused_allocations: u64,
}

impl FixedHeaderSnapshot {
    fn capture_lightweight(engine: &WriteEngine) -> Self {
        Self {
            allocations: None,
            aggregation: engine.aggregation,
            fsm_dirty: engine.fsm_dirty,
            committed: engine.committed,
            proved_free_of_references: engine.proved_free_of_references,
            image_len: engine.image.len(),
            reused_allocations: engine.space.reused_allocations(),
        }
    }

    fn capture_allocations_once(&mut self, engine: &WriteEngine) {
        self.allocations.get_or_insert_with(|| AllocationSnapshot {
            space: engine.space.append_snapshot(),
            vl_overwrite_heaps: engine.vl_overwrite_heaps.clone(),
        });
    }
}

impl WriteEngine {
    #[cfg(test)]
    pub(in crate::edit) fn execute_fixed_header_switches(
        &mut self,
        switches: FixedHeaderSwitches,
    ) -> Result<(), Error> {
        self.execute_fixed_header_commit(|_| Ok(switches))
    }

    #[cfg(test)]
    pub(in crate::edit) fn execute_fixed_header_commit(
        &mut self,
        write_content: impl FnOnce(&mut FixedHeaderPhaseOne<'_>) -> Result<FixedHeaderSwitches, Error>,
    ) -> Result<(), Error> {
        self.complete_previous_attempt()
            .inspect_err(|_| self.discard_staged_edits())?;
        self.execute_fixed_header_commit_prepared(write_content)
    }

    pub(in crate::edit::commit) fn execute_fixed_header_commit_prepared(
        &mut self,
        write_content: impl FnOnce(&mut FixedHeaderPhaseOne<'_>) -> Result<FixedHeaderSwitches, Error>,
    ) -> Result<(), Error> {
        let mut snapshot = FixedHeaderSnapshot::capture_lightweight(self);
        self.publication = PublicationState::Ready;
        self.page_publication_superblocks = None;
        self.inplace_undo.clear();
        self.superseded_heaps.clear();
        self.located.clear();
        self.chunk_ownership.take();
        self.resolved.clear();
        self.committed = true;
        self.proved_free_of_references = false;

        let result = self.run_fixed_header_phases(&mut snapshot, write_content);
        match result {
            Ok(()) => {
                self.publication = PublicationState::Ready;
                self.page_publication_superblocks = None;
                if let Some(aggregation) = &mut self.aggregation {
                    aggregation.publication_confirmed = true;
                }
                self.staged_generation += 1;
                Ok(())
            }
            Err(error)
                if !self.publication.attempted()
                    && self.context.allocations.available().is_ok() =>
            {
                self.rollback_fixed_header_commit(snapshot);
                self.discard_staged_edits();
                Err(error)
            }
            Err(error) => {
                self.make_allocation_uncertain();
                self.publication = PublicationState::Uncertain;
                self.page_publication_superblocks = None;
                self.staged_generation += 1;
                Err(Error::CommitInterrupted {
                    source: Box::new(error),
                })
            }
        }
    }

    fn run_fixed_header_phases(
        &mut self,
        snapshot: &mut FixedHeaderSnapshot,
        write_content: impl FnOnce(&mut FixedHeaderPhaseOne<'_>) -> Result<FixedHeaderSwitches, Error>,
    ) -> Result<(), Error> {
        let mut switches = {
            let mut phase1 = FixedHeaderPhaseOne {
                engine: self,
                snapshot,
            };
            write_content(&mut phase1)?
        };

        let phase1_len = self.image.len();
        self.require_live_writes_in_bounds(&switches, phase1_len)?;
        let to_free =
            self.resolve_freed_extents(core::mem::take(&mut switches.freed), phase1_len)?;

        let eof_grew = phase1_len > snapshot.image_len;
        let free_space_used = self.space.reused_allocations() != snapshot.reused_allocations;
        let aggregate_used = self.aggregation != snapshot.aggregation;
        debug_assert!(
            snapshot.allocations.is_some() || (!eof_grew && !free_space_used && !aggregate_used),
            "Phase 1 mutated file space without capturing the allocation rollback snapshot"
        );

        if eof_grew || (self.persist.is_some() && free_space_used) {
            self.publish_phase_two_eof_and_managers()?;
        } else if free_space_used || aggregate_used || switches.relocated_root.is_some() {
            self.barrier()?;
        }

        for stage in switches.pre_root_stages() {
            self.apply_live_write_stage(stage)?;
        }
        if let Some(new_root) = switches.relocated_root {
            self.publish_root_address_only(new_root)?;
        }
        for stage in switches.post_root_stages() {
            self.apply_live_write_stage(stage)?;
        }
        if !switches.relocations.is_empty() {
            self.repoint_stored_references(&switches.relocations)?;
        }

        self.reclaim_phase_five_storage(to_free)
    }

    fn apply_live_write_stage(&mut self, stage: &[LiveWrite]) -> Result<(), Error> {
        if stage.is_empty() {
            return Ok(());
        }
        if !self.publication.attempted() {
            self.publication = PublicationState::Uncertain;
        }
        for write in stage {
            self.write_at(write.range().start().get(), write.bytes())?;
        }
        self.barrier()
    }

    fn publish_phase_two_eof_and_managers(&mut self) -> Result<(), Error> {
        self.synchronize_aggregates()?;
        if self.persist.is_some() {
            let current_root = self
                .context
                .address_map()
                .to_physical(self.context.superblock().root_group_address())?;
            return self.publish_persisting(
                current_root,
                ReturnedExtents::default(),
                TailPlacement::Anywhere,
                PublicationPurpose::Commit,
            );
        }
        if self.fresh_page_boundary.is_some() {
            self.pad_to_page()?;
        }
        let new_eof = PhysicalAddress::new(self.image.len());
        self.barrier()?;
        self.publish_eof_only(new_eof)
    }

    fn reclaim_phase_five_storage(&mut self, to_free: ReturnedExtents) -> Result<(), Error> {
        if self.fresh_page_boundary.is_some() {
            return Ok(());
        }
        if self.sync_policy == SyncPolicy::OnClose {
            if !to_free.is_empty() {
                self.space.defer_freed_batch(to_free);
            }
            self.maybe_sync_deferred_frees()?;
            return Ok(());
        }
        if self.persist.is_some() {
            if !to_free.is_empty() {
                let eoa = self.end_of_allocation()?;
                self.space.record_freed_batch(eoa, to_free);
                self.fsm_dirty = true;
            }
            return Ok(());
        }
        if to_free.is_empty() {
            return Ok(());
        }
        let mut trunc_to = self.release_freed(to_free)?;
        if let Some(aggregation) = self.aggregation {
            let end = self.context.address_map().to_physical(aggregation.eoa())?;
            if end.get() < self.image.len() {
                trunc_to = Some(end);
            }
        }
        if let Some(cut) = trunc_to
            && cut.get() < self.image.len()
        {
            self.publish_eof_only(cut)?;
            self.truncate_published(cut)?;
        }
        Ok(())
    }

    fn rollback_fixed_header_commit(&mut self, snapshot: FixedHeaderSnapshot) {
        let FixedHeaderSnapshot {
            allocations,
            aggregation,
            fsm_dirty,
            committed,
            proved_free_of_references,
            image_len,
            reused_allocations: _,
        } = snapshot;
        self.image.discard_operation_writes();
        let truncate_failed =
            self.image.len() > image_len && self.image.truncate(image_len).is_err();
        if let Some(allocations) = allocations {
            self.space.restore_append(allocations.space);
            self.vl_overwrite_heaps = allocations.vl_overwrite_heaps;
        }
        self.aggregation = aggregation;
        self.fsm_dirty = fsm_dirty;
        self.committed = committed;
        self.proved_free_of_references = proved_free_of_references;
        self.page_publication_superblocks = None;
        if truncate_failed {
            self.make_allocation_uncertain();
            self.publication = PublicationState::Uncertain;
        } else {
            self.publication = PublicationState::Ready;
        }
    }

    fn require_live_writes_in_bounds(
        &self,
        switches: &FixedHeaderSwitches,
        image_len: u64,
    ) -> Result<(), Error> {
        for stage in switches.stages() {
            for write in stage {
                let range = write.range();
                self.context.require_range(range)?;
                if range.end().get() > image_len {
                    return Err(FormatError::UnexpectedSourceEof {
                        expected: range.end().get(),
                        available: image_len,
                    }
                    .into());
                }
            }
        }
        if let Some(new_root) = switches.relocated_root {
            let range = FileRange::new(new_root, 1)?;
            self.context.require_range(range)?;
            if range.end().get() > image_len {
                return Err(FormatError::UnexpectedSourceEof {
                    expected: range.end().get(),
                    available: image_len,
                }
                .into());
            }
        }
        Ok(())
    }

    fn resolve_freed_extents(
        &self,
        mut freed: Vec<(FileRange, FreeClass)>,
        image_len: u64,
    ) -> Result<ReturnedExtents, Error> {
        if freed.is_empty() {
            return Ok(ReturnedExtents::default());
        }
        freed.sort_unstable_by_key(|(range, _)| range.start());
        let addresses = self.context.address_map();
        let mut entries = Vec::with_capacity(freed.len());
        for (range, class) in freed {
            if range.length() == 0 {
                return Err(FormatError::Internal(
                    "a fixed-header freed extent must not be empty".into(),
                )
                .into());
            }
            if range.end().get() > image_len {
                return Err(FormatError::UnexpectedSourceEof {
                    expected: range.end().get(),
                    available: image_len,
                }
                .into());
            }
            let start = addresses.to_stored(range.start())?;
            let extent = Extent::new(start, ByteLength::new(range.length())).ok_or_else(|| {
                FormatError::Internal("a fixed-header freed extent overflows".into())
            })?;
            entries.push((extent, class));
        }
        ReturnedExtents::from_sorted(entries)
            .map_err(|error| FormatError::Internal(error.to_string()).into())
    }
}

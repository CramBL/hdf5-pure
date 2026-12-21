//! Root publication, persistent free-space metadata, and PAGE publication recovery.
//!
//! Content is written before the publication barrier. The superblock write and its barrier
//! precede truncation and stored-reference updates. Durability follows [`SyncPolicy`].
//! The editor writes original count increases before publication and decreases after it.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::ObjectHeaderAllocation;
use hdf5_pure_format::__private::write;
use hdf5_pure_space::__private as free_space;
#[cfg(doc)]
use hdf5_pure_space::__private::SessionSpace;
use hdf5_pure_space::__private::{
    AllocationClass, Extent as FreeExtent, FreeClass, FreeList, ManagerKind, PageType,
    ReturnedExtents,
};

pub(in crate::edit) use self::completion::PublishedTree;
pub(in crate::edit) use self::storage::PublicationError;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::ObjectId;

use super::plan::inventory::storage::{OriginalStorage, SpaceClaim};
use super::{PublicationPurpose, PublicationState};
use crate::edit::SyncPolicy;
use crate::edit::analysis::ProtectedCounts;
use crate::edit::context::{EncodedSuperblock, SuperblockPublication};
use crate::edit::free_snapshot::{FlatProjection, FlatTailLayout};
use crate::edit::object_header;
use crate::edit::retirement::{PendingRootFrees, RootRetirement};
use crate::edit::{MAX_LINK_GRAPH_NODES, TailPlacement, WriteEngine};
use crate::edit::{PersistState, paged_persistence};
use crate::error::{Error, FormatError};
use crate::file_space_info::{self, NUM_FILE_FSM_MANAGERS};
use crate::free_space_manager::EncodedManager;
use crate::free_space_manager::ManagerProjection;
use crate::source::Source;

mod completion;
mod storage;

/// Encoded superblock images accepted while verifying a nonpersistent PAGE publication.
#[derive(Clone, Copy)]
pub(in crate::edit) enum PagePublicationSuperblocks {
    /// A publication write is in progress or its barrier failed, so disk bytes may match either
    /// the pre-publication superblock or the proposed superblock.
    Attempted {
        previous: EncodedSuperblock,
        proposed: EncodedSuperblock,
    },
    /// The publication barrier succeeded, so disk bytes must match the published superblock.
    Published(EncodedSuperblock),
}

impl PagePublicationSuperblocks {
    /// Serializes `previous` and pairs it with `publication`'s bytes for an in-progress attempt.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `previous` cannot be serialized.
    fn from_publication(
        previous: &Superblock,
        publication: &SuperblockPublication,
    ) -> Result<Self, Error> {
        Ok(Self::Attempted {
            previous: EncodedSuperblock::encode(previous)?,
            proposed: publication.encoded(),
        })
    }

    /// Returns `true` if `bytes` matches an expected superblock encoding for this publication
    /// state.
    fn contains(self, bytes: &[u8]) -> bool {
        match self {
            Self::Attempted { previous, proposed } => {
                bytes == previous.bytes() || bytes == proposed.bytes()
            }
            Self::Published(proposed) => bytes == proposed.bytes(),
        }
    }
}

/// Stores the root and address changes after replacement objects have been written.
pub(super) struct AppliedTree {
    /// Checked updates to original count fields outside reconstructed objects.
    pub(super) counts: Option<ProtectedCounts>,
    /// Replacement root and captured chunk allocations awaiting its publication.
    pub(super) retirement: RootRetirement,
    /// Physical spans eligible for release when the root is published.
    pub(super) freed: Vec<(FileRange, FreeClass)>,
    /// Superseded and replacement object identities for stored-reference updates.
    pub(super) relocations: BTreeMap<ObjectId, ObjectId>,
}

impl WriteEngine {
    /// Publishes a written tree through the session's persistent or non-persistent path.
    ///
    /// Stored-reference updates run after root publication. Non-persistent PAGE commits require
    /// a tree proved free of object references and retain superseded storage.
    /// For checked count updates, the editor journals increases before publication and decreases
    /// after it, preserving complete original header allocations that contain updated counts.
    /// For non-persistent commits without paging, the publisher restores allocation state saved
    /// after replacement placement if root publication is uncertain, keeping predecessor and
    /// replacement storage unavailable for reuse.
    ///
    /// # Errors
    ///
    /// Returns the count-preparation, count-write, publication, reference-update, or
    /// root-reclamation error. Errors after publication leave rollback disabled.
    pub(super) fn publish_tree(&mut self, tree: AppliedTree) -> Result<(), Error> {
        let AppliedTree {
            counts,
            retirement,
            freed,
            relocations,
        } = tree;
        let pending = retirement.into_pending_frees(freed, self.image.len());
        match counts {
            Some(counts) => {
                let end = PhysicalAddress::new(self.image.len());
                counts
                    .before_publication(self, pending)?
                    .at_end(end)?
                    .with_ordered_counts(relocations)
            }
            None => self
                .publish_pending_tree_excluding(pending, relocations, None, |_| Ok(()))
                .map_err(PublicationError::without_storage),
        }
    }

    /// Publishes a pending tree with optional storage exclusions through completion.
    ///
    /// With `storage`, checks publication inputs
    /// and passes the same exclusions through aggregate release, tail recycling, and root
    /// reclamation. Checks final allocator ranges, adopted EOA, and physical file length before
    /// calling `complete`. The caller establishes source qualification separately.
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] if an exclusion check fails. Returns
    /// [`PublicationError::Write`] for address-conversion, publication, reference-update, or
    /// root-reclamation errors. Returns the error from `complete` if completion fails.
    pub(in crate::edit) fn publish_pending_tree_excluding<T>(
        &mut self,
        pending: PendingRootFrees,
        relocations: BTreeMap<ObjectId, ObjectId>,
        storage: Option<&OriginalStorage>,
        complete: impl FnOnce(PublishedTree<'_>) -> Result<T, PublicationError>,
    ) -> Result<T, PublicationError> {
        let complete = |published: PublishedTree<'_>| {
            if let Some(storage) = storage {
                published.check_storage(storage)?;
            }
            complete(published)
        };
        let PendingRootFrees {
            root: new_root,
            batch,
        } = pending;
        let mut to_free = batch.into_stored(self.context.address_map())?;
        if let Some(storage) = storage {
            storage.exclude_publication(self, &to_free, TailPlacement::Anywhere)?;
        }
        if self.persist.is_some() {
            let root_reclamation = self.plan_root_reclamation(new_root, &mut to_free)?;
            self.commit_persisting_releasing_reserve_excluding(new_root, to_free, storage)?;
            if root_reclamation.is_some() {
                self.proved_free_of_references = true;
            }
            self.repoint_stored_references(&relocations)?;
            if let Some(reclamation) = root_reclamation {
                match storage {
                    Some(storage) => {
                        self.reclaim_root_metadata_excluding(reclamation, Some(storage))?
                    }
                    None => self.reclaim_root_metadata(reclamation)?,
                }
            }
            return complete(PublishedTree::new(self, new_root)?);
        }

        if self.fresh_page_boundary.is_some() {
            if let Some(storage) = storage
                && let Some(free_space::PageTransition::Pad { extent, .. }) =
                    self.space.page_padding(self.end_of_allocation()?)?
            {
                storage.exclude_extent(self, extent, SpaceClaim::Metadata)?;
            }
            self.pad_to_page()?;
            self.publish_nonpersisting_excluding(new_root, None, storage)?;
            return complete(PublishedTree::new(self, new_root)?);
        }

        if self.sync_policy == SyncPolicy::OnClose {
            self.publish_nonpersisting_excluding(new_root, None, storage)?;
            self.space.defer_freed_batch(to_free);
            self.repoint_stored_references(&relocations)?;
            return complete(PublishedTree::new(self, new_root)?);
        }

        // The publisher allocates no file storage after replacement placement. Restoring this
        // snapshot preserves every allocation a possibly published root can reference.
        let snapshot = self.snapshot_free();
        let mut trunc_to = self.release_freed(to_free)?;
        if let Some(aggregation) = self.aggregation {
            let end = self.context.address_map().to_physical(aggregation.eoa())?;
            if end.get() < self.image.len() {
                trunc_to = Some(end);
            }
        }
        let publication = self.publish_nonpersisting_excluding(new_root, trunc_to, storage);
        if publication.is_err() && self.publication != PublicationState::Published {
            self.restore_free(snapshot);
        }
        publication?;
        self.repoint_stored_references(&relocations)?;
        complete(PublishedTree::new(self, new_root)?)
    }

    /// Publishes a persistent commit and releases eligible unused aggregate spare.
    ///
    /// Reserves eligible sub-threshold manager storage during the first publication, then
    /// recycles it in a separate publication. Other commits use ordinary tail placement.
    /// Attempts to relocate a trailing manager allocation before truncating.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if aggregate planning, address resolution, or metadata
    /// serialization fails. Returns [`Error::EditUnsupported`] if the extension cannot be
    /// rewritten. Returns the image error if writing, synchronizing, or truncating fails.
    pub(in crate::edit) fn commit_persisting_releasing_reserve(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
    ) -> Result<(), Error> {
        self.commit_persisting_releasing_reserve_excluding(new_root, to_free, None)
            .map_err(PublicationError::without_storage)
    }

    /// Publishes a persistent commit with optional exclusions through aggregate and tail release.
    ///
    /// With `storage`, checks publication inputs before surrendering aggregate capacity and
    /// passes the same exclusions to each preserved, recycled, ordinary, or shrink publication.
    /// Uses the sequence of [`Self::commit_persisting_releasing_reserve`].
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] if an exclusion check fails. Returns
    /// [`PublicationError::Write`] for aggregate planning, address-resolution, metadata,
    /// publication, or truncation errors.
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit) fn commit_persisting_releasing_reserve_excluding(
        &mut self,
        new_root: PhysicalAddress,
        mut to_free: ReturnedExtents,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        if let Some(storage) = storage {
            storage.exclude_publication(self, &to_free, TailPlacement::Anywhere)?;
        }
        self.release_aggregates_for_tail(&mut to_free)?;
        if let Some(target) = self.recyclable_flat_tail() {
            self.publish_persisting_excluding(
                new_root,
                ReturnedExtents::default(),
                TailPlacement::Preserve,
                PublicationPurpose::Commit,
                storage,
            )?;
            match storage {
                Some(storage) => {
                    self.recycle_flat_tail_excluding(new_root, to_free, target, Some(storage))?
                }
                None => self.recycle_flat_tail(new_root, to_free, target)?,
            }
        } else {
            self.publish_persisting_excluding(
                new_root,
                to_free,
                TailPlacement::Anywhere,
                PublicationPurpose::Commit,
                storage,
            )?;
        }
        match storage {
            Some(storage) => {
                self.shrink_to_the_trailing_free_run_excluding(new_root, Some(storage))
            }
            None => self
                .shrink_to_the_trailing_free_run(new_root)
                .map_err(PublicationError::from),
        }
    }

    /// Relocates persistent manager blocks into earlier free space before truncating.
    ///
    /// Runs after the root publication makes the preceding commit's freed regions reusable.
    /// The manager tail must end at EOA or, for a flat file, adjoin a tracked free run reaching
    /// EOA. The combined run below and above the tail must meet the retention threshold in
    /// [`FreeList::release_trailing_run`].
    ///
    /// [`TailPlacement::ReuseOnly`] requires the replacement to fit below the old manager tail.
    /// The writer publishes the replacement with the current root before truncating.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if metadata serialization or address resolution fails. Returns
    /// the image error if writing, synchronizing, or truncating fails.
    pub(in crate::edit) fn shrink_to_the_trailing_free_run(
        &mut self,
        new_root: PhysicalAddress,
    ) -> Result<(), Error> {
        self.shrink_to_the_trailing_free_run_excluding(new_root, None)
            .map_err(PublicationError::without_storage)
    }

    /// Relocates a trailing manager allocation with optional original storage exclusions.
    ///
    /// Uses the eligibility and retention threshold of [`Self::shrink_to_the_trailing_free_run`].
    /// With `storage`, passes the exclusions to the [`TailPlacement::ReuseOnly`] publication.
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] if an exclusion check fails. Returns
    /// [`PublicationError::Write`] for address-resolution, metadata, publication, or truncation
    /// errors.
    pub(in crate::edit::commit) fn shrink_to_the_trailing_free_run_excluding(
        &mut self,
        new_root: PhysicalAddress,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        if self.sync_policy == SyncPolicy::OnClose {
            return Ok(());
        }
        let Some(persist) = self.persist.as_ref() else {
            return Ok(());
        };
        let (Some(tail_start), Some(tail_end)) = (
            persist.old_blocks.iter().map(|extent| extent.start()).min(),
            persist.old_blocks.iter().map(|extent| extent.end()).max(),
        ) else {
            return Ok(());
        };
        // A flat tail may have published reusable space above it. That space contains no live
        // allocations and can be released by the same manager rewrite.
        let eoa = self.end_of_allocation()?;
        if tail_end != eoa
            && (self.space.is_paged() || self.space.trailing_run_start(eoa) != tail_end)
        {
            return Ok(());
        }
        // Apply the retention threshold of `FreeList::release_trailing_run` to the combined
        // free run and old tail before attempting a rewrite.
        let run_start = self.space.trailing_run_start(tail_start);
        let required = tail_end
            .checked_distance_from(tail_start)
            .and_then(|length| length.checked_mul(2 * free_space::TRAILING_RESERVE_TAILS));
        if required
            .zip(eoa.checked_distance_from(run_start))
            .is_none_or(|(required, available)| available < required)
        {
            return Ok(());
        }
        match storage {
            Some(storage) => self.publish_persisting_excluding(
                new_root,
                ReturnedExtents::default(),
                TailPlacement::ReuseOnly,
                PublicationPurpose::Commit,
                Some(storage),
            ),
            None => self
                .commit_persisting(
                    new_root,
                    ReturnedExtents::default(),
                    TailPlacement::ReuseOnly,
                )
                .map_err(PublicationError::from),
        }
    }

    /// Verifies pending PAGE publication and clears its recovery state on success.
    ///
    /// The caller completes its ordering or synchronization barrier first. Later staged edits
    /// remain pending if verification fails.
    ///
    /// # Errors
    ///
    /// Returns the error from [`recover_page_publication`](Self::recover_page_publication).
    pub(in crate::edit) fn complete_page_publication(&mut self) -> Result<(), Error> {
        if self.fresh_page_boundary.is_some() && self.publication.attempted() {
            self.recover_page_publication()?;
            self.publication = PublicationState::Ready;
            self.page_publication_superblocks = None;
        }
        Ok(())
    }

    /// Adopts the published PAGE root and EOA after verifying the accepted superblock bytes.
    ///
    /// Other superblock fields must match the session's framing. Before consuming staged edits
    /// in another commit, the caller drains pending writes through a barrier.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the file bytes differ from the accepted image or
    /// superblock framing. Returns the read, serialization, or parsing error if recovery fails.
    pub(in crate::edit) fn recover_page_publication(&mut self) -> Result<(), Error> {
        let len = write::Superblock::new(self.context.superblock())?.encoded_size();
        let accepted = self
            .image
            .read_exact_at(self.context.signature().get(), len)?;
        let mut bytes = [0; write::Superblock::MAX_ENCODED_SIZE];
        let published = &mut bytes[..len];
        self.image
            .read_disk_at(self.context.signature().get(), published)?;
        let authorized = self
            .page_publication_superblocks
            .is_some_and(|expected| expected.contains(published));
        if *published != accepted || !authorized {
            return Err(Error::EditUnsupported(
                "PAGE publication bytes differ from the session image after a failed write; \
                 close and reopen the file before editing again",
            ));
        }
        let proposed = self.context.recover(published)?;
        self.context.adopt(proposed)?;
        Ok(())
    }

    /// Publishes the root and EOA after the content barrier, then applies any requested truncation.
    ///
    /// A non-persistent PAGE commit retains its File Space Info message and passes no truncation.
    ///
    /// # Errors
    ///
    /// Returns the address-conversion, serialization, write, synchronization, or truncation error.
    #[cfg(any(test, doc))]
    pub(in crate::edit) fn publish_nonpersisting(
        &mut self,
        new_root: PhysicalAddress,
        trunc_to: Option<PhysicalAddress>,
    ) -> Result<(), Error> {
        self.publish_nonpersisting_excluding(new_root, trunc_to, None)
            .map_err(PublicationError::without_storage)
    }

    /// Publishes a non-persistent root after checking optional original storage exclusions.
    ///
    /// With `storage`, checks allocator ranges and the proposed physical end before the content
    /// barrier. Uses the publication and truncation order of [`Self::publish_nonpersisting`].
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] if an allocator range overlaps protected storage
    /// or the proposed end is below a protected range end, or if range resolution fails.
    /// Returns [`PublicationError::Write`] for errors from [`Self::publish_nonpersisting`].
    pub(in crate::edit::commit) fn publish_nonpersisting_excluding(
        &mut self,
        new_root: PhysicalAddress,
        trunc_to: Option<PhysicalAddress>,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        let base = self.context.address_map();
        let new_eof = trunc_to.unwrap_or_else(|| PhysicalAddress::new(self.image.len()));
        if let Some(storage) = storage {
            storage.exclude_space(self)?;
            storage.check_end(new_eof)?;
        }
        self.barrier()?;
        if matches!(
            self.context.superblock().version(),
            SuperblockVersion::Two | SuperblockVersion::Three
        ) {
            // Adopt the proposed superblock after the publication write and barrier succeed.
            let mut new_sb = self.context.superblock().clone();
            new_sb.set_root_group_address(base.to_stored(new_root)?);
            new_sb.set_eof_address(EofAddress::new(new_eof.get()));
            // Preserve this session's status flags, including an active crash mark.
            new_sb.set_consistency_flags(self.held_status_flags)?;
            self.publish_superblock(self.context.propose(new_sb)?.encode()?)?;
        } else {
            let stored_root = base.to_stored(new_root)?;
            let mut superblock = self.context.superblock().clone();
            superblock.set_root_group_address(stored_root);
            superblock.set_eof_address(EofAddress::new(new_eof.get()));
            let proposed = self.context.propose(superblock)?;
            self.publication = PublicationState::Uncertain;
            self.note_superblock_eof(new_eof.get());
            self.repoint_v0v1_root(stored_root, new_eof)?;
            self.barrier()?;
            self.context.adopt(proposed)?;
            if self.sync_policy == SyncPolicy::Always {
                self.record_durable_eof();
            }
            self.publication = PublicationState::Published;
        }

        // Publish the smaller EOF before truncating, preserving a complete file if interrupted.
        if let Some(cut) = trunc_to {
            self.truncate_published(cut)?;
        }
        Ok(())
    }

    /// Records the regions a non-persisting commit vacated under the active reusable-space
    /// strategy, and returns the file position to truncate the file to when the flat free run
    /// reaches the end of allocation.
    ///
    /// Disabled strategies discard the regions. A non-persistent PAGE commit skips this step
    /// and retains every freed extent without making it reusable.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if the image ends below the base address, and
    /// [`FormatError::OffsetOverflow`] if the truncation point plus the base address exceeds
    /// [`u64::MAX`]. Returns [`FormatError::Internal`] if aggregate state exceeds EOA or the
    /// flat reusable-space strategy changes during release.
    pub(in crate::edit) fn release_freed(
        &mut self,
        to_free: ReturnedExtents,
    ) -> Result<Option<PhysicalAddress>, FormatError> {
        let eoa = self.end_of_allocation()?;
        if let Some(aggregation) = &mut self.aggregation {
            return aggregation
                .release_freed(
                    &mut self.space,
                    to_free.into_iter().map(|(extent, _)| extent),
                )?
                .map(|cut| self.context.address_map().to_physical(cut))
                .transpose();
        }
        self.space
            .release_freed(eoa, to_free.into_iter().map(|(extent, _)| extent))
            .map(|cut| self.context.address_map().to_physical(cut))
            .transpose()
    }

    /// Repoints stored references to object headers relocated by this commit.
    ///
    /// The caller publishes the replacement root first so the reference walk reads the
    /// committed tree. The writes end with a barrier under [`SyncPolicy`]. A failure between
    /// publication and that barrier can leave stale references in the committed tree.
    ///
    /// The walk is bounded by [`MAX_LINK_GRAPH_NODES`] and skipped after the tree has been
    /// proved free of object references.
    ///
    /// # Errors
    ///
    /// Returns the reference-planning, write, or barrier error.
    pub(in crate::edit::commit) fn repoint_stored_references(
        &mut self,
        relocations: &BTreeMap<ObjectId, ObjectId>,
    ) -> Result<(), Error> {
        if self.proved_free_of_references {
            return Ok(());
        }
        let plan = crate::reference_patch::plan(
            &self.opened_source(),
            self.context.superblock(),
            self.context.widths(),
            relocations,
            MAX_LINK_GRAPH_NODES,
        )?;
        // Cache only a complete proof that the tree contains no object references.
        if plan.proved_free_of_references() {
            self.proved_free_of_references = true;
        }
        if plan.is_empty() {
            return Ok(());
        }
        plan.apply(self)?;
        self.barrier()
    }

    /// Publishes `new_root` with replacement persistent free-space metadata.
    ///
    /// Writes the extension and manager blocks as one contiguous allocation according to
    /// `placement`. [`TailPlacement::Preserve`] excludes the current allocation from returned
    /// free space. [`TailPlacement::Recycle`] can reuse a reserved allocation after an earlier
    /// publication made it unreferenced. Returned extents follow ordinary threshold admission.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address resolution, metadata serialization, or aggregate
    /// reconciliation fails. Returns [`Error::EditUnsupported`] if the extension cannot be
    /// rewritten. Returns the image error if writing, synchronizing, or truncating fails. For
    /// PAGE, returns the errors from [`Self::commit_persisting_paged`].
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit) fn commit_persisting(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
        placement: TailPlacement,
    ) -> Result<(), Error> {
        self.publish_persisting(new_root, to_free, placement, PublicationPurpose::Commit)
    }

    /// Publishes replacement persistent managers for a commit or an allocation batch.
    ///
    /// The caller supplies the root and pending frees. During allocation publication, the editor
    /// retains the current root and leaves staged edits pending. The allocator excludes provisional
    /// allocations and published metadata from placement. The writer records complete manager
    /// allocations, including section-list padding.
    ///
    /// [`PublicationPurpose::Allocation`] drains explicit page buffers under
    /// [`SyncPolicy::OnClose`]. Staged commits use their general buffering policy.
    ///
    /// # Errors
    ///
    /// Returns metadata-planning, address-conversion, serialization, write, synchronization,
    /// and truncation errors.
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit) fn publish_persisting(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
        placement: TailPlacement,
        purpose: PublicationPurpose,
    ) -> Result<(), Error> {
        self.publish_persisting_excluding(new_root, to_free, placement, purpose, None)
            .map_err(PublicationError::without_storage)
    }

    /// Publishes persistent managers after checking optional original storage exclusions.
    ///
    /// With `storage`, checks allocator ranges, pending frees, old managers, and any recycled
    /// tail target before planning. Checks the complete metadata reservation and proposed end
    /// before writing the metadata. The caller restores its allocation snapshot after failure
    /// before publication. For PAGE sessions, calls [`Self::commit_persisting_paged_excluding`].
    ///
    /// With [`None`], uses the publication policy of [`Self::publish_persisting`].
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] for a storage overlap, an end below protected
    /// storage, or a range-resolution error. Returns [`PublicationError::Write`] for errors
    /// from [`Self::publish_persisting`].
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit) fn publish_persisting_excluding(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
        placement: TailPlacement,
        purpose: PublicationPurpose,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        // PAGE uses separate managers for each page type.
        if self.space.is_paged() {
            return match storage {
                Some(storage) => self.commit_persisting_paged_excluding(
                    new_root,
                    to_free,
                    placement,
                    purpose,
                    Some(storage),
                ),
                None => self
                    .commit_persisting_paged(new_root, to_free, placement, purpose)
                    .map_err(PublicationError::from),
            };
        }
        if let Some(storage) = storage {
            storage.exclude_publication(self, &to_free, placement)?;
        }
        let widths = self.context.widths();
        let offset_width = widths.offsets;
        let (strategy, threshold, page_size, mut old_blocks) = {
            // Only persistent commit paths call this method.
            let ps = self
                .persist
                .as_ref()
                .expect("commit_persisting is only called when persistence is armed");
            (
                ps.strategy,
                ps.threshold,
                ps.page_size,
                ps.old_blocks.clone(),
            )
        };
        if placement == TailPlacement::Preserve {
            old_blocks.clear();
        }
        let base = self.context.address_map();

        // Resolve the stored extension address before reading its object header.
        let old_ext_addr = base
            .to_physical(
                self.context
                    .superblock()
                    .superblock_extension_address()
                    .filter(|a| !a.is_undefined(offset_width))
                    .ok_or(Error::EditUnsupported(
                        "a persisting file has no superblock extension to update",
                    ))?,
            )?
            .get();

        // File Space Info has a fixed size, so placeholder addresses give the extension's length.
        let placeholder = file_space_info::persistent_single_manager(
            offset_width,
            strategy,
            threshold,
            page_size,
            RelativeAddress::ZERO,
            RelativeAddress::ZERO,
        );
        let ext_len = object_header::build_v2_object_header(
            &self.rewrite_extension_region(PhysicalAddress::new(old_ext_addr), &placeholder)?,
        )?
        .len() as u64;

        // Reserve from previously reusable space. This commit's pending frees remain live
        // until the root publication and cannot supply the tail reservation.
        let defer_frees = self.sync_policy == SyncPolicy::OnClose;
        let current_eoa = self.end_of_allocation()?;
        let limit = (placement == TailPlacement::ReuseOnly)
            .then(|| old_blocks.iter().map(|extent| extent.start()).min())
            .flatten();
        let recycled = if !defer_frees && let TailPlacement::Recycle(target) = placement {
            let layout =
                self.recycled_tail_layout(current_eoa, &to_free, &old_blocks, ext_len, target);
            if layout.is_none() {
                old_blocks.push(target);
            }
            layout
        } else {
            None
        };
        let empty_returned = ReturnedExtents::default();
        let (planned_frees, planned_old_blocks) = if defer_frees {
            (&empty_returned, &[][..])
        } else {
            (&to_free, old_blocks.as_slice())
        };
        let layout = if let Some(recycled) = recycled {
            recycled
        } else {
            self.flat_tail_layout(
                current_eoa,
                planned_frees,
                planned_old_blocks,
                ext_len,
                widths,
                limit,
                purpose,
            )?
        };
        let (post, managers, placed_at, tail_len, eoa) = layout.into_parts();
        if placed_at.is_none() && placement == TailPlacement::ReuseOnly {
            // The shrink pass requires a reusable allocation below the old tail.
            return Ok(());
        }
        let reused = placed_at.is_some();
        let ext_addr = placed_at.unwrap_or(current_eoa);
        let plan = managers.into_plan(ext_addr.checked_add(ext_len)?)?;
        // For a reused tail, truncate to the planned EOA after publication. The post-commit
        // free list excludes dropped trailing regions and the suffix released by
        // `FreeList::release_trailing_run`. An appended tail ends the file itself.
        let tail_end = ext_addr.checked_add(tail_len)?;
        let final_eoa = if reused { eoa } else { tail_end };
        debug_assert!(
            tail_end <= final_eoa,
            "the tail must end at or below the end-of-allocation it was placed under"
        );
        let final_eof = self.context.address_map().to_physical(final_eoa)?;
        let aggregation = self
            .aggregation
            .map(|state| state.reconcile(final_eoa))
            .transpose()?;

        let flat_block = match plan.blocks() {
            [] => None,
            [block] if block.kind() == ManagerKind::Flat => Some(block),
            [block] => {
                return Err(Error::Format(FormatError::Internal(format!(
                    "flat free-space plan produced a {:?} manager",
                    block.kind()
                )))
                .into());
            }
            _ => {
                return Err(Error::Format(FormatError::Internal(
                    "flat free-space plan produced more than one manager".into(),
                ))
                .into());
            }
        };

        // An empty free list is recorded with persistence enabled and undefined manager addresses.
        let ext_oh = if let Some(block) = flat_block {
            // The C library truncates the self-referential suffix above this EOA in
            // `H5MF_tidy_self_referential_fsm_hack` (`H5MF.c`, HDF5 1.10.11).
            // DRAW storage remains below that suffix.
            let eoa_pre_fsm = final_eoa;
            let info = file_space_info::persistent_single_manager(
                offset_width,
                strategy,
                threshold,
                page_size,
                block.header().start(),
                eoa_pre_fsm,
            );
            object_header::build_v2_object_header(
                &self.rewrite_extension_region(PhysicalAddress::new(old_ext_addr), &info)?,
            )?
        } else {
            // With no managers to allocate, libhdf5 records the final end of allocation
            // (`H5MF_settle_meta_data_fsm` and `H5MF__close_aggrfs` in `H5MF.c`, HDF5 1.14.6).
            let info = file_space_info::persistent_empty(
                offset_width,
                strategy,
                threshold,
                page_size,
                final_eoa,
            );
            object_header::build_v2_object_header(
                &self.rewrite_extension_region(PhysicalAddress::new(old_ext_addr), &info)?,
            )?
        };
        // The reservation uses the same fixed message size as the real extension.
        debug_assert_eq!(
            ext_oh.len() as u64,
            ext_len,
            "extension length must be stable across the placeholder and real messages"
        );

        let region = FreeExtent::new(ext_addr, ByteLength::new(tail_len)).ok_or(Error::Format(
            FormatError::OffsetOverflow {
                offset: ext_addr.get(),
                length: tail_len,
            },
        ))?;
        if let Some(storage) = storage {
            storage.exclude_extent(self, region, SpaceClaim::Metadata)?;
            storage.check_end(final_eof)?;
        }
        let new_old_blocks = vec![region];

        let manager = plan.encode(region.end())?.next().transpose()?;
        // The extension and manager blocks remain unreferenced until superblock publication.
        self.write_tail_block(region, ext_addr, &ext_oh)?;
        if let Some(manager) = manager {
            for (address, bytes) in manager.blocks() {
                self.write_tail_block(region, address, bytes)?;
            }
        }
        // Complete the content barrier before publishing the root, EOF, and extension.
        self.persistence_barrier(purpose)?;
        let mut new_sb = self.context.superblock().clone();
        new_sb.set_root_group_address(self.context.address_map().to_stored(new_root)?);
        new_sb.set_eof_address(EofAddress::new(final_eof.get()));
        new_sb.set_superblock_extension_address(Some(ext_addr));
        // Preserve any status flags held by this session.
        new_sb.set_consistency_flags(self.held_status_flags)?;
        let publication = self.context.propose(new_sb)?.encode()?;
        let confirmed = self
            .aggregation
            .as_ref()
            .is_none_or(|state| state.publication_confirmed);
        if let Some(state) = &mut self.aggregation {
            state.publication_confirmed = false;
        }
        self.publish_persistent_superblock(publication, purpose)?;

        self.space.adopt_flat_post_free(post);
        if defer_frees {
            self.space.defer_freed_batch(
                to_free.into_iter().chain(
                    old_blocks
                        .into_iter()
                        .map(|extent| (extent, FreeClass::Page(PageType::Meta))),
                ),
            );
        }
        self.fsm_dirty = false;
        self.persist = Some(PersistState {
            strategy,
            threshold,
            page_size,
            old_blocks: new_old_blocks,
        });
        self.aggregation = aggregation;
        if let Some(state) = &mut self.aggregation {
            state.publication_confirmed = false;
        }

        // Publish the smaller EOF before truncating. The adopted managers exclude the suffix.
        if final_eof < PhysicalAddress::new(self.image.len()) {
            self.truncate_persistent(final_eof, purpose)?;
        }

        // Record the file length associated with the published managers.
        self.fsm_len = self.image.len();
        if let Some(state) = &mut self.aggregation {
            state.publication_confirmed = confirmed;
        }
        Ok(())
    }

    /// Returns prospective flat free space and EOA after releasing trailing regions.
    ///
    /// The result includes eligible `to_free` and `old_blocks` spans under the session's
    /// retention threshold. Those spans remain live until publication, so this method computes
    /// a temporary list through [`SessionSpace::flat_post_free`].
    ///
    /// # Panics
    ///
    /// Panics if the session does not use a flat free-space strategy.
    pub(in crate::edit) fn flat_post_free(
        &self,
        eof: RelativeAddress,
        to_free: &ReturnedExtents,
        old_blocks: &[FreeExtent],
    ) -> (FreeList, RelativeAddress) {
        let extents = to_free
            .entries()
            .iter()
            .map(|&(extent, _)| extent)
            .chain(old_blocks.iter().copied());
        // PAGE sessions are dispatched before a flat tail is planned.
        self.space
            .flat_post_free(eof, extents)
            .expect("the flat commit tail requires a flat session strategy")
    }

    /// Reserves a flat manager tail and computes the free space and EOA to publish.
    ///
    /// Returns the prospective free list and its manager projection with the reserved stored address,
    /// reserved length, and EOA. The address is [`None`] when the caller must append at `current_eoa`.
    /// In that case, the returned EOA is `current_eoa`, before appending the tail.
    ///
    /// Reservations come from session free space. With a `limit`, only extents ending at or
    /// below it are eligible.
    /// Placement retries with a larger reservation when the serialized managers outgrow it.
    /// After bounded retries, the caller appends. Spare reservation bytes remain owned by
    /// the manager allocation until it is superseded.
    ///
    /// During allocation publication with a nonempty manager set, the writer rounds the complete
    /// extension and manager length to a power of two when representable, through
    /// [`flat_tail_capacity`]. The writer serializes spare bytes as section-list padding.
    ///
    /// The caller restores its allocation snapshot after a failure before publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the combined extension and manager length
    /// exceeds [`u64::MAX`].
    pub(in crate::edit) fn flat_tail_layout(
        &mut self,
        current_eoa: RelativeAddress,
        to_free: &ReturnedExtents,
        old_blocks: &[FreeExtent],
        ext_len: u64,
        widths: FormatWidths,
        limit: Option<RelativeAddress>,
        purpose: PublicationPurpose,
    ) -> Result<FlatTailLayout, FormatError> {
        /// Limits reservation retries when the serialized manager length increases.
        const ROUNDS: usize = 4;

        // Size the append fallback before trying reservations from reusable space.
        let (probe, _) = self.flat_post_free(current_eoa, to_free, old_blocks);
        let projection = FlatProjection::new(probe, widths)?;
        let appended_len = flat_tail_capacity(ext_len, projection.managers(), widths, purpose)?;
        let mut proposed = appended_len;

        for _ in 0..ROUNDS {
            let allocation = if let Some(limit) = limit {
                self.space
                    .allocate_flat_below(ByteLength::new(proposed), limit)
            } else {
                self.space
                    .allocate(ByteLength::new(proposed), AllocationClass::Metadata)
            };
            let Some(reserved) = allocation else {
                break;
            };
            let at = reserved.start();
            let (mut post, eoa) = self.flat_post_free(current_eoa, to_free, old_blocks);
            // Exclude the released suffix before sizing the managers. The tail reservation
            // has already been removed from this list, so the trailing run starts at or
            // above the reservation's end.
            let eoa = post.release_trailing_run(eoa, ByteLength::new(proposed));
            let projection = match FlatProjection::new(post, widths) {
                Ok(projection) => projection,
                Err(error) => {
                    self.space
                        .return_allocation(reserved, AllocationClass::Metadata);
                    return Err(error);
                }
            };
            let len = match flat_tail_capacity(ext_len, projection.managers(), widths, purpose) {
                Ok(len) => len,
                Err(error) => {
                    self.space
                        .return_allocation(reserved, AllocationClass::Metadata);
                    return Err(error);
                }
            };
            if projection.is_empty() && len < proposed {
                self.space
                    .return_allocation(reserved, AllocationClass::Metadata);
                break;
            }
            if len <= proposed {
                debug_assert!(
                    reserved.end() <= eoa,
                    "a reused tail at {at:?} of {proposed} bytes runs past the end-of-allocation \
                     {eoa:?} it was placed under"
                );
                return Ok(projection.place(Some(at), proposed, eoa));
            }
            self.space
                .return_allocation(reserved, AllocationClass::Metadata);
            proposed = len;
        }
        // Append beyond the current EOA, retaining the prospective free list below the tail.
        Ok(projection.place(None, appended_len, current_eoa))
    }

    /// Publishes the root, extension, and final per-class free sections of a persistent PAGE edit.
    ///
    /// Plans the complete metadata reservation before writing. The serialized managers and the
    /// adopted session state include the same page tails and admitted gaps. Both exclude occupied
    /// extension and manager allocations, including owned padding. Placement uses appended pages
    /// or space already free before this publication. Pending object frees and superseded
    /// managers cannot fund it.
    ///
    /// Writes the planned blocks before publishing their addresses in the superblock. Publishes
    /// a smaller EOA before truncating the file, and adopts the planned state after publication
    /// and any truncation succeed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the persistent extension cannot be updated,
    /// a format error if planning or serialization fails, or an I/O error if writing,
    /// synchronization, or truncation fails.
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit) fn commit_persisting_paged(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
        placement: TailPlacement,
        purpose: PublicationPurpose,
    ) -> Result<(), Error> {
        self.commit_persisting_paged_excluding(new_root, to_free, placement, purpose, None)
            .map_err(PublicationError::without_storage)
    }

    /// Publishes persistent PAGE managers with optional original storage exclusions.
    ///
    /// With `storage`, checks publication inputs and existing-page padding before padding the
    /// file. Checks the complete planned metadata reservation, appended page suffix, and proposed
    /// end before consuming the reservation or writing its content. Uses the publication and
    /// adoption order of [`Self::commit_persisting_paged`].
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] for a storage overlap, an end below protected
    /// storage, or a range-resolution error. Returns [`PublicationError::Write`] for errors
    /// from [`Self::commit_persisting_paged`].
    ///
    /// # Panics
    ///
    /// Panics if persistence is disabled.
    pub(in crate::edit::commit) fn commit_persisting_paged_excluding(
        &mut self,
        new_root: PhysicalAddress,
        to_free: ReturnedExtents,
        placement: TailPlacement,
        purpose: PublicationPurpose,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        if let Some(storage) = storage {
            storage.exclude_publication(self, &to_free, placement)?;
            if let Some(free_space::PageTransition::Pad { extent, .. }) =
                self.space.page_padding(self.end_of_allocation()?)?
            {
                storage.exclude_extent(self, extent, SpaceClaim::Metadata)?;
            }
        }
        let widths = self.context.widths();
        let offset_width = widths.offsets;
        let (strategy, threshold, page_size, old_blocks) = {
            // Only persistent commit paths call this method.
            let ps = self
                .persist
                .as_ref()
                .expect("commit_persisting is only called when persistence is armed");
            (
                ps.strategy,
                ps.threshold,
                ps.page_size,
                ps.old_blocks.clone(),
            )
        };

        let base = self.context.address_map();

        // Record existing tail padding before planning the metadata reservation.
        self.pad_to_page()?;

        // Resolve the stored extension address before reading its object header.
        let old_ext_addr = base
            .to_physical(
                self.context
                    .superblock()
                    .superblock_extension_address()
                    .filter(|a| !a.is_undefined(offset_width))
                    .ok_or(Error::EditUnsupported(
                        "a persisting file has no superblock extension to update",
                    ))?,
            )?
            .get();

        // Placeholder addresses give the extension's length before placement.
        let placeholder = file_space_info::persistent_managers(
            strategy,
            threshold,
            page_size,
            [DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
            RelativeAddress::ZERO,
        );
        let source = self.image();
        let predecessor = object_header::ExtensionReconstruction::read(
            source,
            PhysicalAddress::new(old_ext_addr),
            base,
            self.context.widths(),
        )?;
        let header = object_header::NormalizedHeader::new(&predecessor.rewrite(&placeholder)?)?;
        let geometry = header.geometry()?;

        let defer_frees = self.sync_policy == SyncPolicy::OnClose;
        let current_eoa = self.end_of_allocation()?;
        let (planned_frees, planned_old_blocks) = if defer_frees {
            (&[][..], &[][..])
        } else {
            (to_free.entries(), old_blocks.as_slice())
        };
        let Some(plan) = paged_persistence::PagedPersistencePlan::new(
            &self.space,
            current_eoa,
            planned_frees,
            planned_old_blocks,
            &geometry,
            placement == TailPlacement::ReuseOnly,
        )?
        else {
            return Ok(());
        };
        let (tail, extension, slots, blocks, coverage) = plan.into_parts();
        let region = coverage.reservation();
        let ext_addr = extension
            .first()
            .ok_or_else(|| FormatError::Internal("a PAGE extension has no chunks".into()))?
            .start();
        let final_eoa = tail.final_eoa;
        let reused = !tail.appended;
        let info = if blocks.is_empty() {
            file_space_info::persistent_empty(
                offset_width,
                strategy,
                threshold,
                page_size,
                final_eoa,
            )
        } else {
            file_space_info::persistent_managers(
                strategy,
                threshold,
                page_size,
                slots.map(|address| {
                    if address.is_undefined(offset_width) {
                        DecodedRelativeAddress::Undefined
                    } else {
                        DecodedRelativeAddress::Defined(address)
                    }
                }),
                final_eoa,
            )
        };
        let final_header = object_header::NormalizedHeader::new(&predecessor.rewrite(&info)?)?;
        let final_geometry = final_header.geometry()?;
        let ext_oh = final_geometry
            .into_placed_allocation(extension.iter().map(|allocation| allocation.range()))?;
        let physical_region =
            FileRange::new(base.to_physical(region.start())?, region.len().get())?;
        let final_eof = base.to_physical(final_eoa)?;
        if let Some(storage) = storage {
            storage.exclude_extent(self, region, SpaceClaim::Metadata)?;
            if !reused && let Some(padding) = FreeExtent::between(region.end(), final_eoa) {
                storage.exclude_extent(self, padding, SpaceClaim::Metadata)?;
            }
            storage.check_end(final_eof)?;
        }

        if reused {
            let reserved = self
                .space
                .reservation_batch(1)
                .reserve(tail.reservation_request());
            if reserved.as_ref().map(|reservation| reservation.extent()) != Some(tail.allocation) {
                return Err(FormatError::Internal(
                    "a PAGE tail reservation differs from its pure plan".into(),
                )
                .into());
            }
        } else {
            self.begin_page(PageType::Meta)?;
        }
        // Retain complete owned blocks for reclamation, excluding admitted free gaps.
        let new_old_blocks = coverage.into_retirement();

        // The extension and manager blocks remain unreferenced until superblock publication.
        self.write_paged_content(region, physical_region, &ext_oh, &blocks)?;
        // Extend an appended reservation to the page-aligned EOF computed by the plan.
        if !reused {
            self.pad_zeros_to(final_eof.get())?;
        }
        // Complete the content barrier before publishing the root, EOF, and extension.
        self.persistence_barrier(purpose)?;
        let mut new_sb = self.context.superblock().clone();
        new_sb.set_root_group_address(self.context.address_map().to_stored(new_root)?);
        new_sb.set_eof_address(EofAddress::new(final_eof.get()));
        new_sb.set_superblock_extension_address(Some(ext_addr));
        // Preserve the crash mark throughout a page-buffered session.
        new_sb.set_consistency_flags(self.held_status_flags)?;
        self.publish_persistent_superblock(self.context.propose(new_sb)?.encode()?, purpose)?;

        // Complete EOF publication before removing the trailing suffix.
        if final_eof < PhysicalAddress::new(self.image.len()) {
            self.truncate_persistent(final_eof, purpose)?;
        }

        // Adopt prospective free space after publication and any truncation succeed.
        self.space.adopt_paged_post_free(tail.post, !reused, None);
        if defer_frees {
            self.space.defer_freed_batch(
                to_free.into_iter().chain(
                    old_blocks
                        .into_iter()
                        .map(|extent| (extent, FreeClass::Page(PageType::Meta))),
                ),
            );
        }
        self.fsm_dirty = false;
        self.persist = Some(PersistState {
            strategy,
            threshold,
            page_size,
            old_blocks: new_old_blocks,
        });
        // The rewritten managers describe persistent free sections at this file length.
        self.fsm_len = self.image.len();
        Ok(())
    }

    /// Writes extension chunks and managers in address order, zeroing intervening free gaps.
    ///
    /// The caller passes the stored reservation and its resolved physical range, then completes
    /// the content barrier before writing the superblock references.
    ///
    /// # Errors
    ///
    /// Returns source write errors, [`FormatError::OffsetOverflow`] if address calculations
    /// overflow, or [`FormatError::Internal`] if a range or block differs from the plan.
    fn write_paged_content(
        &mut self,
        reservation: FreeExtent,
        physical: FileRange,
        extension: &ObjectHeaderAllocation<'_>,
        managers: &[EncodedManager],
    ) -> Result<(), Error> {
        let mut blocks = managers
            .iter()
            .flat_map(EncodedManager::blocks)
            .collect::<Vec<_>>();
        blocks.sort_unstable_by_key(|(address, _)| *address);
        let mut blocks = blocks.into_iter().peekable();
        let mut extension = extension.chunk_encodings().peekable();
        let mut chunk_buffer = Vec::new();
        let mut cursor = reservation.start();
        loop {
            let next_extension = extension.peek().map(|(address, _)| *address);
            let next_manager = blocks.peek().map(|(address, _)| *address);
            let Some(address) = next_extension.into_iter().chain(next_manager).min() else {
                break;
            };
            if let Some(gap) = FreeExtent::between(cursor, address) {
                let offset = gap
                    .start()
                    .checked_distance_from(reservation.start())
                    .ok_or_else(|| {
                        FormatError::Internal("a PAGE gap precedes its reservation".into())
                    })?;
                self.image.fill_zeros(FileRange::new(
                    physical.start().checked_add(offset)?,
                    gap.len().get(),
                )?)?;
            }
            if next_extension == Some(address) {
                let (address, encoding) = extension.next().ok_or_else(|| {
                    FormatError::Internal("a PAGE extension chunk is missing".into())
                })?;
                chunk_buffer.resize(encoding.encoded_len(), 0);
                encoding
                    .encode_into(&mut chunk_buffer)
                    .map_err(FormatError::from)?;
                self.write_tail_block(reservation, address, &chunk_buffer)?;
                cursor = address.checked_add(chunk_buffer.len() as u64)?;
            } else {
                let (address, bytes) = blocks.next().ok_or_else(|| {
                    FormatError::Internal("a PAGE manager block is missing".into())
                })?;
                self.write_tail_block(reservation, address, bytes)?;
                cursor = address.checked_add(bytes.len() as u64)?;
            }
        }
        if let Some(gap) = FreeExtent::between(cursor, reservation.end()) {
            let offset = gap
                .start()
                .checked_distance_from(reservation.start())
                .ok_or_else(|| {
                    FormatError::Internal("a PAGE gap precedes its reservation".into())
                })?;
            self.image.fill_zeros(FileRange::new(
                physical.start().checked_add(offset)?,
                gap.len().get(),
            )?)?;
        }
        Ok(())
    }

    pub(in crate::edit::commit) fn publish_root_address_only(
        &mut self,
        new_root: PhysicalAddress,
    ) -> Result<(), Error> {
        let stored_root = self.context.address_map().to_stored(new_root)?;
        if matches!(
            self.context.superblock().version(),
            SuperblockVersion::Two | SuperblockVersion::Three
        ) {
            let mut superblock = self.context.superblock().clone();
            superblock.set_root_group_address(stored_root);
            superblock.set_consistency_flags(self.held_status_flags)?;
            return self.publish_superblock(self.context.propose(superblock)?.encode()?);
        }
        let mut superblock = self.context.superblock().clone();
        superblock.set_root_group_address(stored_root);
        let proposed = self.context.propose(superblock)?;
        self.publication = PublicationState::Uncertain;
        self.write_v0v1_root_entry(stored_root)?;
        self.barrier()?;
        self.context.adopt(proposed)?;
        if self.sync_policy == SyncPolicy::Always {
            self.record_durable_eof();
        }
        self.publication = PublicationState::Published;
        Ok(())
    }

    pub(in crate::edit::commit) fn v0v1_root_entry_tail_range(
        &self,
    ) -> Result<Option<FileRange>, FormatError> {
        let Some(oh_addr_offset) = self.v0v1_root_oh_addr_offset() else {
            return Ok(None);
        };
        let tail_offset = oh_addr_offset
            .checked_add(u64::from(self.context.widths().offsets.get()))
            .ok_or(FormatError::OffsetOverflow {
                offset: oh_addr_offset,
                length: u64::from(self.context.widths().offsets.get()),
            })?;
        FileRange::new(
            PhysicalAddress::new(tail_offset),
            ROOT_ENTRY_TAIL_LEN as u64,
        )
        .map(Some)
    }

    fn v0v1_root_oh_addr_offset(&self) -> Option<u64> {
        let fixed_prefix_len = match self.context.superblock().version() {
            SuperblockVersion::Zero => V0_FIXED_PREFIX_LEN,
            SuperblockVersion::One => V1_FIXED_PREFIX_LEN,
            SuperblockVersion::Two | SuperblockVersion::Three => return None,
        };
        let offset_size = u64::from(self.context.widths().offsets.get());
        let length_size = u64::from(self.context.widths().lengths.get());
        Some(
            self.context.signature().get()
                + fixed_prefix_len
                + V0_V1_ROOT_ENTRY_SLOT_INDEX * offset_size
                + length_size,
        )
    }

    fn write_v0v1_root_entry(&mut self, new_root: RelativeAddress) -> Result<(), Error> {
        let offset_size = self.context.widths().offsets.get();
        let Some(oh_addr_offset) = self.v0v1_root_oh_addr_offset() else {
            let version = self.context.superblock().version();
            return Err(FormatError::Internal(format!(
                "v0/v1 root update called for superblock version {version:?}"
            ))
            .into());
        };
        let offset_len = usize::from(offset_size);
        let mut entry = [0u8; MAX_OFFSET_LEN + ROOT_ENTRY_TAIL_LEN];
        entry[..offset_len].copy_from_slice(&new_root.get().to_le_bytes()[..offset_len]);
        self.write_at(oh_addr_offset, &entry[..offset_len + ROOT_ENTRY_TAIL_LEN])
    }

    /// Publishes `new_eof` in the superblock without updating the root group address.
    pub(in crate::edit) fn publish_eof_only(
        &mut self,
        new_eof: PhysicalAddress,
    ) -> Result<(), Error> {
        if matches!(
            self.context.superblock().version(),
            SuperblockVersion::Two | SuperblockVersion::Three
        ) {
            let mut superblock = self.context.superblock().clone();
            superblock.set_eof_address(EofAddress::new(new_eof.get()));
            superblock.set_consistency_flags(self.held_status_flags)?;
            return self.publish_superblock(self.context.propose(superblock)?.encode()?);
        }
        self.context.require_range(FileRange::new(new_eof, 0)?)?;
        let mut superblock = self.context.superblock().clone();
        superblock.set_eof_address(EofAddress::new(new_eof.get()));
        let proposed = self.context.propose(superblock)?;
        self.publication = PublicationState::Uncertain;
        self.note_superblock_eof(new_eof.get());
        self.write_v0v1_eof(new_eof)?;
        self.barrier()?;
        self.context.adopt(proposed)?;
        if self.sync_policy == SyncPolicy::Always {
            self.record_durable_eof();
        }
        self.publication = PublicationState::Published;
        Ok(())
    }

    pub(in crate::edit) fn write_v0v1_eof(
        &mut self,
        new_eof: PhysicalAddress,
    ) -> Result<(), Error> {
        let offset_size = self.context.superblock().offset_size().get();
        let fixed_prefix_len = match self.context.superblock().version() {
            SuperblockVersion::Zero => V0_FIXED_PREFIX_LEN,
            SuperblockVersion::One => V1_FIXED_PREFIX_LEN,
            version => {
                return Err(FormatError::Internal(format!(
                    "v0/v1 EOF update called for superblock version {version:?}"
                ))
                .into());
            }
        };
        let eof_offset = self.context.signature().get()
            + fixed_prefix_len
            + V0_V1_EOF_SLOT_INDEX * u64::from(offset_size);
        self.write_at(
            eof_offset,
            &new_eof.get().to_le_bytes()[..usize::from(offset_size)],
        )
    }

    /// Publishes a replacement root and EOF in a version 0 or 1 superblock.
    ///
    /// Clears the root symbol-table entry's cached metadata and writes the object-header
    /// address last. These fields are defined in "Format Signature and Superblock" and
    /// ["Symbol Table Entry"][entry] of the [format specification, version 4.0][spec].
    ///
    /// # Errors
    ///
    /// Returns the write error if a field cannot be updated.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
    /// [entry]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltableentry
    fn repoint_v0v1_root(
        &mut self,
        new_root: RelativeAddress,
        new_eof: PhysicalAddress,
    ) -> Result<(), Error> {
        self.write_v0v1_eof(new_eof)?;
        let Some(oh_addr_off) = self.v0v1_root_oh_addr_offset() else {
            let version = self.context.superblock().version();
            return Err(FormatError::Internal(format!(
                "v0/v1 root update called for superblock version {version:?}"
            ))
            .into());
        };
        let offset_len = usize::from(self.context.widths().offsets.get());
        let cache_off = oh_addr_off + offset_len as u64;
        self.write_at(cache_off, &[0u8; 4])?; // cache type = none
        self.write_at(cache_off + 8, &[0u8; 16])?; // clear scratch-pad
        self.write_at(oh_addr_off, &new_root.get().to_le_bytes()[..offset_len])?;
        Ok(())
    }

    /// Marks publication uncertain before writing, then adopts the superblock after its barrier.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the proposal's format or address domain differs
    /// from the current context. Returns the write or barrier error if publication fails.
    /// Retains [`PublicationState::Uncertain`] on error.
    fn publish_superblock(&mut self, publication: SuperblockPublication) -> Result<(), Error> {
        self.publish_persistent_superblock(publication, PublicationPurpose::Commit)
    }

    /// Adopts the superblock after its write and the selected publication barrier succeed.
    ///
    /// Sets [`PublicationState::Uncertain`] before writing and retains it on failure.
    ///
    /// # Errors
    ///
    /// Returns the write, barrier, or context-adoption error.
    fn publish_persistent_superblock(
        &mut self,
        publication: SuperblockPublication,
        purpose: PublicationPurpose,
    ) -> Result<(), Error> {
        let page_superblocks = if self.fresh_page_boundary.is_some() {
            Some(PagePublicationSuperblocks::from_publication(
                self.context.superblock(),
                &publication,
            )?)
        } else {
            None
        };
        let proposed = publication.encoded();
        self.publication = PublicationState::Uncertain;
        self.page_publication_superblocks = page_superblocks;
        self.note_superblock_eof(publication.eof_address());
        self.write_at(self.context.signature().get(), publication.bytes())?;
        self.persistence_barrier(purpose)?;
        self.context.adopt(publication.into_proposed())?;
        if self.sync_policy == SyncPolicy::Always {
            self.record_durable_eof();
        }
        self.publication = PublicationState::Published;
        if self.fresh_page_boundary.is_some() {
            self.page_publication_superblocks =
                Some(PagePublicationSuperblocks::Published(proposed));
        }
        Ok(())
    }

    /// Truncates after confirmed EOF publication and applies the session's barrier.
    ///
    /// # Errors
    ///
    /// Returns the truncation or barrier error.
    pub(in crate::edit) fn truncate_published(
        &mut self,
        cut: PhysicalAddress,
    ) -> Result<(), Error> {
        self.truncate_persistent(cut, PublicationPurpose::Commit)
    }

    /// Truncates to the confirmed EOF and applies the selected publication barrier.
    ///
    /// # Errors
    ///
    /// Returns the truncation or barrier error.
    fn truncate_persistent(
        &mut self,
        cut: PhysicalAddress,
        purpose: PublicationPurpose,
    ) -> Result<(), Error> {
        debug_assert_eq!(self.publication, PublicationState::Published);
        if cut.get() < self.highest_superblock_eof_since_sync.max(self.durable_eof) {
            self.sync_durable_superblock()?;
        }
        self.image.truncate(cut.get())?;
        self.persistence_barrier(purpose)
    }

    /// Drains allocation writes or applies the staged commit's buffering boundary.
    ///
    /// [`SyncPolicy::Always`] synchronizes file content and metadata. Under
    /// [`SyncPolicy::OnClose`], allocation publication drains every buffering mode, while staged
    /// commits use the general ordering barrier.
    ///
    /// # Errors
    ///
    /// Returns the buffered-write or synchronization error.
    fn persistence_barrier(&mut self, purpose: PublicationPurpose) -> Result<(), Error> {
        match (purpose, self.sync_policy) {
            (PublicationPurpose::Allocation, SyncPolicy::OnClose) => self.image.flush(),
            _ => self.barrier(),
        }
    }
}

/// Returns the flat publication allocation length with optional spare capacity.
///
/// For [`PublicationPurpose::Allocation`] with a nonempty manager set, rounds the complete
/// extension and manager length up to a power of two. Returns the serialized length if rounding
/// would overflow or the section-list capacity exceeds the file's length width. For staged
/// commits and empty manager sets, also returns the serialized length.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the combined extension and manager length exceeds
/// [`u64::MAX`].
fn flat_tail_capacity(
    ext_len: u64,
    managers: &ManagerProjection,
    widths: FormatWidths,
    purpose: PublicationPurpose,
) -> Result<u64, FormatError> {
    let manager_len = managers.encoded_len();
    let len = ext_len
        .checked_add(manager_len)
        .ok_or(FormatError::OffsetOverflow {
            offset: ext_len,
            length: manager_len,
        })?;
    if managers.is_empty() || matches!(purpose, PublicationPurpose::Commit) {
        return Ok(len);
    }
    let Some(capacity) = len.checked_next_power_of_two() else {
        return Ok(len);
    };
    let overhead = ext_len
        .checked_add(hdf5_pure_format::__private::free_space_manager_header_len(
            widths,
        ))
        .ok_or(FormatError::OffsetOverflow {
            offset: ext_len,
            length: hdf5_pure_format::__private::free_space_manager_header_len(widths),
        })?;
    let maximum = u64::MAX >> (64 - 8 * widths.lengths.get());
    if capacity - overhead > maximum {
        return Ok(len);
    }
    Ok(capacity)
}

// Section `subsec_fmt4_boot_super`, version 4.0: fixed superblock prefix sizes preceding the
// Base Address field in superblock versions 0 and 1, and the End of File Address slot index.
const V0_FIXED_PREFIX_LEN: u64 = 24;
const V1_FIXED_PREFIX_LEN: u64 = 28;
const V0_V1_EOF_SLOT_INDEX: u64 = 2;

// Section `subsec_fmt4_boot_super` and `subsec_fmt4_infra_symboltableentry`, version 4.0:
// the root symbol-table entry starts after four offset-width addresses and carries an
// offset-width object header address (at most 8 bytes) followed by a 24-byte tail (4-byte
// cache type, 4-byte reserved field, and 16-byte scratch-pad space).
const V0_V1_ROOT_ENTRY_SLOT_INDEX: u64 = 4;
const ROOT_ENTRY_TAIL_LEN: usize = 24;
const MAX_OFFSET_LEN: usize = 8;

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_space::__private::Extent;
    use hdf5_pure_space::__private::ManagerSections;
    use hdf5_pure_space::__private::{AdmittedFreeSnapshot, FreeList};
    use rstest::rstest;

    use super::{ManagerProjection, PublicationPurpose};
    use crate::free_space_manager;

    #[rstest]
    #[case::empty(1000, 0, 8, PublicationPurpose::Allocation, None)]
    #[case::staged(1000, 1, 8, PublicationPurpose::Commit, None)]
    #[case::narrow(1000, 1, 2, PublicationPurpose::Allocation, Some(2048))]
    #[case::wide(1000, 1, 8, PublicationPurpose::Allocation, Some(2048))]
    #[case::length_limit(60_000, 1000, 2, PublicationPurpose::Allocation, None)]
    fn flat_tail_capacity_preserves_representable_manager_allocations(
        #[case] ext_len: u64,
        #[case] sections: u64,
        #[case] lengths: u8,
        #[case] purpose: PublicationPurpose,
        #[case] capacity: Option<u64>,
    ) {
        let widths = FormatWidths::from_sizes(8, lengths).unwrap();
        let managers = ManagerSections::flat(
            (0..sections)
                .map(|i| Extent::new(RelativeAddress::new(i * 2), ByteLength::new(1)).unwrap()),
        );
        let minimum = ext_len + free_space_manager::manager_blocks_len(&managers, widths).unwrap();
        let free = FreeList::from_sorted(
            (0..sections)
                .map(|i| Extent::new(RelativeAddress::new(i * 2), ByteLength::new(1)).unwrap()),
        )
        .unwrap();
        let projection = ManagerProjection::new(AdmittedFreeSnapshot::flat(&free), widths).unwrap();
        let actual = super::flat_tail_capacity(ext_len, &projection, widths, purpose).unwrap();
        assert_eq!(actual, capacity.unwrap_or(minimum));
        assert!(actual >= minimum);
        assert!(actual < 2 * minimum);
    }
}

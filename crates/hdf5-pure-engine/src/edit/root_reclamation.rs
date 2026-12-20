//! Reuse of a superseded root header after publication.

use alloc::string::ToString;
use alloc::vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::ReturnedExtents;

use super::FreeClass;
use super::FreeExtent;
use super::SyncPolicy;
use super::WriteEngine;
use crate::edit::commit::{OriginalStorage, PublicationError, SpaceClaim};
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpaceStrategy;

/// Holds equal-sized root-header extents for a post-publication copy.
pub(super) struct RootReclamation {
    /// The superseded extent withheld from ordinary free-section admission.
    target: FreeExtent,
    /// The replacement extent released after publishing the copied header.
    source: FreeExtent,
}

impl WriteEngine {
    /// Reserves a sub-threshold root header for reuse after publishing its replacement.
    ///
    /// Returns `None` unless both headers occupy one chunk of the same size, the replacement
    /// is at a higher address, and the old root has no incoming hard link. Reuse requires
    /// persistent [`FileSpaceStrategy::FsmAggr`] and a prospective tree proved free of object
    /// references. Removes the reserved extent from `to_free`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address resolution fails. Returns errors from
    /// [`Self::oh_chunk_spans`] when reading the replacement header and from
    /// [`prove_free_of_references`](crate::reference_patch::prove_free_of_references) when
    /// inspecting the prospective tree.
    pub(super) fn plan_root_reclamation(
        &self,
        new_root: PhysicalAddress,
        to_free: &mut ReturnedExtents,
    ) -> Result<Option<RootReclamation>, Error> {
        if self.sync_policy == SyncPolicy::OnClose {
            return Ok(None);
        }
        let Some(persist) = &self.persist else {
            return Ok(None);
        };
        if persist.strategy != FileSpaceStrategy::FsmAggr {
            return Ok(None);
        }
        if !to_free.entries().iter().any(|&(extent, _)| {
            extent.start() == self.context.superblock().root_group_address()
                && extent.len() < persist.threshold
        }) {
            return Ok(None);
        }
        let old_root = self
            .context
            .address_map()
            .to_physical(self.context.superblock().root_group_address())?;
        if old_root >= new_root {
            return Ok(None);
        }
        let Ok(old_spans) = self.oh_chunk_spans(old_root) else {
            return Ok(None);
        };
        let [target_range] = old_spans.as_slice() else {
            return Ok(None);
        };
        if ByteLength::new(target_range.length()) >= persist.threshold {
            return Ok(None);
        }
        let new_spans = self.oh_chunk_spans(new_root)?;
        let [source_range] = new_spans.as_slice() else {
            return Ok(None);
        };
        if source_range.length() != target_range.length() {
            return Ok(None);
        }
        let Some(incoming) = self.count_incoming_hard_links() else {
            return Ok(None);
        };
        if incoming.incoming(ObjectId::new(old_root)).is_some() {
            return Ok(None);
        }
        let Some(target) = self.stored_extent(*target_range) else {
            return Ok(None);
        };
        let Some(source) = self.stored_extent(*source_range) else {
            return Ok(None);
        };
        let Some(index) = to_free
            .entries()
            .iter()
            .position(|&(extent, _)| extent == target)
        else {
            return Ok(None);
        };
        if !self.proved_free_of_references {
            let mut prospective = self.context.superblock().clone();
            prospective.set_root_group_address(self.context.address_map().to_stored(new_root)?);
            if !crate::reference_patch::prove_free_of_references(
                &self.opened_source(),
                &prospective,
                self.context.widths(),
                super::MAX_LINK_GRAPH_NODES,
            )? {
                return Ok(None);
            }
        }
        to_free.remove(index);
        Ok(Some(RootReclamation { target, source }))
    }

    /// Copies a committed root into its reserved extent and publishes that location.
    ///
    /// The caller must first publish the replacement root. The superseded extent is then
    /// unreferenced and available for the copy. The replacement extent is released through
    /// ordinary threshold admission when publishing the copied header.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading, address resolution, or metadata serialization
    /// fails. Returns [`Error::Io`] if writing, synchronizing, or truncating fails.
    pub(super) fn reclaim_root_metadata(
        &mut self,
        reclamation: RootReclamation,
    ) -> Result<(), Error> {
        self.reclaim_root_metadata_excluding(reclamation, None)
            .map_err(PublicationError::without_storage)
    }

    /// Copies and publishes a committed root with optional original storage exclusions.
    ///
    /// The caller first publishes the replacement root, as in [`Self::reclaim_root_metadata`].
    /// With `storage`, checks the complete copy target and returned source before reading or
    /// writing the copy, and passes the same exclusions through subsequent persistent publications.
    ///
    /// # Errors
    ///
    /// Returns [`PublicationError::Storage`] if an exclusion check fails. Returns
    /// [`PublicationError::Write`] for read, write, address-resolution, metadata, publication,
    /// or truncation errors.
    pub(in crate::edit) fn reclaim_root_metadata_excluding(
        &mut self,
        reclamation: RootReclamation,
        storage: Option<&OriginalStorage>,
    ) -> Result<(), PublicationError> {
        let RootReclamation { target, source } = reclamation;
        if let Some(storage) = storage {
            storage.exclude_extent(self, target, SpaceClaim::RootCopy)?;
            storage.exclude_extent(self, source, SpaceClaim::Retirement(FreeClass::Dead))?;
        }
        let source_addr = self
            .context
            .address_map()
            .to_physical(source.start())?
            .get();
        let target_addr = self.context.address_map().to_physical(target.start())?;
        let bytes = self
            .image
            .read_exact_at(source_addr, source.len().to_usize()?)?;
        self.write_at(target_addr.get(), &bytes)?;
        self.commit_persisting_releasing_reserve_excluding(
            target_addr,
            ReturnedExtents::from_sorted(vec![(source, FreeClass::Dead)])
                .map_err(|error| FormatError::Internal(error.to_string()))?,
            storage,
        )
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

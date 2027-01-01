//! Recycling of persistent extension and manager storage after publication.

use alloc::string::ToString as _;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_space::__private::FreeListError;
use hdf5_pure_space::__private::ReturnedExtents;

use super::FreeClass;
use super::FreeExtent;
use super::PersistState;
use super::TailPlacement;
use super::WriteEngine;
use super::free_snapshot::{FlatProjection, FlatTailLayout};
use crate::edit::commit::PublicationPurpose;
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpaceStrategy;

impl WriteEngine {
    /// Rewrites persistent metadata in a reserved allocation after publishing its replacement.
    ///
    /// The caller must first publish with [`TailPlacement::Preserve`], leaving `target`
    /// unreferenced and excluded from ordinary free space. Surrenders unused aggregate windows
    /// through ordinary threshold admission. Allocates elsewhere if the metadata outgrows
    /// `target`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`], [`Error::EditUnsupported`], or `Error::Io` from
    /// [`Self::commit_persisting`] if rewriting or publishing the replacement metadata fails.
    pub(super) fn recycle_flat_tail(
        &mut self,
        root: PhysicalAddress,
        mut to_free: ReturnedExtents,
        target: FreeExtent,
    ) -> Result<(), Error> {
        let spare = self
            .aggregation
            .map(|state| state.unused().collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(aggregation) = self.aggregation {
            self.aggregation = Some(aggregation.without_spare());
        }
        for extent in spare {
            to_free
                .insert(extent, FreeClass::Dead)
                .map_err(|error| match error {
                    FreeListError::Allocation(error) => error,
                    error @ (FreeListError::Overlap { .. } | FreeListError::Unsorted { .. }) => {
                        FormatError::Internal(error.to_string())
                    }
                })?;
        }
        self.publish_persisting(
            root,
            &to_free,
            TailPlacement::Recycle(target),
            PublicationPurpose::Commit,
        )
    }

    /// Returns a contiguous persistent metadata allocation below the free-section threshold.
    ///
    /// Requires [`FileSpaceStrategy::FsmAggr`] and contiguous extension and manager blocks.
    /// The caller reserves the returned extent during publication before recycling it.
    pub(super) fn recyclable_flat_tail(&self) -> Option<FreeExtent> {
        let PersistState {
            strategy,
            threshold,
            page_size: _,
            old_blocks,
        } = self.persist.as_ref()?;
        if *strategy != FileSpaceStrategy::FsmAggr {
            return None;
        }
        let len = old_blocks
            .iter()
            .try_fold(ByteLength::new(0), |len, extent| {
                len.checked_add(extent.len())
            })?;
        if len >= *threshold {
            return None;
        }
        let mut blocks = old_blocks.clone();
        blocks.sort_unstable_by_key(|extent| extent.start());
        let start = blocks.first()?.start();
        let end = blocks.iter().try_fold(start, |end, extent| {
            (extent.start() == end).then_some(extent.end())
        })?;
        let target = FreeExtent::between(start, end)?;
        if self.space.reusable_sections().next().is_some()
            && let Some(ext_addr) = self
                .context
                .superblock()
                .superblock_extension_address()
                .filter(|addr| !addr.is_undefined(self.widths().offsets))
            && let Ok(ext_phys) = self.context.address_map().to_physical(ext_addr)
            && let Ok(ext_spans) = self.oh_chunk_spans(ext_phys)
        {
            let ext_len: u64 = ext_spans.iter().map(|span| span.length()).sum();
            let min_manager =
                hdf5_pure_format::__private::free_space_manager_header_len(self.widths());
            if target.len().get() < ext_len.saturating_add(min_manager) {
                return None;
            }
        }
        Some(target)
    }

    /// Computes the free sections, placement, length, and EOA for a reserved metadata allocation.
    ///
    /// Returns `None` if the replacement exceeds `target` or its size overflows. With tracked
    /// sections, retains the full allocation, with surplus capacity allocated to the section
    /// list. With no sections, retains only the extension's length and shortens EOA when the
    /// allocation ends there.
    pub(super) fn recycled_tail_layout(
        &self,
        eoa: RelativeAddress,
        to_free: &ReturnedExtents,
        old_blocks: &[FreeExtent],
        extension_len: u64,
        target: FreeExtent,
    ) -> Result<Option<FlatTailLayout>, FormatError> {
        let (post, mut eoa) = self.flat_post_free(eoa, to_free, old_blocks)?;
        let projection = match FlatProjection::new(post, self.context.widths()) {
            Ok(projection) => projection,
            Err(error @ FormatError::AllocationFailed { .. }) => return Err(error),
            Err(_) => return Ok(None),
        };
        let Some(len) = ByteLength::new(extension_len)
            .checked_add(ByteLength::new(projection.managers().encoded_len()))
        else {
            return Ok(None);
        };
        if len > target.len() {
            return Ok(None);
        }
        let len = if projection.is_empty() {
            len
        } else {
            target.len()
        };
        if eoa == target.end() {
            let Ok(shortened) = target.start().checked_add(len.get()) else {
                return Ok(None);
            };
            eoa = shortened;
        }
        Ok(Some(projection.place(Some(target.start()), len.get(), eoa)))
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

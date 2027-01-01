//! Threshold admission for canonical flat free lists.

use alloc::vec::Vec;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FormatError;

use super::FreeList;
use crate::admission::OrderedReturns;
use crate::extent::Extent;

impl FreeList {
    /// Admits connected runs and rebuilds the canonical free list in bulk.
    ///
    /// A run is admitted if it contains existing free space or an original return at least
    /// `threshold` bytes long. Returns the original allocations of seedless runs in address order.
    /// The caller supplies returns disjoint from each other and existing free space.
    ///
    /// Empty input leaves the list unchanged. A single return uses
    /// [`TrackedSpace::release`](crate::admission::TrackedSpace::release).
    /// Multi-allocation batches are ordered once when needed, then merged with existing extents
    /// in one sweep before canonical construction.
    ///
    /// # Panics
    ///
    /// Panics if returned allocations overlap each other, or in debug builds if a scalar return
    /// overlaps existing free space.
    pub(super) fn release_batch(
        &mut self,
        threshold: ByteLength,
        extents: impl IntoIterator<Item = (Extent, ())>,
    ) -> Result<Vec<(Extent, ())>, FormatError> {
        let mut extents = extents.into_iter();
        let Some(first) = extents.next() else {
            return Ok(Vec::new());
        };
        let Some(second) = extents.next() else {
            return if first.0.len() >= threshold || self.adjoins(first.0) {
                self.try_free(first.0)?;
                Ok(Vec::new())
            } else {
                core_private::vec_from_array([first])
            };
        };
        let mut returned =
            core_private::vec_with_exact_capacity(extents.size_hint().0.saturating_add(2))?;
        returned.push(first);
        returned.push(second);
        for item in extents {
            core_private::push_vec(&mut returned, item)?;
        }
        // Returned allocations are disjoint. Callers retain their original boundaries.
        let mut returned =
            OrderedReturns::from_disjoint(returned, "returned allocations do not overlap")
                .into_iter()
                .peekable();
        let mut tracked = self.extents().iter().copied().peekable();
        let mut admission = FlatAdmission::new();
        while tracked.peek().is_some() || returned.peek().is_some() {
            if let Some(&extent) = tracked.peek()
                && returned
                    .peek()
                    .is_none_or(|&(next, ())| extent.start() < next.start())
            {
                tracked.next();
                admission.push(extent, true, false)?;
            } else if let Some((extent, ())) = returned.next() {
                admission.push(extent, extent.len() >= threshold, true)?;
            }
        }
        admission.finish_run()?;
        let FlatAdmission {
            admitted,
            total_bytes,
            dropped,
            run: _,
            seeded: _,
            pending_start: _,
        } = admission;
        *self = Self::from_canonical(admitted, total_bytes);
        Ok(dropped)
    }
}

/// A contiguous run under examination and the completed admission results.
///
/// Existing free space and individually eligible returns are admission seeds. The original
/// allocations of seedless runs remain separate in the dropped result.
struct FlatAdmission {
    /// Completed admitted runs, sorted by address.
    admitted: Vec<Extent>,
    total_bytes: ByteLength,
    /// Original returns from completed seedless runs and the current unseeded run.
    dropped: Vec<(Extent, ())>,
    /// The union of the current run's extents.
    run: Option<Extent>,
    /// Whether the current run contains an admission seed.
    seeded: bool,
    /// The length of the dropped result before the current run.
    pending_start: usize,
}

impl FlatAdmission {
    fn new() -> Self {
        Self {
            admitted: Vec::new(),
            total_bytes: ByteLength::new(0),
            dropped: Vec::new(),
            run: None,
            seeded: false,
            pending_start: 0,
        }
    }
    /// Extends the current run, completing it before a gap.
    ///
    /// Buffers original returns until the first admission seed, then discards that run's
    /// buffered originals. Retains the buffer's allocated capacity.
    fn push(&mut self, extent: Extent, seed: bool, returned: bool) -> Result<(), FormatError> {
        if self.run.is_some_and(|run| run.end() < extent.start()) {
            self.finish_run()?;
        }
        let Self {
            admitted: _,
            total_bytes: _,
            dropped,
            run,
            seeded,
            pending_start,
        } = self;
        *run = Some(match *run {
            Some(run) => {
                if run.end() != extent.start() {
                    return Err(FormatError::Internal(
                        "returned space overlaps free space".into(),
                    ));
                }
                run.enclosing(extent)
            }
            None => extent,
        });
        if seed && !*seeded {
            dropped.truncate(*pending_start);
            *seeded = true;
        }
        if returned && !*seeded {
            core_private::push_vec(dropped, (extent, ()))?;
        }
        Ok(())
    }

    /// Completes the current run, retaining original returns for a seedless run.
    #[expect(
        clippy::expect_used,
        reason = "disjoint regions have exclusive ends at most `u64::MAX`, so their total fits"
    )]
    fn finish_run(&mut self) -> Result<(), FormatError> {
        let Self {
            admitted,
            total_bytes,
            dropped,
            run,
            seeded,
            pending_start,
        } = self;
        if let Some(run) = run.take()
            && *seeded
        {
            core_private::push_vec(admitted, run)?;
            *total_bytes = total_bytes
                .checked_add(run.len())
                .expect("disjoint free regions fit in the address space");
            dropped.truncate(*pending_start);
        }
        *seeded = false;
        *pending_start = dropped.len();
        Ok(())
    }
}

#[cfg(test)]
mod tests;

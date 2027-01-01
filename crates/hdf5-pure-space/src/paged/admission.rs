//! PAGE threshold admission with class indexes and queued original returns.

use alloc::collections::BTreeMap;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;

use super::FreeClass;
use super::PageType;
use super::PagedPostFree;
use crate::admission::OrderedReturns;
use crate::admission::TrackedSpace as _;
use crate::extent::Extent;
use crate::list::FreeList;

impl PagedPostFree {
    /// Admits original returns under PAGE adjacency rules and rebuilds each class in bulk.
    ///
    /// Preserves the class and original boundaries of dropped allocations, returning them in
    /// address order. The caller supplies returns disjoint from each other and tracked space.
    /// Existing tracked space and individually eligible originals seed admission.
    ///
    /// Empty input leaves the lists unchanged. A single return uses
    /// [`TrackedSpace::release`](crate::admission::TrackedSpace::release).
    /// Multiple returns share class indexes and one queue. Unclassified sections remain borrowed
    /// and unchanged, and can establish adjacency for returns at least one page long.
    ///
    /// # Panics
    ///
    /// Panics if original returns overlap each other. A return overlapping tracked space of its
    /// own class can also panic, including during scalar admission in debug builds.
    pub(super) fn release_batch(
        &mut self,
        threshold: ByteLength,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> Result<Vec<(Extent, FreeClass)>, FormatError> {
        let mut extents = extents.into_iter();
        let Some(first) = extents.next() else {
            return Ok(Vec::new());
        };
        let Some(second) = extents.next() else {
            return if first.0.len() >= threshold || self.merges(first.0) {
                self.try_track(first.0, first.1)?;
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
        let returned =
            OrderedReturns::from_disjoint(returned, "returned allocations do not overlap");
        if returned.len() <= SMALL_ADMISSION_BATCH_LIMIT {
            return self.release_small_batch(threshold, returned);
        }
        let admission = PageAdmission::new(self, threshold, returned)?;
        let PageAdmissionOutput {
            classes: [meta, raw, dead],
            dropped,
        } = admission.run()?;
        self.meta = meta;
        self.raw = raw;
        self.dead = dead;
        Ok(dropped)
    }

    fn release_small_batch(
        &mut self,
        threshold: ByteLength,
        returned: OrderedReturns<FreeClass>,
    ) -> Result<Vec<(Extent, FreeClass)>, FormatError> {
        let (pending_count, meta_count, raw_count, dead_count) =
            self.small_batch_reserve_counts(threshold, returned.as_slice());
        let mut pending = core_private::vec_with_exact_capacity(pending_count)?;
        self.meta.reserve_for_frees(meta_count)?;
        self.raw.reserve_for_frees(raw_count)?;
        self.dead.reserve_for_frees(dead_count)?;
        for (extent, class) in returned {
            if extent.len() >= threshold {
                self.track_disjoint(extent, class);
            } else {
                pending.push((extent, class));
            }
        }
        loop {
            let offered = pending.len();
            pending.retain(|&(extent, class)| {
                if !self.merges(extent) {
                    return true;
                }
                self.track_disjoint(extent, class);
                false
            });
            if pending.len() == offered {
                break;
            }
        }
        Ok(pending)
    }

    pub(super) fn small_batch_reserve_counts(
        &self,
        threshold: ByteLength,
        returned: &[(Extent, FreeClass)],
    ) -> (usize, usize, usize, usize) {
        let mut pending_count = 0usize;
        let mut meta_count = 0usize;
        let mut raw_count = 0usize;
        let mut dead_count = 0usize;
        for &(extent, class) in returned {
            if extent.len() < threshold {
                pending_count += 1;
            }
            match class {
                FreeClass::Dead if !self.dead.adjoins(extent) => dead_count += 1,
                FreeClass::Page(PageType::Meta) if !self.meta.adjoins(extent) => meta_count += 1,
                FreeClass::Page(PageType::Raw) if !self.raw.adjoins(extent) => raw_count += 1,
                FreeClass::Dead | FreeClass::Page(PageType::Meta | PageType::Raw) => {}
            }
        }
        (pending_count, meta_count, raw_count, dead_count)
    }

    pub(super) fn track_disjoint(&mut self, extent: Extent, class: FreeClass) {
        let list = match class {
            FreeClass::Dead => &mut self.dead,
            FreeClass::Page(PageType::Meta) => &mut self.meta,
            FreeClass::Page(PageType::Raw) => &mut self.raw,
        };
        assert!(
            !list.overlaps(extent),
            "returned allocation overlaps tracked space"
        );
        list.free(extent);
    }
}

/// Class indexes and original-return decisions for one PAGE admission batch.
///
/// Returns retain their original extents and classes. The unclassified list is borrowed from
/// the unchanged input state, separately from the metadata, raw, and dead indexes.
struct PageAdmission<'a> {
    page_size: FileSpacePageSize,
    /// Metadata, raw, and dead indexes, in that order.
    classes: [ClassIndex; 3],
    unclassified: &'a FreeList,
    /// Original returns in address order, each with its admission state.
    returned: Vec<PendingReturn>,
    /// Positions of returns scheduled for an adjacency check.
    queue: VecDeque<usize>,
}

impl<'a> PageAdmission<'a> {
    /// Builds class indexes, admits eligible originals, and schedules shorter returns.
    ///
    /// # Panics
    ///
    /// Panics if an eligible return overlaps indexed space of its class.
    fn new(
        post: &'a PagedPostFree,
        threshold: ByteLength,
        returned: OrderedReturns<FreeClass>,
    ) -> Result<Self, FormatError> {
        let PagedPostFree {
            page_size,
            meta,
            raw,
            dead,
            unclassified,
        } = post;
        let mut classes = [meta, raw, dead].map(ClassIndex::new);
        let mut entries = core_private::vec_with_exact_capacity(returned.len())?;
        let mut queue = VecDeque::new();
        for (extent, class) in returned {
            let state = if extent.len() >= threshold {
                classes[ClassIndex::slot(class)].insert(extent);
                AdmissionState::Admitted
            } else {
                push_queue(&mut queue, entries.len())?;
                AdmissionState::Queued
            };
            entries.push(PendingReturn {
                extent,
                class,
                state,
            });
        }
        Ok(Self {
            page_size: *page_size,
            classes,
            unclassified,
            returned: entries,
            queue,
        })
    }

    /// Resolves the queue and returns canonical class lists and original dropped allocations.
    ///
    /// Considers pending returns at both ends of each changed run, including a far end whose
    /// address stayed unchanged. Dropped allocations are returned in address order.
    ///
    /// # Panics
    ///
    /// Panics if an admitted return overlaps indexed space of its class.
    fn run(self) -> Result<PageAdmissionOutput, FormatError> {
        let Self {
            page_size,
            mut classes,
            unclassified,
            mut returned,
            mut queue,
        } = self;
        while let Some(index) = queue.pop_front() {
            debug_assert!(returned[index].state == AdmissionState::Queued);
            returned[index].state = AdmissionState::Pending;
            let PendingReturn {
                extent,
                class,
                state: _,
            } = returned[index];
            let unclassified_merge = if extent.len() >= ByteLength::new(page_size.get()) {
                unclassified.adjoins(extent)
            } else {
                false
            };
            if !unclassified_merge && !classes.iter().any(|list| list.merges(extent, page_size)) {
                continue;
            }
            returned[index].state = AdmissionState::Admitted;
            let run = classes[ClassIndex::slot(class)].insert(extent);
            let left = returned.binary_search_by_key(&run.start(), |entry| entry.extent.end());
            let right = returned.binary_search_by_key(&run.end(), |entry| entry.extent.start());
            for neighbor in [left, right].into_iter().flatten() {
                if returned[neighbor].state == AdmissionState::Pending {
                    push_queue(&mut queue, neighbor)?;
                    returned[neighbor].state = AdmissionState::Queued;
                }
            }
        }
        let mut dropped = Vec::new();
        for entry in returned {
            if entry.state == AdmissionState::Pending {
                core_private::push_vec(&mut dropped, (entry.extent, entry.class))?;
            }
        }
        let [meta, raw, dead] = classes;
        let lists = [meta.into_list()?, raw.into_list()?, dead.into_list()?];
        Ok(PageAdmissionOutput {
            classes: lists,
            dropped,
        })
    }
}

struct PageAdmissionOutput {
    classes: [FreeList; 3],
    dropped: Vec<(Extent, FreeClass)>,
}

fn push_queue(queue: &mut VecDeque<usize>, index: usize) -> Result<(), FormatError> {
    let values = queue.len().saturating_add(1);
    queue
        .try_reserve(1)
        .map_err(|source| FormatError::AllocationFailed { values, source })?;
    queue.push_back(index);
    Ok(())
}

/// An original allocation and class with its current admission decision.
#[derive(Clone, Copy)]
struct PendingReturn {
    extent: Extent,
    class: FreeClass,
    state: AdmissionState,
}

/// Whether a return is indexed, awaiting a decision, or scheduled for examination.
#[derive(Clone, Copy, Eq, PartialEq)]
enum AdmissionState {
    /// Included in its class index.
    Admitted,
    /// Awaiting an admission decision or a neighboring run change.
    Pending,
    /// Scheduled for an adjacency check.
    Queued,
}

/// Canonical extents of one admission class, indexed by stored start address.
struct ClassIndex {
    regions: BTreeMap<RelativeAddress, Extent>,
}

impl ClassIndex {
    /// Returns the position of `class` in metadata, raw, and dead order.
    fn slot(class: FreeClass) -> usize {
        match class {
            FreeClass::Dead => 2,
            FreeClass::Page(PageType::Meta) => 0,
            FreeClass::Page(PageType::Raw) => 1,
        }
    }

    /// Copies canonical extents into an address index, keyed by each extent's start address.
    fn new(list: &FreeList) -> Self {
        Self {
            regions: list
                .extents()
                .iter()
                .map(|&extent| (extent.start(), extent))
                .collect(),
        }
    }

    /// Inserts an extent and coalesces its immediate neighbors, returning the complete run.
    ///
    /// # Panics
    ///
    /// Panics if `extent` overlaps an indexed extent.
    fn insert(&mut self, extent: Extent) -> Extent {
        let mut run = extent;
        if let Some((&address, &previous)) = self.regions.range(..extent.start()).next_back() {
            assert!(
                previous.end() <= extent.start(),
                "returned allocation overlaps tracked space"
            );
            if previous.end() == extent.start() {
                run = run.enclosing(previous);
                self.regions.remove(&address);
            }
        }
        if let Some((&address, &next)) = self.regions.range(extent.start()..).next() {
            assert!(
                extent.end() <= next.start(),
                "returned allocation overlaps tracked space"
            );
            if extent.end() == next.start() {
                run = run.enclosing(next);
                self.regions.remove(&address);
            }
        }
        self.regions.insert(run.start(), run);
        run
    }

    /// Tests within-page or whole-unit adjacency for this class.
    fn merges(&self, extent: Extent, page_size: FileSpacePageSize) -> bool {
        let page_size = ByteLength::new(page_size.get());
        let left = self
            .regions
            .range(..extent.start())
            .next_back()
            .map(|(_, &region)| region);
        let right = self.regions.get(&extent.end()).copied();
        [left, right].into_iter().flatten().any(|region| {
            if extent.len() < page_size {
                region.adjoins_within(extent, page_size)
            } else {
                region.adjoins_whole_unit(extent, page_size)
            }
        })
    }

    /// Constructs a canonical free list.
    fn into_list(self) -> Result<FreeList, FormatError> {
        let Self { regions } = self;
        FreeList::from_sorted(regions.into_values()).map_err(|error| {
            error.into_format_error("indexed free extents are sorted and disjoint")
        })
    }
}

pub(super) const SMALL_ADMISSION_BATCH_LIMIT: usize = 16;

#[cfg(test)]
impl PagedPostFree {
    pub(super) fn release_batch_indexed(
        &mut self,
        threshold: ByteLength,
        returned: Vec<(Extent, FreeClass)>,
    ) -> Result<Vec<(Extent, FreeClass)>, FormatError> {
        let returned = OrderedReturns::new(returned).expect("returned allocations do not overlap");
        let admission = PageAdmission::new(self, threshold, returned)?;
        let PageAdmissionOutput {
            classes: [meta, raw, dead],
            dropped,
        } = admission.run()?;
        self.meta = meta;
        self.raw = raw;
        self.dead = dead;
        Ok(dropped)
    }
}

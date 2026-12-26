//! PAGE threshold admission with class indexes and queued original returns.

use alloc::collections::BTreeMap;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::RelativeAddress;

use super::FreeClass;
use super::PageType;
use super::PagedPostFree;
use crate::admission::OrderedReturns;
use crate::admission::Release;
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
    ) -> Vec<(Extent, FreeClass)> {
        let mut extents = extents.into_iter();
        let Some(first) = extents.next() else {
            return Vec::new();
        };
        let Some(second) = extents.next() else {
            return if self.release(threshold, first.0, first.1) == Release::Drop {
                vec![first]
            } else {
                Vec::new()
            };
        };
        let mut returned = vec![first, second];
        returned.extend(extents);
        #[expect(
            clippy::expect_used,
            reason = "callers return each allocation once, with its original length"
        )]
        let returned = OrderedReturns::new(returned).expect("returned allocations do not overlap");
        if returned.len() <= SMALL_ADMISSION_BATCH_LIMIT {
            return self.release_small_batch(threshold, returned);
        }
        let admission = PageAdmission::new(self, threshold, returned);
        let ([meta, raw, dead], dropped) = admission.run();
        self.meta = meta;
        self.raw = raw;
        self.dead = dead;
        dropped
    }

    fn release_small_batch(
        &mut self,
        threshold: ByteLength,
        returned: OrderedReturns<FreeClass>,
    ) -> Vec<(Extent, FreeClass)> {
        let mut pending = Vec::new();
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
        pending
    }

    fn track_disjoint(&mut self, extent: Extent, class: FreeClass) {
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
    ) -> Self {
        let PagedPostFree {
            page_size,
            meta,
            raw,
            dead,
            unclassified,
        } = post;
        let mut classes = [meta, raw, dead].map(ClassIndex::new);
        let mut entries = Vec::new();
        let mut queue = VecDeque::new();
        for (extent, class) in returned {
            let state = if extent.len() >= threshold {
                classes[ClassIndex::slot(class)].insert(extent);
                AdmissionState::Admitted
            } else {
                queue.push_back(entries.len());
                AdmissionState::Queued
            };
            entries.push(PendingReturn {
                extent,
                class,
                state,
            });
        }
        Self {
            page_size: *page_size,
            classes,
            unclassified,
            returned: entries,
            queue,
        }
    }

    /// Resolves the queue and returns canonical class lists and original dropped allocations.
    ///
    /// Considers pending returns at both ends of each changed run, including a far end whose
    /// address stayed unchanged. Dropped allocations are returned in address order.
    ///
    /// # Panics
    ///
    /// Panics if an admitted return overlaps indexed space of its class.
    fn run(self) -> ([FreeList; 3], Vec<(Extent, FreeClass)>) {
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
                    returned[neighbor].state = AdmissionState::Queued;
                    queue.push_back(neighbor);
                }
            }
        }
        let dropped = returned
            .into_iter()
            .filter(|entry| entry.state == AdmissionState::Pending)
            .map(|entry| (entry.extent, entry.class))
            .collect();
        (classes.map(ClassIndex::into_list), dropped)
    }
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
    #[expect(
        clippy::expect_used,
        reason = "insertion keeps each class's extents sorted, disjoint and coalesced"
    )]
    fn into_list(self) -> FreeList {
        let Self { regions } = self;
        FreeList::from_sorted(regions.into_values())
            .expect("indexed free extents are sorted and disjoint")
    }
}

pub(super) const SMALL_ADMISSION_BATCH_LIMIT: usize = 16;

#[cfg(test)]
impl PagedPostFree {
    pub(super) fn release_batch_indexed(
        &mut self,
        threshold: ByteLength,
        returned: Vec<(Extent, FreeClass)>,
    ) -> Vec<(Extent, FreeClass)> {
        let returned = OrderedReturns::new(returned).expect("returned allocations do not overlap");
        let admission = PageAdmission::new(self, threshold, returned);
        let ([meta, raw, dead], dropped) = admission.run();
        self.meta = meta;
        self.raw = raw;
        self.dead = dead;
        dropped
    }
}

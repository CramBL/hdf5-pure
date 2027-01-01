use alloc::format;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{FileSpacePageSize, FormatError, RelativeAddress};

use super::admission::TrackedSpace;
use super::extent::Extent;
use super::persistence::TRAILING_RESERVE_TAILS;
use super::reservation::ReservationRequest;
use super::sector::SectorPhase;

mod admission;
pub(crate) mod indexed;

pub use self::indexed::IndexedFlatSpace;

/// A sorted, coalesced set of free regions in stored-address coordinates.
///
/// Each region has [`RelativeAddress`] endpoints relative to the file's address base.
///
/// Invariants, upheld by every method: regions are sorted by start address, are non-empty, and
/// never touch or overlap (any two that would are merged on insertion). Allocation is best-fit to
/// fragmentation.
///
/// The cached byte total equals the sum of the region lengths.
#[derive(Clone, Debug)]
pub struct FreeList {
    /// Disjoint regions, sorted ascending by address and never adjacent.
    regions: Vec<Extent>,
    /// The sum of the region lengths, maintained by every insertion and removal.
    total_bytes: ByteLength,
}

impl FreeList {
    /// An empty free list.
    pub fn new() -> Self {
        Self {
            regions: Vec::new(),
            total_bytes: ByteLength::new(0),
        }
    }

    /// Constructs a free list from disjoint extents in ascending address order, coalescing
    /// adjacent extents.
    ///
    /// Processes the input in one pass and caches the exact sum of its lengths. Empty input
    /// produces an empty list.
    ///
    /// # Errors
    ///
    /// Returns [`FreeListError::Unsorted`] if an extent starts before the preceding input extent,
    /// [`FreeListError::Overlap`] if their starts are ordered but their ranges overlap, or
    /// [`FreeListError::Allocation`] if reserving buffer capacity fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{Extent, FreeList};
    ///
    /// let first = Extent::new(RelativeAddress::new(100), ByteLength::new(20)).unwrap();
    /// let second = Extent::new(first.end(), ByteLength::new(30)).unwrap();
    /// let free = FreeList::from_sorted([first, second]).unwrap();
    /// assert_eq!(free.extents(), [Extent::new(first.start(), ByteLength::new(50)).unwrap()]);
    /// assert_eq!(free.total_bytes(), ByteLength::new(50));
    /// ```
    pub fn from_sorted(extents: impl IntoIterator<Item = Extent>) -> Result<Self, FreeListError> {
        let mut list = Self::new();
        let mut previous: Option<Extent> = None;
        for extent in extents {
            if let Some(previous) = previous {
                if extent.start() < previous.start() {
                    return Err(FreeListError::Unsorted {
                        previous,
                        next: extent,
                    });
                }
                if extent.start() < previous.end() {
                    return Err(FreeListError::Overlap {
                        previous,
                        next: extent,
                    });
                }
            }
            match list.regions.last_mut() {
                Some(last) if last.end() == extent.start() => *last = last.enclosing(extent),
                _ => core_private::push_vec(&mut list.regions, extent)
                    .map_err(FreeListError::Allocation)?,
            }
            list.add_bytes(extent.len());
            previous = Some(extent);
        }
        Ok(list)
    }

    /// Merges disjoint free lists into one canonical list, coalescing adjacent regions.
    ///
    /// For a fixed number of lists, runs in linear time in the total number of extents.
    ///
    /// # Errors
    ///
    /// Returns [`FreeListError::Overlap`] if extents from different lists overlap, or
    /// [`FreeListError::Allocation`] if reserving buffer capacity fails.
    pub(crate) fn from_lists<const N: usize>(lists: [&Self; N]) -> Result<Self, FreeListError> {
        let mut regions = lists.map(|list| list.regions.iter());
        Self::from_sorted(core::iter::from_fn(|| {
            let (index, _) = regions
                .iter()
                .enumerate()
                .filter_map(|(index, regions)| {
                    regions
                        .as_slice()
                        .first()
                        .map(|extent| (index, extent.start()))
                })
                .min_by_key(|&(_, start)| start)?;
            regions[index].next().copied()
        }))
    }

    /// Records `extent` as free, merging it with any adjacent or overlapping regions so the list
    /// stays canonical.
    ///
    /// Overlapping an already-free region is a caller bug (a double-free). Debug builds panic.
    /// Release builds absorb the overlap into the merge and keep the list canonical.
    pub fn free(&mut self, extent: Extent) {
        // Find the first region that ends at or after `extent.start()`. This is the leftmost one
        // that could touch or overlap the freed range. Everything before it is strictly to the
        // left with a gap and stays untouched.
        let lo = self
            .regions
            .partition_point(|region| region.end() < extent.start());

        // Find the end of the run of regions that touch or overlap `extent`: any region whose start
        // is <= the merged end is adjacent/overlapping and folds into the merged region.
        let mut hi = lo;
        let mut merged = extent;
        let mut replaced_bytes = 0;
        while hi < self.regions.len() && self.regions[hi].start() <= merged.end() {
            debug_assert!(
                self.regions[hi].start() >= extent.end()
                    || self.regions[hi].end() <= extent.start(),
                "double-free: [{}, {}) overlaps free region [{}, {})",
                extent.start().get(),
                extent.end().get(),
                self.regions[hi].start().get(),
                self.regions[hi].end().get()
            );
            replaced_bytes += self.regions[hi].len().get();
            merged = merged.enclosing(self.regions[hi]);
            hi += 1;
        }

        self.regions.splice(lo..hi, [merged]);
        self.subtract_bytes(ByteLength::new(replaced_bytes));
        self.add_bytes(merged.len());
    }

    pub(crate) fn try_free(&mut self, extent: Extent) -> Result<(), FormatError> {
        let lo = self
            .regions
            .partition_point(|region| region.end() < extent.start());
        if lo == self.regions.len() || self.regions[lo].start() > extent.end() {
            core_private::reserve_vec(&mut self.regions, 1)?;
        }
        self.free(extent);
        Ok(())
    }

    pub(crate) fn reserve_for_frees(&mut self, additional: usize) -> Result<(), FormatError> {
        core_private::reserve_vec(&mut self.regions, additional)
    }

    pub(crate) fn take_ranges_growth(&self, ranges: &[Extent]) -> usize {
        ranges
            .iter()
            .filter(|&&range| {
                let lo = self
                    .regions
                    .partition_point(|region| region.end() <= range.start());
                self.regions.get(lo).is_some_and(|region| {
                    region.start() < range.start() && range.end() < region.end()
                })
            })
            .count()
    }

    pub(crate) fn reserve_for_take_ranges(&mut self, ranges: &[Extent]) -> Result<(), FormatError> {
        let growth = self.take_ranges_growth(ranges);
        core_private::reserve_vec(&mut self.regions, growth)
    }

    pub(crate) fn from_canonical(regions: Vec<Extent>, total_bytes: ByteLength) -> Self {
        debug_assert!(
            regions
                .windows(2)
                .all(|pair| pair[0].end() < pair[1].start()),
            "canonical free regions must be sorted, disjoint, and non-adjacent"
        );
        debug_assert_eq!(
            regions.iter().map(|extent| extent.len().get()).sum::<u64>(),
            total_bytes.get(),
            "canonical free total must match region lengths"
        );
        Self {
            regions,
            total_bytes,
        }
    }

    /// Records each of `extents` that is at least `threshold` bytes long or adjoins a recorded
    /// region, and returns `eoa` less the dropped extents that end it.
    ///
    /// A shorter extent merges into the region it adjoins, which may be one this call recorded,
    /// and is dropped where no region adjoins it. Two shorter extents that adjoin only each other
    /// are both dropped.
    ///
    /// A dropped extent that ends at `eoa` lowers the end of allocation to its start, and so does
    /// each further dropped extent that then ends it. A recorded region that ends at `eoa` stays
    /// in the list.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn release_all(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<RelativeAddress, FormatError> {
        let mut dropped =
            self.release_each(threshold, extents.into_iter().map(|extent| (extent, ())))?;
        // A dropped extent that ends the allocation shrinks it, as libhdf5 shrinks the file by a
        // freed block that ends it (`H5MF_try_shrink` in `H5MF.c` and
        // `H5MF__sect_simple_can_shrink` in `H5MFsection.c`, HDF5 1.14.6). libhdf5 shrinks it by a
        // tracked section that ends it as well, which this leaves to the caller.
        dropped.sort_unstable_by_key(|&(extent, ())| Reverse(extent.start()));
        Ok(dropped.into_iter().fold(eoa, |eoa, (extent, ())| {
            if extent.end() == eoa {
                extent.start()
            } else {
                eoa
            }
        }))
    }

    /// Reserves `len` bytes from a free region, returning the extent handed out, or `None` if no
    /// single region is large enough.
    ///
    /// Best-fit uses the smallest region that fits to keep large runs intact. The allocation is
    /// taken from the low end of the chosen region. Any remainder stays free. `len` of 0 returns
    /// `None` (nothing to allocate).
    pub fn alloc(&mut self, len: ByteLength) -> Option<Extent> {
        let (i, allocation) = self.find_alloc_index(len)?;
        let region = self.regions[i];
        if let Some(remainder) = Extent::between(allocation.end(), region.end()) {
            self.regions[i] = remainder;
        } else {
            self.regions.remove(i);
        }
        self.subtract_bytes(len);
        Some(allocation)
    }

    pub(crate) fn find_alloc(&self, len: ByteLength) -> Option<Extent> {
        self.find_alloc_index(len).map(|(_, allocation)| allocation)
    }

    fn find_alloc_index(&self, len: ByteLength) -> Option<(usize, Extent)> {
        if len.is_zero() {
            return None;
        }
        let mut best: Option<usize> = None;
        for (i, extent) in self.regions.iter().enumerate() {
            if extent.len() >= len
                && best.is_none_or(|best| extent.len() < self.regions[best].len())
            {
                best = Some(i);
            }
        }
        let i = best?;
        Some((i, Extent::new(self.regions[i].start(), len)?))
    }

    /// Reserves `size` bytes inside one physical sector at `phase`, retaining both edges.
    pub(crate) fn alloc_single_sector(
        &mut self,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<Extent> {
        let allocation = self.find_single_sector(size, phase)?;
        self.take_range(allocation);
        Some(allocation)
    }

    pub(crate) fn find_single_sector(
        &self,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<Extent> {
        self.regions
            .iter()
            .filter_map(|&region| {
                let capacity = region.single_sector_capacity(phase);
                if capacity < size.length() {
                    return None;
                }
                let start = phase.align_up(region.start(), size.get()).ok()?;
                let allocation = Extent::new(start, size.length())?;
                Some((capacity, allocation))
            })
            .min_by_key(|&(capacity, allocation)| (capacity, allocation.start()))
            .map(|(_, allocation)| allocation)
    }

    /// Reserves a PAGE block from the smallest sufficient legal capacity, retaining both edges.
    ///
    /// The caller passes a block request. Ties use the lowest allocation start address.
    pub(crate) fn alloc_block(
        &mut self,
        request: ReservationRequest,
        page_size: FileSpacePageSize,
    ) -> Option<Extent> {
        let allocation = self.find_block(request, page_size)?;
        self.take_range(allocation);
        Some(allocation)
    }

    pub(crate) fn find_block(
        &self,
        request: ReservationRequest,
        page_size: FileSpacePageSize,
    ) -> Option<Extent> {
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(page_size, request.size().get()) {
                return self.find_block(request.without_sector_constraint(), page_size);
            }
            return self
                .regions
                .iter()
                .filter_map(|&region| {
                    let capacity = region.paged_single_sector_capacity(page_size, phase);
                    if capacity < request.size().length() {
                        return None;
                    }
                    let allocation =
                        region.place_in_paged_sector(request.size(), page_size, phase)?;
                    Some((capacity, allocation))
                })
                .min_by_key(|&(capacity, allocation)| (capacity, allocation.start()))
                .map(|(_, allocation)| allocation);
        }
        self.regions
            .iter()
            .filter_map(|&region| {
                let capacity = region.block_capacity(page_size, request.size().length());
                if capacity < request.size().length() {
                    return None;
                }
                let allocation = request
                    .place_after(region.start(), Some(page_size))
                    .ok()?
                    .extent();
                Some((capacity, allocation))
            })
            .min_by_key(|&(capacity, allocation)| (capacity, allocation.start()))
            .map(|(_, allocation)| allocation)
    }

    /// Claims one page containing a `size`-byte single-sector slot and returns `(claimed, allocation)`.
    pub(crate) fn alloc_whole_unit_for_sector(
        &mut self,
        page_size: FileSpacePageSize,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<(Extent, Extent)> {
        let (claimed, allocation) = self.find_whole_unit_for_sector(page_size, size, phase)?;
        self.take_range(claimed);
        Some((claimed, allocation))
    }

    pub(crate) fn find_whole_unit_for_sector(
        &self,
        page_size: FileSpacePageSize,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<(Extent, Extent)> {
        let page = page_size.get();
        if page >= 2 * PHYSICAL_SECTOR_SIZE - 1 || page == PHYSICAL_SECTOR_SIZE {
            let claimed = self.find_whole_units(ByteLength::new(page), ByteLength::new(page))?;
            let allocation = claimed.place_in_paged_sector(size, page_size, phase)?;
            return Some((claimed, allocation));
        }
        let (_, claimed, allocation) = self
            .regions
            .iter()
            .filter_map(|&region| {
                let interior = region.aligned_interior(ByteLength::new(page))?;
                let allocation = interior.place_in_paged_sector(size, page_size, phase)?;
                let page_start = RelativeAddress::new(allocation.start().get() / page * page);
                let claimed = Extent::new(page_start, ByteLength::new(page))?;
                Some(((interior.len(), region.start()), claimed, allocation))
            })
            .min_by_key(|&(key, _, _)| key)?;
        Some((claimed, allocation))
    }

    /// Reserves `len` bytes from a run of whole `align`-sized units inside a free region, returning
    /// that extent, or `None` when no region contains one long enough. The caller rounds `len` up
    /// to a whole number of units. Whatever lies either side of the taken run stays free.
    ///
    /// This is how one page type claims space from the other's list. A paged file keeps free space
    /// per page type because a page may hold only one of them. A page holding *nothing* belongs to
    /// neither type, so it may be reopened as either. Only the whole, aligned interior of a
    /// region is provably in that state: the partial edges sit in pages whose other bytes are live,
    /// and those keep their type.
    ///
    /// Keeping one list per type lets a freed chunk-data run and the freed index abutting it
    /// coalesce into the single hole the dataset that vacated both needs (issue #261).
    ///
    /// `len` or `align` of 0 returns `None`.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `align` is nonzero and `len` is not a multiple of `align`.
    pub fn alloc_whole_units(&mut self, len: ByteLength, align: ByteLength) -> Option<Extent> {
        let (i, allocation) = self.find_whole_units_index(len, align)?;
        let region = self.regions[i];
        let head = Extent::between(region.start(), allocation.start());
        let tail = Extent::between(allocation.end(), region.end());
        self.regions.splice(i..=i, head.into_iter().chain(tail));
        self.subtract_bytes(len);
        Some(allocation)
    }

    pub(crate) fn find_whole_units(&self, len: ByteLength, align: ByteLength) -> Option<Extent> {
        self.find_whole_units_index(len, align)
            .map(|(_, allocation)| allocation)
    }

    fn find_whole_units_index(
        &self,
        len: ByteLength,
        align: ByteLength,
    ) -> Option<(usize, Extent)> {
        if len.is_zero() || align.is_zero() {
            return None;
        }
        // Whole units in, whole units out. This keeps both leftovers aligned and inside pages of
        // the type that already held them. An unrounded `len` would hand the caller's type the
        // front of a page and leave the back of that same page in the other type's list. That would
        // mix page types, which paging prevents. The caller supplies a rounded length and the unit.
        // Every caller is in this crate, so construction enforces the invariant.
        debug_assert_eq!(
            len.get() % align.get(),
            0,
            "alloc_whole_units takes a whole number of units"
        );
        // Best-fit uses the *aligned interior*, which is the part that can serve the request.
        let mut best: Option<(usize, Extent)> = None;
        for (i, region) in self.regions.iter().enumerate() {
            if let Some(interior) = region.aligned_interior(align)
                && interior.len() >= len
                && best.is_none_or(|(_, best)| interior.len() < best.len())
            {
                best = Some((i, interior));
            }
        }
        let (i, interior) = best?;
        Some((i, Extent::new(interior.start(), len)?))
    }

    /// Removes a suffix of the free run reaching `eoa` and returns the new end of allocation.
    ///
    /// Retains [`TRAILING_RESERVE_TAILS`] times `tail_len` bytes for future manager tails.
    /// Releases space only when at least that many bytes can be removed. Returns `eoa` and
    /// preserves the list if the run is too short or the reserve arithmetic overflows.
    pub fn release_trailing_run(
        &mut self,
        eoa: RelativeAddress,
        tail_len: ByteLength,
    ) -> RelativeAddress {
        let run_start = trailing_run_start([&*self], eoa);
        let Some(keep) = TRAILING_RESERVE_TAILS
            .checked_mul(tail_len.get())
            .map(ByteLength::new)
        else {
            return eoa;
        };
        let Some(release_min) = keep.get().checked_mul(2).map(ByteLength::new) else {
            return eoa;
        };
        if eoa
            .checked_distance_from(run_start)
            .is_none_or(|length| ByteLength::new(length) < release_min)
        {
            return eoa;
        }
        let Ok(cut) = run_start.checked_add(keep.get()) else {
            return eoa;
        };
        let Some(released) = Extent::between(cut, eoa) else {
            return eoa;
        };
        self.take_range(released);
        cut
    }

    /// Reserves the first `len` bytes of the smallest free region whose allocation ends at or
    /// below `limit`.
    pub(crate) fn alloc_below(
        &mut self,
        len: ByteLength,
        limit: RelativeAddress,
    ) -> Option<Extent> {
        let extent = self
            .regions
            .iter()
            .filter(|extent| {
                extent.len() >= len
                    && extent
                        .start()
                        .checked_add(len.get())
                        .is_ok_and(|end| end <= limit)
            })
            .min_by_key(|extent| extent.len())?;
        let allocation = Extent::new(extent.start(), len)?;
        self.take_range(allocation);
        Some(allocation)
    }

    /// Removes whatever part of `extent` this list holds, leaving the parts of each overlapped
    /// region that fall outside it free.
    ///
    /// [`alloc`](Self::alloc) chooses a free range. This method applies a range chosen elsewhere.
    /// A partially free or fully allocated range is valid because the caller has already decided
    /// its fate and uses this method to update the list. The paged editor uses it to lift a whole
    /// free page out of the per-page-type lists before
    /// re-filing it as one free page without a page-type classification.
    pub fn take_range(&mut self, extent: Extent) {
        let lo = self
            .regions
            .partition_point(|region| region.end() <= extent.start());
        if lo == self.regions.len() || self.regions[lo].start() >= extent.end() {
            return;
        }
        let hi = lo + self.regions[lo..].partition_point(|region| region.start() < extent.end());
        let mut removed_bytes = 0u64;
        for &region in &self.regions[lo..hi] {
            let overlap_start = region.start().max(extent.start());
            let overlap_end = region.end().min(extent.end());
            removed_bytes += overlap_end.get() - overlap_start.get();
        }
        let head = Extent::between(self.regions[lo].start(), extent.start());
        let tail = Extent::between(extent.end(), self.regions[hi - 1].end());
        let mut replacement = [extent; 2];
        let mut count = 0;
        if let Some(head) = head {
            replacement[count] = head;
            count += 1;
        }
        if let Some(tail) = tail {
            replacement[count] = tail;
            count += 1;
        }
        self.regions
            .splice(lo..hi, replacement[..count].iter().copied());
        self.subtract_bytes(ByteLength::new(removed_bytes));
    }

    /// Removes the bytes covered by `ranges`, retaining the portions of each region outside them.
    ///
    /// Ranges may cover allocated bytes as well as free bytes. Runs in linear time in the combined
    /// numbers of input and output extents.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{Extent, FreeList};
    ///
    /// let extent = |start, len| {
    ///     Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    /// };
    /// let mut free = FreeList::from_sorted([extent(100, 100)]).unwrap();
    /// let removed = FreeList::from_sorted([extent(120, 10), extent(150, 20)]).unwrap();
    /// free.take_ranges(&removed).unwrap();
    /// assert_eq!(free.extents(), [extent(100, 20), extent(130, 20), extent(170, 30)]);
    /// assert_eq!(free.total_bytes(), ByteLength::new(70));
    /// ```
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn take_ranges(&mut self, ranges: &Self) -> Result<(), FormatError> {
        if self.is_empty() || ranges.is_empty() {
            return Ok(());
        }
        if ranges.regions.len() <= SMALL_TAKE_RANGES_LIMIT {
            self.reserve_for_take_ranges(&ranges.regions)?;
            for &range in &ranges.regions {
                self.take_range(range);
            }
            return Ok(());
        }
        *self = self.without_ranges(ranges)?;
        Ok(())
    }

    pub(crate) fn without_ranges(&self, ranges: &Self) -> Result<Self, FormatError> {
        if self.is_empty() {
            return Ok(Self::new());
        }
        if ranges.is_empty() {
            return self.try_clone();
        }
        let mut removed = ranges.regions.iter().peekable();
        let mut out = core_private::vec_with_exact_capacity(self.regions.len())?;
        let mut removed_bytes = 0;
        for &region in &self.regions {
            let mut start = region.start();
            while removed.peek().is_some_and(|range| range.end() <= start) {
                removed.next();
            }
            while let Some(&&range) = removed.peek() {
                if range.start() >= region.end() {
                    break;
                }
                if let Some(head) = Extent::between(start, range.start()) {
                    core_private::push_vec(&mut out, head)?;
                }
                let end = range.end().min(region.end());
                removed_bytes += end.get() - start.max(range.start()).get();
                start = end;
                if range.end() >= region.end() {
                    break;
                }
                removed.next();
            }
            if let Some(tail) = Extent::between(start, region.end()) {
                core_private::push_vec(&mut out, tail)?;
            }
        }
        let mut next = Self {
            regions: out,
            total_bytes: self.total_bytes,
        };
        next.subtract_bytes(ByteLength::new(removed_bytes));
        Ok(next)
    }

    /// Returns the free bytes common to both lists, sorted by address and coalesced.
    ///
    /// Runs in linear time in the combined numbers of input and output extents.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{Extent, FreeList};
    ///
    /// let extent = |start, len| {
    ///     Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    /// };
    /// let left = FreeList::from_sorted([extent(100, 30), extent(150, 20)]).unwrap();
    /// let right = FreeList::from_sorted([extent(120, 40)]).unwrap();
    /// let common = left.intersection(&right).unwrap();
    /// assert_eq!(common.extents(), [extent(120, 10), extent(150, 10)]);
    /// assert_eq!(common.total_bytes(), ByteLength::new(20));
    /// ```
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn intersection(&self, other: &Self) -> Result<Self, FormatError> {
        let mut right = other.regions.iter().peekable();
        let mut intersections = Vec::new();
        for &left in &self.regions {
            while right
                .peek()
                .is_some_and(|range| range.end() <= left.start())
            {
                right.next();
            }
            while let Some(&&range) = right.peek() {
                if range.start() >= left.end() {
                    break;
                }
                if let Some(overlap) = left.intersection(range) {
                    core_private::push_vec(&mut intersections, overlap)?;
                }
                if range.end() >= left.end() {
                    break;
                }
                right.next();
            }
        }
        // Intersections of two canonical lists are nonempty, sorted and disjoint.
        Self::from_sorted(intersections).map_err(|error| {
            error.into_format_error("canonical intersections are sorted and disjoint")
        })
    }

    /// Returns the free extents, sorted ascending by address and fully coalesced.
    pub fn extents(&self) -> &[Extent] {
        &self.regions
    }

    /// Returns the free regions as `(addr, len)` pairs for test assertions.
    #[cfg(test)]
    pub(crate) fn sections(&self) -> Vec<(u64, u64)> {
        self.regions
            .iter()
            .map(|extent| (extent.start().get(), extent.len().get()))
            .collect()
    }

    /// Consumes the list and returns its checked extents.
    pub(crate) fn into_extents(self) -> Vec<Extent> {
        self.regions
    }

    /// Returns the cached sum of the free region lengths in bytes.
    ///
    /// Takes constant time and does not allocate.
    pub fn total_bytes(&self) -> ByteLength {
        self.total_bytes
    }

    /// Returns whether the list is empty.
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// The largest single run this list could satisfy an allocation from, or `0` when it is empty.
    ///
    /// Allocation is best-fit over *contiguous* regions, so a list holding plenty of bytes in small
    /// pieces may not satisfy a large request. An in-place append's reserve uses this value to
    /// determine whether it must draw more (issue #387).
    pub fn largest(&self) -> ByteLength {
        self.regions
            .iter()
            .map(|extent| extent.len())
            .max()
            .unwrap_or(ByteLength::new(0))
    }

    /// Returns the largest run of whole `align`-sized units inside any one region, or `0` when no
    /// region holds a whole unit.
    ///
    /// [`alloc_whole_units`](Self::alloc_whole_units) can return at most this many bytes in one
    /// call. `align` of 0 reports `0` because no aligned interior exists.
    ///
    /// The whole-page counterpart of [`largest`](Self::largest), for the same caller: on a paged
    /// file an append's reserve may claim whole free pages out of the other page type's list, so
    /// how much it can draw is the larger of this and its own list's `largest`.
    pub fn largest_whole_units(&self, align: ByteLength) -> ByteLength {
        self.regions
            .iter()
            .filter_map(|extent| extent.aligned_interior(align).map(Extent::len))
            .max()
            .unwrap_or(ByteLength::new(0))
    }

    /// Removes the free region ending at `eof` and returns its stored start address.
    ///
    /// The caller passes the stored end-of-allocation position and resolves the returned address
    /// before truncating the physical file. Returns `None` if the highest free region does not
    /// reach `eof`.
    ///
    /// Because the list is coalesced, at most one region can end at `eof`, and it is the last one.
    pub fn take_trailing(&mut self, eof: RelativeAddress) -> Option<RelativeAddress> {
        match self.regions.last() {
            Some(last) if last.end() == eof => {
                let start = last.start();
                self.subtract_bytes(last.len());
                self.regions.pop();
                Some(start)
            }
            _ => None,
        }
    }

    pub(crate) fn extent_ending_at(&self, end: RelativeAddress) -> Option<Extent> {
        let index = self
            .regions
            .binary_search_by_key(&end, |region| region.end())
            .ok()?;
        Some(self.regions[index])
    }

    pub(crate) fn truncate_above(&mut self, eoa: RelativeAddress) {
        while let Some(last) = self.regions.pop_if(|last| last.end() > eoa) {
            self.subtract_bytes(last.len());
            if let Some(kept) = Extent::between(last.start(), eoa) {
                self.regions.push(kept);
                self.add_bytes(kept.len());
            }
        }
    }

    pub(crate) fn retain_from(&mut self, min_start: RelativeAddress) {
        let drop_count = self
            .regions
            .partition_point(|region| region.start() < min_start);
        if drop_count == 0 {
            return;
        }
        let mut dropped_bytes = 0;
        for region in self.regions.drain(..drop_count) {
            debug_assert!(
                region.end() <= min_start,
                "retained boundary must not split a dropped tail extent"
            );
            dropped_bytes += region.len().get();
        }
        self.subtract_bytes(ByteLength::new(dropped_bytes));
    }

    pub(crate) fn clear(&mut self) {
        self.regions.clear();
        self.total_bytes = ByteLength::new(0);
    }

    /// Returns `true` if a region adjoins `extent`.
    ///
    /// Performs one or two binary searches, stopping after a matching end address. The query
    /// may overlap other regions.
    pub fn adjoins(&self, extent: Extent) -> bool {
        self.regions
            .binary_search_by_key(&extent.start(), |region| region.end())
            .is_ok()
            || self
                .regions
                .binary_search_by_key(&extent.end(), |region| region.start())
                .is_ok()
    }

    /// Returns `true` if a region adjoins `extent` inside one `unit`, at an address that is not a
    /// multiple of `unit`.
    pub fn adjoins_within(&self, extent: Extent, unit: ByteLength) -> bool {
        let left = !extent.start().get().is_multiple_of(unit.get())
            && self
                .regions
                .binary_search_by_key(&extent.start(), |region| region.end())
                .is_ok();
        left || (!extent.end().get().is_multiple_of(unit.get())
            && self
                .regions
                .binary_search_by_key(&extent.end(), |region| region.start())
                .is_ok())
    }

    /// Returns how many bytes of `extent` the regions cover.
    pub fn covered_len(&self, extent: Extent) -> ByteLength {
        let lo = self
            .regions
            .partition_point(|region| region.end() <= extent.start());
        ByteLength::new(
            self.regions[lo..]
                .iter()
                .take_while(|region| region.start() < extent.end())
                .filter_map(|region| region.intersection(extent))
                .map(|overlap| overlap.len().get())
                .sum::<u64>(),
        )
    }

    /// Returns the first free region that overlaps `extent`, using binary search.
    pub fn overlapping(&self, extent: Extent) -> Option<Extent> {
        let index = self
            .regions
            .partition_point(|region| region.end() <= extent.start());
        self.regions
            .get(index)
            .copied()
            .filter(|region| region.start() < extent.end())
    }

    /// Returns `true` if any free region shares at least one byte with `extent`.
    pub fn overlaps(&self, extent: Extent) -> bool {
        self.overlapping(extent).is_some()
    }

    /// Returns `true` if a region of at least `unit` bytes adjoins `extent` at a multiple of
    /// `unit`.
    pub fn adjoins_whole_unit(&self, extent: Extent, unit: ByteLength) -> bool {
        let left = extent.start().get().is_multiple_of(unit.get())
            && self
                .regions
                .binary_search_by_key(&extent.start(), |region| region.end())
                .is_ok_and(|index| self.regions[index].len() >= unit);
        left || (extent.end().get().is_multiple_of(unit.get())
            && self
                .regions
                .binary_search_by_key(&extent.end(), |region| region.start())
                .is_ok_and(|index| self.regions[index].len() >= unit))
    }

    pub(crate) fn try_clone(&self) -> Result<Self, FormatError> {
        self.clone_with_spare(0)
    }

    pub(crate) fn clone_with_spare(&self, spare: usize) -> Result<Self, FormatError> {
        if self.regions.is_empty() {
            return Ok(Self::new());
        }
        let mut regions =
            core_private::vec_with_exact_capacity(self.regions.len().saturating_add(spare))?;
        regions.extend_from_slice(&self.regions);
        Ok(Self {
            regions,
            total_bytes: self.total_bytes,
        })
    }

    #[expect(
        clippy::expect_used,
        reason = "each caller removes bytes of recorded regions, which the cached total includes"
    )]
    fn subtract_bytes(&mut self, length: ByteLength) {
        self.total_bytes = self
            .total_bytes
            .checked_sub(length)
            .expect("removed bytes are included in the cached total");
    }

    #[expect(
        clippy::expect_used,
        reason = "disjoint regions have exclusive ends at most `u64::MAX`, so their total fits"
    )]
    fn add_bytes(&mut self, length: ByteLength) {
        self.total_bytes = self
            .total_bytes
            .checked_add(length)
            .expect("disjoint free regions fit in the address space");
    }
}

impl Default for FreeList {
    fn default() -> Self {
        Self::new()
    }
}

/// An error constructing a [`FreeList`] from sorted extents.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FreeListError {
    /// Heap allocation failed.
    Allocation(FormatError),
    /// The starts are ordered, but the extents overlap.
    Overlap {
        /// The preceding input extent.
        previous: Extent,
        /// The overlapping input extent.
        next: Extent,
    },
    /// An extent starts before the preceding input extent.
    Unsorted {
        /// The preceding input extent.
        previous: Extent,
        /// The input extent with a lower start address.
        next: Extent,
    },
}

impl FreeListError {
    pub(crate) fn into_format_error(self, context: &str) -> FormatError {
        match self {
            Self::Allocation(error) => error,
            Self::Overlap { .. } | Self::Unsorted { .. } => {
                FormatError::Internal(format!("{context}: {self}"))
            }
        }
    }
}

impl core::error::Error for FreeListError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Overlap { .. } | Self::Unsorted { .. } => None,
        }
    }
}

impl fmt::Display for FreeListError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, previous, next) = match self {
            Self::Allocation(error) => return fmt::Display::fmt(error, f),
            Self::Overlap { previous, next } => ("overlapping", previous, next),
            Self::Unsorted { previous, next } => ("out-of-order", previous, next),
        };
        write!(
            f,
            "{kind} free extents [{}, {}) and [{}, {})",
            previous.start().get(),
            previous.end().get(),
            next.start().get(),
            next.end().get()
        )
    }
}

impl TrackedSpace for FreeList {
    type Class = ();

    fn merges(&self, extent: Extent) -> bool {
        self.adjoins(extent)
    }

    fn track(&mut self, extent: Extent, (): ()) {
        self.free(extent);
    }

    fn release_each(
        &mut self,
        threshold: ByteLength,
        extents: impl IntoIterator<Item = (Extent, ())>,
    ) -> Result<Vec<(Extent, ())>, FormatError> {
        self.release_batch(threshold, extents)
    }
}

/// Returns the lowest address of the run of free space that reaches `eof`, across several lists
/// that are individually coalesced and mutually disjoint. Returns `eof` itself when nothing there
/// is free.
///
/// The paged counterpart of [`FreeList::take_trailing`]. A paged file keeps free space in one list
/// per page type, plus unclassified space and dead space it may record but never hand out. The run
/// at the end of the file can therefore be split across those lists. For
/// example, free metadata may be followed by free raw data and then a dead fragment, with no single
/// list containing the whole run. The union reports whether the file's last bytes are all
/// unreferenced, which determines whether the file can shrink.
///
/// Repeatedly binary-searches each list's sorted regions in place from `eof` without allocating,
/// lowering the run start across any region that reaches or crosses the current start.
pub fn trailing_run_start<'a>(
    lists: impl AsRef<[&'a FreeList]>,
    eof: RelativeAddress,
) -> RelativeAddress {
    let lists = lists.as_ref();
    let mut start = eof;
    loop {
        let mut extended = false;
        for list in lists {
            let index = list
                .regions
                .partition_point(|region| region.start() < start);
            if let Some(&predecessor) = index.checked_sub(1).and_then(|i| list.regions.get(i))
                && predecessor.end() >= start
            {
                start = predecessor.start();
                extended = true;
            }
        }
        if !extended {
            return start;
        }
    }
}

const SMALL_TAKE_RANGES_LIMIT: usize = 16;

#[cfg(test)]
mod tests {
    #[cfg(debug_assertions)]
    extern crate std;

    #[cfg(debug_assertions)]
    use alloc::string::String;
    use alloc::vec;
    #[cfg(debug_assertions)]
    use core::panic::AssertUnwindSafe;
    #[cfg(debug_assertions)]
    use std::panic;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::empty([vec![], vec![], vec![]], &[])]
    #[case::interleaved(
        [vec![(100, 20), (300, 20)], vec![(200, 20)], vec![(400, 20)]],
        &[(100, 20), (200, 20), (300, 20), (400, 20)]
    )]
    #[case::adjacent([vec![(100, 20)], vec![(120, 20)], vec![(140, 20)]], &[(100, 60)])]
    #[case::address_limit(
        [vec![(0, u64::MAX - 20)], vec![], vec![(u64::MAX - 20, 20)]], &[(0, u64::MAX)]
    )]
    fn merging_lists_preserves_sorted_extents_and_totals(
        #[case] inputs: [Vec<(u64, u64)>; 3],
        #[case] expected: &[(u64, u64)],
    ) {
        let lists = inputs.map(|extents| {
            FreeList::from_sorted(extents.iter().map(|&(start, len)| {
                Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
            }))
            .unwrap()
        });
        let merged = FreeList::from_lists(lists.each_ref()).unwrap();
        assert_eq!(regions(&merged), expected);
    }

    #[rstest]
    #[case::overlap(110)]
    #[case::duplicate(100)]
    fn merging_lists_rejects_overlapping_classes(#[case] start: u64) {
        let previous = Extent::new(RelativeAddress::new(100), ByteLength::new(20)).unwrap();
        let next = Extent::new(RelativeAddress::new(start), ByteLength::new(20)).unwrap();
        let first = FreeList::from_sorted([previous]).unwrap();
        let second = FreeList::from_sorted([next]).unwrap();
        assert_eq!(
            FreeList::from_lists([&first, &second]).unwrap_err(),
            FreeListError::Overlap { previous, next }
        );
    }

    #[test]
    fn disjoint_frees_stay_sorted() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(300), ByteLength::new(10)).unwrap());
        fl.free(Extent::new(RelativeAddress::new(100), ByteLength::new(10)).unwrap());
        fl.free(Extent::new(RelativeAddress::new(200), ByteLength::new(10)).unwrap());
        assert_eq!(regions(&fl), [(100, 10), (200, 10), (300, 10)]);
    }

    #[test]
    fn coalesce_with_right_neighbor() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(200), ByteLength::new(50)).unwrap()); // [200, 250)
        fl.free(Extent::new(RelativeAddress::new(150), ByteLength::new(50)).unwrap());
        assert_eq!(regions(&fl), [(150, 100)]);
    }

    #[test]
    fn coalesce_bridges_gap_between_two() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(100), ByteLength::new(50)).unwrap()); // [100, 150)
        fl.free(Extent::new(RelativeAddress::new(250), ByteLength::new(50)).unwrap()); // [250, 300)
        fl.free(Extent::new(RelativeAddress::new(150), ByteLength::new(100)).unwrap()); // [150, 250) bridges the two
        assert_eq!(regions(&fl), [(100, 200)]);
    }

    #[rstest]
    #[case::empty(&[], 10, 100, None, &[])]
    #[case::zero(&[(100, 100)], 0, 200, None, &[(100, 100)])]
    #[case::exact(&[(100, 20)], 20, 120, Some((100, 20)), &[])]
    #[case::smallest(&[(100, 100), (300, 30), (400, 60)], 20, 500,
        Some((300, 20)), &[(100, 100), (320, 10), (400, 60)])]
    #[case::equal_lengths(&[(100, 30), (200, 30)], 20, 300,
        Some((100, 20)), &[(120, 10), (200, 30)])]
    #[case::allocation_end(&[(100, 100)], 20, 120, Some((100, 20)), &[(120, 80)])]
    #[case::limit_excludes_smallest(&[(100, 100), (300, 30)], 20, 250,
        Some((100, 20)), &[(120, 80), (300, 30)])]
    #[case::past_limit(&[(100, 100)], 20, 119, None, &[(100, 100)])]
    #[case::too_short(&[(100, 10)], 20, 200, None, &[(100, 10)])]
    #[case::overflow(&[(u64::MAX - 10, 10)], 20, u64::MAX,
        None, &[(u64::MAX - 10, 10)])]
    #[case::maximum_end(&[(u64::MAX - 10, 10)], 5, u64::MAX,
        Some((u64::MAX - 10, 5)), &[(u64::MAX - 5, 5)])]
    fn allocation_below_limit_preserves_unallocated_space(
        #[case] initial: &[(u64, u64)],
        #[case] len: u64,
        #[case] limit: u64,
        #[case] expected: Option<(u64, u64)>,
        #[case] remaining: &[(u64, u64)],
    ) {
        let mut free = FreeList::new();
        for &(start, len) in initial {
            free.free(Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap());
        }
        assert_eq!(
            free.alloc_below(ByteLength::new(len), RelativeAddress::new(limit)),
            expected.map(|(start, len)| Extent::new(
                RelativeAddress::new(start),
                ByteLength::new(len)
            )
            .unwrap())
        );
        assert_eq!(free.sections(), remaining);
        assert_eq!(
            free.total_bytes(),
            ByteLength::new(remaining.iter().map(|&(_, len)| len).sum::<u64>())
        );
    }

    #[rstest]
    #[case::empty(&[], 1_000, 10, 1_000, &[])]
    #[case::live_end(&[(100, 100)], 1_000, 10, 1_000, &[(100, 100)])]
    #[case::below_threshold(&[(100, 79)], 179, 10, 179, &[(100, 79)])]
    #[case::threshold(&[(100, 80)], 180, 10, 140, &[(100, 40)])]
    #[case::above_threshold(&[(100, 200)], 300, 10, 140, &[(100, 40)])]
    #[case::interior_space(&[(10, 20), (100, 200)], 300, 10, 140,
        &[(10, 20), (100, 40)])]
    #[case::zero_tail(&[(100, 200)], 300, 0, 100, &[])]
    #[case::zero_tail_empty(&[], 0, 0, 0, &[])]
    #[case::reserve_overflow(&[(100, 200)], 300, u64::MAX, 300, &[(100, 200)])]
    #[case::threshold_overflow(&[(100, 200)], 300, u64::MAX / 4, 300, &[(100, 200)])]
    #[case::maximum_end(&[(u64::MAX - 80, 80)], u64::MAX, 10,
        u64::MAX - 40, &[(u64::MAX - 80, 40)])]
    fn trailing_release_retains_the_tail_reserve(
        #[case] initial: &[(u64, u64)],
        #[case] eoa: u64,
        #[case] tail_len: u64,
        #[case] expected: u64,
        #[case] remaining: &[(u64, u64)],
    ) {
        let mut free = FreeList::new();
        for &(start, len) in initial {
            free.free(Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap());
        }
        assert_eq!(
            free.release_trailing_run(RelativeAddress::new(eoa), ByteLength::new(tail_len)),
            RelativeAddress::new(expected)
        );
        assert_eq!(free.sections(), remaining);
        assert_eq!(
            free.total_bytes(),
            ByteLength::new(remaining.iter().map(|&(_, len)| len).sum::<u64>())
        );
    }

    #[test]
    fn alloc_then_free_roundtrips() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(0), ByteLength::new(100)).unwrap());
        let allocated = fl.alloc(ByteLength::new(40)).unwrap();
        fl.free(allocated); // give it back
        assert_eq!(regions(&fl), [(0, 100)]); // coalesced back to whole
    }

    #[test]
    fn is_empty_and_largest_report_the_list() {
        let mut fl = FreeList::new();
        assert!(fl.is_empty());
        assert_eq!(fl.largest(), ByteLength::new(0));
        fl.free(Extent::new(RelativeAddress::new(100), ByteLength::new(10)).unwrap());
        fl.free(Extent::new(RelativeAddress::new(200), ByteLength::new(40)).unwrap());
        fl.free(Extent::new(RelativeAddress::new(400), ByteLength::new(25)).unwrap());
        assert!(!fl.is_empty());
        assert_eq!(fl.largest(), ByteLength::new(40));
        // Coalescing is what `largest` reports over, not the frees as issued.
        fl.free(Extent::new(RelativeAddress::new(240), ByteLength::new(40)).unwrap());
        assert_eq!(fl.largest(), ByteLength::new(80));
    }

    /// `largest_whole_units` reports exactly what `alloc_whole_units` could take
    /// in one call: the aligned interior, not the region.
    #[test]
    fn largest_whole_units_reports_the_aligned_interior() {
        let mut fl = FreeList::new();
        assert_eq!(
            fl.largest_whole_units(ByteLength::new(16)),
            ByteLength::new(0)
        );
        // [10, 40): thirty bytes, and the only whole unit in it is [16, 32).
        fl.free(Extent::new(RelativeAddress::new(10), ByteLength::new(30)).unwrap());
        assert_eq!(fl.largest(), ByteLength::new(30));
        assert_eq!(
            fl.largest_whole_units(ByteLength::new(16)),
            ByteLength::new(16)
        );
        // [100, 110): ten bytes with no whole unit at all.
        fl.free(Extent::new(RelativeAddress::new(100), ByteLength::new(10)).unwrap());
        assert_eq!(
            fl.largest_whole_units(ByteLength::new(16)),
            ByteLength::new(16)
        );
        // [200, 260): sixty bytes whose whole units are [208, 256), three of them.
        fl.free(Extent::new(RelativeAddress::new(200), ByteLength::new(60)).unwrap());
        assert_eq!(
            fl.largest_whole_units(ByteLength::new(16)),
            ByteLength::new(48)
        );
        assert_eq!(
            fl.largest_whole_units(ByteLength::new(0)),
            ByteLength::new(0)
        );
        // The allocator agrees: that run is claimable in one call, and one unit
        // more is not.
        let mut probe = fl.clone();
        assert_eq!(
            probe.alloc_whole_units(ByteLength::new(64), ByteLength::new(16)),
            None
        );
        assert_eq!(
            probe.alloc_whole_units(ByteLength::new(48), ByteLength::new(16)),
            Some(Extent::new(RelativeAddress::new(208), ByteLength::new(48)).unwrap())
        );
    }

    #[test]
    fn take_trailing_at_eof() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(500), ByteLength::new(100)).unwrap()); // [500, 600)
        let cut = fl.take_trailing(RelativeAddress::new(600));
        assert_eq!(cut, Some(RelativeAddress::new(500)));
        assert!(regions(&fl).is_empty());
    }

    #[test]
    fn take_trailing_none_when_not_at_eof() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(500), ByteLength::new(100)).unwrap()); // [500, 600)
        assert_eq!(fl.take_trailing(RelativeAddress::new(700)), None);
        assert_eq!(regions(&fl), [(500, 100)]); // unchanged
    }

    #[test]
    fn take_trailing_only_cuts_the_tail_region() {
        let mut fl = FreeList::new();
        fl.free(Extent::new(RelativeAddress::new(100), ByteLength::new(50)).unwrap()); // interior hole [100, 150)
        fl.free(Extent::new(RelativeAddress::new(500), ByteLength::new(100)).unwrap()); // trailing [500, 600)
        let cut = fl.take_trailing(RelativeAddress::new(600));
        assert_eq!(cut, Some(RelativeAddress::new(500)));
        assert_eq!(regions(&fl), [(100, 50)]); // interior hole preserved
    }

    #[test]
    fn take_trailing_empty_list() {
        let mut fl = FreeList::new();
        assert_eq!(fl.take_trailing(RelativeAddress::new(0)), None);
    }

    #[rstest]
    #[case::empty_slice(vec![], 600, 600)]
    #[case::empty_lists(vec![vec![], vec![], vec![]], 600, 600)]
    #[case::zero_eof(vec![vec![(0, 100)], vec![]], 0, 0)]
    #[case::gap_at_eof(vec![vec![(100, 100), (300, 299)], vec![(200, 50)]], 600, 600)]
    #[case::single_list_with_interior_hole(vec![vec![(100, 50), (400, 200)]], 600, 400)]
    #[case::single_list_reaches_zero(vec![vec![(0, 600)]], 600, 0)]
    #[case::single_list_reaches_u64_max(vec![vec![(u64::MAX - 200, 200)]], u64::MAX, u64::MAX - 200)]
    #[case::cross_list_alternating_runs(
        vec![
            vec![(0, 40), (100, 100), (500, 100)],
            vec![(200, 100), (600, 100)],
            vec![(300, 100), (700, 100)],
            vec![(400, 100), (800, 100)],
        ],
        900,
        100
    )]
    #[case::cross_list_overlapping_runs(
        vec![vec![(200, 250)], vec![(350, 250)], vec![(100, 120), (400, 50)]],
        600,
        100
    )]
    #[case::extent_straddling_eof(vec![vec![(300, 100)], vec![(400, 300)]], 600, 300)]
    #[case::extents_above_eof_ignored(vec![vec![(400, 200), (700, 100)], vec![(600, 50)]], 600, 400)]
    #[case::extents_above_eof_with_live_gap(
        vec![vec![(400, 100), (700, 100)], vec![(600, 50)]],
        600,
        600
    )]
    fn trailing_run_start_walks_free_lists_backward(
        #[case] inputs: Vec<Vec<(u64, u64)>>,
        #[case] eof: u64,
        #[case] expected: u64,
    ) {
        let lists: Vec<FreeList> = inputs
            .iter()
            .map(|extents| {
                FreeList::from_sorted(extents.iter().map(|&(start, len)| {
                    Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
                }))
                .unwrap()
            })
            .collect();
        let refs: Vec<&FreeList> = lists.iter().collect();
        assert_eq!(
            trailing_run_start(&refs, RelativeAddress::new(eof)),
            RelativeAddress::new(expected)
        );
    }

    #[rstest]
    #[case::a_dropped_extent_ending_it(&[], &[(900, 50)], 900, &[])]
    #[case::dropped_extents_ending_it_in_turn(&[], &[(900, 50), (850, 50)], 850, &[])]
    #[case::a_dropped_extent_ending_it_only_later(&[], &[(850, 50), (900, 50)], 850, &[])]
    #[case::a_dropped_extent_below_a_tracked_one(&[], &[(800, 50), (850, 100)], 950, &[(800, 150)])]
    #[case::a_tracked_extent_ending_it(&[], &[(850, 100)], 950, &[(850, 100)])]
    #[case::a_merged_extent_ending_it(&[(800, 100)], &[(900, 50)], 950, &[(800, 150)])]
    #[case::a_merged_extent_ending_it_only_later(
        &[(800, 50)],
        &[(900, 50), (850, 50)],
        950,
        &[(800, 150)]
    )]
    #[case::a_dropped_extent_below_it(&[], &[(800, 50)], 950, &[])]
    fn releasing_lowers_the_end_of_allocation_by_the_dropped_extents_that_end_it(
        #[case] tracked: &[(u64, u64)],
        #[case] extents: &[(u64, u64)],
        #[case] expected_eoa: u64,
        #[case] expected_regions: &[(u64, u64)],
    ) {
        let mut fl = FreeList::new();
        for &(addr, len) in tracked {
            fl.free(Extent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap());
        }

        assert_eq!(
            fl.release_all(
                ByteLength::new(THRESHOLD),
                RelativeAddress::new(950),
                extents.iter().map(|&(addr, len)| Extent::new(
                    RelativeAddress::new(addr),
                    ByteLength::new(len)
                )
                .unwrap()),
            )
            .unwrap(),
            RelativeAddress::new(expected_eoa)
        );
        assert_eq!(regions(&fl), expected_regions);
    }

    #[rstest]
    #[case::split_edges(10, 30, 16, 16, Some((16, 16)), &[(10, 6), (32, 8)], 14)]
    #[case::lower_edge(10, 22, 16, 16, Some((16, 16)), &[(10, 6)], 6)]
    #[case::upper_edge(16, 24, 16, 16, Some((16, 16)), &[(32, 8)], 8)]
    #[case::exact(16, 16, 16, 16, Some((16, 16)), &[], 0)]
    #[case::too_large(10, 30, 32, 16, None, &[(10, 30)], 30)]
    #[case::zero_length(10, 30, 0, 16, None, &[(10, 30)], 30)]
    #[case::zero_alignment(10, 30, 16, 0, None, &[(10, 30)], 30)]
    #[case::maximum_end(u64::MAX - 31, 31, 16, 16,
        Some((u64::MAX - 31, 16)), &[(u64::MAX - 15, 15)], 15)]
    fn cached_total_tracks_aligned_allocation(
        #[case] start: u64,
        #[case] length: u64,
        #[case] requested: u64,
        #[case] alignment: u64,
        #[case] allocated: Option<(u64, u64)>,
        #[case] remaining: &[(u64, u64)],
        #[case] total: u64,
    ) {
        let mut free = FreeList::new();
        free.free(Extent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap());
        assert_eq!(
            free.alloc_whole_units(ByteLength::new(requested), ByteLength::new(alignment)),
            allocated.map(|(start, length)| Extent::new(
                RelativeAddress::new(start),
                ByteLength::new(length)
            )
            .unwrap())
        );
        assert_eq!(regions(&free), remaining);
        assert_eq!(free.total_bytes(), ByteLength::new(total));
    }

    #[test]
    fn cached_total_covers_the_address_space_and_clones_independently() {
        let mut free = FreeList::default();
        assert_eq!(free.total_bytes(), ByteLength::new(0));
        free.free(Extent::new(RelativeAddress::new(0), ByteLength::new(u64::MAX - 10)).unwrap());
        free.free(Extent::new(RelativeAddress::new(u64::MAX - 10), ByteLength::new(10)).unwrap());
        assert_eq!(free.total_bytes(), ByteLength::new(u64::MAX));
        let snapshot = free.clone();
        assert_eq!(
            free.alloc(ByteLength::new(10)),
            Extent::new(RelativeAddress::new(0), ByteLength::new(10))
        );
        assert_eq!(free.total_bytes(), ByteLength::new(u64::MAX - 10));
        free.take_range(Extent::new(RelativeAddress::new(20), ByteLength::new(10)).unwrap());
        assert_eq!(free.total_bytes(), ByteLength::new(u64::MAX - 20));
        assert_eq!(
            free.take_trailing(RelativeAddress::new(u64::MAX)),
            Some(RelativeAddress::new(30))
        );
        assert_eq!(free.total_bytes(), ByteLength::new(10));
        assert_eq!(snapshot.total_bytes(), ByteLength::new(u64::MAX));
        free = snapshot;
        assert_eq!(
            free.alloc(ByteLength::new(u64::MAX)),
            Extent::new(RelativeAddress::new(0), ByteLength::new(u64::MAX))
        );
        assert_eq!(free.total_bytes(), ByteLength::new(0));
        assert_eq!(regions(&free), []);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn rejected_overlap_preserves_the_cached_total() {
        let mut free = FreeList::new();
        free.free(Extent::new(RelativeAddress::new(0), ByteLength::new(50)).unwrap());
        free.free(Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap());
        let error = panic::catch_unwind(AssertUnwindSafe(|| {
            free.free(Extent::new(RelativeAddress::new(50), ByteLength::new(100)).unwrap());
        }))
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<String>().map(String::as_str),
            Some("double-free: [50, 150) overlaps free region [100, 200)")
        );
        assert_eq!(regions(&free), [(0, 50), (100, 100)]);
        assert_eq!(free.total_bytes(), ByteLength::new(150));
    }

    #[cfg(not(debug_assertions))]
    #[rstest]
    #[case::partial(&[(100, 100)], (150, 100), &[(100, 150)], 150)]
    #[case::contained(&[(100, 100)], (120, 10), &[(100, 100)], 100)]
    #[case::containing(&[(100, 100)], (50, 200), &[(50, 200)], 200)]
    #[case::several(&[(100, 50), (200, 50)], (125, 100), &[(100, 150)], 150)]
    #[case::repeated(&[(100, 100)], (100, 100), &[(100, 100)], 100)]
    #[case::maximum_end(&[(0, u64::MAX - 10)], (u64::MAX - 20, 20), &[(0, u64::MAX)], u64::MAX)]
    fn cached_total_counts_overlapping_frees_once(
        #[case] initial: &[(u64, u64)],
        #[case] (start, length): (u64, u64),
        #[case] remaining: &[(u64, u64)],
        #[case] total: u64,
    ) {
        let mut free = FreeList::new();
        for &(start, length) in initial {
            free.free(Extent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap());
        }
        free.free(Extent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap());
        assert_eq!(regions(&free), remaining);
        assert_eq!(free.total_bytes(), ByteLength::new(total));
    }

    /// Checks the cached total against the region lengths and returns `(addr, len)` pairs.
    fn regions(fl: &FreeList) -> Vec<(u64, u64)> {
        assert_eq!(
            u128::from(fl.total_bytes().get()),
            fl.extents()
                .iter()
                .map(|extent| u128::from(extent.len().get()))
                .sum::<u128>()
        );
        fl.sections()
    }

    #[rstest]
    #[case::before(50, 50, true)]
    #[case::after(120, 30, true)]
    #[case::between(120, 80, true)]
    #[case::overlapping_with_adjoining_end(110, 90, true)]
    #[case::overlapping_with_adjoining_start(120, 90, true)]
    #[case::inside(105, 10, false)]
    #[case::overlapping_both_regions_with_distinct_endpoints(110, 100, false)]
    #[case::live_gap(130, 50, false)]
    fn ordered_adjacency_retains_exact_endpoint_geometry(
        #[case] start: u64,
        #[case] len: u64,
        #[case] expected: bool,
    ) {
        let extent = |start, len| Extent::new(RelativeAddress::new(start), len).unwrap();
        let free = FreeList::from_sorted([
            extent(100, ByteLength::new(20)),
            extent(200, ByteLength::new(20)),
        ])
        .unwrap();
        assert_eq!(free.adjoins(extent(start, ByteLength::new(len))), expected);
    }

    #[rstest]
    #[case::before(50, 50, None)]
    #[case::left_edge(90, 11, Some((100, 20)))]
    #[case::inside(105, 10, Some((100, 20)))]
    #[case::exact(100, 20, Some((100, 20)))]
    #[case::right_edge(119, 10, Some((100, 20)))]
    #[case::gap_adjacent_both(120, 80, None)]
    #[case::gap_interior(130, 50, None)]
    #[case::second_left_edge(195, 10, Some((200, 20)))]
    #[case::spanning_both(90, 140, Some((100, 20)))]
    #[case::after_adjacent(220, 30, None)]
    #[case::after_far(300, 10, None)]
    fn binary_search_overlap_detects_exact_free_list_conflicts(
        #[case] start: u64,
        #[case] len: u64,
        #[case] expected: Option<(u64, u64)>,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let free = FreeList::from_sorted([make(100, 20), make(200, 20)]).unwrap();
        let query = make(start, len);
        let expected = expected.map(|(s, l)| make(s, l));
        assert_eq!(free.overlapping(query), expected);
        assert_eq!(free.overlaps(query), expected.is_some());
        assert_eq!(FreeList::new().overlapping(query), None);
    }

    #[rstest]
    #[case::empty(&[], 120, None)]
    #[case::exact_first(&[(100, 20), (200, 30)], 120, Some((100, 20)))]
    #[case::exact_second(&[(100, 20), (200, 30)], 230, Some((200, 30)))]
    #[case::interior_offset(&[(100, 20), (200, 30)], 110, None)]
    #[case::gap(&[(100, 20), (200, 30)], 150, None)]
    #[case::past_end(&[(100, 20), (200, 30)], 300, None)]
    fn extent_ending_at_matches_exact_region_end(
        #[case] initial: &[(u64, u64)],
        #[case] end: u64,
        #[case] expected: Option<(u64, u64)>,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let free = FreeList::from_sorted(initial.iter().map(|&(s, l)| make(s, l))).unwrap();
        assert_eq!(
            free.extent_ending_at(RelativeAddress::new(end)),
            expected.map(|(s, l)| make(s, l))
        );
    }

    #[rstest]
    #[case::above_all(&[(100, 20), (200, 30)], 300, &[(100, 20), (200, 30)], 50)]
    #[case::exact_end(&[(100, 20), (200, 30)], 230, &[(100, 20), (200, 30)], 50)]
    #[case::splits_last(&[(100, 20), (200, 30)], 215, &[(100, 20), (200, 15)], 35)]
    #[case::drops_last(&[(100, 20), (200, 30)], 200, &[(100, 20)], 20)]
    #[case::gap_drops_last(&[(100, 20), (200, 30)], 150, &[(100, 20)], 20)]
    #[case::splits_first(&[(100, 20), (200, 30)], 110, &[(100, 10)], 10)]
    #[case::drops_all(&[(100, 20), (200, 30)], 100, &[], 0)]
    #[case::below_all(&[(100, 20), (200, 30)], 50, &[], 0)]
    fn truncate_above_drops_and_trims_trailing_regions(
        #[case] initial: &[(u64, u64)],
        #[case] eoa: u64,
        #[case] remaining: &[(u64, u64)],
        #[case] total: u64,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let mut free = FreeList::from_sorted(initial.iter().map(|&(s, l)| make(s, l))).unwrap();
        free.truncate_above(RelativeAddress::new(eoa));
        assert_eq!(regions(&free), remaining);
        assert_eq!(free.total_bytes(), ByteLength::new(total));
    }

    #[rstest]
    #[case::keep_all(&[(100, 20), (200, 30)], 100, &[(100, 20), (200, 30)], 50)]
    #[case::drop_first(&[(100, 20), (200, 30)], 150, &[(200, 30)], 30)]
    #[case::exact_second(&[(100, 20), (200, 30)], 200, &[(200, 30)], 30)]
    #[case::drop_all(&[(100, 20), (200, 30)], 230, &[], 0)]
    fn retain_from_drops_preceding_regions_and_clear_empties_list(
        #[case] initial: &[(u64, u64)],
        #[case] min_start: u64,
        #[case] remaining: &[(u64, u64)],
        #[case] total: u64,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let mut free = FreeList::from_sorted(initial.iter().map(|&(s, l)| make(s, l))).unwrap();
        free.retain_from(RelativeAddress::new(min_start));
        assert_eq!(regions(&free), remaining);
        assert_eq!(free.total_bytes(), ByteLength::new(total));
        free.clear();
        assert_eq!(regions(&free), &[]);
        assert_eq!(free.total_bytes(), ByteLength::new(0));
    }

    #[rstest]
    #[case::small_batch(SMALL_TAKE_RANGES_LIMIT)]
    #[case::large_batch(SMALL_TAKE_RANGES_LIMIT + 8)]
    fn take_ranges_matches_individual_removals_across_the_small_delta_threshold(
        #[case] count: usize,
    ) {
        let count_u64 = u64::try_from(count).unwrap();
        let initial = FreeList::from_sorted((0..count_u64 + 10).map(|index| {
            Extent::new(RelativeAddress::new(index * 100), ByteLength::new(60)).unwrap()
        }))
        .unwrap();
        let removed = FreeList::from_sorted((0..count_u64).map(|index| {
            Extent::new(RelativeAddress::new(index * 100 + 20), ByteLength::new(20)).unwrap()
        }))
        .unwrap();
        let mut bulk = initial.clone();
        let mut incremental = initial;
        bulk.take_ranges(&removed).unwrap();
        for &range in removed.extents() {
            incremental.take_range(range);
        }
        assert_eq!(regions(&bulk), regions(&incremental));
        assert_eq!(bulk.total_bytes(), incremental.total_bytes());
    }

    #[rstest]
    #[case::empty(&[], 100, 50, 0)]
    #[case::before_all(&[(100, 20), (200, 30)], 50, 50, 0)]
    #[case::after_all(&[(100, 20), (200, 30)], 230, 50, 0)]
    #[case::in_gap(&[(100, 20), (200, 30)], 120, 80, 0)]
    #[case::partial_single(&[(100, 20), (200, 30)], 110, 50, 10)]
    #[case::exact_single(&[(100, 20), (200, 30)], 200, 30, 30)]
    #[case::spanning_several(&[(100, 20), (150, 20), (200, 30)], 110, 105, 45)]
    #[case::maximum_end(&[(u64::MAX - 20, 20)], u64::MAX - 10, 10, 10)]
    fn binary_search_covered_len_sums_exact_overlaps(
        #[case] initial: &[(u64, u64)],
        #[case] start: u64,
        #[case] len: u64,
        #[case] expected: u64,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let free = FreeList::from_sorted(initial.iter().map(|&(s, l)| make(s, l))).unwrap();
        assert_eq!(
            free.covered_len(make(start, len)),
            ByteLength::new(expected)
        );
    }

    #[rstest]
    #[case::within_page_left(&[(4_096, 100)], 4_196, 50, 4_096, true, false)]
    #[case::within_page_right(&[(4_246, 100)], 4_196, 50, 4_096, true, false)]
    #[case::aligned_short_left(&[(4_000, 96)], 4_096, 50, 4_096, false, false)]
    #[case::aligned_whole_left(&[(4_096, 4_096)], 8_192, 4_096, 4_096, false, true)]
    #[case::aligned_whole_right(&[(8_192, 8_192)], 4_096, 4_096, 4_096, false, true)]
    #[case::aligned_short_right(&[(8_192, 100)], 4_096, 4_096, 4_096, false, false)]
    #[case::overlapping_with_adjoining_end(&[(4_096, 4_096), (12_288, 4_096)], 6_000, 6_288, 4_096, false, true)]
    #[case::gap(&[(4_096, 4_096)], 8_193, 100, 4_096, false, false)]
    #[case::zero_unit(&[(100, 50)], 150, 20, 0, true, false)]
    fn binary_search_unit_adjacency_matches_extent_predicates(
        #[case] initial: &[(u64, u64)],
        #[case] start: u64,
        #[case] len: u64,
        #[case] unit: u64,
        #[case] expected_within: bool,
        #[case] expected_whole: bool,
    ) {
        let make = |s, l| Extent::new(RelativeAddress::new(s), ByteLength::new(l)).unwrap();
        let free = FreeList::from_sorted(initial.iter().map(|&(s, l)| make(s, l))).unwrap();
        let query = make(start, len);
        let unit = ByteLength::new(unit);
        assert_eq!(free.adjoins_within(query, unit), expected_within);
        assert_eq!(free.adjoins_whole_unit(query, unit), expected_whole);
        assert_eq!(
            free.extents()
                .iter()
                .any(|region| region.adjoins_within(query, unit)),
            expected_within
        );
        assert_eq!(
            free.extents()
                .iter()
                .any(|region| region.adjoins_whole_unit(query, unit)),
            expected_whole
        );
    }

    #[test]
    fn clone_with_spare_reserves_capacity_only_for_nonempty_lists() {
        let empty = FreeList::new().clone_with_spare(8).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.regions.capacity(), 0);

        let extent = Extent::new(RelativeAddress::new(100), ByteLength::new(64)).unwrap();
        let populated = FreeList::from_sorted([extent]).unwrap();
        let cloned = populated.clone_with_spare(4).unwrap();
        assert_eq!(cloned.extents(), [extent]);
        assert_eq!(cloned.total_bytes(), ByteLength::new(64));
        assert!(cloned.regions.capacity() >= 5);
    }

    #[test]
    fn free_list_error_source_exposes_only_allocation_errors() {
        use core::error::Error as _;

        let first = Extent::new(RelativeAddress::new(100), ByteLength::new(64)).unwrap();
        let second = Extent::new(RelativeAddress::new(120), ByteLength::new(64)).unwrap();
        assert!(
            FreeListError::Overlap {
                previous: first,
                next: second,
            }
            .source()
            .is_none()
        );
        assert!(
            FreeListError::Unsorted {
                previous: second,
                next: first,
            }
            .source()
            .is_none()
        );
        let alloc_err = core_private::vec_with_exact_capacity::<u8>(usize::MAX).unwrap_err();
        let wrapped = FreeListError::Allocation(alloc_err.clone());
        assert_eq!(
            wrapped.source().map(|source| format!("{source}")),
            Some(format!("{alloc_err}"))
        );
    }

    #[test]
    fn take_ranges_growth_counts_only_strictly_interior_splits() {
        let list = FreeList::from_sorted([
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
            Extent::new(RelativeAddress::new(300), ByteLength::new(100)).unwrap(),
        ])
        .unwrap();

        assert_eq!(list.take_ranges_growth(&[]), 0);
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(0), ByteLength::new(50)).unwrap()
            ]),
            0
        );
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(100), ByteLength::new(50)).unwrap()
            ]),
            0
        );
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(150), ByteLength::new(50)).unwrap()
            ]),
            0
        );
        assert_eq!(
            list.take_ranges_growth(&[Extent::new(
                RelativeAddress::new(100),
                ByteLength::new(100)
            )
            .unwrap()]),
            0
        );
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(200), ByteLength::new(50)).unwrap()
            ]),
            0
        );
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(120), ByteLength::new(40)).unwrap()
            ]),
            1
        );
        assert_eq!(
            list.take_ranges_growth(&[
                Extent::new(RelativeAddress::new(120), ByteLength::new(40)).unwrap(),
                Extent::new(RelativeAddress::new(320), ByteLength::new(40)).unwrap(),
            ]),
            2
        );
    }

    #[test]
    fn pre_reservation_helpers_avoid_unnecessary_reallocation_and_reserve_when_needed() {
        let mut adjoining_right = FreeList::from_sorted([
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
            Extent::new(RelativeAddress::new(300), ByteLength::new(100)).unwrap(),
        ])
        .unwrap();
        adjoining_right.regions.shrink_to_fit();
        let cap = adjoining_right.regions.capacity();
        adjoining_right
            .try_free(Extent::new(RelativeAddress::new(200), ByteLength::new(50)).unwrap())
            .unwrap();
        assert_eq!(adjoining_right.regions.capacity(), cap);
        assert_eq!(
            adjoining_right.extents(),
            [
                Extent::new(RelativeAddress::new(100), ByteLength::new(150)).unwrap(),
                Extent::new(RelativeAddress::new(300), ByteLength::new(100)).unwrap(),
            ]
        );

        let mut adjoining_left = FreeList::from_sorted([
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
            Extent::new(RelativeAddress::new(300), ByteLength::new(100)).unwrap(),
        ])
        .unwrap();
        adjoining_left.regions.shrink_to_fit();
        let cap = adjoining_left.regions.capacity();
        adjoining_left
            .try_free(Extent::new(RelativeAddress::new(250), ByteLength::new(50)).unwrap())
            .unwrap();
        assert_eq!(adjoining_left.regions.capacity(), cap);
        assert_eq!(
            adjoining_left.extents(),
            [
                Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
                Extent::new(RelativeAddress::new(250), ByteLength::new(150)).unwrap(),
            ]
        );

        let mut isolated = FreeList::from_sorted([
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
            Extent::new(RelativeAddress::new(400), ByteLength::new(100)).unwrap(),
        ])
        .unwrap();
        isolated.regions.shrink_to_fit();
        let cap = isolated.regions.capacity();
        isolated.reserve_for_frees(0).unwrap();
        assert_eq!(isolated.regions.capacity(), cap);
        isolated.reserve_for_frees(2).unwrap();
        assert!(isolated.regions.capacity() >= 4);

        let mut split = FreeList::from_sorted([
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
            Extent::new(RelativeAddress::new(400), ByteLength::new(100)).unwrap(),
        ])
        .unwrap();
        split.regions.shrink_to_fit();
        let cap = split.regions.capacity();
        split
            .reserve_for_take_ranges(&[
                Extent::new(RelativeAddress::new(100), ByteLength::new(50)).unwrap()
            ])
            .unwrap();
        assert_eq!(split.regions.capacity(), cap);
        split
            .reserve_for_take_ranges(&[
                Extent::new(RelativeAddress::new(120), ByteLength::new(40)).unwrap()
            ])
            .unwrap();
        assert!(split.regions.capacity() >= 3);
    }

    const THRESHOLD: u64 = 64;
}

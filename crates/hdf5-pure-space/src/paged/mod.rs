use alloc::collections::BTreeSet;
use alloc::format;
use alloc::vec::Vec;
use core::cmp::Reverse;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;

use super::admission::OrderedReturns;
use super::admission::TrackedSpace;
use super::allocation::AllocationClass;
use super::extent::Extent;
use super::list::{self, FreeList, FreeListError};
use super::persistence::{ManagerKind, PageParts, TRAILING_RESERVE_TAILS};
use super::reservation::{ReservationBatch, ReservationRequest};
use super::snapshot::AdmittedFreeSnapshot;
use super::snapshot::RetainedExtent;
use super::snapshot::RetainedKind;

mod admission;

/// Identifies whether an allocation belongs to metadata or raw-data pages.
///
/// A paged file keeps the two kinds of allocation in separate pages and tracks their reusable
/// space independently.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PageType {
    /// File metadata.
    Meta,
    /// Raw dataset data.
    Raw,
}

/// Classifies a vacated extent by the PAGE reuse policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FreeClass {
    /// The extent is dead but its page type is not known.
    Dead,
    /// The extent belongs to pages of this type.
    Page(PageType),
}

impl From<PageType> for FreeClass {
    fn from(ty: PageType) -> Self {
        Self::Page(ty)
    }
}

/// Describes the padding required before a PAGE append.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PageTransition {
    /// Padding is required before the append.
    Pad {
        extent: Extent,
        track_as: Option<PageType>,
    },
    /// The append may use the current tail page.
    Unchanged,
}

/// Snapshots the checked free extents that map to PAGE managers.
#[derive(Debug)]
pub struct PagedSections {
    metadata: Vec<Extent>,
    raw: Vec<Extent>,
    unclassified: Vec<Extent>,
}

impl PagedSections {
    /// Returns free sections whose pages are metadata pages.
    pub fn metadata(&self) -> &[Extent] {
        &self.metadata
    }

    /// Returns free sections whose pages are raw-data pages.
    pub fn raw(&self) -> &[Extent] {
        &self.raw
    }

    /// Returns free sections whose page type is not established.
    pub fn unclassified(&self) -> &[Extent] {
        &self.unclassified
    }
}

/// Stores reusable allocation state for rollback after a failed commit attempt.
#[derive(Debug)]
pub struct PagedAllocationSnapshot {
    meta: FreeList,
    raw: FreeList,
}

/// Stores the complete PAGE state for an append rollback after truncation.
///
/// Includes all free lists, their cached totals, the tail page type, and pending padding.
#[derive(Debug)]
pub struct PagedAppendSnapshot {
    paged: PagedEdit,
}

/// Tracks reusable-space state for a paged editing session.
#[derive(Clone, Debug)]
pub(crate) struct PagedEdit {
    page_size: FileSpacePageSize,
    meta: FreeList,
    raw: FreeList,
    unclassified: FreeList,
    dead: FreeList,
    last: Option<PageType>,
    meta_pad: Vec<Extent>,
    raw_pad: Vec<Extent>,
}

impl PagedEdit {
    pub(crate) fn new(page_size: FileSpacePageSize) -> Self {
        Self {
            page_size,
            meta: FreeList::new(),
            raw: FreeList::new(),
            unclassified: FreeList::new(),
            dead: FreeList::new(),
            last: None,
            meta_pad: Vec::new(),
            raw_pad: Vec::new(),
        }
    }

    /// Constructs canonical PAGE lists from admitted sections in ascending address order.
    ///
    /// Retains partial-page classifications and promotes complete pages covered by metadata and
    /// raw sections. Runs in linear time in the number of sections.
    ///
    /// # Errors
    ///
    /// Returns [`FreeListError::Unsorted`] if a section starts before the preceding section, or
    /// [`FreeListError::Overlap`] if their starts are ordered but their ranges overlap.
    pub(crate) fn from_persisted(
        page_size: FileSpacePageSize,
        sections: impl IntoIterator<Item = (Option<ManagerKind>, Extent)>,
    ) -> Result<Self, FreeListError> {
        let mut metadata = Vec::new();
        let mut raw = Vec::new();
        let mut unclassified = Vec::new();
        let mut previous: Option<Extent> = None;
        for (kind, extent) in sections {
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
            for (part, ty) in Self::persisted_parts(page_size, kind, extent)
                .into_iter()
                .flatten()
            {
                match ty {
                    Some(PageType::Meta) => metadata.push(part),
                    Some(PageType::Raw) => raw.push(part),
                    None => unclassified.push(part),
                }
            }
            previous = Some(extent);
        }
        let mut paged = Self {
            meta: FreeList::from_sorted(metadata)?,
            raw: FreeList::from_sorted(raw)?,
            unclassified: FreeList::from_sorted(unclassified)?,
            ..Self::new(page_size)
        };
        paged.finish_seed();
        Ok(paged)
    }

    pub(crate) fn page_size(&self) -> FileSpacePageSize {
        self.page_size
    }

    /// Returns a read-only snapshot of PAGE sections.
    pub(crate) fn sections(&self) -> PagedSections {
        PagedSections {
            metadata: self.meta.extents().to_vec(),
            raw: self.raw.extents().to_vec(),
            unclassified: self.unclassified.extents().to_vec(),
        }
    }

    /// Returns the type of the current tail page when this session established it.
    pub(crate) fn tail_type(&self) -> Option<PageType> {
        self.last
    }

    /// Returns pending page-tail padding for `ty`.
    pub(crate) fn pending_padding(&self, ty: PageType) -> &[Extent] {
        match ty {
            PageType::Meta => &self.meta_pad,
            PageType::Raw => &self.raw_pad,
        }
    }

    /// Returns the first tracked free region or pending page-tail padding that overlaps `extent`.
    pub(crate) fn overlapping_tracked(&self, extent: Extent) -> Option<Extent> {
        let Self {
            page_size: _,
            meta,
            raw,
            unclassified,
            dead,
            last: _,
            meta_pad,
            raw_pad,
        } = self;
        meta.overlapping(extent)
            .or_else(|| raw.overlapping(extent))
            .or_else(|| unclassified.overlapping(extent))
            .or_else(|| dead.overlapping(extent))
            .or_else(|| meta_pad.iter().copied().find(|pad| pad.overlaps(extent)))
            .or_else(|| raw_pad.iter().copied().find(|pad| pad.overlaps(extent)))
    }

    /// Returns the transition required before an append of `ty` at `eoa`.
    pub(crate) fn plan_transition(
        &self,
        eoa: RelativeAddress,
        ty: PageType,
    ) -> Result<PageTransition, FormatError> {
        let page_size = self.page_size.get();
        if eoa.get().is_multiple_of(page_size) || self.last == Some(ty) {
            return Ok(PageTransition::Unchanged);
        }
        let pad_len = page_size - eoa.get() % page_size;
        let extent =
            Extent::new(eoa, ByteLength::new(pad_len)).ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: pad_len,
            })?;
        Ok(PageTransition::Pad {
            extent,
            track_as: self.last,
        })
    }

    /// Records a transition after its padding has been written successfully.
    pub(crate) fn record_transition(&mut self, ty: PageType, transition: PageTransition) {
        if let PageTransition::Pad { extent, track_as } = transition {
            self.record_padding(extent, track_as);
        }
        self.last = Some(ty);
    }

    /// Returns the padding needed to end the file on a page boundary.
    pub(crate) fn page_padding(
        &self,
        eoa: RelativeAddress,
    ) -> Result<Option<PageTransition>, FormatError> {
        let page_size = self.page_size.get();
        if eoa.get().is_multiple_of(page_size) {
            return Ok(None);
        }
        let pad_len = page_size - eoa.get() % page_size;
        let extent =
            Extent::new(eoa, ByteLength::new(pad_len)).ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: pad_len,
            })?;
        Ok(Some(PageTransition::Pad {
            extent,
            track_as: self.last,
        }))
    }

    /// Records page-boundary padding without changing the tail page type.
    pub(crate) fn record_page_padding(&mut self, transition: PageTransition) {
        if let PageTransition::Pad { extent, track_as } = transition {
            self.record_padding(extent, track_as);
        }
    }

    fn record_padding(&mut self, extent: Extent, track_as: Option<PageType>) {
        match track_as {
            Some(PageType::Meta) => self.meta_pad.push(extent),
            Some(PageType::Raw) => self.raw_pad.push(extent),
            None => {}
        }
    }

    /// Seeds reusable space by manager kind and retains unclassified fragments.
    ///
    /// Records sections from small metadata and raw managers with their page type. From a
    /// generic-large section, records complete interior pages as raw free space.
    /// The caller can allocate these pages for either page type through
    /// [`allocate`](Self::allocate). Partial edges and sections from other manager kinds remain
    /// unclassified.
    pub(crate) fn seed_persisted(&mut self, kind: Option<ManagerKind>, extent: Extent) {
        for (part, ty) in Self::persisted_parts(self.page_size, kind, extent)
            .into_iter()
            .flatten()
        {
            self.seed(part, ty);
        }
    }

    /// Splits a persisted extent into address-ordered parts with their established page type.
    ///
    /// Generic-large aligned interiors are raw space. Partial edges and sections from other
    /// manager kinds are unclassified.
    fn persisted_parts(
        page_size: FileSpacePageSize,
        kind: Option<ManagerKind>,
        extent: Extent,
    ) -> [Option<(Extent, Option<PageType>)>; 3] {
        match kind {
            Some(ManagerKind::PagedSmallMetadata) => {
                [Some((extent, Some(PageType::Meta))), None, None]
            }
            Some(ManagerKind::PagedSmallRaw) => [Some((extent, Some(PageType::Raw))), None, None],
            Some(ManagerKind::PagedLargeGeneric) => {
                let Some(pages) = extent.aligned_interior(ByteLength::new(page_size.get())) else {
                    return [Some((extent, None)), None, None];
                };
                [
                    Extent::between(extent.start(), pages.start()).map(|head| (head, None)),
                    Some((pages, Some(PageType::Raw))),
                    Extent::between(pages.end(), extent.end()).map(|tail| (tail, None)),
                ]
            }
            Some(ManagerKind::Flat) | None => [Some((extent, None)), None, None],
        }
    }

    /// Seeds one extent with its established page type.
    pub(crate) fn seed(&mut self, extent: Extent, ty: Option<PageType>) {
        match ty {
            Some(ty) => self.track(extent, ty.into()),
            None => self.unclassified.free(extent),
        }
    }

    /// Promotes every page that the seeded lists show to be wholly empty.
    pub(crate) fn finish_seed(&mut self) {
        Self::promote_whole_free_pages(
            &mut self.meta,
            &mut self.raw,
            &mut self.dead,
            self.page_size,
        );
    }

    /// Borrows both reusable page-type lists for indexed reservations.
    pub(crate) fn reservation_batch<'a>(
        &'a mut self,
        reused_allocations: &'a mut u64,
    ) -> ReservationBatch<'a> {
        ReservationBatch::paged(
            &mut self.meta,
            &mut self.raw,
            self.page_size,
            reused_allocations,
        )
    }

    /// Allocates `len` bytes that may be used for `ty`.
    pub(crate) fn allocate(&mut self, len: ByteLength, ty: PageType) -> Option<Extent> {
        let (own, other) = match ty {
            PageType::Meta => (&mut self.meta, &mut self.raw),
            PageType::Raw => (&mut self.raw, &mut self.meta),
        };
        if let Some(extent) = own.alloc(len) {
            return Some(extent);
        }
        let span = ByteLength::new(len.get().checked_next_multiple_of(self.page_size.get())?);
        let claimed = other.alloc_whole_units(span, ByteLength::new(self.page_size.get()))?;
        if span == len {
            return Some(claimed);
        }
        let allocation = Extent::new(claimed.start(), len)
            .expect("the allocation is a non-empty prefix of the claimed extent");
        let remainder = Extent::new(allocation.end(), ByteLength::new(span.get() - len.get()))
            .expect("the remainder is a non-empty suffix of the claimed extent");
        own.free(remainder);
        Some(allocation)
    }

    /// Reserves one complete block under the request's PAGE geometry and effective page type.
    ///
    /// The caller passes a block request. Tries the matching page type before claiming whole
    /// pages from the other type, retaining unused bytes under their resulting page type.
    pub(crate) fn allocate_block(&mut self, request: ReservationRequest) -> Option<Extent> {
        let (own, other) = match request.page_type() {
            PageType::Meta => (&mut self.meta, &mut self.raw),
            PageType::Raw => (&mut self.raw, &mut self.meta),
        };
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(self.page_size, request.size().get()) {
                return self.allocate_block(request.without_sector_constraint());
            }
            if let Some(extent) = own.alloc_block(request, self.page_size) {
                return Some(extent);
            }
            let (claimed, allocation) =
                other.alloc_whole_unit_for_sector(self.page_size, request.size(), phase)?;
            if let Some(head) = Extent::between(claimed.start(), allocation.start()) {
                own.free(head);
            }
            if let Some(tail) = Extent::between(allocation.end(), claimed.end()) {
                own.free(tail);
            }
            return Some(allocation);
        }
        if let Some(extent) = own.alloc_block(request, self.page_size) {
            return Some(extent);
        }
        let span = request
            .size()
            .get()
            .checked_next_multiple_of(self.page_size.get())
            .map(ByteLength::new)?;
        let claimed = other.alloc_whole_units(span, ByteLength::new(self.page_size.get()))?;
        // Whole-page claims start at a page boundary and contain the complete request.
        let allocation = request
            .place_after(claimed.start(), Some(self.page_size))
            .expect("the block fits in the claimed pages")
            .extent();
        if let Some(remainder) = Extent::between(allocation.end(), claimed.end()) {
            own.free(remainder);
        }
        Some(allocation)
    }

    pub(crate) fn peek_request(&self, request: ReservationRequest) -> Option<Extent> {
        let (own, other) = match request.page_type() {
            PageType::Meta => (&self.meta, &self.raw),
            PageType::Raw => (&self.raw, &self.meta),
        };
        if !request.is_block() {
            let len = request.size().length();
            if let Some(extent) = own.find_alloc(len) {
                return Some(extent);
            }
            let span = ByteLength::new(len.get().checked_next_multiple_of(self.page_size.get())?);
            let claimed = other.find_whole_units(span, ByteLength::new(self.page_size.get()))?;
            return Some(
                Extent::new(claimed.start(), len)
                    .expect("the allocation is a non-empty prefix of the claimed extent"),
            );
        }
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(self.page_size, request.size().get()) {
                return self.peek_request(request.without_sector_constraint());
            }
            if let Some(extent) = own.find_block(request, self.page_size) {
                return Some(extent);
            }
            return other
                .find_whole_unit_for_sector(self.page_size, request.size(), phase)
                .map(|(_, allocation)| allocation);
        }
        if let Some(extent) = own.find_block(request, self.page_size) {
            return Some(extent);
        }
        let span = request
            .size()
            .get()
            .checked_next_multiple_of(self.page_size.get())
            .map(ByteLength::new)?;
        let claimed = other.find_whole_units(span, ByteLength::new(self.page_size.get()))?;
        Some(
            request
                .place_after(claimed.start(), Some(self.page_size))
                .expect("the block fits in the claimed pages")
                .extent(),
        )
    }

    /// Returns the longest run that [`Self::allocate`] can serve for `ty`.
    pub(crate) fn largest(&self, ty: PageType) -> ByteLength {
        let (own, other) = match ty {
            PageType::Meta => (&self.meta, &self.raw),
            PageType::Raw => (&self.raw, &self.meta),
        };
        own.largest()
            .max(other.largest_whole_units(ByteLength::new(self.page_size.get())))
    }

    /// Returns an allocation to the free space of `ty`.
    pub(crate) fn return_allocation(&mut self, extent: Extent, ty: PageType) {
        self.track(extent, ty.into());
    }

    /// Borrows classified and unclassified admitted extents and their cached byte totals.
    pub(crate) fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        AdmittedFreeSnapshot::paged(self.page_size, &self.meta, &self.raw, &self.unclassified)
    }

    /// Borrows exact dead, unclassified, and pending padding extents without global sorting.
    pub(crate) fn retained_extents(&self) -> impl Iterator<Item = RetainedExtent> + '_ {
        self.dead
            .extents()
            .iter()
            .copied()
            .map(|extent| RetainedExtent::new(extent, RetainedKind::Dead))
            .chain(
                self.unclassified
                    .extents()
                    .iter()
                    .copied()
                    .map(|extent| RetainedExtent::new(extent, RetainedKind::Unclassified)),
            )
            .chain(
                self.meta_pad.iter().copied().map(|extent| {
                    RetainedExtent::new(extent, RetainedKind::Padding(PageType::Meta))
                }),
            )
            .chain(
                self.raw_pad.iter().copied().map(|extent| {
                    RetainedExtent::new(extent, RetainedKind::Padding(PageType::Raw))
                }),
            )
    }

    /// Returns the start of the free run that reaches `eoa` across all PAGE lists.
    pub(crate) fn trailing_run_start(&self, eoa: RelativeAddress) -> RelativeAddress {
        list::trailing_run_start([&self.meta, &self.raw, &self.dead, &self.unclassified], eoa)
    }

    /// Returns the allocation state that a failed commit may restore.
    pub(crate) fn allocation_snapshot(&self) -> PagedAllocationSnapshot {
        PagedAllocationSnapshot {
            meta: self.meta.clone(),
            raw: self.raw.clone(),
        }
    }

    /// Restores reusable allocations after a commit fails before publication.
    pub(crate) fn restore_allocation(&mut self, snapshot: PagedAllocationSnapshot) {
        self.meta = snapshot.meta;
        self.raw = snapshot.raw;
    }

    /// Copies all PAGE state, including the tail page type and pending padding.
    pub(crate) fn append_snapshot(&self) -> PagedAppendSnapshot {
        PagedAppendSnapshot {
            paged: self.clone(),
        }
    }

    /// Restores all PAGE state after truncation to the pre-append length.
    pub(crate) fn restore_append(&mut self, snapshot: PagedAppendSnapshot) {
        *self = snapshot.paged;
    }

    /// Bounds the PAGE section count before metadata reservation.
    ///
    /// Counts each aligned interior as one section. Includes pending padding, dead and
    /// unclassified extents, and `extents` in the count. The caller adds a separate bound for
    /// reservation effects.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the count exceeds [`usize::MAX`].
    pub(crate) fn tail_section_limit(
        &self,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<usize, FormatError> {
        self.meta
            .extents()
            .iter()
            .chain(self.raw.extents())
            .chain(self.dead.extents())
            .chain(&self.meta_pad)
            .chain(&self.raw_pad)
            .copied()
            .chain(extents)
            .map(|extent| PageParts::new(extent, self.page_size).count())
            .chain(self.unclassified.extents().iter().map(|_| 1))
            .try_fold(0usize, |count, pieces| {
                count
                    .checked_add(pieces)
                    .ok_or(FormatError::ValueTooLargeForPlatform {
                        value: (count as u64).saturating_add(pieces as u64),
                        target: "PAGE persistence section count",
                    })
            })
    }

    /// Reserves metadata capacity in a copy of the allocation state.
    ///
    /// Applies pending frees only after reserving the allocation. Includes metadata-page padding
    /// in the final free sections and excludes any whole pages released above the final EOA.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the allocation, page boundary, or trailing
    /// reserve exceeds [`u64::MAX`].
    pub(crate) fn plan_tail(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
        capacity: ByteLength,
        appended: bool,
    ) -> Result<Option<PagedTail>, FormatError> {
        eoa.get()
            .checked_next_multiple_of(self.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.page_size.get(),
            })?;
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(self.page_size.get()))
            .ok_or(FormatError::OffsetOverflow {
                offset: capacity.get(),
                length: TRAILING_RESERVE_TAILS * 2,
            })?;
        if appended {
            return self
                .plan_append(threshold, eoa, freed, old_blocks)?
                .reserve(capacity)
                .map(Some);
        }
        let Some(capacity) = capacity.nonzero() else {
            return Ok(None);
        };
        self.plan_reusable_tail(
            threshold,
            eoa,
            freed,
            old_blocks,
            ReservationRequest::new(capacity, AllocationClass::Metadata),
        )
    }

    /// Proposes a reservation from existing free space and the state to adopt after publication.
    ///
    /// Returns `None` if no reusable extent fits `request`. Applies `freed` and `old_blocks` to
    /// the proposed post-free state after selecting the reservation, so pending returns cannot
    /// fund it. Leaves the session unchanged. The caller reserves the selected range in the live
    /// state before writing and adopts the proposed state after successful publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the next page boundary or trailing-reserve
    /// calculation exceeds [`u64::MAX`].
    pub(crate) fn plan_reusable_tail(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
        request: ReservationRequest,
    ) -> Result<Option<PagedTail>, FormatError> {
        eoa.get()
            .checked_next_multiple_of(self.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.page_size.get(),
            })?;
        let capacity = request.size().length();
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(self.page_size.get()))
            .ok_or(FormatError::OffsetOverflow {
                offset: capacity.get(),
                length: TRAILING_RESERVE_TAILS * 2,
            })?;
        let mut available = self.clone();
        let allocation = if request.is_block() {
            available.allocate_block(request)
        } else {
            available.allocate(capacity, request.page_type())
        };
        let Some(allocation) = allocation else {
            return Ok(None);
        };
        let (mut post, released_eoa) = available.post_free(
            threshold,
            eoa,
            freed.iter().copied(),
            old_blocks.iter().copied(),
        );
        let final_eoa = post.release_trailing(threshold, released_eoa, capacity);
        Ok(Some(PagedTail {
            allocation,
            post,
            final_eoa,
            appended: false,
            request,
        }))
    }

    /// Proposes post-free sections before sizing storage appended at a page-aligned stored EOA.
    ///
    /// Includes `freed` and `old_blocks` in the proposed state, retaining free trailing bytes
    /// below `eoa`. Leaves the session unchanged and reserves no storage. The caller sizes the
    /// appended reservation through [`PagedAppend::reserve`] and adopts the resulting state
    /// after successful publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the next page boundary exceeds [`u64::MAX`].
    pub(crate) fn plan_append(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> Result<PagedAppend, FormatError> {
        eoa.get()
            .checked_next_multiple_of(self.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.page_size.get(),
            })?;
        let (mut post, released_eoa) = self.post_free(
            threshold,
            eoa,
            freed.iter().copied(),
            old_blocks.iter().copied(),
        );
        if let Some(restored) = Extent::between(released_eoa, eoa) {
            post.track(restored, PageType::Raw.into());
        }
        Ok(PagedAppend { eoa, post })
    }

    /// Builds the PAGE free-space state that a commit would publish.
    ///
    /// # Panics
    ///
    /// Panics on invalid caller geometry as described by [`Self::with_padding`] and
    /// [`PagedPostFree::release_batch`].
    pub(crate) fn post_free(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: impl IntoIterator<Item = (Extent, FreeClass)>,
        old_blocks: impl IntoIterator<Item = Extent>,
    ) -> (PagedPostFree, RelativeAddress) {
        let Self {
            page_size,
            meta,
            raw,
            unclassified,
            dead,
            last: _,
            meta_pad,
            raw_pad,
        } = self;
        let mut post = PagedPostFree {
            page_size: *page_size,
            meta: Self::with_padding(meta, meta_pad),
            raw: Self::with_padding(raw, raw_pad),
            dead: dead.clone(),
            unclassified: unclassified.clone(),
        };
        let old_blocks = old_blocks
            .into_iter()
            .map(|extent| (extent, FreeClass::Page(PageType::Meta)));
        let eoa = post.release_all(threshold, eoa, freed.into_iter().chain(old_blocks));
        Self::promote_whole_free_pages(
            &mut post.meta,
            &mut post.raw,
            &mut post.dead,
            post.page_size,
        );
        (post, eoa)
    }

    /// Adopts a published post-free state and records an appended metadata tail.
    pub(crate) fn adopt_post_free(
        &mut self,
        post: PagedPostFree,
        appended_metadata: bool,
        appended_tail: Option<Extent>,
    ) {
        self.meta = post.meta;
        self.raw = post.raw;
        self.dead = post.dead;
        self.unclassified = post.unclassified;
        self.meta_pad.clear();
        self.raw_pad.clear();
        if appended_metadata {
            self.last = Some(PageType::Meta);
        }
        if let Some(tail) = appended_tail {
            self.meta.free(tail);
        }
    }

    /// Combines already admitted allocation tails with a canonical list in a private copy.
    ///
    /// Orders multiple padding extents once and merges them in bulk. Empty or scalar padding
    /// uses the direct cloning and insertion paths. Ordinary return thresholds do not apply.
    ///
    /// # Panics
    ///
    /// Panics if multiple padding extents overlap each other or `list`. A scalar tail overlapping
    /// `list` can panic in debug builds.
    fn with_padding(list: &FreeList, padding: &[Extent]) -> FreeList {
        if padding.len() <= 1 {
            let mut list = list.clone();
            if let Some(&extent) = padding.first() {
                list.free(extent);
            }
            return list;
        }
        // Padding consists of distinct allocation-created remainders, already admitted as tails.
        let padding = OrderedReturns::new(padding.iter().map(|&extent| (extent, ())).collect())
            .expect("allocation padding is disjoint");
        let padding = FreeList::from_sorted(padding.into_iter().map(|(extent, ())| extent))
            .expect("ordered padding is sorted and disjoint");
        // Allocation padding excludes all previously tracked free space.
        FreeList::from_lists([list, &padding])
            .expect("allocation padding is disjoint from tracked free space")
    }

    fn track(&mut self, extent: Extent, class: FreeClass) {
        Self::route_free(&mut self.meta, &mut self.raw, &mut self.dead, extent, class);
    }

    fn route_free(
        meta: &mut FreeList,
        raw: &mut FreeList,
        dead: &mut FreeList,
        extent: Extent,
        class: FreeClass,
    ) {
        match class {
            FreeClass::Dead => dead.free(extent),
            FreeClass::Page(PageType::Meta) => meta.free(extent),
            FreeClass::Page(PageType::Raw) => raw.free(extent),
        }
    }

    /// Promotes complete aligned interiors of adjacent metadata, raw, and dead regions to raw space.
    ///
    /// Retains each partial edge's original class. Runs in linear time in the number of extents.
    fn promote_whole_free_pages(
        meta: &mut FreeList,
        raw: &mut FreeList,
        dead: &mut FreeList,
        page_size: FileSpacePageSize,
    ) {
        // The PAGE classes track disjoint bytes, and each list is canonical.
        let runs = FreeList::from_lists([&*meta, &*raw, &*dead])
            .expect("PAGE classes have disjoint free extents");
        // Aligned interiors stay inside their sorted, disjoint containing runs.
        let whole_pages = FreeList::from_sorted(
            runs.extents()
                .iter()
                .filter_map(|extent| extent.aligned_interior(ByteLength::new(page_size.get()))),
        )
        .expect("whole-page interiors are sorted and disjoint");
        meta.take_ranges(&whole_pages);
        raw.take_ranges(&whole_pages);
        dead.take_ranges(&whole_pages);
        // The subtraction removes every whole-page interior from the raw list before this merge.
        *raw = FreeList::from_lists([&*raw, &whole_pages])
            .expect("retained raw fragments are disjoint from promoted pages");
    }
}

/// Describes a metadata reservation and the PAGE state to publish with it.
///
/// The allocation's endpoints and EOA are [`RelativeAddress`] values relative to the file's address
/// base. Planning leaves the session unchanged, and the caller adopts [`Self::post`] after
/// successful publication.
#[derive(Debug)]
pub struct PagedTail {
    /// The complete metadata allocation, including any owned padding.
    pub allocation: Extent,
    /// The final free-space state, including returned reservation gaps and its page tail.
    pub post: PagedPostFree,
    /// The page-aligned end of allocation to publish.
    pub final_eoa: RelativeAddress,
    /// Whether the reservation begins at the previous end of allocation.
    pub appended: bool,
    request: ReservationRequest,
}

impl PagedTail {
    /// Returns reservation gaps to the proposed metadata free-space state.
    ///
    /// The caller passes ordered, disjoint padding ranges inside the complete reservation.
    /// Adjacent ranges are coalesced, and complete free-page interiors are promoted. The
    /// session remains unchanged until the caller adopts the proposed state after publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if ranges are unordered, overlap, extend outside the
    /// reservation, or overlap the proposed free-space state.
    pub fn with_metadata_padding(mut self, padding: &[Extent]) -> Result<Self, FormatError> {
        if padding.is_empty() {
            return Ok(self);
        }
        let padding = FreeList::from_sorted(padding.iter().copied()).map_err(|err| {
            FormatError::Internal(format!("invalid PAGE allocation padding: {err}"))
        })?;
        let PagedPostFree {
            page_size,
            meta,
            raw,
            dead,
            unclassified,
        } = &mut self.post;
        for &extent in padding.extents() {
            if !self.allocation.range().contains(extent.range()) {
                return Err(FormatError::Internal(
                    "PAGE allocation padding is outside its reservation".into(),
                ));
            }
            for list in [&*meta, &*raw, &*dead, &*unclassified] {
                let index = list
                    .extents()
                    .partition_point(|free| free.end() <= extent.start());
                if list
                    .extents()
                    .get(index)
                    .is_some_and(|free| free.start() < extent.end())
                {
                    return Err(FormatError::Internal(
                        "PAGE allocation padding overlaps free space".into(),
                    ));
                }
            }
        }
        *meta = FreeList::from_lists([&*meta, &padding]).map_err(|err| {
            FormatError::Internal(format!("invalid PAGE allocation padding: {err}"))
        })?;
        PagedEdit::promote_whole_free_pages(meta, raw, dead, *page_size);
        Ok(self)
    }

    /// Returns the request whose placement the caller reproduces when reserving live space.
    pub fn reservation_request(&self) -> ReservationRequest {
        self.request
    }
}

/// A proposed PAGE post-free state before an appended reservation has been sized.
///
/// Previously released trailing bytes below the input EOA remain in this state as free space.
/// The caller measures the managers, then passes the complete capacity to [`Self::reserve`].
/// Planning leaves the session unchanged.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::ByteLength;
/// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
/// use hdf5_pure_space::__private::{Extent, SessionSpace};
///
/// let space = SessionSpace::from_strategy(
///     Some(FileSpaceStrategy::Page), ByteLength::new(1), FileSpacePageSize::DEFAULT,
/// );
/// let append = space.plan_paged_append(RelativeAddress::new(8_192), &[], &[])?;
/// assert_eq!(append.admitted_snapshot().reusable_bytes()?, ByteLength::new(0));
/// let tail = append.reserve(ByteLength::new(256))?;
/// assert_eq!(
///     tail.allocation,
///     Extent::new(RelativeAddress::new(8_192), ByteLength::new(256)).unwrap(),
/// );
/// assert_eq!(tail.final_eoa, RelativeAddress::new(12_288));
/// assert_eq!(tail.post.admitted_snapshot().reusable_bytes()?, ByteLength::new(3_840));
/// assert_eq!(space.admitted_snapshot().reusable_bytes()?, ByteLength::new(0));
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Debug)]
pub struct PagedAppend {
    eoa: RelativeAddress,
    post: PagedPostFree,
}

impl PagedAppend {
    /// Borrows the canonical free-space state for manager projection before reservation.
    pub fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        self.post.admitted_snapshot()
    }

    /// Plans `capacity` bytes at the input EOA and returns the remaining metadata-page tail.
    ///
    /// The caller passes a nonzero capacity. The final EOA is page-aligned, and all addresses
    /// remain stored, base-relative addresses. The reservation excludes the input free sections.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if capacity is zero or address, trailing-reserve,
    /// or page-alignment calculations overflow.
    pub fn reserve(self, capacity: ByteLength) -> Result<PagedTail, FormatError> {
        let Self { eoa, mut post } = self;
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(post.page_size.get()))
            .ok_or(FormatError::OffsetOverflow {
                offset: capacity.get(),
                length: TRAILING_RESERVE_TAILS * 2,
            })?;
        let request = ReservationRequest::new(
            capacity.nonzero().ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: capacity.get(),
            })?,
            AllocationClass::Metadata,
        );
        let allocation = request.place_after(eoa, None)?.extent();
        let end = allocation.end();
        let final_eoa = end
            .get()
            .checked_next_multiple_of(post.page_size.get())
            .map(RelativeAddress::new)
            .ok_or(FormatError::OffsetOverflow {
                offset: end.get(),
                length: post.page_size.get(),
            })?;
        if let Some(tail) = Extent::between(end, final_eoa) {
            post.track(tail, PageType::Meta.into());
        }
        Ok(PagedTail {
            allocation,
            post,
            final_eoa,
            appended: true,
            request,
        })
    }
}

/// Holds the free-space state a paged commit is preparing to publish.
#[derive(Debug)]
pub struct PagedPostFree {
    page_size: FileSpacePageSize,
    meta: FreeList,
    raw: FreeList,
    dead: FreeList,
    unclassified: FreeList,
}

impl PagedPostFree {
    /// Borrows admitted extents and cached totals from the proposed post-publication state.
    pub fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        AdmittedFreeSnapshot::paged(self.page_size, &self.meta, &self.raw, &self.unclassified)
    }

    /// Returns read-only sections for persistence planning.
    pub fn sections(&self) -> PagedSections {
        PagedSections {
            metadata: self.meta.extents().to_vec(),
            raw: self.raw.extents().to_vec(),
            unclassified: self.unclassified.extents().to_vec(),
        }
    }

    /// Releases the trailing whole-page run while retaining manager-tail reserve space.
    pub(crate) fn release_trailing(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        tail_len: ByteLength,
    ) -> RelativeAddress {
        let start =
            list::trailing_run_start([&self.meta, &self.raw, &self.dead, &self.unclassified], eoa);
        let page_size = self.page_size.get();
        let Some(cut) = start
            .get()
            .checked_next_multiple_of(page_size)
            .map(RelativeAddress::new)
        else {
            return eoa;
        };
        if cut >= eoa {
            return eoa;
        }
        let Some(run_len) = eoa.checked_distance_from(cut) else {
            return eoa;
        };
        let published_eoa = if ByteLength::new(run_len) < threshold {
            cut
        } else {
            let Some(keep) = TRAILING_RESERVE_TAILS
                .checked_mul(tail_len.get())
                .and_then(|reserve| reserve.checked_next_multiple_of(page_size))
                .map(ByteLength::new)
            else {
                return eoa;
            };
            let Some(release_min) = keep.get().checked_mul(2).map(ByteLength::new) else {
                return eoa;
            };
            if ByteLength::new(run_len) < release_min {
                return eoa;
            }
            let Ok(published_eoa) = cut.checked_add(keep.get()) else {
                return eoa;
            };
            published_eoa
        };
        let released = Extent::between(published_eoa, eoa)
            .expect("the released range ends at the current end of allocation");
        self.meta.take_range(released);
        self.raw.take_range(released);
        self.dead.take_range(released);
        self.unclassified.take_range(released);
        published_eoa
    }

    /// Admits original returns, reconsiders completed pages, and releases dropped EOF tails.
    ///
    /// Reconsiders completed pages individually when the threshold exceeds the page size.
    /// Retains original dropped boundaries and classes for tail release.
    ///
    /// # Panics
    ///
    /// Panics on overlapping returns as described by [`Self::release_batch`].
    fn release_all(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> RelativeAddress {
        let extents: Vec<_> = extents.into_iter().collect();
        let mut dropped = self.release_batch(threshold, extents.iter().copied());
        if threshold > ByteLength::new(self.page_size.get()) {
            let completed = self.pages_completed_by_merges(&extents, &dropped);
            dropped.extend(self.release_pages(threshold, completed));
        }
        self.give_back(eoa, dropped)
    }

    /// Returns candidate pages wholly covered by metadata, raw, and dead regions.
    ///
    /// Candidates come from the boundary pages of admitted fragments shorter than one page.
    fn pages_completed_by_merges(
        &self,
        extents: &[(Extent, FreeClass)],
        dropped: &[(Extent, FreeClass)],
    ) -> BTreeSet<Extent> {
        let page_size = self.page_size.get();
        let dropped: BTreeSet<_> = dropped.iter().map(|&(extent, _)| extent).collect();
        let candidates: BTreeSet<_> = extents
            .iter()
            .map(|&(extent, _)| extent)
            .filter(|extent| {
                (ByteLength::new(1)..ByteLength::new(page_size)).contains(&extent.len())
                    && !dropped.contains(extent)
            })
            .flat_map(|extent| [extent.start().get(), extent.end().get() - 1])
            .map(|addr| RelativeAddress::new(addr / page_size * page_size))
            .filter_map(|page| Extent::new(page, ByteLength::new(page_size)))
            .collect();
        // The PAGE classes track disjoint bytes, and adjacent bytes form one canonical run.
        let runs = FreeList::from_lists([&self.meta, &self.raw, &self.dead])
            .expect("PAGE classes have disjoint free extents");
        let mut runs = runs.extents().iter().peekable();
        candidates
            .into_iter()
            .filter(|page| {
                while runs.peek().is_some_and(|run| run.end() <= page.start()) {
                    runs.next();
                }
                runs.peek()
                    .is_some_and(|run| run.start() <= page.start() && run.end() >= page.end())
            })
            .collect()
    }

    /// Applies whole-page threshold admission to each completed page after batch subtraction.
    fn release_pages(
        &mut self,
        threshold: ByteLength,
        pages: BTreeSet<Extent>,
    ) -> Vec<(Extent, FreeClass)> {
        let pages: Vec<_> = pages.into_iter().collect();
        // The set contains distinct whole pages in ascending address order.
        let removed = FreeList::from_sorted(pages.iter().copied())
            .expect("completed pages are sorted and disjoint");
        for list in [&mut self.meta, &mut self.raw, &mut self.dead] {
            list.take_ranges(&removed);
        }
        self.release_batch(
            threshold,
            pages
                .into_iter()
                .map(|page| (page, FreeClass::Page(PageType::Raw))),
        )
    }

    fn give_back(
        &mut self,
        eoa: RelativeAddress,
        mut dropped: Vec<(Extent, FreeClass)>,
    ) -> RelativeAddress {
        let page_size = self.page_size.get();
        dropped.retain(|&(extent, _)| extent.len() >= ByteLength::new(page_size));
        dropped.sort_unstable_by_key(|&(extent, _)| Reverse(extent.start()));
        let mut start = eoa;
        let mut head = None;
        for (extent, class) in dropped {
            if extent.end() != start {
                break;
            }
            start = extent.start();
            head = Some(class);
        }
        let Some(aligned) = start
            .get()
            .checked_next_multiple_of(page_size)
            .map(RelativeAddress::new)
        else {
            return eoa;
        };
        if let Some(class) = head.filter(|_| start != aligned) {
            let head =
                Extent::between(start, aligned).expect("page alignment leaves a non-empty prefix");
            self.track(head, class);
        }
        aligned
    }
}

impl TrackedSpace for PagedPostFree {
    type Class = FreeClass;

    fn merges(&self, extent: Extent) -> bool {
        let page_size = ByteLength::new(self.page_size.get());
        let typed = [&self.meta, &self.raw, &self.dead];
        if extent.len() < page_size {
            return typed
                .into_iter()
                .any(|list| list.adjoins_within(extent, page_size));
        }
        typed
            .into_iter()
            .any(|list| list.adjoins_whole_unit(extent, page_size))
            || self.unclassified.adjoins(extent)
    }

    fn track(&mut self, extent: Extent, class: FreeClass) {
        PagedEdit::route_free(&mut self.meta, &mut self.raw, &mut self.dead, extent, class);
    }

    fn release_each(
        &mut self,
        threshold: ByteLength,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> Vec<(Extent, FreeClass)> {
        self.release_batch(threshold, extents)
    }
}

#[cfg(test)]
impl Clone for PagedPostFree {
    fn clone(&self) -> Self {
        let Self {
            page_size,
            meta,
            raw,
            dead,
            unclassified,
        } = self;
        Self {
            page_size: *page_size,
            meta: meta.clone(),
            raw: raw.clone(),
            dead: dead.clone(),
            unclassified: unclassified.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::*;
    use crate::admission::Release;
    use crate::persistence::ManagerSections;

    mod admission;
    mod normalization;
    mod persistence;

    const PAGE: u64 = FileSpacePageSize::DEFAULT.get();
    const META: FreeClass = FreeClass::Page(PageType::Meta);
    const RAW: FreeClass = FreeClass::Page(PageType::Raw);
    const THRESHOLD_IN_A_PAGE: u64 = 64;
    const SHORT_OF_THRESHOLD: u64 = THRESHOLD_IN_A_PAGE - 1;
    const EXTENT_AT: u64 = PAGE + 1024;
    const THRESHOLD_OF_THREE_PAGES: u64 = 3 * PAGE;

    #[rstest]
    #[case::aligned(0, 0, 1, 3)]
    #[case::unaligned_head(1, 0, 2, 2)]
    #[case::unaligned_tail(0, 1, 1, 2)]
    #[case::unaligned_edges(1, 1, 2, 1)]
    fn generic_sections_reuse_complete_pages_and_preserve_unclassified_edges(
        #[case] head_offset: u64,
        #[case] tail_offset: u64,
        #[case] first_page: u64,
        #[case] page_count: u64,
        #[values(512, 1_536, 4_096)] page_size: u64,
        #[values(PageType::Meta, PageType::Raw)] ty: PageType,
    ) {
        let page = FileSpacePageSize::try_from(page_size).unwrap();
        let start = page_size + head_offset;
        let end = 4 * page_size - tail_offset;
        let section = extent(start, end - start);
        let pages = extent(first_page * page_size, page_count * page_size);
        let edges: Vec<_> = [
            Extent::between(RelativeAddress::new(start), pages.start()),
            Extent::between(pages.end(), RelativeAddress::new(end)),
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut paged = PagedEdit::new(page);
        paged.seed_persisted(Some(ManagerKind::PagedLargeGeneric), section);
        paged.finish_seed();
        assert_eq!(paged.sections().metadata(), []);
        assert_eq!(paged.sections().raw(), [pages]);
        assert_eq!(paged.sections().unclassified(), edges);
        assert_eq!(
            paged.admitted_snapshot().reusable_bytes().unwrap(),
            pages.len()
        );
        assert_eq!(paged.largest(ty), pages.len());
        assert_eq!(
            paged.allocate(ByteLength::new(pages.len().get() + 1), ty),
            None
        );

        let mut reopened = PagedEdit::new(page);
        for manager in ManagerSections::paged(&paged.sections(), page) {
            for &extent in manager.sections() {
                reopened.seed_persisted(Some(manager.kind()), extent);
            }
        }
        reopened.finish_seed();
        assert_eq!(reopened.sections().metadata(), []);
        assert_eq!(reopened.sections().raw(), [pages]);
        assert_eq!(reopened.sections().unclassified(), edges);

        let snapshot = paged.allocation_snapshot();
        let length = pages.len().get() - page_size / 2;
        let allocation = Extent::new(pages.start(), ByteLength::new(length)).unwrap();
        assert_eq!(
            paged.allocate(ByteLength::new(length), ty),
            Some(allocation)
        );
        assert_eq!(paged.sections().unclassified(), edges);
        assert_eq!(
            paged.admitted_snapshot().reusable_bytes().unwrap(),
            ByteLength::new(page_size / 2)
        );
        assert_eq!(paged.allocate(ByteLength::new(page_size / 2 + 1), ty), None);
        paged.restore_allocation(snapshot);
        assert_eq!(paged.sections().metadata(), []);
        assert_eq!(paged.sections().raw(), [pages]);
        assert_eq!(paged.sections().unclassified(), edges);
        assert_eq!(paged.allocate(pages.len(), ty), Some(pages));
        assert_eq!(paged.allocate(ByteLength::new(1), ty), None);
        assert_eq!(paged.sections().unclassified(), edges);
    }

    #[rstest]
    #[case::inside_page(PAGE + 1, PAGE - 2)]
    #[case::crosses_boundary(2 * PAGE - 1, 2)]
    #[case::unaligned_page_length(PAGE + 1, PAGE)]
    #[case::last_partial_page(u64::MAX - 3, 3)]
    fn generic_sections_composed_of_partial_pages_remain_unclassified(
        #[case] start: u64,
        #[case] length: u64,
    ) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let section = extent(start, length);
        paged.seed_persisted(Some(ManagerKind::PagedLargeGeneric), section);
        paged.finish_seed();
        assert_eq!(paged.sections().metadata(), []);
        assert_eq!(paged.sections().raw(), []);
        assert_eq!(paged.sections().unclassified(), [section]);
        assert_eq!(
            paged.admitted_snapshot().reusable_bytes().unwrap(),
            ByteLength::new(0)
        );
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Meta), None);
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Raw), None);
    }

    #[rstest]
    #[case::flat(Some(ManagerKind::Flat))]
    #[case::unknown(None)]
    fn flat_and_unknown_manager_sections_remain_unclassified(#[case] kind: Option<ManagerKind>) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let section = extent(PAGE + 1, 3 * PAGE);
        paged.seed_persisted(kind, section);
        paged.finish_seed();
        assert_eq!(paged.sections().metadata(), []);
        assert_eq!(paged.sections().raw(), []);
        assert_eq!(paged.sections().unclassified(), [section]);
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Meta), None);
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Raw), None);
    }

    #[test]
    fn generic_section_at_the_address_limit_reuses_only_its_complete_page() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let start = u64::MAX - 2 * PAGE + 1;
        let section = extent(start, 2 * PAGE - 1);
        let tail = extent(start + PAGE, PAGE - 1);
        paged.seed_persisted(Some(ManagerKind::PagedLargeGeneric), section);
        paged.finish_seed();
        assert_eq!(paged.sections().raw(), [extent(start, PAGE)]);
        assert_eq!(paged.sections().unclassified(), [tail]);
        assert_eq!(
            paged.allocate(ByteLength::new(PAGE), PageType::Raw),
            Some(extent(start, PAGE))
        );
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Raw), None);
        assert_eq!(paged.sections().unclassified(), [tail]);
    }

    #[test]
    fn reusable_bytes_check_the_page_list_sum() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.meta.free(extent(0, u64::MAX));
        paged.raw.free(extent(0, 1));
        assert_eq!(
            paged.admitted_snapshot().reusable_bytes(),
            Err(FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            })
        );
    }

    #[rstest]
    #[case::unknown(None)]
    #[case::metadata(Some(PageType::Meta))]
    #[case::raw(Some(PageType::Raw))]
    fn append_snapshot_restores_every_page_state_field(#[case] tail: Option<PageType>) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE + 16, 100), Some(PageType::Meta));
        paged.seed(extent(2 * PAGE + 16, 100), Some(PageType::Raw));
        paged.track(extent(3 * PAGE + 16, 100), FreeClass::Dead);
        paged.seed(extent(4 * PAGE + 16, 100), None);
        paged.record_page_padding(PageTransition::Pad {
            extent: extent(5 * PAGE + 16, 100),
            track_as: Some(PageType::Meta),
        });
        paged.record_page_padding(PageTransition::Pad {
            extent: extent(6 * PAGE + 16, 100),
            track_as: Some(PageType::Raw),
        });
        paged.last = tail;
        let snapshot = paged.append_snapshot();
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Meta),
            Some(extent(PAGE + 16, 50))
        );
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Raw),
            Some(extent(2 * PAGE + 16, 50))
        );
        let (post, _) = paged.post_free(
            ByteLength::new(1),
            RelativeAddress::new(12 * PAGE),
            [(extent(7 * PAGE + 16, 100), FreeClass::Dead)],
            [],
        );
        paged.adopt_post_free(post, true, None);
        paged.seed(extent(8 * PAGE + 16, 100), None);
        let next = if tail == Some(PageType::Meta) {
            PageType::Raw
        } else {
            PageType::Meta
        };
        paged.record_transition(next, PageTransition::Unchanged);
        paged.record_page_padding(
            paged
                .page_padding(RelativeAddress::new(9 * PAGE + 16))
                .unwrap()
                .unwrap(),
        );
        paged.restore_append(snapshot);
        let PagedEdit {
            page_size,
            meta,
            raw,
            unclassified,
            dead,
            last,
            meta_pad,
            raw_pad,
        } = paged;
        assert_eq!(page_size, FileSpacePageSize::DEFAULT);
        assert_eq!(meta.extents(), [extent(PAGE + 16, 100)]);
        assert_eq!(raw.extents(), [extent(2 * PAGE + 16, 100)]);
        assert_eq!(dead.extents(), [extent(3 * PAGE + 16, 100)]);
        assert_eq!(unclassified.extents(), [extent(4 * PAGE + 16, 100)]);
        assert_eq!(
            [
                meta.total_bytes(),
                raw.total_bytes(),
                dead.total_bytes(),
                unclassified.total_bytes()
            ],
            [ByteLength::new(100); 4]
        );
        assert_eq!(last, tail);
        assert_eq!(meta_pad, [extent(5 * PAGE + 16, 100)]);
        assert_eq!(raw_pad, [extent(6 * PAGE + 16, 100)]);
    }

    #[test]
    fn allocation_snapshot_retains_page_state_for_the_grown_image() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE + 16, 100), Some(PageType::Raw));
        let snapshot = paged.allocation_snapshot();
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Raw),
            Some(extent(PAGE + 16, 50))
        );
        paged.record_transition(PageType::Raw, PageTransition::Unchanged);
        let padding = paged
            .page_padding(RelativeAddress::new(2 * PAGE + 16))
            .unwrap()
            .unwrap();
        paged.record_page_padding(padding);
        paged.record_transition(PageType::Meta, PageTransition::Unchanged);
        paged.restore_allocation(snapshot);
        assert_eq!(paged.sections().raw(), [extent(PAGE + 16, 100)]);
        assert_eq!(paged.tail_type(), Some(PageType::Meta));
        assert_eq!(
            paged.pending_padding(PageType::Raw),
            [extent(2 * PAGE + 16, PAGE - 16)]
        );
        assert_eq!(paged.pending_padding(PageType::Meta), []);
    }

    #[test]
    fn page_mutations_update_and_restore_cached_totals() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let totals = |paged: &PagedEdit| {
            [
                paged.meta.total_bytes(),
                paged.raw.total_bytes(),
                paged.dead.total_bytes(),
                paged.unclassified.total_bytes(),
            ]
        };
        paged.seed(extent(PAGE, PAGE / 2), Some(PageType::Meta));
        paged.track(extent(PAGE + PAGE / 2, PAGE / 2), FreeClass::Dead);
        paged.seed(extent(3 * PAGE + 100, 50), None);
        assert_eq!(
            totals(&paged),
            [PAGE / 2, 0, PAGE / 2, 50].map(ByteLength::new)
        );
        paged.finish_seed();
        assert_eq!(totals(&paged), [0, PAGE, 0, 50].map(ByteLength::new));
        let snapshot = paged.allocation_snapshot();
        assert_eq!(
            paged.allocate(ByteLength::new(100), PageType::Meta),
            Some(extent(PAGE, 100))
        );
        assert_eq!(totals(&paged), [PAGE - 100, 0, 0, 50].map(ByteLength::new));
        paged.restore_allocation(snapshot);
        assert_eq!(totals(&paged), [0, PAGE, 0, 50].map(ByteLength::new));
        let (post, eoa) = paged.post_free(
            ByteLength::new(1),
            RelativeAddress::new(6 * PAGE),
            [(extent(2 * PAGE, 100), PageType::Raw.into())],
            [extent(4 * PAGE + 100, 50)],
        );
        assert_eq!(eoa, RelativeAddress::new(6 * PAGE));
        assert_eq!(
            [
                post.meta.total_bytes(),
                post.raw.total_bytes(),
                post.dead.total_bytes(),
                post.unclassified.total_bytes(),
            ],
            [50, PAGE + 100, 0, 50].map(ByteLength::new)
        );
        assert_eq!(totals(&paged), [0, PAGE, 0, 50].map(ByteLength::new));
        paged.adopt_post_free(post, false, None);
        assert_eq!(totals(&paged), [50, PAGE + 100, 0, 50].map(ByteLength::new));
    }

    #[rstest::rstest]
    #[case::below_threshold(8_192, 200)]
    #[case::page_tail(1, 512)]
    #[case::multiple_pages(1, 4_096)]
    fn appended_tail_is_part_of_the_planned_state(#[case] threshold: u64, #[case] capacity: u64) {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let plan = paged
            .plan_tail(
                ByteLength::new(threshold),
                RelativeAddress::new(8_192),
                &[],
                &[],
                ByteLength::new(capacity),
                true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(plan.allocation, extent(8_192, capacity));
        assert_eq!(
            plan.final_eoa,
            RelativeAddress::new((8_192 + capacity).next_multiple_of(4_096))
        );
        let expected = Extent::between(RelativeAddress::new(8_192 + capacity), plan.final_eoa);
        assert_eq!(plan.post.sections().metadata(), expected.as_slice());
        assert!(paged.sections().metadata().is_empty());
    }

    #[rstest::rstest]
    #[case::pending_object(false)]
    #[case::old_manager(true)]
    fn pending_frees_cannot_fund_a_tail_reservation(#[case] old_manager: bool) {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let freed = if old_manager {
            Vec::new()
        } else {
            alloc::vec![(extent(4_096, 500), PageType::Meta.into())]
        };
        let old_blocks = if old_manager {
            alloc::vec![extent(4_096, 500)]
        } else {
            Vec::new()
        };
        assert!(
            paged
                .plan_tail(
                    ByteLength::new(1),
                    RelativeAddress::new(8_192),
                    &freed,
                    &old_blocks,
                    ByteLength::new(300),
                    false
                )
                .unwrap()
                .is_none()
        );
        let appended = paged
            .plan_tail(
                ByteLength::new(1),
                RelativeAddress::new(8_192),
                &freed,
                &old_blocks,
                ByteLength::new(300),
                true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            appended.post.sections().metadata(),
            [extent(4_096, 500), extent(8_492, 3_796)]
        );
    }

    #[test]
    fn a_pure_tail_plan_reserves_only_durable_metadata() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(100, 500), Some(PageType::Meta));
        paged.seed(extent(4_096, 4_096), Some(PageType::Raw));
        let plan = paged
            .plan_tail(
                ByteLength::new(1),
                RelativeAddress::new(8_192),
                &[],
                &[],
                ByteLength::new(300),
                false,
            )
            .unwrap()
            .unwrap();
        assert_eq!(plan.allocation, extent(100, 300));
        assert!(!plan.appended);
        assert_eq!(plan.post.sections().metadata(), [extent(400, 200)]);
        assert_eq!(paged.sections().metadata(), [extent(100, 500)]);
    }

    #[test]
    fn tail_section_limit_includes_hidden_dead_fragments_and_page_splits() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.track(extent(4_000, 5_000), FreeClass::Dead);
        paged.meta_pad.push(extent(100, 50));
        assert_eq!(paged.tail_section_limit([extent(12_000, 500)]).unwrap(), 6);
    }

    #[rstest]
    #[case::one_page(1)]
    #[case::hole(256)]
    #[case::many_pages(1 << 32)]
    fn tail_section_limit_counts_semantic_pieces_in_every_input_class(#[case] pages: u64) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.meta.free(extent(0, pages * PAGE));
        paged.raw.free(extent((pages + 1) * PAGE, pages * PAGE));
        paged
            .dead
            .free(extent((2 * pages + 2) * PAGE, pages * PAGE));
        paged
            .unclassified
            .free(extent((3 * pages + 3) * PAGE + 100, pages * PAGE));
        let padding_start = (4 * pages + 4) * PAGE;
        paged.meta_pad.push(extent(padding_start + 4_000, 200));
        paged
            .raw_pad
            .push(extent(padding_start + 2 * PAGE + 100, 100));
        let returned = extent(padding_start + 3 * PAGE + 4_000, pages * PAGE + 200);
        assert_eq!(paged.tail_section_limit([returned]).unwrap(), 10);
    }

    #[rstest]
    #[case::one(1)]
    #[case::several(16)]
    fn tail_section_limit_grows_with_distinct_runs(#[case] count: usize) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        for index in 0..count {
            paged.raw.free(extent(index as u64 * 2 * PAGE, PAGE));
        }
        assert_eq!(paged.tail_section_limit([]).unwrap(), count);
    }

    #[test]
    fn a_tail_plan_rejects_an_overflowing_page_boundary() {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        assert!(matches!(
            paged.plan_tail(ByteLength::new(1), RelativeAddress::new(u64::MAX - 1), &[], &[], ByteLength::new(1), true),
            Err(FormatError::OffsetOverflow {
                offset: value,
                length: 4_096
            }) if value == u64::MAX - 1
        ));
    }

    #[test]
    fn an_aligned_page_transition_needs_no_padding() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.last = Some(PageType::Meta);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(PAGE), PageType::Raw)
                .unwrap(),
            PageTransition::Unchanged
        );
    }

    #[test]
    fn a_same_type_partial_page_transition_needs_no_padding() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.last = Some(PageType::Raw);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(5000), PageType::Raw)
                .unwrap(),
            PageTransition::Unchanged
        );
    }

    #[test]
    fn a_metadata_to_raw_transition_tracks_metadata_padding() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.last = Some(PageType::Meta);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(5000), PageType::Raw)
                .unwrap(),
            PageTransition::Pad {
                extent: Extent::new(RelativeAddress::new(5000), ByteLength::new(3192)).unwrap(),
                track_as: Some(PageType::Meta),
            }
        );
    }

    #[test]
    fn a_raw_to_metadata_transition_tracks_raw_padding() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.last = Some(PageType::Raw);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(5000), PageType::Meta)
                .unwrap(),
            PageTransition::Pad {
                extent: Extent::new(RelativeAddress::new(5000), ByteLength::new(3192)).unwrap(),
                track_as: Some(PageType::Raw),
            }
        );
    }

    #[test]
    fn an_unknown_tail_transition_leaves_padding_unclassified() {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(5000), PageType::Meta)
                .unwrap(),
            PageTransition::Pad {
                extent: Extent::new(RelativeAddress::new(5000), ByteLength::new(3192)).unwrap(),
                track_as: None,
            }
        );
    }

    #[test]
    fn a_non_power_of_two_page_size_plans_exact_padding() {
        let page_size = FileSpacePageSize::try_from(1000).unwrap();
        let mut paged = PagedEdit::new(page_size);
        paged.last = Some(PageType::Meta);
        assert_eq!(
            paged
                .plan_transition(RelativeAddress::new(1500), PageType::Raw)
                .unwrap(),
            PageTransition::Pad {
                extent: Extent::new(RelativeAddress::new(1500), ByteLength::new(500)).unwrap(),
                track_as: Some(PageType::Meta),
            }
        );
    }

    #[test]
    fn a_page_that_is_wholly_free_or_dead_is_promoted_whole() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged
            .meta
            .free(Extent::new(RelativeAddress::new(PAGE), ByteLength::new(2048)).unwrap());
        paged
            .dead
            .free(Extent::new(RelativeAddress::new(PAGE + 2048), ByteLength::new(2048)).unwrap());
        paged
            .dead
            .free(Extent::new(RelativeAddress::new(2 * PAGE), ByteLength::new(PAGE)).unwrap());
        paged.raw.free(
            Extent::new(RelativeAddress::new(3 * PAGE + 1024), ByteLength::new(1024)).unwrap(),
        );
        paged.finish_seed();
        assert_eq!(
            paged.raw.sections(),
            [(PAGE, 2 * PAGE), (3 * PAGE + 1024, 1024)]
        );
        assert!(paged.meta.sections().is_empty());
        assert!(paged.dead.sections().is_empty());
    }

    #[test]
    fn dead_space_short_of_a_whole_page_is_not_promoted() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged
            .dead
            .free(Extent::new(RelativeAddress::new(PAGE), ByteLength::new(512)).unwrap());
        paged
            .raw
            .free(Extent::new(RelativeAddress::new(PAGE + 512), ByteLength::new(1024)).unwrap());
        paged.finish_seed();
        assert_eq!(paged.dead.sections(), [(PAGE, 512)]);
        assert_eq!(paged.raw.sections(), [(PAGE + 512, 1024)]);
    }

    #[rstest]
    #[case::metadata_short_of_it(META, THRESHOLD_IN_A_PAGE - 1, Release::Drop, [vec![], vec![], vec![]])]
    #[case::metadata_at_it(
        META,
        THRESHOLD_IN_A_PAGE,
        Release::Track,
        [vec![(EXTENT_AT, THRESHOLD_IN_A_PAGE)], vec![], vec![]]
    )]
    #[case::metadata_past_it(
        META,
        THRESHOLD_IN_A_PAGE + 1,
        Release::Track,
        [vec![(EXTENT_AT, THRESHOLD_IN_A_PAGE + 1)], vec![], vec![]]
    )]
    #[case::raw_short_of_it(RAW, THRESHOLD_IN_A_PAGE - 1, Release::Drop, [vec![], vec![], vec![]])]
    #[case::raw_at_it(
        RAW,
        THRESHOLD_IN_A_PAGE,
        Release::Track,
        [vec![], vec![(EXTENT_AT, THRESHOLD_IN_A_PAGE)], vec![]]
    )]
    #[case::dead_short_of_it(FreeClass::Dead, THRESHOLD_IN_A_PAGE - 1, Release::Drop, [vec![], vec![], vec![]])]
    #[case::dead_at_it(
        FreeClass::Dead,
        THRESHOLD_IN_A_PAGE,
        Release::Track,
        [vec![], vec![], vec![(EXTENT_AT, THRESHOLD_IN_A_PAGE)]]
    )]
    fn an_isolated_paged_extent_is_tracked_from_the_threshold_up(
        #[case] class: FreeClass,
        #[case] len: u64,
        #[case] release: Release,
        #[case] expected: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&[vec![], vec![], vec![]]);
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_IN_A_PAGE),
                Extent::new(RelativeAddress::new(EXTENT_AT), ByteLength::new(len)).unwrap(),
                class
            ),
            release
        );
        assert_eq!(paged_sections(&post), expected);
    }

    #[rstest]
    #[case::metadata_above_metadata(
        META,
        [vec![(EXTENT_AT - 100, 100)], vec![], vec![]],
        [vec![(EXTENT_AT - 100, 100 + SHORT_OF_THRESHOLD)], vec![], vec![]]
    )]
    #[case::raw_below_raw(
        RAW,
        [vec![], vec![(EXTENT_AT + SHORT_OF_THRESHOLD, 100)], vec![]],
        [vec![], vec![(EXTENT_AT, SHORT_OF_THRESHOLD + 100)], vec![]]
    )]
    #[case::dead_above_raw(
        FreeClass::Dead,
        [vec![], vec![(EXTENT_AT - 100, 100)], vec![]],
        [vec![], vec![(EXTENT_AT - 100, 100)], vec![(EXTENT_AT, SHORT_OF_THRESHOLD)]]
    )]
    #[case::raw_below_dead(
        RAW,
        [vec![], vec![], vec![(EXTENT_AT + SHORT_OF_THRESHOLD, 100)]],
        [vec![], vec![(EXTENT_AT, SHORT_OF_THRESHOLD)], vec![(EXTENT_AT + SHORT_OF_THRESHOLD, 100)]]
    )]
    fn a_sub_threshold_paged_extent_merges_beside_free_space_in_its_page(
        #[case] class: FreeClass,
        #[case] tracked: [Vec<(u64, u64)>; 3],
        #[case] expected: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&tracked);
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_IN_A_PAGE),
                Extent::new(
                    RelativeAddress::new(EXTENT_AT),
                    ByteLength::new(SHORT_OF_THRESHOLD)
                )
                .unwrap(),
                class
            ),
            Release::Merge
        );
        assert_eq!(paged_sections(&post), expected);
    }

    #[rstest]
    #[case::metadata_above_metadata(META, PAGE, [vec![(PAGE - 100, 100)], vec![], vec![]])]
    #[case::raw_below_metadata(RAW, 2 * PAGE - SHORT_OF_THRESHOLD, [vec![(2 * PAGE, 100)], vec![], vec![]])]
    #[case::raw_below_a_free_page(
        RAW,
        2 * PAGE - SHORT_OF_THRESHOLD,
        [vec![], vec![(2 * PAGE, PAGE)], vec![]]
    )]
    #[case::dead_above_dead(FreeClass::Dead, PAGE, [vec![], vec![], vec![(PAGE - 100, 100)]])]
    fn a_sub_threshold_paged_extent_beside_free_space_across_a_page_boundary_is_dropped(
        #[case] class: FreeClass,
        #[case] at: u64,
        #[case] tracked: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&tracked);
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_IN_A_PAGE),
                Extent::new(
                    RelativeAddress::new(at),
                    ByteLength::new(SHORT_OF_THRESHOLD)
                )
                .unwrap(),
                class
            ),
            Release::Drop
        );
        assert_eq!(paged_sections(&post), tracked);
    }

    #[rstest]
    #[case::metadata_above_a_metadata_page(
        META,
        [vec![(PAGE, PAGE)], vec![], vec![]],
        [vec![(PAGE, 3 * PAGE)], vec![], vec![]]
    )]
    #[case::raw_below_raw_pages(
        RAW,
        [vec![], vec![(4 * PAGE, 2 * PAGE)], vec![]],
        [vec![], vec![(2 * PAGE, 4 * PAGE)], vec![]]
    )]
    #[case::metadata_below_a_raw_page(
        META,
        [vec![], vec![(4 * PAGE, PAGE)], vec![]],
        [vec![(2 * PAGE, 2 * PAGE)], vec![(4 * PAGE, PAGE)], vec![]]
    )]
    fn a_paged_extent_of_pages_below_the_threshold_merges_beside_a_whole_free_page(
        #[case] class: FreeClass,
        #[case] tracked: [Vec<(u64, u64)>; 3],
        #[case] expected: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&tracked);
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_OF_THREE_PAGES),
                Extent::new(RelativeAddress::new(2 * PAGE), ByteLength::new(2 * PAGE)).unwrap(),
                class
            ),
            Release::Merge
        );
        assert_eq!(paged_sections(&post), expected);
    }

    #[rstest]
    #[case::above_part_of_a_page(2 * PAGE, [vec![], vec![(2 * PAGE - 100, 100)], vec![]])]
    #[case::inside_a_page(2 * PAGE + 100, [vec![], vec![(2 * PAGE, 100)], vec![]])]
    fn a_paged_extent_of_pages_below_the_threshold_beside_part_of_a_page_is_dropped(
        #[case] at: u64,
        #[case] tracked: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&tracked);
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_OF_THREE_PAGES),
                Extent::new(RelativeAddress::new(at), ByteLength::new(2 * PAGE)).unwrap(),
                RAW
            ),
            Release::Drop
        );
        assert_eq!(paged_sections(&post), tracked);
    }

    #[test]
    fn a_paged_extent_of_pages_below_the_threshold_merges_beside_an_unclassified_section() {
        let mut post = paged_free_space(&[vec![], vec![], vec![]]);
        post.unclassified
            .free(Extent::new(RelativeAddress::new(4 * PAGE), ByteLength::new(100)).unwrap());
        assert_eq!(
            post.release(
                ByteLength::new(THRESHOLD_OF_THREE_PAGES),
                Extent::new(RelativeAddress::new(2 * PAGE), ByteLength::new(2 * PAGE)).unwrap(),
                RAW
            ),
            Release::Merge
        );
        assert_eq!(
            (paged_sections(&post), post.unclassified.sections()),
            (
                [vec![], vec![(2 * PAGE, 2 * PAGE)], vec![]],
                vec![(4 * PAGE, 100)]
            )
        );
    }

    #[rstest]
    #[case::pages_ending_it(&[(8 * PAGE, 2 * PAGE)], 8 * PAGE, vec![])]
    #[case::pages_ending_it_in_turn(
        &[(6 * PAGE, 2 * PAGE), (8 * PAGE, 2 * PAGE)],
        6 * PAGE,
        vec![]
    )]
    #[case::pages_from_inside_a_page(
        &[(7 * PAGE + 100, 3 * PAGE - 100)],
        8 * PAGE,
        vec![(7 * PAGE + 100, PAGE - 100)]
    )]
    #[case::part_of_a_page_ending_it(&[(10 * PAGE - 100, 100)], 10 * PAGE, vec![])]
    #[case::pages_below_it(&[(6 * PAGE, 2 * PAGE)], 10 * PAGE, vec![])]
    fn releasing_paged_extents_lowers_the_end_of_allocation_by_dropped_pages_that_end_it(
        #[case] extents: &[(u64, u64)],
        #[case] expected: u64,
        #[case] raw: Vec<(u64, u64)>,
    ) {
        let mut post = paged_free_space(&[vec![], vec![], vec![]]);
        assert_eq!(
            post.release_all(
                ByteLength::new(THRESHOLD_OF_THREE_PAGES),
                RelativeAddress::new(10 * PAGE),
                extents.iter().map(|&(addr, len)| (
                    Extent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap(),
                    RAW
                )),
            ),
            RelativeAddress::new(expected)
        );
        assert_eq!(paged_sections(&post), [vec![], raw, vec![]]);
    }

    #[rstest]
    #[case::alone(
        [vec![], vec![(PAGE, PAGE - 100)], vec![]],
        10 * PAGE,
        10 * PAGE,
        [vec![], vec![], vec![]]
    )]
    #[case::beside_a_whole_free_page(
        [vec![], vec![(PAGE, PAGE - 100), (2 * PAGE, PAGE)], vec![]],
        10 * PAGE,
        10 * PAGE,
        [vec![], vec![(PAGE, 2 * PAGE)], vec![]]
    )]
    #[case::beside_part_of_a_page(
        [vec![(PAGE - 100, 100)], vec![(PAGE, PAGE - 100)], vec![]],
        10 * PAGE,
        10 * PAGE,
        [vec![(PAGE - 100, 100)], vec![], vec![]]
    )]
    #[case::ending_the_allocation(
        [vec![], vec![(PAGE, PAGE - 100)], vec![]],
        2 * PAGE,
        PAGE,
        [vec![], vec![], vec![]]
    )]
    fn a_page_a_merge_completes_below_the_threshold_is_offered_as_a_whole_free_page(
        #[case] tracked: [Vec<(u64, u64)>; 3],
        #[case] eoa: u64,
        #[case] released: u64,
        #[case] expected: [Vec<(u64, u64)>; 3],
    ) {
        let mut post = paged_free_space(&tracked);
        assert_eq!(
            (
                post.release_all(
                    ByteLength::new(THRESHOLD_OF_THREE_PAGES),
                    RelativeAddress::new(eoa),
                    [(
                        Extent::new(RelativeAddress::new(2 * PAGE - 100), ByteLength::new(100))
                            .unwrap(),
                        RAW
                    )],
                ),
                paged_sections(&post)
            ),
            (RelativeAddress::new(released), expected)
        );
    }

    #[rstest]
    #[case::reserve_overflow(16 * PAGE, u64::MAX)]
    #[case::rounded_reserve_overflow(16 * PAGE, u64::MAX / TRAILING_RESERVE_TAILS)]
    #[case::release_minimum_overflow(16 * PAGE, u64::MAX / (2 * TRAILING_RESERVE_TAILS))]
    #[case::unrepresentable_boundary(u64::MAX, 1)]
    fn unrepresentable_trailing_reserves_preserve_the_free_sections(
        #[case] end: u64,
        #[case] tail_length: u64,
    ) {
        let start = if end == u64::MAX { end - 1 } else { PAGE };
        let mut post = paged_free_space(&[vec![(start, end - start)], vec![], vec![]]);
        let before = paged_sections(&post);
        assert_eq!(
            post.release_trailing(
                ByteLength::new(1),
                RelativeAddress::new(end),
                ByteLength::new(tail_length),
            ),
            RelativeAddress::new(end)
        );
        assert_eq!(paged_sections(&post), before);
    }

    fn paged_free_space([meta, raw, dead]: &[Vec<(u64, u64)>; 3]) -> PagedPostFree {
        let list = |regions: &[(u64, u64)]| {
            let mut list = FreeList::new();
            for &(addr, len) in regions {
                list.free(Extent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap());
            }
            list
        };
        PagedPostFree {
            page_size: FileSpacePageSize::DEFAULT,
            meta: list(meta),
            raw: list(raw),
            dead: list(dead),
            unclassified: FreeList::new(),
        }
    }

    fn paged_sections(post: &PagedPostFree) -> [Vec<(u64, u64)>; 3] {
        for list in [&post.meta, &post.raw, &post.dead, &post.unclassified] {
            assert_eq!(
                u128::from(list.total_bytes().get()),
                list.extents()
                    .iter()
                    .map(|extent| u128::from(extent.len().get()))
                    .sum::<u128>()
            );
        }
        [&post.meta, &post.raw, &post.dead].map(FreeList::sections)
    }
    #[test]
    fn paged_overlap_query_covers_all_free_lists_and_pending_padding() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let meta_ext = extent(PAGE + 64, 128);
        let raw_ext = extent(2 * PAGE + 64, 128);
        let dead_ext = extent(3 * PAGE + 64, 128);
        let unclassified_ext = extent(4 * PAGE + 64, 128);
        let meta_pad_ext = extent(5 * PAGE + 3072, 1024);
        let raw_pad_ext = extent(6 * PAGE + 3072, 1024);

        paged.meta.free(meta_ext);
        paged.raw.free(raw_ext);
        paged.dead.free(dead_ext);
        paged.unclassified.free(unclassified_ext);
        paged.meta_pad.push(meta_pad_ext);
        paged.raw_pad.push(raw_pad_ext);

        assert_eq!(paged.overlapping_tracked(extent(PAGE, 64)), None);
        assert_eq!(
            paged.overlapping_tracked(extent(PAGE + 100, 16)),
            Some(meta_ext)
        );
        assert_eq!(
            paged.overlapping_tracked(extent(2 * PAGE + 100, 16)),
            Some(raw_ext)
        );
        assert_eq!(
            paged.overlapping_tracked(extent(3 * PAGE + 100, 16)),
            Some(dead_ext)
        );
        assert_eq!(
            paged.overlapping_tracked(extent(4 * PAGE + 100, 16)),
            Some(unclassified_ext)
        );
        assert_eq!(
            paged.overlapping_tracked(extent(5 * PAGE + 3500, 16)),
            Some(meta_pad_ext)
        );
        assert_eq!(
            paged.overlapping_tracked(extent(6 * PAGE + 3500, 16)),
            Some(raw_pad_ext)
        );
    }

    fn extent(start: u64, len: u64) -> Extent {
        Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    }
}

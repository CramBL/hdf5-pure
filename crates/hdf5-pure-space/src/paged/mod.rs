use alloc::collections::BTreeSet;
use alloc::format;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::mem;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;

use super::admission::OrderedReturns;
use super::admission::Release;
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
    needs_full_promotion: bool,
}

/// Stores the complete PAGE state for an append rollback after truncation.
///
/// Includes all free lists, their cached totals, the tail page type, and pending padding.
#[derive(Debug)]
pub struct PagedAppendSnapshot {
    paged: PagedEdit,
}

/// Stores the tail page type and pending padding lengths for rollback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PagedPaddingSnapshot {
    last: Option<PageType>,
    meta_pad_len: usize,
    raw_pad_len: usize,
}

/// Tracks reusable-space state for a paged editing session.
#[derive(Clone, Debug)]
pub(crate) struct PagedEdit {
    post: PagedPostFree,
    last: Option<PageType>,
    meta_pad: Vec<Extent>,
    raw_pad: Vec<Extent>,
    needs_full_promotion: bool,
}

impl PagedEdit {
    pub(crate) fn new(page_size: FileSpacePageSize) -> Self {
        Self {
            post: PagedPostFree::new(page_size),
            last: None,
            meta_pad: Vec::new(),
            raw_pad: Vec::new(),
            needs_full_promotion: false,
        }
    }

    /// Constructs canonical PAGE lists from admitted sections in ascending address order.
    ///
    /// Retains partial-page classifications and promotes complete pages covered by metadata and
    /// raw sections. Runs in linear time in the number of sections.
    ///
    /// # Errors
    ///
    /// Returns [`FreeListError::Unsorted`] if a section starts before the preceding section,
    /// [`FreeListError::Overlap`] if their starts are ordered but their ranges overlap, or
    /// [`FreeListError::Allocation`] if heap allocation fails.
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
                let target = match ty {
                    Some(PageType::Meta) => &mut metadata,
                    Some(PageType::Raw) => &mut raw,
                    None => &mut unclassified,
                };
                core_private::push_vec(target, part).map_err(FreeListError::Allocation)?;
            }
            previous = Some(extent);
        }
        let mut paged = Self {
            post: PagedPostFree {
                page_size,
                meta: FreeList::from_sorted(metadata)?,
                raw: FreeList::from_sorted(raw)?,
                dead: FreeList::new(),
                unclassified: FreeList::from_sorted(unclassified)?,
            },
            last: None,
            meta_pad: Vec::new(),
            raw_pad: Vec::new(),
            needs_full_promotion: true,
        };
        paged.finish_seed().map_err(FreeListError::Allocation)?;
        Ok(paged)
    }

    pub(crate) fn page_size(&self) -> FileSpacePageSize {
        self.post.page_size
    }

    /// Returns a read-only snapshot of PAGE sections.
    pub(crate) fn sections(&self) -> Result<PagedSections, FormatError> {
        self.post.sections()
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
            post:
                PagedPostFree {
                    page_size: _,
                    meta,
                    raw,
                    dead,
                    unclassified,
                },
            last: _,
            meta_pad,
            raw_pad,
            needs_full_promotion: _,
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
        let page_size = self.post.page_size.get();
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
    pub(crate) fn record_transition(
        &mut self,
        ty: PageType,
        transition: PageTransition,
    ) -> Result<(), FormatError> {
        if let PageTransition::Pad { extent, track_as } = transition {
            self.record_padding(extent, track_as)?;
        }
        self.last = Some(ty);
        Ok(())
    }

    /// Returns the padding needed to end the file on a page boundary.
    pub(crate) fn page_padding(
        &self,
        eoa: RelativeAddress,
    ) -> Result<Option<PageTransition>, FormatError> {
        let page_size = self.post.page_size.get();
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
    pub(crate) fn record_page_padding(
        &mut self,
        transition: PageTransition,
    ) -> Result<(), FormatError> {
        if let PageTransition::Pad { extent, track_as } = transition {
            self.record_padding(extent, track_as)?;
        }
        Ok(())
    }

    pub(crate) fn record_eof_placement(
        &mut self,
        page_type: PageType,
        transition: Option<PageTransition>,
        gap: Option<Extent>,
    ) -> Result<(), FormatError> {
        let mut meta_add = 0usize;
        let mut raw_add = 0usize;
        if let Some(PageTransition::Pad { track_as, .. }) = transition {
            match track_as {
                Some(PageType::Meta) => meta_add += 1,
                Some(PageType::Raw) => raw_add += 1,
                None => {}
            }
        }
        if gap.is_some() {
            match page_type {
                PageType::Meta => meta_add += 1,
                PageType::Raw => raw_add += 1,
            }
        }
        core_private::reserve_vec(&mut self.meta_pad, meta_add)?;
        core_private::reserve_vec(&mut self.raw_pad, raw_add)?;
        let meta_cap = self.meta_pad.capacity();
        let raw_cap = self.raw_pad.capacity();
        if let Some(transition) = transition {
            if let PageTransition::Pad { extent, track_as } = transition {
                match track_as {
                    Some(PageType::Meta) => self.meta_pad.push(extent),
                    Some(PageType::Raw) => self.raw_pad.push(extent),
                    None => {}
                }
            }
            self.last = Some(page_type);
        }
        if let Some(gap) = gap {
            match page_type {
                PageType::Meta => self.meta_pad.push(gap),
                PageType::Raw => self.raw_pad.push(gap),
            }
        }
        debug_assert_eq!(self.meta_pad.capacity(), meta_cap);
        debug_assert_eq!(self.raw_pad.capacity(), raw_cap);
        Ok(())
    }

    fn record_padding(
        &mut self,
        extent: Extent,
        track_as: Option<PageType>,
    ) -> Result<(), FormatError> {
        match track_as {
            Some(PageType::Meta) => core_private::push_vec(&mut self.meta_pad, extent),
            Some(PageType::Raw) => core_private::push_vec(&mut self.raw_pad, extent),
            None => Ok(()),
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
        for (part, ty) in Self::persisted_parts(self.post.page_size, kind, extent)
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
            None => self.post.unclassified.free(extent),
        }
        self.needs_full_promotion = true;
    }

    /// Promotes every page that the seeded lists show to be wholly empty.
    pub(crate) fn finish_seed(&mut self) -> Result<(), FormatError> {
        self.post.promote_all_whole_free_pages()?;
        self.needs_full_promotion = false;
        Ok(())
    }

    /// Borrows both reusable page-type lists for indexed reservations.
    pub(crate) fn reservation_batch<'a>(
        &'a mut self,
        reused_allocations: &'a mut u64,
    ) -> ReservationBatch<'a> {
        ReservationBatch::paged(
            &mut self.post.meta,
            &mut self.post.raw,
            self.post.page_size,
            reused_allocations,
        )
    }

    /// Allocates `len` bytes that may be used for `ty`.
    pub(crate) fn allocate(&mut self, len: ByteLength, ty: PageType) -> Option<Extent> {
        let page_size = self.post.page_size;
        let (own, other) = match ty {
            PageType::Meta => (&mut self.post.meta, &mut self.post.raw),
            PageType::Raw => (&mut self.post.raw, &mut self.post.meta),
        };
        if let Some(extent) = own.alloc(len) {
            return Some(extent);
        }
        let span = ByteLength::new(len.get().checked_next_multiple_of(page_size.get())?);
        let claimed = other.alloc_whole_units(span, ByteLength::new(page_size.get()))?;
        let Some(allocation) = Extent::new(claimed.start(), len) else {
            other.free(claimed);
            return None;
        };
        if let Some(remainder) = Extent::between(allocation.end(), claimed.end()) {
            own.free(remainder);
        }
        Some(allocation)
    }

    /// Reserves one complete block under the request's PAGE geometry and effective page type.
    ///
    /// The caller passes a block request. Tries the matching page type before claiming whole
    /// pages from the other type, retaining unused bytes under their resulting page type.
    pub(crate) fn allocate_block(&mut self, request: ReservationRequest) -> Option<Extent> {
        let page_size = self.post.page_size;
        let (own, other) = match request.page_type() {
            PageType::Meta => (&mut self.post.meta, &mut self.post.raw),
            PageType::Raw => (&mut self.post.raw, &mut self.post.meta),
        };
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(page_size, request.size().get()) {
                return self.allocate_block(request.without_sector_constraint());
            }
            if let Some(extent) = own.alloc_block(request, page_size) {
                return Some(extent);
            }
            let (claimed, allocation) =
                other.alloc_whole_unit_for_sector(page_size, request.size(), phase)?;
            if let Some(head) = Extent::between(claimed.start(), allocation.start()) {
                own.free(head);
            }
            if let Some(tail) = Extent::between(allocation.end(), claimed.end()) {
                own.free(tail);
            }
            return Some(allocation);
        }
        if let Some(extent) = own.alloc_block(request, page_size) {
            return Some(extent);
        }
        let span = request
            .size()
            .get()
            .checked_next_multiple_of(page_size.get())
            .map(ByteLength::new)?;
        let claimed = other.alloc_whole_units(span, ByteLength::new(page_size.get()))?;
        #[expect(
            clippy::expect_used,
            reason = "whole-page claims start at a page boundary and contain the complete request"
        )]
        let allocation = request
            .place_after(claimed.start(), Some(page_size))
            .expect("the block fits in the claimed pages")
            .extent();
        if let Some(remainder) = Extent::between(allocation.end(), claimed.end()) {
            own.free(remainder);
        }
        Some(allocation)
    }

    /// Returns the extent for `request` without mutating the free lists.
    pub(crate) fn peek_request(&self, request: ReservationRequest) -> Option<Extent> {
        let page_size = self.post.page_size;
        let (own, other) = match request.page_type() {
            PageType::Meta => (&self.post.meta, &self.post.raw),
            PageType::Raw => (&self.post.raw, &self.post.meta),
        };
        if !request.is_block() {
            let len = request.size().length();
            if let Some(extent) = own.find_alloc(len) {
                return Some(extent);
            }
            let span = ByteLength::new(len.get().checked_next_multiple_of(page_size.get())?);
            let claimed = other.find_whole_units(span, ByteLength::new(page_size.get()))?;
            return Extent::new(claimed.start(), len);
        }
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(page_size, request.size().get()) {
                return self.peek_request(request.without_sector_constraint());
            }
            if let Some(extent) = own.find_block(request, page_size) {
                return Some(extent);
            }
            return other
                .find_whole_unit_for_sector(page_size, request.size(), phase)
                .map(|(_, allocation)| allocation);
        }
        if let Some(extent) = own.find_block(request, page_size) {
            return Some(extent);
        }
        let span = request
            .size()
            .get()
            .checked_next_multiple_of(page_size.get())
            .map(ByteLength::new)?;
        let claimed = other.find_whole_units(span, ByteLength::new(page_size.get()))?;
        let placement = request.place_after(claimed.start(), Some(page_size)).ok()?;
        Some(placement.extent())
    }

    /// Returns the longest run that [`Self::allocate`] can serve for `ty`.
    pub(crate) fn largest(&self, ty: PageType) -> ByteLength {
        let (own, other) = match ty {
            PageType::Meta => (&self.post.meta, &self.post.raw),
            PageType::Raw => (&self.post.raw, &self.post.meta),
        };
        own.largest()
            .max(other.largest_whole_units(ByteLength::new(self.post.page_size.get())))
    }

    /// Returns an allocation to the free space of `ty`.
    pub(crate) fn return_allocation(&mut self, extent: Extent, ty: PageType) {
        self.post.track(extent, ty.into());
        if !self.needs_full_promotion && self.post.extent_has_promotable_page(extent) {
            self.needs_full_promotion = true;
        }
    }

    /// Borrows classified and unclassified admitted extents and their cached byte totals.
    pub(crate) fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        self.post.admitted_snapshot()
    }

    /// Borrows exact dead, unclassified, and pending padding extents without global sorting.
    pub(crate) fn retained_extents(&self) -> impl Iterator<Item = RetainedExtent> + '_ {
        self.post
            .dead
            .extents()
            .iter()
            .copied()
            .map(|extent| RetainedExtent::new(extent, RetainedKind::Dead))
            .chain(
                self.post
                    .unclassified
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
        list::trailing_run_start(
            [
                &self.post.meta,
                &self.post.raw,
                &self.post.dead,
                &self.post.unclassified,
            ],
            eoa,
        )
    }

    /// Returns the allocation state that a failed commit may restore.
    pub(crate) fn allocation_snapshot(&self) -> Result<PagedAllocationSnapshot, FormatError> {
        Ok(PagedAllocationSnapshot {
            meta: self.post.meta.try_clone()?,
            raw: self.post.raw.try_clone()?,
            needs_full_promotion: self.needs_full_promotion,
        })
    }

    /// Restores reusable allocations after a commit fails before publication.
    pub(crate) fn restore_allocation(&mut self, snapshot: PagedAllocationSnapshot) {
        self.post.meta = snapshot.meta;
        self.post.raw = snapshot.raw;
        self.needs_full_promotion |= snapshot.needs_full_promotion;
    }

    /// Copies all PAGE state, including the tail page type and pending padding.
    pub(crate) fn append_snapshot(&self) -> Result<PagedAppendSnapshot, FormatError> {
        Ok(PagedAppendSnapshot {
            paged: self.try_clone()?,
        })
    }

    /// Restores all PAGE state after truncation to the pre-append length.
    pub(crate) fn restore_append(&mut self, snapshot: PagedAppendSnapshot) {
        *self = snapshot.paged;
    }

    /// Returns the tail page type and pending padding lengths for rollback.
    pub(crate) fn padding_snapshot(&self) -> PagedPaddingSnapshot {
        PagedPaddingSnapshot {
            last: self.last,
            meta_pad_len: self.meta_pad.len(),
            raw_pad_len: self.raw_pad.len(),
        }
    }

    /// Restores the tail page type and truncates pending padding from `snapshot`.
    pub(crate) fn restore_padding(&mut self, snapshot: PagedPaddingSnapshot) {
        debug_assert!(self.meta_pad.len() >= snapshot.meta_pad_len);
        debug_assert!(self.raw_pad.len() >= snapshot.raw_pad_len);
        self.meta_pad.truncate(snapshot.meta_pad_len);
        self.raw_pad.truncate(snapshot.raw_pad_len);
        self.last = snapshot.last;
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
        self.post
            .meta
            .extents()
            .iter()
            .chain(self.post.raw.extents())
            .chain(self.post.dead.extents())
            .chain(&self.meta_pad)
            .chain(&self.raw_pad)
            .copied()
            .chain(extents)
            .map(|extent| PageParts::new(extent, self.post.page_size).count())
            .chain(self.post.unclassified.extents().iter().map(|_| 1))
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
    /// reserve exceeds [`u64::MAX`], or [`FormatError::AllocationFailed`] if heap allocation
    /// fails.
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
            .checked_next_multiple_of(self.post.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.post.page_size.get(),
            })?;
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(self.post.page_size.get()))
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
    /// fund it. Leaves the session unchanged. The caller checks the selected range without
    /// mutating the live state before writing and adopts the proposed state after successful
    /// publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the next page boundary or trailing-reserve
    /// calculation exceeds [`u64::MAX`], or [`FormatError::AllocationFailed`] if heap allocation
    /// fails.
    pub(crate) fn plan_reusable_tail(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
        request: ReservationRequest,
    ) -> Result<Option<PagedTail>, FormatError> {
        eoa.get()
            .checked_next_multiple_of(self.post.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.post.page_size.get(),
            })?;
        let capacity = request.size().length();
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(self.post.page_size.get()))
            .ok_or(FormatError::OffsetOverflow {
                offset: capacity.get(),
                length: TRAILING_RESERVE_TAILS * 2,
            })?;
        if self.peek_request(request).is_none() {
            return Ok(None);
        }
        let mut available = self.clone_for_post_free(freed, old_blocks)?;
        let allocation = if request.is_block() {
            available.allocate_block(request)
        } else {
            available.allocate(capacity, request.page_type())
        };
        let Some(allocation) = allocation else {
            return Ok(None);
        };
        let (mut post, released_eoa) = available.into_post_free(
            threshold,
            eoa,
            freed.iter().copied(),
            old_blocks.iter().copied(),
        )?;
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
    /// Returns [`FormatError::OffsetOverflow`] if the next page boundary exceeds [`u64::MAX`], or
    /// [`FormatError::AllocationFailed`] if heap allocation fails.
    pub(crate) fn plan_append(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> Result<PagedAppend, FormatError> {
        eoa.get()
            .checked_next_multiple_of(self.post.page_size.get())
            .ok_or(FormatError::OffsetOverflow {
                offset: eoa.get(),
                length: self.post.page_size.get(),
            })?;
        let (mut post, released_eoa) = self
            .clone_for_post_free(freed, old_blocks)?
            .into_post_free(
                threshold,
                eoa,
                freed.iter().copied(),
                old_blocks.iter().copied(),
            )?;
        if let Some(restored) = Extent::between(released_eoa, eoa) {
            post.try_track(restored, PageType::Raw.into())?;
        }
        Ok(PagedAppend { eoa, post })
    }

    /// Returns `true` when any reusable tail is guaranteed to retain at least one admitted
    /// section.
    pub(crate) fn retains_admitted_sections_after_reusable_tail(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> bool {
        let mut total_free_bytes = u128::from(self.post.meta.total_bytes().get())
            + u128::from(self.post.raw.total_bytes().get())
            + u128::from(self.post.dead.total_bytes().get())
            + u128::from(self.post.unclassified.total_bytes().get());
        for &extent in self.meta_pad.iter().chain(&self.raw_pad) {
            total_free_bytes += u128::from(extent.len().get());
        }
        for &(extent, _) in freed {
            total_free_bytes += u128::from(extent.len().get());
        }
        for &extent in old_blocks {
            total_free_bytes += u128::from(extent.len().get());
        }

        if let Some(&first_unclassified) = self.post.unclassified.extents().first()
            && eoa
                .checked_distance_from(first_unclassified.start())
                .is_some_and(|distance| u128::from(distance) > total_free_bytes)
        {
            return true;
        }

        let mut first: Option<(Extent, bool)> = None;
        let mut second: Option<(Extent, bool)> = None;
        for (extents, is_unclassified) in [
            (self.post.meta.extents(), false),
            (self.post.raw.extents(), false),
            (self.post.unclassified.extents(), true),
        ] {
            for &extent in extents.iter().take(2) {
                let candidate = (extent, is_unclassified);
                if first.is_none_or(|(current, _)| extent.start() < current.start()) {
                    second = first;
                    first = Some(candidate);
                } else if second.is_none_or(|(current, _)| extent.start() < current.start()) {
                    second = Some(candidate);
                }
            }
        }

        let Some((first_extent, first_unclassified)) = first else {
            return false;
        };
        let first_below_tail = eoa
            .checked_distance_from(first_extent.start())
            .is_some_and(|distance| u128::from(distance) > total_free_bytes);
        if !first_below_tail {
            return false;
        }
        if first_unclassified {
            return true;
        }
        let Some((second_extent, second_unclassified)) = second else {
            return false;
        };
        if first_extent.end() > second_extent.start() {
            return false;
        }
        let remaining_free_bytes =
            total_free_bytes.saturating_sub(u128::from(first_extent.len().get()));
        let second_below_tail = eoa
            .checked_distance_from(second_extent.start())
            .is_some_and(|distance| u128::from(distance) > remaining_free_bytes);
        if !second_below_tail {
            return false;
        }
        if second_unclassified {
            return true;
        }
        let page_size = self.post.page_size.get();
        if threshold <= ByteLength::new(page_size) {
            return true;
        }
        let first_page = first_extent.start().get() / page_size;
        let second_page = second_extent.start().get() / page_size;
        !freed
            .iter()
            .map(|&(extent, _)| extent)
            .chain(old_blocks.iter().copied())
            .filter(|extent| extent.len() < ByteLength::new(page_size))
            .any(|extent| {
                let start_page = extent.start().get() / page_size;
                let end_page = (extent.end().get() - 1) / page_size;
                start_page == first_page
                    || end_page == first_page
                    || start_page == second_page
                    || end_page == second_page
            })
    }

    pub(crate) fn record_freed(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extent: Extent,
        class: FreeClass,
    ) -> Result<(), FormatError> {
        self.record_freed_slice(threshold, eoa, &[(extent, class)])
    }

    pub(crate) fn record_freed_batch(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> Result<(), FormatError> {
        let mut iter = extents.into_iter();
        let Some(first) = iter.next() else {
            return self.record_freed_slice(threshold, eoa, &[]);
        };
        let Some(second) = iter.next() else {
            return self.record_freed_slice(threshold, eoa, &[first]);
        };
        let mut batch =
            core_private::vec_with_exact_capacity(iter.size_hint().0.saturating_add(2))?;
        batch.push(first);
        batch.push(second);
        for item in iter {
            core_private::push_vec(&mut batch, item)?;
        }
        self.record_freed_slice(threshold, eoa, &batch)
    }

    fn record_freed_slice(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        batch: &[(Extent, FreeClass)],
    ) -> Result<(), FormatError> {
        let page_size = ByteLength::new(self.post.page_size.get());
        if !self.needs_full_promotion
            && threshold <= page_size
            && batch.len() <= admission::SMALL_ADMISSION_BATCH_LIMIT
            && self.meta_pad.len() <= SMALL_DELTA_LIMIT
            && self.raw_pad.len() <= SMALL_DELTA_LIMIT
        {
            let reserve = self.plan_small_batch_reserve(threshold, batch);
            if reserve.spans <= SMALL_DELTA_LIMIT {
                return self.record_small_freed_batch_in_place(threshold, batch, reserve);
            }
        }
        let mut next = self.try_clone()?;
        let released_eoa = next.apply_post_free(threshold, eoa, batch.iter().copied(), [])?;
        if let Some(restored) =
            Extent::between(released_eoa, eoa).and_then(|extent| extent.aligned_interior(page_size))
        {
            next.post.try_track(restored, PageType::Raw.into())?;
        }
        *self = next;
        Ok(())
    }

    fn record_small_freed_batch_in_place(
        &mut self,
        threshold: ByteLength,
        batch: &[(Extent, FreeClass)],
        reserve: SmallBatchReserve,
    ) -> Result<(), FormatError> {
        let ordered_batch = if batch.len() >= 2 {
            Some(OrderedReturns::from_disjoint(
                core_private::copy_slice(batch)?,
                "returned allocations do not overlap",
            ))
        } else {
            None
        };
        let may_promote = reserve.spans != 0;
        let candidate_bound = self.meta_pad.len() + self.raw_pad.len() + batch.len();

        let mut candidates = if may_promote {
            core_private::vec_with_exact_capacity(candidate_bound)?
        } else {
            Vec::new()
        };
        let candidates_cap = candidates.capacity();
        let mut spans = if may_promote {
            core_private::vec_with_exact_capacity(reserve.spans)?
        } else {
            Vec::new()
        };
        let mut pending = if ordered_batch.is_some() {
            core_private::vec_with_exact_capacity(reserve.pending)?
        } else {
            Vec::new()
        };
        self.post.meta.reserve_for_frees(reserve.meta)?;
        self.post.raw.reserve_for_frees(reserve.raw)?;
        self.post.dead.reserve_for_frees(reserve.dead)?;

        for extent in self.meta_pad.drain(..) {
            debug_assert!(
                !self.post.meta.overlaps(extent),
                "allocation padding is disjoint from tracked free space"
            );
            self.post.meta.free(extent);
            if may_promote {
                candidates.push(extent);
            }
        }
        for extent in self.raw_pad.drain(..) {
            debug_assert!(
                !self.post.raw.overlaps(extent),
                "allocation padding is disjoint from tracked free space"
            );
            self.post.raw.free(extent);
            if may_promote {
                candidates.push(extent);
            }
        }
        if let Some(ordered) = ordered_batch {
            for &(extent, class) in ordered.as_slice() {
                if extent.len() >= threshold {
                    self.post.track_disjoint(extent, class);
                    if may_promote {
                        candidates.push(extent);
                    }
                } else {
                    pending.push((extent, class));
                }
            }
            loop {
                let offered = pending.len();
                pending.retain(|&(extent, class)| {
                    if !self.post.merges(extent) {
                        return true;
                    }
                    self.post.track_disjoint(extent, class);
                    if may_promote {
                        candidates.push(extent);
                    }
                    false
                });
                if pending.len() == offered {
                    break;
                }
            }
        } else if let &[first] = batch
            && self.post.release(threshold, first.0, first.1) != Release::Drop
            && may_promote
        {
            candidates.push(first.0);
        }
        debug_assert_eq!(candidates.capacity(), candidates_cap);
        if !candidates.is_empty() {
            self.post
                .promote_whole_free_pages_with_spans(&candidates, &mut spans)?;
        }
        Ok(())
    }

    fn plan_small_batch_reserve(
        &self,
        threshold: ByteLength,
        batch: &[(Extent, FreeClass)],
    ) -> SmallBatchReserve {
        let page_size = self.post.page_size.get();
        let (pending, meta_new, raw_new, dead_new) =
            self.post.small_batch_reserve_counts(threshold, batch);
        let mut total_added = 0u64;
        for &extent in self.meta_pad.iter().chain(&self.raw_pad) {
            total_added = total_added.saturating_add(extent.len().get());
        }
        for &(extent, _) in batch {
            total_added = total_added.saturating_add(extent.len().get());
        }
        let mut spans = 0usize;
        let mut promotable_raw_new = 0usize;
        for extent in self
            .meta_pad
            .iter()
            .chain(&self.raw_pad)
            .copied()
            .chain(batch.iter().map(|&(extent, _)| extent))
        {
            if let Some(interior) = PageParts::new(extent, self.post.page_size).interior() {
                spans += 1;
                if !self.post.raw.overlaps(interior) && !self.post.raw.adjoins(interior) {
                    promotable_raw_new += 1;
                }
            }
            for page in self.post.boundary_pages(extent).into_iter().flatten() {
                let covered = self.post.meta.covered_len(page).get()
                    + self.post.raw.covered_len(page).get()
                    + self.post.dead.covered_len(page).get();
                if covered.saturating_add(total_added) >= page_size {
                    spans += 1;
                    if !self.post.raw.overlaps(page) && !self.post.raw.adjoins(page) {
                        promotable_raw_new += 1;
                    }
                }
            }
        }
        let meta_base = self.meta_pad.len() + meta_new;
        let meta = if spans != 0 && (!self.post.meta.is_empty() || meta_base != 0) {
            meta_base + spans
        } else {
            meta_base
        };
        let dead = if spans != 0 && (!self.post.dead.is_empty() || dead_new != 0) {
            dead_new + spans
        } else {
            dead_new
        };
        let raw = self.raw_pad.len() + raw_new + promotable_raw_new;
        SmallBatchReserve {
            spans,
            pending,
            meta,
            raw,
            dead,
        }
    }

    pub(crate) fn into_post_free(
        mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: impl IntoIterator<Item = (Extent, FreeClass)>,
        old_blocks: impl IntoIterator<Item = Extent>,
    ) -> Result<(PagedPostFree, RelativeAddress), FormatError> {
        let released_eoa = self.apply_post_free(threshold, eoa, freed, old_blocks)?;
        Ok((self.post, released_eoa))
    }

    /// Builds the PAGE free-space state that a commit would publish.
    ///
    /// # Panics
    ///
    /// Panics on invalid caller geometry as described by [`Self::drain_padding`] and
    /// [`PagedPostFree::release_batch`].
    pub(crate) fn post_free(
        &self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: impl IntoIterator<Item = (Extent, FreeClass)>,
        old_blocks: impl IntoIterator<Item = Extent>,
    ) -> Result<(PagedPostFree, RelativeAddress), FormatError> {
        self.try_clone()?
            .into_post_free(threshold, eoa, freed, old_blocks)
    }

    /// Adopts a published post-free state and records an appended metadata tail.
    pub(crate) fn adopt_post_free(
        &mut self,
        post: PagedPostFree,
        appended_metadata: bool,
        appended_tail: Option<Extent>,
    ) {
        self.post = post;
        self.meta_pad.clear();
        self.raw_pad.clear();
        if appended_metadata {
            self.last = Some(PageType::Meta);
        }
        self.needs_full_promotion = false;
        if let Some(tail) = appended_tail {
            self.post.meta.free(tail);
            if self.post.extent_has_promotable_page(tail) {
                self.needs_full_promotion = true;
            }
        }
    }

    fn apply_post_free(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        freed: impl IntoIterator<Item = (Extent, FreeClass)>,
        old_blocks: impl IntoIterator<Item = Extent>,
    ) -> Result<RelativeAddress, FormatError> {
        let collect_candidates = !self.needs_full_promotion;
        let mut candidates = Vec::new();
        Self::drain_padding(
            &mut self.post.meta,
            &mut self.meta_pad,
            &mut candidates,
            collect_candidates,
        )?;
        Self::drain_padding(
            &mut self.post.raw,
            &mut self.raw_pad,
            &mut candidates,
            collect_candidates,
        )?;
        let old_blocks = old_blocks
            .into_iter()
            .map(|extent| (extent, FreeClass::Page(PageType::Meta)));
        let (released_eoa, single_candidate) = self.post.release_all_with_candidates(
            threshold,
            eoa,
            freed.into_iter().chain(old_blocks),
            collect_candidates.then_some(&mut candidates),
        )?;
        if self.needs_full_promotion {
            self.post.promote_all_whole_free_pages()?;
            self.needs_full_promotion = false;
        } else if candidates.is_empty() {
            if let Some(candidate) = single_candidate {
                self.post.promote_whole_free_pages_for(&[candidate])?;
            }
        } else {
            if let Some(candidate) = single_candidate {
                core_private::push_vec(&mut candidates, candidate)?;
            }
            self.post.promote_whole_free_pages_for(&candidates)?;
        }
        Ok(released_eoa)
    }

    /// Drains `padding` into `list` and appends moved extents to `candidates` when
    /// `collect_candidates` is `true`, panicking if multiple entries overlap each other and
    /// returning an error if they overlap `list` or heap allocation fails.
    fn drain_padding(
        list: &mut FreeList,
        padding: &mut Vec<Extent>,
        candidates: &mut Vec<Extent>,
        collect_candidates: bool,
    ) -> Result<(), FormatError> {
        if padding.is_empty() {
            return Ok(());
        }
        if padding.len() == 1 {
            let extent = padding[0];
            if collect_candidates {
                core_private::reserve_vec(candidates, 1)?;
            }
            list.try_free(extent)?;
            padding.pop();
            if collect_candidates {
                candidates.push(extent);
            }
            return Ok(());
        }
        let mut drained = core_private::vec_with_exact_capacity(padding.len())?;
        for &extent in padding.iter() {
            drained.push((extent, ()));
        }
        let ordered = OrderedReturns::from_disjoint(drained, "allocation padding is disjoint");
        if ordered.len() <= SMALL_DELTA_LIMIT {
            if collect_candidates {
                core_private::reserve_vec(candidates, ordered.len())?;
            }
            list.reserve_for_frees(ordered.len())?;
            for &(extent, ()) in ordered.as_slice() {
                if list.overlaps(extent) {
                    return Err(FormatError::Internal(
                        "allocation padding is disjoint from tracked free space".into(),
                    ));
                }
            }
            padding.clear();
            for (extent, ()) in ordered {
                list.free(extent);
                if collect_candidates {
                    candidates.push(extent);
                }
            }
            return Ok(());
        }
        let mut extents = core_private::vec_with_exact_capacity(ordered.len())?;
        for (extent, ()) in ordered {
            extents.push(extent);
        }
        if collect_candidates {
            core_private::reserve_vec(candidates, extents.len())?;
        }
        let padding_list = FreeList::from_sorted(extents.iter().copied())
            .map_err(|error| error.into_format_error("ordered padding is sorted and disjoint"))?;
        let merged = FreeList::from_lists([&*list, &padding_list]).map_err(|error| {
            error.into_format_error("allocation padding is disjoint from tracked free space")
        })?;
        padding.clear();
        if collect_candidates {
            candidates.extend_from_slice(&extents);
        }
        *list = merged;
        Ok(())
    }

    fn track(&mut self, extent: Extent, class: FreeClass) {
        self.post.track(extent, class);
        self.needs_full_promotion = true;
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

    fn try_clone(&self) -> Result<Self, FormatError> {
        Ok(Self {
            post: self.post.try_clone()?,
            last: self.last,
            meta_pad: core_private::copy_slice(&self.meta_pad)?,
            raw_pad: core_private::copy_slice(&self.raw_pad)?,
            needs_full_promotion: self.needs_full_promotion,
        })
    }

    fn clone_for_post_free(
        &self,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> Result<Self, FormatError> {
        let mut meta_freed = 0usize;
        let mut dead_freed = 0usize;
        for &(_, class) in freed {
            match class {
                FreeClass::Page(PageType::Meta) => meta_freed += 1,
                FreeClass::Dead => dead_freed += 1,
                FreeClass::Page(PageType::Raw) => {}
            }
        }
        let old_runs = if old_blocks.is_empty() {
            0
        } else {
            1 + old_blocks
                .windows(2)
                .filter(|pair| pair[0].end() != pair[1].start())
                .count()
        };
        let meta_spare = self
            .meta_pad
            .len()
            .saturating_add(meta_freed)
            .saturating_add(old_runs);
        let raw_spare = self
            .raw_pad
            .len()
            .saturating_add(freed.len())
            .saturating_add(old_runs)
            .saturating_add(1);
        Ok(Self {
            post: PagedPostFree {
                page_size: self.post.page_size,
                meta: self.post.meta.clone_with_spare(meta_spare)?,
                raw: self.post.raw.clone_with_spare(raw_spare)?,
                dead: self.post.dead.clone_with_spare(dead_freed)?,
                unclassified: self.post.unclassified.try_clone()?,
            },
            last: self.last,
            meta_pad: core_private::copy_slice(&self.meta_pad)?,
            raw_pad: core_private::copy_slice(&self.raw_pad)?,
            needs_full_promotion: self.needs_full_promotion,
        })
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
    /// Coalesces adjacent ranges and promotes complete free pages to raw space, returning the
    /// updated tail and `true` when it promotes at least one page. The session remains unchanged
    /// until the caller adopts the proposed state after publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if ranges are unordered, overlap, extend outside the
    /// reservation, or overlap the proposed free-space state, or [`FormatError::AllocationFailed`]
    /// if heap allocation fails.
    pub fn with_metadata_padding(
        mut self,
        padding: &[Extent],
    ) -> Result<(Self, bool), FormatError> {
        if padding.is_empty() {
            return Ok((self, false));
        }
        for pair in padding.windows(2) {
            let previous = pair[0];
            let next = pair[1];
            if next.start() < previous.start() {
                return Err(FormatError::Internal(format!(
                    "invalid PAGE allocation padding: {}",
                    FreeListError::Unsorted { previous, next }
                )));
            }
            if next.start() < previous.end() {
                return Err(FormatError::Internal(format!(
                    "invalid PAGE allocation padding: {}",
                    FreeListError::Overlap { previous, next }
                )));
            }
        }
        let PagedPostFree {
            page_size: _,
            meta,
            raw,
            dead,
            unclassified,
        } = &self.post;
        for &extent in padding {
            if !self.allocation.range().contains(extent.range()) {
                return Err(FormatError::Internal(
                    "PAGE allocation padding is outside its reservation".into(),
                ));
            }
            for list in [meta, raw, dead, unclassified] {
                if list.overlaps(extent) {
                    return Err(FormatError::Internal(
                        "PAGE allocation padding overlaps free space".into(),
                    ));
                }
            }
        }
        let promoted = if padding.len() <= SMALL_DELTA_LIMIT {
            for &extent in padding {
                self.post.meta.try_free(extent)?;
            }
            self.post.promote_whole_free_pages_for(padding)?
        } else {
            let padding_list = FreeList::from_sorted(padding.iter().copied())
                .map_err(|error| error.into_format_error("invalid PAGE allocation padding"))?;
            self.post.meta = FreeList::from_lists([&self.post.meta, &padding_list])
                .map_err(|error| error.into_format_error("invalid PAGE allocation padding"))?;
            self.post
                .promote_whole_free_pages_for(padding_list.extents())?
        };
        Ok((self, promoted))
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

    /// Computes the allocation, page-aligned EOA, and metadata-page tail without consuming `self`.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn preview_reserve(&self, capacity: ByteLength) -> Result<PagedAppendPreview, FormatError> {
        let page_size = self.post.page_size.get();
        capacity
            .get()
            .checked_mul(TRAILING_RESERVE_TAILS * 2)
            .and_then(|reserve| reserve.checked_next_multiple_of(page_size))
            .ok_or(FormatError::OffsetOverflow {
                offset: capacity.get(),
                length: TRAILING_RESERVE_TAILS * 2,
            })?;
        let request = ReservationRequest::new(
            capacity.nonzero().ok_or(FormatError::OffsetOverflow {
                offset: self.eoa.get(),
                length: capacity.get(),
            })?,
            AllocationClass::Metadata,
        );
        let allocation = request.place_after(self.eoa, None)?.extent();
        let end = allocation.end();
        let final_eoa = end
            .get()
            .checked_next_multiple_of(page_size)
            .map(RelativeAddress::new)
            .ok_or(FormatError::OffsetOverflow {
                offset: end.get(),
                length: page_size,
            })?;
        let trailing_metadata = Extent::between(end, final_eoa);
        Ok(PagedAppendPreview {
            allocation,
            final_eoa,
            trailing_metadata,
            request,
        })
    }

    /// Plans `capacity` bytes at the input EOA and returns the remaining metadata-page tail.
    ///
    /// The caller passes a nonzero capacity. The final EOA is page-aligned, and all addresses
    /// remain stored, base-relative addresses. The reservation excludes the input free sections.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if capacity is zero or address, trailing-reserve,
    /// or page-alignment calculations overflow, or [`FormatError::AllocationFailed`] if reserving
    /// free-list capacity fails.
    pub fn reserve(self, capacity: ByteLength) -> Result<PagedTail, FormatError> {
        let PagedAppendPreview {
            allocation,
            final_eoa,
            trailing_metadata,
            request,
        } = self.preview_reserve(capacity)?;
        let Self { eoa: _, mut post } = self;
        if let Some(tail) = trailing_metadata {
            post.try_track(tail, PageType::Meta.into())?;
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

/// Describes the reservation layout computed by [`PagedAppend::preview_reserve`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PagedAppendPreview {
    allocation: Extent,
    final_eoa: RelativeAddress,
    trailing_metadata: Option<Extent>,
    request: ReservationRequest,
}

impl PagedAppendPreview {
    pub fn allocation(&self) -> Extent {
        self.allocation
    }

    pub fn final_eoa(&self) -> RelativeAddress {
        self.final_eoa
    }

    /// Returns the unused metadata-page remainder after the allocation, if any.
    pub fn trailing_metadata(&self) -> Option<Extent> {
        self.trailing_metadata
    }
}

/// Holds the free-space state a paged commit is preparing to publish.
#[derive(Clone, Debug)]
pub struct PagedPostFree {
    page_size: FileSpacePageSize,
    meta: FreeList,
    raw: FreeList,
    dead: FreeList,
    unclassified: FreeList,
}

impl PagedPostFree {
    fn new(page_size: FileSpacePageSize) -> Self {
        Self {
            page_size,
            meta: FreeList::new(),
            raw: FreeList::new(),
            dead: FreeList::new(),
            unclassified: FreeList::new(),
        }
    }

    /// Borrows admitted extents and cached totals from the proposed post-publication state.
    pub fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        AdmittedFreeSnapshot::paged(self.page_size, &self.meta, &self.raw, &self.unclassified)
    }

    /// Returns read-only sections for persistence planning.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn sections(&self) -> Result<PagedSections, FormatError> {
        Ok(PagedSections {
            metadata: core_private::copy_slice(self.meta.extents())?,
            raw: core_private::copy_slice(self.raw.extents())?,
            unclassified: core_private::copy_slice(self.unclassified.extents())?,
        })
    }

    pub(super) fn try_clone(&self) -> Result<Self, FormatError> {
        Ok(Self {
            page_size: self.page_size,
            meta: self.meta.try_clone()?,
            raw: self.raw.try_clone()?,
            dead: self.dead.try_clone()?,
            unclassified: self.unclassified.try_clone()?,
        })
    }

    pub(super) fn try_track(
        &mut self,
        extent: Extent,
        class: FreeClass,
    ) -> Result<(), FormatError> {
        match class {
            FreeClass::Dead => self.dead.try_free(extent),
            FreeClass::Page(PageType::Meta) => self.meta.try_free(extent),
            FreeClass::Page(PageType::Raw) => self.raw.try_free(extent),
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
        let Some(released) = Extent::between(published_eoa, eoa) else {
            return eoa;
        };
        self.meta.take_range(released);
        self.raw.take_range(released);
        self.dead.take_range(released);
        self.unclassified.take_range(released);
        published_eoa
    }

    #[cfg(test)]
    fn release_all(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> Result<RelativeAddress, FormatError> {
        Ok(self
            .release_all_with_candidates(threshold, eoa, extents, None)?
            .0)
    }

    fn release_all_with_candidates(
        &mut self,
        threshold: ByteLength,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
        mut candidates: Option<&mut Vec<Extent>>,
    ) -> Result<(RelativeAddress, Option<Extent>), FormatError> {
        let mut iter = extents.into_iter();
        let Some(first) = iter.next() else {
            return Ok((self.align_eoa(eoa), None));
        };
        let Some(second) = iter.next() else {
            if first.0.len() < threshold && !self.merges(first.0) {
                return self.try_give_back_single(eoa, first.0, first.1);
            }
            self.try_track(first.0, first.1)?;
            let mut single_candidate = candidates.is_some().then_some(first.0);
            let mut released_eoa = self.align_eoa(eoa);
            if threshold > ByteLength::new(self.page_size.get())
                && first.0.len() < ByteLength::new(self.page_size.get())
            {
                let completed = self.pages_completed_by_merges(&[first], &[]);
                if !completed.is_empty() {
                    let dropped = self.release_pages(threshold, completed)?;
                    let (aligned, prefix) = self.try_give_back(eoa, dropped)?;
                    released_eoa = aligned;
                    if let Some(prefix) = prefix
                        && let Some(candidates) = candidates.as_deref_mut()
                    {
                        if let Some(previous) = single_candidate.take() {
                            core_private::push_vec(candidates, previous)?;
                        }
                        core_private::push_vec(candidates, prefix)?;
                    }
                }
            }
            return Ok((released_eoa, single_candidate));
        };
        let mut batch =
            core_private::vec_with_exact_capacity(iter.size_hint().0.saturating_add(2))?;
        batch.push(first);
        batch.push(second);
        for item in iter {
            core_private::push_vec(&mut batch, item)?;
        }
        let mut dropped = self.release_batch(threshold, batch.iter().copied())?;
        if let Some(candidates) = candidates.as_deref_mut() {
            if dropped.is_empty() {
                core_private::reserve_vec(candidates, batch.len())?;
                candidates.extend(batch.iter().map(|&(extent, _)| extent));
            } else {
                for &(extent, _) in &batch {
                    let was_dropped = dropped
                        .binary_search_by_key(&extent.start(), |&(entry, _)| entry.start())
                        .is_ok_and(|index| dropped[index].0 == extent);
                    if !was_dropped {
                        core_private::push_vec(candidates, extent)?;
                    }
                }
            }
        }
        if threshold > ByteLength::new(self.page_size.get()) {
            let completed = self.pages_completed_by_merges(&batch, &dropped);
            let page_dropped = self.release_pages(threshold, completed)?;
            core_private::extend_vec_from_slice(&mut dropped, &page_dropped)?;
        }
        let (released_eoa, prefix) = self.try_give_back(eoa, dropped)?;
        if let (Some(candidates), Some(prefix)) = (candidates, prefix) {
            core_private::push_vec(candidates, prefix)?;
        }
        Ok((released_eoa, None))
    }

    fn pages_completed_by_merges(
        &self,
        extents: &[(Extent, FreeClass)],
        dropped: &[(Extent, FreeClass)],
    ) -> BTreeSet<Extent> {
        let page_size = self.page_size.get();
        let dropped_sorted = dropped
            .windows(2)
            .all(|pair| pair[0].0.start() < pair[1].0.start());
        let dropped_set = (!dropped_sorted && dropped.len() > SMALL_DELTA_LIMIT).then(|| {
            dropped
                .iter()
                .map(|&(extent, _)| extent)
                .collect::<BTreeSet<_>>()
        });
        let is_dropped = |extent: Extent| {
            if dropped.is_empty() {
                false
            } else if dropped_sorted {
                dropped
                    .binary_search_by_key(&extent.start(), |&(entry, _)| entry.start())
                    .is_ok_and(|index| dropped[index].0 == extent)
            } else if let Some(set) = &dropped_set {
                set.contains(&extent)
            } else {
                dropped.iter().any(|&(entry, _)| entry == extent)
            }
        };
        let mut completed = BTreeSet::new();
        for &(extent, _) in extents {
            if extent.len() >= ByteLength::new(page_size) || is_dropped(extent) {
                continue;
            }
            for page in self.boundary_pages(extent).into_iter().flatten() {
                if !completed.contains(&page) && self.is_page_wholly_free(page) {
                    completed.insert(page);
                }
            }
        }
        completed
    }

    fn release_pages(
        &mut self,
        threshold: ByteLength,
        pages: BTreeSet<Extent>,
    ) -> Result<Vec<(Extent, FreeClass)>, FormatError> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        let pages = core_private::collect_exact_size(pages.into_iter())?;
        if pages.len() <= SMALL_DELTA_LIMIT {
            self.meta.reserve_for_take_ranges(&pages)?;
            self.dead.reserve_for_take_ranges(&pages)?;
            let raw_growth = self
                .raw
                .take_ranges_growth(&pages)
                .saturating_add(pages.len());
            self.raw.reserve_for_frees(raw_growth)?;
            let mut dropped = core_private::vec_with_exact_capacity(
                pages.iter().filter(|page| page.len() < threshold).count(),
            )?;
            for &page in &pages {
                self.meta.take_range(page);
                self.raw.take_range(page);
                self.dead.take_range(page);
            }
            for page in pages {
                if page.len() >= threshold {
                    self.raw.free(page);
                } else {
                    dropped.push((page, FreeClass::Page(PageType::Raw)));
                }
            }
            loop {
                let offered = dropped.len();
                dropped.retain(|&(page, _)| {
                    if !self.merges(page) {
                        return true;
                    }
                    self.raw.free(page);
                    false
                });
                if dropped.len() == offered {
                    break;
                }
            }
            return Ok(dropped);
        }
        let removed = FreeList::from_sorted(pages.iter().copied())
            .map_err(|error| error.into_format_error("completed pages are sorted and disjoint"))?;
        let new_meta = self.meta.without_ranges(&removed)?;
        let new_raw = self.raw.without_ranges(&removed)?;
        let new_dead = self.dead.without_ranges(&removed)?;
        let mut next = Self {
            page_size: self.page_size,
            meta: new_meta,
            raw: new_raw,
            dead: new_dead,
            unclassified: mem::take(&mut self.unclassified),
        };
        let result = next.release_batch(
            threshold,
            pages
                .into_iter()
                .map(|page| (page, FreeClass::Page(PageType::Raw))),
        );
        match result {
            Ok(dropped) => {
                *self = next;
                Ok(dropped)
            }
            Err(error) => {
                self.unclassified = next.unclassified;
                Err(error)
            }
        }
    }

    fn try_give_back(
        &mut self,
        eoa: RelativeAddress,
        mut dropped: Vec<(Extent, FreeClass)>,
    ) -> Result<(RelativeAddress, Option<Extent>), FormatError> {
        let page_size = self.page_size.get();
        dropped.retain(|&(extent, _)| extent.len() >= ByteLength::new(page_size));
        dropped.sort_unstable_by_key(|&(extent, _)| Reverse(extent.start()));
        let mut start = eoa;
        let mut first_class = None;
        for (extent, class) in dropped {
            if extent.end() != start {
                break;
            }
            start = extent.start();
            first_class = Some(class);
        }
        let Some(aligned) = start
            .get()
            .checked_next_multiple_of(page_size)
            .map(RelativeAddress::new)
        else {
            return Ok((eoa, None));
        };
        let prefix = match first_class {
            Some(class) => match Extent::between(start, aligned) {
                Some(prefix) => {
                    self.try_track(prefix, class)?;
                    Some(prefix)
                }
                None => None,
            },
            None => None,
        };
        Ok((aligned, prefix))
    }

    fn try_give_back_single(
        &mut self,
        eoa: RelativeAddress,
        extent: Extent,
        class: FreeClass,
    ) -> Result<(RelativeAddress, Option<Extent>), FormatError> {
        let page_size = self.page_size.get();
        let (start, first_class) =
            if extent.len() >= ByteLength::new(page_size) && extent.end() == eoa {
                (extent.start(), Some(class))
            } else {
                (eoa, None)
            };
        let Some(aligned) = start
            .get()
            .checked_next_multiple_of(page_size)
            .map(RelativeAddress::new)
        else {
            return Ok((eoa, None));
        };
        let prefix = match first_class {
            Some(class) => match Extent::between(start, aligned) {
                Some(prefix) => {
                    self.try_track(prefix, class)?;
                    Some(prefix)
                }
                None => None,
            },
            None => None,
        };
        Ok((aligned, prefix))
    }

    fn align_eoa(&self, eoa: RelativeAddress) -> RelativeAddress {
        eoa.get()
            .checked_next_multiple_of(self.page_size.get())
            .map_or(eoa, RelativeAddress::new)
    }

    fn promote_all_whole_free_pages(&mut self) -> Result<bool, FormatError> {
        if self.meta.is_empty() && self.dead.is_empty() {
            return Ok(false);
        }
        let raw_before = self.raw.total_bytes();
        let whole_pages = {
            let runs =
                FreeList::from_lists([&self.meta, &self.raw, &self.dead]).map_err(|error| {
                    error.into_format_error("PAGE classes have disjoint free extents")
                })?;
            // Aligned interiors stay inside their sorted, disjoint containing runs.
            FreeList::from_sorted(runs.extents().iter().filter_map(|extent| {
                extent.aligned_interior(ByteLength::new(self.page_size.get()))
            }))
            .map_err(|error| {
                error.into_format_error("whole-page interiors are sorted and disjoint")
            })?
        };
        if !whole_pages.is_empty() {
            if whole_pages.extents().len() <= SMALL_DELTA_LIMIT {
                let pages = whole_pages.extents();
                self.meta.reserve_for_take_ranges(pages)?;
                self.dead.reserve_for_take_ranges(pages)?;
                let raw_growth = self
                    .raw
                    .take_ranges_growth(pages)
                    .saturating_add(pages.len());
                self.raw.reserve_for_frees(raw_growth)?;
                for &page in pages {
                    self.meta.take_range(page);
                    self.raw.take_range(page);
                    self.dead.take_range(page);
                    self.raw.free(page);
                }
            } else {
                let new_meta = self.meta.without_ranges(&whole_pages)?;
                let new_dead = self.dead.without_ranges(&whole_pages)?;
                let raw_minus = self.raw.without_ranges(&whole_pages)?;
                let new_raw =
                    FreeList::from_lists([&raw_minus, &whole_pages]).map_err(|error| {
                        error.into_format_error(
                            "retained raw fragments are disjoint from promoted pages",
                        )
                    })?;
                self.meta = new_meta;
                self.raw = new_raw;
                self.dead = new_dead;
            }
        }
        Ok(self.raw.total_bytes() != raw_before)
    }

    fn promote_whole_free_pages_for(&mut self, candidates: &[Extent]) -> Result<bool, FormatError> {
        let mut spans = Vec::new();
        self.promote_whole_free_pages_with_spans(candidates, &mut spans)
    }

    fn promote_whole_free_pages_with_spans(
        &mut self,
        candidates: &[Extent],
        spans: &mut Vec<Extent>,
    ) -> Result<bool, FormatError> {
        if candidates.is_empty() || (self.meta.is_empty() && self.dead.is_empty()) {
            return Ok(false);
        }
        spans.clear();
        for &candidate in candidates {
            let parts = PageParts::new(candidate, self.page_size);
            if let Some(interior) = parts.interior()
                && (self.meta.overlaps(interior) || self.dead.overlaps(interior))
            {
                core_private::push_vec(spans, interior)?;
            }
            for page in self.boundary_pages(candidate).into_iter().flatten() {
                if self.is_page_promotable(page) {
                    core_private::push_vec(spans, page)?;
                }
            }
        }
        if spans.is_empty() {
            return Ok(false);
        }
        spans.sort_unstable_by_key(|extent| extent.start());
        let mut write = 0;
        for read in 1..spans.len() {
            if spans[write].end() >= spans[read].start() {
                spans[write] = spans[write].enclosing(spans[read]);
            } else {
                write += 1;
                spans[write] = spans[read];
            }
        }
        spans.truncate(write + 1);
        if spans.len() <= SMALL_DELTA_LIMIT {
            self.meta.reserve_for_take_ranges(spans)?;
            self.dead.reserve_for_take_ranges(spans)?;
            self.raw
                .reserve_for_frees(self.promoted_raw_growth(spans))?;
            for &span in spans.iter() {
                self.meta.take_range(span);
                self.dead.take_range(span);
                if self.raw.covered_len(span) != span.len() {
                    self.raw.take_range(span);
                    self.raw.free(span);
                }
            }
        } else {
            let whole_pages = FreeList::from_sorted(spans.iter().copied()).map_err(|error| {
                error.into_format_error("promoted spans are sorted and disjoint")
            })?;
            let new_meta = self.meta.without_ranges(&whole_pages)?;
            let new_dead = self.dead.without_ranges(&whole_pages)?;
            let raw_minus = self.raw.without_ranges(&whole_pages)?;
            let new_raw = FreeList::from_lists([&raw_minus, &whole_pages]).map_err(|error| {
                error.into_format_error("retained raw fragments are disjoint from promoted pages")
            })?;
            self.meta = new_meta;
            self.raw = new_raw;
            self.dead = new_dead;
        }
        Ok(true)
    }

    fn promoted_raw_growth(&self, spans: &[Extent]) -> usize {
        spans
            .iter()
            .filter(|&&span| !self.raw.overlaps(span) && !self.raw.adjoins(span))
            .count()
    }

    fn extent_has_promotable_page(&self, extent: Extent) -> bool {
        let parts = PageParts::new(extent, self.page_size);
        if let Some(interior) = parts.interior()
            && (self.meta.overlaps(interior) || self.dead.overlaps(interior))
        {
            return true;
        }
        self.boundary_pages(extent)
            .into_iter()
            .flatten()
            .any(|page| self.is_page_promotable(page))
    }

    fn boundary_pages(&self, extent: Extent) -> [Option<Extent>; 2] {
        let parts = PageParts::new(extent, self.page_size);
        let page_size = self.page_size.get();
        let page_of = |edge: Extent| {
            let start = RelativeAddress::new(edge.start().get() / page_size * page_size);
            Extent::new(start, ByteLength::new(page_size))
        };
        [
            parts.leading().and_then(page_of),
            parts.trailing().and_then(page_of),
        ]
    }

    fn is_page_wholly_free(&self, page: Extent) -> bool {
        let covered = self.meta.covered_len(page).get()
            + self.raw.covered_len(page).get()
            + self.dead.covered_len(page).get();
        covered == self.page_size.get()
    }

    fn is_page_promotable(&self, page: Extent) -> bool {
        let non_raw = self.meta.covered_len(page).get() + self.dead.covered_len(page).get();
        non_raw > 0 && non_raw + self.raw.covered_len(page).get() == self.page_size.get()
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
    ) -> Result<Vec<(Extent, FreeClass)>, FormatError> {
        self.release_batch(threshold, extents)
    }
}

const SMALL_DELTA_LIMIT: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SmallBatchReserve {
    spans: usize,
    pending: usize,
    meta: usize,
    raw: usize,
    dead: usize,
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::*;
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
        paged.finish_seed().unwrap();
        assert_eq!(paged.sections().unwrap().metadata(), []);
        assert_eq!(paged.sections().unwrap().raw(), [pages]);
        assert_eq!(paged.sections().unwrap().unclassified(), edges);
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
        for manager in ManagerSections::paged(&paged.sections().unwrap(), page).unwrap() {
            for &extent in manager.sections() {
                reopened.seed_persisted(Some(manager.kind()), extent);
            }
        }
        reopened.finish_seed().unwrap();
        assert_eq!(reopened.sections().unwrap().metadata(), []);
        assert_eq!(reopened.sections().unwrap().raw(), [pages]);
        assert_eq!(reopened.sections().unwrap().unclassified(), edges);

        let snapshot = paged.allocation_snapshot().unwrap();
        let length = pages.len().get() - page_size / 2;
        let allocation = Extent::new(pages.start(), ByteLength::new(length)).unwrap();
        assert_eq!(
            paged.allocate(ByteLength::new(length), ty),
            Some(allocation)
        );
        assert_eq!(paged.sections().unwrap().unclassified(), edges);
        assert_eq!(
            paged.admitted_snapshot().reusable_bytes().unwrap(),
            ByteLength::new(page_size / 2)
        );
        assert_eq!(paged.allocate(ByteLength::new(page_size / 2 + 1), ty), None);
        paged.restore_allocation(snapshot);
        assert_eq!(paged.sections().unwrap().metadata(), []);
        assert_eq!(paged.sections().unwrap().raw(), [pages]);
        assert_eq!(paged.sections().unwrap().unclassified(), edges);
        assert_eq!(paged.allocate(pages.len(), ty), Some(pages));
        assert_eq!(paged.allocate(ByteLength::new(1), ty), None);
        assert_eq!(paged.sections().unwrap().unclassified(), edges);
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
        paged.finish_seed().unwrap();
        assert_eq!(paged.sections().unwrap().metadata(), []);
        assert_eq!(paged.sections().unwrap().raw(), []);
        assert_eq!(paged.sections().unwrap().unclassified(), [section]);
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
        paged.finish_seed().unwrap();
        assert_eq!(paged.sections().unwrap().metadata(), []);
        assert_eq!(paged.sections().unwrap().raw(), []);
        assert_eq!(paged.sections().unwrap().unclassified(), [section]);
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
        paged.finish_seed().unwrap();
        assert_eq!(paged.sections().unwrap().raw(), [extent(start, PAGE)]);
        assert_eq!(paged.sections().unwrap().unclassified(), [tail]);
        assert_eq!(
            paged.allocate(ByteLength::new(PAGE), PageType::Raw),
            Some(extent(start, PAGE))
        );
        assert_eq!(paged.allocate(ByteLength::new(1), PageType::Raw), None);
        assert_eq!(paged.sections().unwrap().unclassified(), [tail]);
    }

    #[test]
    fn reusable_bytes_check_the_page_list_sum() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.post.meta.free(extent(0, u64::MAX));
        paged.post.raw.free(extent(0, 1));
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
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(5 * PAGE + 16, 100),
                track_as: Some(PageType::Meta),
            })
            .unwrap();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(6 * PAGE + 16, 100),
                track_as: Some(PageType::Raw),
            })
            .unwrap();
        paged.last = tail;
        let snapshot = paged.append_snapshot().unwrap();
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Meta),
            Some(extent(PAGE + 16, 50))
        );
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Raw),
            Some(extent(2 * PAGE + 16, 50))
        );
        let (post, _) = paged
            .post_free(
                ByteLength::new(1),
                RelativeAddress::new(12 * PAGE),
                [(extent(7 * PAGE + 16, 100), FreeClass::Dead)],
                [],
            )
            .unwrap();
        paged.adopt_post_free(post, true, None);
        paged.seed(extent(8 * PAGE + 16, 100), None);
        let next = if tail == Some(PageType::Meta) {
            PageType::Raw
        } else {
            PageType::Meta
        };
        paged
            .record_transition(next, PageTransition::Unchanged)
            .unwrap();
        paged
            .record_page_padding(
                paged
                    .page_padding(RelativeAddress::new(9 * PAGE + 16))
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
        paged.restore_append(snapshot);
        let PagedEdit {
            post:
                PagedPostFree {
                    page_size,
                    meta,
                    raw,
                    dead,
                    unclassified,
                },
            last,
            meta_pad,
            raw_pad,
            needs_full_promotion: _,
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

    #[rstest]
    #[case::none(None)]
    #[case::metadata(Some(PageType::Meta))]
    #[case::raw(Some(PageType::Raw))]
    fn padding_snapshot_restores_tail_type_and_pending_padding(#[case] tail: Option<PageType>) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE + 16, 100), Some(PageType::Meta));
        paged.seed(extent(2 * PAGE + 16, 100), Some(PageType::Raw));
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(5 * PAGE + 16, 100),
                track_as: Some(PageType::Meta),
            })
            .unwrap();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(6 * PAGE + 16, 100),
                track_as: Some(PageType::Raw),
            })
            .unwrap();
        paged.last = tail;

        let snapshot = paged.padding_snapshot();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(7 * PAGE + 16, 100),
                track_as: Some(PageType::Meta),
            })
            .unwrap();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(8 * PAGE + 16, 100),
                track_as: Some(PageType::Raw),
            })
            .unwrap();
        let next = if tail == Some(PageType::Meta) {
            PageType::Raw
        } else {
            PageType::Meta
        };
        paged
            .record_transition(next, PageTransition::Unchanged)
            .unwrap();
        paged.restore_padding(snapshot);

        assert_eq!(paged.tail_type(), tail);
        assert_eq!(
            paged.pending_padding(PageType::Meta),
            [extent(5 * PAGE + 16, 100)]
        );
        assert_eq!(
            paged.pending_padding(PageType::Raw),
            [extent(6 * PAGE + 16, 100)]
        );
        assert_eq!(paged.post.meta.extents(), [extent(PAGE + 16, 100)]);
        assert_eq!(paged.post.raw.extents(), [extent(2 * PAGE + 16, 100)]);
    }

    #[test]
    fn allocation_snapshot_retains_page_state_for_the_grown_image() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE + 16, 100), Some(PageType::Raw));
        let snapshot = paged.allocation_snapshot().unwrap();
        assert_eq!(
            paged.allocate(ByteLength::new(50), PageType::Raw),
            Some(extent(PAGE + 16, 50))
        );
        paged
            .record_transition(PageType::Raw, PageTransition::Unchanged)
            .unwrap();
        let padding = paged
            .page_padding(RelativeAddress::new(2 * PAGE + 16))
            .unwrap()
            .unwrap();
        paged.record_page_padding(padding).unwrap();
        paged
            .record_transition(PageType::Meta, PageTransition::Unchanged)
            .unwrap();
        paged.restore_allocation(snapshot);
        assert_eq!(paged.sections().unwrap().raw(), [extent(PAGE + 16, 100)]);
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
                paged.post.meta.total_bytes(),
                paged.post.raw.total_bytes(),
                paged.post.dead.total_bytes(),
                paged.post.unclassified.total_bytes(),
            ]
        };
        paged.seed(extent(PAGE, PAGE / 2), Some(PageType::Meta));
        paged.track(extent(PAGE + PAGE / 2, PAGE / 2), FreeClass::Dead);
        paged.seed(extent(3 * PAGE + 100, 50), None);
        assert_eq!(
            totals(&paged),
            [PAGE / 2, 0, PAGE / 2, 50].map(ByteLength::new)
        );
        paged.finish_seed().unwrap();
        assert_eq!(totals(&paged), [0, PAGE, 0, 50].map(ByteLength::new));
        let snapshot = paged.allocation_snapshot().unwrap();
        assert_eq!(
            paged.allocate(ByteLength::new(100), PageType::Meta),
            Some(extent(PAGE, 100))
        );
        assert_eq!(totals(&paged), [PAGE - 100, 0, 0, 50].map(ByteLength::new));
        paged.restore_allocation(snapshot);
        assert_eq!(totals(&paged), [0, PAGE, 0, 50].map(ByteLength::new));
        let (post, eoa) = paged
            .post_free(
                ByteLength::new(1),
                RelativeAddress::new(6 * PAGE),
                [(extent(2 * PAGE, 100), PageType::Raw.into())],
                [extent(4 * PAGE + 100, 50)],
            )
            .unwrap();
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
        assert_eq!(
            plan.post.sections().unwrap().metadata(),
            expected.as_slice()
        );
        assert!(paged.sections().unwrap().metadata().is_empty());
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
            appended.post.sections().unwrap().metadata(),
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
        assert_eq!(plan.post.sections().unwrap().metadata(), [extent(400, 200)]);
        assert_eq!(paged.sections().unwrap().metadata(), [extent(100, 500)]);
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
        paged.post.meta.free(extent(0, pages * PAGE));
        paged
            .post
            .raw
            .free(extent((pages + 1) * PAGE, pages * PAGE));
        paged
            .post
            .dead
            .free(extent((2 * pages + 2) * PAGE, pages * PAGE));
        paged
            .post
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
            paged.post.raw.free(extent(index as u64 * 2 * PAGE, PAGE));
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
            .post
            .meta
            .free(Extent::new(RelativeAddress::new(PAGE), ByteLength::new(2048)).unwrap());
        paged
            .post
            .dead
            .free(Extent::new(RelativeAddress::new(PAGE + 2048), ByteLength::new(2048)).unwrap());
        paged
            .post
            .dead
            .free(Extent::new(RelativeAddress::new(2 * PAGE), ByteLength::new(PAGE)).unwrap());
        paged.post.raw.free(
            Extent::new(RelativeAddress::new(3 * PAGE + 1024), ByteLength::new(1024)).unwrap(),
        );
        paged.finish_seed().unwrap();
        assert_eq!(
            paged.post.raw.sections(),
            [(PAGE, 2 * PAGE), (3 * PAGE + 1024, 1024)]
        );
        assert!(paged.post.meta.sections().is_empty());
        assert!(paged.post.dead.sections().is_empty());
    }

    #[test]
    fn dead_space_short_of_a_whole_page_is_not_promoted() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged
            .post
            .dead
            .free(Extent::new(RelativeAddress::new(PAGE), ByteLength::new(512)).unwrap());
        paged
            .post
            .raw
            .free(Extent::new(RelativeAddress::new(PAGE + 512), ByteLength::new(1024)).unwrap());
        paged.finish_seed().unwrap();
        assert_eq!(paged.post.dead.sections(), [(PAGE, 512)]);
        assert_eq!(paged.post.raw.sections(), [(PAGE + 512, 1024)]);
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
            )
            .unwrap(),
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
                )
                .unwrap(),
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

        paged.post.meta.free(meta_ext);
        paged.post.raw.free(raw_ext);
        paged.post.dead.free(dead_ext);
        paged.post.unclassified.free(unclassified_ext);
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

    #[rstest]
    #[case::sub_page(2 * PAGE, 256, 3 * PAGE, Some((2 * PAGE + 256, PAGE - 256)))]
    #[case::page_aligned(2 * PAGE, PAGE, 3 * PAGE, None)]
    #[case::multi_page_with_tail(
        2 * PAGE,
        2 * PAGE + 128,
        5 * PAGE,
        Some((4 * PAGE + 128, PAGE - 128))
    )]
    #[case::unaligned_eoa_reaches_page_boundary(2 * PAGE + 128, PAGE - 128, 3 * PAGE, None)]
    fn paged_append_preview_reserve_matches_reserve(
        #[case] eoa: u64,
        #[case] capacity: u64,
        #[case] expected_final_eoa: u64,
        #[case] expected_tail: Option<(u64, u64)>,
    ) {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let append = paged
            .plan_append(ByteLength::new(1), RelativeAddress::new(eoa), &[], &[])
            .unwrap();
        let preview = append.preview_reserve(ByteLength::new(capacity)).unwrap();
        assert_eq!(preview.allocation(), extent(eoa, capacity));
        assert_eq!(
            preview.final_eoa(),
            RelativeAddress::new(expected_final_eoa)
        );
        assert_eq!(
            preview.trailing_metadata(),
            expected_tail.map(|(start, len)| extent(start, len))
        );
        assert_eq!(
            append.admitted_snapshot().reusable_bytes().unwrap(),
            ByteLength::new(0)
        );

        let tail = append.reserve(ByteLength::new(capacity)).unwrap();
        assert_eq!(tail.allocation, preview.allocation());
        assert_eq!(tail.final_eoa, preview.final_eoa());
        let expected_meta: Vec<Extent> = preview.trailing_metadata().into_iter().collect();
        assert_eq!(tail.post.sections().unwrap().metadata(), expected_meta);
    }

    #[rstest]
    #[case::zero_capacity(2 * PAGE, 0, 2 * PAGE, 0)]
    #[case::reserve_mul_overflow(
        2 * PAGE,
        u64::MAX / (TRAILING_RESERVE_TAILS * 2) + 1,
        u64::MAX / (TRAILING_RESERVE_TAILS * 2) + 1,
        TRAILING_RESERVE_TAILS * 2
    )]
    #[case::reserve_round_overflow(
        2 * PAGE,
        u64::MAX / (TRAILING_RESERVE_TAILS * 2),
        u64::MAX / (TRAILING_RESERVE_TAILS * 2),
        TRAILING_RESERVE_TAILS * 2
    )]
    #[case::allocation_end_overflow(u64::MAX - (PAGE - 1), PAGE, u64::MAX - (PAGE - 1), PAGE)]
    #[case::final_eoa_alignment_overflow(u64::MAX - (PAGE - 1), 1, u64::MAX - (PAGE - 1) + 1, PAGE)]
    fn paged_append_preview_reserve_rejects_overflow_identically_to_reserve(
        #[case] eoa: u64,
        #[case] capacity: u64,
        #[case] expected_offset: u64,
        #[case] expected_length: u64,
    ) {
        let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        let append = paged
            .plan_append(ByteLength::new(1), RelativeAddress::new(eoa), &[], &[])
            .unwrap();
        let expected = FormatError::OffsetOverflow {
            offset: expected_offset,
            length: expected_length,
        };
        assert_eq!(
            append
                .preview_reserve(ByteLength::new(capacity))
                .unwrap_err(),
            expected
        );
        assert_eq!(
            append.reserve(ByteLength::new(capacity)).unwrap_err(),
            expected
        );
    }

    #[test]
    fn record_freed_batch_admits_sub_threshold_merges_and_drops_isolated_small_extents() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE, 128), Some(PageType::Meta));
        paged.finish_seed().unwrap();

        paged
            .record_freed_batch(
                ByteLength::new(128),
                RelativeAddress::new(4 * PAGE),
                [
                    (extent(PAGE + 128, 32), META),
                    (extent(2 * PAGE + 64, 32), META),
                ],
            )
            .unwrap();
        assert_eq!(paged.sections().unwrap().metadata(), [extent(PAGE, 160)]);
        assert!(paged.sections().unwrap().raw().is_empty());
    }

    #[test]
    fn plan_small_batch_reserve_bounds_growth_for_adjoining_isolated_and_promoting_batches() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(PAGE, 128), Some(PageType::Meta));
        paged.seed(extent(2 * PAGE, PAGE - 128), Some(PageType::Meta));
        paged.seed(extent(3 * PAGE, 64), Some(PageType::Raw));
        paged.seed(extent(4 * PAGE, PAGE - 128), Some(PageType::Meta));
        paged.seed(extent(5 * PAGE, 64), Some(PageType::Raw));
        paged.post.dead.free(extent(6 * PAGE, 64));
        paged.finish_seed().unwrap();

        assert_eq!(
            paged.plan_small_batch_reserve(ByteLength::new(64), &[(extent(PAGE + 128, 32), META)],),
            SmallBatchReserve {
                spans: 0,
                pending: 1,
                meta: 0,
                raw: 0,
                dead: 0,
            }
        );

        assert_eq!(
            paged.plan_small_batch_reserve(
                ByteLength::new(64),
                &[
                    (extent(2 * PAGE + PAGE - 128, 128), META),
                    (extent(4 * PAGE + PAGE - 128, 128), META),
                    (extent(7 * PAGE, PAGE), META),
                    (extent(8 * PAGE, PAGE), RAW),
                ],
            ),
            SmallBatchReserve {
                spans: 4,
                pending: 0,
                meta: 5,
                raw: 3,
                dead: 4,
            }
        );

        let mut empty_meta_dead = PagedEdit::new(FileSpacePageSize::DEFAULT);
        empty_meta_dead.seed(extent(3 * PAGE, 64), Some(PageType::Raw));
        empty_meta_dead.seed(extent(5 * PAGE, 64), Some(PageType::Raw));
        empty_meta_dead.finish_seed().unwrap();
        assert_eq!(
            empty_meta_dead.plan_small_batch_reserve(
                ByteLength::new(1),
                &[
                    (extent(2 * PAGE, PAGE), META),
                    (extent(5 * PAGE + 64, PAGE - 64), FreeClass::Dead),
                ],
            ),
            SmallBatchReserve {
                spans: 2,
                pending: 0,
                meta: 3,
                raw: 0,
                dead: 3,
            }
        );
        assert_eq!(
            empty_meta_dead
                .plan_small_batch_reserve(ByteLength::new(1), &[(extent(7 * PAGE, PAGE), RAW)],),
            SmallBatchReserve {
                spans: 1,
                pending: 0,
                meta: 0,
                raw: 2,
                dead: 0,
            }
        );

        let mut boundary_promote = PagedEdit::new(FileSpacePageSize::DEFAULT);
        boundary_promote.post.dead.free(extent(2 * PAGE, PAGE / 2));
        boundary_promote.finish_seed().unwrap();
        assert_eq!(
            boundary_promote.plan_small_batch_reserve(
                ByteLength::new(1),
                &[(extent(2 * PAGE + PAGE / 2, PAGE / 2), META)],
            ),
            SmallBatchReserve {
                spans: 1,
                pending: 0,
                meta: 2,
                raw: 1,
                dead: 1,
            }
        );
    }

    #[test]
    fn record_small_freed_batch_drains_multiple_raw_pads_without_reallocating_candidates() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(2 * PAGE, PAGE / 2), Some(PageType::Meta));
        paged.finish_seed().unwrap();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(4 * PAGE + 64, 128),
                track_as: Some(PageType::Raw),
            })
            .unwrap();
        paged
            .record_page_padding(PageTransition::Pad {
                extent: extent(5 * PAGE + 64, 128),
                track_as: Some(PageType::Raw),
            })
            .unwrap();
        paged
            .record_freed(
                ByteLength::new(1),
                RelativeAddress::new(10 * PAGE),
                extent(2 * PAGE + PAGE / 2, PAGE / 2),
                META,
            )
            .unwrap();
        assert_eq!(paged.pending_padding(PageType::Raw), []);
        assert_eq!(paged.sections().unwrap().metadata(), []);
        assert_eq!(
            paged.sections().unwrap().raw(),
            [
                extent(2 * PAGE, PAGE),
                extent(4 * PAGE + 64, 128),
                extent(5 * PAGE + 64, 128),
            ]
        );
    }

    #[test]
    fn record_eof_placement_pre_reserves_meta_and_raw_padding_for_every_combination() {
        let mut meta_pad_only = PagedEdit::new(FileSpacePageSize::DEFAULT);
        meta_pad_only
            .record_eof_placement(
                PageType::Raw,
                Some(PageTransition::Pad {
                    extent: extent(PAGE + 64, 128),
                    track_as: Some(PageType::Meta),
                }),
                None,
            )
            .unwrap();
        assert_eq!(meta_pad_only.tail_type(), Some(PageType::Raw));
        assert_eq!(
            meta_pad_only.pending_padding(PageType::Meta),
            [extent(PAGE + 64, 128)]
        );
        assert_eq!(meta_pad_only.pending_padding(PageType::Raw), []);

        let mut raw_pad_and_meta_gap = PagedEdit::new(FileSpacePageSize::DEFAULT);
        raw_pad_and_meta_gap
            .record_eof_placement(
                PageType::Meta,
                Some(PageTransition::Pad {
                    extent: extent(PAGE + 64, 128),
                    track_as: Some(PageType::Raw),
                }),
                Some(extent(2 * PAGE, 64)),
            )
            .unwrap();
        assert_eq!(raw_pad_and_meta_gap.tail_type(), Some(PageType::Meta));
        assert_eq!(
            raw_pad_and_meta_gap.pending_padding(PageType::Meta),
            [extent(2 * PAGE, 64)]
        );
        assert_eq!(
            raw_pad_and_meta_gap.pending_padding(PageType::Raw),
            [extent(PAGE + 64, 128)]
        );

        let mut raw_gap_only = PagedEdit::new(FileSpacePageSize::DEFAULT);
        raw_gap_only
            .record_eof_placement(PageType::Raw, None, Some(extent(3 * PAGE, 64)))
            .unwrap();
        assert_eq!(raw_gap_only.tail_type(), None);
        assert_eq!(raw_gap_only.pending_padding(PageType::Meta), []);
        assert_eq!(
            raw_gap_only.pending_padding(PageType::Raw),
            [extent(3 * PAGE, 64)]
        );
    }

    #[test]
    fn promoted_raw_growth_counts_only_isolated_promoted_spans() {
        let mut post = PagedPostFree::new(FileSpacePageSize::DEFAULT);
        post.raw.free(extent(PAGE + PAGE - 64, 64));
        post.raw.free(extent(3 * PAGE, 64));

        assert_eq!(post.promoted_raw_growth(&[]), 0);
        assert_eq!(post.promoted_raw_growth(&[extent(PAGE, PAGE)]), 0);
        assert_eq!(post.promoted_raw_growth(&[extent(2 * PAGE, PAGE)]), 0);
        assert_eq!(
            post.promoted_raw_growth(&[
                extent(PAGE, PAGE),
                extent(2 * PAGE, PAGE),
                extent(5 * PAGE, PAGE),
                extent(7 * PAGE, PAGE),
            ]),
            2
        );
    }

    fn extent(start: u64, len: u64) -> Extent {
        Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    }
}

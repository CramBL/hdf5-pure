//! Reusable-space reservations and indexed batch accounting.

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{BaseAddress, FileSpacePageSize, FormatError, RelativeAddress};

use crate::admission::TrackedSpace as _;
use crate::allocation::AllocationClass;
use crate::extent::Extent;
use crate::list::FreeList;
use crate::list::indexed::IndexedFreeList;
use crate::paged::{FreeClass, PageTransition, PageType};
use crate::sector::SectorPhase;
use crate::session::SessionSpace;

/// A nonempty allocation request with its purpose and effective PAGE type.
///
/// The caller selects PAGE placement independently of the allocation class. Reservation addresses use
/// stored coordinates. Constructors create compound requests. Use [`Self::for_block`] for one
/// independently read block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReservationRequest {
    size: NonZeroByteLength,
    class: AllocationClass,
    page_type: PageType,
    kind: ReservationKind,
}

impl ReservationRequest {
    /// Creates a request using the PAGE type corresponding to `class`.
    pub fn new(size: NonZeroByteLength, class: AllocationClass) -> Self {
        Self::with_page_type(size, class, class.into())
    }

    /// Creates a request with a PAGE type independent of its allocation purpose.
    pub fn with_page_type(
        size: NonZeroByteLength,
        class: AllocationClass,
        page_type: PageType,
    ) -> Self {
        Self {
            size,
            class,
            page_type,
            kind: ReservationKind::Compound,
        }
    }

    /// Returns a request for one independently read block.
    ///
    /// With PAGE allocation, a block smaller than a page fits within one page. A block of at least
    /// one page starts on a page boundary. These rules apply to the complete reserved length,
    /// including capacity beyond the encoded bytes.
    #[must_use]
    pub fn for_block(self) -> Self {
        let sector_phase = match self.kind {
            ReservationKind::Block { sector_phase } => sector_phase,
            ReservationKind::Compound => None,
        };
        Self {
            kind: ReservationKind::Block { sector_phase },
            ..self
        }
    }

    /// Returns a block request placed within one physical sector at `base` when its length is at most one sector.
    #[must_use]
    pub fn within_physical_sector(self, base: BaseAddress) -> Self {
        let sector_phase =
            (self.size.get() <= PHYSICAL_SECTOR_SIZE).then(|| SectorPhase::from_base(base));
        Self {
            kind: ReservationKind::Block { sector_phase },
            ..self
        }
    }

    /// Places the complete allocation at the earliest permitted address at or after `start`.
    ///
    /// Applies [`Self::for_block`] rules when this is a block request and `page_size` is [`Some`], and
    /// aligns to one physical sector when [`Self::is_single_sector`] is true. Under PAGE, a
    /// single-sector request falls back to [`Self::for_block`] placement when neither the current nor
    /// the next page holds a single-sector slot. Otherwise, the allocation starts at `start`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if alignment or the exclusive end exceeds
    /// [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::{FileSpacePageSize, RelativeAddress};
    /// use hdf5_pure_space::__private::{AllocationClass, Extent, ReservationRequest};
    ///
    /// let request = ReservationRequest::new(
    ///     NonZeroByteLength::new(100).unwrap(), AllocationClass::Metadata,
    /// );
    /// let start = RelativeAddress::new(4_000);
    /// let page_size = Some(FileSpacePageSize::DEFAULT);
    /// let compound = request.place_after(start, page_size)?;
    /// assert_eq!(compound.extent(), Extent::new(start, ByteLength::new(100)).unwrap());
    ///
    /// let block = request.for_block().place_after(start, page_size)?;
    /// assert_eq!(block.request(), request.for_block());
    /// assert_eq!(
    ///     block.extent(),
    ///     Extent::new(RelativeAddress::new(4_096), ByteLength::new(100)).unwrap(),
    /// );
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn place_after(
        self,
        start: RelativeAddress,
        page_size: Option<FileSpacePageSize>,
    ) -> Result<ReservationPlacement, FormatError> {
        let start = match (self.kind, page_size) {
            (
                ReservationKind::Block {
                    sector_phase: Some(phase),
                },
                Some(page_size),
            ) => place_in_page_and_sector(start, self.size.get(), page_size, phase)?,
            (
                ReservationKind::Block {
                    sector_phase: Some(phase),
                },
                None,
            ) => phase.align_up(start, self.size.get())?,
            (ReservationKind::Block { sector_phase: None }, Some(page_size)) => {
                place_in_page(start, self.size.get(), page_size)?
            }
            (ReservationKind::Block { sector_phase: None }, None)
            | (ReservationKind::Compound, _) => start,
        };
        let extent = Extent::new(start, self.size.length()).ok_or(FormatError::OffsetOverflow {
            offset: start.get(),
            length: self.size.get(),
        })?;
        Ok(ReservationPlacement {
            request: self,
            extent,
        })
    }

    /// Places the allocation at or after `cursor`, planning any PAGE transition and alignment gap.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the padding, the alignment or the allocation ends
    /// past [`u64::MAX`].
    #[expect(
        clippy::expect_used,
        clippy::missing_panics_doc,
        reason = "a cursor inside a page is below the end of that page"
    )]
    pub fn place_at_eof(
        self,
        cursor: RelativeAddress,
        page_size: Option<FileSpacePageSize>,
        tail_type: Option<PageType>,
    ) -> Result<EofPlacement, FormatError> {
        let Some(page_size) = page_size else {
            let placement = self.place_after(cursor, None)?;
            let alignment_gap = Extent::between(cursor, placement.extent().start());
            return Ok(EofPlacement {
                placement,
                transition: None,
                alignment_gap,
            });
        };
        let page = page_size.get();
        let page_offset = cursor.get() % page;
        let transition_end = if page_offset != 0 && tail_type != Some(self.page_type) {
            cursor.checked_add(page - page_offset)?
        } else {
            cursor
        };
        let placement = self.place_after(transition_end, Some(page_size))?;
        let alloc_start = placement.extent().start();
        let cursor_page = cursor.get() / page;
        let alloc_page = alloc_start.get() / page;
        let (transition, alignment_gap) = if alloc_page > cursor_page && page_offset != 0 {
            let old_page_end = cursor.checked_add(page - page_offset)?;
            let old_tail = Extent::between(cursor, old_page_end)
                .expect("a mid-page cursor has a nonempty remainder to its page boundary");
            (
                PageTransition::Pad {
                    extent: old_tail,
                    track_as: tail_type,
                },
                Extent::between(old_page_end, alloc_start),
            )
        } else {
            (
                PageTransition::Unchanged,
                Extent::between(cursor, alloc_start),
            )
        };
        Ok(EofPlacement {
            placement,
            transition: Some(transition),
            alignment_gap,
        })
    }

    /// Returns whether this request requires placement as one complete block.
    pub fn is_block(self) -> bool {
        matches!(self.kind, ReservationKind::Block { .. })
    }

    /// Returns whether placement constrains the request to one physical sector.
    pub fn is_single_sector(self) -> bool {
        matches!(
            self.kind,
            ReservationKind::Block {
                sector_phase: Some(_)
            }
        )
    }

    pub(crate) fn sector_phase(self) -> Option<SectorPhase> {
        match self.kind {
            ReservationKind::Block { sector_phase } => sector_phase,
            ReservationKind::Compound => None,
        }
    }

    pub(crate) fn without_sector_constraint(self) -> Self {
        let kind = match self.kind {
            ReservationKind::Block { .. } => ReservationKind::Block { sector_phase: None },
            ReservationKind::Compound => ReservationKind::Compound,
        };
        Self { kind, ..self }
    }

    /// Returns the allocation length in bytes.
    pub fn size(self) -> NonZeroByteLength {
        self.size
    }

    /// Returns the allocation's purpose.
    pub fn class(self) -> AllocationClass {
        self.class
    }

    /// Returns the page type used for PAGE placement and return.
    pub fn page_type(self) -> PageType {
        self.page_type
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReservationKind {
    Block { sector_phase: Option<SectorPhase> },
    Compound,
}

/// A planned end-of-file reservation with its preceding PAGE transition and alignment gap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EofPlacement {
    placement: ReservationPlacement,
    transition: Option<PageTransition>,
    alignment_gap: Option<Extent>,
}

impl EofPlacement {
    pub fn placement(self) -> ReservationPlacement {
        self.placement
    }

    pub fn request(self) -> ReservationRequest {
        self.placement.request()
    }

    pub fn extent(self) -> Extent {
        self.placement.extent()
    }

    pub fn transition(self) -> Option<PageTransition> {
        self.transition
    }

    /// Returns the alignment gap skipped before the allocation, if any.
    pub fn alignment_gap(self) -> Option<Extent> {
        self.alignment_gap
    }
}

/// A checked stored-address range for an allocation request.
///
/// The range has the request's complete length. A block placed with a page size satisfies the
/// geometry of [`ReservationRequest::for_block`]. The caller establishes ownership and resolves
/// physical addresses separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReservationPlacement {
    request: ReservationRequest,
    extent: Extent,
}

impl ReservationPlacement {
    /// Returns the request used to establish this placement.
    pub fn request(self) -> ReservationRequest {
        self.request
    }

    /// Returns the complete allocation in stored coordinates.
    pub fn extent(self) -> Extent {
        self.extent
    }
}

/// A complete stored-address allocation removed from reusable space.
///
/// Dropping this value leaves its bytes unavailable. The caller establishes whether the allocation
/// can be returned through [`SessionSpace::return_allocation_with_page_type`].
#[expect(
    missing_copy_implementations,
    reason = "a copy could return the same allocation to reusable space twice"
)]
#[derive(Debug, Eq, PartialEq)]
pub struct ReusableReservation {
    placement: ReservationPlacement,
}

impl ReusableReservation {
    /// Returns the complete reserved range in stored coordinates.
    pub fn extent(&self) -> Extent {
        self.placement.extent()
    }

    /// Returns the checked geometry and request for this reusable allocation.
    pub fn placement(&self) -> ReservationPlacement {
        self.placement
    }

    /// Returns the allocation's purpose.
    pub fn class(&self) -> AllocationClass {
        self.placement.request().class()
    }

    /// Returns the page type used for PAGE placement and return.
    pub fn page_type(&self) -> PageType {
        self.placement.request().page_type()
    }

    /// Consumes the reservation into the arguments for an explicit return to reusable space.
    pub fn into_parts(self) -> (Extent, AllocationClass, PageType) {
        let request = self.placement.request();
        (self.extent(), request.class(), request.page_type())
    }
}

/// Sequential reusable-space reservations under one mutable allocator borrow.
///
/// The caller creates a batch through [`SessionSpace::reservation_batch`]. Finishing or dropping
/// the batch restores unused free space and keeps every successful reservation unavailable.
/// Publication and abandonment of successful reservations remain the caller's responsibility.
#[derive(Debug)]
pub struct ReservationBatch<'a> {
    state: ReservationState<'a>,
}

impl<'a> ReservationBatch<'a> {
    pub(crate) fn scalar(space: &'a mut SessionSpace) -> Self {
        Self {
            state: ReservationState::Scalar(space),
        }
    }

    pub(crate) fn disabled() -> Self {
        Self {
            state: ReservationState::Disabled,
        }
    }

    pub(crate) fn flat(
        free: &'a mut FreeList,
        threshold: ByteLength,
        reused_allocations: &'a mut u64,
    ) -> Self {
        Self {
            state: ReservationState::Flat {
                free: IndexedFreeList::new(free, None),
                threshold,
                reused_allocations,
            },
        }
    }

    pub(crate) fn paged(
        meta: &'a mut FreeList,
        raw: &'a mut FreeList,
        page_size: FileSpacePageSize,
        reused_allocations: &'a mut u64,
    ) -> Self {
        let alignment = NonZeroByteLength::new(page_size.get());
        Self {
            state: ReservationState::Paged {
                meta: IndexedFreeList::new(meta, alignment),
                raw: IndexedFreeList::new(raw, alignment),
                page_size,
                reused_allocations,
            },
        }
    }

    /// Reserves bytes under the allocator's best-fit and PAGE policies.
    ///
    /// Within the request's PAGE type, the allocator compares paged single-sector capacity for
    /// achievable single-sector requests, the largest single-page capacity for other blocks
    /// smaller than a page, and the page-aligned suffix length for blocks of at least one page.
    /// For flat single-sector requests, it compares single-sector capacity. For compound requests,
    /// it compares region lengths. For whole-page claims from the other type, it compares aligned
    /// interiors. Ties use the containing region's lowest stored address.
    ///
    /// Returns [`None`] if no eligible region fits, including when the required PAGE rounding
    /// exceeds [`u64::MAX`]. Prior successful reservations remain unavailable after a failed request.
    #[expect(
        clippy::expect_used,
        clippy::missing_panics_doc,
        reason = "each allocator returns an extent that holds the request at its legal start"
    )]
    pub fn reserve(&mut self, request: ReservationRequest) -> Option<ReusableReservation> {
        let ReservationRequest {
            size,
            class: _,
            page_type,
            kind,
        } = request;
        let page_size = match &self.state {
            ReservationState::Scalar(space) => space.page_size(),
            ReservationState::Paged { page_size, .. } => Some(*page_size),
            ReservationState::Disabled | ReservationState::Flat { .. } => None,
        };
        let extent = match &mut self.state {
            ReservationState::Disabled => None,
            ReservationState::Scalar(space) => space.allocate_request(request),
            ReservationState::Flat {
                free,
                threshold: _,
                reused_allocations,
            } => {
                let allocated = if let ReservationKind::Block {
                    sector_phase: Some(phase),
                } = kind
                {
                    free.allocate_single_sector(size, phase)
                } else {
                    free.allocate(size)
                };
                if allocated.is_some() {
                    **reused_allocations = reused_allocations.wrapping_add(1);
                }
                allocated
            }
            ReservationState::Paged {
                meta,
                raw,
                page_size,
                reused_allocations,
            } => {
                let (own, other) = match page_type {
                    PageType::Meta => (meta, raw),
                    PageType::Raw => (raw, meta),
                };
                let allocated = reserve_paged_indexed(own, other, request, *page_size, kind);
                if allocated.is_some() {
                    **reused_allocations = reused_allocations.wrapping_add(1);
                }
                allocated
            }
        }?;
        // Each allocation path selects a range that contains the request at its legal start.
        let placement = request
            .place_after(extent.start(), page_size)
            .expect("the selected allocation has representable block geometry");
        debug_assert_eq!(placement.extent(), extent);
        Some(ReusableReservation { placement })
    }

    /// Returns abandoned aggregate spare through ordinary threshold admission.
    ///
    /// Returns `true` for a flat reusable allocator, including when `extent` is below the threshold
    /// and cannot be merged. Returns `false` for PAGE or disabled allocation. The caller supplies a
    /// stored EOA and an allocation disjoint from recorded free space.
    ///
    /// # Panics
    ///
    /// Panics if an admitted extent overlaps an indexed free region. Scalar batches panic in debug
    /// builds for admitted overlaps.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn release_aggregate(
        &mut self,
        eoa: RelativeAddress,
        extent: Extent,
    ) -> Result<bool, FormatError> {
        match &mut self.state {
            ReservationState::Flat {
                free,
                threshold,
                reused_allocations: _,
            } => {
                free.release(*threshold, extent, ());
                Ok(true)
            }
            ReservationState::Scalar(space) => {
                if !space.is_enabled() || space.is_paged() {
                    return Ok(false);
                }
                space.record_freed(eoa, extent, FreeClass::Dead)?;
                Ok(true)
            }
            ReservationState::Disabled | ReservationState::Paged { .. } => Ok(false),
        }
    }

    /// Restores unused free space to its owning lists.
    pub fn finish(mut self) {
        self.restore();
    }

    fn restore(&mut self) {
        match &mut self.state {
            ReservationState::Disabled | ReservationState::Scalar(_) => {}
            ReservationState::Flat {
                free,
                threshold: _,
                reused_allocations: _,
            } => free.restore(),
            ReservationState::Paged {
                meta,
                raw,
                page_size: _,
                reused_allocations: _,
            } => {
                meta.restore();
                raw.restore();
            }
        }
    }
}

impl Drop for ReservationBatch<'_> {
    fn drop(&mut self) {
        self.restore();
    }
}

#[derive(Debug)]
enum ReservationState<'a> {
    Disabled,
    Flat {
        free: IndexedFreeList<'a>,
        threshold: ByteLength,
        reused_allocations: &'a mut u64,
    },
    Paged {
        meta: IndexedFreeList<'a>,
        raw: IndexedFreeList<'a>,
        page_size: FileSpacePageSize,
        reused_allocations: &'a mut u64,
    },
    Scalar(&'a mut SessionSpace),
}

fn reserve_paged_indexed(
    own: &mut IndexedFreeList<'_>,
    other: &mut IndexedFreeList<'_>,
    request: ReservationRequest,
    page_size: FileSpacePageSize,
    kind: ReservationKind,
) -> Option<Extent> {
    let size = request.size();
    match kind {
        ReservationKind::Block {
            sector_phase: Some(phase),
        } => {
            if !phase.fits_in_some_page(page_size, size.get()) {
                return reserve_paged_indexed(
                    own,
                    other,
                    request.without_sector_constraint(),
                    page_size,
                    ReservationKind::Block { sector_phase: None },
                );
            }
            if let Some(extent) = own.allocate_block(request, page_size) {
                return Some(extent);
            }
            let (claimed, allocation) =
                other.allocate_whole_unit_for_sector(page_size, size, phase)?;
            if let Some(head) = Extent::between(claimed.start(), allocation.start()) {
                own.free(head);
            }
            if let Some(tail) = Extent::between(allocation.end(), claimed.end()) {
                own.free(tail);
            }
            Some(allocation)
        }
        ReservationKind::Block { sector_phase: None } | ReservationKind::Compound => {
            let extent = match kind {
                ReservationKind::Block { .. } => own.allocate_block(request, page_size),
                ReservationKind::Compound => own.allocate(size),
            };
            extent.or_else(|| {
                let span =
                    NonZeroByteLength::new(size.get().checked_next_multiple_of(page_size.get())?)?;
                let claimed = other.allocate_whole_units(span)?;
                #[expect(
                    clippy::expect_used,
                    reason = "the claimed pages hold the nonempty request"
                )]
                let extent = Extent::new(claimed.start(), size.length())
                    .expect("the allocation fits inside the claimed pages");
                if let Some(remainder) = Extent::between(extent.end(), claimed.end()) {
                    own.free(remainder);
                }
                Some(extent)
            })
        }
    }
}

fn place_in_page(
    start: RelativeAddress,
    size: u64,
    page_size: FileSpacePageSize,
) -> Result<RelativeAddress, FormatError> {
    let page = page_size.get();
    let remaining = page - start.get() % page;
    if !start.get().is_multiple_of(page) && (size >= page || size > remaining) {
        start.checked_add(remaining)
    } else {
        Ok(start)
    }
}

fn place_in_page_and_sector(
    start: RelativeAddress,
    size: u64,
    page_size: FileSpacePageSize,
    phase: SectorPhase,
) -> Result<RelativeAddress, FormatError> {
    let fallback = place_in_page(start, size, page_size)?;
    let page = page_size.get();
    let current_remaining = page - start.get() % page;
    if let Some(found) = phase.place_within_window(start, current_remaining, size) {
        return Ok(found);
    }
    if let Ok(next_page) = start.checked_add(current_remaining)
        && let Some(found) = phase.place_within_window(next_page, page, size)
    {
        return Ok(found);
    }
    Ok(fallback)
}

use core::iter::Peekable;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;

use super::admission::TrackedSpace as _;
use super::aggregator::{AggregationError, ClassicAggregators};
use super::allocation::AllocationClass;
use super::extent::Extent;
use super::list::{self, FreeList, FreeListError};
use super::paged::{
    FreeClass, PageTransition, PageType, PagedAllocationSnapshot, PagedAppend, PagedAppendSnapshot,
    PagedEdit, PagedPaddingSnapshot, PagedPostFree, PagedSections, PagedTail,
};
use super::persistence::ManagerKind;
use super::reservation::{EofPlacement, ReservationBatch, ReservationRequest};
use super::snapshot::AdmittedFreeSnapshot;
use super::snapshot::RetainedExtent;

/// The reusable-space strategy active for one editing session.
///
/// Extent endpoints and end-of-allocation positions are [`RelativeAddress`] values relative to
/// the file's address base.
#[derive(Debug)]
pub enum SessionSpace {
    /// Reusable allocation is disabled.
    Disabled,
    /// One generic free list, as used by the implemented part of `FSM_AGGR`.
    Flat(FlatSpace),
    /// PAGE allocation with separate metadata and raw-data space.
    Paged(PagedSpace),
}

/// Reusable-space state for an unpaged manager strategy.
#[derive(Debug)]
pub struct FlatSpace {
    free: FreeList,
    tail_drops: FreeList,
    threshold: ByteLength,
    reused_allocations: u64,
}

impl FlatSpace {
    fn retain_reachable_tail_drops(
        &mut self,
        eoa: RelativeAddress,
        aggregates: Option<&ClassicAggregators>,
        dropped: impl IntoIterator<Item = Extent>,
    ) {
        let mut inserted = false;
        for extent in dropped {
            self.tail_drops.free(extent);
            inserted = true;
        }
        if !inserted && self.tail_drops.is_empty() {
            return;
        }
        self.tail_drops.truncate_above(eoa);
        let cut = reclaimable_tail(Some(self), eoa, aggregates).start();
        self.tail_drops.retain_from(cut);
    }

    fn record_non_persistent_freed(
        &mut self,
        eoa: RelativeAddress,
        aggregates: Option<&ClassicAggregators>,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<(), FormatError> {
        let iter = extents.into_iter();
        let mut batch = core_private::vec_with_exact_capacity(iter.size_hint().0)?;
        for extent in iter {
            core_private::push_vec(&mut batch, (extent, ()))?;
        }
        self.tail_drops.reserve_for_frees(batch.len())?;
        let dropped = self.free.release_each(self.threshold, batch)?;
        self.retain_reachable_tail_drops(
            eoa,
            aggregates,
            dropped.into_iter().map(|(extent, ())| extent),
        );
        Ok(())
    }
}

/// Reusable-space state for the PAGE strategy.
#[derive(Debug)]
pub struct PagedSpace {
    paged: PagedEdit,
    threshold: ByteLength,
    reused_allocations: u64,
}

/// The allocation state a failed commit may restore without undoing written PAGE padding.
#[derive(Debug)]
pub enum SessionSpaceSnapshot {
    Disabled,
    Flat(FreeList),
    Paged(PagedAllocationSnapshot),
}

/// Stores reusable-space state for an append rollback after truncation.
///
/// For PAGE, includes all free lists, their cached totals, the tail page type, and pending padding.
#[derive(Debug)]
pub enum SessionAppendSnapshot {
    /// Reusable allocation is disabled.
    Disabled,
    /// The unpaged free list and its cached total.
    Flat(FreeList),
    /// The complete PAGE state.
    Paged(PagedAppendSnapshot),
}

/// The reclaimable trailing run reaching EOA and whether sub-threshold drops contribute to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReclaimableTail {
    start: RelativeAddress,
    has_tail_drops: bool,
}

impl ReclaimableTail {
    pub fn start(self) -> RelativeAddress {
        self.start
    }

    /// Returns `true` if sub-threshold dropped extents contribute to the trailing run.
    pub fn has_tail_drops(self) -> bool {
        self.has_tail_drops
    }
}

/// Merges two address-sorted extent iterators without allocating another snapshot.
pub(super) struct MergeExtents<I, J>
where
    I: Iterator<Item = Extent>,
    J: Iterator<Item = Extent>,
{
    first: Peekable<I>,
    second: Peekable<J>,
}

impl<I, J> MergeExtents<I, J>
where
    I: Iterator<Item = Extent>,
    J: Iterator<Item = Extent>,
{
    pub(super) fn new(first: I, second: J) -> Self {
        Self {
            first: first.peekable(),
            second: second.peekable(),
        }
    }
}

impl<I, J> Iterator for MergeExtents<I, J>
where
    I: Iterator<Item = Extent>,
    J: Iterator<Item = Extent>,
{
    type Item = Extent;

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.first.peek().copied();
        let second = self.second.peek().copied();
        match (first, second) {
            (Some(first), Some(second)) if first.start() <= second.start() => {
                debug_assert!(
                    first.end() <= second.start(),
                    "reusable extent lists must be mutually disjoint"
                );
                self.first.next()
            }
            (Some(first), Some(second)) => {
                debug_assert!(
                    second.end() <= first.start(),
                    "reusable extent lists must be mutually disjoint"
                );
                self.second.next()
            }
            (Some(_), None) => self.first.next(),
            (None, Some(_)) => self.second.next(),
            (None, None) => None,
        }
    }
}

impl SessionSpace {
    /// Builds the runtime allocation strategy from normalized file-space settings.
    ///
    /// `None` represents a strategy that could not be read safely. A missing File Space Info
    /// message is normalized by the caller to the default `FSM_AGGR` strategy before this call.
    pub fn from_strategy(
        strategy: Option<FileSpaceStrategy>,
        threshold: ByteLength,
        page_size: FileSpacePageSize,
    ) -> Self {
        match strategy {
            Some(FileSpaceStrategy::FsmAggr) => Self::Flat(FlatSpace {
                free: FreeList::new(),
                tail_drops: FreeList::new(),
                threshold,
                reused_allocations: 0,
            }),
            Some(FileSpaceStrategy::Page) => Self::Paged(PagedSpace {
                paged: PagedEdit::new(page_size),
                threshold,
                reused_allocations: 0,
            }),
            Some(FileSpaceStrategy::Aggr) | Some(FileSpaceStrategy::None) | None => Self::Disabled,
        }
    }

    /// Constructs canonical reusable space from admitted sections in ascending address order.
    ///
    /// Coalesces adjacent sections within each allocation class. Under `FSM_AGGR`, all sections
    /// share one free list. Under PAGE, sections from small managers retain their page type, and
    /// complete pages covered by classified sections become reusable raw space. Generic-large
    /// aligned interiors are raw space. Their partial edges and sections from other manager kinds
    /// remain unclassified.
    ///
    /// Records all admitted sections regardless of `threshold`, which applies to subsequent
    /// frees. For disabled strategies, returns [`Self::Disabled`] without consuming `sections`.
    /// Runs in linear time in the number of sections.
    ///
    /// # Errors
    ///
    /// Returns [`FreeListError::Unsorted`] if a section starts before the preceding section,
    /// [`FreeListError::Overlap`] if their starts are ordered but their ranges overlap, or
    /// [`FreeListError::Allocation`] if reserving buffer capacity fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{AllocationClass, Extent, ManagerKind, SessionSpace};
    ///
    /// let metadata = Extent::new(RelativeAddress::new(4_096), ByteLength::new(1_024)).unwrap();
    /// let raw = Extent::new(metadata.end(), ByteLength::new(3_072)).unwrap();
    /// let mut space = SessionSpace::from_persisted(
    ///     Some(FileSpaceStrategy::Page),
    ///     ByteLength::new(8_192),
    ///     FileSpacePageSize::DEFAULT,
    ///     [
    ///         (Some(ManagerKind::PagedSmallMetadata), metadata),
    ///         (Some(ManagerKind::PagedSmallRaw), raw),
    ///     ],
    /// )?;
    /// let page = Extent::new(metadata.start(), ByteLength::new(4_096)).unwrap();
    /// assert_eq!(space.paged_sections().unwrap().unwrap().raw(), [page]);
    /// assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(4_096));
    /// assert_eq!(space.allocate(ByteLength::new(4_096), AllocationClass::Metadata), Some(page));
    /// # Ok::<(), hdf5_pure_space::__private::FreeListError>(())
    /// ```
    pub fn from_persisted(
        strategy: Option<FileSpaceStrategy>,
        threshold: ByteLength,
        page_size: FileSpacePageSize,
        sections: impl IntoIterator<Item = (Option<ManagerKind>, Extent)>,
    ) -> Result<Self, FreeListError> {
        Ok(match strategy {
            Some(FileSpaceStrategy::FsmAggr) => Self::Flat(FlatSpace {
                free: FreeList::from_sorted(sections.into_iter().map(|(_, extent)| extent))?,
                tail_drops: FreeList::new(),
                threshold,
                reused_allocations: 0,
            }),
            Some(FileSpaceStrategy::Page) => Self::Paged(PagedSpace {
                paged: PagedEdit::from_persisted(page_size, sections)?,
                threshold,
                reused_allocations: 0,
            }),
            Some(FileSpaceStrategy::Aggr) | Some(FileSpaceStrategy::None) | None => Self::Disabled,
        })
    }

    /// Returns the number of allocations satisfied from reusable free space.
    pub fn reused_allocations(&self) -> u64 {
        match self {
            Self::Disabled => 0,
            Self::Flat(space) => space.reused_allocations,
            Self::Paged(space) => space.reused_allocations,
        }
    }

    /// Returns whether this strategy maintains reusable free space.
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Returns whether this session uses the PAGE strategy.
    pub fn is_paged(&self) -> bool {
        matches!(self, Self::Paged(_))
    }

    /// Returns the PAGE size when this session is paged.
    pub fn page_size(&self) -> Option<FileSpacePageSize> {
        match self {
            Self::Paged(space) => Some(space.paged.page_size()),
            Self::Disabled | Self::Flat(_) => None,
        }
    }

    /// Classifies one complete object-header chunk for reclamation.
    ///
    /// `address` is a stored, base-relative address, and `length` includes the chunk's framing.
    /// For PAGE, returns [`FreeClass::Dead`] if the chunk starts on a page boundary and occupies
    /// at least one page. Whole pages remain recoverable, while a partial tail stays outside the
    /// small metadata and raw-data free lists. Other chunks are classified as metadata.
    ///
    /// `H5MF__alloc_to_fs_type` in `H5MF.c`, HDF5 2.2.0, assigns PAGE allocations of at least one
    /// page to the generic-large manager for contiguous drivers.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{FreeClass, PageType, SessionSpace};
    ///
    /// let page_size = FileSpacePageSize::DEFAULT;
    /// let space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::Page), ByteLength::new(1), page_size,
    /// );
    /// let stored_address = RelativeAddress::new(page_size.get());
    /// let complete_length = ByteLength::new(page_size.get() + 1);
    /// assert_eq!(
    ///     space.object_header_free_class(stored_address, complete_length),
    ///     FreeClass::Dead,
    /// );
    /// assert_eq!(
    ///     space.object_header_free_class(stored_address, ByteLength::new(page_size.get() - 1)),
    ///     FreeClass::Page(PageType::Meta),
    /// );
    /// assert_eq!(
    ///     space.object_header_free_class(stored_address.checked_add(1).unwrap(), complete_length),
    ///     FreeClass::Page(PageType::Meta),
    /// );
    /// ```
    pub fn object_header_free_class(
        &self,
        address: RelativeAddress,
        length: ByteLength,
    ) -> FreeClass {
        if self.page_size().is_some_and(|page| {
            address.get().is_multiple_of(page.get()) && length >= ByteLength::new(page.get())
        }) {
            FreeClass::Dead
        } else {
            FreeClass::Page(PageType::Meta)
        }
    }

    /// Seeds one persisted free-space section under the active strategy.
    ///
    /// `kind` carries PAGE manager semantics. A flat strategy ignores it because all manager
    /// sections share one allocation class.
    pub fn seed_persisted(&mut self, kind: Option<ManagerKind>, extent: Extent) {
        match self {
            Self::Disabled => {}
            Self::Flat(space) => space.free.free(extent),
            Self::Paged(space) => space.paged.seed_persisted(kind, extent),
        }
    }

    /// Finishes strategy-specific normalization after persisted sections are seeded.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn finish_seed(&mut self) -> Result<(), FormatError> {
        if let Self::Paged(space) = self {
            space.paged.finish_seed()?;
        }
        Ok(())
    }

    /// Borrows reusable space for sequential reservations with shared lookup state.
    ///
    /// `requests` is the expected request count, used to select the lookup mechanism. A count of at
    /// most one, a disabled allocator, or a flat list with at most one extent uses scalar allocation.
    /// Other batches index each reusable list once. The count does not limit calls to
    /// [`ReservationBatch::reserve`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{AllocationClass, Extent, ReservationRequest, SessionSpace};
    ///
    /// let extent = |start, len| {
    ///     Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    /// };
    /// let mut space = SessionSpace::from_persisted(
    ///     Some(FileSpaceStrategy::FsmAggr),
    ///     ByteLength::new(1),
    ///     FileSpacePageSize::DEFAULT,
    ///     [(None, extent(100, 100)), (None, extent(300, 100))],
    /// )?;
    /// let request = |size| ReservationRequest::new(
    ///     NonZeroByteLength::new(size).unwrap(), AllocationClass::Raw,
    /// );
    /// let mut batch = space.reservation_batch(2);
    /// let reserved = batch.reserve(request(64)).unwrap();
    /// assert_eq!(reserved.extent(), extent(100, 64));
    /// assert_eq!(batch.reserve(request(128)), None);
    /// batch.finish();
    /// assert_eq!(space.reusable_sections().collect::<Vec<_>>(),
    ///     [extent(164, 36), extent(300, 100)]);
    /// let (extent, class, page_type) = reserved.into_parts();
    /// space.return_allocation_with_page_type(extent, class, page_type);
    /// assert_eq!(space.reusable_bytes()?, ByteLength::new(200));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reservation_batch(&mut self, requests: usize) -> ReservationBatch<'_> {
        let scalar = requests <= 1
            || match self {
                Self::Disabled => true,
                Self::Flat(space) => space.free.extents().len() <= 1,
                Self::Paged(_) => false,
            };
        if scalar {
            return ReservationBatch::scalar(self);
        }
        match self {
            Self::Disabled => ReservationBatch::disabled(),
            Self::Flat(space) => ReservationBatch::flat(
                &mut space.free,
                space.threshold,
                &mut space.reused_allocations,
            ),
            Self::Paged(space) => space.paged.reservation_batch(&mut space.reused_allocations),
        }
    }

    /// Borrows reusable space for reservations interleaved with aggregate returns.
    ///
    /// Flat batches with more than one expected request use an index even when initially empty or
    /// contiguous. Other cases use [`Self::reservation_batch`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{AllocationClass, Extent, ReservationRequest, SessionSpace};
    ///
    /// let mut space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::FsmAggr), ByteLength::new(1), FileSpacePageSize::DEFAULT,
    /// );
    /// let spare = Extent::new(RelativeAddress::new(100), ByteLength::new(32)).unwrap();
    /// let mut batch = space.reservation_batch_with_returns(2);
    /// assert!(batch.release_aggregate(RelativeAddress::new(1_000), spare).unwrap());
    /// let request = ReservationRequest::new(
    ///     NonZeroByteLength::new(16).unwrap(), AllocationClass::Raw,
    /// );
    /// assert_eq!(batch.reserve(request).unwrap().extent(),
    ///     Extent::new(RelativeAddress::new(100), ByteLength::new(16)).unwrap());
    /// batch.finish();
    /// assert_eq!(space.reusable_sections().collect::<Vec<_>>(),
    ///     [Extent::new(RelativeAddress::new(116), ByteLength::new(16)).unwrap()]);
    /// ```
    pub fn reservation_batch_with_returns(&mut self, requests: usize) -> ReservationBatch<'_> {
        if requests <= 1 {
            return self.reservation_batch(requests);
        }
        match self {
            Self::Flat(space) => ReservationBatch::flat(
                &mut space.free,
                space.threshold,
                &mut space.reused_allocations,
            ),
            Self::Disabled | Self::Paged(_) => self.reservation_batch(requests),
        }
    }

    /// Reserves `len` reusable bytes for `class`, or returns `None` if no matching space is available.
    ///
    /// PAGE requests use the corresponding [`PageType`]. Flat allocation uses one free list for
    /// both classes.
    pub fn allocate(&mut self, len: ByteLength, class: AllocationClass) -> Option<Extent> {
        self.allocate_with_page_type(len, class, class.into())
    }

    /// Reserves `len` bytes from the smallest flat free region whose allocation ends at or below
    /// `limit`.
    ///
    /// Allocates from the start of the region and retains any remainder, including one shorter
    /// than the tracking threshold. Equal-sized regions are selected by lowest address.
    /// Returns `None` and preserves the session if `len` is zero, no region fits, or the strategy
    /// is disabled or paged.
    pub fn allocate_flat_below(
        &mut self,
        len: ByteLength,
        limit: RelativeAddress,
    ) -> Option<Extent> {
        let Self::Flat(space) = self else {
            return None;
        };
        let extent = space.free.alloc_below(len, limit)?;
        space.reused_allocations = space.reused_allocations.wrapping_add(1);
        Some(extent)
    }

    /// Reserves reusable bytes with an explicit PAGE type.
    ///
    /// `page_type` determines PAGE placement independently of the request's `class`. Array chunk
    /// indexes use this operation to retain metadata intent while sharing raw-data pages. Flat
    /// allocation uses one free list for both classes. Returns `None` if no matching space is
    /// available.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{
    ///     AllocationClass, Extent, ManagerKind, PageType, SessionSpace,
    /// };
    ///
    /// let mut space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::Page), ByteLength::new(1), FileSpacePageSize::DEFAULT,
    /// );
    /// space.seed_persisted(
    ///     Some(ManagerKind::PagedSmallRaw),
    ///     Extent::new(RelativeAddress::new(8_208), ByteLength::new(256)).unwrap(),
    /// );
    /// space.finish_seed().unwrap();
    /// let raw = space.allocate(ByteLength::new(64), AllocationClass::Raw).unwrap();
    /// space.return_allocation(raw, AllocationClass::Raw);
    /// let index = space.allocate_with_page_type(
    ///     ByteLength::new(64), AllocationClass::Metadata, PageType::Raw,
    /// ).unwrap();
    /// assert_eq!(index, Extent::new(RelativeAddress::new(8_208), ByteLength::new(64)).unwrap());
    /// space.return_allocation_with_page_type(index, AllocationClass::Metadata, PageType::Raw);
    /// assert_eq!(space.allocate(ByteLength::new(64), AllocationClass::Raw), Some(index));
    /// ```
    pub fn allocate_with_page_type(
        &mut self,
        len: ByteLength,
        _class: AllocationClass,
        page_type: PageType,
    ) -> Option<Extent> {
        match self {
            Self::Disabled => None,
            Self::Flat(space) => {
                let extent = space.free.alloc(len)?;
                space.reused_allocations = space.reused_allocations.wrapping_add(1);
                Some(extent)
            }
            Self::Paged(space) => {
                let extent = space.paged.allocate(len, page_type)?;
                space.reused_allocations = space.reused_allocations.wrapping_add(1);
                Some(extent)
            }
        }
    }

    pub fn peek_request(&self, request: ReservationRequest) -> Option<Extent> {
        match self {
            Self::Disabled => None,
            Self::Flat(space) => {
                if let Some(phase) = request.sector_phase() {
                    space.free.find_single_sector(request.size(), phase)
                } else {
                    space.free.find_alloc(request.size().length())
                }
            }
            Self::Paged(space) => space.paged.peek_request(request),
        }
    }

    /// Reserves reusable space under the request's block, PAGE, and physical-sector constraints.
    pub(crate) fn allocate_request(&mut self, request: ReservationRequest) -> Option<Extent> {
        match self {
            Self::Disabled => None,
            Self::Flat(space) => {
                let extent = if let Some(phase) = request.sector_phase() {
                    space.free.alloc_single_sector(request.size(), phase)
                } else {
                    space.free.alloc(request.size().length())
                }?;
                space.reused_allocations = space.reused_allocations.wrapping_add(1);
                Some(extent)
            }
            Self::Paged(space) => {
                let extent = if request.is_block() {
                    space.paged.allocate_block(request)
                } else {
                    space
                        .paged
                        .allocate(request.size().length(), request.page_type())
                }?;
                space.reused_allocations = space.reused_allocations.wrapping_add(1);
                Some(extent)
            }
        }
    }

    /// Returns a reservation to reusable space for `class`.
    ///
    /// The caller passes the same class used to reserve `extent`. For an explicit PAGE type, use
    /// [`Self::return_allocation_with_page_type`].
    pub fn return_allocation(&mut self, extent: Extent, class: AllocationClass) {
        self.return_allocation_with_page_type(extent, class, class.into());
    }

    /// Returns a reservation using its explicit PAGE type.
    ///
    /// The caller passes the same `class` and `page_type` used with
    /// [`Self::allocate_with_page_type`].
    pub fn return_allocation_with_page_type(
        &mut self,
        extent: Extent,
        _class: AllocationClass,
        page_type: PageType,
    ) {
        match self {
            Self::Disabled => {}
            Self::Flat(space) => space.free.free(extent),
            Self::Paged(space) => space.paged.return_allocation(extent, page_type),
        }
    }

    /// Returns the largest reusable run available for `class`.
    ///
    /// Returns zero when reusable allocation is disabled.
    pub fn largest(&self, class: AllocationClass) -> ByteLength {
        match self {
            Self::Disabled => ByteLength::new(0),
            Self::Flat(space) => space.free.largest(),
            Self::Paged(space) => space.paged.largest(class.into()),
        }
    }

    /// Returns the sum of the cached reusable free-list byte totals.
    ///
    /// Returns zero when reusable allocation is disabled. The caller accounts for append
    /// reserves and aggregate reservations separately.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the paged free-list total exceeds [`u64::MAX`].
    pub fn reusable_bytes(&self) -> Result<ByteLength, FormatError> {
        self.admitted_snapshot().reusable_bytes()
    }

    /// Returns reusable extents in ascending address order.
    pub fn reusable_sections(&self) -> impl Iterator<Item = Extent> + '_ {
        self.admitted_snapshot().reusable_sections()
    }

    /// Borrows exact PAGE extents retained as dead, unclassified, or pending padding.
    ///
    /// Returns an empty iterator for flat or disabled strategies. Preserves each recorded range
    /// and kind, with no guaranteed global address order. Excludes discarded returns and retirement
    /// batches held by the caller. Reusable extents are reported by
    /// [`Self::reusable_sections`].
    ///
    /// The allocator remains borrowed while the iterator is used. The caller keeps copied
    /// descriptors associated with that state and establishes source consistency separately.
    ///
    /// # Performance
    ///
    /// Borrows the existing lists and copies one descriptor per entry without allocating,
    /// sorting, merging, or expanding pages.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{Extent, RetainedKind, SessionSpace};
    ///
    /// let fragment = Extent::new(RelativeAddress::new(8), ByteLength::new(16)).unwrap();
    /// let space = SessionSpace::from_persisted(
    ///     Some(FileSpaceStrategy::Page),
    ///     ByteLength::new(1),
    ///     FileSpacePageSize::MIN,
    ///     [(None, fragment)],
    /// ).unwrap();
    /// let mut retained = space.retained_extents();
    /// let entry = retained.next().unwrap();
    /// assert_eq!(entry.extent(), fragment);
    /// assert_eq!(entry.kind(), RetainedKind::Unclassified);
    /// assert!(retained.next().is_none());
    /// assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
    /// ```
    pub fn retained_extents(&self) -> impl Iterator<Item = RetainedExtent> + '_ {
        let paged = match self {
            Self::Paged(space) => Some(&space.paged),
            Self::Disabled | Self::Flat(_) => None,
        };
        paged.into_iter().flat_map(PagedEdit::retained_extents)
    }

    /// Returns reusable extents with extra raw allocations folded back into the snapshot.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn reusable_sections_with_raw(
        &self,
        raw_extents: impl IntoIterator<Item = Extent>,
    ) -> Result<impl Iterator<Item = Extent> + '_, FormatError> {
        self.admitted_snapshot()
            .reusable_sections_with_raw(raw_extents)
    }

    /// Borrows admitted free extents, their classes, and their cached byte totals.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{AllocationClass, Extent, FreeClass, SessionSpace};
    ///
    /// let free = Extent::new(RelativeAddress::new(4_096), ByteLength::new(64)).unwrap();
    /// let mut space = SessionSpace::from_persisted(
    ///     Some(FileSpaceStrategy::FsmAggr),
    ///     ByteLength::new(1),
    ///     FileSpacePageSize::DEFAULT,
    ///     [(None, free)],
    /// )?;
    /// let snapshot = space.admitted_snapshot();
    /// assert_eq!(snapshot.reusable_bytes()?, ByteLength::new(64));
    /// assert_eq!(snapshot.sections().collect::<Vec<_>>(), [(free, FreeClass::Dead)]);
    /// assert_eq!(
    ///     space.allocate(ByteLength::new(32), AllocationClass::Raw),
    ///     Extent::new(free.start(), ByteLength::new(32)),
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn admitted_snapshot(&self) -> AdmittedFreeSnapshot<'_> {
        match self {
            Self::Disabled => AdmittedFreeSnapshot::disabled(),
            Self::Flat(space) => AdmittedFreeSnapshot::flat(&space.free),
            Self::Paged(space) => space.paged.admitted_snapshot(),
        }
    }

    /// Admits freed extents into flat space and retains sub-threshold extents reachable from `eoa`.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_non_persistent_freed(
        &mut self,
        eoa: RelativeAddress,
        aggregates: Option<&ClassicAggregators>,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<(), FormatError> {
        let Self::Flat(space) = self else {
            return Ok(());
        };
        space.record_non_persistent_freed(eoa, aggregates, extents)
    }

    /// Returns the reclaimable trailing run reaching `eoa` across flat free space, tail drops, and unused aggregates.
    pub fn reclaimable_tail(
        &self,
        eoa: RelativeAddress,
        aggregates: Option<&ClassicAggregators>,
    ) -> ReclaimableTail {
        match self {
            Self::Paged(_) => ReclaimableTail {
                start: eoa,
                has_tail_drops: false,
            },
            Self::Disabled => reclaimable_tail(None, eoa, aggregates),
            Self::Flat(space) => reclaimable_tail(Some(space), eoa, aggregates),
        }
    }

    /// Returns the lowest address reachable from `eoa` across flat free space, tail drops, and unused aggregates.
    pub fn reclaimable_tail_start(
        &self,
        eoa: RelativeAddress,
        aggregates: Option<&ClassicAggregators>,
    ) -> RelativeAddress {
        self.reclaimable_tail(eoa, aggregates).start()
    }

    /// Truncates trailing flat space to the reclaimable start, admits surviving interior aggregate spare, and returns the cut address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if resetting an aggregate overflows,
    /// [`FormatError::Internal`] if an aggregate reservation exceeds `eoa`, or
    /// [`FormatError::AllocationFailed`] if reserving free-list capacity fails.
    pub fn truncate_non_persistent_tail(
        &mut self,
        eoa: RelativeAddress,
        aggregates: Option<&mut ClassicAggregators>,
    ) -> Result<RelativeAddress, FormatError> {
        let cut = self.reclaimable_tail_start(eoa, aggregates.as_deref());
        let mut next_aggregates = aggregates.as_deref().copied();
        let released = next_aggregates
            .as_mut()
            .map(|policy| policy.reset(eoa))
            .transpose()
            .map_err(|error| match error {
                AggregationError::OffsetOverflow { offset, length } => {
                    FormatError::OffsetOverflow { offset, length }
                }
                AggregationError::EndOfAllocationTooSmall { .. } => {
                    FormatError::Internal("aggregate reservation exceeds the editor EOA".into())
                }
            })?;
        if let Self::Flat(space) = self {
            let mut interior = [None; 2];
            let mut count = 0usize;
            if let Some(released) = released {
                for class in [AllocationClass::Metadata, AllocationClass::Raw] {
                    if let Some(extent) = released.released(class) {
                        debug_assert!(
                            extent.end() <= cut || extent.start() >= cut,
                            "an aggregate unused span must not straddle the reclaimable tail cut"
                        );
                        if extent.end() <= cut {
                            interior[count] = Some(extent);
                            count += 1;
                        }
                    }
                }
            }
            space.free.reserve_for_frees(count)?;
            space.free.truncate_above(cut);
            space.tail_drops.clear();
            let mut pending = [None; 2];
            let mut pending_count = 0usize;
            for extent in interior.into_iter().take(count).flatten() {
                if extent.len() >= space.threshold {
                    space.free.free(extent);
                } else {
                    pending[pending_count] = Some(extent);
                    pending_count += 1;
                }
            }
            loop {
                let mut merged = false;
                for slot in &mut pending[..pending_count] {
                    if let Some(extent) = *slot
                        && space.free.adjoins(extent)
                    {
                        space.free.free(extent);
                        *slot = None;
                        merged = true;
                    }
                }
                if !merged {
                    break;
                }
            }
        }
        if let (Some(policy), Some(next)) = (aggregates, next_aggregates) {
            *policy = next;
        }
        Ok(cut)
    }

    /// Truncates trailing flat space to the reclaimable start, retains interior aggregate windows, and returns the cut address.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn truncate_non_persistent_tail_retaining_aggregates(
        &mut self,
        eoa: RelativeAddress,
        aggregates: Option<&mut ClassicAggregators>,
    ) -> Result<RelativeAddress, AggregationError> {
        let cut = self.reclaimable_tail_start(eoa, aggregates.as_deref());
        if let Some(policy) = aggregates {
            policy.truncate_tail(eoa, cut)?;
        }
        if let Self::Flat(space) = self {
            space.free.truncate_above(cut);
            space.tail_drops.clear();
        }
        Ok(cut)
    }

    /// Returns the start of the free run reaching `eoa` under this strategy.
    pub fn trailing_run_start(&self, eoa: RelativeAddress) -> RelativeAddress {
        match self {
            Self::Disabled => eoa,
            Self::Flat(space) => list::trailing_run_start([&space.free], eoa),
            Self::Paged(space) => space.paged.trailing_run_start(eoa),
        }
    }

    /// Records an already retired extent under the session's admission policy.
    ///
    /// The caller establishes retirement and persistence ordering. `eoa` and `extent` use stored
    /// addresses. Under disabled strategies, the allocator discards the extent. Under PAGE, the
    /// allocator applies page-class rules and includes pending page padding in the resulting
    /// free-space state.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{
    ///     AllocationClass, Extent, FreeClass, PageType, SessionSpace,
    /// };
    ///
    /// let mut space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::Page), ByteLength::new(64), FileSpacePageSize::DEFAULT,
    /// );
    /// let retired = Extent::new(RelativeAddress::new(8_192), ByteLength::new(128)).unwrap();
    /// space.record_freed(RelativeAddress::new(12_288), retired, FreeClass::Page(PageType::Raw)).unwrap();
    /// assert_eq!(space.allocate(ByteLength::new(128), AllocationClass::Metadata), None);
    /// assert_eq!(space.allocate(ByteLength::new(128), AllocationClass::Raw), Some(retired));
    /// ```
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_freed(
        &mut self,
        eoa: RelativeAddress,
        extent: Extent,
        class: FreeClass,
    ) -> Result<(), FormatError> {
        match self {
            Self::Disabled => Ok(()),
            Self::Flat(space) => {
                if extent.len() >= space.threshold || space.free.adjoins(extent) {
                    space.free.try_free(extent)?;
                }
                Ok(())
            }
            Self::Paged(space) => space
                .paged
                .record_freed(space.threshold, eoa, extent, class),
        }
    }

    /// Records a batch of retired extents under the session's admission policy.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_freed_batch(
        &mut self,
        eoa: RelativeAddress,
        extents: impl IntoIterator<Item = (Extent, FreeClass)>,
    ) -> Result<(), FormatError> {
        match self {
            Self::Disabled => Ok(()),
            Self::Flat(space) => {
                drop(space.free.release_each(
                    space.threshold,
                    extents.into_iter().map(|(extent, _)| (extent, ())),
                )?);
                Ok(())
            }
            Self::Paged(space) => space
                .paged
                .record_freed_batch(space.threshold, eoa, extents),
        }
    }

    /// Builds the flat free-space state that a persisting commit would publish.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn flat_post_free(
        &self,
        eof: RelativeAddress,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<Option<(FreeList, RelativeAddress)>, FormatError> {
        let Self::Flat(space) = self else {
            return Ok(None);
        };
        let mut post = space.free.try_clone()?;
        let eoa = post.release_all(space.threshold, eof, extents)?;
        Ok(Some((post, eoa)))
    }

    /// Adopts the flat free list after its publication succeeds.
    pub fn adopt_flat_post_free(&mut self, post: FreeList) {
        if let Self::Flat(space) = self {
            space.free = post;
            space.tail_drops.clear();
        } else {
            debug_assert!(
                false,
                "a flat post-free state requires a flat session strategy"
            );
        }
    }

    /// Builds the PAGE free-space state that a persisting commit would publish.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn paged_post_free(
        &self,
        eoa: RelativeAddress,
        freed: impl IntoIterator<Item = (Extent, FreeClass)>,
        old_blocks: impl IntoIterator<Item = Extent>,
    ) -> Result<Option<(PagedPostFree, RelativeAddress)>, FormatError> {
        let Self::Paged(space) = self else {
            return Ok(None);
        };
        Ok(Some(space.paged.post_free(
            space.threshold,
            eoa,
            freed,
            old_blocks,
        )?))
    }

    /// Bounds the PAGE section count after adding `extents`, before metadata reservation.
    ///
    /// Includes tracked free space, pending page padding, and dead extents that may form whole
    /// free pages. Counts each aligned interior as one section and typed partial edges separately.
    /// The caller adds a separate bound for reservation effects.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the strategy is not PAGE, or
    /// [`FormatError::ValueTooLargeForPlatform`] if the count exceeds [`usize::MAX`].
    pub fn paged_tail_section_limit(
        &self,
        extents: impl IntoIterator<Item = Extent>,
    ) -> Result<usize, FormatError> {
        let Self::Paged(space) = self else {
            return Err(FormatError::Internal(
                "PAGE persistence requires PAGE session space".into(),
            ));
        };
        space.paged.tail_section_limit(extents)
    }

    /// Plans a metadata reservation and its final PAGE free sections without changing the session.
    ///
    /// With `appended`, reserves `capacity` bytes at `eoa`. Otherwise, reserves only reusable
    /// metadata space and returns `None` if no extent fits. Pending `freed` extents and live
    /// `old_blocks` become free in the planned state but cannot fund the reservation.
    ///
    /// All addresses are relative addresses. The caller passes a page-aligned `eoa` and a nonzero
    /// `capacity`. The result includes page padding, threshold admission, and trailing-page release.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::Extent;
    /// use hdf5_pure_space::__private::FreeClass;
    /// use hdf5_pure_space::__private::ManagerKind;
    /// use hdf5_pure_space::__private::PageType;
    /// use hdf5_pure_space::__private::SessionSpace;
    ///
    /// let mut space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::Page), ByteLength::new(1), FileSpacePageSize::DEFAULT,
    /// );
    /// let durable = Extent::new(RelativeAddress::new(4_096), ByteLength::new(512)).unwrap();
    /// space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), durable);
    /// let freed = [(
    ///     Extent::new(RelativeAddress::new(8_192), ByteLength::new(128)).unwrap(),
    ///     FreeClass::Page(PageType::Meta),
    /// )];
    /// let old_blocks = [Extent::new(RelativeAddress::new(8_448), ByteLength::new(128)).unwrap()];
    /// let limit = space.paged_tail_section_limit(
    ///     freed.iter().map(|&(extent, _)| extent).chain(old_blocks),
    /// )?;
    ///
    /// let reused = space.plan_paged_tail(
    ///     RelativeAddress::new(12_288), &freed, &old_blocks, ByteLength::new(256), false,
    /// )?.unwrap();
    /// assert_eq!(
    ///     reused.allocation,
    ///     Extent::new(RelativeAddress::new(4_096), ByteLength::new(256)).unwrap(),
    /// );
    /// assert_eq!(reused.post.sections()?.metadata(), [
    ///     Extent::new(RelativeAddress::new(4_352), ByteLength::new(256)).unwrap(),
    ///     freed[0].0, old_blocks[0],
    /// ]);
    /// assert!(reused.post.sections()?.metadata().len() <= limit);
    /// assert_eq!(space.paged_sections()?.unwrap().metadata(), [durable]);
    ///
    /// let appended = space.plan_paged_tail(
    ///     RelativeAddress::new(12_288), &freed, &old_blocks, ByteLength::new(256), true,
    /// )?.unwrap();
    /// assert_eq!(
    ///     appended.allocation,
    ///     Extent::new(RelativeAddress::new(12_288), ByteLength::new(256)).unwrap(),
    /// );
    /// assert_eq!(appended.final_eoa, RelativeAddress::new(16_384));
    /// assert_eq!(appended.post.sections()?.metadata().last(),
    ///     Some(&Extent::new(RelativeAddress::new(12_544), ByteLength::new(3_840)).unwrap()));
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the strategy is not PAGE,
    /// [`FormatError::OffsetOverflow`] if the allocation, page boundary, or trailing reserve
    /// exceeds [`u64::MAX`], or [`FormatError::AllocationFailed`] if heap allocation fails.
    pub fn plan_paged_tail(
        &self,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
        capacity: ByteLength,
        appended: bool,
    ) -> Result<Option<PagedTail>, FormatError> {
        let Self::Paged(space) = self else {
            return Err(FormatError::Internal(
                "PAGE persistence requires PAGE session space".into(),
            ));
        };
        space
            .paged
            .plan_tail(space.threshold, eoa, freed, old_blocks, capacity, appended)
    }

    /// Returns `true` when this session is paged and any reusable tail is guaranteed to retain at
    /// least one admitted section.
    pub fn paged_tail_retains_admitted_sections(
        &self,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> bool {
        match self {
            Self::Paged(space) => space.paged.retains_admitted_sections_after_reusable_tail(
                space.threshold,
                eoa,
                freed,
                old_blocks,
            ),
            Self::Disabled | Self::Flat(_) => false,
        }
    }

    /// Plans a reusable metadata block with PAGE placement for its complete capacity.
    ///
    /// Like [`Self::plan_paged_tail`] without appending, but a block smaller than a page stays
    /// within one page, and a block at least one page long starts on a page boundary. Returns
    /// `None` if no durable free extent fits. Pending returns cannot fund the reservation.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the strategy is not PAGE,
    /// [`FormatError::OffsetOverflow`] if address, page-boundary, or trailing-reserve calculations
    /// overflow, or [`FormatError::AllocationFailed`] if heap allocation fails.
    pub fn plan_paged_block_tail(
        &self,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
        capacity: NonZeroByteLength,
    ) -> Result<Option<PagedTail>, FormatError> {
        let Self::Paged(space) = self else {
            return Err(FormatError::Internal(
                "PAGE persistence requires PAGE session space".into(),
            ));
        };
        space.paged.plan_reusable_tail(
            space.threshold,
            eoa,
            freed,
            old_blocks,
            ReservationRequest::new(capacity, AllocationClass::Metadata).for_block(),
        )
    }

    /// Prepares PAGE post-free sections for measurement before sizing an appended reservation.
    ///
    /// The caller passes a page-aligned stored `eoa`. Pending `freed` extents and `old_blocks`
    /// become free only in the proposed state. Use [`PagedAppend::reserve`] after measurement,
    /// and adopt the resulting state after successful publication.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the strategy is not PAGE, or
    /// [`FormatError::OffsetOverflow`] if the next page boundary exceeds [`u64::MAX`], or
    /// [`FormatError::AllocationFailed`] if heap allocation fails.
    pub fn plan_paged_append(
        &self,
        eoa: RelativeAddress,
        freed: &[(Extent, FreeClass)],
        old_blocks: &[Extent],
    ) -> Result<PagedAppend, FormatError> {
        let Self::Paged(space) = self else {
            return Err(FormatError::Internal(
                "PAGE persistence requires PAGE session space".into(),
            ));
        };
        space
            .paged
            .plan_append(space.threshold, eoa, freed, old_blocks)
    }

    /// Adopts PAGE post-free state after its publication succeeds.
    pub fn adopt_paged_post_free(
        &mut self,
        post: PagedPostFree,
        appended_metadata: bool,
        appended_tail: Option<Extent>,
    ) {
        if let Self::Paged(space) = self {
            space
                .paged
                .adopt_post_free(post, appended_metadata, appended_tail);
        } else {
            debug_assert!(
                false,
                "a PAGE post-free state requires a paged session strategy"
            );
        }
    }

    /// Returns the transition required before appending `ty`, or `None` for an unpaged strategy.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the padding ends past [`u64::MAX`].
    pub fn plan_transition(
        &self,
        eoa: RelativeAddress,
        ty: PageType,
    ) -> Result<Option<PageTransition>, FormatError> {
        match self {
            Self::Paged(space) => space.paged.plan_transition(eoa, ty).map(Some),
            Self::Disabled | Self::Flat(_) => Ok(None),
        }
    }

    /// Records a PAGE transition after its padding has been written.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_transition(
        &mut self,
        ty: PageType,
        transition: PageTransition,
    ) -> Result<(), FormatError> {
        if let Self::Paged(space) = self {
            space.paged.record_transition(ty, transition)?;
        }
        Ok(())
    }

    /// Returns PAGE-boundary padding, or `None` for an unpaged or aligned file.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the padding ends past [`u64::MAX`].
    pub fn page_padding(
        &self,
        eoa: RelativeAddress,
    ) -> Result<Option<PageTransition>, FormatError> {
        match self {
            Self::Paged(space) => space.paged.page_padding(eoa),
            Self::Disabled | Self::Flat(_) => Ok(None),
        }
    }

    /// Records PAGE-boundary padding after it has been written.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_page_padding(&mut self, transition: PageTransition) -> Result<(), FormatError> {
        if let Self::Paged(space) = self {
            space.paged.record_page_padding(transition)?;
        }
        Ok(())
    }

    /// Plans an end-of-file allocation from `cursor` under the session's PAGE and sector rules.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ReservationRequest::place_at_eof`].
    pub fn plan_eof_placement(
        &self,
        cursor: RelativeAddress,
        request: ReservationRequest,
    ) -> Result<EofPlacement, FormatError> {
        request.place_at_eof(cursor, self.page_size(), self.paged_tail_type().flatten())
    }

    /// Records the PAGE transition and alignment gap from an end-of-file placement.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_eof_placement(&mut self, placement: EofPlacement) -> Result<(), FormatError> {
        let page_type = placement.request().page_type();
        match self {
            Self::Disabled => Ok(()),
            Self::Flat(_) => {
                if let Some(gap) = placement.alignment_gap() {
                    self.record_eof_alignment_gap(placement.extent().end(), gap, page_type)?;
                }
                Ok(())
            }
            Self::Paged(space) => space.paged.record_eof_placement(
                page_type,
                placement.transition(),
                placement.alignment_gap(),
            ),
        }
    }

    /// Records an alignment gap skipped before an end-of-file allocation.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn record_eof_alignment_gap(
        &mut self,
        eoa: RelativeAddress,
        gap: Extent,
        page_type: PageType,
    ) -> Result<(), FormatError> {
        match self {
            Self::Disabled => Ok(()),
            Self::Flat(_) => self.record_freed(eoa, gap, FreeClass::Dead),
            Self::Paged(_) => self.record_page_padding(PageTransition::Pad {
                extent: gap,
                track_as: Some(page_type),
            }),
        }
    }

    /// Snapshots the allocation state that rollback may restore safely.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn allocation_snapshot(&self) -> Result<SessionSpaceSnapshot, FormatError> {
        Ok(match self {
            Self::Disabled => SessionSpaceSnapshot::Disabled,
            Self::Flat(space) => SessionSpaceSnapshot::Flat(space.free.try_clone()?),
            Self::Paged(space) => SessionSpaceSnapshot::Paged(space.paged.allocation_snapshot()?),
        })
    }

    /// Restores a prior allocation snapshot without rewinding PAGE tail/padding state.
    pub fn restore_allocation(&mut self, snapshot: SessionSpaceSnapshot) {
        match (self, snapshot) {
            (Self::Disabled, SessionSpaceSnapshot::Disabled) => {}
            (Self::Flat(space), SessionSpaceSnapshot::Flat(free)) => space.free = free,
            (Self::Paged(space), SessionSpaceSnapshot::Paged(paged)) => {
                space.paged.restore_allocation(paged);
            }
            _ => debug_assert!(false, "a session allocation snapshot changed strategy"),
        }
    }

    /// Copies the reusable-space state preceding an append.
    ///
    /// For PAGE, includes the tail page type and pending padding. The caller restores this state
    /// through [`Self::restore_append`] after discarding unpublished writes and truncating any
    /// appended bytes.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn append_snapshot(&self) -> Result<SessionAppendSnapshot, FormatError> {
        Ok(match self {
            Self::Disabled => SessionAppendSnapshot::Disabled,
            Self::Flat(space) => SessionAppendSnapshot::Flat(space.free.try_clone()?),
            Self::Paged(space) => SessionAppendSnapshot::Paged(space.paged.append_snapshot()?),
        })
    }

    /// Restores reusable-space state after truncating an unpublished append.
    ///
    /// The caller discards unpublished writes and truncates any appended bytes before restoration.
    /// For PAGE, restores all free lists, their cached totals, the tail page type, and pending
    /// padding. The tracking threshold is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
    /// use hdf5_pure_space::__private::{
    ///     AllocationClass, Extent, ManagerKind, PageTransition, PageType, SessionSpace,
    /// };
    ///
    /// let mut space = SessionSpace::from_strategy(
    ///     Some(FileSpaceStrategy::Page), ByteLength::new(1), FileSpacePageSize::DEFAULT,
    /// );
    /// let free = Extent::new(RelativeAddress::new(4_112), ByteLength::new(100)).unwrap();
    /// space.seed_persisted(Some(ManagerKind::PagedSmallRaw), free);
    /// space.record_transition(PageType::Raw, PageTransition::Unchanged)?;
    /// let snapshot = space.append_snapshot()?;
    /// assert_eq!(
    ///     space.allocate(ByteLength::new(50), AllocationClass::Raw),
    ///     Extent::new(RelativeAddress::new(4_112), ByteLength::new(50)),
    /// );
    /// let padding = space.page_padding(RelativeAddress::new(8_208))?.unwrap();
    /// space.record_page_padding(padding)?;
    /// space.record_transition(PageType::Meta, PageTransition::Unchanged)?;
    /// space.restore_append(snapshot);
    /// assert_eq!(space.reusable_sections().collect::<Vec<_>>(), [free]);
    /// assert_eq!(space.paged_tail_type(), Some(Some(PageType::Raw)));
    /// assert_eq!(space.pending_padding(PageType::Raw), Some([].as_slice()));
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `snapshot` belongs to a different strategy.
    pub fn restore_append(&mut self, snapshot: SessionAppendSnapshot) {
        match (self, snapshot) {
            (Self::Disabled, SessionAppendSnapshot::Disabled) => {}
            (Self::Flat(space), SessionAppendSnapshot::Flat(free)) => space.free = free,
            (Self::Paged(space), SessionAppendSnapshot::Paged(paged)) => {
                space.paged.restore_append(paged);
            }
            _ => debug_assert!(false, "a session append snapshot changed strategy"),
        }
    }

    /// Returns the PAGE tail type and pending padding lengths when this session is paged.
    pub fn paged_padding_snapshot(&self) -> Option<PagedPaddingSnapshot> {
        match self {
            Self::Paged(space) => Some(space.paged.padding_snapshot()),
            Self::Disabled | Self::Flat(_) => None,
        }
    }

    /// Restores the PAGE tail type and truncates pending padding from `snapshot`.
    pub fn restore_paged_padding(&mut self, snapshot: PagedPaddingSnapshot) {
        match self {
            Self::Paged(space) => space.paged.restore_padding(snapshot),
            Self::Disabled | Self::Flat(_) => {
                debug_assert!(false, "a PAGE padding snapshot requires a PAGE strategy");
            }
        }
    }

    /// Returns PAGE section state when this session is paged.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn paged_sections(&self) -> Result<Option<PagedSections>, FormatError> {
        match self {
            Self::Paged(space) => space.paged.sections().map(Some),
            Self::Disabled | Self::Flat(_) => Ok(None),
        }
    }

    /// Returns the established PAGE tail type when this session is paged.
    ///
    /// The outer `Option` distinguishes a non-PAGE strategy. The inner value is `None` until the
    /// session establishes a tail page type.
    pub fn paged_tail_type(&self) -> Option<Option<PageType>> {
        match self {
            Self::Paged(space) => Some(space.paged.tail_type()),
            Self::Disabled | Self::Flat(_) => None,
        }
    }

    /// Returns pending PAGE padding for `ty` when this session is paged.
    pub fn pending_padding(&self, ty: PageType) -> Option<&[Extent]> {
        match self {
            Self::Paged(space) => Some(space.paged.pending_padding(ty)),
            Self::Disabled | Self::Flat(_) => None,
        }
    }

    /// Returns the first tracked free extent that overlaps `extent`.
    pub fn overlapping_tracked(&self, extent: Extent) -> Option<Extent> {
        match self {
            Self::Disabled => None,
            Self::Flat(space) => space
                .free
                .overlapping(extent)
                .or_else(|| space.tail_drops.overlapping(extent)),
            Self::Paged(space) => space.paged.overlapping_tracked(extent),
        }
    }
}

fn reclaimable_tail(
    flat: Option<&FlatSpace>,
    eoa: RelativeAddress,
    aggregates: Option<&ClassicAggregators>,
) -> ReclaimableTail {
    let mut unused = aggregate_unused_spans(aggregates);
    let mut cursor = eoa;
    let mut has_tail_drops = false;
    loop {
        let before = cursor;
        for slot in &mut unused {
            if let Some(extent) = *slot
                && extent.end() == cursor
            {
                cursor = extent.start();
                *slot = None;
            }
        }
        if let Some(space) = flat {
            if let Some(extent) = space.tail_drops.extent_ending_at(cursor) {
                cursor = extent.start();
                has_tail_drops = true;
            }
            if let Some(extent) = space.free.extent_ending_at(cursor) {
                cursor = extent.start();
            }
        }
        if cursor == before {
            return ReclaimableTail {
                start: cursor,
                has_tail_drops,
            };
        }
    }
}

fn aggregate_unused_spans(aggregates: Option<&ClassicAggregators>) -> [Option<Extent>; 2] {
    aggregates.map_or([None; 2], |policy| {
        [
            policy.unused(AllocationClass::Metadata),
            policy.unused(AllocationClass::Raw),
        ]
    })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None)]
    #[case::flat(FileSpaceStrategy::FsmAggr)]
    #[case::page(FileSpaceStrategy::Page)]
    fn append_snapshot_restores_the_session_strategy_state(#[case] strategy: FileSpaceStrategy) {
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let original = Extent::new(RelativeAddress::new(4_112), ByteLength::new(100)).unwrap();
        space.seed_persisted(Some(ManagerKind::PagedSmallRaw), original);
        space
            .record_transition(PageType::Raw, PageTransition::Unchanged)
            .unwrap();
        let snapshot = space.append_snapshot().unwrap();
        let prior = space.reusable_sections().collect::<Vec<_>>();
        let tail = space.paged_tail_type();
        let allocated = space.allocate(ByteLength::new(50), AllocationClass::Raw);
        assert_eq!(
            allocated,
            if strategy == FileSpaceStrategy::None {
                None
            } else {
                Extent::new(RelativeAddress::new(4_112), ByteLength::new(50))
            }
        );
        if let Some(transition) = space.page_padding(RelativeAddress::new(8_208)).unwrap() {
            space.record_page_padding(transition).unwrap();
        }
        space
            .record_transition(PageType::Meta, PageTransition::Unchanged)
            .unwrap();
        space.restore_append(snapshot);
        assert_eq!(space.reusable_sections().collect::<Vec<_>>(), prior);
        assert_eq!(space.paged_tail_type(), tail);
        assert_eq!(
            space.pending_padding(PageType::Raw),
            if strategy == FileSpaceStrategy::Page {
                Some([].as_slice())
            } else {
                None
            }
        );
        assert_eq!(
            space.pending_padding(PageType::Meta),
            if strategy == FileSpaceStrategy::Page {
                Some([].as_slice())
            } else {
                None
            }
        );
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None)]
    #[case::flat(FileSpaceStrategy::FsmAggr)]
    fn paged_padding_snapshot_returns_none_for_disabled_and_flat_strategies(
        #[case] strategy: FileSpaceStrategy,
    ) {
        let space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        assert_eq!(space.paged_padding_snapshot(), None);
    }

    #[test]
    fn paged_padding_snapshot_restores_tail_type_and_pending_padding() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let free = Extent::new(RelativeAddress::new(4_112), ByteLength::new(100)).unwrap();
        space.seed_persisted(Some(ManagerKind::PagedSmallRaw), free);
        space
            .record_transition(PageType::Raw, PageTransition::Unchanged)
            .unwrap();

        let snapshot = space.paged_padding_snapshot().unwrap();
        let transition = space
            .page_padding(RelativeAddress::new(8_208))
            .unwrap()
            .unwrap();
        space.record_page_padding(transition).unwrap();
        space
            .record_transition(PageType::Meta, PageTransition::Unchanged)
            .unwrap();
        space.restore_paged_padding(snapshot);

        assert_eq!(space.reusable_sections().collect::<Vec<_>>(), [free]);
        assert_eq!(space.paged_tail_type(), Some(Some(PageType::Raw)));
        assert_eq!(space.pending_padding(PageType::Raw), Some([].as_slice()));
        assert_eq!(space.pending_padding(PageType::Meta), Some([].as_slice()));
    }

    #[test]
    fn flat_mutations_update_and_restore_cached_total() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(50),
            FileSpacePageSize::DEFAULT,
        );
        let total = |space: &SessionSpace| {
            let SessionSpace::Flat(flat) = space else {
                panic!("expected flat space");
            };
            flat.free.total_bytes()
        };
        space.seed_persisted(
            None,
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
        );
        space.seed_persisted(
            None,
            Extent::new(RelativeAddress::new(300), ByteLength::new(60)).unwrap(),
        );
        assert_eq!(total(&space), ByteLength::new(160));
        let snapshot = space.allocation_snapshot().unwrap();
        let allocation = space
            .allocate(ByteLength::new(40), AllocationClass::Raw)
            .unwrap();
        assert_eq!(
            allocation,
            Extent::new(RelativeAddress::new(300), ByteLength::new(40)).unwrap()
        );
        assert_eq!(total(&space), ByteLength::new(120));
        space.return_allocation(allocation, AllocationClass::Raw);
        assert_eq!(total(&space), ByteLength::new(160));
        let (post, eoa) = space
            .flat_post_free(
                RelativeAddress::new(1_000),
                [
                    Extent::new(RelativeAddress::new(500), ByteLength::new(30)).unwrap(),
                    Extent::new(RelativeAddress::new(550), ByteLength::new(100)).unwrap(),
                ],
            )
            .unwrap()
            .unwrap();
        assert_eq!(eoa, RelativeAddress::new(1_000));
        assert_eq!(post.total_bytes(), ByteLength::new(260));
        assert_eq!(total(&space), ByteLength::new(160));
        space.adopt_flat_post_free(post);
        assert_eq!(total(&space), ByteLength::new(260));
        space.restore_allocation(snapshot);
        assert_eq!(total(&space), ByteLength::new(160));
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            [
                Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
                Extent::new(RelativeAddress::new(300), ByteLength::new(60)).unwrap()
            ]
        );
        space
            .record_non_persistent_freed(
                RelativeAddress::new(1_000),
                None,
                [Extent::new(RelativeAddress::new(900), ByteLength::new(100)).unwrap()],
            )
            .unwrap();
        assert_eq!(total(&space), ByteLength::new(260));
        assert_eq!(
            space
                .truncate_non_persistent_tail(RelativeAddress::new(1_000), None)
                .unwrap(),
            RelativeAddress::new(900)
        );
        assert_eq!(total(&space), ByteLength::new(160));
    }

    #[test]
    fn flat_limit_allocation_retains_remainders_below_threshold() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(50),
            FileSpacePageSize::DEFAULT,
        );
        space.seed_persisted(
            None,
            Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
        );
        space.seed_persisted(
            None,
            Extent::new(RelativeAddress::new(300), ByteLength::new(60)).unwrap(),
        );
        assert_eq!(
            space.allocate_flat_below(ByteLength::new(40), RelativeAddress::new(340)),
            Extent::new(RelativeAddress::new(300), ByteLength::new(40))
        );
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            [
                Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
                Extent::new(RelativeAddress::new(340), ByteLength::new(20)).unwrap()
            ]
        );
        space.return_allocation(
            Extent::new(RelativeAddress::new(300), ByteLength::new(40)).unwrap(),
            AllocationClass::Metadata,
        );
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            [
                Extent::new(RelativeAddress::new(100), ByteLength::new(100)).unwrap(),
                Extent::new(RelativeAddress::new(300), ByteLength::new(60)).unwrap()
            ]
        );
    }

    #[rstest]
    #[case::below_threshold(32, false, 0)]
    #[case::at_threshold(64, false, 64)]
    #[case::above_threshold(128, false, 128)]
    #[case::merges_below_threshold(32, true, 48)]
    fn recorded_frees_obey_strategy_threshold_and_raw_page_class(
        #[case] len: u64,
        #[case] neighbor: bool,
        #[case] expected: u64,
        #[values(
            FileSpaceStrategy::FsmAggr,
            FileSpaceStrategy::Page,
            FileSpaceStrategy::Aggr,
            FileSpaceStrategy::None
        )]
        strategy: FileSpaceStrategy,
    ) {
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(64),
            FileSpacePageSize::DEFAULT,
        );
        let start = 8192;
        if neighbor {
            space.seed_persisted(
                Some(ManagerKind::PagedSmallRaw),
                Extent::new(RelativeAddress::new(start), ByteLength::new(16)).unwrap(),
            );
        }
        space.finish_seed().unwrap();
        let extent = Extent::new(
            RelativeAddress::new(start + if neighbor { 16 } else { 0 }),
            ByteLength::new(len),
        )
        .unwrap();
        space
            .record_freed(extent.end(), extent, FreeClass::Page(PageType::Raw))
            .unwrap();
        let expected = if space.is_enabled() { expected } else { 0 };
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(expected));
        if space.is_paged() {
            assert_eq!(
                space.allocate(ByteLength::new(1), AllocationClass::Metadata),
                None
            );
        }
        if expected > 0 {
            assert_eq!(
                space.allocate(ByteLength::new(expected), AllocationClass::Raw),
                Extent::new(RelativeAddress::new(start), ByteLength::new(expected))
            );
        } else {
            assert_eq!(
                space.allocate(ByteLength::new(1), AllocationClass::Raw),
                None
            );
        }
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
    }

    #[rstest]
    #[case::disabled(Some(FileSpaceStrategy::None))]
    #[case::paged(Some(FileSpaceStrategy::Page))]
    fn flat_limit_allocation_preserves_other_strategies(
        #[case] strategy: Option<FileSpaceStrategy>,
    ) {
        let mut space =
            SessionSpace::from_strategy(strategy, ByteLength::new(1), FileSpacePageSize::DEFAULT);
        space.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            Extent::new(RelativeAddress::new(4_112), ByteLength::new(128)).unwrap(),
        );
        space.finish_seed().unwrap();
        let before = space.reusable_sections().collect::<Vec<_>>();
        assert_eq!(
            space.allocate_flat_below(ByteLength::new(64), RelativeAddress::new(4_176)),
            None
        );
        assert_eq!(space.reusable_sections().collect::<Vec<_>>(), before);
    }

    #[rstest]
    #[case::small_aligned(0, -1, FreeClass::Page(PageType::Meta))]
    #[case::exact_page(0, 0, FreeClass::Dead)]
    #[case::large_aligned(0, 1, FreeClass::Dead)]
    #[case::large_unaligned(1, 1, FreeClass::Page(PageType::Meta))]
    fn object_header_chunks_retain_their_allocation_class(
        #[values(512, 4_096, 8_192)] page_size: u64,
        #[case] offset: u64,
        #[case] length_delta: i64,
        #[case] expected: FreeClass,
    ) {
        let space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::try_from(page_size).unwrap(),
        );
        assert_eq!(
            space.object_header_free_class(
                RelativeAddress::new(2 * page_size + offset),
                ByteLength::new(page_size.checked_add_signed(length_delta).unwrap())
            ),
            expected,
        );
    }

    #[rstest]
    fn unpaged_object_header_chunks_remain_metadata(
        #[values(
            None,
            Some(FileSpaceStrategy::FsmAggr),
            Some(FileSpaceStrategy::Aggr),
            Some(FileSpaceStrategy::None)
        )]
        strategy: Option<FileSpaceStrategy>,
    ) {
        let space =
            SessionSpace::from_strategy(strategy, ByteLength::new(1), FileSpacePageSize::DEFAULT);
        assert_eq!(
            space.object_header_free_class(RelativeAddress::new(4_096), ByteLength::new(8_193)),
            FreeClass::Page(PageType::Meta)
        );
    }

    #[rstest]
    #[case::metadata(AllocationClass::Metadata, ManagerKind::PagedSmallMetadata, 4_112)]
    #[case::raw(AllocationClass::Raw, ManagerKind::PagedSmallRaw, 8_208)]
    fn allocation_intent_selects_the_matching_persisted_page(
        #[case] class: AllocationClass,
        #[case] manager: ManagerKind,
        #[case] address: u64,
    ) {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            Extent::new(RelativeAddress::new(4_112), ByteLength::new(128)).unwrap(),
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallRaw),
            Extent::new(RelativeAddress::new(8_208), ByteLength::new(256)).unwrap(),
        );
        space.finish_seed().unwrap();
        let expected = Extent::new(RelativeAddress::new(address), ByteLength::new(64)).unwrap();
        assert_eq!(space.allocate(ByteLength::new(64), class), Some(expected));
        space.return_allocation(expected, class);
        assert_eq!(
            space.largest(class),
            ByteLength::new(if manager == ManagerKind::PagedSmallMetadata {
                128
            } else {
                256
            })
        );
        assert_eq!(space.allocate(ByteLength::new(64), class), Some(expected));
    }

    #[test]
    fn metadata_array_index_retains_metadata_intent_on_a_raw_page() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            Extent::new(RelativeAddress::new(4_112), ByteLength::new(128)).unwrap(),
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallRaw),
            Extent::new(RelativeAddress::new(8_208), ByteLength::new(256)).unwrap(),
        );
        space.finish_seed().unwrap();
        let snapshot = space.allocation_snapshot().unwrap();
        let index = space
            .allocate_with_page_type(
                ByteLength::new(64),
                AllocationClass::Metadata,
                PageType::Raw,
            )
            .unwrap();
        assert_eq!(
            index,
            Extent::new(RelativeAddress::new(8_208), ByteLength::new(64)).unwrap()
        );
        space.return_allocation_with_page_type(index, AllocationClass::Metadata, PageType::Raw);
        assert_eq!(
            space.allocate(ByteLength::new(64), AllocationClass::Raw),
            Some(index)
        );
        space.restore_allocation(snapshot);
        assert_eq!(
            space.allocate(ByteLength::new(64), AllocationClass::Raw),
            Some(index)
        );
        assert_eq!(
            space.allocate(ByteLength::new(64), AllocationClass::Metadata),
            Some(Extent::new(RelativeAddress::new(4_112), ByteLength::new(64)).unwrap())
        );
    }

    const THRESHOLD: u64 = 17;

    #[test]
    fn fsm_aggr_constructs_flat_space() {
        let space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(THRESHOLD),
            FileSpacePageSize::DEFAULT,
        );
        let SessionSpace::Flat(flat) = space else {
            panic!("FSM_AGGR must construct flat reusable space");
        };
        assert_eq!(flat.threshold, ByteLength::new(THRESHOLD));
    }

    #[test]
    fn page_constructs_paged_space() {
        let page_size = FileSpacePageSize::try_from(8192).unwrap();
        let space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(THRESHOLD),
            page_size,
        );
        let SessionSpace::Paged(paged) = space else {
            panic!("PAGE must construct paged reusable space");
        };
        assert_eq!(paged.threshold, ByteLength::new(THRESHOLD));
        assert_eq!(paged.paged.page_size(), page_size);
    }

    #[test]
    fn aggr_constructs_disabled_space() {
        assert!(matches!(
            SessionSpace::from_strategy(
                Some(FileSpaceStrategy::Aggr),
                ByteLength::new(THRESHOLD),
                FileSpacePageSize::DEFAULT,
            ),
            SessionSpace::Disabled
        ));
    }

    #[test]
    fn none_constructs_disabled_space() {
        assert!(matches!(
            SessionSpace::from_strategy(
                Some(FileSpaceStrategy::None),
                ByteLength::new(THRESHOLD),
                FileSpacePageSize::DEFAULT,
            ),
            SessionSpace::Disabled
        ));
    }

    #[test]
    fn unreadable_strategy_constructs_disabled_space() {
        assert!(matches!(
            SessionSpace::from_strategy(
                None,
                ByteLength::new(THRESHOLD),
                FileSpacePageSize::DEFAULT
            ),
            SessionSpace::Disabled
        ));
    }

    #[test]
    fn reused_allocations_counter_tracks_direct_and_batched_allocations() {
        let mut flat = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        assert_eq!(flat.reused_allocations(), 0);
        let first = Extent::new(RelativeAddress::new(512), ByteLength::new(128)).unwrap();
        let second = Extent::new(RelativeAddress::new(1_024), ByteLength::new(128)).unwrap();
        flat.record_freed_batch(
            second.end(),
            [(first, FreeClass::Dead), (second, FreeClass::Dead)],
        )
        .unwrap();
        assert_eq!(flat.reused_allocations(), 0);

        assert_eq!(
            flat.allocate(ByteLength::new(512), AllocationClass::Raw),
            None
        );
        assert_eq!(flat.reused_allocations(), 0);

        assert!(
            flat.allocate(ByteLength::new(32), AllocationClass::Raw)
                .is_some()
        );
        assert_eq!(flat.reused_allocations(), 1);

        assert!(
            flat.allocate_flat_below(ByteLength::new(32), RelativeAddress::new(1_024))
                .is_some()
        );
        assert_eq!(flat.reused_allocations(), 2);

        let mut batch = flat.reservation_batch(2);
        let req = ReservationRequest::new(
            NonZeroByteLength::new(32).unwrap(),
            AllocationClass::Metadata,
        );
        assert!(batch.reserve(req).is_some());
        assert!(batch.reserve(req).is_some());
        batch.finish();
        assert_eq!(flat.reused_allocations(), 4);

        let page_size = FileSpacePageSize::DEFAULT;
        let page = page_size.get();
        let mut paged = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            page_size,
        );
        paged.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            Extent::new(RelativeAddress::new(page), ByteLength::new(256)).unwrap(),
        );
        paged.finish_seed().unwrap();
        assert_eq!(paged.reused_allocations(), 0);
        assert!(
            paged
                .allocate(ByteLength::new(64), AllocationClass::Metadata)
                .is_some()
        );
        assert_eq!(paged.reused_allocations(), 1);
        let mut batch = paged.reservation_batch(2);
        assert!(batch.reserve(req).is_some());
        batch.finish();
        assert_eq!(paged.reused_allocations(), 2);
    }

    #[test]
    fn record_freed_batch_coalesces_flat_extents_and_retains_trailing_paged_pages() {
        let mut flat = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(64),
            FileSpacePageSize::DEFAULT,
        );
        let first = Extent::new(RelativeAddress::new(512), ByteLength::new(64)).unwrap();
        let second = Extent::new(first.end(), ByteLength::new(32)).unwrap();
        flat.record_freed_batch(
            second.end(),
            [(first, FreeClass::Dead), (second, FreeClass::Dead)],
        )
        .unwrap();
        assert_eq!(
            flat.reusable_sections().collect::<Vec<_>>(),
            [Extent::new(first.start(), ByteLength::new(96)).unwrap()]
        );

        let page_size = FileSpacePageSize::DEFAULT;
        let page = page_size.get();
        let mut paged = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            page_size,
        );
        let trailing_first =
            Extent::new(RelativeAddress::new(page), ByteLength::new(page / 2)).unwrap();
        let trailing_second = Extent::new(trailing_first.end(), ByteLength::new(page / 2)).unwrap();
        let eoa = trailing_second.end();
        paged
            .record_freed_batch(
                eoa,
                [
                    (trailing_first, FreeClass::Page(PageType::Meta)),
                    (trailing_second, FreeClass::Page(PageType::Raw)),
                ],
            )
            .unwrap();
        assert_eq!(
            paged.paged_sections().unwrap().unwrap().raw(),
            [Extent::new(RelativeAddress::new(page), ByteLength::new(page)).unwrap()]
        );
        assert_eq!(paged.trailing_run_start(eoa), RelativeAddress::new(page));
    }

    #[test]
    fn paged_record_freed_matches_record_freed_batch_for_trailing_page_reclamation() {
        let page_size = FileSpacePageSize::DEFAULT;
        let page = page_size.get();
        let threshold = ByteLength::new(3 * page);
        let eoa = RelativeAddress::new(3 * page);
        let durable_meta = Extent::new(RelativeAddress::new(page), ByteLength::new(512)).unwrap();
        let trailing_head =
            Extent::new(RelativeAddress::new(2 * page), ByteLength::new(page - 100)).unwrap();
        let trailing_tail =
            Extent::new(RelativeAddress::new(3 * page - 100), ByteLength::new(100)).unwrap();
        let trailing_page =
            Extent::new(RelativeAddress::new(2 * page), ByteLength::new(page)).unwrap();
        let persisted = [
            (Some(ManagerKind::PagedSmallMetadata), durable_meta),
            (Some(ManagerKind::PagedSmallRaw), trailing_head),
        ];

        let mut single = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            threshold,
            page_size,
            persisted,
        )
        .unwrap();
        let mut batch = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            threshold,
            page_size,
            persisted,
        )
        .unwrap();

        single
            .record_freed(eoa, trailing_tail, FreeClass::Page(PageType::Raw))
            .unwrap();
        batch
            .record_freed_batch(eoa, [(trailing_tail, FreeClass::Page(PageType::Raw))])
            .unwrap();

        assert_eq!(
            single.reusable_bytes().unwrap(),
            ByteLength::new(512 + page)
        );
        assert_eq!(single.reusable_bytes(), batch.reusable_bytes());
        assert_eq!(
            single.paged_sections().unwrap().unwrap().metadata(),
            [durable_meta]
        );
        assert_eq!(
            single.paged_sections().unwrap().unwrap().raw(),
            [trailing_page]
        );
        assert_eq!(
            single.paged_sections().unwrap().unwrap().metadata(),
            batch.paged_sections().unwrap().unwrap().metadata()
        );
        assert_eq!(
            single.paged_sections().unwrap().unwrap().raw(),
            batch.paged_sections().unwrap().unwrap().raw()
        );
        assert_eq!(
            single.trailing_run_start(eoa),
            RelativeAddress::new(2 * page)
        );
        assert_eq!(
            single.trailing_run_start(eoa),
            batch.trailing_run_start(eoa)
        );

        let single_append = single.plan_paged_append(eoa, &[], &[]).unwrap();
        let batch_append = batch.plan_paged_append(eoa, &[], &[]).unwrap();
        assert_eq!(
            single_append.admitted_snapshot().reusable_bytes().unwrap(),
            ByteLength::new(512 + page)
        );
        assert_eq!(
            single_append
                .admitted_snapshot()
                .sections()
                .collect::<Vec<_>>(),
            [
                (durable_meta, FreeClass::Page(PageType::Meta)),
                (trailing_page, FreeClass::Page(PageType::Raw)),
            ]
        );
        assert_eq!(
            single_append
                .admitted_snapshot()
                .sections()
                .collect::<Vec<_>>(),
            batch_append
                .admitted_snapshot()
                .sections()
                .collect::<Vec<_>>()
        );

        let single_tail = single
            .plan_paged_tail(eoa, &[], &[], ByteLength::new(256), false)
            .unwrap()
            .unwrap();
        let batch_tail = batch
            .plan_paged_tail(eoa, &[], &[], ByteLength::new(256), false)
            .unwrap()
            .unwrap();
        assert_eq!(single_tail.final_eoa, RelativeAddress::new(2 * page));
        assert_eq!(single_tail.final_eoa, batch_tail.final_eoa);
        assert_eq!(single_tail.post.sections().unwrap().raw(), []);
        assert_eq!(
            single_tail.post.sections().unwrap().metadata(),
            [Extent::new(RelativeAddress::new(page + 256), ByteLength::new(256)).unwrap()]
        );
        assert_eq!(
            single_tail.post.sections().unwrap().raw(),
            batch_tail.post.sections().unwrap().raw()
        );
        assert_eq!(
            single_tail.post.sections().unwrap().metadata(),
            batch_tail.post.sections().unwrap().metadata()
        );
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None)]
    #[case::flat(FileSpaceStrategy::FsmAggr)]
    #[case::page(FileSpaceStrategy::Page)]
    fn session_space_overlap_query_covers_tracked_extents(#[case] strategy: FileSpaceStrategy) {
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let tracked = Extent::new(RelativeAddress::new(4_160), ByteLength::new(128)).unwrap();
        let disjoint = Extent::new(RelativeAddress::new(12_352), ByteLength::new(32)).unwrap();
        space.seed_persisted(Some(ManagerKind::PagedSmallRaw), tracked);

        if strategy == FileSpaceStrategy::None {
            assert_eq!(space.overlapping_tracked(tracked), None);
        } else {
            assert_eq!(
                space.overlapping_tracked(
                    Extent::new(RelativeAddress::new(4_200), ByteLength::new(16)).unwrap()
                ),
                Some(tracked)
            );
            assert_eq!(space.overlapping_tracked(tracked), Some(tracked));
            assert_eq!(space.overlapping_tracked(disjoint), None);
        }
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None, 4_096, 64)]
    #[case::flat_single_sector(FileSpaceStrategy::FsmAggr, 4_096, 64)]
    #[case::flat_oversized(FileSpaceStrategy::FsmAggr, 4_096, 600)]
    #[case::page_single_sector_own(FileSpaceStrategy::Page, 4_096, 64)]
    #[case::page_oversized_own(FileSpaceStrategy::Page, 4_096, 600)]
    #[case::page_512_cross_type_claim(FileSpaceStrategy::Page, 512, 600)]
    fn session_space_peek_request_matches_allocate_request_without_mutating(
        #[case] strategy: FileSpaceStrategy,
        #[case] page_bytes: u64,
        #[case] size: u64,
    ) {
        let page_size = FileSpacePageSize::try_from(page_bytes).unwrap();
        let mut space = SessionSpace::from_strategy(Some(strategy), ByteLength::new(1), page_size);
        let seeded_meta =
            Extent::new(RelativeAddress::new(page_bytes), ByteLength::new(700)).unwrap();
        let seeded_raw = Extent::new(
            RelativeAddress::new(4 * page_bytes),
            ByteLength::new(2 * page_bytes),
        )
        .unwrap();
        if page_bytes >= 700 {
            space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), seeded_meta);
        }
        space.seed_persisted(Some(ManagerKind::PagedSmallRaw), seeded_raw);
        let before_sections: Vec<_> = space.reusable_sections().collect();
        let before_reused = space.reused_allocations();

        let req = ReservationRequest::new(
            NonZeroByteLength::new(size).unwrap(),
            AllocationClass::Metadata,
        )
        .within_physical_sector(BaseAddress::ZERO);
        let peeked = space.peek_request(req);
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            before_sections
        );
        assert_eq!(space.reused_allocations(), before_reused);
        let allocated = space.allocate_request(req);
        assert_eq!(peeked, allocated);
        if strategy == FileSpaceStrategy::None {
            assert_eq!(allocated, None);
        } else {
            assert!(allocated.is_some());
        }
    }

    #[test]
    fn sub_threshold_tail_extents_across_interior_aggregate_window_reclaim_together() {
        let mut aggregates = ClassicAggregators::new();
        let raw_alloc = aggregates
            .allocate(
                RelativeAddress::new(10_000),
                NonZeroByteLength::new(2_000).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(
            aggregates.unused(AllocationClass::Raw),
            Extent::new(RelativeAddress::new(12_000), ByteLength::new(48))
        );
        let meta_alloc = aggregates
            .allocate(
                raw_alloc.end_of_allocation(),
                NonZeroByteLength::new(3_000).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let eoa = meta_alloc.end_of_allocation();
        assert_eq!(eoa, RelativeAddress::new(15_048));

        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        let upper_sub = Extent::new(RelativeAddress::new(12_048), ByteLength::new(3_000)).unwrap();
        let lower_sub = Extent::new(RelativeAddress::new(10_000), ByteLength::new(2_000)).unwrap();
        let interior_drop = Extent::new(RelativeAddress::new(1_000), ByteLength::new(500)).unwrap();

        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [upper_sub])
            .unwrap();
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
        assert_eq!(
            space.reclaimable_tail_start(eoa, Some(&aggregates)),
            RelativeAddress::new(12_000)
        );
        assert_eq!(space.overlapping_tracked(upper_sub), Some(upper_sub));
        assert_eq!(
            space.overlapping_tracked(
                Extent::new(RelativeAddress::new(13_000), ByteLength::new(16)).unwrap()
            ),
            Some(upper_sub)
        );

        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [lower_sub, interior_drop])
            .unwrap();
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
        assert_eq!(
            space.reclaimable_tail_start(eoa, Some(&aggregates)),
            RelativeAddress::new(10_000)
        );
        assert_eq!(space.overlapping_tracked(lower_sub), Some(lower_sub));
        assert_eq!(space.overlapping_tracked(interior_drop), None);

        let cut = space
            .truncate_non_persistent_tail(eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(10_000));
        assert_eq!(aggregates, ClassicAggregators::new());
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
        assert_eq!(space.overlapping_tracked(upper_sub), None);
        assert_eq!(space.overlapping_tracked(lower_sub), None);
    }

    #[test]
    fn interior_sub_threshold_aggregate_window_below_tracked_tail_reclaims_consistently() {
        let mut aggregates = ClassicAggregators::new();
        let raw_alloc = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(148).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(raw_alloc.end_of_allocation(), RelativeAddress::new(2_148));
        assert_eq!(
            aggregates.unused(AllocationClass::Raw),
            Extent::new(RelativeAddress::new(248), ByteLength::new(1_900))
        );
        let eoa = RelativeAddress::new(10_000);
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        let sub_mid = Extent::new(RelativeAddress::new(2_148), ByteLength::new(1_000)).unwrap();
        let tracked_top = Extent::new(RelativeAddress::new(3_148), ByteLength::new(6_852)).unwrap();

        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [tracked_top])
            .unwrap();
        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [sub_mid])
            .unwrap();
        assert_eq!(
            space.reclaimable_tail_start(eoa, Some(&aggregates)),
            RelativeAddress::new(248)
        );
        let cut = space
            .truncate_non_persistent_tail(eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(248));
        assert_eq!(aggregates, ClassicAggregators::new());
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
    }

    #[test]
    fn truncate_non_persistent_tail_admits_surviving_interior_aggregate_spare() {
        let mut aggregates = ClassicAggregators::new();
        let meta = aggregates
            .allocate(
                RelativeAddress::new(1_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let raw = aggregates
            .allocate(
                meta.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let eoa = raw.end_of_allocation();
        let interior_meta = aggregates.unused(AllocationClass::Metadata).unwrap();

        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        assert_eq!(
            space.reclaimable_tail_start(eoa, Some(&aggregates)),
            RelativeAddress::new(3_112)
        );
        let cut = space
            .truncate_non_persistent_tail(eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(3_112));
        assert_eq!(aggregates, ClassicAggregators::new());
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            [interior_meta]
        );
    }

    #[test]
    fn truncate_non_persistent_tail_merges_sub_threshold_interior_aggregate_spare() {
        let mut aggregates = ClassicAggregators::new();
        let meta = aggregates
            .allocate(
                RelativeAddress::new(1_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let interior_meta = aggregates.unused(AllocationClass::Metadata).unwrap();
        let threshold = ByteLength::new(interior_meta.len().get() + 64);
        let adjoining = Extent::new(meta.end_of_allocation(), threshold).unwrap();
        let raw = aggregates
            .allocate(
                adjoining.end(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let eoa = raw.end_of_allocation();

        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            threshold,
            FileSpacePageSize::DEFAULT,
        );
        space.record_freed(eoa, adjoining, FreeClass::Dead).unwrap();
        let cut = space
            .truncate_non_persistent_tail(eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(adjoining.end().get() + 64));
        assert_eq!(aggregates, ClassicAggregators::new());
        assert_eq!(
            space.reusable_sections().collect::<Vec<_>>(),
            [interior_meta.enclosing(adjoining)]
        );
    }

    #[rstest]
    #[case::disabled_no_aggr(FileSpaceStrategy::None, false, 10_000)]
    #[case::aggr_tail_release(FileSpaceStrategy::Aggr, true, 8_064)]
    #[case::paged_noop(FileSpaceStrategy::Page, false, 10_000)]
    fn non_flat_strategies_preserve_tail_semantics(
        #[case] strategy: FileSpaceStrategy,
        #[case] with_aggr: bool,
        #[case] expected_cut: u64,
    ) {
        let mut aggregates = ClassicAggregators::new();
        let eoa = if with_aggr {
            aggregates
                .allocate(
                    RelativeAddress::new(8_000),
                    NonZeroByteLength::new(64).unwrap(),
                    AllocationClass::Raw,
                )
                .unwrap()
                .end_of_allocation()
        } else {
            RelativeAddress::new(10_000)
        };
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let freed = Extent::new(RelativeAddress::new(7_000), ByteLength::new(1_000)).unwrap();
        let aggr_ref = with_aggr.then_some(&aggregates);
        space
            .record_non_persistent_freed(eoa, aggr_ref, [freed])
            .unwrap();
        assert_eq!(
            space.reclaimable_tail_start(eoa, aggr_ref),
            RelativeAddress::new(expected_cut)
        );
        let cut = space
            .truncate_non_persistent_tail(eoa, with_aggr.then_some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(expected_cut));
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
    }

    #[test]
    fn reclaimable_tail_reports_tail_drops_only_when_sub_threshold_extents_contribute() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        let eoa = RelativeAddress::new(16_384);
        let above_threshold =
            Extent::new(RelativeAddress::new(12_288), ByteLength::new(4_096)).unwrap();
        let interior_sub = Extent::new(RelativeAddress::new(1_000), ByteLength::new(500)).unwrap();

        space
            .record_non_persistent_freed(eoa, None, [above_threshold, interior_sub])
            .unwrap();
        let reusable_only = space.reclaimable_tail(eoa, None);
        assert_eq!(reusable_only.start(), RelativeAddress::new(12_288));
        assert!(!reusable_only.has_tail_drops());

        let mut aggregates = ClassicAggregators::new();
        let raw_alloc = aggregates
            .allocate(
                RelativeAddress::new(10_240),
                NonZeroByteLength::new(1_000).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(raw_alloc.end_of_allocation(), RelativeAddress::new(12_288));
        let sub_below_aggr =
            Extent::new(RelativeAddress::new(10_240), ByteLength::new(1_000)).unwrap();

        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [sub_below_aggr])
            .unwrap();
        let with_drop = space.reclaimable_tail(eoa, Some(&aggregates));
        assert_eq!(with_drop.start(), RelativeAddress::new(10_240));
        assert!(with_drop.has_tail_drops());

        let grown_eoa = RelativeAddress::new(20_480);
        let after_growth = space.reclaimable_tail(grown_eoa, Some(&aggregates));
        assert_eq!(after_growth.start(), grown_eoa);
        assert!(!after_growth.has_tail_drops());

        let cut = space
            .truncate_non_persistent_tail(eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, RelativeAddress::new(10_240));
        let after_truncate = space.reclaimable_tail(cut, Some(&aggregates));
        assert_eq!(after_truncate.start(), cut);
        assert!(!after_truncate.has_tail_drops());
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None)]
    #[case::aggr(FileSpaceStrategy::Aggr)]
    #[case::paged(FileSpaceStrategy::Page)]
    fn reclaimable_tail_has_no_tail_drops_for_non_flat_strategies(
        #[case] strategy: FileSpaceStrategy,
    ) {
        let mut aggregates = ClassicAggregators::new();
        let eoa = aggregates
            .allocate(
                RelativeAddress::new(8_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap()
            .end_of_allocation();
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        let sub = Extent::new(RelativeAddress::new(7_000), ByteLength::new(1_000)).unwrap();
        space
            .record_non_persistent_freed(eoa, Some(&aggregates), [sub])
            .unwrap();
        let tail = space.reclaimable_tail(eoa, Some(&aggregates));
        assert!(!tail.has_tail_drops());
    }

    #[test]
    fn truncate_non_persistent_tail_retaining_aggregates_preserves_interior_window() {
        let mut aggregates = ClassicAggregators::new();
        let meta = aggregates
            .allocate(
                RelativeAddress::new(1_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let meta_unused = aggregates.unused(AllocationClass::Metadata).unwrap();
        let live_raw = Extent::new(meta.end_of_allocation(), ByteLength::new(3_000)).unwrap();
        let second_sub = Extent::new(live_raw.end(), ByteLength::new(3_000)).unwrap();
        let grown_eoa = second_sub.end();

        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        space
            .record_non_persistent_freed(grown_eoa, Some(&aggregates), [second_sub])
            .unwrap();

        let cut = space
            .truncate_non_persistent_tail_retaining_aggregates(grown_eoa, Some(&mut aggregates))
            .unwrap();
        assert_eq!(cut, live_raw.end());
        assert_eq!(
            aggregates.unused(AllocationClass::Metadata),
            Some(meta_unused)
        );
        assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));

        space
            .record_non_persistent_freed(cut, Some(&aggregates), [live_raw])
            .unwrap();
        let final_cut = space
            .truncate_non_persistent_tail_retaining_aggregates(cut, Some(&mut aggregates))
            .unwrap();
        assert_eq!(final_cut, meta_unused.start());
        assert_eq!(aggregates, ClassicAggregators::new());
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None, false, false)]
    #[case::flat(FileSpaceStrategy::FsmAggr, true, false)]
    #[case::paged(FileSpaceStrategy::Page, true, true)]
    fn strategy_predicates_and_disabled_allocation_restore_preserve_strategy_contract(
        #[case] strategy: FileSpaceStrategy,
        #[case] expected_enabled: bool,
        #[case] expected_paged: bool,
    ) {
        let mut space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        assert_eq!(space.is_enabled(), expected_enabled);
        assert_eq!(space.is_paged(), expected_paged);
        let snapshot = space.allocation_snapshot().unwrap();
        space.restore_allocation(snapshot);
        assert_eq!(space.is_paged(), expected_paged);
    }

    #[test]
    fn flat_tail_drops_are_pruned_when_eoa_advances_without_new_drops() {
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(4_096),
            FileSpacePageSize::DEFAULT,
        );
        let tail_drop = Extent::new(RelativeAddress::new(9_000), ByteLength::new(1_000)).unwrap();
        space
            .record_non_persistent_freed(RelativeAddress::new(10_000), None, [tail_drop])
            .unwrap();
        assert_eq!(space.overlapping_tracked(tail_drop), Some(tail_drop));
        assert!(
            space
                .reclaimable_tail(RelativeAddress::new(10_000), None)
                .has_tail_drops()
        );

        let eligible = Extent::new(RelativeAddress::new(1_000), ByteLength::new(4_096)).unwrap();
        space
            .record_non_persistent_freed(RelativeAddress::new(20_000), None, [eligible])
            .unwrap();
        assert_eq!(space.overlapping_tracked(tail_drop), None);
        let tail = space.reclaimable_tail(RelativeAddress::new(10_000), None);
        assert_eq!(tail.start(), RelativeAddress::new(10_000));
        assert!(!tail.has_tail_drops());
    }

    #[test]
    fn paged_from_persisted_rejects_duplicate_start_as_overlap() {
        let first = Extent::new(RelativeAddress::new(4_096), ByteLength::new(64)).unwrap();
        let second = Extent::new(RelativeAddress::new(4_096), ByteLength::new(32)).unwrap();
        let err = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
            [
                (Some(ManagerKind::PagedSmallMetadata), first),
                (Some(ManagerKind::PagedSmallRaw), second),
            ],
        )
        .unwrap_err();
        assert_eq!(
            err,
            FreeListError::Overlap {
                previous: first,
                next: second,
            }
        );
    }

    #[test]
    fn paged_peek_request_enforces_block_and_single_sector_constraints() {
        let straddling = Extent::new(RelativeAddress::new(4_000), ByteLength::new(200)).unwrap();
        let space = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
            [(Some(ManagerKind::PagedSmallMetadata), straddling)],
        )
        .unwrap();
        let compound = ReservationRequest::new(
            NonZeroByteLength::new(150).unwrap(),
            AllocationClass::Metadata,
        );
        assert_eq!(
            space.peek_request(compound),
            Extent::new(RelativeAddress::new(4_000), ByteLength::new(150))
        );
        assert_eq!(space.peek_request(compound.for_block()), None);

        let sector_split = Extent::new(RelativeAddress::new(4_096), ByteLength::new(500)).unwrap();
        let default_paged = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
            [(Some(ManagerKind::PagedSmallMetadata), sector_split)],
        )
        .unwrap();
        let sector_request = ReservationRequest::new(
            NonZeroByteLength::new(450).unwrap(),
            AllocationClass::Metadata,
        )
        .within_physical_sector(BaseAddress::new(100));
        assert_eq!(default_paged.peek_request(sector_request), None);

        let min_page_space = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::MIN,
            [(
                Some(ManagerKind::PagedSmallMetadata),
                Extent::new(RelativeAddress::new(512), ByteLength::new(512)).unwrap(),
            )],
        )
        .unwrap();
        assert_eq!(
            min_page_space.peek_request(sector_request),
            Extent::new(RelativeAddress::new(512), ByteLength::new(450))
        );
    }

    #[rstest]
    #[case::disabled(FileSpaceStrategy::None)]
    #[case::flat(FileSpaceStrategy::FsmAggr)]
    fn non_paged_sessions_reject_paged_tail_planning_and_report_no_retention(
        #[case] strategy: FileSpaceStrategy,
    ) {
        let space = SessionSpace::from_strategy(
            Some(strategy),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let expected = FormatError::Internal("PAGE persistence requires PAGE session space".into());
        assert_eq!(space.paged_tail_section_limit([]).unwrap_err(), expected);
        assert_eq!(
            space
                .plan_paged_block_tail(
                    RelativeAddress::new(8_192),
                    &[],
                    &[],
                    NonZeroByteLength::new(64).unwrap(),
                )
                .unwrap_err(),
            expected
        );
        assert!(!space.paged_tail_retains_admitted_sections(RelativeAddress::new(8_192), &[], &[]));
    }

    #[test]
    fn paged_session_bounds_plans_and_adopts_block_tails() {
        let straddling = Extent::new(RelativeAddress::new(4_000), ByteLength::new(200)).unwrap();
        let in_page = Extent::new(RelativeAddress::new(8_192), ByteLength::new(256)).unwrap();
        let freed_raw = Extent::new(RelativeAddress::new(12_288), ByteLength::new(128)).unwrap();
        let mut space = SessionSpace::from_persisted(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
            [
                (Some(ManagerKind::PagedSmallMetadata), straddling),
                (Some(ManagerKind::PagedSmallMetadata), in_page),
            ],
        )
        .unwrap();
        assert_eq!(space.paged_tail_section_limit([freed_raw]).unwrap(), 4);
        assert!(space.paged_tail_retains_admitted_sections(
            RelativeAddress::new(40_960),
            &[(freed_raw, FreeClass::Page(PageType::Raw))],
            &[],
        ));
        assert!(
            !space.paged_tail_retains_admitted_sections(RelativeAddress::new(8_448), &[], &[],)
        );

        let planned = space
            .plan_paged_block_tail(
                RelativeAddress::new(40_960),
                &[(freed_raw, FreeClass::Page(PageType::Raw))],
                &[],
                NonZeroByteLength::new(150).unwrap(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            planned.allocation,
            Extent::new(RelativeAddress::new(8_192), ByteLength::new(150)).unwrap()
        );

        let pad = space
            .page_padding(RelativeAddress::new(40_976))
            .unwrap()
            .unwrap();
        space.record_transition(PageType::Raw, pad).unwrap();
        let appended_tail =
            Extent::new(RelativeAddress::new(45_056), ByteLength::new(256)).unwrap();
        space.adopt_paged_post_free(planned.post, true, Some(appended_tail));
        assert_eq!(space.paged_tail_type(), Some(Some(PageType::Meta)));
        assert_eq!(space.pending_padding(PageType::Raw), Some([].as_slice()));
        assert_eq!(
            space.paged_sections().unwrap().unwrap().metadata(),
            [
                straddling,
                Extent::new(RelativeAddress::new(8_342), ByteLength::new(106)).unwrap(),
                appended_tail,
            ]
        );
        assert_eq!(space.paged_sections().unwrap().unwrap().raw(), [freed_raw]);
    }

    #[rstest]
    #[case::mul_overflow(u64::MAX / (crate::persistence::TRAILING_RESERVE_TAILS * 2) + 1)]
    #[case::round_overflow(u64::MAX / (crate::persistence::TRAILING_RESERVE_TAILS * 2))]
    fn paged_tail_planners_reject_reserve_overflow(#[case] capacity: u64) {
        let space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let expected = FormatError::OffsetOverflow {
            offset: capacity,
            length: crate::persistence::TRAILING_RESERVE_TAILS * 2,
        };
        let eoa = RelativeAddress::new(8_192);
        assert_eq!(
            space
                .plan_paged_tail(eoa, &[], &[], ByteLength::new(capacity), false)
                .unwrap_err(),
            expected
        );
        assert_eq!(
            space
                .plan_paged_tail(eoa, &[], &[], ByteLength::new(capacity), true)
                .unwrap_err(),
            expected
        );
        assert_eq!(
            space
                .plan_paged_block_tail(eoa, &[], &[], NonZeroByteLength::new(capacity).unwrap())
                .unwrap_err(),
            expected
        );
    }
}

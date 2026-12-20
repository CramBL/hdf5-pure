//! Address and size indexes borrowed from a canonical free list.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::mem;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{FileSpacePageSize, RelativeAddress};

use super::FreeList;
use crate::admission::TrackedSpace;
use crate::extent::Extent;
use crate::reservation::ReservationRequest;
use crate::sector::SectorPhase;

/// A borrowed free list with address, size, and PAGE placement indexes.
///
/// Lookup ties use the containing extent's stored start address. The caller restores unused extents
/// before releasing the borrow. Successful allocations remain excluded from the owning list.
/// The PAGE block indexes are built on the first block request.
pub(crate) struct IndexedFreeList<'a> {
    owner: &'a mut FreeList,
    regions: BTreeMap<RelativeAddress, Extent>,
    sizes: BTreeSet<(ByteLength, RelativeAddress)>,
    interiors: BTreeSet<(ByteLength, RelativeAddress)>,
    alignment: Option<NonZeroByteLength>,
    blocks: Option<Box<BlockIndex>>,
    sector_blocks: Option<Box<SectorBlockIndex>>,
    buffer: Vec<Extent>,
    total_bytes: ByteLength,
    restored: bool,
}

impl<'a> IndexedFreeList<'a> {
    /// Moves the owner's extents into lookup indexes, retaining its vector for restoration.
    pub(crate) fn new(owner: &'a mut FreeList, alignment: Option<NonZeroByteLength>) -> Self {
        let mut buffer = mem::take(&mut owner.regions);
        let total_bytes = mem::replace(&mut owner.total_bytes, ByteLength::new(0));
        let mut indexed = Self {
            owner,
            regions: BTreeMap::new(),
            sizes: BTreeSet::new(),
            interiors: BTreeSet::new(),
            alignment,
            blocks: None,
            sector_blocks: None,
            buffer: Vec::new(),
            total_bytes,
            restored: false,
        };
        for extent in buffer.drain(..) {
            indexed.insert(extent);
        }
        indexed.buffer = buffer;
        indexed
    }

    /// Reserves a prefix of the smallest sufficient extent, retaining any remainder.
    pub(crate) fn allocate(&mut self, size: NonZeroByteLength) -> Option<Extent> {
        let &(_, start) = self
            .sizes
            .range((size.length(), RelativeAddress::new(0))..)
            .next()?;
        let region = self.remove(start);
        // The size index selects a nonempty extent at least as long as the request.
        let allocation = Extent::new(region.start(), size.length())
            .expect("the allocation fits inside the indexed extent");
        if let Some(remainder) = Extent::between(allocation.end(), region.end()) {
            self.insert(remainder);
        }
        // The selected allocation is included in the indexed free-byte total.
        self.total_bytes = self
            .total_bytes
            .checked_sub(allocation.len())
            .expect("the indexed total includes the selected allocation");
        Some(allocation)
    }

    /// Reserves `size` bytes inside one physical sector at `phase`, retaining both edges.
    pub(crate) fn allocate_single_sector(
        &mut self,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<Extent> {
        debug_assert!(
            self.alignment.is_none(),
            "flat single-sector allocation runs only on unpaged free lists"
        );
        let start = self.ensure_sector_blocks(phase, None).find(size)?;
        let region = self.regions.get(&start).copied()?;
        let alloc_start = phase.align_up(region.start(), size.get()).ok()?;
        let allocation = Extent::new(alloc_start, size.length())?;
        self.take_from(region, allocation);
        Some(allocation)
    }

    /// Reserves a PAGE block from the smallest sufficient legal capacity, retaining both edges.
    ///
    /// The caller passes a block request and the same page size for every call on this index.
    pub(crate) fn allocate_block(
        &mut self,
        request: ReservationRequest,
        page_size: FileSpacePageSize,
    ) -> Option<Extent> {
        if let Some(phase) = request.sector_phase() {
            if !phase.fits_in_some_page(page_size, request.size().get()) {
                return self.allocate_block(request.without_sector_constraint(), page_size);
            }
            let start = self
                .ensure_sector_blocks(phase, Some(page_size))
                .find(request.size())?;
            let region = self.regions.get(&start).copied()?;
            let allocation = region.place_in_paged_sector(request.size(), page_size, phase)?;
            self.take_from(region, allocation);
            return Some(allocation);
        }
        let blocks = self.blocks.get_or_insert_with(|| {
            let mut blocks = BlockIndex::new(page_size);
            for &extent in self.regions.values() {
                blocks.insert(extent);
            }
            Box::new(blocks)
        });
        let start = blocks.find(request.size())?;
        let region = self.regions.get(&start).copied()?;
        let allocation = request
            .place_after(region.start(), Some(page_size))
            .ok()?
            .extent();
        self.take_from(region, allocation);
        Some(allocation)
    }

    /// Claims one page containing a `size`-byte single-sector slot and returns `(claimed, allocation)`.
    pub(crate) fn allocate_whole_unit_for_sector(
        &mut self,
        page_size: FileSpacePageSize,
        size: NonZeroByteLength,
        phase: SectorPhase,
    ) -> Option<(Extent, Extent)> {
        let page = page_size.get();
        if page >= 2 * PHYSICAL_SECTOR_SIZE - 1 || page == PHYSICAL_SECTOR_SIZE {
            let page_len = NonZeroByteLength::new(page)?;
            let claimed = self.allocate_whole_units(page_len)?;
            let allocation = claimed
                .place_in_paged_sector(size, page_size, phase)
                .expect("every whole page contains a single-sector slot for this geometry");
            return Some((claimed, allocation));
        }
        let mut chosen = None;
        for &(_, start) in &self.interiors {
            let region = self.regions[&start];
            let Some(interior) = region.aligned_interior(ByteLength::new(page)) else {
                continue;
            };
            if let Some(allocation) = interior.place_in_paged_sector(size, page_size, phase) {
                let page_start = RelativeAddress::new(allocation.start().get() / page * page);
                let claimed = Extent::new(page_start, ByteLength::new(page))?;
                chosen = Some((region, claimed, allocation));
                break;
            }
        }
        let (region, claimed, allocation) = chosen?;
        self.take_from(region, claimed);
        Some((claimed, allocation))
    }

    /// Reserves whole aligned units from the smallest sufficient aligned interior.
    ///
    /// Returns [`None`] if alignment was not configured or no interior fits.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `size` is not a multiple of the configured alignment.
    pub(crate) fn allocate_whole_units(&mut self, size: NonZeroByteLength) -> Option<Extent> {
        let alignment = self.alignment?;
        debug_assert_eq!(size.get() % alignment.get(), 0);
        let &(_, start) = self
            .interiors
            .range((size.length(), RelativeAddress::new(0))..)
            .next()?;
        let region = self.regions[&start];
        // Entries in the interior index have a checked aligned interior of sufficient length.
        let interior = region
            .aligned_interior(alignment.length())
            .expect("the indexed region contains whole units");
        let allocation = Extent::new(interior.start(), size.length())
            .expect("the allocation fits inside the indexed interior");
        self.take_from(region, allocation);
        Some(allocation)
    }

    /// Inserts an allocation remainder, merging adjacent free extents.
    ///
    /// # Panics
    ///
    /// Panics if `extent` overlaps recorded free space.
    pub(crate) fn free(&mut self, extent: Extent) {
        let mut start = extent.start();
        let mut end = extent.end();
        if let Some((&previous, region)) = self.regions.range(..start).next_back() {
            assert!(
                region.end() <= start,
                "returned allocation overlaps free space"
            );
            if region.end() == start {
                start = self.remove(previous).start();
            }
        }
        if let Some((&next, region)) = self.regions.range(start..).next() {
            assert!(
                end <= region.start(),
                "returned allocation overlaps free space"
            );
            if end == region.start() {
                end = self.remove(next).end();
            }
        }
        // The disjoint allocation and its adjacent free regions have a checked enclosing range.
        self.insert(Extent::between(start, end).expect("the merged extent is nonempty"));
        self.total_bytes = self
            .total_bytes
            .checked_add(extent.len())
            .expect("disjoint free extents fit in the address space");
    }

    /// Returns the unused extents and cached total to the owner once.
    pub(crate) fn restore(&mut self) {
        if self.restored {
            return;
        }
        let Self {
            owner,
            regions,
            sizes,
            interiors,
            alignment: _,
            blocks,
            sector_blocks,
            buffer,
            total_bytes,
            restored,
        } = self;
        for extent in mem::take(regions).into_values() {
            buffer.push(extent);
        }
        *restored = true;
        owner.regions = mem::take(buffer);
        owner.total_bytes = mem::replace(total_bytes, ByteLength::new(0));
        sizes.clear();
        interiors.clear();
        *blocks = None;
        *sector_blocks = None;
    }

    fn take_from(&mut self, region: Extent, taken: Extent) {
        self.remove(region.start());
        if let Some(head) = Extent::between(region.start(), taken.start()) {
            self.insert(head);
        }
        if let Some(tail) = Extent::between(taken.end(), region.end()) {
            self.insert(tail);
        }
        // The taken extent is contained in `region` and included in the indexed free-byte total.
        self.total_bytes = self
            .total_bytes
            .checked_sub(taken.len())
            .expect("the indexed total includes the taken extent");
    }

    fn ensure_sector_blocks(
        &mut self,
        phase: SectorPhase,
        page_size: Option<FileSpacePageSize>,
    ) -> &SectorBlockIndex {
        debug_assert!(
            self.sector_blocks
                .as_ref()
                .is_none_or(|index| index.page_size == page_size),
            "an indexed free list uses one constant page size across its lifetime"
        );
        let rebuild = self
            .sector_blocks
            .as_ref()
            .is_none_or(|index| index.phase != phase);
        if rebuild {
            let mut index = SectorBlockIndex::new(phase, page_size);
            for &extent in self.regions.values() {
                index.insert(extent);
            }
            self.sector_blocks = Some(Box::new(index));
        }
        self.sector_blocks
            .as_deref()
            .expect("the sector index was initialized above")
    }

    fn insert(&mut self, extent: Extent) {
        let Self {
            owner: _,
            regions,
            sizes,
            interiors,
            alignment,
            blocks,
            sector_blocks,
            buffer: _,
            total_bytes: _,
            restored: _,
        } = self;
        if let Some(blocks) = blocks {
            blocks.insert(extent);
        }
        if let Some(sector_blocks) = sector_blocks {
            sector_blocks.insert(extent);
        }
        regions.insert(extent.start(), extent);
        sizes.insert((extent.len(), extent.start()));
        if let Some(interior) =
            alignment.and_then(|alignment| extent.aligned_interior(alignment.length()))
        {
            interiors.insert((interior.len(), extent.start()));
        }
    }

    fn remove(&mut self, start: RelativeAddress) -> Extent {
        let Self {
            owner: _,
            regions,
            sizes,
            interiors,
            alignment,
            blocks,
            sector_blocks,
            buffer: _,
            total_bytes: _,
            restored: _,
        } = self;
        // Every start in either lookup index has an entry in the address map.
        let extent = regions.remove(&start).expect("the indexed extent exists");
        if let Some(blocks) = blocks {
            blocks.remove(extent);
        }
        if let Some(sector_blocks) = sector_blocks {
            sector_blocks.remove(extent);
        }
        sizes.remove(&(extent.len(), start));
        if let Some(interior) =
            alignment.and_then(|alignment| extent.aligned_interior(alignment.length()))
        {
            interiors.remove(&(interior.len(), start));
        }
        extent
    }
}

impl TrackedSpace for IndexedFreeList<'_> {
    type Class = ();

    fn merges(&self, extent: Extent) -> bool {
        self.regions
            .range(..extent.start())
            .next_back()
            .is_some_and(|(_, previous)| previous.end() == extent.start())
            || self.regions.contains_key(&extent.end())
    }

    fn track(&mut self, extent: Extent, (): ()) {
        self.free(extent);
    }
}

/// Indexes single-page capacities and page-aligned suffix lengths by containing extent start.
struct BlockIndex {
    page_size: FileSpacePageSize,
    small: BTreeSet<(ByteLength, RelativeAddress)>,
    large: BTreeSet<(ByteLength, RelativeAddress)>,
}

impl BlockIndex {
    fn new(page_size: FileSpacePageSize) -> Self {
        Self {
            page_size,
            small: BTreeSet::new(),
            large: BTreeSet::new(),
        }
    }

    fn find(&self, size: NonZeroByteLength) -> Option<RelativeAddress> {
        let index = if size.get() < self.page_size.get() {
            &self.small
        } else {
            &self.large
        };
        index
            .range((size.length(), RelativeAddress::new(0))..)
            .next()
            .map(|&(_, start)| start)
    }

    fn insert(&mut self, extent: Extent) {
        self.small.insert((
            extent.block_capacity(self.page_size, ByteLength::new(1)),
            extent.start(),
        ));
        self.large.insert((
            extent.block_capacity(self.page_size, ByteLength::new(self.page_size.get())),
            extent.start(),
        ));
    }

    fn remove(&mut self, extent: Extent) {
        self.small.remove(&(
            extent.block_capacity(self.page_size, ByteLength::new(1)),
            extent.start(),
        ));
        self.large.remove(&(
            extent.block_capacity(self.page_size, ByteLength::new(self.page_size.get())),
            extent.start(),
        ));
    }
}

/// Indexes single-sector capacities by containing extent start.
struct SectorBlockIndex {
    phase: SectorPhase,
    page_size: Option<FileSpacePageSize>,
    capacities: BTreeSet<(ByteLength, RelativeAddress)>,
}

impl SectorBlockIndex {
    fn new(phase: SectorPhase, page_size: Option<FileSpacePageSize>) -> Self {
        Self {
            phase,
            page_size,
            capacities: BTreeSet::new(),
        }
    }

    fn find(&self, size: NonZeroByteLength) -> Option<RelativeAddress> {
        self.capacities
            .range((size.length(), RelativeAddress::new(0))..)
            .next()
            .map(|&(_, start)| start)
    }

    fn insert(&mut self, extent: Extent) {
        self.capacities
            .insert((self.capacity(extent), extent.start()));
    }

    fn remove(&mut self, extent: Extent) {
        self.capacities
            .remove(&(self.capacity(extent), extent.start()));
    }

    fn capacity(&self, extent: Extent) -> ByteLength {
        match self.page_size {
            Some(page_size) => extent.paged_single_sector_capacity(page_size, self.phase),
            None => extent.single_sector_capacity(self.phase),
        }
    }
}

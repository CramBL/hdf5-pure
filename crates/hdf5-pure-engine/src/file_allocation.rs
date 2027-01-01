//! Stored-address allocation for new files.

use alloc::vec::Vec;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::SECTION_CLASS_SIMPLE;
use hdf5_pure_format::__private::write;
use hdf5_pure_space::__private::AggregationError;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::ClassicAggregators;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::IndexedFlatSpace;
use hdf5_pure_space::__private::PageParts;
use hdf5_pure_space::__private::PageTransition;
use hdf5_pure_space::__private::PageType;
use hdf5_pure_space::__private::ReservationRequest;

use crate::error::FormatError;
use crate::free_space_manager::EncodedManager;

/// Reserves stored-address ranges directly, through metadata and raw aggregates, or in pages.
#[derive(Debug)]
pub struct FileAllocation {
    widths: FormatWidths,
    base: BaseAddress,
    end: RelativeAddress,
    mode: AllocationMode,
}

impl FileAllocation {
    /// Starts allocation at `end`, with separate metadata and raw aggregates if `aggregated`.
    ///
    /// With `threshold` set, tracks abandoned aggregate spare of at least that size for reuse
    /// during construction. Active aggregate spare remains reserved.
    pub fn new(end: RelativeAddress, aggregated: bool, threshold: Option<ByteLength>) -> Self {
        Self {
            widths: FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: LengthWidth::Eight,
            },
            base: BaseAddress::ZERO,
            end,
            mode: AllocationMode::Classic {
                aggregates: aggregated.then(ClassicAggregators::new),
                space: threshold.map(IndexedFlatSpace::new),
            },
        }
    }

    /// Starts allocation with selected widths and a physical base address.
    ///
    /// Aggregate and threshold behavior matches [`Self::new`]. Checks `end` in both stored and
    /// physical coordinates before constructing the allocator.
    ///
    /// # Errors
    ///
    /// Returns the address and arithmetic errors of [`Self::require_end`].
    pub fn with_widths(
        widths: FormatWidths,
        base: BaseAddress,
        end: RelativeAddress,
        aggregated: bool,
        threshold: Option<ByteLength>,
    ) -> Result<Self, FormatError> {
        let mut allocation = Self::new(end, aggregated, threshold);
        allocation.widths = widths;
        allocation.base = base;
        allocation.require_end(end)?;
        Ok(allocation)
    }

    /// Starts paged allocation with selected widths at `end` for `page_size`.
    pub(crate) fn paged(
        widths: FormatWidths,
        base: BaseAddress,
        end: RelativeAddress,
        page_size: FileSpacePageSize,
    ) -> Result<Self, FormatError> {
        let allocation = Self {
            widths,
            base,
            end,
            mode: AllocationMode::Paged {
                page_size,
                metadata_gaps: Vec::new(),
                large_gaps: Vec::new(),
            },
        };
        allocation.require_end(end)?;
        Ok(allocation)
    }

    /// Checks a recorded EOA in stored and physical coordinates against the address width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if either coordinate exceeds the selected width,
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals that width's undefined marker, or
    /// [`FormatError::OffsetOverflow`] if resolving the physical address exceeds [`u64::MAX`].
    pub fn require_end(&self, end: RelativeAddress) -> Result<(), FormatError> {
        Self::require_end_for(self.widths, self.base, end)
    }

    fn require_end_for(
        widths: FormatWidths,
        base: BaseAddress,
        end: RelativeAddress,
    ) -> Result<(), FormatError> {
        Self::require_address(widths, end.get())?;
        Self::require_address(widths, base.resolve(end)?.get())
    }

    /// Checks a defined address at the selected offset width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `address` exceeds `widths.offsets`, or
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals that width's undefined marker.
    fn require_address(widths: FormatWidths, address: u64) -> Result<(), FormatError> {
        let undefined = RelativeAddress::undefined(widths.offsets).get();
        if address > undefined {
            return Err(FormatError::AddressTooLarge {
                address,
                offset_size: widths.offsets.get(),
            });
        }
        if address == undefined {
            return Err(FormatError::DefinedAddressIsUndefined {
                address,
                offset_size: widths.offsets.get(),
            });
        }
        Ok(())
    }

    /// Reserves `length` bytes for `class` and returns their stored address.
    ///
    /// Tries tracked free space before an aggregate or direct append. Returns the current EOA
    /// for a zero-length request. With aggregation enabled, the caller
    /// can receive an address before an earlier allocation of the same class after allocating
    /// a large extent outside an active window.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the reservation exceeds [`u64::MAX`], or
    /// [`FormatError::Internal`] if an active aggregate extends beyond the writer's EOA.
    /// Returns the errors of [`Self::require_end`] if a direct reservation or complete aggregate
    /// window exceeds the selected address width in stored or physical coordinates.
    pub fn reserve(
        &mut self,
        length: ByteLength,
        class: AllocationClass,
    ) -> Result<RelativeAddress, FormatError> {
        let Some(length) = length.nonzero() else {
            return Ok(self.end);
        };
        self.reserve_request(ReservationRequest::new(length, class))
    }

    /// Reserves `length` bytes for `class` inside one 512-byte physical sector when `length` fits,
    /// falling back to single-page placement when neither the current nor the next page holds a
    /// single-sector slot.
    pub(crate) fn reserve_in_physical_sector(
        &mut self,
        length: ByteLength,
        class: AllocationClass,
    ) -> Result<RelativeAddress, FormatError> {
        let Some(length) = length.nonzero() else {
            return Ok(self.end);
        };
        self.reserve_request(
            ReservationRequest::new(length, class)
                .for_block()
                .within_physical_sector(self.base),
        )
    }

    pub(crate) fn reserve_header_with_sector_tail(
        &mut self,
        tail: HeaderTailSectorPlan,
    ) -> Result<(RelativeAddress, usize, ByteLength), FormatError> {
        const MAX_REUSE_PROBES: usize = 4;
        const MAX_APPEND_PROBES: usize = 3;
        if let Some(found) =
            self.try_reserve_header_with_sector_tail(tail, true, MAX_REUSE_PROBES)?
        {
            return Ok(found);
        }
        self.try_reserve_header_with_sector_tail(tail, false, MAX_APPEND_PROBES)?
            .ok_or_else(|| {
                FormatError::Internal(
                    "failed to reserve an object header with a single-sector dataspace tail".into(),
                )
            })
    }

    fn try_reserve_header_with_sector_tail(
        &mut self,
        tail: HeaderTailSectorPlan,
        allow_reuse: bool,
        max_probes: usize,
    ) -> Result<Option<(RelativeAddress, usize, ByteLength)>, FormatError> {
        let max_total_len = tail.max_total_len(self.widths.lengths);
        let mut nil_padding = 0usize;
        for probe in 0..max_probes {
            let total_len = tail.total_len(nil_padding)?;
            let total_len_u64 = total_len.to_u64();
            if let Some(max_len) = max_total_len
                && total_len_u64 > max_len
            {
                if allow_reuse {
                    return Ok(None);
                }
                return Err(FormatError::LengthTooLarge {
                    length: total_len_u64,
                    length_size: self.widths.lengths.get(),
                });
            }
            let size = NonZeroByteLength::new(total_len_u64).ok_or_else(|| {
                FormatError::Internal("an object header with a dataspace tail is empty".into())
            })?;
            let request = ReservationRequest::new(size, AllocationClass::Metadata)
                .within_physical_sector(self.base);
            let Some(candidate) = self.peek_request(request, allow_reuse)? else {
                return Ok(None);
            };
            let physical = self.base.resolve(candidate)?;
            if tail.is_tail_within_single_sector(physical, nil_padding)? {
                let reserved = self.reserve_request_with_policy(request, allow_reuse)?;
                debug_assert_eq!(reserved, candidate);
                return Ok(Some((reserved, nil_padding, size.length())));
            }
            if probe + 1 < max_probes {
                nil_padding = tail.required_nil_padding_at_least(physical, nil_padding)?;
            }
        }
        Ok(None)
    }

    fn peek_request(
        &mut self,
        request: ReservationRequest,
        allow_reuse: bool,
    ) -> Result<Option<RelativeAddress>, FormatError> {
        match &mut self.mode {
            AllocationMode::Classic { aggregates, space } => {
                if allow_reuse {
                    return Ok(space
                        .as_mut()
                        .and_then(|space| space.peek_request(request))
                        .map(Extent::start));
                }
                if let Some(mut next_aggregates) = *aggregates {
                    let allocation = next_aggregates
                        .allocate_request(self.end, request)
                        .map_err(|error| match error {
                            AggregationError::OffsetOverflow { offset, length } => {
                                FormatError::OffsetOverflow { offset, length }
                            }
                            AggregationError::EndOfAllocationTooSmall { .. } => {
                                FormatError::Internal(
                                    "aggregate reservation exceeds the writer EOA".into(),
                                )
                            }
                        })?;
                    Self::require_end_for(self.widths, self.base, allocation.end_of_allocation())?;
                    Ok(Some(allocation.extent().start()))
                } else {
                    let placement = request.place_at_eof(self.end, None, None)?;
                    Self::require_end_for(self.widths, self.base, placement.extent().end())?;
                    Ok(Some(placement.extent().start()))
                }
            }
            AllocationMode::Paged { page_size, .. } => {
                if allow_reuse {
                    return Ok(None);
                }
                let placement =
                    request.place_at_eof(self.end, Some(*page_size), Some(PageType::Meta))?;
                let mut next_end = placement.extent().end();
                if request.is_block() && request.size().get() >= page_size.get() {
                    let page = page_size.get();
                    next_end = next_end.checked_add((page - next_end.get() % page) % page)?;
                }
                Self::require_end_for(self.widths, self.base, next_end)?;
                Ok(Some(placement.extent().start()))
            }
        }
    }

    /// Returns and clears the recorded metadata and generic-large free sections from paged allocation.
    pub(crate) fn take_paged_sections(&mut self) -> (Vec<FreeSection>, Vec<FreeSection>) {
        match &mut self.mode {
            AllocationMode::Classic { .. } => (Vec::new(), Vec::new()),
            AllocationMode::Paged {
                page_size: _,
                metadata_gaps,
                large_gaps,
            } => (core::mem::take(metadata_gaps), core::mem::take(large_gaps)),
        }
    }

    fn reserve_request(
        &mut self,
        request: ReservationRequest,
    ) -> Result<RelativeAddress, FormatError> {
        self.reserve_request_with_policy(request, true)
    }

    fn reserve_request_with_policy(
        &mut self,
        request: ReservationRequest,
        allow_reuse: bool,
    ) -> Result<RelativeAddress, FormatError> {
        match &mut self.mode {
            AllocationMode::Classic { aggregates, space } => {
                if allow_reuse
                    && let Some(extent) = space
                        .as_mut()
                        .and_then(|space| space.allocate_request(request))
                {
                    return Ok(extent.start());
                }
                if let Some(mut next_aggregates) = *aggregates {
                    let allocation = next_aggregates
                        .allocate_request(self.end, request)
                        .map_err(|error| match error {
                            AggregationError::OffsetOverflow { offset, length } => {
                                FormatError::OffsetOverflow { offset, length }
                            }
                            AggregationError::EndOfAllocationTooSmall { .. } => {
                                FormatError::Internal(
                                    "aggregate reservation exceeds the writer EOA".into(),
                                )
                            }
                        })?;
                    let end = allocation.end_of_allocation();
                    Self::require_end_for(self.widths, self.base, end)?;
                    *aggregates = Some(next_aggregates);
                    self.end = end;
                    if let Some(end) = space
                        .as_mut()
                        .map(|space| space.release_freed(self.end, allocation.released_extents()))
                        .transpose()?
                        .flatten()
                    {
                        self.end = end;
                    }
                    Ok(allocation.extent().start())
                } else {
                    let placement = request.place_at_eof(self.end, None, None)?;
                    let end = placement.extent().end();
                    Self::require_end_for(self.widths, self.base, end)?;
                    self.end = end;
                    if let Some(end) = space
                        .as_mut()
                        .map(|space| space.release_freed(self.end, placement.alignment_gap()))
                        .transpose()?
                        .flatten()
                    {
                        self.end = end;
                    }
                    Ok(placement.extent().start())
                }
            }
            AllocationMode::Paged {
                page_size,
                metadata_gaps,
                large_gaps,
            } => {
                let placement =
                    request.place_at_eof(self.end, Some(*page_size), Some(PageType::Meta))?;
                let extent = placement.extent();
                let mut next_end = extent.end();
                let large_tail = if request.is_block() && request.size().get() >= page_size.get() {
                    let page = page_size.get();
                    let aligned = next_end.checked_add((page - next_end.get() % page) % page)?;
                    let tail = Extent::between(next_end, aligned);
                    next_end = aligned;
                    tail
                } else {
                    None
                };
                Self::require_end_for(self.widths, self.base, next_end)?;
                if let Some(PageTransition::Pad { extent: gap, .. }) = placement.transition() {
                    record_paged_gap(gap, *page_size, metadata_gaps, large_gaps);
                }
                if let Some(gap) = placement.alignment_gap() {
                    record_paged_gap(gap, *page_size, metadata_gaps, large_gaps);
                }
                if let Some(tail) = large_tail {
                    large_gaps.push(FreeSection {
                        addr: tail.start(),
                        size: tail.len().get(),
                    });
                }
                self.end = next_end;
                Ok(extent.start())
            }
        }
    }

    /// Releases unused aggregate tails at EOA and returns the final stored-address end.
    ///
    /// Unused interior space remains allocated. The writer discards the construction free list
    /// without persisting it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if aggregate cleanup exceeds [`u64::MAX`], or
    /// [`FormatError::Internal`] if an active aggregate extends beyond the writer's EOA.
    pub fn finish(mut self) -> Result<RelativeAddress, FormatError> {
        self.settle(false)?;
        Ok(self.end)
    }

    /// Releases unused aggregate reservations and serializes the remaining reusable space.
    ///
    /// Returns the final stored-address EOA and the manager blocks to write. The blocks follow
    /// the file's content and are excluded from the recorded free sections. Returns `None` for
    /// the manager if no sections remain after tail release and threshold admission.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if cleanup or manager placement exceeds
    /// [`u64::MAX`] or [`FormatError::Internal`] if an active aggregate extends beyond the
    /// writer's EOA. Propagates section preparation errors from [`write::FreeSpaceManager::new`],
    /// address errors from [`Self::require_end`], and encoding errors from [`EncodedManager::new`].
    pub fn finish_persisted(
        mut self,
    ) -> Result<(RelativeAddress, Option<EncodedManager>), FormatError> {
        self.settle(true)?;
        let AllocationMode::Classic {
            aggregates: _,
            space,
        } = &self.mode
        else {
            return Err(FormatError::Internal(
                "a paged file allocation was finalized without its page layout".into(),
            ));
        };
        let sections = space
            .iter()
            .flat_map(IndexedFlatSpace::reusable_sections)
            .map(|extent| FreeSection {
                addr: extent.start(),
                size: extent.len().get(),
            });
        let prepared = write::FreeSpaceManager::new(self.widths, sections, SECTION_CLASS_SIMPLE)?;
        if prepared.section_count() == 0 {
            return Ok((self.end, None));
        }
        let header_address = self.end;
        let section_list_address = self.end.checked_add(prepared.header_len().to_u64())?;
        self.end = section_list_address.checked_add(prepared.section_list_len().to_u64())?;
        self.require_end(self.end)?;
        let manager = EncodedManager::new(&prepared, header_address, section_list_address, None)?;
        Ok((self.end, Some(manager)))
    }

    /// Returns the current exclusive stored-address end of allocation.
    pub fn end(&self) -> RelativeAddress {
        self.end
    }

    fn settle(&mut self, persist: bool) -> Result<(), FormatError> {
        let AllocationMode::Classic { aggregates, space } = &mut self.mode else {
            return Ok(());
        };
        if let Some(aggregates) = aggregates {
            let released = aggregates.reset(self.end).map_err(|error| match error {
                AggregationError::OffsetOverflow { offset, length } => {
                    FormatError::OffsetOverflow { offset, length }
                }
                AggregationError::EndOfAllocationTooSmall { .. } => {
                    FormatError::Internal("aggregate reservation exceeds the writer EOA".into())
                }
            })?;
            self.end = released.end_of_allocation();
            if let Some(end) = space
                .as_mut()
                .map(|space| {
                    space.release_freed(
                        self.end,
                        [AllocationClass::Metadata, AllocationClass::Raw]
                            .into_iter()
                            .filter_map(|class| {
                                persist.then(|| released.released(class)).flatten()
                            }),
                    )
                })
                .transpose()?
                .flatten()
            {
                self.end = end;
            }
        }
        Ok(())
    }
}

fn record_paged_gap(
    gap: Extent,
    page_size: FileSpacePageSize,
    metadata_gaps: &mut Vec<FreeSection>,
    large_gaps: &mut Vec<FreeSection>,
) {
    let parts = PageParts::new(gap, page_size);
    if let Some(leading) = parts.leading() {
        metadata_gaps.push(FreeSection {
            addr: leading.start(),
            size: leading.len().get(),
        });
    }
    if let Some(interior) = parts.interior() {
        large_gaps.push(FreeSection {
            addr: interior.start(),
            size: interior.len().get(),
        });
    }
    if let Some(trailing) = parts.trailing() {
        metadata_gaps.push(FreeSection {
            addr: trailing.start(),
            size: trailing.len().get(),
        });
    }
}

#[derive(Debug)]
enum AllocationMode {
    Classic {
        aggregates: Option<ClassicAggregators>,
        space: Option<IndexedFlatSpace>,
    },
    Paged {
        page_size: FileSpacePageSize,
        metadata_gaps: Vec<FreeSection>,
        large_gaps: Vec<FreeSection>,
    },
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::FileSpacePageSize;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_format::__private::FreeSection;
    use hdf5_pure_format::__private::FreeSpaceManagerHeader;
    use hdf5_pure_format::__private::HeaderTailSectorPlan;
    use hdf5_pure_format::__private::MessageRecordLayout;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_space::__private::AllocationClass;
    use hdf5_pure_space::__private::ClassicAggregators;
    use hdf5_pure_space::__private::Extent;
    use hdf5_pure_space::__private::IndexedFlatSpace;
    use rstest::rstest;

    use super::{AllocationMode, FileAllocation};
    use crate::error::FormatError;

    fn reusable_count(allocation: &FileAllocation) -> usize {
        match &allocation.mode {
            AllocationMode::Classic {
                space: Some(space), ..
            } => space.reusable_sections().count(),
            AllocationMode::Classic { space: None, .. } | AllocationMode::Paged { .. } => 0,
        }
    }

    fn classic_aggregates(allocation: &FileAllocation) -> Option<ClassicAggregators> {
        match &allocation.mode {
            AllocationMode::Classic { aggregates, .. } => *aggregates,
            AllocationMode::Paged { .. } => None,
        }
    }

    #[rstest]
    #[case::below(1_983, true)]
    #[case::equal(1_984, true)]
    #[case::above(1_985, false)]
    #[case::maximum(u64::MAX, false)]
    fn persistence_admits_settled_spare_without_exposing_manager_storage(
        #[case] threshold: u64,
        #[case] has_manager: bool,
        #[values(2, 4, 8)] width: u8,
    ) {
        let widths = FormatWidths::from_sizes(width, width).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(48),
            true,
            Some(ByteLength::new(threshold)),
        )
        .unwrap();
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        allocation
            .reserve(ByteLength::new(32), AllocationClass::Raw)
            .unwrap();
        assert_eq!(reusable_count(&allocation), 0);
        let (end, manager) = allocation.finish_persisted().unwrap();
        assert_eq!(manager.is_some(), has_manager);
        if let Some(manager) = manager {
            let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
            assert_eq!(manager.header_address.get(), 2_128);
            assert_eq!(header.section_list_addr(), manager.section_list_address);
            assert_eq!(
                header.section_list_used(),
                manager.section_list().len() as u64
            );
            assert_eq!(
                header.section_list_allocated(),
                manager.section_list().len() as u64
            );
            assert_eq!(
                end,
                manager
                    .section_list_address
                    .checked_add(header.section_list_allocated())
                    .unwrap()
            );
            let sections = hdf5_pure_format::__private::parse_section_info(
                widths,
                manager.section_list(),
                manager.header_address,
                &header,
            )
            .unwrap();
            assert_eq!(
                sections,
                [FreeSection {
                    addr: RelativeAddress::new(112),
                    size: 1_984,
                }]
            );
        } else {
            assert_eq!(end, RelativeAddress::new(2_128));
        }
    }

    #[test]
    fn persistence_keeps_abandoned_and_settled_spare() {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(48), true, Some(ByteLength::new(1)));
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Raw)
            .unwrap();
        allocation
            .reserve(ByteLength::new(2_000), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(
            allocation
                .reserve(ByteLength::new(32), AllocationClass::Raw)
                .unwrap()
                .get(),
            112
        );
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let (_, manager) = allocation.finish_persisted().unwrap();
        let manager = manager.unwrap();
        let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
        let sections = hdf5_pure_format::__private::parse_section_info(
            widths,
            manager.section_list(),
            manager.header_address,
            &header,
        )
        .unwrap();
        assert_eq!(
            sections,
            [
                FreeSection {
                    addr: RelativeAddress::new(144),
                    size: 1_952
                },
                FreeSection {
                    addr: RelativeAddress::new(2_160),
                    size: 1_984
                },
            ]
        );
        assert_eq!(manager.header_address.get(), 6_144);
    }

    #[test]
    fn persisted_allocation_matches_eight_byte_manager_fixture() {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(48), true, Some(ByteLength::new(1)));
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        allocation
            .reserve(ByteLength::new(32), AllocationClass::Raw)
            .unwrap();

        let (end, manager) = allocation.finish_persisted().unwrap();
        let manager = manager.unwrap();
        let header_address = 2_128;
        let section_list_address = 2_210;
        let (header, section_list) = test_util::free_space::raw_manager_eight(
            header_address,
            section_list_address,
            &[(112, 1_984)],
        );
        assert_eq!(
            manager.blocks(),
            [
                (RelativeAddress::new(header_address), header.as_slice()),
                (
                    RelativeAddress::new(section_list_address),
                    section_list.as_slice()
                ),
            ]
        );
        assert_eq!(end.get(), section_list_address + section_list.len() as u64);
    }

    #[test]
    fn an_empty_free_list_emits_no_manager() {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(48), true, Some(ByteLength::new(1)));
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        let (end, manager) = allocation.finish_persisted().unwrap();
        assert_eq!(end, RelativeAddress::new(112));
        assert!(manager.is_none());
    }

    #[rstest]
    #[case::header(u64::MAX, true)]
    #[case::section_list(u64::MAX - 100, false)]
    fn persistent_manager_placement_checks_its_end(#[case] offset: u64, #[case] header: bool) {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(48), true, Some(ByteLength::new(1)));
        allocation
            .reserve(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        allocation
            .reserve(ByteLength::new(32), AllocationClass::Raw)
            .unwrap();
        allocation.end = RelativeAddress::new(offset);
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let error = allocation.finish_persisted().unwrap_err();
        assert_eq!(
            error,
            FormatError::OffsetOverflow {
                offset: if header {
                    offset
                } else {
                    offset + hdf5_pure_format::__private::free_space_manager_header_len(widths)
                },
                length: if header {
                    hdf5_pure_format::__private::free_space_manager_header_len(widths)
                } else {
                    hdf5_pure_format::__private::section_info_len(widths, &[1_984, 2_016])
                },
            }
        );
    }

    #[rstest]
    #[case::below(1_983, 112)]
    #[case::equal(1_984, 112)]
    #[case::above(1_985, 6_144)]
    fn abandoned_spare_obeys_the_threshold_and_precedes_an_active_window(
        #[case] threshold: u64,
        #[case] expected: u64,
        #[values(AllocationClass::Metadata, AllocationClass::Raw)] class: AllocationClass,
    ) {
        let other = match class {
            AllocationClass::Metadata => AllocationClass::Raw,
            AllocationClass::Raw => AllocationClass::Metadata,
        };
        let mut allocation = FileAllocation::new(
            RelativeAddress::new(48),
            true,
            Some(ByteLength::new(threshold)),
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), class)
                .unwrap()
                .get(),
            48
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), other)
                .unwrap()
                .get(),
            2_096
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(2_000), class)
                .unwrap()
                .get(),
            4_144
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(32), class)
                .unwrap()
                .get(),
            expected
        );
        assert_eq!(allocation.end(), RelativeAddress::new(6_192));
        assert_eq!(
            allocation.finish().unwrap(),
            RelativeAddress::new(expected.max(6_112) + 32)
        );
    }

    #[rstest]
    #[case::metadata(AllocationClass::Metadata, AllocationClass::Raw)]
    #[case::raw(AllocationClass::Raw, AllocationClass::Metadata)]
    fn reusable_spare_precedes_a_refill_without_exposing_active_spare(
        #[case] class: AllocationClass,
        #[case] other: AllocationClass,
    ) {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(48), true, Some(ByteLength::new(1)));
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), class)
                .unwrap()
                .get(),
            48
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), other)
                .unwrap()
                .get(),
            2_096
        );
        assert_eq!(reusable_count(&allocation), 0);
        assert_eq!(
            allocation
                .reserve(ByteLength::new(2_000), class)
                .unwrap()
                .get(),
            4_144
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(1_984), other)
                .unwrap()
                .get(),
            112
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(1_984), other)
                .unwrap()
                .get(),
            2_160
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(4_096), other)
                .unwrap()
                .get(),
            6_192
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(32), class)
                .unwrap()
                .get(),
            6_144
        );
        assert_eq!(allocation.end(), RelativeAddress::new(10_288));
        assert_eq!(allocation.finish().unwrap(), RelativeAddress::new(10_288));
    }

    #[rstest]
    #[case::metadata(AllocationClass::Metadata, AllocationClass::Raw)]
    #[case::raw(AllocationClass::Raw, AllocationClass::Metadata)]
    fn large_bypasses_preserve_an_older_window(
        #[case] class: AllocationClass,
        #[case] other: AllocationClass,
        #[values(None, Some(ByteLength::new(1)))] threshold: Option<ByteLength>,
    ) {
        let mut allocation = FileAllocation::new(RelativeAddress::new(48), true, threshold);
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), class)
                .unwrap()
                .get(),
            48
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), other)
                .unwrap()
                .get(),
            2_096
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(4_096), class)
                .unwrap()
                .get(),
            4_144
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(32), class)
                .unwrap()
                .get(),
            112
        );
        assert_eq!(allocation.end(), RelativeAddress::new(8_240));
        assert_eq!(allocation.finish().unwrap(), RelativeAddress::new(8_240));
    }

    #[rstest]
    #[case::aggregated(true, None, 2_096)]
    #[case::reusable(true, Some(ByteLength::new(1)), 2_096)]
    #[case::high_threshold(true, Some(ByteLength::new(u64::MAX)), 2_096)]
    #[case::direct(false, None, 112)]
    fn finishing_releases_only_the_unused_tail(
        #[case] aggregated: bool,
        #[case] threshold: Option<ByteLength>,
        #[case] expected_end: u64,
    ) {
        let mut allocation = FileAllocation::new(RelativeAddress::new(48), aggregated, threshold);
        assert_eq!(
            allocation
                .reserve(ByteLength::new(64), AllocationClass::Metadata)
                .unwrap()
                .get(),
            48
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(32), AllocationClass::Raw)
                .unwrap()
                .get(),
            expected_end
        );
        assert_eq!(
            allocation.finish().unwrap(),
            RelativeAddress::new(expected_end + 32)
        );
    }

    #[rstest]
    #[case::aggregated(true, None, hdf5_pure_space::__private::AGGREGATE_BLOCK_SIZE)]
    #[case::reusable(
        true,
        Some(ByteLength::new(1)),
        hdf5_pure_space::__private::AGGREGATE_BLOCK_SIZE
    )]
    #[case::direct(false, None, 1)]
    fn overflowing_reservations_preserve_the_end(
        #[case] aggregated: bool,
        #[case] threshold: Option<ByteLength>,
        #[case] length: u64,
    ) {
        let mut allocation =
            FileAllocation::new(RelativeAddress::new(u64::MAX), aggregated, threshold);
        assert_eq!(
            allocation
                .reserve(ByteLength::new(0), AllocationClass::Raw)
                .unwrap()
                .get(),
            u64::MAX
        );
        assert_eq!(
            allocation
                .reserve(ByteLength::new(1), AllocationClass::Raw)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length
            }
        );
        assert_eq!(allocation.end(), RelativeAddress::new(u64::MAX));
        assert_eq!(allocation.finish().unwrap(), RelativeAddress::new(u64::MAX));
    }
    #[rstest]
    #[case::two(2)]
    #[case::four(4)]
    #[case::eight(8)]
    fn direct_reservations_check_the_complete_range_and_eoa(#[case] width: u8) {
        let widths = FormatWidths::from_sizes(width, 8).unwrap();
        let undefined = RelativeAddress::undefined(widths.offsets).get();
        let start = undefined - 128;
        let mut exact = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(start),
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            exact
                .reserve(ByteLength::new(127), AllocationClass::Raw)
                .unwrap(),
            RelativeAddress::new(start)
        );
        assert_eq!(exact.end().get(), undefined - 1);
        let mut sentinel = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(start),
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            sentinel.reserve(ByteLength::new(128), AllocationClass::Raw),
            Err(FormatError::DefinedAddressIsUndefined {
                address: undefined,
                offset_size: width
            })
        );
        assert_eq!(sentinel.end().get(), start);
        let mut beyond = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(start),
            false,
            None,
        )
        .unwrap();
        let expected = if width == 8 {
            FormatError::OffsetOverflow {
                offset: start,
                length: 129,
            }
        } else {
            FormatError::AddressTooLarge {
                address: undefined + 1,
                offset_size: width,
            }
        };
        assert_eq!(
            beyond.reserve(ByteLength::new(129), AllocationClass::Raw),
            Err(expected)
        );
        assert_eq!(beyond.end().get(), start);
    }

    #[test]
    fn an_aggregate_reservation_checks_the_whole_window_before_adoption() {
        let widths = FormatWidths::from_sizes(2, 8).unwrap();
        let start = 65_000;
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(start),
            true,
            Some(ByteLength::new(1)),
        )
        .unwrap();
        let before = classic_aggregates(&allocation);
        assert_eq!(
            allocation.reserve(ByteLength::new(1), AllocationClass::Metadata),
            Err(FormatError::AddressTooLarge {
                address: start + 2_048,
                offset_size: 2
            })
        );
        assert_eq!(allocation.end().get(), start);
        assert_eq!(classic_aggregates(&allocation), before);
    }

    #[rstest]
    #[case::direct_zero_base(false, None, 0, 480, 64, 512)]
    #[case::direct_userblock(false, None, 4_096, 480, 64, 512)]
    #[case::direct_unaligned_base(false, None, 100, 380, 64, 412)]
    #[case::aggr_zero_base(true, None, 0, 480, 64, 512)]
    #[case::fsm_aggr_zero_base(true, Some(1), 0, 480, 64, 512)]
    #[case::fsm_aggr_unaligned_base(true, Some(1), 100, 380, 64, 412)]
    fn sector_reservation_aligns_straddling_blocks_to_physical_sectors(
        #[case] aggregated: bool,
        #[case] threshold: Option<u64>,
        #[case] base: u64,
        #[case] start: u64,
        #[case] len: u64,
        #[case] expected_start: u64,
    ) {
        let base_addr = BaseAddress::new(base);
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            base_addr,
            RelativeAddress::new(start),
            aggregated,
            threshold.map(ByteLength::new),
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(ByteLength::new(len), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(expected_start));
        let range = FileRange::from_relative(base_addr, placed, len).unwrap();
        assert!(range.within_single_physical_sector());
    }

    #[rstest]
    #[case::below_threshold(33, false)]
    #[case::at_threshold(32, true)]
    #[case::minimum_threshold(1, true)]
    fn fsm_aggr_tracks_and_persists_sector_alignment_gaps_by_threshold(
        #[case] threshold: u64,
        #[case] tracked: bool,
    ) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(480),
            true,
            Some(ByteLength::new(threshold)),
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(512));
        let (_, manager) = allocation.finish_persisted().unwrap();
        assert_eq!(manager.is_some(), tracked);
        if let Some(manager) = manager {
            let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
            let sections = hdf5_pure_format::__private::parse_section_info(
                widths,
                manager.section_list(),
                manager.header_address,
                &header,
            )
            .unwrap();
            assert_eq!(
                sections,
                [FreeSection {
                    addr: RelativeAddress::new(480),
                    size: 32,
                }]
            );
        }
    }

    #[test]
    fn fsm_aggr_reuses_sector_alignment_gap_for_smaller_single_sector_header() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(450),
            true,
            Some(ByteLength::new(1)),
        )
        .unwrap();
        let first = allocation
            .reserve_in_physical_sector(ByteLength::new(80), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(first, RelativeAddress::new(512));
        let reused = allocation
            .reserve_in_physical_sector(ByteLength::new(40), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(reused, RelativeAddress::new(450));
        let (_, manager) = allocation.finish_persisted().unwrap();
        let manager = manager.unwrap();
        let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
        let sections = hdf5_pure_format::__private::parse_section_info(
            widths,
            manager.section_list(),
            manager.header_address,
            &header,
        )
        .unwrap();
        assert_eq!(
            sections,
            [FreeSection {
                addr: RelativeAddress::new(490),
                size: 22,
            }]
        );
    }

    #[rstest]
    #[case::direct(false, None)]
    #[case::aggr(true, None)]
    #[case::fsm_aggr(true, Some(1))]
    fn headers_larger_than_one_sector_reserve_without_sector_padding(
        #[case] aggregated: bool,
        #[case] threshold: Option<u64>,
    ) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(480),
            aggregated,
            threshold.map(ByteLength::new),
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(
                ByteLength::new(PHYSICAL_SECTOR_SIZE + 1),
                AllocationClass::Metadata,
            )
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(480));
        assert_eq!(reusable_count(&allocation), 0);
    }

    #[test]
    fn paged_sector_reservation_records_intra_page_and_page_boundary_gaps() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let page_size = FileSpacePageSize::try_from(4_096).unwrap();
        let mut allocation = FileAllocation::paged(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(480),
            page_size,
        )
        .unwrap();
        let first = allocation
            .reserve_in_physical_sector(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(first, RelativeAddress::new(512));
        let filler = allocation
            .reserve(ByteLength::new(3_504), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(filler, RelativeAddress::new(576));
        assert_eq!(allocation.end(), RelativeAddress::new(4_080));
        let second = allocation
            .reserve_in_physical_sector(ByteLength::new(64), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(second, RelativeAddress::new(4_096));
        let (metadata_gaps, large_gaps) = allocation.take_paged_sections();
        assert_eq!(
            metadata_gaps,
            [
                FreeSection {
                    addr: RelativeAddress::new(480),
                    size: 32,
                },
                FreeSection {
                    addr: RelativeAddress::new(4_080),
                    size: 16,
                },
            ]
        );
        assert!(large_gaps.is_empty());
    }

    #[test]
    fn paged_large_header_records_preceding_metadata_gap_and_trailing_large_tail() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let page_size = FileSpacePageSize::try_from(512).unwrap();
        let mut allocation = FileAllocation::paged(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(48),
            page_size,
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(ByteLength::new(600), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(512));
        assert_eq!(allocation.end(), RelativeAddress::new(1_536));
        let (metadata_gaps, large_gaps) = allocation.take_paged_sections();
        assert_eq!(
            metadata_gaps,
            [FreeSection {
                addr: RelativeAddress::new(48),
                size: 464,
            }]
        );
        assert_eq!(
            large_gaps,
            [FreeSection {
                addr: RelativeAddress::new(1_112),
                size: 424,
            }]
        );
    }

    #[test]
    fn paged_non_512_page_size_records_both_old_page_tail_and_new_page_sector_gap() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let page_size = FileSpacePageSize::try_from(1_000).unwrap();
        let mut allocation = FileAllocation::paged(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(990),
            page_size,
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(ByteLength::new(100), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(1_024));
        let range = FileRange::from_relative(BaseAddress::ZERO, placed, 100).unwrap();
        assert!(range.within_single_physical_sector());
        assert_eq!(placed.get() / 1_000, (placed.get() + 99) / 1_000);
        let (metadata_gaps, large_gaps) = allocation.take_paged_sections();
        assert_eq!(
            metadata_gaps,
            [
                FreeSection {
                    addr: RelativeAddress::new(990),
                    size: 10,
                },
                FreeSection {
                    addr: RelativeAddress::new(1_000),
                    size: 24,
                },
            ]
        );
        assert!(large_gaps.is_empty());
    }

    #[rstest]
    #[case::page_600_cursor_1200_size_350(600, 1_200, 350, 2_048, 1_200, 600, 1_800, 248)]
    #[case::page_600_cursor_2400_size_470(600, 2_400, 470, 3_072, 2_400, 600, 3_000, 72)]
    fn paged_page_aligned_next_page_sector_skip_classifies_whole_page_as_large(
        #[case] page: u64,
        #[case] start: u64,
        #[case] len: u64,
        #[case] expected_placed: u64,
        #[case] expected_large_addr: u64,
        #[case] expected_large_len: u64,
        #[case] expected_meta_addr: u64,
        #[case] expected_meta_len: u64,
    ) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let page_size = FileSpacePageSize::try_from(page).unwrap();
        let mut allocation = FileAllocation::paged(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(start),
            page_size,
        )
        .unwrap();
        let placed = allocation
            .reserve_in_physical_sector(ByteLength::new(len), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(placed, RelativeAddress::new(expected_placed));
        let range = FileRange::from_relative(BaseAddress::ZERO, placed, len).unwrap();
        assert!(range.within_single_physical_sector());
        assert_eq!(placed.get() / page, (placed.get() + len - 1) / page);

        let (metadata_gaps, large_gaps) = allocation.take_paged_sections();
        assert_eq!(
            large_gaps,
            [FreeSection {
                addr: RelativeAddress::new(expected_large_addr),
                size: expected_large_len,
            }]
        );
        assert_eq!(
            metadata_gaps,
            [FreeSection {
                addr: RelativeAddress::new(expected_meta_addr),
                size: expected_meta_len,
            }]
        );
        for section in &metadata_gaps {
            assert!(section.size < page);
            assert_eq!(
                section.addr.get() / page,
                (section.addr.get() + section.size - 1) / page
            );
        }
    }

    #[test]
    fn indexed_classic_allocation_retains_and_reuses_many_sector_alignment_gaps() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::ZERO,
            RelativeAddress::new(48),
            true,
            Some(ByteLength::new(1)),
        )
        .unwrap();
        for _ in 0..500 {
            let addr = allocation
                .reserve_in_physical_sector(ByteLength::new(96), AllocationClass::Metadata)
                .unwrap();
            let range = FileRange::from_relative(BaseAddress::ZERO, addr, 96).unwrap();
            assert!(range.within_single_physical_sector());
        }
        let retained_before = reusable_count(&allocation);
        assert!(retained_before >= 80);
        let reused = allocation
            .reserve_in_physical_sector(ByteLength::new(31), AllocationClass::Metadata)
            .unwrap();
        assert_eq!(reused, RelativeAddress::new(992));
        let AllocationMode::Classic {
            space: Some(space), ..
        } = &allocation.mode
        else {
            panic!("expected indexed flat space");
        };
        let in_memory: Vec<_> = space.reusable_sections().collect();
        assert!(in_memory.windows(2).all(|w| w[0].end() < w[1].start()));
        let (_, manager) = allocation.finish_persisted().unwrap();
        let manager = manager.unwrap();
        let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
        let mut sections = hdf5_pure_format::__private::parse_section_info(
            widths,
            manager.section_list(),
            manager.header_address,
            &header,
        )
        .unwrap();
        sections.sort_by_key(|section| section.addr);
        assert_eq!(sections.len(), in_memory.len());
        assert!(
            sections
                .windows(2)
                .all(|w| w[0].addr.get() + w[0].size < w[1].addr.get())
        );
        assert!(sections.contains(&FreeSection {
            addr: RelativeAddress::new(432),
            size: 80,
        }));
        assert!(sections.contains(&FreeSection {
            addr: RelativeAddress::new(1_023),
            size: 1,
        }));
    }

    #[rstest]
    #[case::direct(None, false, None)]
    #[case::aggr(None, true, None)]
    #[case::fsm_aggr(None, true, Some(1))]
    #[case::page_512(Some(512), false, None)]
    #[case::page_600(Some(600), false, None)]
    #[case::page_4096(Some(4_096), false, None)]
    fn reserve_header_with_sector_tail_keeps_tail_single_sector_for_every_start_phase(
        #[case] page_bytes: Option<u64>,
        #[case] aggregated: bool,
        #[case] threshold: Option<u64>,
        #[values(354, 600, 1_010, 4_080)] messages_len: usize,
    ) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
        let tail = HeaderTailSectorPlan::root(prefix, messages_len, 20).unwrap();
        let mut saw_nonzero_nil = false;
        for phase in 0..PHYSICAL_SECTOR_SIZE {
            let start = RelativeAddress::new(4_096 + phase);
            let mut allocation = match page_bytes {
                Some(page) => FileAllocation::paged(
                    widths,
                    BaseAddress::ZERO,
                    start,
                    FileSpacePageSize::try_from(page).unwrap(),
                )
                .unwrap(),
                None => FileAllocation::with_widths(
                    widths,
                    BaseAddress::ZERO,
                    start,
                    aggregated,
                    threshold.map(ByteLength::new),
                )
                .unwrap(),
            };
            let (addr, nil_padding, total_len) =
                allocation.reserve_header_with_sector_tail(tail).unwrap();
            assert_eq!(total_len.get(), tail.total_len(nil_padding).unwrap() as u64);
            let tail_start = addr.get() + total_len.get() - tail.tail_len() as u64;
            let tail_last = addr.get() + total_len.get() - 1;
            assert_eq!(
                tail_start / PHYSICAL_SECTOR_SIZE,
                tail_last / PHYSICAL_SECTOR_SIZE,
                "phase={phase} messages_len={messages_len} addr={addr:?} nil={nil_padding}"
            );
            if nil_padding > 0 {
                saw_nonzero_nil = true;
            }
        }
        if messages_len > 512 && page_bytes.is_none() {
            assert!(saw_nonzero_nil);
        }
    }

    #[test]
    fn reserve_header_with_sector_tail_caps_continuation_probes_and_leaves_root_unbounded() {
        let widths = FormatWidths::from_sizes(4, 2).unwrap();
        let eoa = RelativeAddress::new(530_000);
        let tail = HeaderTailSectorPlan::continuation(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            64_500,
            512,
        )
        .unwrap();
        assert_eq!(tail.total_len(0).unwrap(), 64_508);

        let slot0_start = 65_536 + (509 + 512 - ((64_508 - 512) % 512)) % 512;
        let probe1_nil = tail
            .required_nil_padding_at_least(PhysicalAddress::new(slot0_start), 0)
            .unwrap();
        assert_eq!(probe1_nil, 515);
        let probe1_len = tail.total_len(probe1_nil).unwrap() as u64;
        let slot1_start = 196_608 + (1 + 512 - ((probe1_len - 512) % 512)) % 512;
        let probe2_nil = tail
            .required_nil_padding_at_least(PhysicalAddress::new(slot1_start), probe1_nil)
            .unwrap();
        assert_eq!(probe2_nil, 1_026);
        let probe2_len = tail.total_len(probe2_nil).unwrap() as u64;
        let slot2_start = 327_680 + (1 + 512 - ((probe2_len - 512) % 512)) % 512;
        let probe3_nil = tail
            .required_nil_padding_at_least(PhysicalAddress::new(slot2_start), probe2_nil)
            .unwrap();
        assert_eq!(probe3_nil, 1_537);
        let probe3_len = tail.total_len(probe3_nil).unwrap() as u64;
        assert!(probe3_len > u64::from(u16::MAX));
        let slot3_start = 458_752 + (512 - ((probe3_len - 512) % 512)) % 512;
        assert!(
            tail.is_tail_within_single_sector(PhysicalAddress::new(slot3_start), probe3_nil)
                .unwrap()
        );

        let mut space = IndexedFlatSpace::new(ByteLength::new(1));
        for &(start, len) in &[
            (slot0_start, probe1_len - 1),
            (slot1_start, probe2_len - 1),
            (slot2_start, u64::from(u16::MAX)),
            (slot3_start, probe3_len + 512),
        ] {
            space
                .release_freed(
                    eoa,
                    [Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()],
                )
                .unwrap();
        }
        let mut allocation = FileAllocation {
            widths,
            base: BaseAddress::ZERO,
            end: eoa,
            mode: AllocationMode::Classic {
                aggregates: None,
                space: Some(space),
            },
        };
        let (addr, nil_padding, total_len) =
            allocation.reserve_header_with_sector_tail(tail).unwrap();
        assert_eq!(addr, eoa);
        assert_eq!(
            u64::from(u16::try_from(total_len.get()).unwrap()),
            total_len.get()
        );
        assert!(nil_padding <= 515);
        assert!(
            tail.is_tail_within_single_sector(PhysicalAddress::new(addr.get()), nil_padding)
                .unwrap()
        );

        let large_root = HeaderTailSectorPlan::root(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            70_000,
            20,
        )
        .unwrap();
        let (root_addr, root_nil, root_len) = allocation
            .reserve_header_with_sector_tail(large_root)
            .unwrap();
        assert!(root_len.get() > u64::from(u16::MAX));
        assert!(
            large_root
                .is_tail_within_single_sector(PhysicalAddress::new(root_addr.get()), root_nil)
                .unwrap()
        );
    }

    #[test]
    fn reserve_header_with_sector_tail_rejects_oversized_continuation_without_advancing_end() {
        let widths = FormatWidths::from_sizes(4, 2).unwrap();
        let tail = HeaderTailSectorPlan::continuation(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            65_520,
            512,
        )
        .unwrap();
        assert_eq!(tail.total_len(0).unwrap(), 65_528);

        let phase = 512 - ((65_528 - 512) % 512) + 1;
        let eoa = RelativeAddress::new(4_096 + phase);
        assert!(
            !tail
                .is_tail_within_single_sector(PhysicalAddress::new(eoa.get()), 0)
                .unwrap()
        );
        let required_nil = tail
            .required_nil_padding_at_least(PhysicalAddress::new(eoa.get()), 0)
            .unwrap();
        let expected_len = tail.total_len(required_nil).unwrap() as u64;

        let mut allocation =
            FileAllocation::with_widths(widths, BaseAddress::ZERO, eoa, false, None).unwrap();
        let error = allocation
            .reserve_header_with_sector_tail(tail)
            .unwrap_err();
        assert_eq!(
            error,
            FormatError::LengthTooLarge {
                length: expected_len,
                length_size: 2,
            }
        );
        assert_eq!(allocation.end(), eoa);
    }

    #[test]
    fn reserve_header_with_sector_tail_resets_padding_when_reusable_space_runs_out() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let eoa = RelativeAddress::new(32_768);
        let tail = HeaderTailSectorPlan::continuation(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            4_000,
            512,
        )
        .unwrap();
        assert_eq!(tail.total_len(0).unwrap(), 4_008);

        let slot0_start = 4_096 + (509 + 512 - (4_008 - 512) % 512) % 512;
        assert_eq!(
            tail.required_nil_padding_at_least(PhysicalAddress::new(slot0_start), 0)
                .unwrap(),
            515
        );
        let slot1_start = 12_288 + (1 + 512 - (4_008 + 515 - 512) % 512);
        assert_eq!(
            tail.required_nil_padding_at_least(PhysicalAddress::new(slot1_start), 515)
                .unwrap(),
            1_026
        );

        let mut space = IndexedFlatSpace::new(ByteLength::new(1));
        for &(start, len) in &[(slot0_start, 4_100u64), (slot1_start, 4_600u64)] {
            space
                .release_freed(
                    eoa,
                    [Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()],
                )
                .unwrap();
        }
        let mut allocation = FileAllocation {
            widths,
            base: BaseAddress::ZERO,
            end: eoa,
            mode: AllocationMode::Classic {
                aggregates: None,
                space: Some(space),
            },
        };
        let (addr, nil_padding, total_len) =
            allocation.reserve_header_with_sector_tail(tail).unwrap();
        assert_eq!(addr, eoa);
        assert_eq!(total_len.get(), tail.total_len(nil_padding).unwrap() as u64);
        assert!(
            nil_padding <= 515,
            "carried reuse padding {nil_padding} to EOF"
        );
        assert!(
            tail.is_tail_within_single_sector(PhysicalAddress::new(addr.get()), nil_padding)
                .unwrap()
        );
    }
}

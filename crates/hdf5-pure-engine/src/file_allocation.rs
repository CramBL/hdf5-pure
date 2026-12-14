//! Stored-address allocation for new files.

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::SECTION_CLASS_SIMPLE;
use hdf5_pure_format::__private::write;
use hdf5_pure_space::__private::AggregationError;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::ClassicAggregators;
use hdf5_pure_space::__private::SessionSpace;

use crate::error::FormatError;
use crate::free_space_manager::EncodedManager;

/// Reserves stored-address ranges by direct append or through metadata and raw aggregates.
pub struct FileAllocation {
    widths: FormatWidths,
    base: BaseAddress,
    end: RelativeAddress,
    aggregates: Option<ClassicAggregators>,
    space: SessionSpace,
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
            aggregates: aggregated.then(ClassicAggregators::new),
            space: SessionSpace::from_strategy(
                threshold.map(|_| FileSpaceStrategy::FsmAggr),
                threshold.unwrap_or(ByteLength::new(0)),
                FileSpacePageSize::DEFAULT,
            ),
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

    /// Checks a recorded EOA in stored and physical coordinates against the address width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if either coordinate exceeds the selected width,
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals that width's undefined marker, or
    /// [`FormatError::OffsetOverflow`] if resolving the physical address exceeds [`u64::MAX`].
    pub fn require_end(&self, end: RelativeAddress) -> Result<(), FormatError> {
        Self::require_address(self.widths, end.get())?;
        Self::require_address(self.widths, self.base.resolve(end)?.get())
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
        if let Some(extent) = self.space.allocate(length.length(), class) {
            return Ok(extent.start());
        }
        if let Some(mut aggregates) = self.aggregates {
            let allocation = aggregates
                .allocate(self.end, length, class)
                .map_err(|error| match error {
                    AggregationError::OffsetOverflow { offset, length } => {
                        FormatError::OffsetOverflow { offset, length }
                    }
                    AggregationError::EndOfAllocationTooSmall { .. } => {
                        FormatError::Internal("aggregate reservation exceeds the writer EOA".into())
                    }
                })?;
            let end = allocation.end_of_allocation();
            self.require_end(end)?;
            self.aggregates = Some(aggregates);
            self.end = end;
            if let Some(end) = self.space.release_freed(self.end, allocation.released()) {
                self.end = end;
            }
            Ok(allocation.extent().start())
        } else {
            let address = self.end;
            let end = self.end.checked_add(length.get())?;
            self.require_end(end)?;
            self.end = end;
            Ok(address)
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
        let sections = self.space.reusable_sections().map(|extent| FreeSection {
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
        if let Some(aggregates) = &mut self.aggregates {
            let released = aggregates.reset(self.end).map_err(|error| match error {
                AggregationError::OffsetOverflow { offset, length } => {
                    FormatError::OffsetOverflow { offset, length }
                }
                AggregationError::EndOfAllocationTooSmall { .. } => {
                    FormatError::Internal("aggregate reservation exceeds the writer EOA".into())
                }
            })?;
            self.end = released.end_of_allocation();
            if let Some(end) = self.space.release_freed(
                self.end,
                [AllocationClass::Metadata, AllocationClass::Raw]
                    .into_iter()
                    .filter_map(|class| persist.then(|| released.released(class)).flatten()),
            ) {
                self.end = end;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::BaseAddressExt;
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::RelativeAddressExt;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_format::__private::FreeSection;
    use hdf5_pure_format::__private::FreeSpaceManagerHeader;
    use hdf5_pure_space::__private::AllocationClass;
    use rstest::rstest;

    use super::FileAllocation;
    use crate::error::FormatError;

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
        assert_eq!(allocation.space.reusable_sections().count(), 0);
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
        assert_eq!(allocation.space.reusable_sections().count(), 0);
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
        let before = allocation.aggregates;
        assert_eq!(
            allocation.reserve(ByteLength::new(1), AllocationClass::Metadata),
            Err(FormatError::AddressTooLarge {
                address: start + 2_048,
                offset_size: 2
            })
        );
        assert_eq!(allocation.end().get(), start);
        assert_eq!(allocation.aggregates, before);
    }
}

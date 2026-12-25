use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{BaseAddress, FileSpacePageSize, FormatError, RelativeAddress};

/// The byte offset of the address base within a 512-byte physical sector.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SectorPhase(u16);

impl SectorPhase {
    pub(crate) const fn from_base(base: BaseAddress) -> Self {
        Self((base.get() % PHYSICAL_SECTOR_SIZE) as u16)
    }

    pub(crate) const fn get(self) -> u64 {
        self.0 as u64
    }

    /// Returns the byte offset of `address` within its physical sector.
    pub(crate) const fn offset_of(self, address: RelativeAddress) -> u64 {
        (address.get() % PHYSICAL_SECTOR_SIZE + self.get()) % PHYSICAL_SECTOR_SIZE
    }

    /// Returns the bytes remaining from `address` to the end of its physical sector.
    pub(crate) const fn remaining_at(self, address: RelativeAddress) -> u64 {
        PHYSICAL_SECTOR_SIZE - self.offset_of(address)
    }

    /// Advances `address` to the next physical sector boundary when `size` exceeds the remaining sector bytes.
    pub(crate) fn align_up(
        self,
        address: RelativeAddress,
        size: u64,
    ) -> Result<RelativeAddress, FormatError> {
        let remaining = self.remaining_at(address);
        if size <= remaining {
            Ok(address)
        } else {
            address.checked_add(remaining)
        }
    }

    /// Returns whether some page of `page_size` contains a contiguous `size`-byte range inside one physical sector.
    pub(crate) const fn fits_in_some_page(self, page_size: FileSpacePageSize, size: u64) -> bool {
        if size > PHYSICAL_SECTOR_SIZE {
            return false;
        }
        if page_size.get() == PHYSICAL_SECTOR_SIZE && self.0 != 0 {
            let split = PHYSICAL_SECTOR_SIZE - self.get();
            let max_piece = if self.get() > split {
                self.get()
            } else {
                split
            };
            size <= max_piece
        } else {
            true
        }
    }

    /// Returns the longest contiguous part of the window inside one physical sector.
    pub(crate) fn capacity_within_window(
        self,
        window_start: RelativeAddress,
        window_len: u64,
    ) -> u64 {
        let head = window_len.min(self.remaining_at(window_start));
        head.max((window_len - head).min(PHYSICAL_SECTOR_SIZE))
    }

    pub(crate) fn place_within_window(
        self,
        window_start: RelativeAddress,
        window_len: u64,
        size: u64,
    ) -> Option<RelativeAddress> {
        if size > window_len {
            return None;
        }
        let sector_remaining = self.remaining_at(window_start);
        if size <= sector_remaining {
            window_start.checked_add(size).ok()?;
            return Some(window_start);
        }
        if sector_remaining <= window_len - size {
            let aligned = window_start.checked_add(sector_remaining).ok()?;
            aligned.checked_add(size).ok()?;
            return Some(aligned);
        }
        None
    }

    /// Returns the number of consecutive pages after which physical sector alignment repeats.
    pub(crate) const fn page_period(page_size: FileSpacePageSize) -> u64 {
        let shift = if page_size.get().trailing_zeros() < PHYSICAL_SECTOR_SIZE.trailing_zeros() {
            page_size.get().trailing_zeros()
        } else {
            PHYSICAL_SECTOR_SIZE.trailing_zeros()
        };
        PHYSICAL_SECTOR_SIZE >> shift
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
    use hdf5_pure_core::{BaseAddress, FileSpacePageSize, FormatError, RelativeAddress};
    use rstest::rstest;

    use super::SectorPhase;

    #[rstest]
    #[case::zero_base(0, 0, 0, 512)]
    #[case::aligned_base(512, 0, 0, 512)]
    #[case::unaligned_base_at_zero(100, 0, 100, 412)]
    #[case::unaligned_base_at_sector_boundary(100, 412, 0, 512)]
    #[case::userblock_plus_offset(512 + 37, 475, 0, 512)]
    #[case::userblock_plus_unaligned(512 + 37, 474, 511, 1)]
    fn sector_offset_and_remaining_reflect_base_phase(
        #[case] base: u64,
        #[case] relative: u64,
        #[case] expected_offset: u64,
        #[case] expected_remaining: u64,
    ) {
        let phase = SectorPhase::from_base(BaseAddress::new(base));
        let address = RelativeAddress::new(relative);
        assert_eq!(phase.offset_of(address), expected_offset);
        assert_eq!(phase.remaining_at(address), expected_remaining);
    }

    #[rstest]
    #[case::fits_in_current(0, 100, 412, 100)]
    #[case::straddles_by_one(0, 100, 413, 512)]
    #[case::unaligned_base_fits(100, 0, 412, 0)]
    #[case::unaligned_base_advances(100, 0, 413, 412)]
    #[case::unaligned_base_full_sector(549, 10, 512, 475)]
    fn align_up_produces_single_physical_sector_start(
        #[case] base: u64,
        #[case] relative: u64,
        #[case] size: u64,
        #[case] expected: u64,
    ) {
        let base_addr = BaseAddress::new(base);
        let phase = SectorPhase::from_base(base_addr);
        let start = phase
            .align_up(RelativeAddress::new(relative), size)
            .unwrap();
        assert_eq!(start, RelativeAddress::new(expected));
        let range = FileRange::from_relative(base_addr, start, size).unwrap();
        assert!(range.within_single_physical_sector());
    }

    #[test]
    fn align_up_reports_overflow_past_u64_max() {
        let phase = SectorPhase::from_base(BaseAddress::ZERO);
        let start = RelativeAddress::new(u64::MAX - 10);
        assert_eq!(
            phase.align_up(start, 20),
            Err(FormatError::OffsetOverflow {
                offset: u64::MAX - 10,
                length: 11,
            })
        );
    }

    #[rstest]
    #[case::page_512_zero_phase(512, 0, 512, true)]
    #[case::page_512_phase_100_fits(512, 100, 412, true)]
    #[case::page_512_phase_100_too_large(512, 100, 413, false)]
    #[case::page_512_phase_400_fits(512, 400, 400, true)]
    #[case::page_512_phase_400_too_large(512, 400, 401, false)]
    #[case::page_513_phase_100_full_sector(513, 100, 512, true)]
    #[case::page_600_phase_37_full_sector(600, 37, 512, true)]
    #[case::page_4096_phase_100_full_sector(4096, 100, 512, true)]
    #[case::oversized_exceeds_sector(4096, 0, PHYSICAL_SECTOR_SIZE + 1, false)]
    fn fits_in_some_page_identifies_impossible_512_byte_page_phases(
        #[case] page: u64,
        #[case] base: u64,
        #[case] size: u64,
        #[case] expected: bool,
    ) {
        let phase = SectorPhase::from_base(BaseAddress::new(base));
        let page_size = FileSpacePageSize::try_from(page).unwrap();
        assert_eq!(phase.fits_in_some_page(page_size, size), expected);
    }

    #[rstest]
    #[case::page_512(512, 1)]
    #[case::page_513(513, 512)]
    #[case::page_600(600, 64)]
    #[case::page_700(700, 128)]
    #[case::page_768(768, 2)]
    #[case::page_1000(1000, 64)]
    #[case::page_4096(4096, 1)]
    fn page_period_computes_exact_phase_cycle_length(#[case] page: u64, #[case] expected: u64) {
        let page_size = FileSpacePageSize::try_from(page).unwrap();
        assert_eq!(SectorPhase::page_period(page_size), expected);
    }
}

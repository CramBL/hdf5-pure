//! Physical file ranges and borrowed bytes associated with them.

use crate::address::{BaseAddress, BaseAddressExt as _, PhysicalAddress, RelativeAddress};
use crate::address_range::{AddressRange, AddressRangeExt as _};
use crate::error::FormatError;
use crate::metadata_bytes::MetadataBytes;
use crate::metadata_bytes::MetadataBytesExt as _;

/// Borrowed bytes associated with a physical file range.
///
/// The byte count equals the range length. The caller asserts that the bytes represent the
/// range, without verification of their source or its revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileRegion<'a> {
    range: FileRange,
    bytes: &'a [u8],
}

impl<'a> FileRegion<'a> {
    /// Associates `bytes` with their physical range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FileRegionLengthMismatch`] if the byte count differs from the
    /// range length.
    pub fn new(range: FileRange, bytes: &'a [u8]) -> Result<Self, FormatError> {
        if range.length() != bytes.len() as u64 {
            return Err(FormatError::FileRegionLengthMismatch {
                range_length: range.length(),
                bytes_length: bytes.len() as u64,
            });
        }
        Ok(Self { range, bytes })
    }

    /// Returns the physical range associated with these bytes.
    pub const fn range(self) -> FileRange {
        self.range
    }

    /// Returns the borrowed bytes for the entire range.
    pub const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Borrows the bytes for a contained physical range.
    ///
    /// An empty range at either endpoint is contained.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `required` is outside this region's range.
    pub fn subregion(self, required: FileRange) -> Result<Self, FormatError> {
        let Self { range, bytes } = self;
        let insufficient = || FormatError::InsufficientRegion {
            required_start: required.start().get(),
            required_length: required.length(),
            provided_start: range.start().get(),
            provided_length: range.length(),
        };
        if !range.contains(required) {
            return Err(insufficient());
        }
        let start = required.start().get() - range.start().get();
        let end = required.end().get() - range.start().get();
        let bytes = usize::try_from(start)
            .ok()
            .zip(usize::try_from(end).ok())
            .and_then(|(start, end)| bytes.get(start..end))
            .ok_or_else(insufficient)?;
        Ok(Self {
            range: required,
            bytes,
        })
    }
}

impl<'a> From<&'a MetadataBytes<'_>> for FileRegion<'a> {
    /// Borrows the owner's bytes and their checked physical range.
    #[inline]
    fn from(bytes: &'a MetadataBytes<'_>) -> Self {
        Self {
            range: bytes.range(),
            bytes: bytes.as_ref(),
        }
    }
}

/// A checked half-open interval of physical byte positions.
///
/// The interval includes its start and excludes its end. Its length may be zero, and both
/// endpoints are represented as [`u64`] on every platform.
///
/// Ranges are ordered first by start and then by end. Use [`precedes`](Self::precedes) to compare
/// the positions of disjoint ranges.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FileRange {
    range: AddressRange<PhysicalAddress>,
}

impl FileRange {
    /// Creates an interval beginning at `start` and spanning `length` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`].
    #[inline]
    pub fn new(start: PhysicalAddress, length: u64) -> Result<Self, FormatError> {
        Ok(Self {
            range: AddressRange::new(start, length)?,
        })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private range helper behind #[doc(hidden)] __private"
    )]
    pub fn from_relative(
        base: BaseAddress,
        start: RelativeAddress,
        length: u64,
    ) -> Result<Self, FormatError> {
        Self::new(base.resolve(start)?, length)
    }

    /// Returns the inclusive start position.
    pub const fn start(self) -> PhysicalAddress {
        self.range.start()
    }

    /// Returns the number of bytes between the endpoints.
    pub const fn length(self) -> u64 {
        self.range.end().get() - self.range.start().get()
    }

    /// Returns the exclusive end position.
    pub const fn end(self) -> PhysicalAddress {
        self.range.end()
    }

    /// Returns `true` if both endpoints of `required` lie within this interval's endpoints.
    ///
    /// An empty range at either endpoint is contained.
    #[inline]
    pub fn contains(self, required: Self) -> bool {
        self.range.contains(required.range)
    }

    /// Returns `true` if the intervals have at least one byte in common.
    ///
    /// Empty and adjacent intervals do not overlap.
    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        self.range.overlaps(other.range)
    }

    /// Returns the nonempty physical interval common to both ranges, or `None` if they do not
    /// overlap.
    #[inline]
    pub fn intersection(self, other: Self) -> Option<Self> {
        self.range
            .intersection(other.range)
            .map(|range| Self { range })
    }

    /// Returns `true` if either interval's end equals the other's start.
    ///
    /// An empty interval adjoins any interval with an endpoint at that position, including
    /// another empty interval.
    #[inline]
    pub fn adjoins(self, other: Self) -> bool {
        self.range.adjoins(other.range)
    }

    /// Returns `true` if this interval ends at or before `other` starts.
    ///
    /// Adjacent intervals satisfy this relation. Two empty intervals at the same position each
    /// precede the other.
    #[inline]
    pub fn precedes(self, other: Self) -> bool {
        self.range.precedes(other.range)
    }

    #[must_use]
    pub const fn within_single_physical_sector(self) -> bool {
        if self.length() == 0 {
            return true;
        }
        let first_sector = self.start().get() / PHYSICAL_SECTOR_SIZE;
        let last_sector = (self.end().get() - 1) / PHYSICAL_SECTOR_SIZE;
        first_sector == last_sector
    }

    /// Returns the interval with the same physical endpoints.
    pub const fn range(self) -> AddressRange<PhysicalAddress> {
        self.range
    }

    /// Borrows the bytes within this range from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if this range extends past `bytes`.
    pub fn slice(self, bytes: &[u8]) -> Result<&[u8], FormatError> {
        self.range.slice(bytes)
    }

    /// Checks that this range ends at or before `available`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if this range ends past `available`.
    pub fn require_within(self, available: u64) -> Result<(), FormatError> {
        self.range.require_within(available)
    }
}

pub const PHYSICAL_SECTOR_SIZE: u64 = 512;

const _: () = {
    assert!(size_of::<FileRange>() == 16);
};

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::BaseAddress;
    use super::FileRange;
    use super::FileRegion;
    use super::FormatError;
    use super::PHYSICAL_SECTOR_SIZE;
    use super::PhysicalAddress;
    use super::RelativeAddress;

    #[rstest]
    #[case::zero(0, 0)]
    #[case::empty_at_end(u64::MAX, 0)]
    #[case::ordinary(512, 96)]
    #[case::end(u64::MAX - 96, 96)]
    fn range_preserves_its_start_length_and_end(#[case] start: u64, #[case] length: u64) {
        let range = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        assert_eq!(range.start().get(), start);
        assert_eq!(range.length(), length);
        assert_eq!(range.end().get(), start + length);
    }

    #[rstest]
    #[case::one(u64::MAX, 1)]
    #[case::many(u64::MAX - 1, 512)]
    fn range_rejects_end_overflow(#[case] start: u64, #[case] length: u64) {
        assert_eq!(
            FileRange::new(PhysicalAddress::new(start), length).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: start,
                length
            }
        );
    }

    #[rstest]
    #[case::empty(0, &[])]
    #[case::ordinary(512, &[1, 2, 3])]
    #[case::large(u64::MAX - 3, &[1, 2, 3])]
    fn region_preserves_range_and_borrows_bytes(#[case] start: u64, #[case] bytes: &[u8]) {
        let range = FileRange::new(PhysicalAddress::new(start), bytes.len() as u64).unwrap();
        let region = FileRegion::new(range, bytes).unwrap();
        assert_eq!(region.range(), range);
        assert_eq!(region.bytes(), bytes);
        assert_eq!(region.bytes().as_ptr(), bytes.as_ptr());
    }

    #[rstest]
    #[case::short(4, &[1, 2, 3])]
    #[case::long(2, &[1, 2, 3])]
    #[case::empty_buffer(1, &[])]
    #[case::empty_range(0, &[1])]
    fn region_rejects_byte_length_mismatch(#[case] length: u64, #[case] bytes: &[u8]) {
        let range = FileRange::new(PhysicalAddress::new(512), length).unwrap();
        assert_eq!(
            FileRegion::new(range, bytes).unwrap_err(),
            FormatError::FileRegionLengthMismatch {
                range_length: length,
                bytes_length: bytes.len() as u64,
            }
        );
    }

    #[rstest]
    #[case::whole(512, 4, &[1, 2, 3, 4])]
    #[case::prefix(512, 2, &[1, 2])]
    #[case::middle(513, 2, &[2, 3])]
    #[case::suffix(514, 2, &[3, 4])]
    #[case::empty_start(512, 0, &[])]
    #[case::empty_middle(514, 0, &[])]
    #[case::empty_end(516, 0, &[])]
    fn subregion_borrows_the_contained_range(
        #[case] start: u64,
        #[case] length: u64,
        #[case] expected: &[u8],
    ) {
        let region = FileRegion::new(
            FileRange::new(PhysicalAddress::new(512), 4).unwrap(),
            &[1, 2, 3, 4],
        )
        .unwrap();
        let required = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        assert!(region.range().contains(required));
        let subregion = region.subregion(required).unwrap();
        assert_eq!(subregion.range(), required);
        assert_eq!(subregion.bytes(), expected);
        assert_eq!(
            subregion.bytes().as_ptr(),
            region
                .bytes()
                .get(usize::try_from(start - 512).unwrap()..)
                .unwrap()
                .as_ptr()
        );
    }

    #[rstest]
    #[case::before(511, 1)]
    #[case::after(516, 1)]
    #[case::partial_before(511, 2)]
    #[case::partial_after(515, 2)]
    #[case::enclosing(511, 6)]
    #[case::empty_before(511, 0)]
    #[case::empty_after(517, 0)]
    fn subregion_rejects_an_uncontained_range(#[case] start: u64, #[case] length: u64) {
        let provided = FileRange::new(PhysicalAddress::new(512), 4).unwrap();
        let region = FileRegion::new(provided, &[1, 2, 3, 4]).unwrap();
        let required = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        assert!(!provided.contains(required));
        assert_eq!(
            region.subregion(required).unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: start,
                required_length: length,
                provided_start: 512,
                provided_length: 4,
            }
        );
    }

    #[test]
    fn an_empty_region_contains_only_its_position() {
        let range = FileRange::new(PhysicalAddress::new(u64::MAX), 0).unwrap();
        let region = FileRegion::new(range, &[]).unwrap();
        assert_eq!(region.subregion(range).unwrap(), region);
        let required = FileRange::new(PhysicalAddress::new(u64::MAX - 1), 0).unwrap();
        assert_eq!(
            region.subregion(required).unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: u64::MAX - 1,
                required_length: 0,
                provided_start: u64::MAX,
                provided_length: 0,
            }
        );
    }

    #[test]
    fn subregion_indexes_local_bytes_at_a_large_physical_address() {
        let start = u64::MAX - 4;
        let region = FileRegion::new(
            FileRange::new(PhysicalAddress::new(start), 4).unwrap(),
            &[1, 2, 3, 4],
        )
        .unwrap();
        let required = FileRange::new(PhysicalAddress::new(start + 1), 2).unwrap();
        assert_eq!(region.subregion(required).unwrap().bytes(), &[2, 3]);
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn region_accepts_a_physical_address_above_usize_max() {
        let start = PhysicalAddress::new(usize::MAX as u64 + 1);
        let range = FileRange::new(start, 2).unwrap();
        let region = FileRegion::new(range, &[1, 2]).unwrap();
        assert_eq!(region.range().start(), start);
        assert_eq!(region.subregion(range).unwrap().bytes(), &[1, 2]);
    }

    #[rstest]
    #[case::empty_at_zero(0, 0, true)]
    #[case::empty_at_sector_boundary(PHYSICAL_SECTOR_SIZE, 0, true)]
    #[case::empty_at_u64_max(u64::MAX, 0, true)]
    #[case::first_byte_of_sector(0, 1, true)]
    #[case::last_byte_of_sector(PHYSICAL_SECTOR_SIZE - 1, 1, true)]
    #[case::aligned_full_first_sector(0, PHYSICAL_SECTOR_SIZE, true)]
    #[case::aligned_full_second_sector(PHYSICAL_SECTOR_SIZE, PHYSICAL_SECTOR_SIZE, true)]
    #[case::tail_of_first_sector(1, PHYSICAL_SECTOR_SIZE - 1, true)]
    #[case::misaligned_full_sector_length(1, PHYSICAL_SECTOR_SIZE, false)]
    #[case::exceeds_sector_by_one(0, PHYSICAL_SECTOR_SIZE + 1, false)]
    #[case::straddles_first_boundary_by_one(PHYSICAL_SECTOR_SIZE - 1, 2, false)]
    #[case::straddles_second_boundary_by_one(2 * PHYSICAL_SECTOR_SIZE - 1, 2, false)]
    #[case::last_sector_below_u64_max(u64::MAX - (PHYSICAL_SECTOR_SIZE - 1), PHYSICAL_SECTOR_SIZE - 1, true)]
    #[case::straddles_last_sector_boundary(u64::MAX - PHYSICAL_SECTOR_SIZE, 2, false)]
    fn physical_range_reports_single_sector_containment(
        #[case] start: u64,
        #[case] length: u64,
        #[case] expected: bool,
    ) {
        let range = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        assert_eq!(range.within_single_physical_sector(), expected);
    }

    #[rstest]
    #[case::aligned_userblock_full_sector(512, 0, 512, true)]
    #[case::aligned_userblock_misaligned_full_sector(512, 1, 512, false)]
    #[case::unaligned_base_fits_before_boundary(100, 0, 412, true)]
    #[case::unaligned_base_straddles_boundary(100, 0, 413, false)]
    #[case::unaligned_base_realigns_to_second_sector(100, 412, 512, true)]
    #[case::unaligned_base_empty_range(100, 412, 0, true)]
    fn relative_range_checks_physical_sector_after_applying_base_address(
        #[case] base: u64,
        #[case] relative_start: u64,
        #[case] length: u64,
        #[case] expected: bool,
    ) {
        let range = FileRange::from_relative(
            BaseAddress::new(base),
            RelativeAddress::new(relative_start),
            length,
        )
        .unwrap();
        assert_eq!(range.start().get(), base + relative_start);
        assert_eq!(range.within_single_physical_sector(), expected);
    }

    #[rstest]
    #[case::base_resolution_overflow(512, u64::MAX - 100, 1, u64::MAX - 100, 512)]
    #[case::end_resolution_overflow(100, u64::MAX - 100, 1, u64::MAX, 1)]
    #[case::full_sector_at_u64_max_overflow(0, u64::MAX - 511, 512, u64::MAX - 511, 512)]
    fn relative_range_rejects_address_and_length_overflow(
        #[case] base: u64,
        #[case] relative_start: u64,
        #[case] length: u64,
        #[case] expected_offset: u64,
        #[case] expected_length: u64,
    ) {
        assert_eq!(
            FileRange::from_relative(
                BaseAddress::new(base),
                RelativeAddress::new(relative_start),
                length,
            )
            .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: expected_offset,
                length: expected_length,
            }
        );
    }
}

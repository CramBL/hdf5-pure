//! Checked byte intervals with endpoints in one address coordinate system.

use core::mem;
use core::num::NonZeroU64;

use crate::address::Address;
use crate::error::FormatError;

/// A checked half-open interval in one address coordinate system.
///
/// The start is inclusive and the end is exclusive. The length may be zero, and both endpoints
/// fit in [`u64`]. Only [`RelativeAddress`](crate::RelativeAddress) and
/// [`PhysicalAddress`](crate::PhysicalAddress) are supported as address types.
///
/// Ranges are ordered first by start and then by end. Use [`precedes`](Self::precedes) to compare
/// the positions of disjoint ranges.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{AddressRange, PhysicalAddress};
///
/// let range = AddressRange::new(PhysicalAddress::new(512), 96)?;
/// assert_eq!(range.start(), PhysicalAddress::new(512));
/// assert_eq!(range.end(), PhysicalAddress::new(608));
/// assert_eq!(range.length(), 96);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
///
/// Ranges in different coordinate systems cannot be compared:
///
/// ```compile_fail,E0308
/// use hdf5_pure_core::{AddressRange, PhysicalAddress, RelativeAddress};
///
/// fn compare(relative: AddressRange<RelativeAddress>, physical: AddressRange<PhysicalAddress>) {
///     let _ = relative == physical;
/// }
/// ```
///
/// Geometric operations also require matching coordinate types:
///
/// ```compile_fail,E0308
/// use hdf5_pure_core::{AddressRange, PhysicalAddress, RelativeAddress};
///
/// fn intersect(relative: AddressRange<RelativeAddress>, physical: AddressRange<PhysicalAddress>) {
///     let _ = relative.intersection(physical);
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AddressRange<A> {
    start: A,
    end: A,
}

impl<A> AddressRange<A> {
    /// Creates an interval beginning at `start` and spanning `length` bytes.
    ///
    /// The interval is empty when `length` is zero, including at the maximum address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`].
    pub fn new(start: A, length: u64) -> Result<Self, FormatError>
    where
        A: Address,
    {
        Ok(Self {
            start,
            end: start.checked_add(length)?,
        })
    }

    /// Returns the inclusive start address in this interval's coordinate system.
    #[must_use]
    pub const fn start(self) -> A
    where
        A: Copy,
    {
        self.start
    }

    /// Returns the exclusive end address in this interval's coordinate system.
    #[must_use]
    pub const fn end(self) -> A
    where
        A: Copy,
    {
        self.end
    }

    /// Returns the number of bytes between the endpoints.
    #[must_use]
    pub fn length(self) -> u64
    where
        A: Address,
    {
        // Construction and intersection preserve endpoint order.
        self.end.get() - self.start.get()
    }

    /// Returns `true` if the endpoints are equal.
    #[must_use]
    pub fn is_empty(self) -> bool
    where
        A: Address,
    {
        self.start == self.end
    }

    /// Returns `true` if both endpoints of `required` lie within this interval's endpoints.
    ///
    /// An empty interval at either endpoint is contained.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AddressRange, PhysicalAddress};
    ///
    /// let range = AddressRange::new(PhysicalAddress::new(512), 96)?;
    /// let at_end = AddressRange::new(range.end(), 0)?;
    /// assert!(range.contains(at_end));
    /// assert!(!range.overlaps(at_end));
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    #[must_use]
    pub fn contains(self, required: Self) -> bool
    where
        A: Address,
    {
        self.start <= required.start && required.end <= self.end
    }

    /// Returns `true` if the intervals have at least one byte in common.
    ///
    /// Empty and adjacent intervals do not overlap.
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool
    where
        A: Address,
    {
        !self.is_empty() && !other.is_empty() && self.start < other.end && other.start < self.end
    }

    /// Returns the nonempty interval common to both ranges, or `None` if they do not overlap.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AddressRange, PhysicalAddress};
    ///
    /// let left = AddressRange::new(PhysicalAddress::new(512), 96)?;
    /// let right = AddressRange::new(PhysicalAddress::new(576), 64)?;
    /// let common = left.intersection(right).unwrap();
    /// assert_eq!(common, AddressRange::new(PhysicalAddress::new(576), 32)?);
    /// let adjacent = AddressRange::new(left.end(), 16)?;
    /// assert_eq!(left.intersection(adjacent), None);
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    #[must_use]
    pub fn intersection(self, other: Self) -> Option<Self>
    where
        A: Address,
    {
        let start = self.start.max(other.start);
        let end = self.end.min(other.end);
        if start < end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// Returns `true` if either interval's end equals the other's start.
    ///
    /// An empty interval adjoins any interval with an endpoint at that position, including
    /// another empty interval.
    #[must_use]
    pub fn adjoins(self, other: Self) -> bool
    where
        A: Address,
    {
        self.end == other.start || other.end == self.start
    }

    /// Returns `true` if this interval ends at or before `other` starts.
    ///
    /// Adjacent intervals satisfy this relation. Two empty intervals at the same position each
    /// precede the other.
    #[must_use]
    pub fn precedes(self, other: Self) -> bool
    where
        A: Address,
    {
        self.end <= other.start
    }
}

/// Bounds-checking and byte-slicing operations for [`AddressRange`].
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait AddressRangeExt<A>: Sized {
    /// Borrows the bytes within this range from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if this range extends past `bytes`.
    fn slice(self, bytes: &[u8]) -> Result<&[u8], FormatError>;

    /// Checks that this range ends at or before `available`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if this range ends past `available`.
    fn require_within(self, available: u64) -> Result<(), FormatError>;
}

#[doc(hidden)]
impl<A: Address> AddressRangeExt<A> for AddressRange<A> {
    fn slice(self, bytes: &[u8]) -> Result<&[u8], FormatError> {
        let available = bytes.len() as u64;
        self.require_within(available)?;
        usize::try_from(self.start.get())
            .ok()
            .zip(usize::try_from(self.end.get()).ok())
            .and_then(|(start, end)| bytes.get(start..end))
            .ok_or(FormatError::UnexpectedSourceEof {
                expected: self.end.get(),
                available,
            })
    }

    fn require_within(self, available: u64) -> Result<(), FormatError> {
        if self.end.get() > available {
            return Err(FormatError::UnexpectedSourceEof {
                expected: self.end.get(),
                available,
            });
        }
        Ok(())
    }
}

/// A checked interval with a positive byte length and a representable exclusive end.
///
/// Only [`RelativeAddress`](crate::RelativeAddress) and [`PhysicalAddress`](crate::PhysicalAddress)
/// are supported as address types. Workspace crates import this type from the hidden `__private`
/// module, outside the supported public API.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct NonEmptyRange<A> {
    start: A,
    length: NonZeroU64,
}

impl<A> NonEmptyRange<A> {
    /// Creates an interval beginning at `start` with the supplied positive byte length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the end exceeds [`u64::MAX`].
    pub fn new(start: A, length: NonZeroU64) -> Result<Self, FormatError>
    where
        A: Address,
    {
        start.checked_add(length.get())?;
        Ok(Self { start, length })
    }

    /// Returns the inclusive start address in this interval's coordinate system.
    pub const fn start(self) -> A
    where
        A: Copy,
    {
        self.start
    }

    /// Returns the exclusive end address in this interval's coordinate system.
    pub fn end(self) -> A
    where
        A: Address,
    {
        // Construction bounds the sum of the stored start and length.
        A::from_u64(self.start.get() + self.length.get())
    }

    /// Returns the positive number of bytes between the endpoints.
    pub const fn length(&self) -> NonZeroU64 {
        self.length
    }

    /// Returns the interval with the same endpoints and coordinate type.
    pub fn range(self) -> AddressRange<A>
    where
        A: Address,
    {
        AddressRange {
            start: self.start,
            end: self.end(),
        }
    }
}

const _: () = {
    use crate::address::{PhysicalAddress, RelativeAddress};

    assert!(mem::size_of::<AddressRange<RelativeAddress>>() == 16);
    assert!(mem::size_of::<AddressRange<PhysicalAddress>>() == 16);
    assert!(mem::size_of::<NonEmptyRange<RelativeAddress>>() == 16);
    assert!(mem::size_of::<NonEmptyRange<PhysicalAddress>>() == 16);
    assert!(mem::size_of::<Option<NonEmptyRange<RelativeAddress>>>() == 16);
    assert!(mem::size_of::<Option<NonEmptyRange<PhysicalAddress>>>() == 16);
};

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use core::fmt::Debug;

    use rstest::rstest;

    use super::*;
    use crate::address::{PhysicalAddress, RelativeAddress, RelativeAddressExt};

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn nonempty_ranges_preserve_positive_lengths<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
        #[values((512, 96), (u64::MAX - 1, 1), (0, u64::MAX))] bounds: (u64, u64),
    ) {
        let (start, length) = bounds;
        let length = NonZeroU64::new(length).unwrap();
        let range = NonEmptyRange::new(address(start), length).unwrap();
        assert_eq!(range.start(), address(start));
        assert_eq!(range.end(), address(start + length.get()));
        assert_eq!(range.length(), length);
        assert_eq!(
            range.range(),
            AddressRange::new(address(start), length.get()).unwrap()
        );
        assert!(!range.range().is_empty());
    }

    #[rstest]
    #[case::zero(0, 0)]
    #[case::empty_at_maximum(u64::MAX, 0)]
    #[case::last_byte(u64::MAX - 1, 1)]
    #[case::maximum_length(0, u64::MAX)]
    #[case::overflow_at_maximum(u64::MAX, 1)]
    #[case::overflow_by_one(u64::MAX - 1, 2)]
    #[case::large_low_address(12_345_678_901, 9_876_543_210)]
    #[case::large_high_address(17_654_321_098_765_432_100, 987_654_321_012_345_678)]
    #[case::large_overflow(17_654_321_098_765_432_100, 1_234_567_890_123_456_789)]
    fn range_construction_and_accessors_match_checked_integers<A: Address + Debug>(
        #[case] start: u64,
        #[case] length: u64,
        #[values(RelativeAddress::new, PhysicalAddress::new)] address: fn(u64) -> A,
    ) {
        let expected_end = start
            .checked_add(length)
            .ok_or(FormatError::OffsetOverflow {
                offset: start,
                length,
            });
        match expected_end {
            Ok(end) => {
                let range = AddressRange::new(address(start), length).unwrap();
                assert_eq!(range.start(), address(start));
                assert_eq!(range.end(), address(end));
                assert_eq!(range.length(), length);
                assert_eq!(range.is_empty(), length == 0);
                assert_eq!(range.intersection(range), (length > 0).then_some(range));
                assert!(range.contains(range));
                if let Some(positive_length) = NonZeroU64::new(length) {
                    let nonempty = NonEmptyRange::new(address(start), positive_length).unwrap();
                    assert_eq!(nonempty.start(), address(start));
                    assert_eq!(nonempty.end(), address(end));
                    assert_eq!(nonempty.length(), positive_length);
                    assert_eq!(nonempty.range(), range);
                }
            }
            Err(error) => {
                assert_eq!(
                    AddressRange::new(address(start), length).unwrap_err(),
                    error
                );
                assert_eq!(
                    NonEmptyRange::new(address(start), NonZeroU64::new(length).unwrap())
                        .unwrap_err(),
                    error
                );
            }
        }
    }

    #[rstest]
    #[case::shorter_at_same_start((10, 2), (10, 8), Ordering::Less)]
    #[case::longer_at_same_start((10, 8), (10, 2), Ordering::Greater)]
    #[case::equal((10, 2), (10, 2), Ordering::Equal)]
    #[case::contained_later_start((10, 8), (12, 2), Ordering::Less)]
    #[case::adjacent((10, 2), (12, 2), Ordering::Less)]
    fn nonempty_range_ordering_matches_endpoint_ordering<A: Address + Debug>(
        #[case] left: (u64, u64),
        #[case] right: (u64, u64),
        #[case] expected: Ordering,
        #[values(RelativeAddress::new, PhysicalAddress::new)] address: fn(u64) -> A,
    ) {
        let left = NonEmptyRange::new(address(left.0), NonZeroU64::new(left.1).unwrap()).unwrap();
        let right =
            NonEmptyRange::new(address(right.0), NonZeroU64::new(right.1).unwrap()).unwrap();
        assert_eq!(left.cmp(&right), expected);
        assert_eq!(left.range().cmp(&right.range()), expected);
    }

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn nonempty_ranges_reject_end_overflow<A: Address + Debug>(#[case] address: fn(u64) -> A) {
        assert_eq!(
            NonEmptyRange::new(address(u64::MAX), NonZeroU64::new(1).unwrap()).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
    }

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn slice_and_require_within_match_buffer_bounds<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
    ) {
        let bytes = [10u8, 20, 30, 40, 50];
        let range = AddressRange::new(address(1), 3).unwrap();
        assert_eq!(range.require_within(5), Ok(()));
        assert_eq!(range.require_within(4), Ok(()));
        assert_eq!(
            range.require_within(3).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 4,
                available: 3,
            }
        );
        let sliced = range.slice(&bytes).unwrap();
        assert_eq!(sliced, &[20, 30, 40]);
        assert_eq!(sliced.as_ptr(), bytes[1..].as_ptr());

        let past_end = AddressRange::new(address(4), 2).unwrap();
        assert_eq!(
            past_end.slice(&bytes).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 6,
                available: 5,
            }
        );

        let empty_at_end = AddressRange::new(address(5), 0).unwrap();
        assert_eq!(empty_at_end.slice(&bytes).unwrap(), &[]);
    }
}

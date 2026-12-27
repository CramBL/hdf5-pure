//! Address intervals, byte coverages, and allocation observations.

use core::error::Error as StdError;
use core::fmt;

/// A checked half-open interval in a [`u64`] address space.
///
/// Empty intervals are permitted. Both endpoints are representable as [`u64`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Interval {
    start: u64,
    end: u64,
}

impl Interval {
    /// Creates an interval beginning at `start` with `length` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::RangeOverflow`] if the end exceeds [`u64::MAX`].
    pub fn new(start: u64, length: u64) -> Result<Self, ObservationError> {
        Ok(Self {
            start,
            end: start
                .checked_add(length)
                .ok_or(ObservationError::RangeOverflow { start, length })?,
        })
    }

    /// Returns the inclusive start address.
    pub fn start(self) -> u64 {
        self.start
    }

    /// Returns the exclusive end address.
    pub fn end(self) -> u64 {
        self.end
    }

    /// Returns the number of bytes in the interval.
    pub fn length(self) -> u64 {
        self.end - self.start
    }

    fn contains(self, other: Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}, {})", self.start, self.end)
    }
}

/// A sorted union of disjoint, nonempty intervals.
///
/// Adjacent intervals are combined. The caller checks raw-section overlap before construction.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Coverage {
    intervals: Vec<Interval>,
}

impl Coverage {
    /// Combines overlapping and adjacent intervals, discarding empty intervals.
    pub fn new(intervals: impl IntoIterator<Item = Interval>) -> Self {
        let mut intervals: Vec<_> = intervals
            .into_iter()
            .filter(|interval| interval.start != interval.end)
            .collect();
        intervals.sort_unstable();
        let mut union: Vec<Interval> = Vec::with_capacity(intervals.len());
        for interval in intervals {
            if let Some(previous) = union.last_mut()
                && interval.start <= previous.end
            {
                previous.end = previous.end.max(interval.end);
            } else {
                union.push(interval);
            }
        }
        Self { intervals: union }
    }

    /// Returns the normalized intervals in address order.
    pub fn intervals(&self) -> &[Interval] {
        &self.intervals
    }

    /// Returns whether the union covers zero bytes.
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Returns the bytes covered by `self` and excluded from `other`.
    #[must_use]
    pub fn difference(&self, other: &Self) -> Self {
        let mut remainder = Vec::new();
        let mut excluded = other.intervals.iter().peekable();
        for interval in &self.intervals {
            let mut start = interval.start;
            while let Some(next) = excluded.peek() {
                if next.end <= start {
                    excluded.next();
                } else if next.start >= interval.end {
                    break;
                } else {
                    if start < next.start {
                        remainder.push(Interval {
                            start,
                            end: next.start,
                        });
                    }
                    start = start.max(next.end).min(interval.end);
                    if start == interval.end {
                        break;
                    }
                    excluded.next();
                }
            }
            if start < interval.end {
                remainder.push(Interval {
                    start,
                    end: interval.end,
                });
            }
        }
        Self {
            intervals: remainder,
        }
    }

    /// Returns the bytes covered by both unions.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        let mut shared = Vec::new();
        let mut left = self.intervals.iter().peekable();
        let mut right = other.intervals.iter().peekable();
        while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
            let start = a.start.max(b.start);
            let end = a.end.min(b.end);
            if start < end {
                shared.push(Interval { start, end });
            }
            if a.end <= b.end {
                left.next();
            } else {
                right.next();
            }
        }
        Self { intervals: shared }
    }
}

impl fmt::Display for Coverage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}", self.intervals)
    }
}

/// The storage represented by an independently observed allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationKind {
    /// Chunk-index metadata, including uninitialized allocated pages.
    Index,
    /// Free-space-manager metadata, including allocated padding.
    Manager,
    /// Stored chunk payload bytes.
    Payload,
}

/// The observed ownership and references to an allocation.
///
/// The caller establishes this state independently of allocator reservations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationState {
    /// Ownership is published and the complete allocation is reachable.
    Linked,
    /// Ownership is published and the allocation is unreferenced.
    Orphaned,
    /// Ownership has not been published.
    Provisional,
    /// The allocation has been released and can be reissued.
    Retired,
    /// Ownership publication has an unconfirmed outcome.
    Uncertain,
}

/// An observed complete allocation and the bytes parsed to inspect it.
///
/// Both ranges are nonempty, and the parsed range lies within the complete allocation. The caller
/// verifies the allocation against independent observations and checks its complete extent, state,
/// and physical source bounds. An unused speculative remainder is not an allocation, including
/// when observed beside an orphaned allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Allocation {
    kind: AllocationKind,
    complete: Interval,
    parsed: Interval,
    state: AllocationState,
}

impl Allocation {
    /// Records a payload whose complete extent is its independently observed stored length.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::RangeOverflow`] if the end exceeds [`u64::MAX`], or
    /// [`ObservationError::EmptyAllocation`] if `stored_length` is zero.
    pub fn payload(
        address: u64,
        stored_length: u64,
        state: AllocationState,
    ) -> Result<Self, ObservationError> {
        let range = Interval::new(address, stored_length)?;
        Self::new(AllocationKind::Payload, range, range, state)
    }

    /// Records complete index storage separately from the bytes parsed to inspect it.
    ///
    /// `complete` includes uninitialized allocated pages.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::EmptyAllocation`] if either range is empty, or
    /// [`ObservationError::ParseOutsideAllocation`] if `parsed` extends outside `complete`.
    pub fn index(
        complete: Interval,
        parsed: Interval,
        state: AllocationState,
    ) -> Result<Self, ObservationError> {
        Self::new(AllocationKind::Index, complete, parsed, state)
    }

    /// Records complete manager storage separately from the bytes parsed to inspect it.
    ///
    /// `complete` includes unused section-list capacity and allocated padding.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::EmptyAllocation`] if either range is empty, or
    /// [`ObservationError::ParseOutsideAllocation`] if `parsed` extends outside `complete`.
    pub fn manager(
        complete: Interval,
        parsed: Interval,
        state: AllocationState,
    ) -> Result<Self, ObservationError> {
        Self::new(AllocationKind::Manager, complete, parsed, state)
    }

    /// Returns the observed storage category.
    pub fn kind(self) -> AllocationKind {
        self.kind
    }

    /// Returns the complete allocation, including storage outside the parsed range.
    pub fn complete(self) -> Interval {
        self.complete
    }

    /// Returns the contained range parsed to inspect the allocation.
    pub fn parsed(self) -> Interval {
        self.parsed
    }

    /// Returns the independently observed ownership state.
    pub fn state(self) -> AllocationState {
        self.state
    }

    fn new(
        kind: AllocationKind,
        complete: Interval,
        parsed: Interval,
        state: AllocationState,
    ) -> Result<Self, ObservationError> {
        if complete.length() == 0 || parsed.length() == 0 {
            return Err(ObservationError::EmptyAllocation { kind });
        }
        if !complete.contains(parsed) {
            return Err(ObservationError::ParseOutsideAllocation { complete, parsed });
        }
        Ok(Self {
            kind,
            complete,
            parsed,
            state,
        })
    }
}

/// An invalid range or allocation observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObservationError {
    /// A complete allocation or its parsed range is empty.
    EmptyAllocation {
        /// The observed storage category.
        kind: AllocationKind,
    },
    /// A parsed range extends outside the complete allocation.
    ParseOutsideAllocation {
        /// The complete allocation range.
        complete: Interval,
        /// The parsed range requiring containment.
        parsed: Interval,
    },
    /// An interval's exclusive end exceeds the address space.
    RangeOverflow {
        /// The inclusive start.
        start: u64,
        /// The length in bytes.
        length: u64,
    },
}

impl fmt::Display for ObservationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl StdError for ObservationError {}

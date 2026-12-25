//! Allocation-free dataset region selections.

use core::fmt;
use core::num::NonZeroU64;
use core::ops::{Bound, RangeBounds};

use crate::error::FormatError;

/// A selection along each dimension of a dataset, with optional per-dimension strides.
///
/// `Hyperslab` stores up to 32 dimensions inline without heap allocation and implements [`Copy`].
/// libhdf5 defines the same 32-dimension limit as `H5S_MAX_RANK`.
///
/// Construct a selection from any of:
///
/// - a uniform array, array reference, or slice of [`RangeBounds<u64>`] values (`[1..4, 2..6]`)
/// - a tuple of 1 to 12 heterogeneous [`RangeBounds<u64>`] values (`(1..4, .., 2..=5)`)
/// - `()` for a rank-zero scalar or null dataspace
/// - [`Hyperslab::starting_at`] paired with [`Hyperslab::with_count`] for dynamic slices
///
/// Every dimension defaults to a stride of 1. Chain [`Hyperslab::with_stride`] to set a
/// per-dimension step.
///
/// The constructors record the bounds and strides without consulting a dataset shape. The reader
/// checks rank, range validity, stride validity, and dimension extents when resolving the
/// selection against a dataset, returning [`FormatError::RegionRankMismatch`],
/// [`FormatError::RegionStrideRankMismatch`], [`FormatError::DatasetRankUnsupported`],
/// [`FormatError::InvalidRegionRange`], [`FormatError::ZeroRegionStride`],
/// [`FormatError::RegionOutOfBounds`], or [`FormatError::StridedRegionOutOfBounds`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::Hyperslab;
///
/// let from_array = Hyperslab::new([1..4, 2..6]);
/// let copied = from_array;
/// let from_tuple = Hyperslab::new((1..4, .., 2..=5));
/// let from_counts = Hyperslab::starting_at(&[1, 2]).with_count(&[3, 4]);
/// let strided = Hyperslab::new([0..8, 1..9]).with_stride(&[2, 3]);
/// let scalar = Hyperslab::new(());
///
/// assert_eq!(from_array, copied);
/// assert_eq!(from_tuple, Hyperslab::from((1..4, .., 2..=5)));
/// assert_eq!(from_counts, Hyperslab::starting_at(&[1, 2]).with_count(&[3, 4]));
/// assert_eq!(strided, Hyperslab::new((0..8, 1..9)).with_stride(&[2, 3]));
/// assert_eq!(Hyperslab::new([1..4, 2..6]).with_stride(&[1, 1]), from_array);
/// assert_eq!(scalar, Hyperslab::starting_at(&[]));
/// ```
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Hyperslab {
    starts: [u64; MAX_HYPERSLAB_RANK],
    values: [u64; MAX_HYPERSLAB_RANK],
    strides: [u64; MAX_HYPERSLAB_RANK],
    kinds: [AxisKind; MAX_HYPERSLAB_RANK],
    start_len: usize,
    count_len: usize,
    stride_len: usize,
    invalid_start: Option<InvalidRange>,
    invalid_end: Option<InvalidRange>,
}

impl Hyperslab {
    /// Creates a selection from any value convertible into [`Hyperslab`].
    #[must_use]
    pub fn new(selection: impl Into<Self>) -> Self {
        selection.into()
    }

    /// Creates a selection starting at each coordinate in `start` and extending to the end of each
    /// dimension.
    ///
    /// Chain [`with_count`](Self::with_count) to set an explicit element count per dimension, and
    /// [`with_stride`](Self::with_stride) to set an element step per dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Hyperslab;
    ///
    /// let to_end = Hyperslab::starting_at(&[2, 3]);
    /// let bounded = to_end.with_count(&[4, 5]);
    /// assert_eq!(to_end, Hyperslab::new((2.., 3..)));
    /// assert_eq!(bounded, Hyperslab::starting_at(&[2, 3]).with_count(&[4, 5]));
    /// ```
    #[must_use]
    pub fn starting_at(start: &[u64]) -> Self {
        let mut starts = [0u64; MAX_HYPERSLAB_RANK];
        if start.len() <= MAX_HYPERSLAB_RANK {
            for (slot, &coordinate) in starts.iter_mut().zip(start) {
                *slot = coordinate;
            }
        }
        Self {
            starts,
            values: [0u64; MAX_HYPERSLAB_RANK],
            strides: [1u64; MAX_HYPERSLAB_RANK],
            kinds: [AxisKind::ToEnd; MAX_HYPERSLAB_RANK],
            start_len: start.len(),
            count_len: start.len(),
            stride_len: start.len(),
            invalid_start: None,
            invalid_end: None,
        }
    }

    /// Sets the number of elements selected along each dimension, replacing any previous upper
    /// bounds.
    ///
    /// If `count` has a different length from the starting coordinates, resolving the selection
    /// against a dataset returns [`FormatError::RegionRankMismatch`].
    #[must_use]
    pub fn with_count(mut self, count: &[u64]) -> Self {
        self.count_len = count.len();
        self.values = [0u64; MAX_HYPERSLAB_RANK];
        self.kinds = [AxisKind::ToEnd; MAX_HYPERSLAB_RANK];
        self.invalid_end = None;
        if let Some(invalid) = &mut self.invalid_start {
            invalid.end = Bound::Unbounded;
        }
        if count.len() <= MAX_HYPERSLAB_RANK {
            for ((value_slot, kind_slot), &axis_count) in
                self.values.iter_mut().zip(&mut self.kinds).zip(count)
            {
                *value_slot = axis_count;
                *kind_slot = AxisKind::Count;
            }
        }
        self
    }

    /// Sets the element step along each dimension, replacing any previous strides.
    ///
    /// On a range or open-ended axis, the reader selects coordinates `start + i * stride` within
    /// the range. On a count-based axis from [`with_count`](Self::with_count), the reader selects
    /// `count` coordinates starting at `start` and stepping by `stride`, with the last coordinate
    /// below the dimension's extent.
    ///
    /// Calling `with_stride` before or after [`with_count`](Self::with_count) produces the same
    /// selection. If `stride` has a different length from the dataset rank, resolving the
    /// selection against a dataset returns [`FormatError::RegionStrideRankMismatch`]. If any
    /// entry is zero, resolving the selection returns [`FormatError::ZeroRegionStride`], even
    /// when the selection is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Hyperslab;
    ///
    /// let from_range = Hyperslab::new([0..10, 1..9]).with_stride(&[2, 3]);
    /// let from_count = Hyperslab::starting_at(&[0, 1])
    ///     .with_count(&[5, 3])
    ///     .with_stride(&[2, 3]);
    /// assert_eq!(
    ///     from_count,
    ///     Hyperslab::starting_at(&[0, 1])
    ///         .with_stride(&[2, 3])
    ///         .with_count(&[5, 3]),
    /// );
    /// assert_eq!(from_range, Hyperslab::new((0..10, 1..9)).with_stride(&[2, 3]));
    /// ```
    #[must_use]
    pub fn with_stride(mut self, stride: &[u64]) -> Self {
        self.stride_len = stride.len();
        self.strides = [1u64; MAX_HYPERSLAB_RANK];
        if stride.len() <= MAX_HYPERSLAB_RANK {
            for (slot, &axis_stride) in self.strides.iter_mut().zip(stride) {
                *slot = axis_stride;
            }
        }
        self
    }

    fn empty() -> Self {
        Self {
            starts: [0u64; MAX_HYPERSLAB_RANK],
            values: [0u64; MAX_HYPERSLAB_RANK],
            strides: [1u64; MAX_HYPERSLAB_RANK],
            kinds: [AxisKind::ToEnd; MAX_HYPERSLAB_RANK],
            start_len: 0,
            count_len: 0,
            stride_len: 0,
            invalid_start: None,
            invalid_end: None,
        }
    }

    fn from_range_slice<R: RangeBounds<u64>>(ranges: &[R]) -> Self {
        let mut slab = Self {
            starts: [0u64; MAX_HYPERSLAB_RANK],
            values: [0u64; MAX_HYPERSLAB_RANK],
            strides: [1u64; MAX_HYPERSLAB_RANK],
            kinds: [AxisKind::ToEnd; MAX_HYPERSLAB_RANK],
            start_len: ranges.len(),
            count_len: ranges.len(),
            stride_len: ranges.len(),
            invalid_start: None,
            invalid_end: None,
        };
        if ranges.len() <= MAX_HYPERSLAB_RANK {
            for (dimension, range) in ranges.iter().enumerate() {
                slab.record_range_axis(dimension, range);
            }
        }
        slab
    }

    fn push_range(&mut self, range: &impl RangeBounds<u64>) {
        let dimension = self.start_len;
        self.start_len += 1;
        self.count_len += 1;
        self.stride_len += 1;
        if dimension < MAX_HYPERSLAB_RANK {
            self.record_range_axis(dimension, range);
        }
    }

    fn record_range_axis(&mut self, dimension: usize, range: &impl RangeBounds<u64>) {
        let Some(start_slot) = self.starts.get_mut(dimension) else {
            return;
        };
        let Some(value_slot) = self.values.get_mut(dimension) else {
            return;
        };
        let Some(kind_slot) = self.kinds.get_mut(dimension) else {
            return;
        };
        match parse_range_start(dimension, range) {
            Ok(start) => {
                *start_slot = start;
                match parse_range_end(dimension, start, range) {
                    Ok((value, kind)) => {
                        *value_slot = value;
                        *kind_slot = kind;
                    }
                    Err(invalid) => {
                        if self.invalid_end.is_none() {
                            self.invalid_end = Some(invalid);
                        }
                    }
                }
            }
            Err(invalid) => {
                if self.invalid_start.is_none() {
                    self.invalid_start = Some(invalid);
                }
            }
        }
    }
}

impl<R: RangeBounds<u64>, const N: usize> From<[R; N]> for Hyperslab {
    fn from(ranges: [R; N]) -> Self {
        Self::from_range_slice(&ranges)
    }
}

impl<R: RangeBounds<u64>, const N: usize> From<&[R; N]> for Hyperslab {
    fn from(ranges: &[R; N]) -> Self {
        Self::from_range_slice(ranges)
    }
}

impl<R: RangeBounds<u64>> From<&[R]> for Hyperslab {
    fn from(ranges: &[R]) -> Self {
        Self::from_range_slice(ranges)
    }
}

impl From<()> for Hyperslab {
    fn from((): ()) -> Self {
        Self::empty()
    }
}

macro_rules! impl_from_range_tuple {
    ($($name:ident : $index:tt),+ $(,)?) => {
        impl<$($name: RangeBounds<u64>),+> From<($($name,)+)> for Hyperslab {
            fn from(ranges: ($($name,)+)) -> Self {
                let mut slab = Self::empty();
                $(
                    slab.push_range(&ranges.$index);
                )+
                slab
            }
        }
    };
}

impl_from_range_tuple!(R0: 0);
impl_from_range_tuple!(R0: 0, R1: 1);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6, R7: 7);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6, R7: 7, R8: 8);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6, R7: 7, R8: 8, R9: 9);
impl_from_range_tuple!(R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6, R7: 7, R8: 8, R9: 9, R10: 10);
impl_from_range_tuple!(
    R0: 0, R1: 1, R2: 2, R3: 3, R4: 4, R5: 5, R6: 6, R7: 7, R8: 8, R9: 9, R10: 10, R11: 11
);

impl fmt::Debug for Hyperslab {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            starts,
            values,
            strides,
            kinds,
            start_len,
            count_len,
            stride_len,
            invalid_start,
            invalid_end,
        } = self;
        let mut debug = formatter.debug_struct("Hyperslab");
        debug
            .field("start_len", start_len)
            .field("count_len", count_len)
            .field("stride_len", stride_len);
        if *start_len <= MAX_HYPERSLAB_RANK
            && *count_len <= MAX_HYPERSLAB_RANK
            && *stride_len <= MAX_HYPERSLAB_RANK
        {
            let active = (*start_len).min(*count_len).min(*stride_len);
            if let Some(starts) = starts.get(..active)
                && let Some(values) = values.get(..active)
                && let Some(strides) = strides.get(..active)
                && let Some(kinds) = kinds.get(..active)
            {
                debug.field(
                    "axes",
                    &DebugAxes {
                        starts,
                        values,
                        strides,
                        kinds,
                    },
                );
            }
        }
        if let Some(invalid) = earliest_invalid_range(*invalid_start, *invalid_end) {
            debug.field("invalid_range", &invalid);
        }
        debug.finish()
    }
}

/// Checked start coordinate, element count, and stride for one dimension of a
/// [`ResolvedHyperslab`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedAxis {
    start: u64,
    count: u64,
    stride: NonZeroU64,
}

impl ResolvedAxis {
    /// Returns the inclusive starting coordinate along this dimension.
    #[must_use]
    pub const fn start(self) -> u64 {
        self.start
    }

    /// Returns the number of selected elements along this dimension.
    #[must_use]
    pub const fn count(self) -> u64 {
        self.count
    }

    /// Returns the positive element step along this dimension.
    #[must_use]
    pub const fn stride(self) -> NonZeroU64 {
        self.stride
    }

    const ZERO: Self = Self {
        start: 0,
        count: 0,
        stride: NonZeroU64::MIN,
    };
}

/// Resolved coordinates of a [`Hyperslab`] checked against a dataset's current dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedHyperslab {
    axes: [ResolvedAxis; MAX_HYPERSLAB_RANK],
    len: usize,
}

impl ResolvedHyperslab {
    /// Returns the resolved axes in dimension order.
    #[must_use]
    pub fn axes(&self) -> &[ResolvedAxis] {
        self.axes.get(..self.len).unwrap_or(&[])
    }
}

/// Resolution operations on [`Hyperslab`] for internal workspace crates.
pub trait HyperslabExt {
    /// Resolves this selection against a dataset's current `dimensions`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::RegionRankMismatch`] if the start or count length differs from
    /// `dimensions.len()`, [`FormatError::RegionStrideRankMismatch`] if the stride length differs
    /// from `dimensions.len()`, and [`FormatError::DatasetRankUnsupported`] if the rank exceeds
    /// 32. Returns [`FormatError::InvalidRegionRange`] if an axis range is inverted or overflows
    /// [`u64`], [`FormatError::ZeroRegionStride`] if an axis has a zero stride,
    /// [`FormatError::RegionOutOfBounds`] if a range, unit-stride count, or start coordinate
    /// exceeds its current extent, and [`FormatError::StridedRegionOutOfBounds`] if a nonempty
    /// count-based axis with stride greater than 1 extends past its current extent or overflows
    /// [`u64`].
    fn resolve(&self, dimensions: &[u64]) -> Result<ResolvedHyperslab, FormatError>;
}

impl HyperslabExt for Hyperslab {
    fn resolve(&self, dimensions: &[u64]) -> Result<ResolvedHyperslab, FormatError> {
        let rank = dimensions.len();
        if self.start_len != rank || self.count_len != rank {
            return Err(FormatError::RegionRankMismatch {
                rank,
                start: self.start_len,
                count: self.count_len,
            });
        }
        if self.stride_len != rank {
            return Err(FormatError::RegionStrideRankMismatch {
                rank,
                stride: self.stride_len,
            });
        }
        if rank > MAX_HYPERSLAB_RANK {
            return Err(FormatError::DatasetRankUnsupported {
                rank,
                maximum: MAX_HYPERSLAB_RANK_U8,
            });
        }
        let invalid_range = earliest_invalid_range(self.invalid_start, self.invalid_end);
        let mut axes = [ResolvedAxis::ZERO; MAX_HYPERSLAB_RANK];
        for (dimension, (((((slot, &start), &value), &stride), &kind), &extent)) in axes
            .iter_mut()
            .zip(&self.starts)
            .zip(&self.values)
            .zip(&self.strides)
            .zip(&self.kinds)
            .zip(dimensions)
            .enumerate()
        {
            if let Some(invalid) = invalid_range
                && invalid.dimension == dimension
            {
                return Err(FormatError::InvalidRegionRange {
                    dimension: invalid.dimension,
                    start: invalid.start,
                    end: invalid.end,
                });
            }
            *slot = resolve_axis(dimension, start, value, kind, stride, extent)?;
        }
        Ok(ResolvedHyperslab { axes, len: rank })
    }
}

/// Parses and checks a single-dimension `range` against `extent`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidRegionRange`] if `range` is inverted or overflows [`u64`], and
/// [`FormatError::RegionOutOfBounds`] if `range` extends past `extent`.
pub fn resolve_range_against_extent(
    dimension: usize,
    range: &impl RangeBounds<u64>,
    extent: u64,
) -> Result<ResolvedAxis, FormatError> {
    let (start, value, kind) =
        parse_range_axis(dimension, range).map_err(|invalid| FormatError::InvalidRegionRange {
            dimension: invalid.dimension,
            start: invalid.start,
            end: invalid.end,
        })?;
    resolve_axis(dimension, start, value, kind, 1, extent)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AxisKind {
    Count,
    ExclusiveEnd,
    ToEnd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct InvalidRange {
    dimension: usize,
    start: Bound<u64>,
    end: Bound<u64>,
}

struct DebugAxes<'a> {
    starts: &'a [u64],
    values: &'a [u64],
    strides: &'a [u64],
    kinds: &'a [AxisKind],
}

impl fmt::Debug for DebugAxes<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = formatter.debug_list();
        for (((&start, &value), &stride), &kind) in self
            .starts
            .iter()
            .zip(self.values)
            .zip(self.strides)
            .zip(self.kinds)
        {
            list.entry(&DebugAxis {
                start,
                value,
                stride,
                kind,
            });
        }
        list.finish()
    }
}

struct DebugAxis {
    start: u64,
    value: u64,
    stride: u64,
    kind: AxisKind,
}

impl fmt::Debug for DebugAxis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            start,
            value,
            stride,
            kind,
        } = *self;
        match kind {
            AxisKind::ToEnd => write!(formatter, "{start}..")?,
            AxisKind::ExclusiveEnd => write!(formatter, "{start}..{value}")?,
            AxisKind::Count => write!(formatter, "{start}+{value}")?,
        }
        if stride != 1 {
            write!(formatter, "/{stride}")?;
        }
        Ok(())
    }
}

fn earliest_invalid_range(
    first: Option<InvalidRange>,
    second: Option<InvalidRange>,
) -> Option<InvalidRange> {
    match (first, second) {
        (Some(a), Some(b)) => Some(if a.dimension <= b.dimension { a } else { b }),
        (Some(only), None) | (None, Some(only)) => Some(only),
        (None, None) => None,
    }
}

fn parse_range_axis(
    dimension: usize,
    range: &impl RangeBounds<u64>,
) -> Result<(u64, u64, AxisKind), InvalidRange> {
    let start = parse_range_start(dimension, range)?;
    let (value, kind) = parse_range_end(dimension, start, range)?;
    Ok((start, value, kind))
}

fn parse_range_start(dimension: usize, range: &impl RangeBounds<u64>) -> Result<u64, InvalidRange> {
    let raw_start = range.start_bound().cloned();
    match raw_start {
        Bound::Unbounded => Ok(0),
        Bound::Included(value) => Ok(value),
        Bound::Excluded(value) => value.checked_add(1).ok_or_else(|| InvalidRange {
            dimension,
            start: raw_start,
            end: range.end_bound().cloned(),
        }),
    }
}

fn parse_range_end(
    dimension: usize,
    start: u64,
    range: &impl RangeBounds<u64>,
) -> Result<(u64, AxisKind), InvalidRange> {
    let raw_end = range.end_bound().cloned();
    let invalid = || InvalidRange {
        dimension,
        start: range.start_bound().cloned(),
        end: raw_end,
    };
    match raw_end {
        Bound::Unbounded => Ok((0, AxisKind::ToEnd)),
        Bound::Excluded(end) => {
            if start > end {
                return Err(invalid());
            }
            Ok((end, AxisKind::ExclusiveEnd))
        }
        Bound::Included(end) => {
            if start > end {
                return Err(invalid());
            }
            let exclusive_end = end.checked_add(1).ok_or_else(invalid)?;
            Ok((exclusive_end, AxisKind::ExclusiveEnd))
        }
    }
}

fn resolve_axis(
    dimension: usize,
    start: u64,
    value: u64,
    kind: AxisKind,
    raw_stride: u64,
    extent: u64,
) -> Result<ResolvedAxis, FormatError> {
    let stride = NonZeroU64::new(raw_stride).ok_or(FormatError::ZeroRegionStride { dimension })?;
    let count = match kind {
        AxisKind::ToEnd => {
            if start > extent {
                return Err(FormatError::RegionOutOfBounds {
                    dimension,
                    start,
                    count: 0,
                    extent,
                });
            }
            (extent - start).div_ceil(stride.get())
        }
        AxisKind::ExclusiveEnd => {
            if start > extent || value > extent {
                return Err(FormatError::RegionOutOfBounds {
                    dimension,
                    start,
                    count: value - start,
                    extent,
                });
            }
            (value - start).div_ceil(stride.get())
        }
        AxisKind::Count => {
            if value == 0 {
                if start > extent {
                    return Err(FormatError::RegionOutOfBounds {
                        dimension,
                        start,
                        count: 0,
                        extent,
                    });
                }
                0
            } else {
                let last = (value - 1)
                    .checked_mul(stride.get())
                    .and_then(|span| start.checked_add(span));
                if last.is_none_or(|last| last >= extent) {
                    return Err(if stride.get() == 1 {
                        FormatError::RegionOutOfBounds {
                            dimension,
                            start,
                            count: value,
                            extent,
                        }
                    } else {
                        FormatError::StridedRegionOutOfBounds {
                            dimension,
                            start,
                            count: value,
                            stride: stride.get(),
                            extent,
                        }
                    });
                }
                value
            }
        }
    };
    Ok(ResolvedAxis {
        start,
        count,
        stride,
    })
}

const MAX_HYPERSLAB_RANK_U8: u8 = 32;

/// Maximum dataset rank stored inline in a [`Hyperslab`].
///
/// libhdf5 defines the same limit as `H5S_MAX_RANK` (`H5Spublic.h`, HDF5 1.14.6).
pub const MAX_HYPERSLAB_RANK: usize = MAX_HYPERSLAB_RANK_U8 as usize;

#[cfg(test)]
mod tests {
    use core::num::NonZeroU64;
    use core::ops::{Bound, Range, RangeFull};

    use rstest::rstest;

    use super::{Hyperslab, HyperslabExt as _, MAX_HYPERSLAB_RANK, ResolvedAxis};
    use crate::error::FormatError;

    const fn axis(start: u64, count: u64, stride: u64) -> ResolvedAxis {
        ResolvedAxis {
            start,
            count,
            stride: NonZeroU64::new(stride).unwrap(),
        }
    }

    #[test]
    fn hyperslab_is_copy_and_resolves_arrays_tuples_and_lists() {
        let from_array = Hyperslab::new([1..4, 2..6]);
        let copied = from_array;
        assert_eq!(from_array, copied);
        let resolved = copied.resolve(&[10, 10]).unwrap();
        assert_eq!(resolved.axes(), [axis(1, 3, 1), axis(2, 4, 1)]);

        let from_tuple: Hyperslab = (5.., .., 1..=3, ..4, ..=2).into();
        assert_eq!(
            from_tuple.resolve(&[10, 6, 5, 4, 3]).unwrap().axes(),
            [
                axis(5, 5, 1),
                axis(0, 6, 1),
                axis(1, 3, 1),
                axis(0, 4, 1),
                axis(0, 3, 1),
            ]
        );

        let from_slice = Hyperslab::from([0..2, 1..3].as_slice());
        assert_eq!(
            from_slice.resolve(&[4, 4]).unwrap().axes(),
            [axis(0, 2, 1), axis(1, 2, 1)]
        );

        let from_ref = Hyperslab::from(&[0..2, 1..3]);
        assert_eq!(from_ref, from_slice);

        let open_list = Hyperslab::starting_at(&[2, 3]);
        assert_eq!(
            open_list.resolve(&[5, 7]).unwrap().axes(),
            [axis(2, 3, 1), axis(3, 4, 1)]
        );

        let bounded_list = Hyperslab::starting_at(&[2, 3]).with_count(&[1, 2]);
        assert_eq!(
            bounded_list.resolve(&[5, 7]).unwrap().axes(),
            [axis(2, 1, 1), axis(3, 2, 1)]
        );
    }

    #[test]
    fn hyperslab_supports_zero_and_maximum_rank_and_rejects_excess_rank() {
        let zero_array: [RangeFull; 0] = [];
        assert_eq!(Hyperslab::new(zero_array).resolve(&[]).unwrap().axes(), []);
        assert_eq!(Hyperslab::new(()).resolve(&[]).unwrap().axes(), []);
        assert_eq!(Hyperslab::starting_at(&[]).resolve(&[]).unwrap().axes(), []);
        assert_eq!(
            Hyperslab::new(())
                .with_stride(&[])
                .resolve(&[])
                .unwrap()
                .axes(),
            []
        );

        let max_shape = [4u64; MAX_HYPERSLAB_RANK];
        let max_ranges: [Range<u64>; MAX_HYPERSLAB_RANK] = core::array::from_fn(|_| 1..3);
        let resolved = Hyperslab::from(max_ranges).resolve(&max_shape).unwrap();
        assert_eq!(resolved.axes().len(), MAX_HYPERSLAB_RANK);
        assert!(resolved.axes().iter().all(|&item| item == axis(1, 2, 1)));

        let max_list =
            Hyperslab::starting_at(&[1; MAX_HYPERSLAB_RANK]).with_count(&[2; MAX_HYPERSLAB_RANK]);
        assert_eq!(max_list.resolve(&max_shape).unwrap(), resolved);

        let max_strided =
            Hyperslab::from(core::array::from_fn::<_, MAX_HYPERSLAB_RANK, _>(|_| 0..4))
                .with_stride(&[2; MAX_HYPERSLAB_RANK])
                .resolve(&max_shape)
                .unwrap();
        assert!(max_strided.axes().iter().all(|&item| item == axis(0, 2, 2)));

        let over_shape = [4u64; MAX_HYPERSLAB_RANK + 1];
        let over_ranges: [Range<u64>; MAX_HYPERSLAB_RANK + 1] = core::array::from_fn(|_| 0..1);
        assert_eq!(
            Hyperslab::from(&over_ranges).resolve(&over_shape),
            Err(FormatError::DatasetRankUnsupported {
                rank: MAX_HYPERSLAB_RANK + 1,
                maximum: 32,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0; MAX_HYPERSLAB_RANK + 1]).resolve(&over_shape),
            Err(FormatError::DatasetRankUnsupported {
                rank: MAX_HYPERSLAB_RANK + 1,
                maximum: 32,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0; MAX_HYPERSLAB_RANK + 1])
                .with_stride(&[1; MAX_HYPERSLAB_RANK + 1])
                .resolve(&over_shape),
            Err(FormatError::DatasetRankUnsupported {
                rank: MAX_HYPERSLAB_RANK + 1,
                maximum: 32,
            })
        );
        assert_eq!(
            Hyperslab::from(over_ranges).resolve(&[4, 4]),
            Err(FormatError::RegionRankMismatch {
                rank: 2,
                start: MAX_HYPERSLAB_RANK + 1,
                count: MAX_HYPERSLAB_RANK + 1,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0, 0])
                .with_count(&[1; MAX_HYPERSLAB_RANK + 1])
                .resolve(&[4, 4]),
            Err(FormatError::RegionRankMismatch {
                rank: 2,
                start: 2,
                count: MAX_HYPERSLAB_RANK + 1,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0, 0])
                .with_stride(&[1; MAX_HYPERSLAB_RANK + 1])
                .resolve(&[4, 4]),
            Err(FormatError::RegionStrideRankMismatch {
                rank: 2,
                stride: MAX_HYPERSLAB_RANK + 1,
            })
        );
    }

    #[rstest]
    #[case::full((Bound::Unbounded, Bound::Unbounded), 5, Ok(axis(0, 5, 1)))]
    #[case::empty_at_end((Bound::Included(5), Bound::Excluded(5)), 5, Ok(axis(5, 0, 1)))]
    #[case::open_at_end((Bound::Included(5), Bound::Unbounded), 5, Ok(axis(5, 0, 1)))]
    #[case::exclusive_zero((Bound::Unbounded, Bound::Excluded(0)), 0, Ok(axis(0, 0, 1)))]
    #[case::inclusive_zero_on_one((Bound::Unbounded, Bound::Included(0)), 1, Ok(axis(0, 1, 1)))]
    #[case::excluded_start_included_end((Bound::Excluded(1), Bound::Included(4)), 5, Ok(axis(2, 3, 1)))]
    #[case::excluded_start_empty((Bound::Excluded(4), Bound::Excluded(5)), 5, Ok(axis(5, 0, 1)))]
    #[case::empty_past_end(
        (Bound::Included(6), Bound::Excluded(6)),
        5,
        Err(FormatError::RegionOutOfBounds { dimension: 0, start: 6, count: 0, extent: 5 })
    )]
    #[case::open_past_end(
        (Bound::Included(6), Bound::Unbounded),
        5,
        Err(FormatError::RegionOutOfBounds { dimension: 0, start: 6, count: 0, extent: 5 })
    )]
    #[case::inclusive_past_end(
        (Bound::Included(0), Bound::Included(5)),
        5,
        Err(FormatError::RegionOutOfBounds { dimension: 0, start: 0, count: 6, extent: 5 })
    )]
    #[case::inclusive_zero_on_empty(
        (Bound::Unbounded, Bound::Included(0)),
        0,
        Err(FormatError::RegionOutOfBounds { dimension: 0, start: 0, count: 1, extent: 0 })
    )]
    #[case::max_start_open(
        (Bound::Included(u64::MAX), Bound::Unbounded),
        5,
        Err(FormatError::RegionOutOfBounds { dimension: 0, start: u64::MAX, count: 0, extent: 5 })
    )]
    #[case::inverted_exclusive(
        (Bound::Included(5), Bound::Excluded(3)),
        10,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Included(5),
            end: Bound::Excluded(3),
        })
    )]
    #[case::inverted_inclusive(
        (Bound::Included(5), Bound::Included(4)),
        10,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Included(5),
            end: Bound::Included(4),
        })
    )]
    #[case::inverted_excluded_start(
        (Bound::Excluded(4), Bound::Included(4)),
        10,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Excluded(4),
            end: Bound::Included(4),
        })
    )]
    #[case::to_inclusive_max(
        (Bound::Unbounded, Bound::Included(u64::MAX)),
        5,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Unbounded,
            end: Bound::Included(u64::MAX),
        })
    )]
    #[case::max_to_inclusive_max(
        (Bound::Included(u64::MAX), Bound::Included(u64::MAX)),
        5,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Included(u64::MAX),
            end: Bound::Included(u64::MAX),
        })
    )]
    #[case::excluded_max_start(
        (Bound::Excluded(u64::MAX), Bound::Unbounded),
        5,
        Err(FormatError::InvalidRegionRange {
            dimension: 0,
            start: Bound::Excluded(u64::MAX),
            end: Bound::Unbounded,
        })
    )]
    fn range_resolution_checks_bounds_and_invalid_ranges(
        #[case] range: (Bound<u64>, Bound<u64>),
        #[case] extent: u64,
        #[case] expected: Result<ResolvedAxis, FormatError>,
    ) {
        assert_eq!(
            super::resolve_range_against_extent(0, &range, extent),
            expected
        );
    }

    #[expect(
        clippy::reversed_empty_ranges,
        reason = "constructs inverted ranges to verify rejection"
    )]
    #[test]
    fn hyperslab_reports_errors_in_dimension_order() {
        let out_then_inverted = Hyperslab::new((10..12, 5..3));
        assert_eq!(
            out_then_inverted.resolve(&[5, 10]),
            Err(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 10,
                count: 2,
                extent: 5,
            })
        );

        let valid_then_inverted = Hyperslab::new((0..2, 5..=4));
        assert_eq!(
            valid_then_inverted.resolve(&[5, 10]),
            Err(FormatError::InvalidRegionRange {
                dimension: 1,
                start: Bound::Included(5),
                end: Bound::Included(4),
            })
        );
    }

    #[expect(
        clippy::reversed_empty_ranges,
        reason = "constructs inverted ranges to verify with_count replaces invalid upper bounds"
    )]
    #[test]
    fn with_count_replaces_invalid_upper_bounds_and_preserves_invalid_starts() {
        let from_inclusive_max = Hyperslab::new((..=u64::MAX,)).with_count(&[4]);
        assert_eq!(
            from_inclusive_max,
            Hyperslab::starting_at(&[0]).with_count(&[4])
        );
        assert_eq!(
            from_inclusive_max.resolve(&[10]).unwrap().axes(),
            [axis(0, 4, 1)]
        );

        let from_inverted = Hyperslab::new((5..3,)).with_count(&[4]);
        assert_eq!(from_inverted, Hyperslab::starting_at(&[5]).with_count(&[4]));
        assert_eq!(
            from_inverted.resolve(&[10]).unwrap().axes(),
            [axis(5, 4, 1)]
        );

        let from_tuple = Hyperslab::new((5..3, ..=u64::MAX)).with_count(&[2, 3]);
        assert_eq!(
            from_tuple.resolve(&[10, 10]).unwrap().axes(),
            [axis(5, 2, 1), axis(0, 3, 1)]
        );

        let from_excluded_max_start =
            Hyperslab::new([(Bound::Excluded(u64::MAX), Bound::Excluded(5))]).with_count(&[4]);
        assert_eq!(
            from_excluded_max_start.resolve(&[10]),
            Err(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Excluded(u64::MAX),
                end: Bound::Unbounded,
            })
        );

        let inverted_then_invalid_start =
            Hyperslab::new((5..3, (Bound::Excluded(u64::MAX), Bound::Unbounded)));
        assert_eq!(
            inverted_then_invalid_start.resolve(&[10, 10]),
            Err(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(5),
                end: Bound::Excluded(3),
            })
        );
        assert_eq!(
            inverted_then_invalid_start
                .with_count(&[2, 2])
                .resolve(&[10, 10]),
            Err(FormatError::InvalidRegionRange {
                dimension: 1,
                start: Bound::Excluded(u64::MAX),
                end: Bound::Unbounded,
            })
        );
    }

    #[test]
    fn with_stride_resolves_ranges_open_bounds_and_counts() {
        assert_eq!(
            Hyperslab::new([0..1000, 0..10])
                .with_stride(&[10, 3])
                .resolve(&[1000, 10])
                .unwrap()
                .axes(),
            [axis(0, 100, 10), axis(0, 4, 3)]
        );
        assert_eq!(
            Hyperslab::new((1..=7, 5.., ..))
                .with_stride(&[2, 3, 4])
                .resolve(&[10, 12, 9])
                .unwrap()
                .axes(),
            [axis(1, 4, 2), axis(5, 3, 3), axis(0, 3, 4)]
        );
        assert_eq!(
            Hyperslab::starting_at(&[2, 1])
                .with_stride(&[3, 5])
                .resolve(&[10, 12])
                .unwrap()
                .axes(),
            [axis(2, 3, 3), axis(1, 3, 5)]
        );
        assert_eq!(
            Hyperslab::starting_at(&[1, 2])
                .with_count(&[3, 2])
                .with_stride(&[4, 3])
                .resolve(&[10, 10])
                .unwrap()
                .axes(),
            [axis(1, 3, 4), axis(2, 2, 3)]
        );
        assert_eq!(
            Hyperslab::starting_at(&[1, 2])
                .with_stride(&[4, 3])
                .with_count(&[3, 2]),
            Hyperslab::starting_at(&[1, 2])
                .with_count(&[3, 2])
                .with_stride(&[4, 3])
        );
        assert_eq!(
            Hyperslab::new([0..4, 1..5]).with_stride(&[1, 1]),
            Hyperslab::new([0..4, 1..5])
        );
        assert_eq!(
            Hyperslab::starting_at(&[4])
                .with_count(&[1])
                .with_stride(&[u64::MAX])
                .resolve(&[5])
                .unwrap()
                .axes(),
            [axis(4, 1, u64::MAX)]
        );
        assert_eq!(
            Hyperslab::new((5..5,))
                .with_stride(&[3])
                .resolve(&[5])
                .unwrap()
                .axes(),
            [axis(5, 0, 3)]
        );
        assert_eq!(
            Hyperslab::starting_at(&[5])
                .with_count(&[0])
                .with_stride(&[3])
                .resolve(&[5])
                .unwrap()
                .axes(),
            [axis(5, 0, 3)]
        );
    }

    #[test]
    fn with_stride_rejects_zero_rank_mismatch_out_of_bounds_and_overflow() {
        assert_eq!(
            Hyperslab::new([0..10, 0..10])
                .with_stride(&[2, 0])
                .resolve(&[10, 10]),
            Err(FormatError::ZeroRegionStride { dimension: 1 })
        );
        assert_eq!(
            Hyperslab::new([0..0, 0..10])
                .with_stride(&[0, 2])
                .resolve(&[10, 10]),
            Err(FormatError::ZeroRegionStride { dimension: 0 })
        );
        assert_eq!(
            Hyperslab::new([0..0, 0..10])
                .with_stride(&[2, 0])
                .resolve(&[10, 10]),
            Err(FormatError::ZeroRegionStride { dimension: 1 })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0])
                .with_count(&[0])
                .with_stride(&[0])
                .resolve(&[0]),
            Err(FormatError::ZeroRegionStride { dimension: 0 })
        );

        assert_eq!(
            Hyperslab::new([0..10, 0..10])
                .with_stride(&[2])
                .resolve(&[10, 10]),
            Err(FormatError::RegionStrideRankMismatch { rank: 2, stride: 1 })
        );
        assert_eq!(
            Hyperslab::new([0..10, 0..10])
                .with_stride(&[2, 2, 2])
                .resolve(&[10, 10]),
            Err(FormatError::RegionStrideRankMismatch { rank: 2, stride: 3 })
        );
        assert_eq!(
            Hyperslab::new(()).with_stride(&[1]).resolve(&[]),
            Err(FormatError::RegionStrideRankMismatch { rank: 0, stride: 1 })
        );

        assert_eq!(
            Hyperslab::starting_at(&[2])
                .with_count(&[3])
                .with_stride(&[4])
                .resolve(&[10]),
            Err(FormatError::StridedRegionOutOfBounds {
                dimension: 0,
                start: 2,
                count: 3,
                stride: 4,
                extent: 10,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[0])
                .with_count(&[u64::MAX])
                .with_stride(&[2])
                .resolve(&[10]),
            Err(FormatError::StridedRegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: u64::MAX,
                stride: 2,
                extent: 10,
            })
        );
        assert_eq!(
            Hyperslab::starting_at(&[u64::MAX - 2])
                .with_count(&[2])
                .with_stride(&[3])
                .resolve(&[u64::MAX - 1]),
            Err(FormatError::StridedRegionOutOfBounds {
                dimension: 0,
                start: u64::MAX - 2,
                count: 2,
                stride: 3,
                extent: u64::MAX - 1,
            })
        );
        assert_eq!(
            Hyperslab::new((0..11,)).with_stride(&[3]).resolve(&[10]),
            Err(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 11,
                extent: 10,
            })
        );
    }
}

//! Chunk-origin window for pruning version 1 chunk B-tree traversals.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU64;
use core::ops::Range;

use crate::error::FormatError;
use crate::read_region::ReadRegion;

/// Builds the chunk-origin window covering `region`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidChunkGeometry`] if the length of `chunk_dims` differs from the
/// dataspace rank, `region` is empty, or any chunk dimension is zero.
pub(crate) fn from_region(
    region: &ReadRegion<'_>,
    chunk_dims: &[u64],
) -> Result<ChunkWindow, FormatError> {
    let rank = region.spec().dataspace().dimensions().len();
    if chunk_dims.len() != rank {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk dimensions must have the same rank as the dataset shape",
        ));
    }
    if region.is_empty() {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk window requires a nonempty region",
        ));
    }
    ChunkWindow::from_axis_ranges(
        region.axes().map(|axis| axis.start()..axis.end()),
        chunk_dims,
    )
}

/// Inclusive chunk-origin bounds along each axis of a nonempty region.
///
/// Each axis stores its chunk dimension and the aligned origins of the first and last chunks
/// that intersect the region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ChunkWindow {
    axes: ChunkWindowAxes,
}

impl ChunkWindow {
    /// Builds the chunk-origin window covering `ranges`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_dims` has a different length than
    /// `ranges`, any range is empty, or any chunk dimension is zero.
    pub(crate) fn from_axis_ranges(
        ranges: impl IntoIterator<Item = Range<u64>>,
        chunk_dims: &[u64],
    ) -> Result<Self, FormatError> {
        let mut ranges = ranges.into_iter();
        let rank = chunk_dims.len();
        let axes = if let Ok(len) = u8::try_from(rank)
            && usize::from(len) <= INLINE_RANK_LIMIT
        {
            let mut inline = [ChunkAxisBounds::ZERO; INLINE_RANK_LIMIT];
            for (slot, &raw_chunk_dim) in inline.iter_mut().zip(chunk_dims) {
                let Some(range) = ranges.next() else {
                    return Err(FormatError::InvalidChunkGeometry(
                        "chunk dimensions must have the same rank as the dataset shape",
                    ));
                };
                *slot = ChunkAxisBounds::from_range(range, raw_chunk_dim)?;
            }
            ChunkWindowAxes::Inline { axes: inline, len }
        } else {
            let mut heap = Vec::with_capacity(rank);
            for &raw_chunk_dim in chunk_dims {
                let Some(range) = ranges.next() else {
                    return Err(FormatError::InvalidChunkGeometry(
                        "chunk dimensions must have the same rank as the dataset shape",
                    ));
                };
                heap.push(ChunkAxisBounds::from_range(range, raw_chunk_dim)?);
            }
            ChunkWindowAxes::Heap(heap)
        };
        if ranges.next().is_some() {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk dimensions must have the same rank as the dataset shape",
            ));
        }
        Ok(Self { axes })
    }

    /// Returns `true` if any aligned chunk origin in this window falls in the half-open
    /// lexicographical range `[left, right)`.
    ///
    /// Each candidate chunk origin has zero trailing coordinates beyond the window's rank.
    pub(crate) fn intersects_key_range(
        &self,
        left: impl IntoIterator<Item = u64, IntoIter: Clone>,
        right: impl IntoIterator<Item = u64>,
    ) -> bool {
        let axes = self.axes();
        let left = left.into_iter();
        let mut left_scan = left.clone();
        let mut pivot: Option<(usize, u64)> = None;
        let mut last_bumpable: Option<(usize, u64)> = None;

        for (dimension, axis) in axes.iter().enumerate() {
            let Some(left_coord) = left_scan.next() else {
                pivot = Some((dimension, axis.low));
                break;
            };
            if left_coord < axis.low {
                pivot = Some((dimension, axis.low));
                break;
            }
            if left_coord > axis.high {
                let Some((bump_dim, bump_left)) = last_bumpable else {
                    return false;
                };
                pivot = Some((bump_dim, bump_left + axes[bump_dim].chunk_dim.get()));
                break;
            }
            let step = axis.chunk_dim.get();
            let remainder = left_coord % step;
            if remainder != 0 {
                pivot = Some((dimension, left_coord + (step - remainder)));
                break;
            }
            if left_coord < axis.high {
                last_bumpable = Some((dimension, left_coord));
            }
        }

        if pivot.is_none() && left_scan.any(|trailing| trailing != 0) {
            let Some((bump_dim, bump_left)) = last_bumpable else {
                return false;
            };
            pivot = Some((bump_dim, bump_left + axes[bump_dim].chunk_dim.get()));
        }

        let mut left_cmp = left;
        let mut right_cmp = right.into_iter();
        for (dimension, axis) in axes.iter().enumerate() {
            let Some(right_coord) = right_cmp.next() else {
                return false;
            };
            let candidate = match pivot {
                Some((pivot_dim, pivot_val)) if dimension == pivot_dim => pivot_val,
                Some((pivot_dim, _)) if dimension > pivot_dim => axis.low,
                Some(_) | None => match left_cmp.next() {
                    Some(left_coord) => left_coord,
                    None => return false,
                },
            };
            match candidate.cmp(&right_coord) {
                Ordering::Less => return true,
                Ordering::Greater => return false,
                Ordering::Equal => {}
            }
        }
        right_cmp.any(|trailing| trailing != 0)
    }

    /// Returns `true` if `offsets` identifies an aligned chunk origin in this window with zero
    /// trailing coordinates.
    pub(crate) fn contains_chunk(&self, offsets: impl IntoIterator<Item = u64>) -> bool {
        let mut offsets = offsets.into_iter();
        for axis in self.axes() {
            let Some(offset) = offsets.next() else {
                return false;
            };
            if offset < axis.low
                || offset > axis.high
                || !offset.is_multiple_of(axis.chunk_dim.get())
            {
                return false;
            }
        }
        offsets.all(|trailing| trailing == 0)
    }

    fn axes(&self) -> &[ChunkAxisBounds] {
        match &self.axes {
            ChunkWindowAxes::Inline { axes, len } => &axes[..usize::from(*len)],
            ChunkWindowAxes::Heap(axes) => axes,
        }
    }
}

#[expect(
    variant_size_differences,
    reason = "inline storage avoids heap allocation for datasets up to rank 6"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
enum ChunkWindowAxes {
    Heap(Vec<ChunkAxisBounds>),
    Inline {
        axes: [ChunkAxisBounds; INLINE_RANK_LIMIT],
        len: u8,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ChunkAxisBounds {
    low: u64,
    high: u64,
    chunk_dim: NonZeroU64,
}

impl ChunkAxisBounds {
    fn from_range(range: Range<u64>, raw_chunk_dim: u64) -> Result<Self, FormatError> {
        if range.is_empty() {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk window requires a nonempty region",
            ));
        }
        let chunk_dim = NonZeroU64::new(raw_chunk_dim).ok_or(FormatError::InvalidChunkGeometry(
            "chunk dimension must be nonzero",
        ))?;
        let step = chunk_dim.get();
        Ok(Self {
            low: (range.start / step) * step,
            high: ((range.end - 1) / step) * step,
            chunk_dim,
        })
    }

    const ZERO: Self = Self {
        low: 0,
        high: 0,
        chunk_dim: NonZeroU64::MIN,
    };
}

const INLINE_RANK_LIMIT: usize = 6;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use rstest::rstest;

    use super::{ChunkWindow, ChunkWindowAxes};
    use crate::data_layout::DataLayout;
    use crate::dataspace::Dataspace;
    use crate::error::FormatError;
    use crate::fill_value::FillPattern;
    use crate::read_region::ReadRegion;
    use crate::read_spec::RawReadSpec;
    use crate::type_builders;

    fn make_window(
        start: &[u64],
        count: &[u64],
        chunk_dims: &[u64],
    ) -> Result<ChunkWindow, FormatError> {
        ChunkWindow::from_axis_ranges(start.iter().zip(count).map(|(&s, &c)| s..s + c), chunk_dims)
    }

    fn make_region_window(
        shape: &[u64],
        start: &[u64],
        count: &[u64],
        chunk_dims: &[u64],
    ) -> Result<ChunkWindow, FormatError> {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = if shape.is_empty() {
            Dataspace::scalar()
        } else {
            Dataspace::simple(shape.to_vec(), None).unwrap()
        };
        let datatype = type_builders::make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(spec, start, count).unwrap();
        super::from_region(&region, chunk_dims)
    }

    #[test]
    fn from_region_rejects_rank_mismatch() {
        let err = make_region_window(&[10, 10], &[0, 0], &[2, 2], &[4]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry(
                "chunk dimensions must have the same rank as the dataset shape"
            )
        );
    }

    #[test]
    fn from_region_rejects_empty_region() {
        let err = make_region_window(&[10, 10], &[0, 0], &[0, 2], &[4, 4]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry("chunk window requires a nonempty region")
        );
    }

    #[test]
    fn from_region_matches_from_axis_ranges() {
        let from_region = make_region_window(&[20, 20], &[10, 6], &[3, 7], &[2, 6]).unwrap();
        let from_ranges = make_window(&[10, 6], &[3, 7], &[2, 6]).unwrap();
        assert_eq!(from_region, from_ranges);
    }

    #[rstest]
    #[case::fewer_chunk_dims(&[0, 0], &[2, 2], &[4])]
    #[case::more_chunk_dims(&[0], &[2], &[4, 4])]
    fn from_axis_ranges_rejects_rank_mismatch(
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] chunk_dims: &[u64],
    ) {
        let err = make_window(start, count, chunk_dims).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry(
                "chunk dimensions must have the same rank as the dataset shape"
            )
        );
    }

    #[test]
    fn from_axis_ranges_rejects_zero_chunk_dimension() {
        let err = make_window(&[0, 0], &[2, 2], &[4, 0]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry("chunk dimension must be nonzero")
        );
    }

    #[rstest]
    #[case::empty(0..0)]
    #[case::inverted(core::ops::Range { start: 5, end: 3 })]
    fn from_axis_ranges_rejects_empty_or_inverted_range(#[case] range: core::ops::Range<u64>) {
        let err = ChunkWindow::from_axis_ranges([range, 0..2], &[4, 4]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry("chunk window requires a nonempty region")
        );
    }

    #[rstest]
    #[case::aligned(&[10, 6], &[1, 1])]
    #[case::unaligned_interior(&[11, 7], &[1, 1])]
    fn single_chunk_queries_align_identically_and_exclude_following_range(
        #[case] start: &[u64],
        #[case] count: &[u64],
    ) {
        let window = make_window(start, count, &[2, 6]).unwrap();
        assert!(matches!(
            window.axes,
            ChunkWindowAxes::Inline { len: 2, .. }
        ));
        assert!(window.intersects_key_range([10, 6, 0], [10, 12, 0]));
        assert!(!window.intersects_key_range([10, 12, 0], [12, 0, 0]));
        assert!(window.contains_chunk([10, 6, 0]));
        assert!(!window.contains_chunk([10, 12, 0]));
    }

    #[test]
    fn trailing_coordinate_bounds_and_nonzero_trailing_keys_match_contains_chunk() {
        let single = make_window(&[10, 6], &[1, 1], &[2, 6]).unwrap();
        assert!(single.intersects_key_range([10, 6, 0], [10, 6, 1]));
        assert!(single.intersects_key_range([10, 6, 0], [10, 6, 42]));
        assert!(!single.intersects_key_range([10, 6, 0], [10, 6, 0]));
        assert!(!single.intersects_key_range([10, 6, 1], [10, 6, 2]));
        assert!(!single.contains_chunk([10, 6, 1]));
        assert!(!single.contains_chunk([10, 6, 99]));

        let multi = make_window(&[10, 6], &[3, 7], &[2, 6]).unwrap();
        assert!(!multi.intersects_key_range([10, 6, 1], [10, 12, 0]));
        assert!(multi.intersects_key_range([10, 6, 1], [10, 12, 1]));
        assert!(!multi.intersects_key_range([10, 6, 1], [10, 6, 2]));
        assert!(!multi.contains_chunk([10, 6, 1]));
        assert!(multi.contains_chunk([10, 12, 0]));
    }

    #[test]
    fn empty_and_reversed_ranges_are_excluded_for_all_key_lengths() {
        let window = make_window(&[10, 6], &[3, 7], &[2, 6]).unwrap();
        assert!(!window.intersects_key_range([10, 6, 0], [10, 6, 0]));
        assert!(!window.intersects_key_range([10, 6], [10, 6]));
        assert!(!window.intersects_key_range([10], [10]));
        assert!(!window.intersects_key_range([], []));
        assert!(!window.intersects_key_range([10, 12, 0], [10, 6, 0]));
        assert!(!window.intersects_key_range([10, 6, 1], [10, 6, 0]));

        let scalar = make_window(&[], &[], &[]).unwrap();
        assert!(!scalar.intersects_key_range([], []));
        assert!(!scalar.intersects_key_range([0], [0]));
        assert!(scalar.intersects_key_range([0], [1]));
        assert!(!scalar.intersects_key_range([1], [2]));
        assert!(scalar.contains_chunk([0]));
        assert!(!scalar.contains_chunk([1]));
    }

    #[test]
    fn misaligned_interior_offsets_are_excluded_by_contains_chunk_and_unit_ranges() {
        let window = make_window(&[6, 4], &[8, 9], &[3, 4]).unwrap();
        assert!(window.contains_chunk([6, 4, 0]));
        assert!(!window.contains_chunk([7, 4, 0]));
        assert!(!window.contains_chunk([6, 5, 0]));
        assert!(!window.contains_chunk([7, 5, 0]));
        assert!(!window.intersects_key_range([7, 4, 0], [7, 4, 1]));
        assert!(!window.intersects_key_range([6, 5, 0], [6, 5, 1]));
        assert!(!window.intersects_key_range([6, 5, 0], [6, 8, 0]));
        assert!(window.intersects_key_range([6, 5, 0], [6, 8, 1]));
    }

    #[test]
    fn intersects_key_range_excludes_gap_between_chunk_origins() {
        let window = make_window(&[10, 6], &[3, 1], &[2, 6]).unwrap();
        assert!(!window.intersects_key_range([10, 12, 0], [11, 18, 0]));
        assert!(!window.intersects_key_range([10, 12, 0], [12, 6, 0]));
        assert!(window.intersects_key_range([10, 12, 0], [12, 7, 0]));
    }

    #[test]
    fn intersects_key_range_carries_across_fixed_middle_dimension() {
        let window = make_window(&[0, 4, 0], &[5, 1, 3], &[2, 2, 2]).unwrap();
        assert!(!window.intersects_key_range([2, 4, 4, 0], [4, 4, 0, 0]));
        assert!(window.intersects_key_range([2, 4, 4, 0], [4, 4, 1, 0]));
        assert!(!window.intersects_key_range([2, 4, 4, 0], [4, 2, 10, 0]));
    }

    #[test]
    fn intersects_key_range_and_contains_chunk_match_exhaustive_2d_v1_key_oracle() {
        let chunk_dims = [3u64, 4u64];
        let window = make_window(&[3, 4], &[7, 5], &chunk_dims).unwrap();
        let grid_points: Vec<[u64; 3]> = (3..=9)
            .step_by(3)
            .flat_map(|x| (4..=8).step_by(4).map(move |y| [x, y, 0]))
            .collect();
        for lx in 0..=11u64 {
            for ly in 0..=10u64 {
                for lt in 0..=1u64 {
                    let key = [lx, ly, lt];
                    let key_succ = [lx, ly, lt + 1];
                    let in_grid = grid_points.contains(&key);
                    assert_eq!(window.contains_chunk(key), in_grid, "key={key:?}");
                    assert_eq!(
                        window.intersects_key_range(key, key_succ),
                        in_grid,
                        "unit range for key={key:?}"
                    );
                }
            }
        }
        for lx in 0..=10u64 {
            for ly in 0..=10u64 {
                for lt in 0..=1u64 {
                    let left = [lx, ly, lt];
                    for rx in lx..=10u64 {
                        let ry_start = if rx == lx { ly } else { 0 };
                        for ry in ry_start..=10u64 {
                            let rt_start = if rx == lx && ry == ly { lt } else { 0 };
                            for rt in rt_start..=1u64 {
                                let right = [rx, ry, rt];
                                let expected = grid_points
                                    .iter()
                                    .any(|&point| left <= point && point < right);
                                assert_eq!(
                                    window.intersects_key_range(left, right),
                                    expected,
                                    "left={left:?}, right={right:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn inline_and_heap_storage_boundaries_match_rank_limit() {
        let six_d = make_window(&[1; 6], &[2; 6], &[2; 6]).unwrap();
        assert!(matches!(six_d.axes, ChunkWindowAxes::Inline { len: 6, .. }));
        assert!(six_d.contains_chunk([0, 0, 0, 0, 0, 0, 0]));

        let seven_d = make_window(&[1; 7], &[2; 7], &[2; 7]).unwrap();
        assert!(matches!(seven_d.axes, ChunkWindowAxes::Heap(ref axes) if axes.len() == 7));
        assert!(seven_d.contains_chunk([0, 0, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn intersects_key_range_matches_and_excludes_32d_window() {
        let rank = 32usize;
        let start = vec![1u64; rank];
        let count = vec![1u64; rank];
        let chunk_dims = vec![1u64; rank];
        let window = make_window(&start, &count, &chunk_dims).unwrap();
        let mut left = vec![1u64; rank];
        let mut right = vec![1u64; rank];
        right[rank - 1] = 2;
        assert!(window.intersects_key_range(left.iter().copied(), right.iter().copied()));
        left[rank - 1] = 2;
        right[rank - 1] = 3;
        assert!(!window.intersects_key_range(left.iter().copied(), right.iter().copied()));
    }
}

//! The chunks a read region can touch, as a box of grid-aligned chunk offsets, for pruning a chunk
//! index.
//!
//! A version 1 B-tree orders chunks by their offsets, compared dimension by dimension. Child `i`
//! of a node holds the chunks from its key up to the next child's key, so a read only needs the
//! children whose key range holds a chunk that overlaps the region. Testing that range against
//! the box of offsets of overlapping chunks lets a read descend to those children instead of
//! walking the whole tree.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU64;

use crate::read_region::ReadRegion;

/// The grid-aligned offsets of chunks overlapping a read region, per dimension, inclusive.
///
/// A chunk at grid offset `c` (a multiple of chunk length `n`) overlaps `start..end` when
/// `c < end` and `c + n > start`, so `c` lies in
/// `start - (start % n)..=(end - 1) - ((end - 1) % n)` with step `n`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ChunkWindow {
    axes: Vec<AxisWindow>,
}

impl ChunkWindow {
    /// Builds the chunk window for a nonempty [`ReadRegion`] and chunk dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkWindowError::EmptyRegion`] if `region` is empty,
    /// [`ChunkWindowError::RankMismatch`] if `chunk_dims.len()` differs from the region's rank,
    /// and [`ChunkWindowError::ZeroChunkDim`] if any chunk dimension is zero.
    pub(crate) fn from_region(
        region: &ReadRegion<'_>,
        chunk_dims: &[u64],
    ) -> Result<Self, ChunkWindowError> {
        if region.is_empty() {
            return Err(ChunkWindowError::EmptyRegion);
        }
        let region_rank = region.spec().dataspace().dimensions().len();
        if region_rank != chunk_dims.len() {
            return Err(ChunkWindowError::RankMismatch {
                region_rank,
                chunk_rank: chunk_dims.len(),
            });
        }
        let mut axes = Vec::with_capacity(chunk_dims.len());
        for (dimension, (axis, &length)) in region.axes().zip(chunk_dims).enumerate() {
            let stride =
                NonZeroU64::new(length).ok_or(ChunkWindowError::ZeroChunkDim { dimension })?;
            let window = AxisWindow::new(axis.start(), axis.end(), stride)
                .ok_or(ChunkWindowError::EmptyRegion)?;
            axes.push(window);
        }
        if axes.len() != chunk_dims.len() {
            return Err(ChunkWindowError::RankMismatch {
                region_rank: axes.len(),
                chunk_rank: chunk_dims.len(),
            });
        }
        Ok(Self { axes })
    }

    /// Builds a chunk window directly from `(start, end)` bounds per dimension for tests.
    #[cfg(test)]
    pub(crate) fn from_bounds(
        bounds: &[(u64, u64)],
        chunk_dims: &[u64],
    ) -> Result<Self, ChunkWindowError> {
        if bounds.len() != chunk_dims.len() {
            return Err(ChunkWindowError::RankMismatch {
                region_rank: bounds.len(),
                chunk_rank: chunk_dims.len(),
            });
        }
        let mut axes = Vec::with_capacity(chunk_dims.len());
        for (dimension, (&(start, end), &length)) in bounds.iter().zip(chunk_dims).enumerate() {
            let stride =
                NonZeroU64::new(length).ok_or(ChunkWindowError::ZeroChunkDim { dimension })?;
            let window =
                AxisWindow::new(start, end, stride).ok_or(ChunkWindowError::EmptyRegion)?;
            axes.push(window);
        }
        Ok(Self { axes })
    }

    /// Whether a grid-aligned chunk offset `x` in this window satisfies `lower <= x <= upper`,
    /// compared dimension by dimension. `upper` is `None` where the range has no end.
    ///
    /// The upper bound is taken inclusively, so a child whose range ends where the window begins
    /// is kept: a read may visit a node more than it needs, never fewer. Keys longer than the
    /// window's rank (a version 1 key's trailing offset into the element) are compared on the
    /// window's dimensions only.
    ///
    /// Because the window is a Cartesian product of grid-aligned intervals, a point `x` in the
    /// window satisfies `lower <= x <= upper` if and only if the lexicographically smallest point
    /// `x*` in the window with `x* >= lower` exists and satisfies `x* <= upper`.
    pub(crate) fn intersects_key_range(&self, lower: &[u64], upper: Option<&[u64]>) -> bool {
        // Pass 1: find the lexicographically smallest grid-aligned `x*` in the window with
        // `x* >= lower`. `x*` agrees with `lower` on dimensions `0..split_dim`, takes `split_val`
        // at `split_dim`, and takes `axis.low` on all dimensions `> split_dim`. When `split` is
        // `None`, `lower` itself lies in the window across every dimension.
        let mut last_bump: Option<(usize, u64)> = None;
        let mut split: Option<(usize, u64)> = None;

        for (d, axis) in self.axes.iter().enumerate() {
            let a = lower.get(d).copied().unwrap_or(0);
            if a < axis.low {
                split = Some((d, axis.low));
                break;
            }
            if a > axis.high {
                let Some(bump) = last_bump else {
                    return false;
                };
                split = Some(bump);
                break;
            }
            let s = axis.stride.get();
            let rem = (a - axis.low) % s;
            if rem == 0 {
                if a < axis.high {
                    // Both `a` and `axis.high` are multiples of `s`, so `a + s <= axis.high`.
                    last_bump = Some((d, a + s));
                }
            } else {
                // `axis.high - axis.low` is a multiple of `s` and `a - axis.low` is not, so
                // `a + (s - rem) <= axis.high`.
                split = Some((d, a + (s - rem)));
                break;
            }
        }

        let Some(upper) = upper else {
            return true;
        };

        // Pass 2: check `x* <= upper` lexicographically.
        for (d, axis) in self.axes.iter().enumerate() {
            let x_d = match split {
                Some((split_dim, split_val)) if d == split_dim => split_val,
                Some((split_dim, _)) if d > split_dim => axis.low,
                _ => lower.get(d).copied().unwrap_or(0),
            };
            let u_d = upper.get(d).copied().unwrap_or(u64::MAX);
            match x_d.cmp(&u_d) {
                Ordering::Less => return true,
                Ordering::Greater => return false,
                Ordering::Equal => {}
            }
        }
        true
    }
}

/// Why a [`ChunkWindow`] could not be constructed from a region and chunk dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChunkWindowError {
    /// The region contains no elements.
    EmptyRegion,
    /// The chunk dimension slice has a different rank from the region.
    RankMismatch {
        region_rank: usize,
        chunk_rank: usize,
    },
    /// A chunk dimension has length zero.
    ZeroChunkDim { dimension: usize },
}

/// The chunk-grid range of one dimension, inclusive at both ends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AxisWindow {
    /// Offset of the first overlapping chunk (a multiple of `stride`).
    low: u64,
    /// Offset of the last overlapping chunk (a multiple of `stride`, `>= low`).
    high: u64,
    /// Chunk length along this dimension.
    stride: NonZeroU64,
}

impl AxisWindow {
    /// Builds the chunk-grid range overlapping `start..end` for a chunk of length `stride`.
    fn new(start: u64, end: u64, stride: NonZeroU64) -> Option<Self> {
        if start >= end {
            return None;
        }
        let s = stride.get();
        let low = start - start % s;
        let last = end - 1;
        let high = last - last % s;
        Some(Self { low, high, stride })
    }
}

#[cfg(test)]
mod tests {
    use super::{ChunkWindow, ChunkWindowError};

    /// `t(366, 720, 1440)` in `6 x 8 x 15` chunks, as ERA5 `t2m` in netCDF-4.
    const CHUNKS: [u64; 3] = [6, 8, 15];

    fn window(region: [(u64, u64); 3]) -> ChunkWindow {
        ChunkWindow::from_bounds(&region, &CHUNKS).expect("window")
    }

    #[test]
    fn the_box_aligns_both_ends_to_the_chunk_grid() {
        let w = window([(10, 11), (0, 720), (700, 701)]);
        let lows: Vec<u64> = w.axes.iter().map(|a| a.low).collect();
        let highs: Vec<u64> = w.axes.iter().map(|a| a.high).collect();
        assert_eq!(lows, [6, 0, 690]);
        assert_eq!(highs, [6, 712, 690]);

        assert_eq!(
            ChunkWindow::from_bounds(&[(3, 3), (0, 1), (0, 1)], &CHUNKS),
            Err(ChunkWindowError::EmptyRegion)
        );
        assert_eq!(
            ChunkWindow::from_bounds(&[(0, 1), (0, 1)], &CHUNKS),
            Err(ChunkWindowError::RankMismatch {
                region_rank: 2,
                chunk_rank: 3
            })
        );
        assert_eq!(
            ChunkWindow::from_bounds(&[(0, 1), (0, 1)], &[4, 0]),
            Err(ChunkWindowError::ZeroChunkDim { dimension: 1 })
        );
    }

    #[test]
    fn unaligned_region_end_does_not_falsely_unlock_later_dimensions() {
        // Both `[(10, 11), (6, 7)]` and `[(11, 12), (7, 8)]` touch only chunk `[10, 6]` on a
        // 2 x 2 grid. Leaf `[10, 12]..[12, 0]` does not contain `[10, 6]`.
        let aligned = ChunkWindow::from_bounds(&[(10, 11), (6, 7)], &[2, 2]).unwrap();
        let unaligned = ChunkWindow::from_bounds(&[(11, 12), (7, 8)], &[2, 2]).unwrap();
        assert_eq!(aligned, unaligned);
        assert!(!unaligned.intersects_key_range(&[10, 12, 0], Some(&[12, 0, 0])));
    }

    #[test]
    fn stride_gap_between_adjacent_chunks_is_not_treated_as_free() {
        // Multi-chunk window along dim 0 (`{0, 10, 20}`), single chunk along dim 1 (`{0}`).
        // Between `a = 0` and `b = 9` there is no valid chunk offset for stride 10.
        let w = ChunkWindow::from_bounds(&[(0, 21), (0, 1)], &[10, 10]).unwrap();
        assert!(!w.intersects_key_range(&[0, 50], Some(&[9, 90])));
        assert!(w.intersects_key_range(&[0, 50], Some(&[10, 0])));
    }

    #[test]
    fn a_map_intersects_only_its_time_row() {
        // One time step, the whole map: chunks at time offset 6.
        let w = window([(10, 11), (0, 720), (0, 1440)]);
        assert!(w.intersects_key_range(&[6, 0, 0], Some(&[6, 400, 0])));
        assert!(
            w.intersects_key_range(&[0, 0, 0], Some(&[6, 0, 0])),
            "an upper bound at the row's first chunk is kept (inclusive)"
        );
        assert!(
            !w.intersects_key_range(&[0, 0, 0], Some(&[0, 712, 1425])),
            "before the row"
        );
        assert!(!w.intersects_key_range(&[12, 0, 0], None), "after the row");
        assert!(
            w.intersects_key_range(&[0, 0, 0], Some(&[12, 0, 0])),
            "a range spanning the row"
        );
    }

    #[test]
    fn a_point_series_intersects_one_chunk_per_time_row() {
        // Every time step at latitude 200, longitude 700: chunk (*, 200, 690).
        let w = window([(0, 366), (200, 201), (700, 701)]);
        assert!(w.intersects_key_range(&[12, 200, 600], Some(&[12, 200, 720])));
        assert!(
            !w.intersects_key_range(&[12, 200, 0], Some(&[12, 200, 675])),
            "the chunks before it"
        );
        assert!(
            !w.intersects_key_range(&[12, 200, 705], Some(&[12, 208, 0])),
            "the chunks after it"
        );
        assert!(
            !w.intersects_key_range(&[12, 192, 0], Some(&[12, 192, 1425])),
            "the row above"
        );
        assert!(
            !w.intersects_key_range(&[12, 208, 0], Some(&[12, 400, 0])),
            "later rows"
        );
        assert!(
            !w.intersects_key_range(&[12, 208, 0], Some(&[18, 0, 0])),
            "between time rows: stops at t=18 before lat=200"
        );
        assert!(
            w.intersects_key_range(&[12, 208, 0], Some(&[18, 200, 690])),
            "reaches the next time row's chunk"
        );
    }

    #[test]
    fn bounds_binding_through_equal_offsets() {
        let w = window([(0, 366), (200, 201), (700, 701)]);
        // Both keys at time 12, row 200: only longitude decides.
        assert!(w.intersects_key_range(&[12, 200, 690], Some(&[12, 200, 690])));
        assert!(!w.intersects_key_range(&[12, 200, 675], Some(&[12, 200, 675])));
        // A key past the last offset of every dimension holds nothing.
        assert!(!w.intersects_key_range(&[366, 0, 0], None));
        // The trailing element offset of a version 1 key is ignored.
        assert!(w.intersects_key_range(&[12, 200, 690, 0], Some(&[12, 200, 705, 0])));
    }

    #[test]
    fn high_rank_window_runs_iteratively() {
        let rank = 1024;
        let bounds = vec![(10, 15); rank];
        let chunks = vec![4; rank];
        let w = ChunkWindow::from_bounds(&bounds, &chunks).unwrap();
        let lower = vec![8; rank];
        let upper = vec![12; rank];
        assert!(w.intersects_key_range(&lower, Some(&upper)));
        let past = vec![16; rank];
        assert!(!w.intersects_key_range(&past, None));
    }

    /// `intersects_key_range` agrees with checking every grid-aligned chunk offset, both on unit
    /// chunks and on non-unit chunk strides.
    #[test]
    fn agrees_with_every_grid_offset() {
        let grids: [([u64; 3], [u64; 3]); 2] = [([1, 1, 1], [4, 4, 4]), ([2, 3, 2], [6, 9, 6])];
        let mut checked = 0;
        for (chunk_dims, extents) in grids {
            let chunk_origins = move || {
                (0..extents[0])
                    .step_by(chunk_dims[0] as usize)
                    .flat_map(move |a| {
                        (0..extents[1])
                            .step_by(chunk_dims[1] as usize)
                            .flat_map(move |b| {
                                (0..extents[2])
                                    .step_by(chunk_dims[2] as usize)
                                    .map(move |c| [a, b, c])
                            })
                    })
            };
            let keys: Vec<[u64; 3]> = (0..=extents[0])
                .step_by(2)
                .flat_map(|a| {
                    (0..=extents[1])
                        .step_by(2)
                        .flat_map(move |b| (0..=extents[2]).step_by(2).map(move |c| [a, b, c]))
                })
                .collect();

            for a0 in (0..extents[0]).step_by(2) {
                for b0 in (0..extents[1]).step_by(3) {
                    for c0 in (0..extents[2]).step_by(2) {
                        for len in [1, 2, 4] {
                            let region = [
                                (a0, (a0 + len).min(extents[0])),
                                (b0, (b0 + len).min(extents[1])),
                                (c0, (c0 + len).min(extents[2])),
                            ];
                            let w = ChunkWindow::from_bounds(&region, &chunk_dims).unwrap();
                            let overlaps = |x: &[u64; 3]| {
                                (0..3).all(|d| {
                                    x[d] < region[d].1 && x[d] + chunk_dims[d] > region[d].0
                                })
                            };
                            for &lower in keys.iter().step_by(5) {
                                for upper in keys.iter().copied().step_by(7).map(Some).chain([None])
                                {
                                    let any = chunk_origins().any(|x| {
                                        lower <= x && upper.is_none_or(|u| x <= u) && overlaps(&x)
                                    });
                                    assert_eq!(
                                        w.intersects_key_range(
                                            &lower,
                                            upper.as_ref().map(|u| &u[..])
                                        ),
                                        any,
                                        "chunks={chunk_dims:?} region={region:?} lower={lower:?} upper={upper:?}"
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000);
    }
}

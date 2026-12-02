//! The chunks a read region can touch, as a box of chunk offsets, for pruning a chunk index.
//!
//! A version 1 B-tree orders chunks by their offsets, compared dimension by dimension. Child `i`
//! of a node holds the chunks from its key up to the next child's key, so a read only needs the
//! children whose key range holds a chunk that overlaps the region. Testing that range against
//! the box of offsets of overlapping chunks lets a read descend to those children instead of
//! walking the whole tree.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// The offsets a chunk overlapping a region can have, per dimension, inclusive.
///
/// A chunk at offset `c` with length `n` overlaps `start..end` when `c < end` and `c + n > start`,
/// so `c` lies in `start - (start % n)..=end - 1` for the chunks of the grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkWindow {
    low: Vec<u64>,
    high: Vec<u64>,
}

impl ChunkWindow {
    /// The window of a nonempty region of `(start, end)` per dimension, chunked by `chunk_dims`.
    ///
    /// Returns `None` where a range is empty, a chunk length is zero, or the ranks differ.
    pub(crate) fn new(
        region: impl IntoIterator<Item = (u64, u64)>,
        chunk_dims: &[u64],
    ) -> Option<Self> {
        let mut low = Vec::with_capacity(chunk_dims.len());
        let mut high = Vec::with_capacity(chunk_dims.len());
        let mut region = region.into_iter();
        for &length in chunk_dims {
            let (start, end) = region.next()?;
            if start >= end || length == 0 {
                return None;
            }
            low.push(start - start % length);
            high.push(end - 1);
        }
        region.next().is_none().then_some(Self { low, high })
    }

    /// Whether a chunk offset `x` with `lower <= x <= upper`, compared dimension by dimension,
    /// lies in the window. `upper` is `None` where the range has no end.
    ///
    /// The upper bound is taken inclusively, so a child whose range ends where the window begins
    /// is kept: a read may visit a node more than it needs, never fewer. Keys longer than the
    /// window's rank (a version 1 key's trailing offset into the element) are compared on the
    /// window's dimensions only.
    pub(crate) fn meets(&self, lower: &[u64], upper: Option<&[u64]>) -> bool {
        self.meets_from(0, Some(lower), upper)
    }

    /// [`meets`](Self::meets) from dimension `d` on, `lower` and `upper` still binding where
    /// they are `Some`: every earlier offset of `x` equals theirs.
    fn meets_from(&self, d: usize, lower: Option<&[u64]>, upper: Option<&[u64]>) -> bool {
        let (Some(&low), Some(&high)) = (self.low.get(d), self.high.get(d)) else {
            return true;
        };
        let at = |bound: Option<&[u64]>| bound.and_then(|b| b.get(d).copied());
        let (a, b) = (at(lower), at(upper));
        let min = a.map_or(low, |a| low.max(a));
        let max = b.map_or(high, |b| high.min(b));
        if min > max {
            return false;
        }
        // An offset strictly between the binding ones frees every later dimension.
        let free_min = a.map_or(Some(min), |a| a.checked_add(1).map(|n| n.max(min)));
        let free_max = b.map_or(Some(max), |b| b.checked_sub(1).map(|n| n.min(max)));
        if let (Some(lo), Some(hi)) = (free_min, free_max)
            && lo <= hi
        {
            return true;
        }
        // Otherwise `x` takes a binding offset here, and that bound binds on.
        let on_lower = a.is_some_and(|a| (min..=max).contains(&a))
            && self.meets_from(d + 1, lower, upper.filter(|_| a == b));
        on_lower
            || b.is_some_and(|b| (min..=max).contains(&b) && a != Some(b))
                && self.meets_from(d + 1, None, upper)
    }
}

#[cfg(test)]
mod tests {
    use super::ChunkWindow;

    /// `t(366, 720, 1440)` in `6 x 8 x 15` chunks, as ERA5 `t2m` in netCDF-4.
    const CHUNKS: [u64; 3] = [6, 8, 15];

    fn window(region: [(u64, u64); 3]) -> ChunkWindow {
        ChunkWindow::new(region, &CHUNKS).expect("window")
    }

    #[test]
    fn the_box_starts_at_the_first_overlapping_chunk() {
        let w = window([(10, 11), (0, 720), (700, 701)]);
        assert_eq!(w.low, [6, 0, 690]);
        assert_eq!(w.high, [10, 719, 700]);
        assert_eq!(ChunkWindow::new([(3, 3), (0, 1), (0, 1)], &CHUNKS), None);
        assert_eq!(ChunkWindow::new([(0, 1), (0, 1)], &CHUNKS), None);
    }

    #[test]
    fn a_map_meets_only_its_time_row() {
        // One time step, the whole map: chunks at time offset 6.
        let w = window([(10, 11), (0, 720), (0, 1440)]);
        assert!(w.meets(&[6, 0, 0], Some(&[6, 400, 0])));
        assert!(
            w.meets(&[0, 0, 0], Some(&[6, 0, 0])),
            "an upper bound at the row's first chunk is kept (inclusive)"
        );
        assert!(
            !w.meets(&[0, 0, 0], Some(&[0, 712, 1425])),
            "before the row"
        );
        assert!(!w.meets(&[12, 0, 0], None), "after the row");
        assert!(
            w.meets(&[0, 0, 0], Some(&[12, 0, 0])),
            "a range spanning the row"
        );
    }

    #[test]
    fn a_point_series_meets_one_chunk_per_time_row() {
        // Every time step at latitude 200, longitude 700: chunk (*, 200, 690).
        let w = window([(0, 366), (200, 201), (700, 701)]);
        assert!(w.meets(&[12, 200, 600], Some(&[12, 200, 720])));
        assert!(
            !w.meets(&[12, 200, 0], Some(&[12, 200, 675])),
            "the chunks before it"
        );
        assert!(
            !w.meets(&[12, 200, 705], Some(&[12, 208, 0])),
            "the chunks after it"
        );
        assert!(
            !w.meets(&[12, 192, 0], Some(&[12, 192, 1425])),
            "the row above"
        );
        assert!(!w.meets(&[12, 208, 0], Some(&[12, 400, 0])), "later rows");
        assert!(
            w.meets(&[12, 208, 0], Some(&[18, 0, 0])),
            "on to the next time row"
        );
    }

    #[test]
    fn bounds_binding_through_equal_offsets() {
        let w = window([(0, 366), (200, 201), (700, 701)]);
        // Both keys at time 12, row 200: only longitude decides.
        assert!(w.meets(&[12, 200, 690], Some(&[12, 200, 690])));
        assert!(!w.meets(&[12, 200, 675], Some(&[12, 200, 675])));
        // A key past the last offset of every dimension holds nothing.
        assert!(!w.meets(&[366, 0, 0], None));
        // The trailing element offset of a version 1 key is ignored.
        assert!(w.meets(&[12, 200, 690, 0], Some(&[12, 200, 705, 0])));
    }

    /// `meets` agrees with checking every offset, on a 4 x 4 x 4 grid of unit chunks: every
    /// window of one or two cells per dimension against key ranges over the grid.
    #[test]
    fn agrees_with_every_offset() {
        let cells = |n: u64| {
            (0..n).flat_map(move |a| (0..n).flat_map(move |b| (0..n).map(move |c| [a, b, c])))
        };
        let mut checked = 0;
        for start in cells(4) {
            for size in cells(2).map(|s| s.map(|n| n + 1)) {
                let region = [0, 1, 2].map(|d| (start[d], (start[d] + size[d]).min(4)));
                let w = ChunkWindow::new(region, &[1, 1, 1]).expect("window");
                let inside =
                    |x: &[u64; 3]| (0..3).all(|d| region[d].0 <= x[d] && x[d] < region[d].1);
                for lower in cells(4).step_by(5) {
                    for upper in cells(5).step_by(7).map(Some).chain([None]) {
                        let any = cells(5)
                            .any(|x| lower <= x && upper.is_none_or(|u| x <= u) && inside(&x));
                        assert_eq!(
                            w.meets(&lower, upper.as_ref().map(|u| &u[..])),
                            any,
                            "{region:?} {lower:?} {upper:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10_000);
    }
}

//! Positional slot numbering for Fixed Array and Extensible Array chunk indexes.
//!
//! Both indexes store chunk records without coordinates, so [`ChunkGrid`] maps between chunk
//! coordinates and slot numbers. Slots are numbered in row-major order over the dataset's maximum
//! chunk grid, falling back to the current extent where the dataspace omits a maximum.
//!
//! An Extensible Array rotates its unlimited dimension to the front before numbering. libhdf5
//! performs the same rotation in `H5VM_swizzle_coords`. Because the unlimited dimension becomes
//! the outermost dimension, no stride multiplier depends on its extent.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::{FormatError, MaxExtent};
use hdf5_pure_format::__private::Narrow as _;

/// The dimension order a chunk index uses to number its element slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridOrder {
    /// Row-major order over the maximum chunk grid in dataset dimension order.
    ///
    /// Fixed Arrays use this order.
    RowMajor,
    /// Row-major order over the maximum chunk grid with the unlimited dimension rotated to the
    /// front.
    ///
    /// Extensible Arrays use this order. When a dataspace has no unlimited dimension, or its
    /// unlimited dimension is already first, the rotation is the identity. `H5VM_swizzle_coords`
    /// behaves the same way.
    UnlimitedFirst,
}

/// A dataset's maximum chunk grid and its slot numbering.
///
/// Built from a dataset's chunk dimensions and dataspace. Call [`slot_of`](Self::slot_of) to map
/// chunk coordinates to a slot number, [`offsets_in_extent`](Self::offsets_in_extent) to map a
/// slot number to logical element offsets, and [`slots_in_extent`](Self::slots_in_extent) to
/// visit the slots in the current extent.
#[derive(Debug, Clone)]
pub struct ChunkGrid {
    /// Chunk extent of each dimension, in dataset order.
    chunk_dims: Vec<u64>,
    /// Current dataset extent of each dimension, in dataset order.
    dims: Vec<u64>,
    /// The dimension rotated to the front, or `None` when no rotation applies.
    rotated: Option<usize>,
    /// Slot-number multiplier per dimension, in rotated order.
    down: Vec<u64>,
    /// Total slots in the maximum grid, or `None` when a dimension is unlimited.
    slots: Option<u64>,
    /// Whether a dimension multiplied into a stride has zero chunks, making slot division
    /// undefined.
    ///
    /// A zero-element dataset of shape `[4, 0]` has no chunks and never resolves a slot, so the
    /// constructor accepts this state and slot-resolution methods reject it.
    unnumberable: bool,
}

/// A chunk's slot number in the maximum grid and its element offsets in the current dataspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkGridSlot {
    /// Slot number in the maximum chunk grid.
    pub slot: u64,
    /// Element offsets of the chunk in the current dataspace.
    pub offsets: Vec<u64>,
}

/// Returns the logical byte size of one chunk in the dataset grid.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the chunk byte size overflows [`u64`].
pub fn chunk_byte_size(chunk_dims: &[u64], element_size: u64) -> Result<u64, FormatError> {
    chunk_dims.iter().try_fold(element_size, |acc, chunk_dim| {
        acc.checked_mul(*chunk_dim).ok_or_else(|| {
            FormatError::ChunkedReadError(
                "chunk logical byte size exceeds the addressable range".into(),
            )
        })
    })
}

/// Converts scaled chunk coordinates to the chunk's logical element offsets.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `scaled_offsets` does not match `chunk_dims` in
/// rank or if an element offset overflows [`u64`].
pub fn offsets_from_scaled(
    chunk_dims: &[u64],
    scaled_offsets: &[u64],
) -> Result<Vec<u64>, FormatError> {
    if scaled_offsets.len() != chunk_dims.len() {
        return Err(FormatError::ChunkedReadError(
            "chunk coordinates do not match the grid's rank".into(),
        ));
    }
    scaled_offsets
        .iter()
        .zip(chunk_dims)
        .map(|(coord, chunk_dim)| {
            coord.checked_mul(*chunk_dim).ok_or_else(|| {
                FormatError::ChunkedReadError(
                    "chunk coordinates resolve past the addressable dataspace".into(),
                )
            })
        })
        .collect()
}

impl ChunkGrid {
    /// Builds a chunk grid for a dataset with current shape `dims`, optional maximum shape
    /// `max_dims`, and `chunk_dims`, numbered in `order`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the ranks disagree, a chunk dimension is zero,
    /// an unlimited dimension is not the outermost dimension in `order`, or a multiplier or slot
    /// count overflows [`u64`].
    pub fn new(
        chunk_dims: &[u64],
        dims: &[u64],
        max_dims: Option<&[MaxExtent]>,
        order: GridOrder,
    ) -> Result<Self, FormatError> {
        let rank = chunk_dims.len();
        if dims.len() != rank {
            return Err(FormatError::ChunkedReadError(format!(
                "chunk rank {rank} does not match dataspace rank {}",
                dims.len()
            )));
        }
        if let Some(m) = max_dims
            && m.len() != rank
        {
            return Err(FormatError::ChunkedReadError(format!(
                "maximum-shape rank {} does not match dataspace rank {rank}",
                m.len()
            )));
        }

        // Each dimension's chunk count comes from its maximum extent, falling
        // back to the current one when the dataspace omits a maximum.
        let mut counts = Vec::with_capacity(rank);
        for d in 0..rank {
            let chunk = chunk_dims[d];
            if chunk == 0 {
                return Err(FormatError::ChunkedReadError(
                    "chunk dimensions must all be non-zero".into(),
                ));
            }
            let size = max_dims.map_or(Some(dims[d]), |m| m[d].size());
            counts.push(size.map(|size| size.div_ceil(chunk)));
        }

        // libhdf5 swizzles on the first unlimited dimension (`H5VM_swizzle_coords`). A second
        // unlimited dimension uses a version 2 B-tree, so it fails below as an unbounded inner
        // dimension.
        let rotated = match order {
            GridOrder::RowMajor => None,
            GridOrder::UnlimitedFirst => {
                counts.iter().position(Option::is_none).filter(|&d| d != 0)
            }
        };

        let mut unnumberable = false;
        let mut down = vec![1u64; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            let next = counts[dim_at(i + 1, rotated)].ok_or_else(|| {
                FormatError::ChunkedReadError(
                    "a chunked dataset may have only one unlimited dimension, and it must be \
                     the one the index grows along"
                        .into(),
                )
            })?;
            // A zero count makes this and every multiplier below it zero (see `unnumberable`).
            // Multiply by one so the remaining multipliers are computed, and reject slot
            // resolution at query time.
            unnumberable |= next == 0;
            down[i] = down[i + 1].checked_mul(next.max(1)).ok_or_else(|| {
                FormatError::ChunkedReadError(
                    "maximum shape describes more chunks than can be numbered".into(),
                )
            })?;
        }

        // `None` here means unbounded. A product too large to represent is
        // rejected, so that the two cannot be confused by a caller that treats
        // `None` as "an unlimited dimension, so do not declare a count".
        let mut slots = Some(1u64);
        for c in &counts {
            slots = match (slots, *c) {
                (Some(acc), Some(n)) => Some(acc.checked_mul(n).ok_or_else(|| {
                    FormatError::ChunkedReadError(
                        "maximum shape describes more chunks than can be numbered".into(),
                    )
                })?),
                _ => None,
            };
        }

        Ok(Self {
            chunk_dims: chunk_dims.to_vec(),
            dims: dims.to_vec(),
            rotated,
            down,
            slots,
            unnumberable,
        })
    }

    /// Returns the number of slots in the maximum grid, or `None` when a dimension is unlimited.
    ///
    /// This is the element count a Fixed Array declares. libhdf5 calls this value `max_nchunks`.
    pub fn slots(&self) -> Option<u64> {
        self.slots
    }

    /// Returns the element slot for the chunk at `coords` (chunk coordinates, not element
    /// offsets).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the grid cannot number slots, `coords` does
    /// not match the grid rank, or the computed slot overflows [`u64`].
    pub fn slot_of(&self, coords: &[u64]) -> Result<u64, FormatError> {
        self.check_numberable()?;
        if coords.len() != self.chunk_dims.len() {
            return Err(FormatError::ChunkedReadError(
                "chunk coordinates do not match the grid's rank".into(),
            ));
        }
        self.slot_terms(coords)
            .try_fold(0u64, |slot, (coord, down)| {
                coord
                    .checked_mul(down)
                    .and_then(|term| slot.checked_add(term))
            })
            .ok_or_else(|| {
                FormatError::ChunkedReadError(
                    "chunk coordinates exceed the numbering the maximum shape allows".into(),
                )
            })
    }

    /// Returns the logical element offsets of the chunk at `slot`, or `None` if that slot lies
    /// outside the dataset's current extent.
    ///
    /// Slots outside the current extent are dropped so an index entry past the dataspace bounds is
    /// ignored.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the grid cannot number slots or `slot`
    /// resolves past the addressable dataspace.
    pub fn offsets_in_extent(&self, slot: u64) -> Result<Option<Vec<u64>>, FormatError> {
        self.check_numberable()?;
        let offsets = self.offsets_at(slot)?;
        Ok(offsets
            .iter()
            .zip(&self.dims)
            .all(|(o, d)| o < d)
            .then_some(offsets))
    }

    /// Returns an iterator over the slots of the chunks in the current extent.
    ///
    /// Each [`ChunkGridSlot`] holds a slot number in the maximum chunk grid and the element
    /// offsets of its chunk. The iterator visits the chunks in row-major order of their chunk
    /// coordinates in dataset order, so under [`GridOrder::UnlimitedFirst`] the slot numbers it
    /// returns are not always ascending.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the number of chunks in the current extent
    /// does not fit in a `u64`, if the current extent has a chunk and a dimension the numbering
    /// multiplies across has no chunks in the maximum shape, or if the slot number of the last
    /// chunk does not fit in a `u64`. Returns [`FormatError::ValueTooLargeForPlatform`] if the
    /// number of chunks is above `usize::MAX`.
    pub fn slots_in_extent(&self) -> Result<SlotsInExtent<'_>, FormatError> {
        let counts = self.current_counts();
        let num_chunks = counts.iter().try_fold(1u64, |acc, count| {
            acc.checked_mul(*count).ok_or_else(|| {
                FormatError::ChunkedReadError(
                    "current shape describes more chunks than can be enumerated".into(),
                )
            })
        })?;
        let remaining = if num_chunks == 0 {
            0
        } else {
            let remaining = num_chunks.to_usize()?;
            // No count is zero, and every multiplier is non-negative, so the last chunk has the
            // largest slot.
            let last: Vec<u64> = counts.iter().map(|count| count - 1).collect();
            self.slot_of(&last)?;
            remaining
        };
        Ok(SlotsInExtent {
            grid: self,
            coords: vec![0; counts.len()],
            counts,
            remaining,
        })
    }

    /// Returns the logical byte size of one chunk.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the chunk byte size overflows [`u64`].
    pub fn chunk_byte_size(&self, element_size: u64) -> Result<u64, FormatError> {
        chunk_byte_size(&self.chunk_dims, element_size)
    }

    /// Rejects a grid that cannot number a slot. See
    /// [`unnumberable`](Self::unnumberable).
    fn check_numberable(&self) -> Result<(), FormatError> {
        if self.unnumberable {
            return Err(FormatError::ChunkedReadError(
                "this chunked dataset has a dimension of no chunks at all, so its chunk index \
                 numbers nothing; a slot in it cannot be resolved"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Pairs each slot-number multiplier with the coordinate in `coords` of the dimension it
    /// multiplies, in rotated order.
    ///
    /// The slot number is the sum of the products of the pairs.
    fn slot_terms<'a>(&'a self, coords: &'a [u64]) -> impl Iterator<Item = (u64, u64)> + 'a {
        // `new` builds one multiplier per dimension and rotates a dimension index, so `dim_at`
        // maps each position below the rank to a dimension below it, and both callers pass one
        // coordinate per dimension.
        self.down
            .iter()
            .enumerate()
            .map(|(i, &down)| (coords[dim_at(i, self.rotated)], down))
    }

    fn current_counts(&self) -> Vec<u64> {
        self.dims
            .iter()
            .zip(&self.chunk_dims)
            .map(|(dim, chunk_dim)| dim.div_ceil(*chunk_dim))
            .collect()
    }

    /// Returns the logical element offsets of the chunk at `slot`.
    fn offsets_at(&self, slot: u64) -> Result<Vec<u64>, FormatError> {
        let rank = self.chunk_dims.len();
        let mut offsets = vec![0u64; rank];
        let mut remaining = slot;
        for (i, d) in self.down.iter().enumerate() {
            let dim = dim_at(i, self.rotated);
            offsets[dim] = (remaining / d)
                .checked_mul(self.chunk_dims[dim])
                .ok_or_else(|| {
                    FormatError::ChunkedReadError(
                        "chunk index slot resolves past the addressable dataspace".into(),
                    )
                })?;
            remaining %= d;
        }
        Ok(offsets)
    }
}

/// An iterator over the slots of the chunks in a grid's current extent.
///
/// This `struct` is created by [`ChunkGrid::slots_in_extent`]. See its documentation for more.
#[derive(Clone, Debug)]
pub struct SlotsInExtent<'a> {
    grid: &'a ChunkGrid,
    /// The number of chunks along each dimension of the current extent, in dataset order.
    counts: Vec<u64>,
    /// The chunk coordinates of the next chunk, in dataset order.
    coords: Vec<u64>,
    /// The number of chunks the iterator has yet to return.
    remaining: usize,
}

impl Iterator for SlotsInExtent<'_> {
    type Item = ChunkGridSlot;

    fn next(&mut self) -> Option<ChunkGridSlot> {
        self.remaining = self.remaining.checked_sub(1)?;
        let Self {
            grid,
            counts,
            coords,
            ..
        } = self;
        // `slots_in_extent` numbers the last chunk, whose slot is the largest, so the sum fits.
        let slot = grid
            .slot_terms(coords)
            .map(|(coord, down)| coord * down)
            .sum();
        // A chunk in the extent starts below the dimension, so its offset fits.
        let offsets = coords
            .iter()
            .zip(&grid.chunk_dims)
            .map(|(coord, chunk_dim)| coord * chunk_dim)
            .collect();
        for (coord, count) in coords.iter_mut().zip(counts.iter()).rev() {
            *coord += 1;
            if *coord < *count {
                break;
            }
            *coord = 0;
        }
        Some(ChunkGridSlot { slot, offsets })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for SlotsInExtent<'_> {}

/// Returns the dataset dimension index at rotated position `i`.
///
/// Dimension `u` moves to the front and dimensions `0..u` each shift one place later, without
/// allocating a rotated copy. libhdf5 performs this rotation in `H5VM_swizzle_coords`.
fn dim_at(i: usize, rotated: Option<usize>) -> usize {
    match rotated {
        Some(u) if i == 0 => u,
        Some(u) if i <= u => i - 1,
        None | Some(_) => i,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn without_a_maximum_shape_slots_are_dense_row_major() {
        let g = ChunkGrid::new(&[2, 2], &[3, 3], None, GridOrder::RowMajor).unwrap();
        assert_eq!(g.slots(), Some(4));
        for (coords, slot) in [([0, 0], 0), ([0, 1], 1), ([1, 0], 2), ([1, 1], 3)] {
            assert_eq!(g.slot_of(&coords).unwrap(), slot);
        }
        assert_eq!(g.offsets_at(2).unwrap(), vec![2, 0]);
    }

    #[test]
    fn a_wider_maximum_shape_spreads_the_slots() {
        let g = ChunkGrid::new(
            &[2, 2],
            &[3, 3],
            Some(&[MaxExtent::fixed(3).unwrap(), MaxExtent::fixed(8).unwrap()]),
            GridOrder::RowMajor,
        )
        .unwrap();
        assert_eq!(g.slots(), Some(8));
        assert_eq!(g.slot_of(&[0, 0]).unwrap(), 0);
        assert_eq!(g.slot_of(&[0, 1]).unwrap(), 1);
        assert_eq!(g.slot_of(&[1, 0]).unwrap(), 4);
        assert_eq!(g.slot_of(&[1, 1]).unwrap(), 5);
        assert_eq!(g.offsets_at(4).unwrap(), vec![2, 0]);
    }

    #[test]
    fn a_wider_leading_dimension_leaves_the_numbering_alone() {
        let dense = ChunkGrid::new(&[2, 2], &[3, 3], None, GridOrder::RowMajor).unwrap();
        let grown = ChunkGrid::new(
            &[2, 2],
            &[3, 3],
            Some(&[MaxExtent::fixed(8).unwrap(), MaxExtent::fixed(3).unwrap()]),
            GridOrder::RowMajor,
        )
        .unwrap();
        for coords in [[0, 0], [0, 1], [1, 0], [1, 1]] {
            assert_eq!(
                dense.slot_of(&coords).unwrap(),
                grown.slot_of(&coords).unwrap()
            );
        }
        // The slot count grows to cover every chunk the maximum shape allows.
        assert_eq!(grown.slots(), Some(8));
    }

    #[test]
    fn an_extensible_array_rotates_its_unlimited_dimension_to_the_front() {
        let g = ChunkGrid::new(
            &[2, 2],
            &[3, 3],
            Some(&[MaxExtent::fixed(3).unwrap(), MaxExtent::unlimited()]),
            GridOrder::UnlimitedFirst,
        )
        .unwrap();
        assert_eq!(g.slots(), None);
        assert_eq!(g.slot_of(&[0, 0]).unwrap(), 0);
        assert_eq!(g.slot_of(&[1, 0]).unwrap(), 1);
        assert_eq!(g.slot_of(&[0, 1]).unwrap(), 2);
        assert_eq!(g.slot_of(&[1, 1]).unwrap(), 3);
        assert_eq!(g.offsets_at(1).unwrap(), vec![2, 0]);
        assert_eq!(g.offsets_at(2).unwrap(), vec![0, 2]);
    }

    #[test]
    fn the_rotation_shifts_the_dimensions_ahead_of_it() {
        let g = ChunkGrid::new(
            &[1, 2, 2],
            &[2, 3, 4],
            Some(&[
                MaxExtent::fixed(2).unwrap(),
                MaxExtent::fixed(3).unwrap(),
                MaxExtent::unlimited(),
            ]),
            GridOrder::UnlimitedFirst,
        )
        .unwrap();
        // Rotated grid is [unlimited, 2, 2], so the multipliers are [4, 2, 1]
        // applied to coordinates [c, a, b] of a chunk at (a, b, c).
        assert_eq!(g.slot_of(&[0, 0, 0]).unwrap(), 0);
        assert_eq!(g.slot_of(&[0, 1, 0]).unwrap(), 1);
        assert_eq!(g.slot_of(&[1, 0, 0]).unwrap(), 2);
        assert_eq!(g.slot_of(&[1, 1, 0]).unwrap(), 3);
        assert_eq!(g.slot_of(&[0, 0, 1]).unwrap(), 4);
        // A swap of dimensions 0 and 2 would put (1, 0, 0) at slot 1 and
        // (0, 0, 1) at slot 2.
        assert_eq!(g.offsets_at(2).unwrap(), vec![1, 0, 0]);
        assert_eq!(g.offsets_at(4).unwrap(), vec![0, 0, 2]);
    }

    #[test]
    fn an_unlimited_first_dimension_needs_no_rotation() {
        let g = ChunkGrid::new(
            &[2, 2],
            &[3, 3],
            Some(&[MaxExtent::unlimited(), MaxExtent::fixed(3).unwrap()]),
            GridOrder::UnlimitedFirst,
        )
        .unwrap();
        assert_eq!(g.slot_of(&[0, 0]).unwrap(), 0);
        assert_eq!(g.slot_of(&[0, 1]).unwrap(), 1);
        assert_eq!(g.slot_of(&[1, 0]).unwrap(), 2);
        assert_eq!(g.slot_of(&[1, 1]).unwrap(), 3);
    }

    #[test]
    fn every_slot_round_trips_through_both_directions() {
        for order in [GridOrder::RowMajor, GridOrder::UnlimitedFirst] {
            for max in [
                Some(vec![
                    MaxExtent::fixed(4).unwrap(),
                    MaxExtent::fixed(6).unwrap(),
                    MaxExtent::fixed(8).unwrap(),
                ]),
                Some(vec![
                    MaxExtent::fixed(2).unwrap(),
                    MaxExtent::fixed(3).unwrap(),
                    MaxExtent::fixed(4).unwrap(),
                ]),
                Some(vec![
                    MaxExtent::unlimited(),
                    MaxExtent::fixed(6).unwrap(),
                    MaxExtent::fixed(8).unwrap(),
                ]),
                Some(vec![
                    MaxExtent::fixed(2).unwrap(),
                    MaxExtent::unlimited(),
                    MaxExtent::fixed(8).unwrap(),
                ]),
                Some(vec![
                    MaxExtent::fixed(2).unwrap(),
                    MaxExtent::fixed(6).unwrap(),
                    MaxExtent::unlimited(),
                ]),
                None,
            ] {
                let Ok(g) = ChunkGrid::new(&[1, 2, 2], &[2, 3, 4], max.as_deref(), order) else {
                    // A non-leading unlimited dimension has no row-major numbering.
                    continue;
                };
                for slot in 0..24u64 {
                    let offsets = g.offsets_at(slot).unwrap();
                    let coords: Vec<u64> = offsets
                        .iter()
                        .zip([1u64, 2, 2])
                        .map(|(o, c)| o / c)
                        .collect();
                    assert_eq!(g.slot_of(&coords).unwrap(), slot, "{order:?} {max:?}");
                }
            }
        }
    }

    #[test]
    fn two_unlimited_dimensions_have_no_numbering() {
        let err = ChunkGrid::new(
            &[2, 2],
            &[3, 3],
            Some(&[MaxExtent::unlimited(), MaxExtent::unlimited()]),
            GridOrder::UnlimitedFirst,
        )
        .unwrap_err();
        assert_eq!(err, FormatError::ChunkedReadError("a chunked dataset may have only one unlimited dimension, and it must be the one the index grows along".into()));
    }

    #[rstest]
    #[case::decode_slot(EmptyGridQuery::Offsets)]
    #[case::encode_coordinates(EmptyGridQuery::Slot)]
    fn a_zero_maximum_extent_is_rejected_before_division(#[case] query: EmptyGridQuery) {
        // Both queries use a grid with an empty trailing dimension.
        let g = ChunkGrid::new(&[2, 8], &[4, 0], None, GridOrder::RowMajor).unwrap();
        let result = match query {
            EmptyGridQuery::Offsets => g.offsets_in_extent(0).map(|_| ()),
            EmptyGridQuery::Slot => g.slot_of(&[0, 0]).map(|_| ()),
        };
        assert_eq!(result.unwrap_err(), FormatError::ChunkedReadError("this chunked dataset has a dimension of no chunks at all, so its chunk index numbers nothing; a slot in it cannot be resolved".into()));

        // The leading-dimension control has no zero divisor.
        let g = ChunkGrid::new(
            &[2, 2],
            &[3, 4],
            Some(&[MaxExtent::fixed(0).unwrap(), MaxExtent::fixed(4).unwrap()]),
            GridOrder::RowMajor,
        )
        .unwrap();
        assert_eq!(g.offsets_in_extent(0).unwrap(), Some(vec![0, 0]));
    }

    enum EmptyGridQuery {
        Offsets,
        Slot,
    }

    #[test]
    fn an_unnumberable_maximum_shape_is_rejected() {
        let err = ChunkGrid::new(
            &[1, 1, 1],
            &[2, 2, 2],
            Some(&[
                MaxExtent::fixed(u64::MAX - 1).unwrap(),
                MaxExtent::fixed(u64::MAX - 1).unwrap(),
                MaxExtent::fixed(u64::MAX - 1).unwrap(),
            ]),
            GridOrder::RowMajor,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::ChunkedReadError(
                "maximum shape describes more chunks than can be numbered".into()
            )
        );
    }

    // Each multiplier fits u64, but the total slot count overflows it.
    #[test]
    fn an_unnumberable_slot_count_is_rejected_instead_of_reported_as_unlimited() {
        let err = ChunkGrid::new(
            &[1, 1],
            &[2, 2],
            Some(&[
                MaxExtent::fixed(u64::MAX - 1).unwrap(),
                MaxExtent::fixed(u64::MAX - 1).unwrap(),
            ]),
            GridOrder::RowMajor,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::ChunkedReadError(
                "maximum shape describes more chunks than can be numbered".into()
            )
        );
    }

    #[rstest]
    #[case::dense(
        &[2, 2],
        &[4, 4],
        None,
        GridOrder::RowMajor,
        vec![(0, vec![0, 0]), (1, vec![0, 2]), (2, vec![2, 0]), (3, vec![2, 2])],
    )]
    #[case::partial_edge_chunks(
        &[2, 2],
        &[3, 5],
        None,
        GridOrder::RowMajor,
        vec![
            (0, vec![0, 0]),
            (1, vec![0, 2]),
            (2, vec![0, 4]),
            (3, vec![2, 0]),
            (4, vec![2, 2]),
            (5, vec![2, 4]),
        ],
    )]
    #[case::wider_maximum_shape(
        &[2, 2],
        &[3, 3],
        Some(vec![MaxExtent::fixed(3).unwrap(), MaxExtent::fixed(8).unwrap()]),
        GridOrder::RowMajor,
        vec![(0, vec![0, 0]), (1, vec![0, 2]), (4, vec![2, 0]), (5, vec![2, 2])],
    )]
    #[case::rotated_unlimited_dimension(
        &[2, 2],
        &[3, 3],
        Some(vec![MaxExtent::fixed(3).unwrap(), MaxExtent::unlimited()]),
        GridOrder::UnlimitedFirst,
        vec![(0, vec![0, 0]), (2, vec![0, 2]), (1, vec![2, 0]), (3, vec![2, 2])],
    )]
    #[case::scalar(&[], &[], None, GridOrder::RowMajor, vec![(0, vec![])])]
    #[case::zero_elements(&[2, 8], &[4, 0], None, GridOrder::RowMajor, vec![])]
    fn the_slots_in_extent_run_row_major_over_the_current_grid(
        #[case] chunk_dims: &[u64],
        #[case] dims: &[u64],
        #[case] max_dims: Option<Vec<MaxExtent>>,
        #[case] order: GridOrder,
        #[case] expected: Vec<(u64, Vec<u64>)>,
    ) {
        let grid = ChunkGrid::new(chunk_dims, dims, max_dims.as_deref(), order).unwrap();

        let slots = grid.slots_in_extent().unwrap();

        assert_eq!(slots.len(), expected.len());
        let slots: Vec<_> = slots
            .map(|ChunkGridSlot { slot, offsets }| (slot, offsets))
            .collect();
        assert_eq!(slots, expected);
    }

    #[rstest]
    #[case::unnumberable(
        &[2, 2],
        &[3, 4],
        &[MaxExtent::fixed(3).unwrap(), MaxExtent::fixed(0).unwrap()],
        "this chunked dataset has a dimension of no chunks at all, so its chunk index numbers \
         nothing; a slot in it cannot be resolved",
    )]
    #[case::slot_past_the_numbering(
        &[1, 1],
        &[3, 1],
        &[MaxExtent::fixed(1).unwrap(), MaxExtent::fixed(u64::MAX - 1).unwrap()],
        "chunk coordinates exceed the numbering the maximum shape allows",
    )]
    #[case::chunk_count_past_u64(
        &[1, 1],
        &[u64::MAX, u64::MAX],
        &[MaxExtent::fixed(1).unwrap(), MaxExtent::fixed(1).unwrap()],
        "current shape describes more chunks than can be enumerated",
    )]
    fn the_slots_in_extent_of_a_grid_that_cannot_number_them_are_rejected(
        #[case] chunk_dims: &[u64],
        #[case] dims: &[u64],
        #[case] max_dims: &[MaxExtent],
        #[case] message: &str,
    ) {
        let grid = ChunkGrid::new(chunk_dims, dims, Some(max_dims), GridOrder::RowMajor).unwrap();

        let err = grid.slots_in_extent().unwrap_err();

        assert_eq!(err, FormatError::ChunkedReadError(message.into()));
    }
}

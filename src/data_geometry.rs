use alloc::vec;
use alloc::vec::Vec;

use crate::error::FormatError;

/// Checked chunk-grid geometry for a dataset extent and spatial chunk dimensions.
///
/// Both slices have the same rank, every chunk dimension is nonzero, and the total grid slot
/// count fits in [`u64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseGridGeometry<'a> {
    chunk_dims: &'a [u64],
    ds_dims: &'a [u64],
    total_slots: u64,
}

impl<'a> DenseGridGeometry<'a> {
    /// Parses rank-matched chunk and dataset dimensions into checked grid geometry.
    ///
    /// Returns `None` if the ranks differ, any chunk dimension is zero, or the total slot count
    /// overflows [`u64`].
    pub(crate) fn parse(chunk_dims: &'a [u64], ds_dims: &'a [u64]) -> Option<Self> {
        if chunk_dims.len() != ds_dims.len() {
            return None;
        }
        let mut total_slots = 1u64;
        for (&chunk, &extent) in chunk_dims.iter().zip(ds_dims) {
            if chunk == 0 {
                return None;
            }
            total_slots = total_slots.checked_mul(extent.div_ceil(chunk))?;
        }
        Some(Self {
            chunk_dims,
            ds_dims,
            total_slots,
        })
    }

    /// Returns `true` if the dataset and chunk dimensions are empty.
    pub(crate) fn is_scalar(&self) -> bool {
        self.chunk_dims.is_empty()
    }

    /// Returns the number of chunks along each dimension, rounding partial edge chunks up.
    pub(crate) fn dim_counts(&self) -> Vec<u64> {
        self.chunk_dims
            .iter()
            .zip(self.ds_dims)
            .map(|(&chunk, &extent)| extent.div_ceil(chunk))
            .collect()
    }

    /// Returns the total number of chunk slots in the grid.
    pub(crate) fn slot_count_u64(&self) -> u64 {
        self.total_slots
    }

    /// Returns the total number of chunk slots as a [`usize`], or `None` if it overflows.
    pub(crate) fn slot_count_usize(&self) -> Option<usize> {
        usize::try_from(self.total_slots).ok()
    }

    /// Returns the row-major grid slot index for aligned chunk `offsets` within the extent.
    ///
    /// Returns `None` if `offsets` has fewer entries than the rank, any offset is misaligned or
    /// outside the dataset extent, or the linear index overflows [`usize`].
    pub(crate) fn aligned_slot(&self, offsets: &[u64]) -> Option<usize> {
        if offsets.len() < self.chunk_dims.len() {
            return None;
        }
        let mut linear = 0u64;
        for ((&offset, &chunk), &extent) in offsets.iter().zip(self.chunk_dims).zip(self.ds_dims) {
            let grid_coord = aligned_grid_coord(offset, chunk, extent)?;
            let dim_chunks = extent.div_ceil(chunk);
            linear = linear.checked_mul(dim_chunks)?.checked_add(grid_coord)?;
        }
        usize::try_from(linear).ok()
    }

    /// Returns the row-major grid slot index and clipped element count for `offsets`.
    ///
    /// Returns `None` under the same conditions as [`Self::aligned_slot`], or if the clipped
    /// element count overflows [`u64`].
    pub(crate) fn aligned_slot_and_elements(&self, offsets: &[u64]) -> Option<(usize, u64)> {
        if offsets.len() < self.chunk_dims.len() {
            return None;
        }
        let mut linear = 0u64;
        let mut contribution = 1u64;
        for ((&offset, &chunk), &extent) in offsets.iter().zip(self.chunk_dims).zip(self.ds_dims) {
            let grid_coord = aligned_grid_coord(offset, chunk, extent)?;
            let dim_chunks = extent.div_ceil(chunk);
            linear = linear.checked_mul(dim_chunks)?.checked_add(grid_coord)?;
            contribution = contribution.checked_mul(chunk.min(extent - offset))?;
        }
        Some((usize::try_from(linear).ok()?, contribution))
    }

    /// Proves that `coords` covers every logical grid slot of a non-scalar dataset once.
    ///
    /// Returns `None` for a scalar dataset, if any coordinate has the wrong rank, is misaligned,
    /// lies outside the dataset extent, or duplicates a slot, or if an element count or slot
    /// count overflows.
    pub(crate) fn prove_dense_coverage<'b>(
        &self,
        coords: impl ExactSizeIterator<Item = &'b [u64]>,
    ) -> Option<DenseCoverage> {
        if self.is_scalar() {
            return None;
        }
        checked_product_u64(self.chunk_dims, 1).ok()?;
        let elements = checked_product_u64(self.ds_dims, 1).ok()?;
        let slots = self.slot_count_usize()?;
        if coords.len() != slots {
            return None;
        }
        let mut seen = vec![0u64; slots.div_ceil(u64::BITS as usize)];
        let mut covered = 0u64;
        for coord in coords {
            if coord.len() != self.ds_dims.len() {
                return None;
            }
            let (slot, contribution) = self.aligned_slot_and_elements(coord)?;
            let word = seen.get_mut(slot / u64::BITS as usize)?;
            let bit = 1u64 << (slot % u64::BITS as usize);
            if *word & bit != 0 {
                return None;
            }
            *word |= bit;
            covered = covered.checked_add(contribution)?;
        }
        if covered != elements {
            return None;
        }
        Some(DenseCoverage {
            chunk_dims: self.chunk_dims.to_vec(),
            ds_dims: self.ds_dims.to_vec(),
        })
    }
}

/// A proof that allocated chunks cover every logical chunk-grid slot once.
///
/// Chunk coordinates are aligned and lie within the dataset extent. Their contributions,
/// clipped at dataset edges, cover every element once. The chunk and dataset element counts
/// fit [`u64`], and the grid slot count fits [`usize`]. Callers check decoded chunk sizes
/// separately.
#[derive(Debug)]
pub(crate) struct DenseCoverage {
    chunk_dims: Vec<u64>,
    ds_dims: Vec<u64>,
}

impl DenseCoverage {
    /// Proves dense coverage of `coords` for `chunk_dims` and the dataset extent `ds_dims`.
    ///
    /// Returns `None` if the dimensions or coordinates do not establish dense coverage, or if
    /// an element count or grid size overflows.
    pub(crate) fn prove<'a>(
        coords: impl ExactSizeIterator<Item = &'a [u64]>,
        chunk_dims: &[u64],
        ds_dims: &[u64],
    ) -> Option<Self> {
        DenseGridGeometry::parse(chunk_dims, ds_dims)?.prove_dense_coverage(coords)
    }

    /// Returns `true` if both dimension slices equal those used to prove coverage.
    pub(crate) fn matches(&self, chunk_dims: &[u64], ds_dims: &[u64]) -> bool {
        self.chunk_dims == chunk_dims && self.ds_dims == ds_dims
    }
}

/// Returns the zero-based grid coordinate for an aligned `offset` within `extent`.
///
/// Returns `None` if `chunk_dim` is zero, `offset` is not a multiple of `chunk_dim`, or
/// `offset` is at least `extent`.
pub(crate) fn aligned_grid_coord(offset: u64, chunk_dim: u64, extent: u64) -> Option<u64> {
    if chunk_dim == 0 || !offset.is_multiple_of(chunk_dim) || offset >= extent {
        return None;
    }
    Some(offset / chunk_dim)
}

/// Computes row-major strides for `dimensions` starting at `unit`, calling `visit` from
/// innermost to outermost dimension, and returns the total product.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if multiplying a stride by a dimension overflows
/// [`u64`].
pub(crate) fn scan_row_major_strides_u64(
    dimensions: &[u64],
    unit: u64,
    mut visit: impl FnMut(usize, u64),
) -> Result<u64, FormatError> {
    let mut stride = unit;
    for (dimension, &extent) in dimensions.iter().enumerate().rev() {
        visit(dimension, stride);
        stride = checked_mul_u64(stride, extent)?;
    }
    Ok(stride)
}

/// Computes row-major strides for `dimensions` starting at `unit` and returns the strides paired
/// with the total product.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if multiplying a stride by a dimension overflows
/// [`u64`].
pub(crate) fn row_major_strides_u64(
    dimensions: &[u64],
    unit: u64,
) -> Result<(Vec<u64>, u64), FormatError> {
    let mut strides = vec![0; dimensions.len()];
    let total = scan_row_major_strides_u64(dimensions, unit, |dimension, stride| {
        strides[dimension] = stride;
    })?;
    Ok((strides, total))
}

/// Computes row-major element strides for `dimensions`, with innermost stride `1`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a stride overflows [`usize`].
pub(crate) fn row_major_strides_usize(dimensions: &[usize]) -> Result<Vec<usize>, FormatError> {
    let mut strides = vec![1usize; dimensions.len()];
    for i in (0..dimensions.len().saturating_sub(1)).rev() {
        strides[i] =
            strides[i + 1]
                .checked_mul(dimensions[i + 1])
                .ok_or(FormatError::OffsetOverflow {
                    offset: strides[i + 1] as u64,
                    length: dimensions[i + 1] as u64,
                })?;
    }
    Ok(strides)
}

/// Multiplies `unit` by every value in `dimensions`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the product overflows [`u64`].
pub(crate) fn checked_product_u64(dimensions: &[u64], unit: u64) -> Result<u64, FormatError> {
    dimensions
        .iter()
        .try_fold(unit, |acc, &dimension| checked_mul_u64(acc, dimension))
}

/// Multiplies `left` and `right`, mapping overflow to [`FormatError::OffsetOverflow`].
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the product overflows [`u64`].
pub(crate) fn checked_mul_u64(left: u64, right: u64) -> Result<u64, FormatError> {
    left.checked_mul(right).ok_or(FormatError::OffsetOverflow {
        offset: left,
        length: right,
    })
}

/// Adds `left` and `right`, mapping overflow to [`FormatError::OffsetOverflow`].
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the sum overflows [`u64`].
pub(crate) fn checked_add_u64(left: u64, right: u64) -> Result<u64, FormatError> {
    left.checked_add(right).ok_or(FormatError::OffsetOverflow {
        offset: left,
        length: right,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::scalar(&[], 4, &[], 4)]
    #[case::rank_one(&[5], 4, &[4], 20)]
    #[case::rank_two(&[3, 4], 2, &[8, 2], 24)]
    #[case::rank_three(&[2, 3, 4], 1, &[12, 4, 1], 24)]
    #[case::empty_leading(&[0, 4], 2, &[8, 2], 0)]
    #[case::empty_trailing(&[3, 0], 2, &[0, 2], 0)]
    fn row_major_strides_u64_computes_strides_and_total(
        #[case] dims: &[u64],
        #[case] unit: u64,
        #[case] expected_strides: &[u64],
        #[case] expected_total: u64,
    ) {
        let (strides, total) = row_major_strides_u64(dims, unit).unwrap();
        assert_eq!(strides, expected_strides);
        assert_eq!(total, expected_total);
    }

    #[test]
    fn row_major_strides_u64_rejects_overflow() {
        let err = row_major_strides_u64(&[u64::MAX, 2], 1).unwrap_err();
        assert_eq!(
            err,
            FormatError::OffsetOverflow {
                offset: 2,
                length: u64::MAX,
            }
        );
    }

    #[rstest]
    #[case::scalar(&[], &[])]
    #[case::rank_one(&[5], &[1])]
    #[case::rank_three(&[2, 3, 4], &[12, 4, 1])]
    fn row_major_strides_usize_computes_element_strides(
        #[case] dims: &[usize],
        #[case] expected: &[usize],
    ) {
        assert_eq!(row_major_strides_usize(dims).unwrap(), expected);
    }

    #[test]
    fn dense_grid_geometry_preserves_scalar_empty_and_partial_edge_distinctions() {
        let scalar = DenseGridGeometry::parse(&[], &[]).unwrap();
        assert!(scalar.is_scalar());
        assert!(scalar.dim_counts().is_empty());
        assert_eq!(scalar.slot_count_u64(), 1);
        assert_eq!(scalar.aligned_slot(&[]), Some(0));
        assert!(scalar.prove_dense_coverage([&[][..]].into_iter()).is_none());

        let empty = DenseGridGeometry::parse(&[2, 3], &[0, 5]).unwrap();
        assert!(!empty.is_scalar());
        assert_eq!(empty.dim_counts(), [0, 2]);
        assert_eq!(empty.slot_count_u64(), 0);
        assert_eq!(empty.aligned_slot(&[0, 0]), None);
        assert!(
            empty
                .prove_dense_coverage(core::iter::empty::<&[u64]>())
                .is_some()
        );

        let partial = DenseGridGeometry::parse(&[2, 3], &[3, 5]).unwrap();
        assert_eq!(partial.dim_counts(), [2, 2]);
        assert_eq!(partial.slot_count_u64(), 4);
        assert_eq!(partial.aligned_slot_and_elements(&[0, 0]), Some((0, 6)));
        assert_eq!(partial.aligned_slot_and_elements(&[0, 3]), Some((1, 4)));
        assert_eq!(partial.aligned_slot_and_elements(&[2, 0]), Some((2, 3)));
        assert_eq!(partial.aligned_slot_and_elements(&[2, 3]), Some((3, 2)));
        assert_eq!(partial.aligned_slot(&[2, 4]), None);
        assert_eq!(partial.aligned_slot(&[4, 0]), None);
    }
}

//! Checked row-major strides, dense chunk grids, and chunked read geometry.

use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::num::NonZeroUsize;

#[cfg(test)]
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::FormatError;
use hdf5_pure_filter::__private::ChunkContext;
use hdf5_pure_format::__private::{ChunkIndexLayout, ChunkedLayoutFlags, Narrow as _};
use hdf5_pure_metadata::__private::chunk_index::{
    ChunkDimensions, ChunkFiltering, ChunkInfo, ChunkedExtent,
};

use crate::filters;
use crate::read_spec::{DatasetByteLen, RawReadSpec, RawReadStorage};

/// Checked chunked layout, dimensions, element width, and chunk byte size for a read.
#[derive(Clone, Copy, Debug)]
pub struct ChunkedReadGeometry<'a> {
    flags: ChunkedLayoutFlags,
    raw_chunk_dimensions: &'a [u64],
    index: ChunkIndexLayout,
    element_width: NonZeroU32,
    extent: ChunkedExtentGeometry<'a>,
}

impl<'a> ChunkedReadGeometry<'a> {
    /// Parses chunked read geometry from `spec`, whether or not chunk storage is allocated.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `spec` does not use a chunked layout, has
    /// no chunk dimensions, or has a chunk rank different from the dataspace rank. Returns
    /// [`FormatError::ZeroSizedDatatype`] if the datatype occupies zero bytes,
    /// [`FormatError::ValueTooLargeForPlatform`] if the element size or chunk byte count
    /// exceeds [`usize::MAX`], and [`FormatError::InvalidChunkGeometry`] if the logical chunk
    /// byte size exceeds [`MAX_CHUNK_ALLOCATION_BYTES`] or overflows [`u64`].
    pub fn parse(spec: &RawReadSpec<'a>) -> Result<Self, FormatError> {
        let RawReadStorage::Chunked {
            flags,
            chunk_dimensions,
            index,
        } = spec.storage()
        else {
            return Err(FormatError::ChunkedReadError(
                "expected chunked layout".into(),
            ));
        };
        Self::from_storage(spec, flags, chunk_dimensions, index)
    }

    /// Parses chunked read geometry from `spec`, or returns `None` if chunk storage is
    /// unallocated.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::parse`].
    pub fn parse_allocated(spec: &RawReadSpec<'a>) -> Result<Option<Self>, FormatError> {
        let RawReadStorage::Chunked {
            flags,
            chunk_dimensions,
            index,
        } = spec.storage()
        else {
            return Err(FormatError::ChunkedReadError(
                "expected chunked layout".into(),
            ));
        };
        if index.address().is_none() {
            return Ok(None);
        }
        Self::from_storage(spec, flags, chunk_dimensions, index).map(Some)
    }

    fn from_storage(
        spec: &RawReadSpec<'a>,
        flags: ChunkedLayoutFlags,
        raw_chunk_dimensions: &'a [u64],
        index: ChunkIndexLayout,
    ) -> Result<Self, FormatError> {
        let element_width = spec.element_size()?;
        let element_size = element_width.narrow::<NonZeroUsize>()?;
        let extent =
            ChunkDimensions::parse(raw_chunk_dimensions)?.match_dataspace(spec.dataspace())?;
        let extent =
            ChunkedExtentGeometry::from_extent(extent, element_size, spec.dataset_byte_len())?;
        Ok(Self {
            flags,
            raw_chunk_dimensions,
            index,
            element_width,
            extent,
        })
    }

    /// Returns the layout's chunk dimensions including the trailing element-size entry.
    #[inline]
    pub const fn raw_chunk_dimensions(&self) -> &'a [u64] {
        self.raw_chunk_dimensions
    }

    /// Returns the spatial chunk dimensions without the trailing element-size entry.
    #[inline]
    pub const fn chunk_dims(&self) -> &'a [u64] {
        self.extent.chunk_dims()
    }

    /// Returns the dataset's current dimensions.
    #[inline]
    pub const fn ds_dims(&self) -> &'a [u64] {
        self.extent.ds_dims()
    }

    /// Returns the chunk index layout.
    #[inline]
    pub const fn index(&self) -> ChunkIndexLayout {
        self.index
    }

    /// Returns the stored element size in bytes.
    #[inline]
    pub const fn element_size(&self) -> NonZeroUsize {
        self.extent.element_size()
    }

    /// Returns the unfiltered byte size of one chunk.
    #[inline]
    pub const fn chunk_bytes(&self) -> usize {
        self.extent.chunk_bytes()
    }

    /// Returns the rank-matched chunk and dataset extent geometry.
    #[inline]
    pub const fn extent_geometry(&self) -> ChunkedExtentGeometry<'a> {
        self.extent
    }

    /// Builds a filter [`ChunkContext`] for this geometry and `spec`'s datatype.
    pub fn chunk_context(&self, spec: &RawReadSpec<'_>) -> ChunkContext<'a> {
        filters::chunk_context_from_stored_datatype(
            self.chunk_dims(),
            spec.datatype(),
            self.element_width,
        )
    }

    /// Returns the [`ChunkFiltering`] policy for `chunk` at this dataset extent.
    #[inline]
    pub fn filtering(&self, chunk: &ChunkInfo) -> ChunkFiltering {
        ChunkFiltering::for_chunk(self.flags, self.chunk_dims(), self.ds_dims(), chunk)
    }
}

/// Rank-matched spatial chunk and dataset dimensions paired with checked byte sizes.
#[derive(Clone, Copy, Debug)]
pub struct ChunkedExtentGeometry<'a> {
    chunk_dims: &'a [u64],
    ds_dims: &'a [u64],
    element_size: NonZeroUsize,
    chunk_bytes: usize,
    dataset_byte_len: DatasetByteLen,
}

impl<'a> ChunkedExtentGeometry<'a> {
    /// Builds checked extent geometry from a rank-matched [`ChunkedExtent`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the logical chunk byte size exceeds
    /// [`MAX_CHUNK_ALLOCATION_BYTES`] or overflows [`u64`], and
    /// [`FormatError::ValueTooLargeForPlatform`] if the chunk byte count exceeds [`usize::MAX`].
    fn from_extent(
        extent: ChunkedExtent<'a>,
        element_size: NonZeroUsize,
        dataset_byte_len: DatasetByteLen,
    ) -> Result<Self, FormatError> {
        let chunk_dims = extent.chunk_dims();
        let chunk_bytes = LogicalChunkSize::bounded(chunk_dims, element_size)?;
        Ok(Self {
            chunk_dims,
            ds_dims: extent.dataset_dims(),
            element_size,
            chunk_bytes,
            dataset_byte_len,
        })
    }

    /// Builds checked extent geometry from spatial dimensions for test fixtures.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `chunk_dims` and `ds_dims` have different ranks,
    /// [`FormatError::ValueTooLargeForPlatform`] if `element_size` or the chunk byte size cannot
    /// be narrowed, [`FormatError::DataspaceElementCountOverflow`] if the dataset element count
    /// overflows [`u64`], [`FormatError::OffsetOverflow`] if the dataset byte length overflows
    /// [`u64::MAX`], and [`FormatError::InvalidChunkGeometry`] if the chunk byte size exceeds
    /// [`MAX_CHUNK_ALLOCATION_BYTES`] or overflows [`u64`].
    #[cfg(test)]
    pub(crate) fn for_test(
        chunk_dims: &'a [u64],
        ds_dims: &'a [u64],
        element_size: NonZeroUsize,
    ) -> Result<Self, FormatError> {
        if chunk_dims.len() != ds_dims.len() {
            return Err(FormatError::Internal("scatter ranks differ".into()));
        }
        let dataspace = if ds_dims.is_empty() {
            Dataspace::scalar()
        } else {
            Dataspace::simple(ds_dims.to_vec(), None)?
        };
        let element_width: u32 = element_size.get().narrow()?;
        let dataset_byte_len = DatasetByteLen::parse(&dataspace, element_width)?;
        let chunk_bytes = LogicalChunkSize::bounded(chunk_dims, element_size)?;
        Ok(Self {
            chunk_dims,
            ds_dims,
            element_size,
            chunk_bytes,
            dataset_byte_len,
        })
    }

    /// Returns the spatial chunk dimensions.
    #[inline]
    pub const fn chunk_dims(&self) -> &'a [u64] {
        self.chunk_dims
    }

    /// Returns the dataset's current dimensions.
    #[inline]
    pub const fn ds_dims(&self) -> &'a [u64] {
        self.ds_dims
    }

    /// Returns the stored element size in bytes.
    #[inline]
    pub const fn element_size(&self) -> NonZeroUsize {
        self.element_size
    }

    /// Returns the unfiltered byte size of one chunk.
    #[inline]
    pub const fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Returns the logical dataset byte length.
    #[inline]
    pub(crate) const fn dataset_byte_len(&self) -> DatasetByteLen {
        self.dataset_byte_len
    }
}

/// The unfiltered byte size of one whole chunk, checked against `u64` overflow.
///
/// The size is the product of the spatial chunk dimensions and the element width in bytes.
/// [`Self::full`] accepts any product that fits in [`u64`], while [`Self::bounded`] also
/// enforces [`MAX_CHUNK_ALLOCATION_BYTES`] for paths that allocate a single-chunk buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogicalChunkSize(u64);

impl LogicalChunkSize {
    /// Computes the logical byte size of a chunk with `chunk_dims` elements of `element_size`
    /// bytes each.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the product overflows [`u64`].
    pub fn full(chunk_dims: &[u64], element_size: NonZeroUsize) -> Result<Self, FormatError> {
        Self::checked_product(chunk_dims, element_size)
            .map(Self)
            .ok_or(FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the addressable range",
            ))
    }

    /// Computes the logical byte size of a chunk, bounded by [`MAX_CHUNK_ALLOCATION_BYTES`].
    ///
    /// The bound applies per chunk, so a dataset with many chunks remains readable even when its
    /// total size exceeds [`MAX_CHUNK_ALLOCATION_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the size exceeds
    /// [`MAX_CHUNK_ALLOCATION_BYTES`] or its product overflows [`u64`]. Returns
    /// [`FormatError::ValueTooLargeForPlatform`] if the byte count exceeds [`usize::MAX`].
    pub fn bounded(chunk_dims: &[u64], element_size: NonZeroUsize) -> Result<usize, FormatError> {
        match Self::checked_product(chunk_dims, element_size) {
            Some(bytes) if bytes <= MAX_CHUNK_ALLOCATION_BYTES => bytes.to_usize(),
            _ => Err(FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the reader's single-chunk allocation limit",
            )),
        }
    }

    /// Computes the bounded logical byte size for the chunk geometry in `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the element size or chunk byte count
    /// exceeds [`usize::MAX`], or [`FormatError::InvalidChunkGeometry`] if the chunk size exceeds
    /// [`MAX_CHUNK_ALLOCATION_BYTES`] or overflows [`u64`].
    pub fn bounded_for_context(ctx: &ChunkContext<'_>) -> Result<usize, FormatError> {
        Self::bounded(ctx.chunk_dims, ctx.element_size.narrow()?)
    }

    /// Returns the logical chunk size in bytes.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Converts the logical chunk size to [`usize`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the size exceeds [`usize::MAX`].
    pub fn to_usize(self) -> Result<usize, FormatError> {
        self.0.to_usize()
    }

    fn checked_product(chunk_dims: &[u64], element_size: NonZeroUsize) -> Option<u64> {
        chunk_dims
            .iter()
            .try_fold(element_size.get().to_u64(), |bytes, &dimension| {
                bytes.checked_mul(dimension)
            })
    }
}

/// The maximum unfiltered byte size the reader allocates for a single decoded chunk.
pub const MAX_CHUNK_ALLOCATION_BYTES: u64 = u32::MAX as u64;

/// Checked chunk-grid geometry for a dataset extent and spatial chunk dimensions.
///
/// Both slices have the same rank, every chunk dimension is nonzero, and the total grid slot
/// count fits in [`u64`].
#[derive(Clone, Copy, Debug)]
pub struct DenseGridGeometry<'a> {
    chunk_dims: &'a [u64],
    ds_dims: &'a [u64],
    total_slots: u64,
}

impl<'a> DenseGridGeometry<'a> {
    /// Parses rank-matched chunk and dataset dimensions into checked grid geometry.
    ///
    /// Returns `None` if the ranks differ, any chunk dimension is zero, or the total slot count
    /// overflows [`u64`].
    pub fn parse(chunk_dims: &'a [u64], ds_dims: &'a [u64]) -> Option<Self> {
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
    pub fn is_scalar(&self) -> bool {
        self.chunk_dims.is_empty()
    }

    /// Returns the number of chunks along each dimension, rounding partial edge chunks up.
    pub fn dim_counts(&self) -> Vec<u64> {
        self.chunk_dims
            .iter()
            .zip(self.ds_dims)
            .map(|(&chunk, &extent)| extent.div_ceil(chunk))
            .collect()
    }

    /// Returns the total number of chunk slots in the grid.
    pub fn slot_count_u64(&self) -> u64 {
        self.total_slots
    }

    /// Returns the total number of chunk slots as a [`usize`], or `None` if it overflows.
    pub fn slot_count_usize(&self) -> Option<usize> {
        usize::try_from(self.total_slots).ok()
    }

    /// Returns the row-major grid slot index for aligned chunk `offsets` within the extent.
    ///
    /// Returns `None` if `offsets` has fewer entries than the rank, any offset is misaligned or
    /// outside the dataset extent, or the linear index overflows [`usize`].
    pub fn aligned_slot(&self, offsets: &[u64]) -> Option<usize> {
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
    pub fn aligned_slot_and_elements(&self, offsets: &[u64]) -> Option<(usize, u64)> {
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
                    offset: strides[i + 1].to_u64(),
                    length: dimensions[i + 1].to_u64(),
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
    use hdf5_pure_core::{Datatype, DatatypeByteOrder, FixedPointType, RelativeAddress};
    use hdf5_pure_format::__private::DataLayout;
    use rstest::rstest;

    use super::*;
    use crate::fill_value::FillPattern;

    fn make_i32_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )
    }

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
        assert!(
            scalar
                .prove_dense_coverage(core::iter::once(&[][..]))
                .is_none()
        );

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

    #[test]
    fn chunked_read_geometry_parses_allocated_and_unallocated_specs() {
        let dataspace = Dataspace::simple(vec![3, 5], None).unwrap();
        let datatype = make_i32_type();

        let unallocated = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 3, 4],
            index: ChunkIndexLayout::FixedArray { address: None },
        };
        let spec = RawReadSpec::parse(&unallocated, &dataspace, &datatype, None, FillPattern::ZERO)
            .unwrap();
        assert!(
            ChunkedReadGeometry::parse_allocated(&spec)
                .unwrap()
                .is_none()
        );
        let parsed = ChunkedReadGeometry::parse(&spec).unwrap();
        assert_eq!(parsed.chunk_dims(), &[2, 3]);
        assert_eq!(parsed.ds_dims(), &[3, 5]);
        assert_eq!(parsed.chunk_bytes(), 24);
        assert_eq!(parsed.extent_geometry().dataset_byte_len().get(), 60);

        let allocated = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 3, 4],
            index: ChunkIndexLayout::FixedArray {
                address: Some(RelativeAddress::new(0x1000)),
            },
        };
        let spec =
            RawReadSpec::parse(&allocated, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let parsed = ChunkedReadGeometry::parse_allocated(&spec)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.chunk_dims(), &[2, 3]);
        assert_eq!(parsed.chunk_bytes(), 24);
        assert_eq!(parsed.chunk_context(&spec).chunk_dims, &[2, 3]);

        let contiguous = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let spec = RawReadSpec::parse(&contiguous, &dataspace, &datatype, None, FillPattern::ZERO)
            .unwrap();
        assert_eq!(
            ChunkedReadGeometry::parse(&spec).err(),
            Some(FormatError::ChunkedReadError(
                "expected chunked layout".into()
            ))
        );
    }
}

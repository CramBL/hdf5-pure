//! Checked dataset region selections and their byte geometry.

use core::num::{NonZeroU64, NonZeroUsize};
use core::ops::{Bound, RangeBounds};

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::{HyperslabExt as _, MAX_HYPERSLAB_RANK, ResolvedAxis};
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::Hyperslab;
use hdf5_pure_format::__private::Narrow as _;

use crate::data_geometry;
use crate::read_spec::RawReadSpec;

/// A caller's region bounds or leading-dimension row request.
#[derive(Clone, Copy, Debug)]
pub enum RegionRequest<'a> {
    /// A leading-dimension row window clamped to the dataset's first dimension.
    ClampedRows {
        /// Zero-based starting row index.
        start: u64,
        /// Number of rows requested before clamping.
        count: u64,
    },
    /// A [`Hyperslab`] selection along every dataset dimension.
    Hyperslab(&'a Hyperslab),
    /// A strict leading-dimension row range checked against the first dimension.
    Rows {
        /// Lower row bound.
        start: Bound<u64>,
        /// Upper row bound.
        end: Bound<u64>,
    },
}

impl RegionRequest<'_> {
    /// Parses this region request against `spec`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ReadRegion::parse_hyperslab`], [`ReadRegion::parse_rows`], or
    /// [`ReadRegion::rows`].
    pub fn parse<'a>(self, spec: &'a RawReadSpec<'a>) -> Result<ReadRegion<'a>, FormatError> {
        match self {
            Self::ClampedRows { start, count } => ReadRegion::rows(spec, start, count),
            Self::Hyperslab(hyperslab) => ReadRegion::parse_hyperslab(spec, hyperslab),
            Self::Rows { start, end } => ReadRegion::parse_rows(spec, (start, end)),
        }
    }
}

/// A selection within a dataset's current dimensions.
///
/// Nonempty selections have checked byte strides and a result length at most [`isize::MAX`].
/// Coordinates remain file-width integers until a backend converts them to memory indices.
#[derive(Clone, Debug)]
pub struct ReadRegion<'a> {
    spec: &'a RawReadSpec<'a>,
    element_size: NonZeroUsize,
    selection: Selection,
}

impl<'a> ReadRegion<'a> {
    /// Parses a [`Hyperslab`] selection against the current dataspace.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::RegionRankMismatch`] if the start or count length differs from the
    /// dataset rank, [`FormatError::RegionStrideRankMismatch`] if the stride length differs from
    /// the dataset rank, and [`FormatError::DatasetRankUnsupported`] if the rank exceeds 32.
    /// Returns [`FormatError::InvalidRegionRange`] if an axis range is inverted or overflows
    /// [`u64`], [`FormatError::ZeroRegionStride`] if an axis has a zero stride,
    /// [`FormatError::RegionOutOfBounds`] if a range, unit-stride count, or start coordinate
    /// exceeds its current extent, and [`FormatError::StridedRegionOutOfBounds`] if a nonempty
    /// count-based axis with stride greater than 1 extends past its current extent or overflows
    /// [`u64`]. Returns [`FormatError::OffsetOverflow`] if a byte stride overflows, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's buffer
    /// limit. Returns errors from reading the datatype's element size.
    pub fn parse_hyperslab(
        spec: &'a RawReadSpec<'a>,
        hyperslab: &Hyperslab,
    ) -> Result<Self, FormatError> {
        let dimensions = spec.dataspace().dimensions();
        let resolved = hyperslab.resolve(dimensions)?;
        let resolved_axes = resolved.axes();
        let element_size = spec.element_size_usize()?;
        if resolved_axes.iter().any(|axis| axis.count() == 0)
            || spec.dataspace().space_type() == DataspaceType::Null
        {
            return Ok(Self {
                spec,
                element_size,
                selection: Selection::Empty,
            });
        }
        let leading_unit_stride = resolved_axes
            .first()
            .is_none_or(|axis| axis.count() <= 1 || axis.stride().get() == 1);
        let full_trailing = resolved_axes
            .iter()
            .skip(1)
            .zip(dimensions.iter().skip(1))
            .all(|(axis, &extent)| {
                axis.start() == 0
                    && axis.count() == extent
                    && (axis.count() <= 1 || axis.stride().get() == 1)
            });
        if leading_unit_stride && full_trailing {
            return Self::rows_checked(
                spec,
                element_size,
                resolved_axes.first().map_or(0, |axis| axis.start()),
                resolved_axes.first().map_or(1, |axis| axis.count()),
            );
        }
        let unit = element_size.get().to_u64();
        let mut axes = InlineAxes::from_resolved(resolved_axes)?;
        data_geometry::scan_row_major_strides_u64(dimensions, unit, |dimension, stride| {
            if let Some(axis) = axes.as_mut_slice().get_mut(dimension) {
                axis.input_stride = stride;
            }
        })?;
        let output_bytes = axes.as_slice().iter().try_fold(unit, |total, axis| {
            data_geometry::checked_mul_u64(total, axis.count)
        })?;
        let byte_len = buffer_len(output_bytes)?;
        let mut output_element_stride = 1usize;
        for axis in axes.as_mut_slice().iter_mut().rev() {
            axis.output_element_stride = output_element_stride;
            output_element_stride = output_element_stride
                .checked_mul(axis.count.to_usize()?)
                .ok_or(FormatError::OffsetOverflow {
                    offset: output_element_stride.to_u64(),
                    length: axis.count,
                })?;
        }
        Ok(Self {
            spec,
            element_size,
            selection: Selection::Elements { axes, byte_len },
        })
    }

    /// Parses unit-stride bounds against the current dataspace.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::RegionRankMismatch`] if either slice has a different length from
    /// the rank, [`FormatError::DatasetRankUnsupported`] if the rank exceeds 32, and
    /// [`FormatError::RegionOutOfBounds`] if any dimension exceeds its extent.
    /// Returns [`FormatError::OffsetOverflow`] if a byte stride overflows, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's buffer limit.
    /// Returns errors from reading the datatype's element size.
    pub fn parse(
        spec: &'a RawReadSpec<'a>,
        start: &[u64],
        count: &[u64],
    ) -> Result<Self, FormatError> {
        Self::parse_hyperslab(spec, &Hyperslab::starting_at(start).with_count(count))
    }

    /// Parses a strict leading-dimension row range against the current dataspace.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidRegionRange`] if `rows` is inverted or overflows [`u64`],
    /// and [`FormatError::RegionOutOfBounds`] if `rows` extends past the leading dimension.
    /// Returns [`FormatError::OffsetOverflow`] if byte strides overflow, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's buffer
    /// limit. Returns errors from reading the datatype's element size.
    pub fn parse_rows(
        spec: &'a RawReadSpec<'a>,
        rows: impl RangeBounds<u64>,
    ) -> Result<Self, FormatError> {
        let extent = row_extent(spec.dataspace());
        let resolved = core_private::resolve_range_against_extent(0, &rows, extent)?;
        Self::rows_checked(
            spec,
            spec.element_size_usize()?,
            resolved.start(),
            resolved.count(),
        )
    }

    /// Selects complete rows after clamping the request to the leading dimension.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if byte strides overflow, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's buffer limit.
    /// Returns errors from reading the datatype's element size.
    pub fn rows(spec: &'a RawReadSpec<'a>, start: u64, count: u64) -> Result<Self, FormatError> {
        let extent = row_extent(spec.dataspace());
        let start = start.min(extent);
        let count = count.min(extent - start);
        Self::rows_checked(spec, spec.element_size_usize()?, start, count)
    }

    fn rows_checked(
        spec: &'a RawReadSpec<'a>,
        element_size: NonZeroUsize,
        start: u64,
        count: u64,
    ) -> Result<Self, FormatError> {
        let dimensions = spec.dataspace().dimensions();
        let extent = row_extent(spec.dataspace());
        if count == 0
            || dimensions.contains(&0)
            || spec.dataspace().space_type() == DataspaceType::Null
        {
            return Ok(Self {
                spec,
                element_size,
                selection: Selection::Empty,
            });
        }
        let row_bytes = data_geometry::checked_product_u64(
            dimensions.get(1..).unwrap_or(&[]),
            element_size.get().to_u64(),
        )?;
        data_geometry::checked_mul_u64(row_bytes, extent)?;
        let byte_len = buffer_len(data_geometry::checked_mul_u64(row_bytes, count)?)?;
        Ok(Self {
            spec,
            element_size,
            selection: Selection::Rows(RowRegion {
                start,
                end: start + count,
                row_bytes: row_bytes.to_usize()?,
                byte_len,
            }),
        })
    }

    /// Returns the dataset read specification.
    pub fn spec(&self) -> &'a RawReadSpec<'a> {
        self.spec
    }

    /// Returns the stored element size in bytes.
    pub fn element_size(&self) -> NonZeroUsize {
        self.element_size
    }

    /// Returns the selected coordinates and strides in dimension order.
    pub(crate) fn axes(&self) -> impl Iterator<Item = RegionAxis> + '_ {
        let mut owned = match &self.selection {
            Selection::Elements { axes, .. } => axes.as_slice().iter(),
            Selection::Empty | Selection::Rows(_) => [].iter(),
        };
        let mut dimensions = self.spec.dataspace().dimensions().iter().enumerate();
        let mut stride = self.row_band().map_or(0, |rows| rows.row_bytes.to_u64());
        let mut element_stride = self
            .row_band()
            .map_or(0, |rows| rows.row_bytes / self.element_size);
        core::iter::from_fn(move || match &self.selection {
            Selection::Empty => None,
            Selection::Elements { .. } => owned.next().cloned(),
            Selection::Rows(rows) => {
                let (dimension, &extent) = dimensions.next()?;
                let (start, count) = if dimension == 0 {
                    (rows.start, rows.end - rows.start)
                } else {
                    stride /= extent;
                    element_stride /= usize::try_from(extent).unwrap_or(1);
                    (0, extent)
                };
                Some(RegionAxis {
                    start,
                    end: start + count,
                    count,
                    stride: NonZeroU64::MIN,
                    input_stride: stride,
                    output_element_stride: element_stride,
                })
            }
        })
    }

    /// Returns the leading-dimension row range when this selection covers complete rows.
    pub(crate) fn row_band(&self) -> Option<&RowRegion> {
        match &self.selection {
            Selection::Rows(rows) => Some(rows),
            Selection::Empty | Selection::Elements { .. } => None,
        }
    }

    /// Returns the inclusive start and exclusive end row indices when this selection covers
    /// complete rows.
    pub fn row_span(&self) -> Option<(u64, u64)> {
        self.row_band().map(|rows| (rows.start, rows.end))
    }

    /// Returns `true` if this selection contains zero elements.
    pub fn is_empty(&self) -> bool {
        matches!(self.selection, Selection::Empty)
    }

    /// Returns `true` if this selection covers every element of a nonempty dataset.
    pub fn is_whole(&self) -> bool {
        match &self.selection {
            Selection::Empty => false,
            Selection::Elements { axes, .. } => axes
                .as_slice()
                .iter()
                .zip(self.spec.dataspace().dimensions())
                .all(|(axis, &extent)| {
                    axis.start == 0
                        && axis.count == extent
                        && (axis.count <= 1 || axis.stride.get() == 1)
                }),
            Selection::Rows(rows) => {
                rows.start == 0
                    && rows.end
                        == self
                            .spec
                            .dataspace()
                            .dimensions()
                            .first()
                            .copied()
                            .unwrap_or(1)
            }
        }
    }

    /// Returns the total byte length of the selected elements.
    pub fn byte_len(&self) -> usize {
        match self.selection {
            Selection::Empty => 0,
            Selection::Rows(ref rows) => rows.byte_len,
            Selection::Elements { byte_len, .. } => byte_len,
        }
    }

    /// Returns the exclusive byte offset of the last selected element in contiguous storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the offset exceeds [`u64::MAX`].
    pub fn end_offset(&self) -> Result<u64, FormatError> {
        if self.is_empty() {
            return Ok(0);
        }
        self.axes()
            .try_fold(self.element_size.get().to_u64(), |end, axis| {
                data_geometry::checked_add_u64(
                    end,
                    data_geometry::checked_mul_u64(axis.end - 1, axis.input_stride)?,
                )
            })
    }

    /// Returns `true` if this selection intersects the axis-aligned box at `offsets` with size
    /// `dimensions`.
    ///
    /// Returns `false` if this selection is empty, `offsets` has fewer entries than the dataset
    /// rank, or `dimensions` has a different length from the dataset rank.
    pub fn overlaps(&self, offsets: &[u64], dimensions: &[u64]) -> bool {
        let rank = self.spec.dataspace().dimensions().len();
        !self.is_empty()
            && offsets.len() >= rank
            && dimensions.len() == rank
            && self
                .axes()
                .zip(offsets)
                .zip(dimensions)
                .all(|((axis, &offset), &dimension)| {
                    axis.intersect_chunk(offset, dimension).is_some()
                })
    }

    /// Visits contiguous byte runs in row-major order, with offsets relative to the payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if an offset exceeds [`u64::MAX`], or an error
    /// returned by `visit`.
    pub fn visit_runs(
        &self,
        mut visit: impl FnMut(u64, usize) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        let axes = match &self.selection {
            Selection::Empty => return Ok(()),
            Selection::Rows(rows) => {
                return visit(
                    data_geometry::checked_mul_u64(rows.start, rows.row_bytes.to_u64())?,
                    rows.byte_len,
                );
            }
            Selection::Elements { axes, .. } => axes.as_slice(),
        };
        let mut split = axes.len();
        let mut run_len = self.element_size.get().to_u64();
        while let Some(axis) = split.checked_sub(1).and_then(|i| axes.get(i)) {
            let step = data_geometry::checked_mul_u64(axis.input_stride, axis.stride.get())?;
            if step != run_len {
                break;
            }
            run_len = data_geometry::checked_mul_u64(run_len, axis.count)?;
            split -= 1;
        }
        let mut offset = axes.iter().try_fold(0u64, |offset, axis| {
            data_geometry::checked_add_u64(
                offset,
                data_geometry::checked_mul_u64(axis.start, axis.input_stride)?,
            )
        })?;
        let run_len = run_len.to_usize()?;
        let mut coordinates = [0u64; MAX_HYPERSLAB_RANK];
        let coordinates =
            coordinates
                .get_mut(..split)
                .ok_or(FormatError::DatasetRankUnsupported {
                    rank: split,
                    maximum: MAX_HYPERSLAB_RANK_U8,
                })?;
        loop {
            visit(offset, run_len)?;
            let mut advanced = false;
            for (coordinate, axis) in coordinates.iter_mut().zip(axes.iter()).rev() {
                let step = data_geometry::checked_mul_u64(axis.input_stride, axis.stride.get())?;
                *coordinate += 1;
                if *coordinate < axis.count {
                    offset = data_geometry::checked_add_u64(offset, step)?;
                    advanced = true;
                    break;
                }
                offset -= data_geometry::checked_mul_u64(*coordinate - 1, step)?;
                *coordinate = 0;
            }
            if !advanced {
                return Ok(());
            }
        }
    }
}

#[expect(
    variant_size_differences,
    clippy::large_enum_variant,
    reason = "Elements stores up to 32 axes inline to avoid heap allocation"
)]
#[derive(Clone, Debug)]
enum Selection {
    Elements { axes: InlineAxes, byte_len: usize },
    Empty,
    Rows(RowRegion),
}

#[derive(Clone, Debug)]
struct InlineAxes {
    axes: [RegionAxis; MAX_HYPERSLAB_RANK],
    len: usize,
}

impl InlineAxes {
    fn from_resolved(resolved: &[ResolvedAxis]) -> Result<Self, FormatError> {
        if resolved.len() > MAX_HYPERSLAB_RANK {
            return Err(FormatError::DatasetRankUnsupported {
                rank: resolved.len(),
                maximum: MAX_HYPERSLAB_RANK_U8,
            });
        }
        let mut axes = [RegionAxis::ZERO; MAX_HYPERSLAB_RANK];
        for (slot, axis) in axes.iter_mut().zip(resolved) {
            let count = axis.count();
            let stride = if count <= 1 {
                NonZeroU64::MIN
            } else {
                axis.stride()
            };
            let end = if count == 0 {
                axis.start()
            } else {
                axis.start() + (count - 1) * stride.get() + 1
            };
            *slot = RegionAxis {
                start: axis.start(),
                end,
                count,
                stride,
                input_stride: 0,
                output_element_stride: 0,
            };
        }
        Ok(Self {
            axes,
            len: resolved.len(),
        })
    }

    fn as_slice(&self) -> &[RegionAxis] {
        self.axes.get(..self.len).unwrap_or(&[])
    }

    fn as_mut_slice(&mut self) -> &mut [RegionAxis] {
        self.axes.get_mut(..self.len).unwrap_or(&mut [])
    }
}

/// Complete rows represented without allocating per-dimension geometry.
#[derive(Clone, Debug)]
pub(crate) struct RowRegion {
    start: u64,
    end: u64,
    row_bytes: usize,
    byte_len: usize,
}

impl RowRegion {
    /// Returns the inclusive starting row index along the leading dimension.
    pub(crate) fn start(&self) -> u64 {
        self.start
    }

    /// Returns the exclusive ending row index along the leading dimension.
    pub(crate) fn end(&self) -> u64 {
        self.end
    }

    /// Returns the byte length of one complete row.
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }
}

/// Checked coordinates, selection stride, input byte stride, and output element stride for one
/// selected dimension.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegionAxis {
    start: u64,
    end: u64,
    count: u64,
    stride: NonZeroU64,
    input_stride: u64,
    output_element_stride: usize,
}

impl RegionAxis {
    /// Returns the inclusive starting coordinate along this dimension.
    pub(crate) fn start(&self) -> u64 {
        self.start
    }

    /// Returns the exclusive upper bound of the selected coordinates along this dimension.
    pub(crate) fn end(&self) -> u64 {
        self.end
    }

    /// Returns the number of selected elements along this dimension.
    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Returns the positive element step along this dimension.
    pub(crate) fn stride(&self) -> NonZeroU64 {
        self.stride
    }

    /// Returns the element stride along this dimension in the output buffer.
    pub(crate) fn output_element_stride(&self) -> usize {
        self.output_element_stride
    }

    /// Returns the selected coordinates falling within the chunk interval `[offset, offset + edge)`.
    ///
    /// Returns `None` if the selection does not intersect that interval. Saturates
    /// `offset + edge` at [`u64::MAX`].
    pub(crate) fn intersect_chunk(&self, offset: u64, edge: u64) -> Option<AxisIntersection> {
        let chunk_end = offset.saturating_add(edge);
        if chunk_end <= self.start || offset >= self.end {
            return None;
        }
        let stride = self.stride.get();
        let first_output_index = if offset <= self.start {
            0
        } else {
            (offset - self.start).div_ceil(stride)
        };
        if first_output_index >= self.count {
            return None;
        }
        let first_coord = self.start + first_output_index * stride;
        if first_coord >= chunk_end {
            return None;
        }
        let upper = chunk_end.min(self.end);
        let count = (upper - first_coord).div_ceil(stride);
        Some(AxisIntersection {
            first_coord,
            first_output_index,
            count,
        })
    }

    const ZERO: Self = Self {
        start: 0,
        end: 0,
        count: 0,
        stride: NonZeroU64::MIN,
        input_stride: 0,
        output_element_stride: 0,
    };
}

/// Selected coordinates along one dimension that fall within a single chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AxisIntersection {
    /// Dataset coordinate of the first selected element inside the chunk.
    pub(crate) first_coord: u64,
    /// Zero-based index of that element along this dimension in the selection output.
    pub(crate) first_output_index: u64,
    /// Number of selected elements inside the chunk along this dimension.
    pub(crate) count: u64,
}

fn row_extent(dataspace: &Dataspace) -> u64 {
    match dataspace.space_type() {
        DataspaceType::Null => 0,
        DataspaceType::Scalar => 1,
        DataspaceType::Simple => dataspace.dimensions().first().copied().unwrap_or(0),
    }
}

fn buffer_len(length: u64) -> Result<usize, FormatError> {
    let size = length.to_usize()?;
    if size > isize::MAX as usize {
        return Err(FormatError::ValueTooLargeForPlatform {
            value: length,
            target: "isize",
        });
    }
    Ok(size)
}

// libhdf5 defines the same limit as `H5S_MAX_RANK` (`H5Spublic.h`, HDF5 1.14.6).
const MAX_HYPERSLAB_RANK_U8: u8 = 32;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::ops::{Bound, Range};

    use hdf5_pure_core::{
        Dataspace, Datatype, DatatypeByteOrder, FixedPointType, FormatError, Hyperslab,
    };
    use hdf5_pure_format::__private::DataLayout;
    use rstest::rstest;

    use super::ReadRegion;
    use crate::fill_value::FillPattern;
    use crate::read_spec::RawReadSpec;

    fn make_u8_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
        )
    }

    #[rstest]
    #[case::start_rank_mismatch(&[3, 4], &[1], &[1, 1], FormatError::RegionRankMismatch { rank: 2, start: 1, count: 2 })]
    #[case::count_rank_mismatch(&[3, 4], &[1, 1], &[1], FormatError::RegionRankMismatch { rank: 2, start: 2, count: 1 })]
    #[case::start_beyond_extent(&[3, 4], &[4, 1], &[0, 1], FormatError::RegionOutOfBounds { dimension: 0, start: 4, count: 0, extent: 3 })]
    #[case::count_beyond_extent(&[3, 4], &[1, 3], &[0, 2], FormatError::RegionOutOfBounds { dimension: 1, start: 3, count: 2, extent: 4 })]
    #[case::maximum_start(&[3, 4], &[1, u64::MAX], &[0, 1], FormatError::RegionOutOfBounds { dimension: 1, start: u64::MAX, count: 1, extent: 4 })]
    fn regions_reject_rank_and_bounds_errors(
        #[case] shape: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] expected: FormatError,
    ) {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let Err(error) = ReadRegion::parse(&spec, start, count) else {
            panic!("invalid region accepted")
        };
        assert_eq!(error, expected);
    }

    #[test]
    fn raw_read_spec_rejects_an_overflowing_element_count() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![u64::MAX - 1, 2], None).unwrap();
        let datatype = make_u8_type();
        let Err(error) =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO)
        else {
            panic!("overflowing element count accepted")
        };
        assert_eq!(
            error,
            FormatError::DataspaceElementCountOverflow {
                count: u64::MAX - 1,
                dimension: 2
            }
        );
    }

    #[rstest]
    #[case::partial_rows(&[3, 4], &[1, 1], &[2, 2], &[(5, 2), (9, 2)])]
    #[case::complete_rows(&[3, 4], &[1, 0], &[2, 4], &[(4, 8)])]
    #[case::three_dimensional(&[3, 4, 5], &[1, 1, 2], &[2, 2, 2], &[(27, 2), (32, 2), (47, 2), (52, 2)])]
    #[case::maximum_row_offsets(&[u64::MAX - 1, 1], &[u64::MAX - 3, 0], &[2, 1], &[(u64::MAX - 3, 2)])]
    #[case::zero_columns(&[4_294_967_424, 0], &[4_294_967_360, 0], &[1, 0], &[])]
    fn regions_visit_contiguous_runs(
        #[case] shape: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] expected: &[(u64, usize)],
    ) {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        let mut runs = Vec::new();
        region
            .visit_runs(|offset, length| {
                runs.push((offset, length));
                Ok(())
            })
            .unwrap();
        assert_eq!(runs, expected);
        assert_eq!(
            region.end_offset().unwrap(),
            expected
                .last()
                .map_or(0, |&(offset, length)| offset + length as u64)
        );
    }

    #[test]
    fn parse_hyperslab_supports_maximum_rank_and_rejects_excess_dataset_rank() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let datatype = make_u8_type();

        let max_shape = vec![2u64; super::MAX_HYPERSLAB_RANK];
        let max_space = Dataspace::simple(max_shape, None).unwrap();
        let max_spec =
            RawReadSpec::parse(&layout, &max_space, &datatype, None, FillPattern::ZERO).unwrap();
        let max_ranges: [Range<u64>; super::MAX_HYPERSLAB_RANK] =
            core::array::from_fn(|dimension| if dimension == 31 { 1..2 } else { 0..1 });
        let region = ReadRegion::parse_hyperslab(&max_spec, &Hyperslab::from(max_ranges)).unwrap();
        assert_eq!(region.byte_len(), 1);
        assert_eq!(region.end_offset().unwrap(), 2);

        let over_shape = vec![1u64; super::MAX_HYPERSLAB_RANK + 1];
        let over_space = Dataspace::simple(over_shape, None).unwrap();
        let over_spec =
            RawReadSpec::parse(&layout, &over_space, &datatype, None, FillPattern::ZERO).unwrap();
        let over_slab = Hyperslab::starting_at(&[0; super::MAX_HYPERSLAB_RANK + 1]);
        assert_eq!(
            ReadRegion::parse_hyperslab(&over_spec, &over_slab).err(),
            Some(FormatError::DatasetRankUnsupported {
                rank: super::MAX_HYPERSLAB_RANK + 1,
                maximum: 32,
            })
        );
    }

    #[test]
    fn parse_rows_enforces_strict_bounds_across_simple_scalar_and_null_dataspaces() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let datatype = make_u8_type();

        let simple = Dataspace::simple(vec![5, 3], None).unwrap();
        let simple_spec =
            RawReadSpec::parse(&layout, &simple, &datatype, None, FillPattern::ZERO).unwrap();
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, 1..4)
                .unwrap()
                .byte_len(),
            9
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, 2..)
                .unwrap()
                .byte_len(),
            9
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, ..=4)
                .unwrap()
                .byte_len(),
            15
        );
        assert!(
            ReadRegion::parse_rows(&simple_spec, 5..5)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, 0..6).err(),
            Some(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 6,
                extent: 5,
            })
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, 6..6).err(),
            Some(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 6,
                count: 0,
                extent: 5,
            })
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, ..=u64::MAX).err(),
            Some(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Unbounded,
                end: Bound::Included(u64::MAX),
            })
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, u64::MAX..=u64::MAX).err(),
            Some(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(u64::MAX),
                end: Bound::Included(u64::MAX),
            })
        );
        let inverted_start = 4u64;
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, inverted_start..2).err(),
            Some(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(4),
                end: Bound::Excluded(2),
            })
        );
        assert_eq!(
            ReadRegion::parse_rows(&simple_spec, inverted_start..=3).err(),
            Some(FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(4),
                end: Bound::Included(3),
            })
        );

        let scalar = Dataspace::scalar();
        let scalar_spec =
            RawReadSpec::parse(&layout, &scalar, &datatype, None, FillPattern::ZERO).unwrap();
        assert_eq!(
            ReadRegion::parse_rows(&scalar_spec, ..).unwrap().byte_len(),
            1
        );
        assert_eq!(
            ReadRegion::parse_rows(&scalar_spec, 0..=0)
                .unwrap()
                .byte_len(),
            1
        );
        assert!(
            ReadRegion::parse_rows(&scalar_spec, 1..1)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            ReadRegion::parse_rows(&scalar_spec, 0..2).err(),
            Some(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 2,
                extent: 1,
            })
        );

        let null = Dataspace::null();
        let null_spec =
            RawReadSpec::parse(&layout, &null, &datatype, None, FillPattern::ZERO).unwrap();
        assert!(ReadRegion::parse_rows(&null_spec, ..).unwrap().is_empty());
        assert!(ReadRegion::parse_rows(&null_spec, 0..0).unwrap().is_empty());
        assert_eq!(
            ReadRegion::parse_rows(&null_spec, 0..1).err(),
            Some(FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 1,
                extent: 0,
            })
        );
    }

    #[test]
    fn strided_regions_visit_runs_report_overlap_and_detect_whole_coverage() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let datatype = make_u8_type();

        let space_2d = Dataspace::simple(vec![6, 5], None).unwrap();
        let spec_2d =
            RawReadSpec::parse(&layout, &space_2d, &datatype, None, FillPattern::ZERO).unwrap();

        let strided_rows = Hyperslab::new([0..6, 0..5]).with_stride(&[2, 1]);
        let row_region = ReadRegion::parse_hyperslab(&spec_2d, &strided_rows).unwrap();
        assert!(row_region.row_span().is_none());
        assert!(!row_region.is_whole());
        assert_eq!(row_region.byte_len(), 15);
        assert_eq!(row_region.end_offset().unwrap(), 25);
        let mut runs = Vec::new();
        row_region
            .visit_runs(|offset, length| {
                runs.push((offset, length));
                Ok(())
            })
            .unwrap();
        assert_eq!(runs, [(0, 5), (10, 5), (20, 5)]);

        let strided_2d = Hyperslab::starting_at(&[1, 1])
            .with_count(&[2, 2])
            .with_stride(&[3, 2]);
        let sub_region = ReadRegion::parse_hyperslab(&spec_2d, &strided_2d).unwrap();
        assert!(!sub_region.is_whole());
        assert_eq!(sub_region.byte_len(), 4);
        assert_eq!(sub_region.end_offset().unwrap(), 24);
        runs.clear();
        sub_region
            .visit_runs(|offset, length| {
                runs.push((offset, length));
                Ok(())
            })
            .unwrap();
        assert_eq!(runs, [(6, 1), (8, 1), (21, 1), (23, 1)]);
        assert!(sub_region.overlaps(&[0, 0], &[2, 2]));
        assert!(!sub_region.overlaps(&[2, 0], &[2, 5]));
        assert!(sub_region.overlaps(&[4, 2], &[2, 2]));

        let single_row_space = Dataspace::simple(vec![1, 4], None).unwrap();
        let single_row_spec = RawReadSpec::parse(
            &layout,
            &single_row_space,
            &datatype,
            None,
            FillPattern::ZERO,
        )
        .unwrap();
        let single_row_huge_stride = Hyperslab::starting_at(&[0, 0])
            .with_count(&[1, 4])
            .with_stride(&[u64::MAX, 1]);
        let whole_region =
            ReadRegion::parse_hyperslab(&single_row_spec, &single_row_huge_stride).unwrap();
        assert!(whole_region.is_whole());
        assert_eq!(whole_region.row_span(), Some((0, 1)));
    }
}

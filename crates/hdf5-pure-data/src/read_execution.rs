//! Dataset read planning, chunk decoding, and output assembly without I/O.
//!
//! [`plan_whole_read`] and [`plan_region_read`] produce ready buffers for empty, compact,
//! and unallocated contiguous reads, stored-coordinate plans for contiguous reads, and chunked
//! dispatch markers for chunked storage. [`decode_chunk`] decodes one stored chunk to its full
//! logical size, and [`WholeAssembly`] and [`SelectedAssembly`] assemble decoded chunks in
//! descriptor order into dense or fill-initialized output.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::num::NonZeroUsize;

use hdf5_pure_core::{AddressRange, FormatError, RelativeAddress};
use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};
use hdf5_pure_format::__private::{ChunkedLayoutFlags, FilterPipeline, Narrow as _};
use hdf5_pure_metadata::__private::chunk_index::{ChunkFiltering, ChunkInfo};

use crate::data_geometry::{
    self, ChunkedExtentGeometry, ChunkedReadGeometry, DenseCoverage, LogicalChunkSize,
};
use crate::fill_value::FillPattern;
use crate::filters;
use crate::parsed_chunk_index::{
    ChunkSelection, ClippedAxis, CompleteSelectionCoverage, IndexedChunk, ParsedChunkIndex,
    SelectedChunk, SelectionCoverage,
};
use crate::read_region::{ReadRegion, RowRegion};
use crate::read_spec::{RawReadSpec, RawReadStorage};

/// The execution plan [`plan_whole_read`] returns for a whole-dataset read.
#[derive(Debug)]
pub enum WholeReadPlan {
    /// Nonempty chunked storage, dispatched to the chunked read path.
    Chunked,
    /// Nonempty contiguous storage at a stored-coordinate byte range.
    Contiguous {
        /// The stored-coordinate byte range of the payload.
        range: AddressRange<RelativeAddress>,
        /// The payload length in bytes.
        byte_len: usize,
    },
    /// Output bytes from an empty dataspace, compact storage, or unallocated contiguous storage.
    Ready(Vec<u8>),
}

/// Plans a whole-dataset read without performing I/O.
///
/// Returns an empty [`WholeReadPlan::Ready`] buffer for a zero-element dataspace regardless of
/// storage layout, including virtual storage. Resolves compact and unallocated contiguous layouts
/// into [`WholeReadPlan::Ready`], computes the stored byte range for allocated contiguous
/// storage, and returns [`WholeReadPlan::Chunked`] for nonempty chunked storage.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for a nonempty dataset with virtual storage,
/// [`FormatError::OffsetOverflow`] if the contiguous address range overflows [`u64`],
/// [`FormatError::AllocationFailed`] if reserving a compact output buffer fails, and errors from
/// [`RawReadSpec::byte_len`] or [`FillPattern::buffer`].
pub fn plan_whole_read(spec: &RawReadSpec<'_>) -> Result<WholeReadPlan, FormatError> {
    let expected_size = spec.byte_len()?;

    if spec.dataspace().is_empty() {
        return Ok(WholeReadPlan::Ready(Vec::new()));
    }

    Ok(match spec.storage() {
        RawReadStorage::Compact { data } => WholeReadPlan::Ready(copy_bytes(data)?),
        RawReadStorage::Contiguous { address } => WholeReadPlan::Contiguous {
            range: AddressRange::new(address, spec.byte_len_u64())?,
            byte_len: expected_size,
        },
        RawReadStorage::ContiguousUnallocated => {
            WholeReadPlan::Ready(spec.fill().buffer(expected_size)?)
        }
        RawReadStorage::Chunked { .. } => WholeReadPlan::Chunked,
        RawReadStorage::Virtual => return Err(FormatError::UnsupportedVirtualLayout),
    })
}

/// The execution plan [`plan_region_read`] returns for a region read.
#[derive(Debug)]
pub enum RegionReadPlan<'a, 'spec> {
    /// Nonempty chunked storage, dispatched to the chunked read path.
    Chunked,
    /// Nonempty contiguous storage with a stored-coordinate run plan.
    Contiguous(ContiguousRegionPlan<'a, 'spec>),
    /// Output bytes from an empty selection, compact storage, or unallocated contiguous storage.
    Ready(Vec<u8>),
}

/// Plans a region read without performing I/O.
///
/// Rejects virtual storage before checking whether `region` is empty. Returns an empty
/// [`RegionReadPlan::Ready`] buffer for an empty selection, slices compact payloads and fills
/// unallocated contiguous storage into [`RegionReadPlan::Ready`], builds a
/// [`ContiguousRegionPlan`] for allocated contiguous storage, and returns
/// [`RegionReadPlan::Chunked`] for nonempty chunked storage.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for virtual storage,
/// [`FormatError::DataSizeMismatch`] if a compact payload is shorter than the selected range,
/// [`FormatError::OffsetOverflow`] if a run or end offset overflows [`u64`],
/// [`FormatError::ValueTooLargeForPlatform`] if a compact slice bound exceeds [`usize::MAX`],
/// [`FormatError::AllocationFailed`] if reserving a compact output buffer fails, and errors from
/// [`FillPattern::buffer`].
pub fn plan_region_read<'a, 'spec>(
    region: &'a ReadRegion<'spec>,
) -> Result<RegionReadPlan<'a, 'spec>, FormatError> {
    let spec = region.spec();
    if matches!(spec.storage(), RawReadStorage::Virtual) {
        return Err(FormatError::UnsupportedVirtualLayout);
    }
    if region.is_empty() {
        return Ok(RegionReadPlan::Ready(Vec::new()));
    }
    Ok(match spec.storage() {
        RawReadStorage::Compact { data } => {
            RegionReadPlan::Ready(slice_compact_region(data, region)?)
        }
        RawReadStorage::Contiguous { address } => {
            RegionReadPlan::Contiguous(ContiguousRegionPlan::new(address, region)?)
        }
        RawReadStorage::ContiguousUnallocated => {
            RegionReadPlan::Ready(spec.fill().buffer(region.byte_len())?)
        }
        RawReadStorage::Chunked { .. } => RegionReadPlan::Chunked,
        RawReadStorage::Virtual => return Err(FormatError::UnsupportedVirtualLayout),
    })
}

/// A stored-coordinate run plan for reading a contiguous dataset region.
#[derive(Debug)]
pub struct ContiguousRegionPlan<'a, 'spec> {
    address: RelativeAddress,
    end: RelativeAddress,
    region: &'a ReadRegion<'spec>,
}

impl<'a, 'spec> ContiguousRegionPlan<'a, 'spec> {
    fn new(address: RelativeAddress, region: &'a ReadRegion<'spec>) -> Result<Self, FormatError> {
        let end = address.checked_add(region.end_offset()?)?;
        Ok(Self {
            address,
            end,
            region,
        })
    }

    /// Checks that the planned region ends within `available` stored bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the region's exclusive end address exceeds
    /// `available`.
    pub fn require_within(&self, available: u64) -> Result<(), FormatError> {
        if self.end > RelativeAddress::new(available) {
            return Err(FormatError::UnexpectedSourceEof {
                expected: self.end.get(),
                available,
            });
        }
        Ok(())
    }

    /// Returns the total byte length of the selected region.
    pub fn byte_len(&self) -> usize {
        self.region.byte_len()
    }

    /// Visits contiguous byte runs in row-major order at their stored addresses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a run address exceeds [`u64::MAX`], or an error
    /// returned by `visit`.
    pub fn visit_runs(
        &self,
        mut visit: impl FnMut(RelativeAddress, usize) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        self.region
            .visit_runs(|offset, length| visit(self.address.checked_add(offset)?, length))
    }
}

fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, FormatError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(bytes.len())
        .map_err(|source| FormatError::AllocationFailed {
            values: bytes.len(),
            source,
        })?;
    output.extend_from_slice(bytes);
    Ok(output)
}

fn slice_compact_region(data: &[u8], region: &ReadRegion<'_>) -> Result<Vec<u8>, FormatError> {
    let total = region.byte_len();
    let end_offset = region.end_offset()?;
    if end_offset > data.len().to_u64() {
        // Report the first short run before reserving the output buffer.
        region.visit_runs(|offset, length| {
            let end = offset
                .checked_add(length.to_u64())
                .ok_or(FormatError::OffsetOverflow {
                    offset,
                    length: length.to_u64(),
                })?
                .to_usize()?;
            data.get(offset.to_usize()?..end)
                .ok_or(FormatError::DataSizeMismatch {
                    expected: end,
                    actual: data.len(),
                })?;
            Ok(())
        })?;
        return Err(FormatError::DataSizeMismatch {
            expected: end_offset.to_usize()?,
            actual: data.len(),
        });
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(total)
        .map_err(|source| FormatError::AllocationFailed {
            values: total,
            source,
        })?;
    region.visit_runs(|offset, length| {
        let end = offset
            .checked_add(length.to_u64())
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: length.to_u64(),
            })?
            .to_usize()?;
        let bytes = data
            .get(offset.to_usize()?..end)
            .ok_or(FormatError::DataSizeMismatch {
                expected: end,
                actual: data.len(),
            })?;
        output.extend_from_slice(bytes);
        Ok(())
    })?;
    Ok(output)
}

/// Decodes one stored chunk to its full logical byte size.
///
/// The required length is the product of the chunk dimensions and element size, including the
/// portion of an edge chunk outside the dataset extent. Runs the complete inverse pipeline
/// before comparing the decoded length. For unfiltered chunks and datasets without a pipeline,
/// preserves the ownership of `stored`.
///
/// # Errors
///
/// Returns [`FormatError::DataSizeMismatch`] if the decoded length differs from the full chunk
/// size, [`FormatError::InvalidChunkGeometry`] if that size exceeds
/// [`crate::data_geometry::MAX_CHUNK_ALLOCATION_BYTES`] or its calculation overflows [`u64`], and
/// [`FormatError::ValueTooLargeForPlatform`] if the element size or chunk byte count exceeds
/// [`usize::MAX`]. Returns the errors of `filters::decompress_chunk_with` for active filters.
pub fn decode_chunk<'a>(
    scratch: &mut FilterScratch,
    stored: Cow<'a, [u8]>,
    pipeline: Option<&FilterPipeline>,
    ctx: ChunkContext<'_>,
    filtering: ChunkFiltering,
) -> Result<Cow<'a, [u8]>, FormatError> {
    let expected = LogicalChunkSize::bounded_for_context(&ctx)?;
    decode_chunk_with_expected_len(scratch, stored, pipeline, ctx, filtering, expected)
}

/// Decodes one stored chunk and checks that its decoded length equals `expected`.
///
/// For unfiltered chunks and datasets without a pipeline, preserves the ownership of `stored`.
///
/// # Errors
///
/// Returns [`FormatError::DataSizeMismatch`] if the decoded length differs from `expected`, and
/// returns the errors of `filters::decompress_chunk_with` for active filters.
pub fn decode_chunk_with_expected_len<'a>(
    scratch: &mut FilterScratch,
    stored: Cow<'a, [u8]>,
    pipeline: Option<&FilterPipeline>,
    ctx: ChunkContext<'_>,
    filtering: ChunkFiltering,
    expected: usize,
) -> Result<Cow<'a, [u8]>, FormatError> {
    let decoded = match (pipeline, filtering) {
        (Some(pipeline), ChunkFiltering::Filtered { filter_mask }) => Cow::Owned(
            filters::decompress_chunk_with(scratch, &stored, pipeline, ctx, filter_mask)?,
        ),
        _ => stored,
    };
    if decoded.len() != expected {
        return Err(FormatError::DataSizeMismatch {
            expected,
            actual: decoded.len(),
        });
    }
    Ok(decoded)
}

/// Decodes a rank-1 `chunk` and truncates it to the elements within `extent`.
///
/// # Errors
///
/// Returns the errors of [`live_chunk_byte_len`] and [`decode_chunk`].
pub fn decode_live_chunk_elements(
    scratch: &mut FilterScratch,
    stored: Cow<'_, [u8]>,
    flags: ChunkedLayoutFlags,
    pipeline: Option<&FilterPipeline>,
    ctx: ChunkContext<'_>,
    chunk: &ChunkInfo,
    extent: u64,
) -> Result<Vec<u8>, FormatError> {
    let live_bytes = live_chunk_byte_len(chunk, ctx, extent)?;
    let filtering = ChunkFiltering::for_chunk(flags, ctx.chunk_dims, &[extent], chunk);
    let mut logical = decode_chunk(scratch, stored, pipeline, ctx, filtering)?.into_owned();
    logical.truncate(live_bytes);
    Ok(logical)
}

/// Returns the byte length of a rank-1 `chunk`'s elements within `extent`.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if `chunk` or `ctx` is not rank 1,
/// [`FormatError::ValueTooLargeForPlatform`] if `ctx.element_size` or the live byte count exceeds
/// [`usize::MAX`], and [`FormatError::InvalidChunkGeometry`] if the live byte count exceeds
/// [`crate::data_geometry::MAX_CHUNK_ALLOCATION_BYTES`] or overflows [`u64`].
pub fn live_chunk_byte_len(
    chunk: &ChunkInfo,
    ctx: ChunkContext<'_>,
    extent: u64,
) -> Result<usize, FormatError> {
    let (&[offset], &[chunk_len]) = (chunk.offsets.as_slice(), ctx.chunk_dims) else {
        return Err(FormatError::Internal(format!(
            "a chunk's live elements are read at rank 1, not for {} chunk dimensions and {} \
             offsets",
            ctx.chunk_dims.len(),
            chunk.offsets.len()
        )));
    };
    let live = extent.saturating_sub(offset).min(chunk_len);
    LogicalChunkSize::bounded(&[live], ctx.element_size.narrow()?)
}

/// Whether a reader at a given dataset extent runs a chunk's bytes through the filter pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChunkDecoding {
    /// A reader runs the chunk's bytes through the filter pipeline under the chunk's filter mask.
    Pipeline,
    /// A reader takes the chunk's bytes as its data.
    Verbatim,
}

impl ChunkDecoding {
    /// Returns how a reader at the extent `ds_dims` decodes the chunk at `offsets`.
    ///
    /// Under [`ChunkedLayoutFlags::partial_edge_chunks_stored_unfiltered`] a chunk that extends
    /// past the extent is [`Self::Verbatim`]. Every other chunk is [`Self::Pipeline`].
    pub(crate) fn at_extent(
        flags: ChunkedLayoutFlags,
        chunk_dims: &[u64],
        ds_dims: &[u64],
        offsets: &[u64],
    ) -> Self {
        if ChunkFiltering::for_extent(flags, chunk_dims, ds_dims, offsets, 0).is_unfiltered() {
            Self::Verbatim
        } else {
            Self::Pipeline
        }
    }
}

/// The execution plan [`plan_chunked_region`] returns before accessing the chunk index.
#[derive(Debug)]
pub enum ChunkedRegionPlan<'a> {
    /// Complete output bytes for an empty region or an unallocated chunk index.
    Ready(Vec<u8>),
    /// Parsed chunked geometry for a nonempty region with an allocated chunk index.
    Chunked(ChunkedReadGeometry<'a>),
}

/// Parses chunked geometry for `spec` and resolves empty or unallocated reads of `region`.
///
/// Returns [`ChunkedRegionPlan::Ready`] with an empty buffer for an empty region without
/// consulting the fill pattern, or with a fill-initialized buffer when the chunk index is
/// unallocated. Otherwise returns [`ChunkedRegionPlan::Chunked`].
///
/// # Errors
///
/// Returns the errors of [`ChunkedReadGeometry::parse`], and the errors of
/// [`FillPattern::buffer`] if the chunk index is unallocated.
pub fn plan_chunked_region<'a>(
    spec: &RawReadSpec<'a>,
    region: &ReadRegion<'_>,
) -> Result<ChunkedRegionPlan<'a>, FormatError> {
    let geometry = ChunkedReadGeometry::parse(spec)?;
    if region.is_empty() {
        return Ok(ChunkedRegionPlan::Ready(Vec::new()));
    }
    if geometry.index().address().is_none() {
        return Ok(ChunkedRegionPlan::Ready(
            spec.fill().buffer(region.byte_len())?,
        ));
    }
    Ok(ChunkedRegionPlan::Chunked(geometry))
}

/// Output assembly for a chunk selection, completed in descriptor order.
///
/// [`Self::new`] builds placement geometry without allocating the output buffer and checks the
/// fill pattern only when complete coverage is unproven. [`Self::place_decoded`] allocates the
/// output buffer on the first chunk whose length matches the logical chunk size, and
/// [`Self::finish`] allocates a fill-initialized buffer when no chunks intersect a nonempty
/// selection. Dense storage stays at length zero until every selected contribution is initialized.
#[derive(Debug)]
pub struct SelectedAssembly<'a, 'spec> {
    selection: ChunkSelection<'a, 'spec>,
    placed: usize,
    output: AssemblyBuffer<'spec>,
    geometry: RegionCopy<'a>,
    element_size: NonZeroUsize,
    chunk_bytes: usize,
}

impl<'a, 'spec> SelectedAssembly<'a, 'spec> {
    /// Prepares placement geometry and output state for `selection` without allocating the output
    /// buffer.
    ///
    /// Checks the fill pattern only when complete coverage is unproven.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnreadableFillValue`] if complete coverage is unproven and the fill
    /// pattern is unreadable, [`FormatError::ValueTooLargeForPlatform`] if a dimension exceeds
    /// [`usize::MAX`], and [`FormatError::OffsetOverflow`] if stride or buffer-size arithmetic
    /// overflows.
    pub fn new(
        selection: ChunkSelection<'a, 'spec>,
        chunk_bytes: usize,
    ) -> Result<Self, FormatError> {
        let region = selection.region();
        let element_size = region.element_size();
        let chunk_dims = selection.chunk_dims();
        let length = region.byte_len();
        let required = selection.chunks().len();
        let output = match selection.coverage() {
            SelectionCoverage::Empty => AssemblyBuffer::empty(),
            SelectionCoverage::Complete(proof) => {
                AssemblyBuffer::dense_selection(length, proof, required)
            }
            SelectionCoverage::PotentiallyUncovered => {
                AssemblyBuffer::fill(region.spec().fill(), length, required)?
            }
        };
        let geometry = match region.row_band() {
            Some(rows)
                if selection.trailing_offsets_are_zero()
                    && chunk_dims.iter().skip(1).eq(region
                        .spec()
                        .dataspace()
                        .dimensions()
                        .iter()
                        .skip(1)) =>
            {
                RegionCopy::Band {
                    rows,
                    edge: chunk_dims.first().copied().unwrap_or(1),
                }
            }
            _ => RegionCopy::Scatter(RegionScatter::new(region, chunk_dims)?),
        };
        Ok(Self {
            selection,
            placed: 0,
            output,
            geometry,
            element_size,
            chunk_bytes,
        })
    }

    /// Writes the next selected descriptor's complete clipped contribution from `bytes`.
    ///
    /// Allocates the output buffer on the first placement after checking the length of `bytes`,
    /// and advances the completed descriptor count only after placement succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if the length of `bytes` differs from the full
    /// logical chunk size, [`FormatError::AllocationFailed`] if reserving the output buffer fails,
    /// and [`FormatError::Internal`] if every selected descriptor has been placed or a
    /// contribution exceeds its buffer. Returns [`FormatError::OffsetOverflow`] or
    /// [`FormatError::ValueTooLargeForPlatform`] if a byte offset exceeds its range.
    pub fn place_decoded(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        let Self {
            selection,
            placed,
            output,
            geometry,
            element_size,
            chunk_bytes,
        } = self;
        if bytes.len() != *chunk_bytes {
            return Err(FormatError::DataSizeMismatch {
                expected: *chunk_bytes,
                actual: bytes.len(),
            });
        }
        let SelectedChunk {
            chunk,
            intersection,
        } = selection.chunks().nth(*placed).ok_or_else(|| {
            FormatError::Internal("output assembly has no remaining chunk".into())
        })?;
        let region = selection.region();
        let mut copy = geometry.for_chunk(region, chunk.info, intersection, *element_size)?;
        output.write_contribution(|destination| copy.copy_to(destination, bytes, *element_size))?;
        *placed += 1;
        Ok(())
    }

    /// Decodes `stored` for the next selected descriptor, places its clipped contribution, and
    /// returns the decoded bytes.
    ///
    /// Advances the cursor only after decoding and placement succeed. For raw chunks and datasets
    /// without a pipeline, preserves the ownership of `stored`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if every selected descriptor has been placed, and returns
    /// the errors of [`decode_chunk_with_expected_len`] and [`Self::place_decoded`].
    pub fn decode_and_place<'b>(
        &mut self,
        scratch: &mut FilterScratch,
        stored: Cow<'b, [u8]>,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        filtering: ChunkFiltering,
    ) -> Result<Cow<'b, [u8]>, FormatError> {
        if self.next_chunk().is_none() {
            return Err(FormatError::Internal(
                "output assembly has no remaining chunk".into(),
            ));
        }
        let decoded = decode_chunk_with_expected_len(
            scratch,
            stored,
            pipeline,
            ctx,
            filtering,
            self.chunk_bytes,
        )?;
        self.place_decoded(&decoded)?;
        Ok(decoded)
    }

    /// Returns initialized output after every selected descriptor has been placed.
    ///
    /// Allocates and initializes a fill buffer when no chunks intersect a nonempty selection.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if any selected contribution remains unplaced or dense
    /// output was not allocated, and [`FormatError::AllocationFailed`] if reserving a deferred
    /// fill buffer fails.
    pub fn finish(self) -> Result<Vec<u8>, FormatError> {
        let Self {
            selection,
            placed,
            output,
            geometry: _,
            element_size: _,
            chunk_bytes: _,
        } = self;
        if placed != selection.chunks().len() {
            return Err(FormatError::Internal(
                "output assembly has chunks remaining".into(),
            ));
        }
        output.finish()
    }

    /// Borrows the chunk selection bound to this assembly.
    pub fn selection(&self) -> &ChunkSelection<'a, 'spec> {
        &self.selection
    }

    /// Returns the next unplaced chunk in the address-ordered selection, or `None` once all
    /// selected descriptors have been placed.
    pub fn next_chunk(&self) -> Option<IndexedChunk<'a>> {
        self.selection.chunk(self.placed)
    }
}

/// Placement geometry shared across the selected chunks.
#[derive(Debug)]
enum RegionCopy<'a> {
    Band { rows: &'a RowRegion, edge: u64 },
    Scatter(RegionScatter),
}

impl RegionCopy<'_> {
    fn for_chunk(
        &mut self,
        region: &ReadRegion<'_>,
        chunk: &ChunkInfo,
        intersection: &[ClippedAxis],
        element_size: NonZeroUsize,
    ) -> Result<RegionChunk<'_>, FormatError> {
        match self {
            Self::Band { rows, edge } => {
                let offset = region
                    .spec()
                    .dataspace()
                    .dimensions()
                    .first()
                    .and_then(|_| chunk.offsets.first())
                    .copied()
                    .unwrap_or(0);
                let (start, count) = intersection.first().map_or_else(
                    || (rows.start(), rows.end().min(*edge) - rows.start()),
                    |axis| (axis.first_coord(), axis.count()),
                );
                Ok(RegionChunk::Band {
                    destination: (start - rows.start()).to_usize()? * rows.row_bytes(),
                    source: (start - offset).to_usize()? * rows.row_bytes(),
                    length: count.to_usize()? * rows.row_bytes(),
                })
            }
            Self::Scatter(geometry) => {
                geometry.for_chunk(region, chunk, intersection, element_size)
            }
        }
    }
}

/// Element strides and reusable intersection buffers for multidimensional placement.
#[derive(Debug)]
struct RegionScatter {
    /// Chunk dimensions followed by their row-major element strides.
    chunk_geometry: Vec<usize>,
    output_dimensions: Vec<usize>,
    output_strides: Vec<usize>,
    /// Output offsets, intersection dimensions, effective chunk strides, and scatter coordinates,
    /// each of dataset rank.
    intersection: Vec<usize>,
}

impl RegionScatter {
    fn new(region: &ReadRegion<'_>, chunk_dimensions: &[u64]) -> Result<Self, FormatError> {
        let rank = chunk_dimensions.len();
        let mut chunk_geometry = Vec::with_capacity(multiply_offset(rank, 2)?);
        for &dimension in chunk_dimensions {
            chunk_geometry.push(dimension.to_usize()?);
        }
        let chunk_strides = data_geometry::row_major_strides_usize(&chunk_geometry)?;
        chunk_geometry.extend(chunk_strides);
        Ok(Self {
            chunk_geometry,
            output_dimensions: region
                .axes()
                .map(|axis| axis.count().to_usize())
                .collect::<Result<Vec<_>, _>>()?,
            output_strides: region
                .axes()
                .map(|axis| axis.output_element_stride())
                .collect(),
            intersection: vec![0; multiply_offset(rank, 4)?],
        })
    }

    fn for_chunk(
        &mut self,
        region: &ReadRegion<'_>,
        chunk: &ChunkInfo,
        clipped: &[ClippedAxis],
        element_size: NonZeroUsize,
    ) -> Result<RegionChunk<'_>, FormatError> {
        let Self {
            chunk_geometry,
            output_dimensions,
            output_strides,
            intersection,
        } = self;
        let rank = chunk_geometry.len() / 2;
        let (chunk_dimensions, chunk_strides) = chunk_geometry.split_at(rank);
        let (offsets, scratch) = intersection.split_at_mut(rank);
        let (dimensions, scratch) = scratch.split_at_mut(rank);
        let (effective_chunk_strides, _) = scratch.split_at_mut(rank);
        let mut advance = 0u64;
        let mut leading_unit_stride = true;
        for (dimension_index, ((((axis, &offset), _), &chunk_stride), clipped)) in region
            .axes()
            .zip(&chunk.offsets)
            .zip(chunk_dimensions)
            .zip(chunk_strides)
            .zip(clipped)
            .enumerate()
        {
            let count = clipped.count().to_usize()?;
            offsets[dimension_index] = clipped.first_output_index().to_usize()?;
            dimensions[dimension_index] = count;
            if count <= 1 {
                effective_chunk_strides[dimension_index] = chunk_stride;
            } else {
                let axis_stride = axis.stride().get();
                if dimension_index == 0 && axis_stride != 1 {
                    leading_unit_stride = false;
                }
                effective_chunk_strides[dimension_index] =
                    multiply_offset(chunk_stride, axis_stride.to_usize()?)?;
            }
            let skip = (clipped.first_coord() - offset)
                .checked_mul(chunk_stride as u64)
                .and_then(|skip| skip.checked_mul(element_size.get() as u64))
                .ok_or(FormatError::OffsetOverflow {
                    offset: clipped.first_coord() - offset,
                    length: chunk_stride as u64,
                })?;
            advance = advance
                .checked_add(skip)
                .ok_or(FormatError::OffsetOverflow {
                    offset: advance,
                    length: skip,
                })?;
        }
        let source = advance.to_usize()?;
        match (offsets.first(), dimensions.first(), output_strides.first()) {
            (Some(&offset), Some(&count), Some(&stride))
                if leading_unit_stride
                    && dimensions
                        .iter()
                        .skip(1)
                        .eq(chunk_dimensions.iter().skip(1))
                    && output_dimensions
                        .iter()
                        .skip(1)
                        .eq(chunk_dimensions.iter().skip(1)) =>
            {
                Ok(RegionChunk::Band {
                    source,
                    destination: offset * stride * element_size.get(),
                    length: count * stride * element_size.get(),
                })
            }
            _ => Ok(RegionChunk::Scatter {
                source,
                geometry: self,
            }),
        }
    }
}

/// The intersection of a decoded chunk with the output region.
enum RegionChunk<'a> {
    Band {
        destination: usize,
        source: usize,
        length: usize,
    },
    Scatter {
        source: usize,
        geometry: &'a mut RegionScatter,
    },
}

impl RegionChunk<'_> {
    fn copy_to(
        &mut self,
        mut output: ScatterDestination<'_>,
        bytes: &[u8],
        element_size: NonZeroUsize,
    ) -> Result<(), FormatError> {
        match self {
            Self::Band {
                destination,
                source,
                length,
            } => {
                let end = add_offset(*source, *length)?;
                output.copy(
                    *destination,
                    bytes.get(*source..end).ok_or_else(|| {
                        FormatError::Internal("scatter exceeds decoded chunk extent".into())
                    })?,
                )
            }
            Self::Scatter { source, geometry } => {
                let RegionScatter {
                    chunk_geometry,
                    output_dimensions,
                    output_strides,
                    intersection,
                } = geometry;
                let rank = chunk_geometry.len() / 2;
                let (offsets, scratch) = intersection.split_at_mut(rank);
                let (dimensions, scratch) = scratch.split_at_mut(rank);
                let (effective_chunk_strides, coord) = scratch.split_at_mut(rank);
                place_chunk(
                    bytes.get(*source..).unwrap_or(&[]),
                    output,
                    offsets,
                    dimensions,
                    output_dimensions,
                    output_strides,
                    effective_chunk_strides,
                    element_size,
                    coord,
                )
            }
        }
    }
}

fn materialized_dims(dims: &[u64]) -> Result<Vec<usize>, FormatError> {
    dims.iter().map(|&dim| dim.to_usize()).collect()
}

/// Assembles complete decoded chunks in the parsed index's descriptor order.
///
/// [`Self::new`] selects dense output only with the index's coverage proof for the supplied
/// geometry and defers output allocation until the first length-checked placement, or until
/// [`Self::finish`] when the index contains no descriptors. Each placement writes the descriptor's
/// complete in-extent contribution before advancing to the next descriptor. Finalization requires
/// every descriptor to be placed. An incomplete dense buffer has length zero and can be dropped
/// safely.
#[derive(Debug)]
pub struct WholeAssembly<'a> {
    index: &'a ParsedChunkIndex,
    placed: usize,
    output: AssemblyBuffer<'a>,
    geometry: WholeScatter,
    chunk_bytes: usize,
}

impl<'a> WholeAssembly<'a> {
    /// Selects dense or fill-initialized output for `index` and `geometry` without allocating the
    /// output buffer.
    ///
    /// Checks `fill` only when dense coverage is unproven.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if a dimension or the dataset byte length
    /// exceeds [`usize::MAX`], [`FormatError::OffsetOverflow`] if stride arithmetic overflows, and
    /// [`FormatError::UnreadableFillValue`] if dense coverage is unproven and `fill` is
    /// unreadable.
    pub fn new(
        index: &'a ParsedChunkIndex,
        geometry: ChunkedExtentGeometry<'_>,
        fill: FillPattern<'a>,
    ) -> Result<Self, FormatError> {
        let length = geometry.dataset_byte_len().to_usize()?;
        let scatter = WholeScatter::new(geometry)?;
        let required = index.descriptors().len();
        let output = match index.dense_coverage(geometry.chunk_dims(), geometry.ds_dims()) {
            Some(coverage) => AssemblyBuffer::dense_whole(length, coverage, required),
            None => AssemblyBuffer::fill(fill, length, required)?,
        };
        Ok(Self {
            index,
            placed: 0,
            output,
            geometry: scatter,
            chunk_bytes: geometry.chunk_bytes(),
        })
    }

    /// Writes the next descriptor's complete clipped contribution from `bytes`.
    ///
    /// Allocates the output buffer on the first placement after checking the length of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if the length of `bytes` differs from the full
    /// logical chunk size, [`FormatError::AllocationFailed`] if reserving the output buffer fails,
    /// [`FormatError::Internal`] if every descriptor has already been placed, and the errors of
    /// `WholeScatter::place`.
    pub fn place_decoded(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        let Self {
            index,
            placed,
            output,
            geometry,
            chunk_bytes,
        } = self;
        if bytes.len() != *chunk_bytes {
            return Err(FormatError::DataSizeMismatch {
                expected: *chunk_bytes,
                actual: bytes.len(),
            });
        }
        let chunk = index.descriptors().get(*placed).ok_or_else(|| {
            FormatError::Internal("output assembly has no remaining chunk".into())
        })?;
        output.write_contribution(|destination| geometry.place(destination, chunk, bytes))?;
        *placed += 1;
        Ok(())
    }

    /// Decodes `stored` for the next descriptor, places its clipped contribution, and returns the
    /// decoded bytes.
    ///
    /// Advances the cursor only after decoding and placement succeed. For raw chunks and datasets
    /// without a pipeline, preserves the ownership of `stored`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if every descriptor has been placed, and returns the
    /// errors of [`decode_chunk_with_expected_len`] and [`Self::place_decoded`].
    pub fn decode_and_place<'b>(
        &mut self,
        scratch: &mut FilterScratch,
        stored: Cow<'b, [u8]>,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        filtering: ChunkFiltering,
    ) -> Result<Cow<'b, [u8]>, FormatError> {
        if self.next_chunk().is_none() {
            return Err(FormatError::Internal(
                "output assembly has no remaining chunk".into(),
            ));
        }
        let decoded = decode_chunk_with_expected_len(
            scratch,
            stored,
            pipeline,
            ctx,
            filtering,
            self.chunk_bytes,
        )?;
        self.place_decoded(&decoded)?;
        Ok(decoded)
    }

    /// Returns the initialized output after every descriptor has been placed.
    ///
    /// Allocates and initializes a fill buffer when the index contains no descriptors for a
    /// nonempty dataset.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if any descriptor remains unplaced or dense output was
    /// not allocated, and [`FormatError::AllocationFailed`] if reserving a deferred fill buffer
    /// fails.
    pub fn finish(self) -> Result<Vec<u8>, FormatError> {
        let Self {
            index,
            placed,
            output,
            geometry: _,
            chunk_bytes: _,
        } = self;
        if placed != index.descriptors().len() {
            return Err(FormatError::Internal(
                "output assembly has chunks remaining".into(),
            ));
        }
        output.finish()
    }

    /// Returns the next unplaced chunk in descriptor order, or `None` once all descriptors have
    /// been placed.
    pub fn next_chunk(&self) -> Option<IndexedChunk<'a>> {
        self.index.chunk(self.placed)
    }
}

/// Output storage and remaining-chunk counter shared by [`WholeAssembly`] and
/// [`SelectedAssembly`].
#[derive(Debug)]
struct AssemblyBuffer<'a> {
    storage: AssemblyStorage<'a>,
    remaining: usize,
}

impl<'a> AssemblyBuffer<'a> {
    fn empty() -> Self {
        Self {
            storage: AssemblyStorage::Fill {
                bytes: Vec::new(),
                pending: None,
            },
            remaining: 0,
        }
    }

    fn dense_whole(length: usize, _coverage: &DenseCoverage, required_chunks: usize) -> Self {
        Self {
            storage: AssemblyStorage::Dense {
                bytes: Vec::new(),
                length,
            },
            remaining: required_chunks,
        }
    }

    fn dense_selection(
        length: usize,
        _coverage: CompleteSelectionCoverage,
        required_chunks: usize,
    ) -> Self {
        Self {
            storage: AssemblyStorage::Dense {
                bytes: Vec::new(),
                length,
            },
            remaining: required_chunks,
        }
    }

    fn fill(
        fill: FillPattern<'a>,
        length: usize,
        required_chunks: usize,
    ) -> Result<Self, FormatError> {
        let _ = fill.element()?;
        Ok(Self {
            storage: AssemblyStorage::Fill {
                bytes: Vec::new(),
                pending: (length != 0).then_some((fill, length)),
            },
            remaining: required_chunks,
        })
    }

    fn write_contribution(
        &mut self,
        write: impl FnOnce(ScatterDestination<'_>) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        if self.remaining == 0 {
            return Err(FormatError::Internal(
                "output assembly has no remaining chunk".into(),
            ));
        }
        let destination = match &mut self.storage {
            AssemblyStorage::Dense { bytes, length } => {
                if bytes.capacity() < *length {
                    bytes.try_reserve_exact(*length).map_err(|source| {
                        FormatError::AllocationFailed {
                            values: *length,
                            source,
                        }
                    })?;
                }
                ScatterDestination::Spare(&mut bytes.spare_capacity_mut()[..*length])
            }
            AssemblyStorage::Fill { bytes, pending } => {
                if let Some((fill, length)) = *pending {
                    *bytes = fill.buffer(length)?;
                    *pending = None;
                }
                ScatterDestination::Initialized(bytes)
            }
        };
        write(destination)?;
        self.remaining -= 1;
        Ok(())
    }

    fn finish(self) -> Result<Vec<u8>, FormatError> {
        let Self { storage, remaining } = self;
        if remaining != 0 {
            return Err(FormatError::Internal(
                "output assembly has chunks remaining".into(),
            ));
        }
        match storage {
            AssemblyStorage::Dense { mut bytes, length } => {
                if length == 0 {
                    return Ok(bytes);
                }
                if bytes.capacity() < length {
                    return Err(FormatError::Internal(
                        "dense output buffer was not allocated".into(),
                    ));
                }
                #[expect(
                    unsafe_code,
                    reason = "commits the dense output bytes initialized by the covering chunk writes"
                )]
                // SAFETY: Dense storage is constructed only with a coverage proof that the bound
                // descriptors partition all `length` bytes of the output. The first
                // `write_contribution` reserves at least `length` bytes of capacity, and each
                // `write_contribution` initializes one descriptor's complete clipped contribution
                // into `bytes.spare_capacity_mut()[..length]` and decrements `remaining` only on
                // success, so `remaining == 0` with `bytes.capacity() >= length` establishes that
                // every byte in `0..length` is initialized.
                unsafe {
                    bytes.set_len(length);
                }
                Ok(bytes)
            }
            AssemblyStorage::Fill { bytes, pending } => match pending {
                Some((fill, length)) => fill.buffer(length),
                None => Ok(bytes),
            },
        }
    }
}

#[derive(Debug)]
enum AssemblyStorage<'a> {
    Dense {
        bytes: Vec<u8>,
        length: usize,
    },
    Fill {
        bytes: Vec<u8>,
        pending: Option<(FillPattern<'a>, usize)>,
    },
}

/// Initialized or spare output bytes for the shared scatter calculations.
///
/// The caller can copy bytes into either form without reading spare storage.
enum ScatterDestination<'a> {
    Initialized(&'a mut [u8]),
    Spare(&'a mut [MaybeUninit<u8>]),
}

impl ScatterDestination<'_> {
    fn copy(&mut self, offset: usize, source: &[u8]) -> Result<(), FormatError> {
        let end = add_offset(offset, source.len())?;
        match self {
            Self::Initialized(bytes) => u8::copy_from_bytes(
                bytes
                    .get_mut(offset..end)
                    .ok_or_else(|| FormatError::Internal("scatter exceeds output extent".into()))?,
                source,
            ),
            Self::Spare(bytes) => {
                let destination = bytes
                    .get_mut(offset..end)
                    .ok_or_else(|| FormatError::Internal("scatter exceeds output extent".into()))?;
                MaybeUninit::<u8>::copy_from_bytes(destination, source);
            }
        }
        Ok(())
    }

    fn copy_rows(&mut self, source: &[u8], rows: &ScatterRows) -> Result<(), FormatError> {
        match self {
            Self::Initialized(bytes) => rows.copy_to(source, bytes),
            Self::Spare(bytes) => rows.copy_to(source, bytes),
        }
    }
}

/// Copy geometry for equally sized rows with independent source and destination byte strides.
///
/// Both strides are nonzero, and each is at least the row byte count. The complete source and
/// destination spans are checked before any row is copied.
struct ScatterRows {
    source_stride: NonZeroUsize,
    destination_stride: NonZeroUsize,
    row_bytes: usize,
    count: usize,
    destination_offset: usize,
}

impl ScatterRows {
    /// Constructs row geometry whose rows fit within both strides.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if either stride is zero or less than `row_bytes`.
    fn new(
        source_stride: usize,
        destination_stride: usize,
        row_bytes: usize,
        count: usize,
        destination_offset: usize,
    ) -> Result<Self, FormatError> {
        if row_bytes > source_stride || row_bytes > destination_stride {
            return Err(FormatError::Internal(
                "scatter row exceeds its stride".into(),
            ));
        }
        Ok(Self {
            source_stride: NonZeroUsize::new(source_stride)
                .ok_or_else(|| FormatError::Internal("scatter source stride is zero".into()))?,
            destination_stride: NonZeroUsize::new(destination_stride).ok_or_else(|| {
                FormatError::Internal("scatter destination stride is zero".into())
            })?,
            row_bytes,
            count,
            destination_offset,
        })
    }

    /// Copies each row after checking the complete source and destination spans.
    ///
    /// Returns without writing if the row count or byte count is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if span arithmetic overflows, and
    /// [`FormatError::Internal`] if a span exceeds its buffer.
    fn copy_to<Byte: ScatterByte>(
        &self,
        source: &[u8],
        destination: &mut [Byte],
    ) -> Result<(), FormatError> {
        let &Self {
            source_stride,
            destination_stride,
            row_bytes,
            count,
            destination_offset,
        } = self;
        if count == 0 || row_bytes == 0 {
            return Ok(());
        }
        let source_end = add_offset(multiply_offset(count - 1, source_stride.get())?, row_bytes)?;
        let destination_end = add_offset(
            destination_offset,
            add_offset(
                multiply_offset(count - 1, destination_stride.get())?,
                row_bytes,
            )?,
        )?;
        let source = source
            .get(..source_end)
            .ok_or_else(|| FormatError::Internal("scatter exceeds decoded chunk extent".into()))?;
        let destination = destination
            .get_mut(destination_offset..destination_end)
            .ok_or_else(|| FormatError::Internal("scatter exceeds output extent".into()))?;
        for (source, destination) in source
            .chunks(source_stride.get())
            .zip(destination.chunks_mut(destination_stride.get()))
        {
            let source = source
                .get(..row_bytes)
                .ok_or_else(|| FormatError::Internal("scatter source row is short".into()))?;
            let destination = destination
                .get_mut(..row_bytes)
                .ok_or_else(|| FormatError::Internal("scatter destination row is short".into()))?;
            Byte::copy_from_bytes(destination, source);
        }
        Ok(())
    }
}

/// A byte destination that can be initialized from a byte slice.
///
/// Implemented for [`u8`] and [`MaybeUninit<u8>`] so both output states use the same row geometry.
trait ScatterByte: Sized {
    /// Copies `source` into every element of an equal-length `destination`.
    ///
    /// # Panics
    ///
    /// Panics if the slice lengths differ.
    fn copy_from_bytes(destination: &mut [Self], source: &[u8]);
}

impl ScatterByte for u8 {
    #[inline]
    fn copy_from_bytes(destination: &mut [Self], source: &[u8]) {
        destination.copy_from_slice(source);
    }
}

impl ScatterByte for MaybeUninit<u8> {
    #[inline]
    fn copy_from_bytes(destination: &mut [Self], source: &[u8]) {
        assert_eq!(destination.len(), source.len());
        for (destination, &source) in destination.iter_mut().zip(source) {
            destination.write(source);
        }
    }
}

/// Host-sized row-major geometry and reusable coordinates for whole-dataset placement.
#[derive(Debug)]
struct WholeScatter {
    chunk_dims: Vec<usize>,
    ds_dims: Vec<usize>,
    ds_strides: Vec<usize>,
    chunk_strides: Vec<usize>,
    offsets: Vec<usize>,
    coord: Vec<usize>,
    element_size: NonZeroUsize,
}

impl WholeScatter {
    fn new(geometry: ChunkedExtentGeometry<'_>) -> Result<Self, FormatError> {
        let chunk_dims = materialized_dims(geometry.chunk_dims())?;
        let ds_dims = materialized_dims(geometry.ds_dims())?;
        Ok(Self {
            ds_strides: data_geometry::row_major_strides_usize(&ds_dims)?,
            chunk_strides: data_geometry::row_major_strides_usize(&chunk_dims)?,
            offsets: Vec::with_capacity(chunk_dims.len()),
            coord: vec![0; chunk_dims.len()],
            chunk_dims,
            ds_dims,
            element_size: geometry.element_size(),
        })
    }

    fn place(
        &mut self,
        output: ScatterDestination<'_>,
        chunk: &ChunkInfo,
        bytes: &[u8],
    ) -> Result<(), FormatError> {
        let Self {
            chunk_dims,
            ds_dims,
            ds_strides,
            chunk_strides,
            offsets,
            coord,
            element_size,
        } = self;
        offsets.clear();
        for &offset in chunk.offsets.iter().take(chunk_dims.len()) {
            offsets.push(offset.to_usize()?);
        }
        place_chunk(
            bytes,
            output,
            offsets,
            chunk_dims,
            ds_dims,
            ds_strides,
            chunk_strides,
            *element_size,
            coord,
        )
    }
}

/// Writes every in-extent element of a chunk through shared row-major placement geometry.
///
/// Copies contiguous trailing dimensions together, uses a fixed-stride loop for one outer
/// dimension, and reuses `coord` for higher ranks. Reads complete source runs and initializes
/// complete destination runs, including when the destination is spare capacity.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if the ranks differ or a copy exceeds the source or
/// destination extent, and [`FormatError::OffsetOverflow`] if placement arithmetic overflows.
fn place_chunk(
    chunk_data: &[u8],
    mut output: ScatterDestination<'_>,
    chunk_offsets: &[usize],
    chunk_dims: &[usize],
    ds_dims: &[usize],
    ds_strides: &[usize],
    chunk_strides: &[usize],
    elem_size: NonZeroUsize,
    coord: &mut [usize],
) -> Result<(), FormatError> {
    let rank = ds_dims.len();
    if [
        chunk_offsets.len(),
        chunk_dims.len(),
        ds_strides.len(),
        chunk_strides.len(),
        coord.len(),
    ]
    .iter()
    .any(|&length| length != rank)
    {
        return Err(FormatError::Internal("scatter ranks differ".into()));
    }
    if rank == 0 {
        return copy_scatter_run(chunk_data, &mut output, 0, 0, elem_size.get());
    }
    if chunk_dims.contains(&0) {
        return Ok(());
    }
    if chunk_offsets
        .iter()
        .zip(ds_dims)
        .any(|(&offset, &extent)| offset >= extent)
    {
        return Ok(());
    }
    let count = |axis: usize| chunk_dims[axis].min(ds_dims[axis] - chunk_offsets[axis]);
    let innermost_contiguous =
        count(rank - 1) <= 1 || (chunk_strides[rank - 1] == 1 && ds_strides[rank - 1] == 1);
    let (mut inner, mut contiguous) = if innermost_contiguous {
        (rank - 1, count(rank - 1))
    } else {
        (rank, 1)
    };
    if innermost_contiguous {
        while inner > 0
            && chunk_offsets[inner] == 0
            && count(inner) == chunk_dims[inner]
            && count(inner) == ds_dims[inner]
            && chunk_strides[inner - 1] == contiguous
            && ds_strides[inner - 1] == contiguous
        {
            inner -= 1;
            contiguous = multiply_offset(contiguous, count(inner))?;
        }
    }
    let length = multiply_offset(contiguous, elem_size.get())?;
    let base = chunk_offsets
        .iter()
        .zip(ds_strides)
        .try_fold(0, |base, (&offset, &stride)| {
            add_offset(base, multiply_offset(offset, stride)?)
        })?;
    if inner == 0 {
        return copy_scatter_run(
            chunk_data,
            &mut output,
            0,
            multiply_offset(base, elem_size.get())?,
            length,
        );
    }
    if inner == 1 {
        return output.copy_rows(
            chunk_data,
            &ScatterRows::new(
                multiply_offset(chunk_strides[0], elem_size.get())?,
                multiply_offset(ds_strides[0], elem_size.get())?,
                length,
                count(0),
                multiply_offset(base, elem_size.get())?,
            )?,
        );
    }
    let outer = inner - 1;
    let source_row_stride = multiply_offset(chunk_strides[outer], elem_size.get())?;
    let destination_row_stride = multiply_offset(ds_strides[outer], elem_size.get())?;
    let row_count = count(outer);
    coord.fill(0);
    loop {
        let (source, destination) = coord[..outer]
            .iter()
            .zip(&chunk_strides[..outer])
            .zip(&ds_strides[..outer])
            .try_fold(
                (0, base),
                |(source, destination),
                 ((&position, &chunk_stride), &ds_stride)|
                 -> Result<_, FormatError> {
                    Ok((
                        add_offset(source, multiply_offset(position, chunk_stride)?)?,
                        add_offset(destination, multiply_offset(position, ds_stride)?)?,
                    ))
                },
            )?;
        let source_offset = multiply_offset(source, elem_size.get())?;
        let row_source = chunk_data
            .get(source_offset..)
            .ok_or_else(|| FormatError::Internal("scatter exceeds decoded chunk extent".into()))?;
        output.copy_rows(
            row_source,
            &ScatterRows::new(
                source_row_stride,
                destination_row_stride,
                length,
                row_count,
                multiply_offset(destination, elem_size.get())?,
            )?,
        )?;
        let mut axis = outer;
        loop {
            if axis == 0 {
                return Ok(());
            }
            axis -= 1;
            coord[axis] += 1;
            if coord[axis] < count(axis) {
                break;
            }
            coord[axis] = 0;
        }
    }
}

#[inline(always)]
fn copy_scatter_run(
    source: &[u8],
    destination: &mut ScatterDestination<'_>,
    source_offset: usize,
    destination_offset: usize,
    length: usize,
) -> Result<(), FormatError> {
    let end = add_offset(source_offset, length)?;
    destination.copy(
        destination_offset,
        source
            .get(source_offset..end)
            .ok_or_else(|| FormatError::Internal("scatter exceeds decoded chunk extent".into()))?,
    )
}

fn add_offset(offset: usize, length: usize) -> Result<usize, FormatError> {
    match offset.checked_add(length) {
        Some(value) => Ok(value),
        None => Err(FormatError::OffsetOverflow {
            offset: offset as u64,
            length: length as u64,
        }),
    }
}

fn multiply_offset(offset: usize, length: usize) -> Result<usize, FormatError> {
    match offset.checked_mul(length) {
        Some(value) => Ok(value),
        None => Err(FormatError::OffsetOverflow {
            offset: offset as u64,
            length: length as u64,
        }),
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use hdf5_pure_core::Dataspace;
    use hdf5_pure_core::{
        Datatype, DatatypeByteOrder, FillTime, FilterId, FixedPointType, Hyperslab,
    };
    use hdf5_pure_filter::__private::FILTER_SHUFFLE;
    use hdf5_pure_format::__private::{
        ChunkIndexLayout, DONT_FILTER_PARTIAL_BOUND_CHUNKS, DataLayout, FilterDescription,
    };
    use hdf5_pure_metadata::__private::chunk_grid::{ChunkGrid, GridOrder};
    use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
    use rstest::rstest;

    use super::*;
    use crate::parsed_chunk_index::ParsedChunkIndex;

    const FILTER_PIPELINE_VERSION: u8 = 2;

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn make_u8_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
        )
    }

    fn make_i32_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )
    }

    fn basic_chunk_context<'a>(chunk_dims: &'a [u64], element_size: u32) -> ChunkContext<'a> {
        ChunkContext {
            chunk_dims,
            element_size: NonZeroU32::new(element_size).unwrap(),
            element_type: None,
            scale_offset_type: None,
        }
    }

    fn compress_chunk(
        data: &[u8],
        pipeline: &FilterPipeline,
        ctx: ChunkContext<'_>,
    ) -> Result<Vec<u8>, FormatError> {
        filters::compress_chunk_with(&mut FilterScratch::new(), data, pipeline, ctx)
    }

    fn shuffle_pipeline() -> FilterPipeline {
        FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: FILTER_SHUFFLE,
                name: None,
                flags: 0,
                client_data: vec![4],
            }],
        )
        .unwrap()
    }

    fn unknown_filter_pipeline() -> FilterPipeline {
        FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: 999,
                name: None,
                flags: 0,
                client_data: vec![],
            }],
        )
        .unwrap()
    }

    fn assembly_index(chunk_dims: &[u64], ds_dims: &[u64]) -> ParsedChunkIndex {
        let grid = ChunkGrid::new(chunk_dims, ds_dims, None, GridOrder::RowMajor).unwrap();
        let chunks = grid
            .slots_in_extent()
            .unwrap()
            .enumerate()
            .map(|(slot, chunk)| ChunkInfo {
                offsets: chunk.offsets,
                chunk_size: StoredChunkSize::v4(chunk_dims.iter().product::<u64>() * 4),
                filter_mask: 0,
                address: RelativeAddress::new(0x1000 - u64::try_from(slot).unwrap() * 32),
            })
            .collect();
        ParsedChunkIndex::new(chunks, chunk_dims, ds_dims).unwrap()
    }

    fn assembly_payload(chunk: &ChunkInfo, chunk_dims: &[u64], ds_dims: &[u64]) -> Vec<u8> {
        (0..chunk_dims.iter().product::<u64>())
            .flat_map(|mut flat| {
                let mut linear = 0;
                let mut stride = 1;
                for ((&dimension, &extent), &offset) in
                    chunk_dims.iter().zip(ds_dims).zip(&chunk.offsets).rev()
                {
                    linear += (offset + flat % dimension) * stride;
                    flat /= dimension;
                    stride *= extent;
                }
                i32::try_from(linear).unwrap().to_le_bytes()
            })
            .collect()
    }

    #[rstest]
    #[case::band(&[2, 5], &[3, 5], &[1, 0], &[2, 5])]
    #[case::scatter(&[2, 3], &[3, 5], &[1, 1], &[2, 3])]
    #[case::overhang(&[2, 7], &[3, 5], &[1, 1], &[2, 4])]
    #[case::volume(&[2, 3, 2], &[3, 5, 3], &[1, 1, 1], &[2, 4, 2])]
    #[case::four_dimensions(&[2, 2, 2, 2], &[3, 3, 3, 3], &[1, 0, 1, 0], &[2, 3, 2, 3])]
    fn dense_assembly_selected_writes_every_clipped_element(
        #[case] chunk_dims: &[u64],
        #[case] ds_dims: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
    ) {
        let index = assembly_index(chunk_dims, ds_dims);
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        let selection = index.select(&region).unwrap();
        let chunk_bytes = LogicalChunkSize::bounded(chunk_dims, nz(4)).unwrap();
        let mut assembly = SelectedAssembly::new(selection, chunk_bytes).unwrap();
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.len(), 0);
        assert_eq!(*length, region.byte_len());
        let selection = index.select(&region).unwrap();
        for selected in selection.chunks() {
            assembly
                .place_decoded(&assembly_payload(selected.chunk.info, chunk_dims, ds_dims))
                .unwrap();
        }
        let whole: Vec<_> = (0..i32::try_from(ds_dims.iter().product::<u64>()).unwrap())
            .flat_map(i32::to_le_bytes)
            .collect();
        let mut expected = Vec::new();
        region
            .visit_runs(|offset, length| {
                let offset = usize::try_from(offset).unwrap();
                expected.extend_from_slice(&whole[offset..offset + length]);
                Ok(())
            })
            .unwrap();
        assert_eq!(assembly.finish().unwrap(), expected);
    }

    #[rstest]
    #[case::unplaced(0, None)]
    #[case::partly_placed(1, None)]
    #[case::short(1, Some(4))]
    #[case::oversized(1, Some(12))]
    fn dense_assembly_selected_rejects_incomplete_contributions(
        #[case] completed: usize,
        #[case] malformed: Option<usize>,
    ) {
        let index = assembly_index(&[2], &[4]);
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, 1, 2).unwrap();
        let mut assembly = SelectedAssembly::new(index.select(&region).unwrap(), 8).unwrap();
        for _ in 0..completed {
            assembly.place_decoded(&[1; 8]).unwrap();
        }
        if let Some(length) = malformed {
            assert_eq!(
                assembly.place_decoded(&vec![2; length]).unwrap_err(),
                FormatError::DataSizeMismatch {
                    expected: 8,
                    actual: length
                }
            );
        }
        assert_eq!(
            assembly.finish().unwrap_err(),
            FormatError::Internal("output assembly has chunks remaining".into())
        );
    }

    #[rstest]
    #[case::duplicate(&[0, 0], &[21, 22], &[21, 22, 0, 0])]
    #[case::misaligned(&[1], &[11, 12], &[0, 11, 12, 0])]
    fn selected_assembly_keeps_conservative_fill_for_unusual_descriptors(
        #[case] offsets: &[u64],
        #[case] expected_selected: &[i32],
        #[case] expected_whole: &[i32],
    ) {
        let chunks = offsets
            .iter()
            .enumerate()
            .map(|(i, &offset)| ChunkInfo {
                offsets: vec![offset],
                chunk_size: StoredChunkSize::v4(8),
                filter_mask: 0,
                address: RelativeAddress::new(0x1000 + i as u64 * 16),
            })
            .collect();
        let index = ParsedChunkIndex::new(chunks, &[2], &[4]).unwrap();
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, offsets[0], 2).unwrap();
        let Err(error) = SelectedAssembly::new(index.select(&region).unwrap(), 8) else {
            panic!("expected unreadable fill");
        };
        assert_eq!(error, FormatError::UnreadableFillValue);
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::rows(&spec, offsets[0], 2).unwrap();
        let mut selected = SelectedAssembly::new(index.select(&region).unwrap(), 8).unwrap();
        let geometry = ChunkedExtentGeometry::for_test(&[2], &[4], nz(4)).unwrap();
        let mut whole = WholeAssembly::new(&index, geometry, FillPattern::ZERO).unwrap();
        for (i, _) in index.descriptors().iter().enumerate() {
            let step = i32::try_from(i).unwrap() * 10;
            let payload: Vec<_> = [11 + step, 12 + step]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect();
            selected.place_decoded(&payload).unwrap();
            whole.place_decoded(&payload).unwrap();
        }
        assert_eq!(
            whole.finish().unwrap(),
            expected_whole
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            selected.finish().unwrap(),
            expected_selected
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::rank_two(&[2, 3], &[3, 3], &[0, 1], &[0, 11, 12, 0, 14, 15, 0, 0, 0])]
    #[case::rank_three(
        &[2, 2, 3], &[3, 2, 3], &[0, 0, 1],
        &[0, 11, 12, 0, 14, 15, 0, 17, 18, 0, 20, 21, 0, 0, 0, 0, 0, 0]
    )]
    #[case::rank_three_middle(
        &[2, 2, 3], &[3, 2, 3], &[0, 1, 0],
        &[0, 0, 0, 11, 12, 13, 0, 0, 0, 17, 18, 19, 0, 0, 0, 0, 0, 0]
    )]
    fn chunk_scatter_clips_nonzero_trailing_offsets(
        #[case] chunk_dims: &[u64],
        #[case] ds_dims: &[u64],
        #[case] offsets: &[u64],
        #[case] expected: &[i32],
    ) {
        let elements = chunk_dims.iter().product::<u64>();
        let payload: Vec<_> = (11..11 + i32::try_from(elements).unwrap())
            .flat_map(i32::to_le_bytes)
            .collect();
        let index = ParsedChunkIndex::new(
            vec![ChunkInfo {
                offsets: offsets.to_vec(),
                chunk_size: StoredChunkSize::v4(elements * 4),
                filter_mask: 0,
                address: RelativeAddress::new(0x1000),
            }],
            chunk_dims,
            ds_dims,
        )
        .unwrap();
        let geometry = ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(4)).unwrap();
        let mut whole = WholeAssembly::new(&index, geometry, FillPattern::ZERO).unwrap();
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::rows(&spec, 0, ds_dims[0]).unwrap();
        let mut selected =
            SelectedAssembly::new(index.select(&region).unwrap(), geometry.chunk_bytes()).unwrap();
        whole.place_decoded(&payload).unwrap();
        selected.place_decoded(&payload).unwrap();
        let expected: Vec<_> = expected
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(whole.finish().unwrap(), expected);
        assert_eq!(selected.finish().unwrap(), expected);
    }

    #[rstest]
    #[case::rank_one(&[3], &[5])]
    #[case::rank_two_rows(&[2, 3], &[3, 5])]
    #[case::rank_two_band(&[2, 5], &[3, 5])]
    #[case::rank_two_inner_overhang(&[2, 7], &[3, 5])]
    #[case::rank_three(&[2, 3, 2], &[3, 5, 3])]
    #[case::rank_three_band(&[2, 5, 3], &[3, 5, 3])]
    #[case::rank_three_trailing_band(&[2, 3, 3], &[3, 5, 3])]
    #[case::rank_four(&[2, 2, 2, 2], &[3, 3, 3, 3])]
    fn dense_assembly_writes_every_clipped_element(
        #[case] chunk_dims: &[u64],
        #[case] ds_dims: &[u64],
    ) {
        let index = assembly_index(chunk_dims, ds_dims);
        let geometry = ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(4)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.len(), 0);
        assert_eq!(
            *length,
            usize::try_from(ds_dims.iter().product::<u64>() * 4).unwrap()
        );
        for chunk in index.descriptors() {
            assembly
                .place_decoded(&assembly_payload(chunk, chunk_dims, ds_dims))
                .unwrap();
        }
        let expected: Vec<_> = (0..i32::try_from(ds_dims.iter().product::<u64>()).unwrap())
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(assembly.finish().unwrap(), expected);
    }

    #[rstest]
    fn dense_assembly_rejects_incomplete_traversal(#[values(0, 1)] completed: usize) {
        let index = assembly_index(&[2], &[4]);
        let geometry = ChunkedExtentGeometry::for_test(&[2], &[4], nz(4)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        for chunk in index.descriptors().iter().take(completed) {
            assembly
                .place_decoded(&assembly_payload(chunk, &[2], &[4]))
                .unwrap();
        }
        assert_eq!(
            assembly.finish().unwrap_err(),
            FormatError::Internal("output assembly has chunks remaining".into())
        );
    }

    #[rstest]
    #[case::rank_one(&[2], &[4])]
    #[case::rank_two_rows(&[2, 3], &[3, 5])]
    #[case::rank_two_band(&[2, 5], &[3, 5])]
    #[case::rank_three(&[2, 3, 2], &[3, 5, 3])]
    fn dense_assembly_rejects_wrong_payload_lengths(
        #[case] chunk_dims: &[u64],
        #[case] ds_dims: &[u64],
        #[values(false, true)] oversized: bool,
    ) {
        let index = assembly_index(chunk_dims, ds_dims);
        let geometry = ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(4)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let expected = usize::try_from(chunk_dims.iter().product::<u64>()).unwrap() * 4;
        assembly.place_decoded(&vec![1; expected]).unwrap();
        let length = if oversized {
            expected + 4
        } else {
            expected - 4
        };
        assert_eq!(
            assembly.place_decoded(&vec![2; length]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected,
                actual: length
            }
        );
        assert_eq!(
            assembly.finish().unwrap_err(),
            FormatError::Internal("output assembly has chunks remaining".into())
        );
    }

    #[test]
    fn dense_assembly_abandons_failed_placement() {
        let mut bytes = Vec::<u8>::with_capacity(7);
        let mut output = ScatterDestination::Spare(bytes.spare_capacity_mut());
        copy_scatter_run(&[1; 8], &mut output, 0, 0, 4).unwrap();
        assert_eq!(
            copy_scatter_run(&[1; 8], &mut output, 4, 4, 4).unwrap_err(),
            FormatError::Internal("scatter exceeds output extent".into())
        );
        assert_eq!(bytes.len(), 0);
    }

    #[rstest]
    #[case::short_source(6, 9, FormatError::Internal("scatter exceeds decoded chunk extent".into()))]
    #[case::short_destination(7, 8, FormatError::Internal("scatter exceeds output extent".into()))]
    fn dense_assembly_rows_reject_short_spans_before_writing(
        #[case] source_len: usize,
        #[case] destination_len: usize,
        #[case] expected: FormatError,
        #[values(false, true)] spare: bool,
    ) {
        let rows = ScatterRows::new(4, 5, 3, 2, 1).unwrap();
        let source = vec![1; source_len];
        if spare {
            let mut destination = Vec::<u8>::with_capacity(destination_len);
            let mut output =
                ScatterDestination::Spare(&mut destination.spare_capacity_mut()[..destination_len]);
            assert_eq!(output.copy_rows(&source, &rows).unwrap_err(), expected);
            assert_eq!(destination.len(), 0);
        } else {
            let mut destination = vec![7; destination_len];
            let mut output = ScatterDestination::Initialized(&mut destination);
            assert_eq!(output.copy_rows(&source, &rows).unwrap_err(), expected);
            assert_eq!(destination, vec![7; destination_len]);
        }
    }

    #[rstest]
    #[case::filtered(true)]
    #[case::raw_borrowed(false)]
    fn dense_assembly_whole_decode_and_place_steps_cursor_and_returns_decoded(
        #[case] filtered: bool,
    ) {
        let chunk_dims = &[2, 3];
        let ds_dims = &[3, 5];
        let index = assembly_index(chunk_dims, ds_dims);
        let geometry = ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(4)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let pipeline = filtered.then(shuffle_pipeline);
        let ctx = basic_chunk_context(chunk_dims, 4);
        let mut scratch = FilterScratch::new();
        let total = index.descriptors().len();
        assert_eq!(assembly.output.remaining, total);

        for (step, expected_chunk) in index.chunks().enumerate() {
            let next = assembly.next_chunk().unwrap();
            assert_eq!(next.info.address, expected_chunk.info.address);
            assert_eq!(next.coord, expected_chunk.coord);
            assert_eq!(assembly.output.remaining, total - step);

            let logical = assembly_payload(next.info, chunk_dims, ds_dims);
            let (stored, filtering) = if let Some(pipeline) = pipeline.as_ref() {
                (
                    Cow::Owned(compress_chunk(&logical, pipeline, ctx).unwrap()),
                    ChunkFiltering::Filtered { filter_mask: 0 },
                )
            } else {
                (
                    Cow::Borrowed(logical.as_slice()),
                    ChunkFiltering::Unfiltered,
                )
            };
            let decoded = assembly
                .decode_and_place(&mut scratch, stored, pipeline.as_ref(), ctx, filtering)
                .unwrap();
            assert_eq!(decoded.as_ref(), logical.as_slice());
            if !filtered {
                assert!(matches!(decoded, Cow::Borrowed(_)));
            }
            assert_eq!(assembly.output.remaining, total - step - 1);
        }

        assert!(assembly.next_chunk().is_none());
        assert_eq!(assembly.output.remaining, 0);
        let expected: Vec<_> = (0..15i32).flat_map(i32::to_le_bytes).collect();
        assert_eq!(assembly.finish().unwrap(), expected);
    }

    #[test]
    fn dense_assembly_selected_decode_and_place_steps_cursor_and_returns_decoded() {
        let chunk_dims = &[2, 3];
        let ds_dims = &[3, 5];
        let index = assembly_index(chunk_dims, ds_dims);
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::parse(&spec, &[1, 1], &[2, 3]).unwrap();
        let selection = index.select(&region).unwrap();
        let chunk_bytes = LogicalChunkSize::bounded(chunk_dims, nz(4)).unwrap();
        let expected_addrs: Vec<_> = selection
            .chunks()
            .map(|selected| selected.chunk.info.address)
            .collect();
        let mut assembly = SelectedAssembly::new(selection, chunk_bytes).unwrap();
        let pipeline = shuffle_pipeline();
        let ctx = basic_chunk_context(chunk_dims, 4);
        let mut scratch = FilterScratch::new();
        let total = expected_addrs.len();

        for (step, expected_addr) in expected_addrs.into_iter().enumerate() {
            let next = assembly.next_chunk().unwrap();
            assert_eq!(next.info.address, expected_addr);
            assert_eq!(assembly.output.remaining, total - step);

            let logical = assembly_payload(next.info, chunk_dims, ds_dims);
            let compressed = compress_chunk(&logical, &pipeline, ctx).unwrap();
            let decoded = assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Owned(compressed),
                    Some(&pipeline),
                    ctx,
                    ChunkFiltering::Filtered { filter_mask: 0 },
                )
                .unwrap();
            assert_eq!(decoded.as_ref(), logical.as_slice());
            assert_eq!(assembly.output.remaining, total - step - 1);
        }

        assert!(assembly.next_chunk().is_none());
        assert_eq!(assembly.output.remaining, 0);
        let whole: Vec<_> = (0..15i32).flat_map(i32::to_le_bytes).collect();
        let mut expected = Vec::new();
        region
            .visit_runs(|offset, length| {
                let offset = usize::try_from(offset).unwrap();
                expected.extend_from_slice(&whole[offset..offset + length]);
                Ok(())
            })
            .unwrap();
        assert_eq!(assembly.finish().unwrap(), expected);
    }

    #[rstest]
    #[case::filter_failure(true)]
    #[case::size_mismatch(false)]
    fn dense_assembly_whole_decode_failure_leaves_cursor_and_dense_unfinalized(
        #[case] filter_failure: bool,
    ) {
        let index = assembly_index(&[2], &[4]);
        let geometry = ChunkedExtentGeometry::for_test(&[2], &[4], nz(4)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let ctx = basic_chunk_context(&[2], 4);
        let mut scratch = FilterScratch::new();

        let first = assembly.next_chunk().unwrap();
        assembly
            .place_decoded(&assembly_payload(first.info, &[2], &[4]))
            .unwrap();
        let second = assembly.next_chunk().unwrap();
        assert_eq!(assembly.output.remaining, 1);

        let err = if filter_failure {
            let pipeline = unknown_filter_pipeline();
            assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&[1; 8]),
                    Some(&pipeline),
                    ctx,
                    ChunkFiltering::Filtered { filter_mask: 0 },
                )
                .unwrap_err()
        } else {
            assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&[1; 4]),
                    None,
                    ctx,
                    ChunkFiltering::Unfiltered,
                )
                .unwrap_err()
        };
        if filter_failure {
            assert_eq!(
                err,
                FormatError::UnsupportedFilter {
                    id: FilterId::try_from(999).unwrap(),
                    name: None,
                }
            );
        } else {
            assert_eq!(
                err,
                FormatError::DataSizeMismatch {
                    expected: 8,
                    actual: 4,
                }
            );
        }

        assert_eq!(
            assembly.next_chunk().unwrap().info.address,
            second.info.address
        );
        assert_eq!(assembly.output.remaining, 1);
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.len(), 0);
        assert_eq!(*length, 16);
        assert_eq!(
            assembly.finish().unwrap_err(),
            FormatError::Internal("output assembly has chunks remaining".into())
        );
    }

    #[rstest]
    #[case::filter_failure(true)]
    #[case::size_mismatch(false)]
    fn dense_assembly_selected_decode_failure_leaves_cursor_and_dense_unfinalized(
        #[case] filter_failure: bool,
    ) {
        let index = assembly_index(&[2], &[4]);
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, 1, 2).unwrap();
        let mut assembly = SelectedAssembly::new(index.select(&region).unwrap(), 8).unwrap();
        let ctx = basic_chunk_context(&[2], 4);
        let mut scratch = FilterScratch::new();

        assembly.place_decoded(&[1; 8]).unwrap();
        let second = assembly.next_chunk().unwrap();
        assert_eq!(assembly.output.remaining, 1);

        let err = if filter_failure {
            let pipeline = unknown_filter_pipeline();
            assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&[2; 8]),
                    Some(&pipeline),
                    ctx,
                    ChunkFiltering::Filtered { filter_mask: 0 },
                )
                .unwrap_err()
        } else {
            assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&[2; 12]),
                    None,
                    ctx,
                    ChunkFiltering::Unfiltered,
                )
                .unwrap_err()
        };
        if filter_failure {
            assert_eq!(
                err,
                FormatError::UnsupportedFilter {
                    id: FilterId::try_from(999).unwrap(),
                    name: None,
                }
            );
        } else {
            assert_eq!(
                err,
                FormatError::DataSizeMismatch {
                    expected: 8,
                    actual: 12,
                }
            );
        }

        assert_eq!(
            assembly.next_chunk().unwrap().info.address,
            second.info.address
        );
        assert_eq!(assembly.output.remaining, 1);
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.len(), 0);
        assert_eq!(*length, 8);
        assert_eq!(
            assembly.finish().unwrap_err(),
            FormatError::Internal("output assembly has chunks remaining".into())
        );
    }

    #[test]
    fn dense_assembly_rejects_extra_placement_after_completion() {
        let index = assembly_index(&[2], &[2]);
        let geometry = ChunkedExtentGeometry::for_test(&[2], &[2], nz(4)).unwrap();
        let mut whole = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let payload = assembly_payload(whole.next_chunk().unwrap().info, &[2], &[2]);
        whole.place_decoded(&payload).unwrap();
        assert_eq!(
            whole.place_decoded(&payload).unwrap_err(),
            FormatError::Internal("output assembly has no remaining chunk".into())
        );
        let ctx = basic_chunk_context(&[2], 4);
        let mut scratch = FilterScratch::new();
        assert_eq!(
            whole
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&payload),
                    None,
                    ctx,
                    ChunkFiltering::Unfiltered,
                )
                .unwrap_err(),
            FormatError::Internal("output assembly has no remaining chunk".into())
        );
        assert_eq!(whole.finish().unwrap(), payload);

        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![2], None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, 0, 2).unwrap();
        let mut selected = SelectedAssembly::new(index.select(&region).unwrap(), 8).unwrap();
        selected.place_decoded(&payload).unwrap();
        assert_eq!(
            selected.place_decoded(&payload).unwrap_err(),
            FormatError::Internal("output assembly has no remaining chunk".into())
        );
        assert_eq!(
            selected
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&payload),
                    None,
                    ctx,
                    ChunkFiltering::Unfiltered,
                )
                .unwrap_err(),
            FormatError::Internal("output assembly has no remaining chunk".into())
        );
        assert_eq!(selected.finish().unwrap(), payload);
    }

    #[rstest]
    #[case::full_interior(0, 8, ChunkedLayoutFlags::NONE, false, &[10, 11, 12, 13])]
    #[case::partial_trailing_raw(4, 6, ChunkedLayoutFlags::NONE, false, &[10, 11])]
    #[case::past_extent(8, 6, ChunkedLayoutFlags::NONE, false, &[])]
    #[case::partial_trailing_filtered(4, 6, ChunkedLayoutFlags::NONE, true, &[10, 11])]
    #[case::partial_trailing_stored_raw(
        4,
        6,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        true,
        &[10, 11]
    )]
    fn decode_live_chunk_elements_truncates_rank_one_chunks(
        #[case] offset: u64,
        #[case] extent: u64,
        #[case] flags: ChunkedLayoutFlags,
        #[case] use_pipeline: bool,
        #[case] expected_values: &[i32],
    ) {
        let logical: Vec<u8> = [10i32, 11, 12, 13]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let ctx = basic_chunk_context(&[4], 4);
        let pipeline = use_pipeline.then(shuffle_pipeline);
        let chunk = ChunkInfo {
            offsets: vec![offset],
            chunk_size: StoredChunkSize::v4(16),
            filter_mask: 0,
            address: RelativeAddress::new(0x1000),
        };
        let filtering = ChunkFiltering::for_chunk(flags, &[4], &[extent], &chunk);
        let stored = match (pipeline.as_ref(), filtering) {
            (Some(pipeline), ChunkFiltering::Filtered { .. }) => {
                Cow::Owned(compress_chunk(&logical, pipeline, ctx).unwrap())
            }
            _ => Cow::Borrowed(logical.as_slice()),
        };
        let mut scratch = FilterScratch::new();
        let live = decode_live_chunk_elements(
            &mut scratch,
            stored,
            flags,
            pipeline.as_ref(),
            ctx,
            &chunk,
            extent,
        )
        .unwrap();
        let expected: Vec<u8> = expected_values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(live, expected);
    }

    #[test]
    fn decode_live_chunk_elements_rejects_non_rank_one() {
        let chunk = ChunkInfo {
            offsets: vec![0, 0],
            chunk_size: StoredChunkSize::v4(16),
            filter_mask: 0,
            address: RelativeAddress::new(0x1000),
        };
        let ctx = basic_chunk_context(&[2, 2], 4);
        let mut scratch = FilterScratch::new();
        let err = decode_live_chunk_elements(
            &mut scratch,
            Cow::Borrowed(&[0; 16]),
            ChunkedLayoutFlags::NONE,
            None,
            ctx,
            &chunk,
            4,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::Internal(
                "a chunk's live elements are read at rank 1, not for 2 chunk dimensions and 2 \
                 offsets"
                    .into()
            )
        );
    }

    fn test_chunked_layout(chunk_dimensions: Vec<u64>) -> DataLayout {
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions,
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0x1000)),
            },
        }
    }

    #[rstest]
    #[case::compact(DataLayout::Compact { data: Vec::new() })]
    #[case::contiguous(DataLayout::Contiguous {
        address: Some(RelativeAddress::new(0x1000)),
        size: 0,
    })]
    #[case::contiguous_unallocated(DataLayout::Contiguous {
        address: None,
        size: 0,
    })]
    #[case::chunked(test_chunked_layout(vec![2, 2]))]
    #[case::virtual_layout(DataLayout::Virtual)]
    fn plan_whole_read_returns_empty_for_zero_element_datasets(#[case] layout: DataLayout) {
        let dataspace = Dataspace::simple(vec![0, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let WholeReadPlan::Ready(bytes) = plan_whole_read(&spec).unwrap() else {
            panic!("expected ready empty buffer");
        };
        assert_eq!(bytes, Vec::<u8>::new());
    }

    #[test]
    fn plan_whole_read_rejects_nonempty_virtual_layout() {
        let layout = DataLayout::Virtual;
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        assert_eq!(
            plan_whole_read(&spec).err(),
            Some(FormatError::UnsupportedVirtualLayout)
        );
    }

    #[test]
    fn plan_whole_read_fills_unallocated_contiguous_dataset() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![3], None).unwrap();
        let datatype = make_i32_type();
        let fill_bytes = 42i32.to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
        let WholeReadPlan::Ready(bytes) = plan_whole_read(&spec).unwrap() else {
            panic!("expected ready filled buffer");
        };
        assert_eq!(bytes, fill_bytes.repeat(3));
    }

    #[test]
    fn plan_whole_read_returns_compact_payload() {
        let payload: Vec<u8> = (0..6).collect();
        let layout = DataLayout::Compact {
            data: payload.clone(),
        };
        let dataspace = Dataspace::simple(vec![2, 3], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let WholeReadPlan::Ready(bytes) = plan_whole_read(&spec).unwrap() else {
            panic!("expected ready compact buffer");
        };
        assert_eq!(bytes, payload);
    }

    #[test]
    fn plan_whole_read_computes_contiguous_address_range() {
        let address = RelativeAddress::new(256);
        let layout = DataLayout::Contiguous {
            address: Some(address),
            size: 16,
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = make_i32_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let WholeReadPlan::Contiguous { range, byte_len } = plan_whole_read(&spec).unwrap() else {
            panic!("expected contiguous whole read plan");
        };
        assert_eq!(range, AddressRange::new(address, 16).unwrap());
        assert_eq!(byte_len, 16);
    }

    #[test]
    fn plan_whole_read_dispatches_nonempty_chunked_layout() {
        let layout = test_chunked_layout(vec![2, 2]);
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        assert!(matches!(
            plan_whole_read(&spec).unwrap(),
            WholeReadPlan::Chunked
        ));
    }

    #[rstest]
    #[case::compact(DataLayout::Compact { data: vec![0; 16] })]
    #[case::contiguous(DataLayout::Contiguous {
        address: Some(RelativeAddress::new(0x1000)),
        size: 16,
    })]
    #[case::contiguous_unallocated(DataLayout::Contiguous {
        address: None,
        size: 0,
    })]
    #[case::chunked(test_chunked_layout(vec![2, 2]))]
    fn plan_region_read_returns_empty_for_empty_selection(#[case] layout: DataLayout) {
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::parse(&spec, &[1, 1], &[0, 2]).unwrap();
        let RegionReadPlan::Ready(bytes) = plan_region_read(&region).unwrap() else {
            panic!("expected ready empty region buffer");
        };
        assert_eq!(bytes, Vec::<u8>::new());
    }

    #[rstest]
    #[case::empty(&[0], &[0], &[0])]
    #[case::nonempty(&[4], &[1], &[2])]
    fn plan_region_read_rejects_virtual_layout(
        #[case] shape: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
    ) {
        let layout = DataLayout::Virtual;
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = make_u8_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        assert_eq!(
            plan_region_read(&region).err(),
            Some(FormatError::UnsupportedVirtualLayout)
        );
    }

    #[test]
    fn plan_region_read_fills_unallocated_contiguous_region() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_i32_type();
        let fill_bytes = (-7i32).to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
        let region = ReadRegion::parse(&spec, &[1, 1], &[2, 3]).unwrap();
        let RegionReadPlan::Ready(bytes) = plan_region_read(&region).unwrap() else {
            panic!("expected ready filled region buffer");
        };
        assert_eq!(bytes, fill_bytes.repeat(6));
    }

    #[rstest]
    #[case::whole(&[4, 4], &[0, 0], &[4, 4], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])]
    #[case::row_band(&[4, 4], &[1, 0], &[2, 4], &[4, 5, 6, 7, 8, 9, 10, 11])]
    #[case::subregion(&[4, 4], &[1, 2], &[2, 2], &[6, 7, 10, 11])]
    #[case::three_dimensional(&[2, 3, 4], &[0, 1, 2], &[2, 2, 2], &[6, 7, 10, 11, 18, 19, 22, 23])]
    fn plan_region_read_slices_compact_payloads(
        #[case] shape: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] expected: &[u8],
    ) {
        let total = usize::try_from(shape.iter().product::<u64>()).unwrap();
        let layout = DataLayout::Compact {
            data: (0..total)
                .map(|index| u8::try_from(index).unwrap())
                .collect(),
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        let RegionReadPlan::Ready(bytes) = plan_region_read(&region).unwrap() else {
            panic!("expected ready sliced compact buffer");
        };
        assert_eq!(bytes, expected);
    }

    #[test]
    fn plan_region_read_rejects_short_compact_payload() {
        let layout = DataLayout::Compact { data: vec![0; 6] };
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, &[1, 2], &[2, 2]).unwrap();
        assert_eq!(
            plan_region_read(&region).err(),
            Some(FormatError::DataSizeMismatch {
                expected: 8,
                actual: 6,
            })
        );
    }

    #[test]
    fn plan_region_read_builds_contiguous_runs_and_checks_eof() {
        let layout = DataLayout::Contiguous {
            address: Some(RelativeAddress::new(100)),
            size: 16,
        };
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(&spec, &[1, 2], &[2, 2]).unwrap();
        let RegionReadPlan::Contiguous(plan) = plan_region_read(&region).unwrap() else {
            panic!("expected contiguous region plan");
        };
        assert_eq!(plan.byte_len(), 4);
        assert_eq!(plan.require_within(112), Ok(()));
        assert_eq!(
            plan.require_within(111),
            Err(FormatError::UnexpectedSourceEof {
                expected: 112,
                available: 111,
            })
        );
        let mut runs = Vec::new();
        plan.visit_runs(|offset, length| {
            runs.push((offset, length));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            runs,
            vec![
                (RelativeAddress::new(106), 2),
                (RelativeAddress::new(110), 2)
            ]
        );
    }

    #[test]
    fn plan_region_read_dispatches_nonempty_chunked_region() {
        let layout = test_chunked_layout(vec![2, 2]);
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(&spec, &[1, 1], &[2, 2]).unwrap();
        assert!(matches!(
            plan_region_read(&region).unwrap(),
            RegionReadPlan::Chunked
        ));
    }

    #[test]
    fn dense_assembly_whole_defers_output_allocation_on_size_mismatch() {
        let element_size = 16_777_220usize;
        let chunk_dims = &[100u64];
        #[cfg(target_pointer_width = "64")]
        let ds_dims = &[300u64];
        #[cfg(target_pointer_width = "32")]
        let ds_dims = &[200u64];
        let index = assembly_index(chunk_dims, ds_dims);
        let geometry =
            ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(element_size)).unwrap();
        let mut assembly = WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).unwrap();
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert_eq!(*length, usize::try_from(ds_dims[0]).unwrap() * element_size);
        let expected_chunk_bytes = 100 * element_size;
        assert_eq!(
            assembly.place_decoded(&[0; 400]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: expected_chunk_bytes,
                actual: 400,
            }
        );
        let mut scratch = FilterScratch::new();
        let ctx = basic_chunk_context(chunk_dims, u32::try_from(element_size).unwrap());
        assert_eq!(
            assembly
                .decode_and_place(
                    &mut scratch,
                    Cow::Borrowed(&[0; 400]),
                    None,
                    ctx,
                    ChunkFiltering::Unfiltered,
                )
                .unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: expected_chunk_bytes,
                actual: 400,
            }
        );
        let AssemblyStorage::Dense { bytes, .. } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.capacity(), 0);
    }

    #[test]
    fn dense_assembly_selected_defers_output_allocation_on_size_mismatch() {
        let element_size = 16_777_220usize;
        let chunk_dims = &[100u64];
        #[cfg(target_pointer_width = "64")]
        let ds_dims = &[300u64];
        #[cfg(target_pointer_width = "32")]
        let ds_dims = &[100u64];
        let index = assembly_index(chunk_dims, ds_dims);
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(
                u32::try_from(element_size).unwrap(),
                DatatypeByteOrder::LittleEndian,
                true,
                0,
                32,
            )
            .unwrap(),
        );
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, 0, ds_dims[0]).unwrap();
        let expected_chunk_bytes = 100 * element_size;
        let mut assembly =
            SelectedAssembly::new(index.select(&region).unwrap(), expected_chunk_bytes).unwrap();
        let AssemblyStorage::Dense { bytes, length } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert_eq!(*length, region.byte_len());
        assert_eq!(
            assembly.place_decoded(&[0; 400]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: expected_chunk_bytes,
                actual: 400,
            }
        );
        let AssemblyStorage::Dense { bytes, .. } = &assembly.output.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.capacity(), 0);
    }

    #[test]
    fn dense_assembly_returns_allocation_failed_for_unallocatable_capacity() {
        let index = assembly_index(&[2], &[2]);
        let coverage = index.dense_coverage(&[2], &[2]).unwrap();
        let unallocatable = isize::MAX as usize + 1;
        let mut buffer = AssemblyBuffer::dense_whole(unallocatable, coverage, 1);
        let err = buffer
            .write_contribution(|_| panic!("write callback must not run after failed reservation"))
            .unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, unallocatable);
        assert_eq!(buffer.remaining, 1);
        let AssemblyStorage::Dense { bytes, .. } = &buffer.storage else {
            panic!("expected dense assembly");
        };
        assert_eq!(bytes.capacity(), 0);
    }

    #[test]
    fn sparse_assembly_checks_fill_and_defers_allocation_on_size_mismatch() {
        let element_size = 16_777_220usize;
        let chunk_dims = &[50u64];
        #[cfg(target_pointer_width = "64")]
        let ds_dims = &[300u64];
        #[cfg(target_pointer_width = "32")]
        let ds_dims = &[100u64];
        let index = ParsedChunkIndex::new(
            vec![ChunkInfo {
                offsets: vec![0],
                chunk_size: StoredChunkSize::v4(200),
                filter_mask: 0,
                address: RelativeAddress::new(0x1000),
            }],
            chunk_dims,
            ds_dims,
        )
        .unwrap();
        let geometry =
            ChunkedExtentGeometry::for_test(chunk_dims, ds_dims, nz(element_size)).unwrap();
        let expected_chunk_bytes = 50 * element_size;
        let expected_total_bytes = usize::try_from(ds_dims[0]).unwrap() * element_size;

        assert_eq!(
            WholeAssembly::new(&index, geometry, FillPattern::UNKNOWN).err(),
            Some(FormatError::UnreadableFillValue)
        );
        let mut whole = WholeAssembly::new(&index, geometry, FillPattern::ZERO).unwrap();
        let AssemblyStorage::Fill { bytes, pending } = &whole.output.storage else {
            panic!("expected fill assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert_eq!(*pending, Some((FillPattern::ZERO, expected_total_bytes)));
        assert_eq!(
            whole.place_decoded(&[0; 200]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: expected_chunk_bytes,
                actual: 200,
            }
        );
        let AssemblyStorage::Fill { bytes, pending } = &whole.output.storage else {
            panic!("expected fill assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert!(pending.is_some());

        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(
                u32::try_from(element_size).unwrap(),
                DatatypeByteOrder::LittleEndian,
                true,
                0,
                32,
            )
            .unwrap(),
        );
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::rows(&spec, 0, ds_dims[0]).unwrap();
        let mut selected =
            SelectedAssembly::new(index.select(&region).unwrap(), expected_chunk_bytes).unwrap();
        let AssemblyStorage::Fill { bytes, pending } = &selected.output.storage else {
            panic!("expected fill assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert_eq!(*pending, Some((FillPattern::ZERO, region.byte_len())));
        assert_eq!(
            selected.place_decoded(&[0; 200]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: expected_chunk_bytes,
                actual: 200,
            }
        );
        let AssemblyStorage::Fill { bytes, pending } = &selected.output.storage else {
            panic!("expected fill assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert!(pending.is_some());
    }

    #[test]
    fn sparse_assembly_with_zero_chunks_materializes_fill_or_reports_allocation_failure_on_finish()
    {
        let fill_bytes = 42i32.to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let empty_index = ParsedChunkIndex::new(Vec::new(), &[2], &[4]).unwrap();
        let geometry = ChunkedExtentGeometry::for_test(&[2], &[4], nz(4)).unwrap();
        let whole = WholeAssembly::new(&empty_index, geometry, fill).unwrap();
        let AssemblyStorage::Fill { bytes, pending } = &whole.output.storage else {
            panic!("expected fill assembly");
        };
        assert_eq!(bytes.capacity(), 0);
        assert_eq!(*pending, Some((fill, 16)));
        assert_eq!(whole.finish().unwrap(), fill_bytes.repeat(4));

        let unallocatable = isize::MAX as usize + 1;
        let buffer = AssemblyBuffer::fill(FillPattern::ZERO, unallocatable, 0).unwrap();
        let err = buffer.finish().unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, unallocatable);
    }

    #[test]
    fn plan_region_read_rejects_multi_run_short_compact_payload() {
        let layout = DataLayout::Compact { data: vec![0; 4] };
        let dataspace = Dataspace::simple(vec![100_000, 4], None).unwrap();
        let datatype = make_i32_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, &[0, 0], &[100_000, 1]).unwrap();
        assert_eq!(
            plan_region_read(&region).err(),
            Some(FormatError::DataSizeMismatch {
                expected: 20,
                actual: 4,
            })
        );
    }

    #[rstest]
    #[case::one_dim_within_chunk(&[8], &[16], &[1], &[5], &[3])]
    #[case::one_dim_stride_exceeds_chunk(&[3], &[20], &[1], &[3], &[7])]
    #[case::two_dim_strided_rows_full_inner(&[4, 5], &[10, 5], &[1, 0], &[4, 5], &[2, 1])]
    #[case::two_dim_strided_both_axes(&[4, 4], &[9, 10], &[1, 2], &[4, 3], &[2, 3])]
    #[case::two_dim_stride_exceeds_chunk(&[2, 2], &[12, 11], &[1, 0], &[3, 3], &[5, 4])]
    #[case::three_dim_strided_all_axes(&[3, 3, 3], &[7, 7, 7], &[1, 0, 1], &[3, 3, 3], &[2, 3, 2])]
    fn strided_selected_assembly_places_dense_and_sparse_chunks(
        #[case] chunk_dims: &[u64],
        #[case] ds_dims: &[u64],
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] stride: &[u64],
    ) {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = Dataspace::simple(ds_dims.to_vec(), None).unwrap();
        let datatype = make_i32_type();
        let fill_bytes = (-99i32).to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
        let slab = Hyperslab::starting_at(start)
            .with_count(count)
            .with_stride(stride);
        let region = ReadRegion::parse_hyperslab(&spec, &slab).unwrap();
        let chunk_bytes = usize::try_from(chunk_dims.iter().product::<u64>() * 4).unwrap();

        let dense_index = assembly_index(chunk_dims, ds_dims);
        let dense_selection = dense_index.select(&region).unwrap();
        let mut dense_assembly = SelectedAssembly::new(dense_selection, chunk_bytes).unwrap();
        assert!(matches!(
            dense_assembly.output.storage,
            AssemblyStorage::Dense { .. }
        ));
        while let Some(chunk) = dense_assembly.next_chunk() {
            let payload = assembly_payload(chunk.info, chunk_dims, ds_dims);
            dense_assembly.place_decoded(&payload).unwrap();
        }
        let dense_output = dense_assembly.finish().unwrap();

        let mut expected_dense = Vec::new();
        let mut coords = vec![0u64; ds_dims.len()];
        loop {
            let mut linear = 0u64;
            let mut linear_stride = 1u64;
            for dim in (0..ds_dims.len()).rev() {
                let global = start[dim] + coords[dim] * stride[dim];
                linear += global * linear_stride;
                linear_stride *= ds_dims[dim];
            }
            expected_dense.extend_from_slice(&i32::try_from(linear).unwrap().to_le_bytes());
            let mut axis = ds_dims.len();
            let mut advanced = false;
            while axis > 0 {
                axis -= 1;
                coords[axis] += 1;
                if coords[axis] < count[axis] {
                    advanced = true;
                    break;
                }
                coords[axis] = 0;
            }
            if !advanced {
                break;
            }
        }
        assert_eq!(dense_output, expected_dense);

        let drop_origin = dense_index
            .select(&region)
            .unwrap()
            .chunk(0)
            .unwrap()
            .coord
            .to_vec();
        let sparse_chunks: Vec<_> = dense_index
            .descriptors()
            .iter()
            .filter(|info| info.offsets[..ds_dims.len()] != drop_origin[..])
            .cloned()
            .collect();
        let sparse_index = ParsedChunkIndex::new(sparse_chunks, chunk_dims, ds_dims).unwrap();
        let sparse_selection = sparse_index.select(&region).unwrap();
        let mut sparse_assembly = SelectedAssembly::new(sparse_selection, chunk_bytes).unwrap();
        assert!(matches!(
            sparse_assembly.output.storage,
            AssemblyStorage::Fill { .. }
        ));
        while let Some(chunk) = sparse_assembly.next_chunk() {
            let payload = assembly_payload(chunk.info, chunk_dims, ds_dims);
            sparse_assembly.place_decoded(&payload).unwrap();
        }
        let sparse_output = sparse_assembly.finish().unwrap();

        let mut expected_sparse = Vec::new();
        coords.fill(0);
        loop {
            let mut in_dropped = true;
            let mut linear = 0u64;
            let mut linear_stride = 1u64;
            for dim in (0..ds_dims.len()).rev() {
                let global = start[dim] + coords[dim] * stride[dim];
                if global < drop_origin[dim] || global >= drop_origin[dim] + chunk_dims[dim] {
                    in_dropped = false;
                }
                linear += global * linear_stride;
                linear_stride *= ds_dims[dim];
            }
            if in_dropped {
                expected_sparse.extend_from_slice(&fill_bytes);
            } else {
                expected_sparse.extend_from_slice(&i32::try_from(linear).unwrap().to_le_bytes());
            }
            let mut axis = ds_dims.len();
            let mut advanced = false;
            while axis > 0 {
                axis -= 1;
                coords[axis] += 1;
                if coords[axis] < count[axis] {
                    advanced = true;
                    break;
                }
                coords[axis] = 0;
            }
            if !advanced {
                break;
            }
        }
        assert_eq!(sparse_output, expected_sparse);
    }
}

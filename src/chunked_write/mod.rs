//! Chunked dataset writing: chunk splitting, compression, index building.

#[cfg(not(feature = "std"))]
extern crate alloc;

use alloc::borrow::Cow;
#[cfg(not(feature = "std"))]
use alloc::{format, vec, vec::Vec};
use core::convert::Infallible;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::ChunkIndexV4;
use hdf5_pure_format::__private::ChunkRecord;
#[cfg(test)]
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::ExtensibleArrayCreationParameters;
use hdf5_pure_format::__private::FILTER_PIPELINE_VERSION_TWO;
use hdf5_pure_format::__private::FIXED_ARRAY_PAGE_BITS;
use hdf5_pure_format::__private::FilteredSingleChunk;
use hdf5_pure_format::__private::IndexSlots;
use hdf5_pure_format::__private::SlotOccupancy;
use hdf5_pure_format::__private::write;

use crate::DeflateLevel;
use crate::FillTime;
#[cfg(feature = "zfp")]
use crate::ZfpRate;
use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::chunk_grid::{ChunkGrid, GridOrder};
use crate::chunked_read::LogicalChunkSize;
use crate::convert::Narrow;
use crate::data_layout::ChunkedLayoutFlags;
use crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
use crate::dataspace::{Dataspace, MaxExtent};
use crate::error::FormatError;
use crate::file_emission::EmissionError;
use crate::fill_value::FillPattern;
use crate::filter_pipeline::{
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_LZF, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
    FilterDescription, FilterPipeline, H5Z_FLAG_OPTIONAL, RetainedFilterPipeline,
};
use crate::filters::ChunkContext;
use crate::filters::FilterScratch;
use crate::layout_info::FilterId;
use crate::prepared_chunk::{PreparedChunk, PreparedChunkPayload, PreparedChunkPayloadParts};
use crate::scaleoffset::{self, FillAvailability, ScaleOffset};
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

pub(crate) use hdf5_pure_data::__private::ChunkTraversal;

pub(crate) use self::array::ArrayMeasure;

mod array;
mod zfp;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;

/// Which filter, and the parameters that are the caller's to choose.
///
/// Not the whole `cd_values` word list. What a filter records about the
/// *dataset* — element size, chunk geometry, the fill-value bytes — is derived
/// at [`ChunkOptions::build_pipeline`] time from the dataset actually being
/// written, so a filter carried from one dataset onto another (what
/// [`repack`](crate::repack()) does) describes the destination without
/// restating the source's numbers. What a filter records about the *request* —
/// a deflate level, a scale-offset mode and whether it records a fill value at
/// all — is here, and is carried across unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterKind {
    /// ZFP fixed-rate compression, in bits per value. A primary transform:
    /// it consumes the raw elements and displaces the byte filters.
    #[cfg(feature = "zfp")]
    Zfp(ZfpRate),
    /// Scale-offset, with whether the filter records the dataset's fill value.
    /// Also a primary transform: it displaces shuffle, but a byte compressor
    /// may follow it.
    ScaleOffset(ScaleOffset, FillAvailability),
    /// Byte shuffle.
    Shuffle,
    /// The h5py LZF filter (id 32000).
    Lzf,
    /// Deflate compression at the specified [`DeflateLevel`].
    Deflate(DeflateLevel),
    /// Fletcher32 checksum.
    Fletcher32,
}

impl FilterKind {
    /// Returns the scale-offset filter in `mode` that records the dataset's fill value.
    pub(crate) fn scale_offset(mode: ScaleOffset) -> Self {
        // libhdf5 records `Defined` for every dataset whose fill value is not
        // `H5D_FILL_VALUE_UNDEFINED` (`H5Z__set_local_scaleoffset` in `src/H5Zscaleoffset.c`,
        // release 2.2.0).
        Self::ScaleOffset(mode, FillAvailability::Defined)
    }

    /// The registered HDF5 filter id this kind is written as.
    ///
    /// Identity for every purpose that asks "is this filter in the pipeline":
    /// two `Deflate`s at different levels are one filter appearing twice, not
    /// two filters, which is what makes [`ChunkOptions::set_filter`] replace
    /// rather than accumulate.
    pub(crate) fn filter_id(self) -> FilterId {
        match self {
            #[cfg(feature = "zfp")]
            Self::Zfp(_) => FilterId::Zfp,
            Self::ScaleOffset(..) => FilterId::ScaleOffset,
            Self::Shuffle => FilterId::Shuffle,
            Self::Lzf => FilterId::Lzf,
            Self::Deflate(_) => FilterId::Deflate,
            Self::Fletcher32 => FilterId::Fletcher32,
        }
    }

    /// Whether a filter added through [`ChunkOptions::set_filter`] is recorded
    /// optional.
    ///
    /// Only LZF is. Unlike every other filter here it *can* decline a chunk:
    /// liblzf returns 0 for one it cannot shrink, and h5py's filter relies on
    /// the optional flag to store that chunk unfiltered with its filter-mask bit set.
    /// A mandatory LZF makes that a hard error, so h5py could not write
    /// incompressible data back into a file we wrote. (Our own writer applies
    /// LZF unconditionally — a grown stream is a valid stream — so it never
    /// sets a mask bit; the flag is for the writers that come after us.)
    ///
    /// For a filter that cannot fail the flag is unobservable here, and leaving
    /// those mandatory keeps our bytes stable against existing fixtures. h5py
    /// marks every filter optional; we match it only where it means something.
    fn default_optional(self) -> bool {
        matches!(self, Self::Lzf)
    }
}

/// A filter together with whether a reader may skip it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterSpec {
    /// Which filter, and its parameters.
    pub kind: FilterKind,
    /// `H5Z_FLAG_OPTIONAL` (flags bit 0): a reader that cannot apply this
    /// filter may skip it. A mandatory filter must be applied for the data to
    /// decode, so a reader missing it has to fail.
    pub optional: bool,
}

/// Options for chunked dataset creation.
#[derive(Debug, Clone, Default)]
pub struct ChunkOptions {
    /// Chunk dimensions (one per dataset dimension).
    pub chunk_dims: Option<Vec<u64>>,
    /// The dataset's filter pipeline, in the order it is written: each filter's
    /// output is the next one's input, and a reader reverses the list.
    ///
    /// An ordered list rather than one switch per filter, because the order is
    /// observable and is not always this crate's canonical one. `fletcher32`
    /// before deflate checksums the uncompressed bytes; after it, the
    /// compressed ones — a different checksum over different data, and a
    /// different thing to verify on read. A file written elsewhere may declare
    /// any order, and `repack` reproduces what it read (issue #333), which a
    /// set of independent switches cannot express at all.
    ///
    /// Add to it through [`set_filter`](Self::set_filter), which places a
    /// filter where this crate's own writer puts it, or
    /// [`push_filter`](Self::push_filter), which appends one exactly where the
    /// caller wants it.
    pub filters: Vec<FilterSpec>,
    /// The source filter message to copy when storage is unallocated.
    ///
    /// The writer uses this message in place of rebuilding the pipeline from [`Self::filters`].
    pub(crate) unallocated_pipeline: Option<RetainedFilterPipeline<'static>>,
    /// Whether the filter pipeline applies to a partial edge chunk, a chunk that extends past the
    /// dataset's extent, or `None` where the caller sets no policy.
    ///
    /// The writer creates a dataset under `None` as under [`PartialEdgeFiltering::Apply`], and a
    /// read-write session rejects an overwrite whose options hold either policy.
    pub(crate) partial_edge_filtering: Option<PartialEdgeFiltering>,
}

impl ChunkOptions {
    /// Whether any chunking option is enabled.
    pub fn is_chunked(&self) -> bool {
        self.chunk_dims.is_some() || !self.filters.is_empty()
    }

    /// Inserts `kind` in canonical filter order, replacing an existing filter with the same ID.
    ///
    /// A replacement keeps its original position in the pipeline.
    pub fn set_filter(&mut self, kind: FilterKind) {
        let spec = FilterSpec {
            optional: kind.default_optional(),
            kind,
        };
        // Naming a filter twice sets its parameter rather than applying it
        // twice, which is what the `Option<u32>`-per-filter fields this replaced
        // did. The whole entry is overwritten, optional flag included: this
        // setter states what the crate's own writer wants, so a flag carried in
        // by `push_filter` does not survive it. Overwritten where it sits rather
        // than removed and re-inserted, so a pushed pipeline at least keeps its
        // order. No caller mixes the two today; both halves are stated because
        // the field is `pub` and nothing enforces that.
        if let Some(slot) = self
            .filters
            .iter_mut()
            .find(|f| f.kind.filter_id() == kind.filter_id())
        {
            *slot = spec;
            return;
        }
        let at = hdf5_pure_filter::__private::canonical_filter_position(
            self.filters.iter().map(|f| f.kind.filter_id().get()),
            kind.filter_id().get(),
        );
        self.filters.insert(at, spec);
    }

    /// Append `spec` after every filter already added, keeping its optional
    /// flag as given.
    ///
    /// For reproducing a pipeline that already exists: `repack` reads a
    /// source's filters and re-applies them in the order and with the flags it
    /// found, which need not be the canonical order
    /// [`set_filter`](Self::set_filter) produces.
    pub fn push_filter(&mut self, spec: FilterSpec) {
        self.filters.push(spec);
    }

    /// Refuse a filter the pipeline asks for that this build cannot apply.
    /// Returns a static reason on the first problem; callers map it to their
    /// own error type, as they do for
    /// [`validate_geometry`](Self::validate_geometry).
    ///
    /// Deflate is behind a crate feature, but
    /// [`build_pipeline`](Self::build_pipeline) emits its descriptor either
    /// way, so nothing downstream refuses the request — the first chunk to be
    /// compressed fails instead, with `UnsupportedFilter`.
    ///
    /// Called from the in-place edit path, which has file bytes to protect: a
    /// commit that got that far would have written some. The whole-file writer
    /// does not call it and still fails at the first chunk, which costs only a
    /// discarded buffer.
    pub fn refuse_unavailable_filters(&self) -> Result<(), &'static str> {
        #[cfg(not(feature = "deflate"))]
        if self
            .filters
            .iter()
            .any(|f| f.kind.filter_id() == FilterId::Deflate)
        {
            return Err("deflate compression requires the `deflate` crate feature");
        }
        Ok(())
    }

    /// Reports a conflicting filter pair as a dataset format error.
    ///
    /// [`hdf5_pure_filter::__private::first_filter_conflict`] selects the pair independently of the
    /// order in which the caller added the filters.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FilterError`] if the pipeline contains incompatible filters.
    fn refuse_conflicting_filters(&self) -> Result<(), FormatError> {
        let clash = |a: &str, b: &str| {
            Err(FormatError::FilterError(format!(
                "{a} and {b} cannot be combined on one dataset"
            )))
        };

        let Some((first, second)) = hdf5_pure_filter::__private::first_filter_conflict(
            self.filters.iter().map(|f| f.kind.filter_id().get()),
        ) else {
            return Ok(());
        };
        clash(first, second)
    }

    /// Builds filter descriptions in [`Self::filters`] order.
    ///
    /// The writer derives scalar and chunk parameters from `ctx`. Scale-offset records `fill`
    /// when its fill policy requires a value.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FilterError`] if filters conflict or their parameters are invalid.
    /// Returns [`FormatError::InvalidFilterPipelineField`] if the filter count exceeds 32.
    /// Returns [`FormatError::UnreadableFillValue`] if scale-offset requires an unreadable fill
    /// value.
    /// Returns [`FormatError::UnsupportedZfp`] if ZFP cannot encode the element type or chunk
    /// dimensions.
    /// Returns [`FormatError::InvalidZfpRateForScalar`] if the ZFP rate exceeds the scalar width,
    /// or [`FormatError::InvalidZfpBitBudget`] if the encoded block budget is zero.
    /// A filter parameter encoder may return another [`FormatError`].
    pub fn build_pipeline(
        &self,
        ctx: &ChunkContext<'_>,
        fill: FillPattern<'_>,
    ) -> Result<Option<FilterPipeline>, FormatError> {
        self.encode_pipeline(None, ctx, fill)
    }

    pub(crate) fn build_pipeline_with(
        &self,
        scratch: &mut FilterScratch,
        ctx: &ChunkContext<'_>,
        fill: FillPattern<'_>,
    ) -> Result<Option<FilterPipeline>, FormatError> {
        self.encode_pipeline(Some(scratch), ctx, fill)
    }

    fn encode_pipeline(
        &self,
        mut scratch: Option<&mut FilterScratch>,
        ctx: &ChunkContext<'_>,
        fill: FillPattern<'_>,
    ) -> Result<Option<FilterPipeline>, FormatError> {
        #[cfg(not(feature = "zfp"))]
        let _ = scratch.as_mut();
        self.refuse_conflicting_filters()?;

        let element_size = ctx.element_size.get();
        let chunk_dims = ctx.chunk_dims;
        let scale_offset_type = ctx.scale_offset_type;

        let _ = ctx.element_type; // used only under the `zfp` feature below

        // In the order they are stored, which is the order they are applied:
        // `compress_chunk_with` walks the same list, and the reader reverses it.
        // `refuse_conflicting_filters` above has already established that no
        // filter here displaces another.
        let mut filters = Vec::with_capacity(self.filters.len());
        for spec in &self.filters {
            // No flag bit other than H5Z_FLAG_OPTIONAL is written.
            let flags = if spec.optional { H5Z_FLAG_OPTIONAL } else { 0 };
            filters.push(match spec.kind {
                #[cfg(feature = "zfp")]
                FilterKind::Zfp(rate) => zfp::filter_description(
                    ctx,
                    scratch.as_deref_mut(),
                    rate,
                    filters.len(),
                    flags,
                )?,
                FilterKind::ScaleOffset(mode, fill_avail) => {
                    let ty = scale_offset_type.ok_or_else(|| {
                        FormatError::FilterError(
                            "scale-offset requires an integer or floating-point scalar \
                             datatype with a definite (little/big endian) byte order"
                                .into(),
                        )
                    })?;
                    let nelmts: u32 = chunk_dims
                        .iter()
                        .try_fold(1_u64, |acc, &dimension| acc.checked_mul(dimension))
                        .ok_or_else(|| {
                            FormatError::FilterError(
                                "scale-offset: chunk has too many elements".into(),
                            )
                        })?
                        .narrow_or_else(|| {
                            FormatError::FilterError(
                                "scale-offset: chunk has too many elements".into(),
                            )
                        })?;
                    FilterDescription {
                        filter_id: FILTER_SCALEOFFSET,
                        name: None,
                        flags,
                        client_data: scaleoffset::build_cd_values(
                            mode,
                            ty,
                            element_size,
                            nelmts,
                            crate::scaleoffset::scale_offset_fill_with_value(fill_avail, fill)?,
                        )?,
                    }
                }
                FilterKind::Shuffle => FilterDescription {
                    filter_id: FILTER_SHUFFLE,
                    name: None,
                    flags,
                    client_data: vec![element_size],
                },
                FilterKind::Lzf => FilterDescription {
                    filter_id: FILTER_LZF,
                    // Ids >= 256 serialize a name; "lzf" is h5py's registered
                    // name. Derived rather than carried from a source pipeline,
                    // since it is a property of the filter, not of the file.
                    name: Some("lzf".into()),
                    // `h5py_cd_values` records the chunk's *raw* byte size as
                    // the decompressed size h5py should expect. That is exact
                    // only where LZF reads the raw elements; behind another
                    // filter it can understate them — behind fletcher32 by the
                    // 4 checksum bytes, behind scale-offset by whatever it
                    // packed to. Neither reader is misled: ours never consults
                    // the value (`inner_output_cap` folds over the real prefix)
                    // and h5py's filter grows its buffer on `E2BIG`. Not new
                    // here — canonical rank already put LZF after scale-offset.
                    flags,
                    client_data: hdf5_pure_filter::__private::lzf_h5py_cd_values(
                        element_size,
                        chunk_dims,
                    )
                    .to_vec(),
                },
                FilterKind::Deflate(level) => FilterDescription {
                    filter_id: FILTER_DEFLATE,
                    name: None,
                    flags,
                    client_data: vec![u32::from(level.get())],
                },
                FilterKind::Fletcher32 => FilterDescription {
                    filter_id: FILTER_FLETCHER32,
                    name: None,
                    flags,
                    client_data: vec![],
                },
            });
        }

        if filters.is_empty() {
            Ok(None)
        } else {
            FilterPipeline::new(FILTER_PIPELINE_VERSION_TWO, filters)
                .map(Some)
                .map_err(FormatError::from)
        }
    }

    /// Determine chunk dimensions, using user-specified or auto-computing.
    pub fn resolve_chunk_dims(&self, shape: &[u64]) -> Vec<u64> {
        if let Some(ref dims) = self.chunk_dims {
            dims.clone()
        } else {
            // Auto chunk: use the full dataset shape (single chunk)
            shape.to_vec()
        }
    }

    /// Checks that a dataset under [`PartialEdgeFiltering::Skip`] is stored chunked.
    ///
    /// A dataset is stored chunked where [`is_chunked`](Self::is_chunked) returns `true` or
    /// `maxshape` is set.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::PartialEdgeSkipRequiresChunking`] if the policy is
    /// [`PartialEdgeFiltering::Skip`] and the dataset is stored contiguous.
    pub(crate) fn validate_partial_edge_filtering(
        &self,
        maxshape: Option<&[MaxExtent]>,
    ) -> Result<(), FormatError> {
        match self.partial_edge_filtering {
            Some(PartialEdgeFiltering::Skip) if !self.is_chunked() && maxshape.is_none() => {
                Err(FormatError::PartialEdgeSkipRequiresChunking)
            }
            None | Some(PartialEdgeFiltering::Apply | PartialEdgeFiltering::Skip) => Ok(()),
        }
    }

    /// Checks the chunk geometry of a dataset of `extent`.
    ///
    /// The check is meaningful only for a dataset stored chunked, by
    /// [`is_chunked`](Self::is_chunked) or by a maximum shape.
    /// The chunk dimensions checked are the *resolved* ones, what
    /// [`resolve_chunk_dims`](Self::resolve_chunk_dims) hands the splitter, and
    /// not only the ones the caller named. Auto-chunking derives them from the
    /// shape, so a shape that is invalid to chunk by itself is caught here,
    /// before the division one layer down. A zero-element shape, `[0]`
    /// for an empty extensible dataset, passes with explicit chunk dimensions: it
    /// is not scalar and produces zero chunks, which is well-formed.
    ///
    /// # Errors
    ///
    /// Returns a reason for the first problem found, for the caller to map to its
    /// own error type: a scalar shape, chunk dimensions of another rank than the
    /// shape, a zero chunk dimension, a zero-element shape with no explicit chunk
    /// dimensions, or more than one unlimited dimension.
    pub(crate) fn validate_geometry(&self, extent: &Dataspace) -> Result<(), &'static str> {
        let shape = extent.dimensions();
        if shape.is_empty() {
            return Err("a scalar dataset cannot be chunked, filtered, or extensible");
        }
        // Explicit chunk dimensions must match the shape's rank and be non-zero;
        // a zero would divide-by-zero when counting chunks per dimension, and a
        // rank mismatch would index past the end of `chunk_dims`.
        if let Some(dims) = self.chunk_dims.as_deref() {
            if dims.len() != shape.len() {
                return Err("chunk dimensions must have the same rank as the dataset shape");
            }
            if dims.contains(&0) {
                return Err("chunk dimensions must all be non-zero");
            }
        } else if shape.contains(&0) {
            // Auto-chunking makes the whole shape one chunk, which for a
            // zero-element shape is a zero chunk dimension — the case rejected
            // just above, arrived at from the other direction. There is nothing
            // in the shape to derive a size from, so the caller has to name one.
            return Err(
                "a zero-element dataset must be given explicit chunk dimensions \
                 (its shape has none to derive)",
            );
        }
        // libhdf5 indexes a dataspace with two unlimited
        // dimensions using a version-2 B-tree, which this crate does not
        // write. An Extensible Array cannot number such a dataspace at all,
        // since it has only one dimension it can grow along. Writing one
        // anyway writes a dataset the C library fails to open ("already found
        // unlimited dimension"), so this check returns an error first
        // (issue #299).
        if extent.unlimited_dimensions() > 1 {
            return Err(
                "at most one dimension of a maxshape may be unlimited; the chunk index \
                 for more than one is a version-2 B-tree, which this crate cannot write",
            );
        }
        Ok(())
    }

    /// Returns the data layout flags of the partial edge filtering policy, or of
    /// [`PartialEdgeFiltering::Apply`] where the caller sets none.
    pub(crate) fn layout_flags(&self) -> ChunkedLayoutFlags {
        self.partial_edge_filtering
            .unwrap_or_default()
            .layout_flags()
    }

    /// Returns `true` if the writer emits a filter pipeline message for these options and
    /// `allocation`.
    pub(crate) fn has_filters(&self, allocation: StorageAllocation) -> bool {
        match allocation {
            StorageAllocation::Unallocated if self.unallocated_pipeline.is_some() => true,
            _ => !self.filters.is_empty(),
        }
    }

    /// Prepares a [`PreparedChunkPayload`] for `allocation` using these chunk options.
    ///
    /// For [`StorageAllocation::Allocated`], builds the configured filter pipeline and encodes
    /// dataset chunks from `raw_data`. For [`StorageAllocation::Unallocated`], prepares an empty
    /// chunk list and preserves any retained unallocated filter pipeline message, or builds and
    /// serializes one from the configured filters when none is retained.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the chunk byte size overflows [`u64`] or
    /// exceeds the single-chunk allocation limit, [`FormatError::ValueTooLargeForRepresentation`]
    /// if a chunk dimension exceeds [`u32::MAX`], or [`FormatError::ValueTooLargeForPlatform`] if
    /// an element size or chunk length exceeds [`usize::MAX`]. Returns filter-pipeline errors from [`Self::build_pipeline`] and
    /// [`Self::build_pipeline_with`], and chunk-encoding errors from
    /// [`PreparedChunkPayload::encode_allocated`].
    pub(crate) fn encode_payload(
        &self,
        ctx: ChunkContext<'_>,
        shape: &[u64],
        fill: FillPattern<'_>,
        fill_time: FillTime,
        allocation: StorageAllocation,
        raw_data: &[u8],
    ) -> Result<PreparedChunkPayload, FormatError> {
        let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
        LogicalChunkSize::bounded(ctx.chunk_dims, element_size)?.narrow::<u32>()?;
        let flags = self.layout_flags();
        match allocation {
            StorageAllocation::Allocated => {
                let mut scratch = FilterScratch::new();
                let pipeline = self.build_pipeline_with(&mut scratch, &ctx, fill)?;
                PreparedChunkPayload::encode_allocated(
                    &mut scratch,
                    pipeline.as_ref(),
                    ctx,
                    flags,
                    shape,
                    fill,
                    fill_time,
                    raw_data,
                )
            }
            StorageAllocation::Unallocated => {
                let pipeline_message = if let Some(retained) = &self.unallocated_pipeline {
                    Some(retained.as_bytes().to_vec())
                } else {
                    self.build_pipeline(&ctx, fill)?
                        .as_ref()
                        .map(FilterPipeline::to_bytes)
                };
                PreparedChunkPayload::unallocated(ctx, flags, pipeline_message)
            }
        }
    }
}

/// Whether the writer runs the partial edge chunks of a created dataset through the filter
/// pipeline.
///
/// Under [`Skip`](Self::Skip) the writer sets the `DONT_FILTER_PARTIAL_BOUND_CHUNKS` flag of the
/// version 4 data layout message, defined in "The Data Layout Message" of the [format
/// specification, version 4.0][spec]. libhdf5 sets the flag with `H5Pset_chunk_opts` and
/// `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS`.
///
/// [`DatasetCreateProperties::with_partial_edge_filtering`] sets the policy of a dataset.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
/// [`DatasetCreateProperties::with_partial_edge_filtering`]: crate::DatasetCreateProperties::with_partial_edge_filtering
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PartialEdgeFiltering {
    /// The filter pipeline applies to every chunk.
    #[default]
    Apply,
    /// A partial edge chunk is stored as its data, padded to a whole chunk with the fill value.
    Skip,
}

impl PartialEdgeFiltering {
    /// Returns the policy of a dataset whose data layout message stores `flags`.
    pub(crate) fn from_layout_flags(flags: ChunkedLayoutFlags) -> Self {
        if flags.partial_edge_chunks_stored_unfiltered() {
            Self::Skip
        } else {
            Self::Apply
        }
    }

    /// Returns the data layout flags for this policy.
    pub(crate) fn layout_flags(self) -> ChunkedLayoutFlags {
        match self {
            Self::Apply => ChunkedLayoutFlags::NONE,
            Self::Skip => ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        }
    }
}

/// The maximum encoded bytes the writer permits for unoccupied chunk-index elements.
///
/// The writer applies this budget to unused logical slots for fixed arrays and unused elements
/// within allocated blocks for extensible arrays. Filtered element widths include stored sizes
/// and filter masks.
const MAX_UNUSED_INDEX_BYTES: u64 = 32 << 20;

/// A buffered chunk region and its object-header messages for test fixtures.
#[cfg(test)]
pub struct ChunkedDataResult {
    /// Encoded chunk payloads followed by their index bytes.
    pub data_bytes: Vec<u8>,
    /// The DataLayout v4 message bytes.
    pub layout_message: Vec<u8>,
    /// The FilterPipeline message bytes, if any.
    pub pipeline_message: Option<Vec<u8>>,
}

/// Collects full chunk buffers in dense row-major order.
///
/// Partial edge chunks are padded with `fill`. Copies available whole elements from `raw_data`
/// into their chunk slots. Missing input within a full chunk remains zero. Returns one copy
/// of `raw_data` for a scalar shape and an empty collection for a zero extent.
///
/// # Errors
///
/// Returns [`FormatError::InvalidChunkGeometry`] for a non-scalar shape if the chunk rank
/// differs, a chunk dimension is zero, or a derived count, stride, or byte length exceeds
/// [`u64::MAX`]. Returns [`FormatError::ValueTooLargeForPlatform`] if the chunk count or full
/// chunk byte length exceeds [`usize::MAX`]. Returns [`FormatError::UnreadableFillValue`] if
/// an edge chunk needs padding and `fill` is unknown.
#[cfg(any(test, doc))]
pub(crate) fn split_into_chunks(
    raw_data: &[u8],
    shape: &[u64],
    chunk_dims: &[u64],
    element_size: NonZeroUsize,
    fill: FillPattern<'_>,
) -> Result<Vec<Vec<u8>>, FormatError> {
    if shape.is_empty() {
        return Ok(vec![raw_data.to_vec()]);
    }
    let mut traversal = ChunkTraversal::new(shape, chunk_dims, element_size)?;
    let mut buffers = Vec::with_capacity(traversal.chunk_count().narrow()?);
    traversal.visit(|chunk| {
        let mut bytes = vec![0; chunk.byte_len()];
        chunk.gather(raw_data, fill, &mut bytes)?;
        buffers.push(bytes);
        Ok(())
    })?;
    Ok(buffers)
}

/// Whether the writer allocates element storage for the declared dataspace.
///
/// An unallocated dataset can have a nonempty shape. Reads return the fill value for elements
/// without storage. Callers select the allocation policy independently of the shape and payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StorageAllocation {
    /// Storage covers the dataspace: a chunk in every grid slot the shape
    /// implies, or a contiguous run of every element's bytes.
    Allocated,
    /// Declares the dataspace without allocating chunks or contiguous element bytes.
    ///
    /// Contiguous and fixed-grid chunked layouts store an undefined address. An unlimited
    /// chunked dataset with zero elements also has an undefined index address. For a nonempty
    /// unlimited dataspace, the writer allocates an empty Extensible Array index.
    Unallocated,
}

/// The chunk indexing type and allocation state used for layout sizing and emission.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ChunkIndexKind {
    /// An Extensible Array, for a dataset with an unlimited dimension.
    ExtensibleArray,
    /// A Fixed Array, for a finite maximum chunk grid with more than one slot.
    FixedArray,
    /// A single chunk whose address is stored in the layout message.
    SingleChunk,
    /// An index type stored with an undefined address and no allocated index structure.
    Unallocated(ChunkArrayKind),
}

/// The array indexing types that have a separate on-disk structure when allocated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChunkArrayKind {
    ExtensibleArray,
    FixedArray,
}

impl ChunkArrayKind {
    /// Serializes an array index using the writer's address and length widths.
    ///
    /// # Errors
    ///
    /// Propagates array-index serialization errors.
    pub(crate) fn build_at(
        self,
        widths: FormatWidths,
        slots: &IndexSlots<'_>,
        chunk_bytes: u64,
        has_filters: bool,
        address: StoredAddress,
    ) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::ExtensibleArray => hdf5_pure_format::__private::build_extensible_array_at(
                slots,
                chunk_bytes,
                widths.offsets,
                widths.lengths,
                has_filters,
                address,
            ),
            Self::FixedArray => hdf5_pure_format::__private::build_fixed_array_at(
                slots,
                chunk_bytes,
                widths.offsets,
                widths.lengths,
                has_filters,
                address,
            ),
        }
    }
}

impl ChunkIndexKind {
    /// Returns the array type to serialize, or [`None`] for unallocated and single-chunk layouts.
    pub(crate) fn array_kind(self) -> Option<ChunkArrayKind> {
        match self {
            Self::Unallocated(_) | Self::SingleChunk => None,
            Self::FixedArray => Some(ChunkArrayKind::FixedArray),
            Self::ExtensibleArray => Some(ChunkArrayKind::ExtensibleArray),
        }
    }

    /// Prepares the version 4 Data Layout message for this index type and allocation state.
    ///
    /// A single-chunk layout stores the address of the first of `chunks`. An unallocated layout
    /// stores its array type and an undefined address, as defined in "The Data Layout Message"
    /// of the [format specification, version 4.0][spec].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a single-chunk layout has no chunk or `element_size`
    /// exceeds [`u32::MAX`]. Propagates errors from [`write::DataLayout::chunked`].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
    pub(crate) fn prepare_layout<'a>(
        self,
        widths: FormatWidths,
        flags: ChunkedLayoutFlags,
        chunk_dims: &'a [u32],
        element_size: NonZeroUsize,
        chunks: &[ChunkRecord],
        index_address: Option<StoredAddress>,
        has_filters: bool,
    ) -> Result<write::DataLayout<'a>, FormatError> {
        let index = self.chunk_index_v4(widths, chunks, index_address, has_filters)?;
        let element_size = chunk_element_size_u32(element_size)?;
        write::DataLayout::chunked(flags, chunk_dims, element_size, index, widths)
    }

    /// Builds a [`ChunkedLayout`] for this index type and allocation state.
    ///
    /// Checks the same fields as [`Self::prepare_layout`] and retains `chunk_dims` so the caller
    /// can prepare the message body later with [`ChunkedLayout::as_prepared`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prepare_layout`].
    pub(crate) fn build_layout<'a>(
        self,
        widths: FormatWidths,
        flags: ChunkedLayoutFlags,
        chunk_dims: Cow<'a, [u32]>,
        element_size: NonZeroUsize,
        chunks: &[ChunkRecord],
        index_address: Option<StoredAddress>,
        has_filters: bool,
    ) -> Result<ChunkedLayout<'a>, FormatError> {
        let index = self.chunk_index_v4(widths, chunks, index_address, has_filters)?;
        let element_size = chunk_element_size_u32(element_size)?;
        ChunkedLayout::new(flags, chunk_dims, element_size, index, widths)
    }

    fn chunk_index_v4(
        self,
        widths: FormatWidths,
        chunks: &[ChunkRecord],
        index_address: Option<StoredAddress>,
        has_filters: bool,
    ) -> Result<ChunkIndexV4, FormatError> {
        let address = index_address.filter(|address| !address.is_undefined(widths.offsets));
        Ok(match self {
            Self::Unallocated(ChunkArrayKind::FixedArray) => ChunkIndexV4::FixedArray {
                page_bits: FIXED_ARRAY_PAGE_BITS,
                address: None,
            },
            Self::Unallocated(ChunkArrayKind::ExtensibleArray) => ChunkIndexV4::ExtensibleArray {
                creation: ExtensibleArrayCreationParameters::canonical(),
                address: None,
            },
            Self::SingleChunk => {
                let chunk = chunks.first().ok_or_else(|| {
                    FormatError::Internal("a single-chunk layout was planned with no chunk".into())
                })?;
                let filtered = has_filters.then_some(FilteredSingleChunk {
                    filtered_size: chunk.stored_size,
                    filter_mask: chunk.filter_mask,
                });
                ChunkIndexV4::SingleChunk {
                    filtered,
                    address: (!chunk.address.is_undefined(widths.offsets)).then_some(chunk.address),
                }
            }
            Self::FixedArray => ChunkIndexV4::FixedArray {
                page_bits: FIXED_ARRAY_PAGE_BITS,
                address,
            },
            Self::ExtensibleArray => ChunkIndexV4::ExtensibleArray {
                creation: ExtensibleArrayCreationParameters::canonical(),
                address,
            },
        })
    }
}

fn chunk_element_size_u32(element_size: NonZeroUsize) -> Result<u32, FormatError> {
    element_size.get().narrow_or_else(|| {
        FormatError::Internal("a chunked element size wider than its u32 dimension field".into())
    })
}

/// A checked version 4 chunked Data Layout message whose chunk dimensions may be borrowed or
/// owned.
///
/// The constructor checks all fields with [`write::DataLayout::chunked`], so
/// [`Self::as_prepared`] returns a [`write::DataLayout`] without allocating.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ChunkedLayout<'a> {
    flags: ChunkedLayoutFlags,
    chunk_dims: Cow<'a, [u32]>,
    element_size: u32,
    index: ChunkIndexV4,
    widths: FormatWidths,
}

impl<'a> ChunkedLayout<'a> {
    fn new(
        flags: ChunkedLayoutFlags,
        chunk_dims: Cow<'a, [u32]>,
        element_size: u32,
        index: ChunkIndexV4,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        let _ = write::DataLayout::chunked(flags, &chunk_dims, element_size, index, widths)?;
        Ok(Self {
            flags,
            chunk_dims,
            element_size,
            index,
            widths,
        })
    }

    /// Returns a [`write::DataLayout`] borrowing this layout's chunk dimensions.
    pub(crate) fn as_prepared(&self) -> write::DataLayout<'_> {
        write::DataLayout::chunked(
            self.flags,
            &self.chunk_dims,
            self.element_size,
            self.index,
            self.widths,
        )
        .expect("ChunkedLayout validated all fields at construction")
    }

    #[cfg(test)]
    pub(crate) fn encoded_size(&self) -> usize {
        self.as_prepared().encoded_size()
    }

    #[cfg(test)]
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        self.as_prepared().to_bytes().unwrap()
    }
}

/// Decide which index a chunk set gets, from the grid its slots are numbered
/// over and the number of chunks stored.
///
/// The grid decides everything except the chunk-less case, and it has to: the
/// reference library reads a single-chunk layout only where the *maximum* shape
/// is one chunk, and asserts (`H5D__single_idx_get_addr`) on a file that names
/// one where the dataset could hold more. A dataset of one chunk that is allowed
/// to grow into a second therefore gets a Fixed Array, not the layout its one
/// chunk would suggest.
pub(crate) fn chunk_index_kind(grid: &ChunkGrid, num_chunks: usize) -> ChunkIndexKind {
    match grid.slots() {
        // An unlimited dimension: no fixed slot count, so the extensible index.
        None => ChunkIndexKind::ExtensibleArray,
        _ if num_chunks == 0 => ChunkIndexKind::Unallocated(ChunkArrayKind::FixedArray),
        Some(1) => ChunkIndexKind::SingleChunk,
        Some(_) => ChunkIndexKind::FixedArray,
    }
}

/// Returns the encoded length of the chunk index for `slots`, without allocating its bytes.
///
/// # Errors
///
/// Returns the geometry and length errors of
/// [`fixed_array_len`](hdf5_pure_format::__private::fixed_array_len) or
/// [`extensible_array_len`](hdf5_pure_format::__private::extensible_array_len) for the selected
/// index kind.
pub(crate) fn chunk_index_len(
    kind: ChunkArrayKind,
    slots: &IndexSlots<'_>,
    chunk_bytes: u64,
    offset_size: OffsetWidth,
    length_size: LengthWidth,
    has_filters: bool,
) -> Result<u64, FormatError> {
    match kind {
        ChunkArrayKind::ExtensibleArray => hdf5_pure_format::__private::extensible_array_len(
            slots,
            chunk_bytes,
            offset_size,
            length_size,
            has_filters,
        ),
        ChunkArrayKind::FixedArray => hdf5_pure_format::__private::fixed_array_len(
            slots,
            chunk_bytes,
            offset_size,
            length_size,
            has_filters,
        ),
    }
}

/// A chunked dataset's planned index kind and slot assignments, before payload attachment.
pub(crate) struct PlannedChunkIndex {
    widths: FormatWidths,
    kind: ChunkIndexKind,
    slot_of_chunk: Vec<u64>,
    index_slots: u64,
    chunk_bytes: u32,
    has_filters: bool,
    allocation: StorageAllocation,
}

impl PlannedChunkIndex {
    /// Plans the chunk index kind and slot assignments for a dataset geometry and file widths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if a chunk exceeds [`u32::MAX`] bytes or the
    /// chunk geometry is invalid, [`FormatError::ValueTooLargeForPlatform`] if `element_size` or a
    /// chunk length exceeds [`usize::MAX`], or [`FormatError::ChunkedReadError`] if the chunk
    /// index exceeds its addressable capacity or unused-element budget.
    pub(crate) fn plan(
        widths: FormatWidths,
        shape: &[u64],
        chunk_dims: &[u64],
        element_size: NonZeroU32,
        maxshape: Option<&[MaxExtent]>,
        has_filters: bool,
        allocation: StorageAllocation,
    ) -> Result<Self, FormatError> {
        let element_size = element_size.narrow::<NonZeroUsize>()?;
        let chunk_bytes: u32 = LogicalChunkSize::bounded(chunk_dims, element_size)?.narrow()?;
        let (kind, slot_of_chunk, index_slots) = plan_index_slots(
            widths,
            shape,
            chunk_dims,
            maxshape,
            u64::from(chunk_bytes),
            has_filters,
            allocation,
        )?;
        Ok(Self {
            widths,
            kind,
            slot_of_chunk,
            index_slots,
            chunk_bytes,
            has_filters,
            allocation,
        })
    }
}

/// A chunked dataset's encoded chunks and address-independent index properties.
///
/// The writer retains encoded chunks across measurement, placement, and emission. Payload emission,
/// object-header preparation, and array encoding use separate operations. For consecutive placement,
/// [`plan_chunked_at`] constructs the index for [`ChunkedPlan::emit`].
pub(crate) struct CompressedChunkSet {
    widths: FormatWidths,
    /// The chunks as the writer stores them, in dense row-major grid order.
    chunks: Vec<PreparedChunk>,
    chunk_dims_u32: Vec<u32>,
    element_size: NonZeroU32,
    chunk_bytes: u32,
    /// The layout flags of [`ChunkOptions::partial_edge_filtering`], which the layout message
    /// stores with the bit of a filtered Single Chunk index added.
    flags: ChunkedLayoutFlags,
    has_filters: bool,
    /// Which index this set gets, decided once from the maximum chunk grid.
    kind: ChunkIndexKind,
    /// The element slot each chunk of `chunks` occupies, in the same order.
    /// Identical to `0..chunks.len()` unless the maximum shape is wider than
    /// the shape in some dimension past the first.
    slot_of_chunk: Vec<u64>,
    /// How many slots the index spans; see [`IndexSlots`].
    index_slots: u64,
    pipeline_message: Option<Vec<u8>>,
}

impl CompressedChunkSet {
    /// Combines a planned chunk index with its prepared chunk payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `payload` and `index` have different chunk byte
    /// lengths, filter presence, allocation, or chunk counts.
    pub(crate) fn from_prepared(
        index: PlannedChunkIndex,
        payload: PreparedChunkPayload,
    ) -> Result<Self, FormatError> {
        let PlannedChunkIndex {
            widths,
            kind,
            slot_of_chunk,
            index_slots,
            chunk_bytes: planned_chunk_bytes,
            has_filters: planned_has_filters,
            allocation: planned_allocation,
        } = index;
        let PreparedChunkPayloadParts {
            chunks,
            chunk_dims_u32,
            element_size,
            chunk_bytes,
            flags,
            allocation,
            pipeline_message,
        } = payload.into_parts();
        let has_filters = pipeline_message.is_some();
        if chunk_bytes != planned_chunk_bytes
            || has_filters != planned_has_filters
            || allocation != planned_allocation
            || slot_of_chunk.len() != chunks.len()
        {
            return Err(FormatError::Internal(
                "prepared chunk payload disagrees with its planned chunk index".into(),
            ));
        }
        Ok(Self {
            widths,
            chunks,
            chunk_dims_u32,
            element_size,
            chunk_bytes,
            flags,
            has_filters,
            kind,
            slot_of_chunk,
            index_slots,
            pipeline_message,
        })
    }

    /// Returns borrowed encoded chunks in their retained order.
    #[cfg(feature = "std")]
    pub(crate) fn chunks(&self) -> &[PreparedChunk] {
        &self.chunks
    }

    /// Returns the allocated array representation, or [`None`] for single-chunk or unallocated storage.
    pub(crate) fn array_kind(&self) -> Option<ChunkArrayKind> {
        self.kind.array_kind()
    }

    /// Assigns consecutive stored chunk addresses and returns their records and payload end.
    ///
    /// Copies stored sizes and filter masks into records in payload order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a chunk's exclusive end exceeds [`u64::MAX`].
    pub(crate) fn records_at(
        &self,
        address: StoredAddress,
    ) -> Result<(Vec<ChunkRecord>, StoredAddress), FormatError> {
        plan_chunk_slots(self, address)
    }

    /// Constructs chunk records and copies logical slots for an occupied array at `address`.
    ///
    /// Returns [`None`] for storage without an allocated array or stored chunks. Encoded payload
    /// and index bytes remain outside the returned descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a chunk's exclusive end exceeds [`u64::MAX`],
    /// or [`FormatError::Internal`] if the payload end precedes `address`.
    #[cfg(feature = "std")]
    pub(crate) fn array_payload_at(
        &self,
        address: StoredAddress,
    ) -> Result<Option<VerbatimPayload>, FormatError> {
        if self.kind.array_kind().is_none() || self.chunks.is_empty() {
            return Ok(None);
        }
        let (records, end) = self.records_at(address)?;
        let length = end.checked_distance_from(address).ok_or_else(|| {
            FormatError::Internal("chunk payload ends before its allocation".into())
        })?;
        Ok(Some(VerbatimPayload {
            records,
            slot_of_chunk: self.slot_of_chunk.clone(),
            index_slots: self.index_slots,
            length,
        }))
    }

    /// Returns the exclusive stored end of consecutive chunk payloads.
    ///
    /// Uses scalar address arithmetic over the stored chunk lengths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a chunk's exclusive end exceeds [`u64::MAX`].
    pub(crate) fn payload_end_at(
        &self,
        address: StoredAddress,
    ) -> Result<StoredAddress, FormatError> {
        self.chunks.iter().try_fold(address, |cursor, chunk| {
            cursor.checked_add(chunk.stored_size())
        })
    }

    /// Returns layout and pipeline messages for the assigned storage addresses.
    ///
    /// Uses `address` for single-chunk storage and `index` for an allocated array. The writer
    /// clones the retained filter-pipeline message and uses a stack record for a single chunk.
    ///
    /// # Errors
    ///
    /// Returns the layout errors of [`Self::header`].
    pub(crate) fn header_at(
        &self,
        address: StoredAddress,
        index: StoredAddress,
    ) -> Result<ChunkedHeader<'_>, FormatError> {
        let record = match self.kind {
            ChunkIndexKind::SingleChunk => self.chunks.first().map(|chunk| {
                [ChunkRecord {
                    address,
                    stored_size: chunk.stored_size(),
                    filter_mask: chunk.filter_mask(),
                }]
            }),
            ChunkIndexKind::ExtensibleArray
            | ChunkIndexKind::FixedArray
            | ChunkIndexKind::Unallocated(_) => None,
        };
        self.header(
            record.as_ref().map_or(&[], <[ChunkRecord; 1]>::as_slice),
            Some(index),
        )
    }

    /// Writes retained encoded chunks in payload order.
    ///
    /// The caller positions `sink` at the payload start. Borrows each chunk's encoded bytes.
    ///
    /// # Errors
    ///
    /// Returns the first error from [`ByteSink::put`].
    pub(crate) fn emit_payload<S: ByteSink>(&self, sink: &mut S) -> Result<(), S::Error> {
        self.chunks
            .iter()
            .try_for_each(|chunk| sink.put(chunk.bytes()))
    }

    /// Returns object-header messages with an undefined array index address.
    ///
    /// Returns [`None`] for single-chunk and allocated array layouts. The writer clones the
    /// prepared filter-pipeline message.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::header`].
    #[cfg(feature = "std")]
    pub(crate) fn unallocated_header(&self) -> Result<Option<ChunkedHeader<'_>>, FormatError> {
        if !matches!(self.kind, ChunkIndexKind::Unallocated(_)) {
            return Ok(None);
        }
        self.header(&[], None).map(Some)
    }

    /// Returns array geometry with ascending occupied-slot assignments.
    ///
    /// Returns [`None`] for unallocated and single-chunk layouts. Ordered assignments are borrowed.
    /// Otherwise, the writer copies and sorts the assignments.
    pub(crate) fn array_geometry(&self) -> Option<ChunkArrayGeometry<'_>> {
        let Self {
            widths: _,
            chunks: _,
            chunk_dims_u32: _,
            element_size: _,
            chunk_bytes,
            flags: _,
            has_filters,
            kind,
            slot_of_chunk,
            index_slots,
            pipeline_message: _,
        } = self;
        Some(ChunkArrayGeometry::new(
            self.widths,
            kind.array_kind()?,
            slot_of_chunk,
            *index_slots,
            u64::from(*chunk_bytes),
            *has_filters,
        ))
    }

    /// Returns object-header messages for the assigned stored addresses.
    ///
    /// The writer uses `index` for allocated array layouts and the first of `records` for a
    /// single-chunk layout. The filter-pipeline message is cloned from the prepared set.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ChunkIndexKind::build_layout`].
    pub(crate) fn header(
        &self,
        records: &[ChunkRecord],
        index: Option<StoredAddress>,
    ) -> Result<ChunkedHeader<'_>, FormatError> {
        Ok(ChunkedHeader {
            layout: chunk_index_layout(self, records, index)?,
            pipeline_message: self.pipeline_message.clone(),
        })
    }

    /// Computes the chunk payload length and object-header messages at `address`.
    ///
    /// For array layouts, the index address is immediately after the payload. The returned length
    /// excludes the index. Uses scalar address arithmetic to size the payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a chunk extends past [`u64::MAX`], or
    /// [`FormatError::Internal`] if the payload ends before `address`. Propagates errors from
    /// [`Self::header_at`].
    pub(crate) fn measure_payload_at(
        &self,
        address: StoredAddress,
    ) -> Result<(u64, ChunkedHeader<'_>), FormatError> {
        let index = self.payload_end_at(address)?;
        let length = index.checked_distance_from(address).ok_or_else(|| {
            FormatError::Internal("chunk payload ends before its allocation".into())
        })?;
        Ok((length, self.header_at(address, index)?))
    }

    /// Returns scalar index geometry for an array containing no stored chunks.
    ///
    /// Returns [`None`] for unallocated and single-chunk layouts, or if the set holds chunks
    /// or chunk-slot assignments.
    pub(crate) fn empty_index(&self) -> Option<EmptyChunkIndex> {
        let Self {
            widths,
            chunks,
            chunk_dims_u32: _,
            element_size: _,
            chunk_bytes,
            flags: _,
            has_filters,
            kind,
            slot_of_chunk,
            index_slots,
            pipeline_message: _,
        } = self;
        if !chunks.is_empty() || !slot_of_chunk.is_empty() {
            return None;
        }
        Some(EmptyChunkIndex {
            widths: *widths,
            kind: kind.array_kind()?,
            chunk_bytes: u64::from(*chunk_bytes),
            slots: *index_slots,
            has_filters: *has_filters,
        })
    }

    /// Returns the logical slot view for chunk records at their assigned stored addresses.
    ///
    /// The view borrows `written_chunks`. A scattered-slot lookup table is allocated only when
    /// the records do not fill the logical span in order.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IndexSlots::new`].
    pub(crate) fn index_slots<'a>(
        &self,
        written_chunks: &'a [ChunkRecord],
    ) -> Result<IndexSlots<'a>, FormatError> {
        IndexSlots::new(written_chunks, &self.slot_of_chunk, self.index_slots)
    }
}

/// Address-independent array geometry and ordered occupied-slot assignments.
///
/// The writer obtains this geometry from [`CompressedChunkSet::array_geometry`] or
/// [`VerbatimChunks::array_geometry`] and assigns chunk addresses separately.
pub(crate) struct ChunkArrayGeometry<'a> {
    pub(crate) widths: FormatWidths,
    /// The array representation selected from the maximum chunk grid.
    pub(crate) kind: ChunkArrayKind,
    /// Occupied logical slots in ascending order.
    pub(crate) occupied: Cow<'a, [u64]>,
    /// The logical slot span, including unallocated slots.
    pub(crate) slots: u64,
    /// The unfiltered byte length of a full chunk.
    pub(crate) chunk_bytes: u64,
    /// Whether records include stored sizes and filter masks.
    pub(crate) filtered: bool,
}

impl<'a> ChunkArrayGeometry<'a> {
    /// Borrows ordered slot assignments or sorts an owned copy.
    fn new(
        widths: FormatWidths,
        kind: ChunkArrayKind,
        occupied: &'a [u64],
        slots: u64,
        chunk_bytes: u64,
        filtered: bool,
    ) -> Self {
        let occupied = if occupied.windows(2).all(|pair| pair[0] <= pair[1]) {
            Cow::Borrowed(occupied)
        } else {
            let mut slots = occupied.to_vec();
            slots.sort_unstable();
            Cow::Owned(slots)
        };
        Self {
            widths,
            kind,
            occupied,
            slots,
            chunk_bytes,
            filtered,
        }
    }
}

/// The scalar geometry of a chunk array containing no stored chunks.
#[derive(Clone, Copy)]
pub(crate) struct EmptyChunkIndex {
    widths: FormatWidths,
    kind: ChunkArrayKind,
    /// The unfiltered byte length of a full chunk.
    chunk_bytes: u64,
    /// The logical index span, including unallocated slots.
    slots: u64,
    /// Whether index records include stored sizes and filter masks.
    has_filters: bool,
}

impl EmptyChunkIndex {
    /// Records scalar geometry for an array index with no stored chunks.
    pub(crate) fn new(
        widths: FormatWidths,
        kind: ChunkArrayKind,
        chunk_bytes: u64,
        slots: u64,
        has_filters: bool,
    ) -> Self {
        Self {
            widths,
            kind,
            chunk_bytes,
            slots,
            has_filters,
        }
    }

    /// Computes the index length using the writer's address and length widths.
    ///
    /// # Errors
    ///
    /// Propagates slot, geometry, and length errors from [`IndexSlots::new`] and
    /// [`chunk_index_len`].
    pub(crate) fn length(self) -> Result<u64, FormatError> {
        chunk_index_len(
            self.kind,
            &IndexSlots::new(&[], &[], self.slots)?,
            self.chunk_bytes,
            self.widths.offsets,
            self.widths.lengths,
            self.has_filters,
        )
    }

    /// Returns array geometry with no occupied slots.
    pub(crate) fn geometry(self) -> ChunkArrayGeometry<'static> {
        let Self {
            widths,
            kind,
            chunk_bytes,
            slots,
            has_filters,
        } = self;
        ChunkArrayGeometry {
            widths,
            kind,
            occupied: Cow::Borrowed(&[]),
            slots,
            chunk_bytes,
            filtered: has_filters,
        }
    }

    /// Serializes the empty array index at its assigned stored address.
    ///
    /// # Errors
    ///
    /// Propagates chunk-index slot and array serialization errors.
    pub(crate) fn build_at(self, address: StoredAddress) -> Result<Vec<u8>, FormatError> {
        ArrayMeasure::Empty(self).build_at(&IndexSlots::new(&[], &[], self.slots)?, address)
    }

    /// Serializes empty array blocks at consecutive stored addresses.
    ///
    /// Calls `emit` for each complete block, stopping at the first error. A failure can leave
    /// partial output.
    ///
    /// # Errors
    ///
    /// Propagates slot errors from [`IndexSlots::new`] and planning, encoding, and callback errors
    /// from [`ArrayMeasure::write_consecutive`].
    pub(crate) fn write_at<E>(
        self,
        address: StoredAddress,
        emit: impl FnMut(StoredAddress, &[u8]) -> Result<(), E>,
    ) -> Result<(), EmissionError<E>> {
        ArrayMeasure::Empty(self).write_consecutive(
            &IndexSlots::new(&[], &[], self.slots)?,
            address,
            emit,
        )
    }

    /// Serializes empty array blocks at individually assigned stored addresses.
    ///
    /// The caller supplies addresses in [`ArrayMeasure::visit_blocks`] order. Calls `emit` for
    /// each complete block, stopping at the first error. A failure can leave partial output.
    ///
    /// # Errors
    ///
    /// Returns slot errors from [`IndexSlots::new`] and planning, placement, encoding, and
    /// callback errors from [`ArrayMeasure::write_at`].
    #[cfg(feature = "std")]
    pub(crate) fn write_blocks_at<E>(
        self,
        addresses: &[StoredAddress],
        emit: impl FnMut(StoredAddress, &[u8]) -> Result<(), E>,
    ) -> Result<(), EmissionError<E>> {
        ArrayMeasure::Empty(self).write_at(&IndexSlots::new(&[], &[], self.slots)?, addresses, emit)
    }
}

/// Builds layout and pipeline messages for object-header sizing from dataset metadata.
///
/// The layout is for sizing, with the same encoded length as the final layout. The pipeline
/// message stores the final filter parameters.
///
/// # Errors
///
/// Propagates errors from [`ChunkOptions::build_pipeline`].
///
/// Returns [`FormatError::ChunkedReadError`] if the chunk-index geometry is unsupported or
/// exceeds the writer's index limits, or [`FormatError::InvalidChunkGeometry`] if a chunk exceeds
/// [`u32::MAX`] bytes or the layout has too many dimensions.
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension exceeds
/// [`u32::MAX`], or [`FormatError::ValueTooLargeForPlatform`] if an element size or chunk count
/// exceeds [`usize::MAX`].
pub(crate) fn measure_chunked_header(
    widths: FormatWidths,
    options: &ChunkOptions,
    shape: &[u64],
    ctx: ChunkContext<'_>,
    maxshape: Option<&[MaxExtent]>,
    fill: FillPattern<'_>,
    allocation: StorageAllocation,
) -> Result<ChunkedHeader<'static>, FormatError> {
    let pipeline = options.build_pipeline(&ctx, fill)?;
    let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
    let chunk_bytes = LogicalChunkSize::bounded(ctx.chunk_dims, element_size)?.to_u64();
    let (kind, _, _) = plan_index_slots(
        widths,
        shape,
        ctx.chunk_dims,
        maxshape,
        chunk_bytes,
        pipeline.is_some(),
        allocation,
    )?;
    let chunk_dims = ctx
        .chunk_dims
        .iter()
        .map(|&dimension| dimension.narrow())
        .collect::<Result<Vec<u32>, _>>()?;
    Ok(ChunkedHeader {
        layout: kind.build_layout(
            widths,
            options.layout_flags(),
            Cow::Owned(chunk_dims),
            element_size,
            &[ChunkRecord {
                address: StoredAddress::new(0),
                stored_size: 0,
                filter_mask: 0,
            }],
            Some(StoredAddress::new(0)),
            pipeline.is_some(),
        )?,
        pipeline_message: pipeline.as_ref().map(FilterPipeline::to_bytes),
    })
}

/// Splits `raw_data` into chunks and encodes each one for storage, the dataset's only pass of the
/// filter pipeline.
///
/// A partial edge chunk is stored as its data where [`ChunkOptions::partial_edge_filtering`] holds
/// [`PartialEdgeFiltering::Skip`]. [`plan_chunked_at`] assigns consecutive addresses without
/// encoding the chunks again. An unallocated dataset has no chunks.
///
/// `fill` is the configured fill value used in filter parameters. The writer initializes partial
/// edge chunks with zeros under [`FillTime::Never`] and with `fill` under the other policies
/// before copying available elements.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the chunk index of the geometry is unsupported or
/// exceeds the writer's index limits. Returns [`FormatError::InvalidChunkGeometry`] if a chunk
/// is larger than [`u32::MAX`] bytes, including a chunk of an unallocated dataset. Returns the
/// errors of [`ChunkOptions::build_pipeline`] for the filters, and of
/// [`PreparedChunk::encode_dataset`] for the chunks.
#[cfg(any(test, doc))]
pub(crate) fn compress_chunks(
    widths: FormatWidths,
    raw_data: &[u8],
    shape: &[u64],
    ctx: ChunkContext<'_>,
    options: &ChunkOptions,
    maxshape: Option<&[MaxExtent]>,
    fill: FillPattern<'_>,
    fill_time: FillTime,
    allocation: StorageAllocation,
) -> Result<CompressedChunkSet, FormatError> {
    let index = PlannedChunkIndex::plan(
        widths,
        shape,
        ctx.chunk_dims,
        ctx.element_size,
        maxshape,
        options.has_filters(allocation),
        allocation,
    )?;
    let payload = options.encode_payload(ctx, shape, fill, fill_time, allocation, raw_data)?;
    CompressedChunkSet::from_prepared(index, payload)
}

/// Plans the indexing type, each chunk's element slot in dense grid order, and the index span.
///
/// With [`StorageAllocation::Unallocated`], the plan contains no chunks. Fixed-grid datasets and
/// zero-element unlimited datasets have no index allocation. A nonempty unlimited dataset has
/// an empty Extensible Array index.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the index exceeds its addressable capacity or the
/// unused-element byte budget. Propagates chunk-grid and platform-size conversion errors.
pub(crate) fn plan_index_slots(
    widths: FormatWidths,
    shape: &[u64],
    chunk_dims: &[u64],
    maxshape: Option<&[MaxExtent]>,
    chunk_bytes: u64,
    has_filters: bool,
    allocation: StorageAllocation,
) -> Result<(ChunkIndexKind, Vec<u64>, u64), FormatError> {
    let grid = index_grid(shape, chunk_dims, maxshape)?;
    let counts: Vec<u64> = shape
        .iter()
        .zip(chunk_dims)
        .map(|(d, c)| d.div_ceil(*c))
        .collect();
    // The grid the shape implies, or none of it.
    //
    // Note what this does to the two *budget* refusals further down. Both are
    // driven by the slots the index spans, an unallocated dataset's index spans
    // none, and so neither can fire for one however wide its maximum shape --
    // measured, on a maximum shape that is refused outright once a single chunk
    // is written. That is the intent rather than a gap: the index costs nothing
    // until something is stored, and refusing to repack a file the reference
    // library wrote happily would be the worse answer. The budgets apply again
    // at the first chunk. The geometry `index_grid` itself refuses is a separate
    // matter and is unaffected -- it never sees the count.
    let num_chunks = match allocation {
        StorageAllocation::Allocated => counts.iter().product::<u64>().to_usize()?,
        StorageAllocation::Unallocated => 0,
    };
    let kind = if allocation == StorageAllocation::Unallocated
        && shape.contains(&0)
        && grid.slots().is_none()
    {
        ChunkIndexKind::Unallocated(ChunkArrayKind::ExtensibleArray)
    } else {
        chunk_index_kind(&grid, num_chunks)
    };

    let mut slot_of_chunk = Vec::with_capacity(num_chunks);
    let mut coords = vec![0u64; shape.len()];
    for dense in 0..num_chunks {
        let mut remaining = dense as u64;
        for d in (0..shape.len()).rev() {
            coords[d] = remaining % counts[d];
            remaining /= counts[d];
        }
        slot_of_chunk.push(grid.slot_of(&coords)?);
    }

    // A Fixed Array declares a slot for every chunk the maximum shape allows;
    // an Extensible Array only has to reach the last one written, and grows from
    // there as the dataset does. A layout with no positional index spans no
    // slots at all: the single-chunk layout carries its address in the layout
    // message, and an unallocated one has no address to carry.
    let index_slots = match kind {
        ChunkIndexKind::Unallocated(_) | ChunkIndexKind::SingleChunk => 0,
        ChunkIndexKind::FixedArray => grid.slots().ok_or_else(|| {
            FormatError::ChunkedReadError(
                "a Fixed Array cannot index an unlimited dimension".into(),
            )
        })?,
        _ => slot_of_chunk.iter().max().map_or(0, |s| s + 1),
    };
    // What the index will actually emit for slots that hold nothing. For a Fixed
    // Array that is every slot but the chunks'; for an Extensible Array it is the
    // slack inside the blocks the chunks land in, since the others are not
    // written at all — so this has to come from the layout rather than from the
    // span, which for a sparse array overstates it by orders of magnitude.
    // Sorted already unless the rotation scattered them, which only an
    // Extensible Array past its first dimension does — so the ordinary write
    // borrows the plan instead of copying it.
    let scratch: Vec<u64> = if slot_of_chunk.windows(2).all(|w| w[0] <= w[1]) {
        Vec::new()
    } else {
        let mut v = slot_of_chunk.clone();
        v.sort_unstable();
        v
    };
    let sorted_slots: &[u64] = if scratch.is_empty() {
        &slot_of_chunk
    } else {
        &scratch
    };
    let encoding = hdf5_pure_format::__private::ChunkElementEncoding::for_chunks(
        chunk_bytes,
        widths.offsets,
        has_filters,
    );
    let allocated = match kind {
        ChunkIndexKind::Unallocated(_) | ChunkIndexKind::SingleChunk => 0,
        ChunkIndexKind::FixedArray => index_slots,
        ChunkIndexKind::ExtensibleArray => {
            // An Extensible Array with this crate's creation parameters can
            // address only so many slots; a chunk numbered past the last block
            // lands in no block at all, and the writer would drop it silently
            // while the reference library fails the read ("ring type mismatch
            // occurred for cache entry"). Refused here rather than left to the
            // byte budget, which no longer covers it now that an empty block
            // costs nothing (issue #299).
            let capacity = hdf5_pure_format::__private::extensible_array_capacity();
            if index_slots > capacity {
                return Err(FormatError::ChunkedReadError(format!(
                    "this shape and maximum shape number a chunk at element {} of the chunk \
                     index, past the {capacity} an extensible array can address; the chunk would \
                     be dropped. Chunk the dimensions the dataset does not grow along more \
                     coarsely, or give them a smaller maximum",
                    index_slots - 1,
                )));
            }
            hdf5_pure_format::__private::extensible_array_layout(
                SlotOccupancy::Slots(sorted_slots),
                index_slots,
                chunk_bytes,
                widths.offsets,
                widths.lengths,
                has_filters,
            )?
            .stats
            .nelmts
        }
    };
    let unused_bytes = allocated
        .saturating_sub(num_chunks as u64)
        .saturating_mul(encoding.element_size() as u64);
    if unused_bytes > MAX_UNUSED_INDEX_BYTES {
        return Err(unused_index_error(
            widths,
            maxshape,
            allocated,
            num_chunks,
            unused_bytes,
        ));
    }
    Ok((kind, slot_of_chunk, index_slots))
}

/// Returns the error for a chunk index whose unused bytes exceed [`MAX_UNUSED_INDEX_BYTES`].
///
/// Where `maxshape` holds the largest length of a 2- or 4-byte length width, the maximum an
/// unlimited dimension is stored as, the message includes that maximum and the option of
/// eight-byte lengths.
fn unused_index_error(
    widths: FormatWidths,
    maxshape: Option<&[MaxExtent]>,
    allocated: u64,
    num_chunks: usize,
    unused_bytes: u64,
) -> FormatError {
    if let MaxExtent::Fixed(width_maximum) =
        hdf5_pure_format::__private::stored_max_extent(widths.lengths, MaxExtent::Unlimited)
        && maxshape.is_some_and(|maxshape| maxshape.contains(&MaxExtent::Fixed(width_maximum)))
    {
        return FormatError::ChunkedReadError(format!(
            "at {}-byte lengths a maximum of {width_maximum}, the largest length the file \
             holds and the one an unlimited dimension is stored as, needs a chunk index holding \
             {allocated} elements for {num_chunks} chunk(s) at this chunk shape, so \
             {unused_bytes} bytes of it describe no chunk, past the {MAX_UNUSED_INDEX_BYTES} \
             this writer will emit. Chunk the dimensions with that maximum more coarsely, or \
             select eight-byte lengths for a dimension declared unlimited",
            widths.lengths.get(),
        ));
    }
    FormatError::ChunkedReadError(format!(
        "this shape and maximum shape need a chunk index holding {allocated} elements for \
         {num_chunks} chunk(s), so {unused_bytes} bytes of it describe no chunk, past the \
         {MAX_UNUSED_INDEX_BYTES} this writer will emit. The unused elements come from the \
         maximum shape exceeding the shape in a dimension other than the one the dataset \
         grows along — chunk those dimensions more coarsely, or declare no maximum for them"
    ))
}

/// The chunk grid a written dataset's index numbers its slots over.
///
/// The read side builds the same grid from the dataspace it parsed in `chunk_index::traversal`.
/// This is the writer's half of the same rule, picking the same [`GridOrder`] from whether the
/// maximum shape includes an unlimited dimension.
fn index_grid(
    shape: &[u64],
    chunk_dims: &[u64],
    maxshape: Option<&[MaxExtent]>,
) -> Result<ChunkGrid, FormatError> {
    let order = if maxshape.is_some_and(|ms| ms.contains(&MaxExtent::Unlimited)) {
        GridOrder::UnlimitedFirst
    } else {
        GridOrder::RowMajor
    };
    ChunkGrid::new(chunk_dims, shape, maxshape, order)
}

/// Assigns consecutive stored addresses to the chunks and returns the following index address.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a chunk extends past [`u64::MAX`].
fn plan_chunk_slots(
    set: &CompressedChunkSet,
    data_address: StoredAddress,
) -> Result<(Vec<ChunkRecord>, StoredAddress), FormatError> {
    let mut cursor = data_address;
    let mut written_chunks = Vec::with_capacity(set.chunks.len());
    for chunk in &set.chunks {
        written_chunks.push(ChunkRecord {
            address: cursor,
            stored_size: chunk.stored_size(),
            filter_mask: chunk.filter_mask(),
        });
        cursor = StoredAddress::new(cursor.get().checked_add(chunk.stored_size()).ok_or(
            FormatError::OffsetOverflow {
                offset: cursor.get(),
                length: chunk.stored_size(),
            },
        )?);
    }
    Ok((written_chunks, cursor))
}

/// Build the chunk index that follows a chunk set's data at `index_address`,
/// returning the index bytes — empty for the single-chunk layout, whose chunk
/// address lives in the layout message instead — and the v4 data-layout message
/// naming it.
///
/// Every address either one embeds sits in a fixed-width field, so the returned
/// bytes have the same *length* for every `index_address` — which is what lets
/// the writer size an object header in one pass and emit it in a later one, and
/// what makes the length [`chunk_index_len`] derives valid at any address.
/// [`chunked_data_len`] takes that derived length rather than calling this, so a
/// caller sizing a dataset before its address is chosen builds nothing.
fn chunk_index_bytes<'a>(
    set: &'a CompressedChunkSet,
    written_chunks: &[ChunkRecord],
    index_address: StoredAddress,
) -> Result<(Vec<u8>, ChunkedLayout<'a>), FormatError> {
    let index = match set.empty_index() {
        Some(index) => index.build_at(index_address)?,
        None => match set.kind.array_kind() {
            Some(kind) => kind.build_at(
                set.widths,
                &set.index_slots(written_chunks)?,
                u64::from(set.chunk_bytes),
                set.has_filters,
                index_address,
            )?,
            None => Vec::new(),
        },
    };
    Ok((
        index,
        chunk_index_layout(set, written_chunks, Some(index_address))?,
    ))
}

/// The data-layout message for `set`'s index at `index_address`.
///
/// Split out of [`chunk_index_bytes`] because sizing an object header needs the
/// message and not the index: the message names the index's address, which is
/// known before a byte of it is built. Building one to size the other is the
/// defect issues #265 and #275 removed a level up, and this is the same one a
/// level down.
fn chunk_index_layout<'a>(
    set: &'a CompressedChunkSet,
    written_chunks: &[ChunkRecord],
    index_address: Option<StoredAddress>,
) -> Result<ChunkedLayout<'a>, FormatError> {
    set.kind.build_layout(
        set.widths,
        set.flags,
        Cow::Borrowed(&set.chunk_dims_u32),
        set.element_size.narrow()?,
        written_chunks,
        index_address,
        set.has_filters,
    )
}

/// Returns the chunked data-region length before a placement address is chosen.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the region length exceeds [`u64::MAX`]. Propagates
/// chunk-index slot errors.
pub(crate) fn chunked_data_len(set: &CompressedChunkSet) -> Result<u64, FormatError> {
    let data_address = StoredAddress::new(0);
    let (written_chunks, index_address) = plan_chunk_slots(set, data_address)?;
    chunked_region_len(set, &written_chunks, data_address, index_address)
}

/// A borrowed chunk set with finalized index bytes and object-header messages.
///
/// Chunk payloads and layout dimensions are borrowed from the matching [`CompressedChunkSet`]. The
/// index and optional filter-pipeline buffers are owned. The caller writes the emitted slices
/// consecutively at the stored address passed to [`plan_chunked_at`].
pub(crate) struct ChunkedPlan<'a> {
    /// The retained chunk set whose records match the encoded index.
    set: &'a CompressedChunkSet,
    /// The index bytes emitted after the encoded chunks.
    index: Vec<u8>,
    /// The total length of the encoded chunks and index.
    pub data_len: u64,
    /// The checked version 4 chunked data layout.
    pub layout: ChunkedLayout<'a>,
    /// The filter-pipeline message, if the dataset has one.
    pub pipeline_message: Option<Vec<u8>>,
}

impl<'a> ChunkedPlan<'a> {
    /// Returns the object-header messages after releasing the encoded index buffer.
    pub(crate) fn into_header(self) -> ChunkedHeader<'a> {
        let Self {
            set: _,
            index: _,
            data_len: _,
            layout,
            pipeline_message,
        } = self;
        ChunkedHeader {
            layout,
            pipeline_message,
        }
    }

    /// Passes each retained chunk slice and the final index to `emit` in storage order.
    ///
    /// The final index slice is passed even when empty. Stops at the first callback error, which
    /// can leave partial output. Payload encoding and index construction precede this call.
    ///
    /// # Errors
    ///
    /// Returns the first error from `emit`.
    pub(crate) fn emit<E>(&self, mut emit: impl FnMut(&[u8]) -> Result<(), E>) -> Result<(), E> {
        for chunk in &self.set.chunks {
            emit(chunk.bytes())?;
        }
        emit(&self.index)
    }
}

/// Finalizes chunk addresses, index bytes, and object-header messages at `data_address`.
///
/// Borrows encoded payloads from `set` and constructs the index and header buffers. Chunk records
/// and slot lookup storage are temporary planning allocations.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a chunk or the index extends past [`u64::MAX`].
/// Propagates chunk-index and layout serialization errors.
pub(crate) fn plan_chunked_at(
    set: &CompressedChunkSet,
    data_address: StoredAddress,
) -> Result<ChunkedPlan<'_>, FormatError> {
    let (written_chunks, index_address) = plan_chunk_slots(set, data_address)?;
    let data_len = chunked_region_len(set, &written_chunks, data_address, index_address)?;
    let (index, layout) = chunk_index_bytes(set, &written_chunks, index_address)?;
    Ok(ChunkedPlan {
        set,
        index,
        data_len,
        layout,
        pipeline_message: set.pipeline_message.clone(),
    })
}

/// Writes retained encoded chunks followed by the finalized chunk index.
///
/// The caller positions `sink` at the region's start.
///
/// # Errors
///
/// Returns [`EmissionError::Sink`] with the error from [`ByteSink::put`] if a write fails.
#[cfg(test)]
pub(crate) fn emit_chunked_data<S: ByteSink>(
    sink: &mut S,
    plan: &ChunkedPlan<'_>,
) -> Result<(), EmissionError<S::Error>> {
    plan.emit(|bytes| sink.put(bytes))
        .map_err(EmissionError::Sink)
}

/// Returns the length from `data_address` through the end of the chunk index.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the index extends past [`u64::MAX`]. Returns
/// [`FormatError::Internal`] if the region ends before `data_address`. Propagates chunk-index
/// slot errors.
fn chunked_region_len(
    set: &CompressedChunkSet,
    written_chunks: &[ChunkRecord],
    data_address: StoredAddress,
    index_address: StoredAddress,
) -> Result<u64, FormatError> {
    let index_len = match set.kind.array_kind() {
        Some(array) => chunk_index_len(
            array,
            &set.index_slots(written_chunks)?,
            u64::from(set.chunk_bytes),
            set.widths.offsets,
            set.widths.lengths,
            set.has_filters,
        )?,
        None => 0,
    };
    let end = index_address
        .get()
        .checked_add(index_len)
        .ok_or(FormatError::OffsetOverflow {
            offset: index_address.get(),
            length: index_len,
        })?;
    end.checked_sub(data_address.get()).ok_or_else(|| {
        FormatError::Internal("a chunked region ends before its data address".into())
    })
}

/// Computes a chunked region's length and object-header messages without serializing its index.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a chunk or the index extends past [`u64::MAX`].
/// Propagates chunk-index slot and layout serialization errors.
pub(crate) fn measure_chunked_at(
    set: &CompressedChunkSet,
    data_address: StoredAddress,
) -> Result<ChunkedMeasure<'_>, FormatError> {
    let (written_chunks, index_address) = plan_chunk_slots(set, data_address)?;
    let data_len = chunked_region_len(set, &written_chunks, data_address, index_address)?;
    Ok(ChunkedMeasure {
        data_len,
        layout: chunk_index_layout(set, &written_chunks, Some(index_address))?,
        pipeline_message: set.pipeline_message.clone(),
    })
}

/// A chunked region's measured length and object-header messages.
pub(crate) struct ChunkedMeasure<'a> {
    /// Bytes the data region will occupy.
    pub data_len: u64,
    /// The checked version 4 chunked data layout.
    pub layout: ChunkedLayout<'a>,
    /// The filter-pipeline message, if the dataset has one.
    pub pipeline_message: Option<Vec<u8>>,
}

/// Checked layout and optional filter-pipeline message for a chunked dataset's object header.
pub(crate) struct ChunkedHeader<'a> {
    /// The checked version 4 chunked data layout.
    pub layout: ChunkedLayout<'a>,
    /// The encoded Filter Pipeline message, if configured.
    pub pipeline_message: Option<Vec<u8>>,
}

/// Materializes a test fixture's encoded chunks and index in one contiguous buffer.
///
/// Uses [`plan_chunked_at`] and [`emit_chunked_data`] at `data_address`.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if the region length exceeds [`usize::MAX`].
/// Propagates the errors of [`plan_chunked_at`].
#[cfg(test)]
pub(crate) fn assemble_chunked_at(
    set: &CompressedChunkSet,
    data_address: StoredAddress,
) -> Result<ChunkedDataResult, FormatError> {
    let plan = plan_chunked_at(set, data_address)?;
    let mut data_buf = Vec::with_capacity(plan.data_len.to_usize()?);
    emit_chunked_data(&mut data_buf, &plan).map_err(EmissionError::into_format)?;
    let ChunkedHeader {
        layout,
        pipeline_message,
    } = plan.into_header();
    Ok(ChunkedDataResult {
        data_bytes: data_buf,
        layout_message: layout.to_bytes(),
        pipeline_message,
    })
}

/// Builds a chunked dataset's data region at `data_address`, with an optional
/// maximum shape.
///
/// Convenience composition of [`compress_chunks`] + [`assemble_chunked_at`] for
/// tests that build a single chunked dataset at a known address. Encodes the chunks once and
/// buffers their bytes together with the index.
///
/// `ctx` carries chunk_dims, element_size, and (for type-aware filters like
/// ZFP) the scalar element type. Build it via [`crate::filters::chunk_context_from_datatype`]
/// when a `Datatype` is in scope.
#[cfg(test)]
pub fn build_chunked_data_at_ext(
    raw_data: &[u8],
    shape: &[u64],
    ctx: ChunkContext<'_>,
    options: &ChunkOptions,
    data_address: StoredAddress,
    maxshape: Option<&[MaxExtent]>,
    fill: FillPattern<'_>,
) -> Result<ChunkedDataResult, FormatError> {
    let set = compress_chunks(
        crate::file_writer::WIDTHS,
        raw_data,
        shape,
        ctx,
        options,
        maxshape,
        fill,
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )?;
    assemble_chunked_at(&set, data_address)
}

/// Per-chunk metadata in dense row-major grid order — enough to compute the
/// destination layout (chunk addresses and index structures) *without* the
/// chunk bytes. `compressed_size` is the exact byte count the
/// matching [`ChunkProvider::chunk_bytes`] call must return.
#[derive(Debug, Clone)]
pub(crate) struct ChunkMeta {
    /// Compressed on-disk size of this chunk, in bytes.
    pub(crate) compressed_size: u64,
    /// The chunk's filter mask from the source index, carried through verbatim.
    pub(crate) filter_mask: u32,
}

/// Supplies stored chunks or contiguous data blocks on demand.
///
/// Chunked emitters request bytes in dense chunk-grid order. For contiguous data produced with
/// [`with_produced_data`](crate::type_builders::DatasetBuilder::with_produced_data),
/// the emitter requests consecutive blocks.
///
/// The emitter reuses one scratch buffer. Provider-owned payloads and source caches have separate
/// storage.
///
/// `Send + Sync` preserves the auto traits of a
/// [`DatasetBuilder`](crate::type_builders::DatasetBuilder) holding a boxed provider.
pub(crate) trait ChunkProvider: Send + Sync {
    /// Appends block `index` to the empty scratch buffer `out`.
    ///
    /// For chunked emission, `index` is a dense grid position and the returned length must equal
    /// the matching [`ChunkMeta::compressed_size`]. For contiguous produced data, `index` is a
    /// consecutive block number and the length must be the smaller of the declared block size and
    /// the remaining byte count.
    ///
    /// The writer passes the same buffer on each call. Implementations can retain its capacity by
    /// appending bytes.
    ///
    /// # Errors
    ///
    /// Returns the provider's [`FormatError`] if the bytes cannot be supplied.
    fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError>;
}

/// Sequential output for buffered and streaming file assembly.
///
/// Writes and padding return the sink's associated error. Capacity reservation returns a
/// [`FormatError`] independently of the output error type. The buffered [`Vec<u8>`] implementation
/// uses [`Infallible`] for writes and padding.
pub(crate) trait ByteSink {
    /// The error from writing bytes or padding.
    type Error;
    /// Appends `bytes` to the output.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if writing the bytes fails.
    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
    /// Appends `n` zero bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if writing the padding fails.
    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error>;
    /// Returns the current physical position within the output image.
    fn position(&self) -> PhysicalAddress;

    /// Returns the byte distance from the current position to `end`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `end` precedes the current position.
    fn remaining_to(&self, end: PhysicalAddress) -> Result<ByteLength, FormatError> {
        end.checked_distance_from(self.position())
            .map(ByteLength::new)
            .ok_or_else(|| {
                FormatError::Internal("output padding ends before the sink position".into())
            })
    }
    /// Reserves capacity for additional output bytes when supported by the sink.
    ///
    /// Buffered sinks narrow the count when reserving memory. Streaming sinks may ignore it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if a buffered sink cannot represent the
    /// capacity as [`usize`].
    ///
    /// # Panics
    ///
    /// A buffered sink may panic if its capacity would exceed [`isize::MAX`].
    fn reserve(&mut self, _additional: ByteLength) -> Result<(), FormatError> {
        Ok(())
    }
}

impl ByteSink for Vec<u8> {
    type Error = Infallible;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.extend_from_slice(bytes);
        Ok(())
    }
    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
        self.resize(self.len() + n, 0u8);
        Ok(())
    }
    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.len().to_u64())
    }
    fn reserve(&mut self, additional: ByteLength) -> Result<(), FormatError> {
        Vec::reserve(self, additional.to_usize()?);
        Ok(())
    }
}

/// Prepared records and index geometry for existing encoded chunks.
///
/// The writer copies chunk metadata into owned records, retaining logical slot assignments and
/// a borrowed filter pipeline. Payload bytes are supplied separately through [`ChunkProvider`].
pub(crate) struct VerbatimChunks<'a> {
    widths: FormatWidths,
    records: Vec<ChunkRecord>,
    data_address: StoredAddress,
    chunk_dims: Vec<u32>,
    element_size: NonZeroUsize,
    flags: ChunkedLayoutFlags,
    pipeline_message: Option<&'a [u8]>,
    kind: ChunkIndexKind,
    /// Logical slots in input metadata order.
    slot_of_chunk: Vec<u64>,
    /// The logical slot span, including unallocated positions.
    index_slots: u64,
    chunk_bytes: u64,
    payload_len: u64,
}

impl<'a> VerbatimChunks<'a> {
    /// Prepares contiguous chunk records and index geometry at `data_address`.
    ///
    /// `meta` follows dense chunk-grid order. The writer borrows `pipeline_message` and stores
    /// chunk dimensions narrowed to [`u32`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `meta` is empty, its length differs from the
    /// grid, or a filtered stored size exceeds its index field. Returns
    /// [`FormatError::OffsetOverflow`] if the payload size or stored exclusive end exceeds
    /// [`u64::MAX`], or [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension does
    /// not fit [`u32`]. Returns grid and capacity errors from [`plan_index_slots`].
    pub(crate) fn new(
        widths: FormatWidths,
        meta: &[ChunkMeta],
        shape: &[u64],
        chunk_dims: &[u64],
        element_size: NonZeroUsize,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<&'a [u8]>,
        data_address: StoredAddress,
        maxshape: Option<&[MaxExtent]>,
    ) -> Result<Self, FormatError> {
        if meta.is_empty() {
            return Err(FormatError::ChunkedReadError(
                "a verbatim chunked dataset requires at least one chunk".into(),
            ));
        }
        let mut payload_len = 0_u64;
        let mut records = Vec::with_capacity(meta.len());
        for chunk in meta {
            records.push(ChunkRecord {
                address: data_address.checked_add(payload_len)?,
                stored_size: chunk.compressed_size,
                filter_mask: chunk.filter_mask,
            });
            payload_len = payload_len.checked_add(chunk.compressed_size).ok_or(
                FormatError::OffsetOverflow {
                    offset: payload_len,
                    length: chunk.compressed_size,
                },
            )?;
        }
        let chunk_bytes = LogicalChunkSize::full(chunk_dims, element_size)?.get();
        let (kind, slot_of_chunk, index_slots) = plan_index_slots(
            widths,
            shape,
            chunk_dims,
            maxshape,
            chunk_bytes,
            pipeline_message.is_some(),
            StorageAllocation::Allocated,
        )?;
        if slot_of_chunk.len() != meta.len() {
            return Err(FormatError::ChunkedReadError(format!(
                "a verbatim chunked dataset of shape {shape:?} holds {} chunks, not the \
                 {} it was given",
                slot_of_chunk.len(),
                meta.len(),
            )));
        }
        if kind.array_kind().is_some() {
            check_chunks_fit_index(widths, meta, chunk_bytes, pipeline_message.is_some())?;
        }
        let mut dimensions = Vec::with_capacity(chunk_dims.len());
        for &dimension in chunk_dims {
            dimensions.push(dimension.narrow()?);
        }
        data_address.checked_add(payload_len)?;
        Ok(Self {
            widths,
            records,
            data_address,
            chunk_dims: dimensions,
            element_size,
            flags,
            pipeline_message,
            kind,
            slot_of_chunk,
            index_slots,
            chunk_bytes,
            payload_len,
        })
    }

    /// Reassigns contiguous chunk addresses in place.
    ///
    /// The writer retains the record vector's capacity, stored sizes, filter masks, and logical
    /// slot assignments. On error, the payload start and all records remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the new stored exclusive end exceeds
    /// [`u64::MAX`].
    #[cfg(any(feature = "std", test, doc))]
    pub(crate) fn assign_data_address(
        &mut self,
        address: StoredAddress,
    ) -> Result<(), FormatError> {
        address.checked_add(self.payload_len)?;
        let mut cursor = address;
        for record in &mut self.records {
            record.address = cursor;
            cursor = cursor.checked_add(record.stored_size)?;
        }
        self.data_address = address;
        Ok(())
    }

    /// Returns the checked sum of stored chunk sizes, excluding index metadata.
    pub(crate) fn payload_len(&self) -> u64 {
        self.payload_len
    }

    /// Returns the array representation, or [`None`] for a single-chunk layout.
    pub(crate) fn array_kind(&self) -> Option<ChunkArrayKind> {
        self.kind.array_kind()
    }

    /// Returns array geometry for the records, or [`None`] for a single-chunk layout.
    ///
    /// Occupied-slot ordering follows [`ChunkArrayGeometry::new`].
    pub(crate) fn array_geometry(&self) -> Option<ChunkArrayGeometry<'_>> {
        Some(ChunkArrayGeometry::new(
            self.widths,
            self.kind.array_kind()?,
            &self.slot_of_chunk,
            self.index_slots,
            self.chunk_bytes,
            self.pipeline_message.is_some(),
        ))
    }

    /// Returns a borrowed logical-slot view over the prepared records.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IndexSlots::new`].
    pub(crate) fn index_slots(&self) -> Result<IndexSlots<'_>, FormatError> {
        IndexSlots::new(&self.records, &self.slot_of_chunk, self.index_slots)
    }

    /// Builds a [`ChunkedLayout`] for the records and stored index address.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ChunkIndexKind::build_layout`].
    pub(crate) fn build_layout(
        &self,
        index: StoredAddress,
    ) -> Result<ChunkedLayout<'_>, FormatError> {
        self.kind.build_layout(
            self.widths,
            self.flags,
            Cow::Borrowed(&self.chunk_dims),
            self.element_size,
            &self.records,
            Some(index),
            self.pipeline_message.is_some(),
        )
    }

    /// Retains chunk records and logical slots and builds an owned [`ChunkedLayout`] for `index`.
    ///
    /// Moves the record and slot vectors into [`VerbatimPayload`] and moves the chunk dimensions
    /// into the returned layout.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ChunkIndexKind::build_layout`].
    pub(crate) fn into_payload_and_layout(
        self,
        index: StoredAddress,
    ) -> Result<(VerbatimPayload, ChunkedLayout<'static>), FormatError> {
        let Self {
            widths,
            records,
            data_address: _,
            chunk_dims,
            element_size,
            flags,
            pipeline_message,
            kind,
            slot_of_chunk,
            index_slots,
            chunk_bytes: _,
            payload_len,
        } = self;
        let layout = kind.build_layout(
            widths,
            flags,
            Cow::Owned(chunk_dims),
            element_size,
            &records,
            Some(index),
            pipeline_message.is_some(),
        )?;
        Ok((
            VerbatimPayload {
                records,
                slot_of_chunk,
                index_slots,
                length: payload_len,
            },
            layout,
        ))
    }

    /// Streams checked provider output in record order.
    ///
    /// # Errors
    ///
    /// Returns the provider, length, and callback errors of [`visit_verbatim_chunks`].
    #[cfg(feature = "std")]
    pub(crate) fn emit_chunks<E>(
        &self,
        provider: &dyn ChunkProvider,
        emit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), EmissionError<E>> {
        visit_verbatim_chunks(provider, &self.records, emit)
    }

    /// Retains chunk records and logical slots for provider-backed payload emission.
    ///
    /// Moves the record and slot vectors into [`VerbatimPayload`].
    pub(crate) fn into_payload(self) -> VerbatimPayload {
        let Self {
            widths: _,
            records,
            data_address: _,
            chunk_dims: _,
            element_size: _,
            flags: _,
            pipeline_message: _,
            kind: _,
            slot_of_chunk,
            index_slots,
            chunk_bytes: _,
            payload_len,
        } = self;
        VerbatimPayload {
            records,
            slot_of_chunk,
            index_slots,
            length: payload_len,
        }
    }

    /// Plans a contiguous region with its index after the payload.
    ///
    /// The record and slot vectors are moved into [`VerbatimPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the complete region's length or stored exclusive
    /// end exceeds [`u64::MAX`]. Returns index sizing and encoding errors from [`chunk_index_len`],
    /// [`Self::index_slots`], and [`Self::build_layout`].
    pub(crate) fn into_layout(self) -> Result<VerbatimLayout, FormatError> {
        let index_address = self.data_address.checked_add(self.payload_len())?;
        let has_filters = self.pipeline_message.is_some();
        let index = match self.kind.array_kind() {
            Some(array) => Some(VerbatimIndexPlan {
                widths: self.widths,
                kind: array,
                address: index_address,
                has_filters,
                chunk_bytes: self.chunk_bytes,
                len: chunk_index_len(
                    array,
                    &self.index_slots()?,
                    self.chunk_bytes,
                    self.widths.offsets,
                    self.widths.lengths,
                    has_filters,
                )?,
            }),
            None => None,
        };
        let total_len = self
            .payload_len
            .checked_add(index.as_ref().map_or(0, |index| index.len))
            .ok_or(FormatError::OffsetOverflow {
                offset: self.payload_len,
                length: index.as_ref().map_or(0, |index| index.len),
            })?;
        self.data_address.checked_add(total_len)?;
        let Self {
            widths,
            records,
            data_address: _,
            chunk_dims,
            element_size,
            flags,
            pipeline_message,
            kind,
            slot_of_chunk,
            index_slots,
            chunk_bytes: _,
            payload_len: _,
        } = self;
        let layout = kind.build_layout(
            widths,
            flags,
            Cow::Owned(chunk_dims),
            element_size,
            &records,
            Some(index_address),
            pipeline_message.is_some(),
        )?;
        Ok(VerbatimLayout {
            plan: VerbatimPlan {
                chunks: records,
                slot_of_chunk,
                index_slots,
                index,
                total_len,
            },
            layout,
            pipeline_message: pipeline_message.map(<[u8]>::to_vec),
        })
    }
}

/// Stored chunk records and logical slots for provider-backed payload emission.
///
/// Payload bytes are supplied through [`ChunkProvider`]. The caller supplies array geometry
/// separately to encode the view returned by [`Self::index_slots`].
pub(crate) struct VerbatimPayload {
    records: Vec<ChunkRecord>,
    /// Logical slots in retained record order.
    slot_of_chunk: Vec<u64>,
    /// The logical slot span, including unallocated positions.
    index_slots: u64,
    length: u64,
}

impl VerbatimPayload {
    /// Reassigns consecutive stored chunk addresses in place.
    ///
    /// Retains vector capacity, stored sizes, filter masks, and logical slots. On overflow, all
    /// record addresses remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the new payload end exceeds [`u64::MAX`].
    #[cfg(feature = "std")]
    pub(crate) fn assign_data_address(
        &mut self,
        address: StoredAddress,
    ) -> Result<(), FormatError> {
        let Self {
            records,
            slot_of_chunk: _,
            index_slots: _,
            length,
        } = self;
        address.checked_add(*length)?;
        let mut cursor = address;
        for record in records {
            record.address = cursor;
            cursor = cursor.checked_add(record.stored_size)?;
        }
        Ok(())
    }

    /// Returns the checked payload byte length, excluding array metadata.
    pub(crate) fn len(&self) -> u64 {
        self.length
    }

    /// Returns a logical-slot view borrowing the retained chunk records.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IndexSlots::new`].
    pub(crate) fn index_slots(&self) -> Result<IndexSlots<'_>, FormatError> {
        let Self {
            records,
            slot_of_chunk,
            index_slots,
            length: _,
        } = self;
        IndexSlots::new(records, slot_of_chunk, *index_slots)
    }

    /// Writes checked provider output in retained record order.
    ///
    /// Reuses one scratch buffer across provider calls.
    ///
    /// # Errors
    ///
    /// Returns the provider, length, and sink errors of [`visit_verbatim_chunks`].
    pub(crate) fn emit_payload<S: ByteSink>(
        &self,
        sink: &mut S,
        provider: &dyn ChunkProvider,
    ) -> Result<(), EmissionError<S::Error>> {
        visit_verbatim_chunks(provider, &self.records, |bytes| sink.put(bytes))
    }
}

/// Where the chunk index goes and how long it is, without its bytes.
///
/// The index is built once, by [`emit_chunked_data_verbatim`], at the moment it
/// is written. Planning it as a length rather than as bytes is what lets a
/// caller reserve the data region's span from a plan made at a provisional address
/// and then discard that plan: nothing was built to arrive at the number.
struct VerbatimIndexPlan {
    widths: FormatWidths,
    /// Which array to build. `ChunkIndexKind::SingleChunk` cannot appear here:
    /// the layout that writes no index is the `None` case of the field holding
    /// this, not a third variant of it.
    kind: ChunkArrayKind,
    address: StoredAddress,
    /// Whether element records store a compressed size and filter mask.
    has_filters: bool,
    /// The unfiltered byte size of one whole chunk, which sizes the element's
    /// compressed-size field. Carried on the plan for the same reason
    /// `has_filters` is: the emit builds the index from this alone, and a second
    /// derivation there could disagree with the length reserved here.
    chunk_bytes: u64,
    len: u64,
}

/// The full destination layout of a verbatim chunked dataset's data region,
/// computed from chunk *sizes* alone (no chunk bytes). Feeds both the object
/// header (via the separately returned layout/pipeline messages) and the
/// streaming emit ([`emit_chunked_data_verbatim`]).
pub(crate) struct VerbatimPlan {
    /// One entry per grid slot, in ascending address order: where it goes and
    /// how many bytes it occupies. Slots are stored back to back, so a slot's own
    /// compressed byte count is its whole placement — the next begins where this
    /// one ends — and the index records the addresses that follow from that.
    pub(crate) chunks: Vec<ChunkRecord>,
    /// The chunk index emitted after the chunk bytes. `None` for the
    /// single-chunk layout, whose address rides in the layout message instead.
    index: Option<VerbatimIndexPlan>,
    /// The element slot each of `chunks` occupies, and how many slots the index
    /// spans. `chunks` stays in dense grid order because that is the order the
    /// bytes are emitted and the provider is asked in, so the index needs this
    /// alongside it.
    slot_of_chunk: Vec<u64>,
    index_slots: u64,
    /// Total byte length of the data region: the chunk bytes, then the index.
    pub(crate) total_len: u64,
}

/// The planned data region and object-header inputs for a verbatim chunked dataset.
pub(crate) struct VerbatimLayout {
    /// The chunk placement and index plan for streaming emission.
    pub(crate) plan: VerbatimPlan,
    /// The checked version 4 chunked data layout.
    pub(crate) layout: ChunkedLayout<'static>,
    /// The verbatim encoded Filter Pipeline message, if configured.
    pub(crate) pipeline_message: Option<Vec<u8>>,
}

/// Returns the [`VerbatimLayout`] of a dense set of chunks in row-major grid order, planned from
/// their sizes and filter masks alone.
///
/// The writer prepares records through [`VerbatimChunks::new`] and plans the index immediately
/// after their payload. The layout is the same whether the chunks are buffered or streamed.
/// The caller passes each partial edge chunk unfiltered where
/// [`ChunkedLayoutFlags::partial_edge_chunks_stored_unfiltered`]
/// is `true` for `flags`: the layout message stores `flags` as given, and the plan records each
/// chunk as `meta` describes it.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `meta` is empty, holds a number of chunks other
/// than the grid over `shape`, or holds a chunk too large for the chunk size field of a filtered
/// index. Returns [`FormatError::OffsetOverflow`] if the complete region's length or stored
/// exclusive end exceeds [`u64::MAX`]. The region includes the chunk bytes and their index.
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension does not fit
/// [`u32`]. Returns the errors of [`plan_index_slots`] and [`IndexSlots::new`] for the index, and
/// of [`write::DataLayout::chunked`] for the layout message.
pub(crate) fn plan_chunked_data_verbatim(
    widths: FormatWidths,
    meta: &[ChunkMeta],
    shape: &[u64],
    chunk_dims: &[u64],
    element_size: NonZeroUsize,
    flags: ChunkedLayoutFlags,
    pipeline_message: Option<&[u8]>,
    data_address: StoredAddress,
    maxshape: Option<&[MaxExtent]>,
) -> Result<VerbatimLayout, FormatError> {
    VerbatimChunks::new(
        widths,
        meta,
        shape,
        chunk_dims,
        element_size,
        flags,
        pipeline_message,
        data_address,
        maxshape,
    )?
    .into_layout()
}

/// Checks that the chunk size field of a filtered chunk index holds the stored size of every chunk
/// in `meta`.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if a chunk is too large for the field of an index
/// over chunks of `chunk_bytes` bytes.
fn check_chunks_fit_index(
    widths: FormatWidths,
    meta: &[ChunkMeta],
    chunk_bytes: u64,
    has_filters: bool,
) -> Result<(), FormatError> {
    if !has_filters {
        return Ok(());
    }
    let encoding = hdf5_pure_format::__private::ChunkElementEncoding::for_chunks(
        chunk_bytes,
        widths.offsets,
        true,
    );
    match meta
        .iter()
        .enumerate()
        .find(|(_, m)| !encoding.holds_stored_size(m.compressed_size))
    {
        Some((slot, m)) => Err(FormatError::ChunkedReadError(format!(
            "chunk {slot} of a verbatim chunked dataset stores {} bytes, more than the chunk \
             index records for a filtered chunk of {chunk_bytes} bytes",
            m.compressed_size,
        ))),
        None => Ok(()),
    }
}

/// Writes a planned verbatim dataset's chunks and index in order.
///
/// The writer visits provider output through [`visit_verbatim_chunks`], then serializes the
/// chunk index. The output is byte-for-byte identical to the concatenation described by
/// [`plan_chunked_data_verbatim`]. A serialization failure can leave partial output.
///
/// # Errors
///
/// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if a provider returns
/// a chunk of another length, or [`FormatError::SerializationError`] if the serialized index
/// differs in length from its plan. Propagates provider and index errors as [`EmissionError::Format`]
/// and sink errors as [`EmissionError::Sink`].
pub(crate) fn emit_chunked_data_verbatim<S: ByteSink>(
    sink: &mut S,
    plan: &VerbatimPlan,
    provider: &dyn ChunkProvider,
) -> Result<(), EmissionError<S::Error>> {
    visit_verbatim_chunks(provider, &plan.chunks, |bytes| sink.put(bytes))?;

    // The index is built here, once, rather than by the planner: a caller may
    // plan the same region more than once (at a provisional address to size it, then
    // at the real one), and only this call writes it.
    if let Some(index) = &plan.index {
        let slots = IndexSlots::new(&plan.chunks, &plan.slot_of_chunk, plan.index_slots)?;
        let bytes = match index.kind {
            ChunkArrayKind::ExtensibleArray => {
                hdf5_pure_format::__private::build_extensible_array_at(
                    &slots,
                    index.chunk_bytes,
                    index.widths.offsets,
                    index.widths.lengths,
                    index.has_filters,
                    index.address,
                )?
            }
            ChunkArrayKind::FixedArray => hdf5_pure_format::__private::build_fixed_array_at(
                &slots,
                index.chunk_bytes,
                index.widths.offsets,
                index.widths.lengths,
                index.has_filters,
                index.address,
            )?,
        };
        if bytes.len() as u64 != index.len {
            return Err(FormatError::SerializationError(format!(
                "a chunk index built {} bytes where its plan reserved {}; the data region's \
                 length was computed from the plan",
                bytes.len(),
                index.len,
            ))
            .into());
        }
        sink.put(&bytes).map_err(EmissionError::Sink)?;
    }
    Ok(())
}

/// Visits checked provider output in input record order.
///
/// The writer clears one scratch buffer for each provider call and invokes `emit` only after the
/// returned byte length matches the record. Stops at the first provider, length, or callback error.
///
/// # Errors
///
/// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if a returned length
/// differs from its record. Returns provider errors as [`EmissionError::Format`] and callback
/// errors as [`EmissionError::Sink`].
fn visit_verbatim_chunks<E>(
    provider: &dyn ChunkProvider,
    records: &[ChunkRecord],
    mut emit: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), EmissionError<E>> {
    let mut chunk = Vec::new();
    for (i, slot) in records.iter().enumerate() {
        chunk.clear();
        provider.chunk_bytes(i, &mut chunk)?;
        if chunk.len() as u64 != slot.stored_size {
            return Err(FormatError::ChunkedReadError(
                "verbatim chunk provider returned a chunk whose size differs from the \
                 planned size"
                    .into(),
            )
            .into());
        }
        emit(&chunk).map_err(EmissionError::Sink)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;

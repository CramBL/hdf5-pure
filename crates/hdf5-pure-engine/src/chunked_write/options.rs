//! Chunked dataset options, filter specifications, and partial-edge filtering policy.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::ScaleOffset;
#[cfg(feature = "zfp")]
use hdf5_pure_core::ZfpRate;
use hdf5_pure_data::__private::EncodedChunkPayload;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::LogicalChunkSize;
use hdf5_pure_filter::__private::ChunkContext;
use hdf5_pure_filter::__private::FILTER_DEFLATE;
use hdf5_pure_filter::__private::FILTER_FLETCHER32;
use hdf5_pure_filter::__private::FILTER_LZF;
use hdf5_pure_filter::__private::FILTER_SCALEOFFSET;
use hdf5_pure_filter::__private::FILTER_SHUFFLE;
use hdf5_pure_filter::__private::FilterScratch;
use hdf5_pure_filter::__private::H5Z_FLAG_OPTIONAL;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
use hdf5_pure_format::__private::FILTER_PIPELINE_VERSION_TWO;
use hdf5_pure_format::__private::FilterDescription;
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_format::__private::Narrow as _;

use super::StorageAllocation;
#[cfg(feature = "zfp")]
use super::zfp;
use crate::error::FormatError;
use crate::filter_pipeline::RetainedFilterPipeline;
use crate::scaleoffset::{self, FillAvailability};

/// A filter and its caller-selected parameters.
///
/// Dataset-derived parameters (element size, chunk geometry, and fill-value bytes) are computed
/// in [`ChunkOptions::build_pipeline`] from the destination dataset, so copying a filter from one
/// dataset to another (as `repack` does) describes the destination without restating the source's
/// numbers. Request-level parameters (a deflate level, a scale-offset mode, and whether the filter
/// records a fill value) stay on this value unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    pub fn scale_offset(mode: ScaleOffset) -> Self {
        // libhdf5 records `Defined` for every dataset whose fill value is not
        // `H5D_FILL_VALUE_UNDEFINED` (`H5Z__set_local_scaleoffset` in `src/H5Zscaleoffset.c`,
        // release 2.2.0).
        Self::ScaleOffset(mode, FillAvailability::Defined)
    }

    /// Returns the registered HDF5 filter identifier for this kind.
    ///
    /// Identity for every check of whether a filter is in the pipeline:
    /// two `Deflate`s at different levels are one filter appearing twice, not
    /// two filters, which is what makes [`ChunkOptions::set_filter`] replace
    /// the existing entry.
    pub fn filter_id(self) -> FilterId {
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

    /// Returns whether a filter added through [`ChunkOptions::set_filter`] is marked optional.
    ///
    /// Only LZF is. Unlike every other filter here it *can* decline a chunk:
    /// liblzf returns 0 for one it cannot shrink, and h5py's filter relies on
    /// the optional flag to store that chunk unfiltered with its filter-mask bit set.
    /// A mandatory LZF makes that a hard error, so h5py could not write
    /// incompressible data back into a file we wrote. (Our own writer applies
    /// LZF unconditionally because a grown stream is a valid stream, so it never
    /// sets a mask bit. The flag is for the writers that come after us.)
    ///
    /// For a filter that cannot fail the flag is unobservable here, and leaving
    /// those mandatory keeps our bytes stable against existing fixtures. h5py
    /// marks every filter optional. We match it only where it means something.
    fn default_optional(self) -> bool {
        matches!(self, Self::Lzf)
    }
}

/// A filter together with whether a reader may skip it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    /// Stored as an ordered list because the order is observable and is not
    /// always this crate's canonical one. `fletcher32`
    /// before deflate checksums the uncompressed bytes. After it, `fletcher32`
    /// checksums the compressed bytes, a different checksum over different data,
    /// and a different thing to verify on read. A file written elsewhere may declare
    /// any order, and `repack` reproduces what it read, which a
    /// set of independent switches cannot express.
    ///
    /// Add to it through [`set_filter`](Self::set_filter), which places a
    /// filter where this crate's own writer puts it, or
    /// [`push_filter`](Self::push_filter), which appends one exactly where the
    /// caller wants it.
    pub filters: Vec<FilterSpec>,
    /// The source filter message to copy when storage is unallocated.
    ///
    /// The writer uses this message in place of rebuilding the pipeline from [`Self::filters`].
    pub unallocated_pipeline: Option<RetainedFilterPipeline<'static>>,
    /// Whether the filter pipeline applies to a partial edge chunk, a chunk that extends past the
    /// dataset's extent, or `None` where the caller sets no policy.
    ///
    /// The writer creates a dataset under `None` as under [`PartialEdgeFiltering::Apply`], and a
    /// read-write session rejects an overwrite whose options hold either policy.
    pub partial_edge_filtering: Option<PartialEdgeFiltering>,
}

impl ChunkOptions {
    /// Returns `true` if explicit chunk dimensions or any filters are configured.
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
        // Setting a filter twice overwrites the entry in place, including its optional flag, so a
        // pipeline built with `push_filter` keeps its filter order while taking the canonical
        // writer defaults for that entry.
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

    /// Appends `spec` after every filter already added, keeping its optional flag as given.
    ///
    /// For reproducing a pipeline that already exists: `repack` reads a
    /// source's filters and re-applies them in the order and with the flags it
    /// found, which need not be the canonical order
    /// [`set_filter`](Self::set_filter) produces.
    pub fn push_filter(&mut self, spec: FilterSpec) {
        self.filters.push(spec);
    }

    /// Rejects a filter in the pipeline that this build cannot apply.
    ///
    /// [`build_pipeline`](Self::build_pipeline) emits a deflate descriptor even without the
    /// `deflate` or `fast-deflate` feature, so the first chunk to be compressed fails with
    /// [`FormatError::UnsupportedFilter`].
    /// In-place editing calls this check before writing file bytes. Whole-file writing lets chunk
    /// compression fail on a discarded buffer.
    ///
    /// # Errors
    ///
    /// Returns a static reason for the first unavailable filter, for the caller to map to its own
    /// error type, as with [`validate_geometry`](Self::validate_geometry).
    pub fn refuse_unavailable_filters(&self) -> Result<(), &'static str> {
        #[cfg(not(any(feature = "deflate", feature = "fast-deflate")))]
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

    /// Builds filter descriptions in [`Self::filters`] order and retains resolved filter settings
    /// in `scratch`.
    ///
    /// Matches [`Self::build_pipeline`] and records resolved ZFP settings in `scratch` so
    /// subsequent chunk encoding reuses them.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::build_pipeline`].
    pub fn build_pipeline_with(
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
                            scaleoffset::scale_offset_fill_with_value(fill_avail, fill)?,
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
                    // Ids >= 256 serialize a name. "lzf" is h5py's registered
                    // name, derived from the filter since it is a property of
                    // the filter.
                    name: Some("lzf".into()),
                    // `h5py_cd_values` records the chunk's *raw* byte size as
                    // the decompressed size h5py should expect. That is exact
                    // only where LZF reads the raw elements. Behind another
                    // filter it can understate them: behind fletcher32 by the
                    // 4 checksum bytes, behind scale-offset by whatever it
                    // packed to. Neither reader is misled: ours never consults
                    // the value (`inner_output_cap` folds over the real prefix)
                    // and h5py's filter grows its buffer on `E2BIG`. Canonical
                    // rank already put LZF after scale-offset.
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

    /// Returns the configured chunk dimensions, or `shape` for a single auto-sized chunk.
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
    pub fn validate_partial_edge_filtering(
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
    pub fn validate_geometry(&self, extent: &Dataspace) -> Result<(), &'static str> {
        let shape = extent.dimensions();
        if shape.is_empty() {
            return Err("a scalar dataset cannot be chunked, filtered, or extensible");
        }
        // Explicit chunk dimensions must match the shape's rank and be non-zero.
        // A zero would divide-by-zero when counting chunks per dimension, and a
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
            // zero-element shape is a zero chunk dimension, the case rejected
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
        // unlimited dimension"), so this check returns an error first.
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
    pub fn layout_flags(&self) -> ChunkedLayoutFlags {
        self.partial_edge_filtering
            .unwrap_or_default()
            .layout_flags()
    }

    /// Returns `true` if the writer emits a filter pipeline message for these options and
    /// `allocation`.
    pub fn has_filters(&self, allocation: StorageAllocation) -> bool {
        match allocation {
            StorageAllocation::Allocated => !self.filters.is_empty(),
            StorageAllocation::Unallocated => {
                self.unallocated_pipeline.is_some() || !self.filters.is_empty()
            }
        }
    }

    /// Encodes dataset chunks or creates an unallocated [`EncodedChunkPayload`] for `allocation`.
    ///
    /// For [`StorageAllocation::Allocated`], builds the configured filter pipeline and encodes
    /// dataset chunks from `raw_data`. For [`StorageAllocation::Unallocated`], creates an
    /// unallocated payload with an empty chunk list, keeping any retained filter pipeline message
    /// or building and serializing one from the configured filters.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the chunk byte size overflows [`u64`] or
    /// exceeds the single-chunk allocation limit, [`FormatError::ValueTooLargeForRepresentation`]
    /// if a chunk dimension exceeds [`u32::MAX`], or [`FormatError::ValueTooLargeForPlatform`] if
    /// an element size or chunk length exceeds [`usize::MAX`]. Returns filter-pipeline errors from [`Self::build_pipeline`] and
    /// [`Self::build_pipeline_with`], and chunk-encoding errors from
    /// [`EncodedChunkPayload::encode_allocated`].
    pub fn encode_payload(
        &self,
        ctx: ChunkContext<'_>,
        shape: &[u64],
        fill: FillPattern<'_>,
        fill_time: FillTime,
        allocation: StorageAllocation,
        raw_data: &[u8],
    ) -> Result<EncodedChunkPayload, FormatError> {
        let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
        LogicalChunkSize::bounded(ctx.chunk_dims, element_size)?.narrow::<u32>()?;
        let flags = self.layout_flags();
        match allocation {
            StorageAllocation::Allocated => {
                let mut scratch = FilterScratch::new();
                let pipeline = self.build_pipeline_with(&mut scratch, &ctx, fill)?;
                EncodedChunkPayload::encode_allocated(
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
                EncodedChunkPayload::unallocated(ctx, flags, pipeline_message)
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
/// `DatasetCreateProperties::with_partial_edge_filtering` sets the policy of a dataset.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PartialEdgeFiltering {
    /// The filter pipeline applies to every chunk.
    #[default]
    Apply,
    /// A partial edge chunk is stored as its data, padded to a whole chunk with the fill value.
    Skip,
}

/// Crate-internal layout-flag conversions for [`PartialEdgeFiltering`].
pub(crate) trait PartialEdgeFilteringExt: Sized {
    /// Returns the policy of a dataset whose data layout message stores `flags`.
    fn from_layout_flags(flags: ChunkedLayoutFlags) -> Self;

    /// Returns the data layout flags for this policy.
    fn layout_flags(self) -> ChunkedLayoutFlags;
}

impl PartialEdgeFilteringExt for PartialEdgeFiltering {
    fn from_layout_flags(flags: ChunkedLayoutFlags) -> Self {
        if flags.partial_edge_chunks_stored_unfiltered() {
            Self::Skip
        } else {
            Self::Apply
        }
    }

    fn layout_flags(self) -> ChunkedLayoutFlags {
        match self {
            Self::Apply => ChunkedLayoutFlags::NONE,
            Self::Skip => ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        }
    }
}

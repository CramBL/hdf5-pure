//! The chunks a dataset creation, an append, or a chunked overwrite writes, encoded for the extent
//! the write publishes and, in an in-place append, for the extent before it.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::__private::PipelineFilterMask;

use crate::FillTime;
use crate::chunk_index::ChunkFiltering;
use crate::chunked_read::{ChunkDecoding, LogicalChunkSize};
use crate::chunked_write::{ChunkOptions, ChunkTraversal, StorageAllocation};
use crate::convert::Narrow;
use crate::data_layout::ChunkedLayoutFlags;
use crate::error::FormatError;
use crate::fill_value::FillPattern;
use crate::filter_pipeline::{FilterPipeline, FilterStepsRef};
use crate::filters;
use crate::filters::ChunkContext;
use crate::filters::FilterScratch;

/// Encoded chunks and width-independent metadata prepared from dataset element bytes.
///
/// [`PreparedChunkPayload::encode`] builds the filter pipeline and encodes chunks without file
/// widths or chunk-index planning. [`CompressedChunkSet::from_prepared`] combines the payload with
/// a [`PlannedChunkIndex`] for layout measurement and emission.
///
/// [`CompressedChunkSet::from_prepared`]: crate::chunked_write::CompressedChunkSet::from_prepared
/// [`PlannedChunkIndex`]: crate::chunked_write::PlannedChunkIndex
#[derive(Debug)]
pub(crate) struct PreparedChunkPayload {
    chunks: Vec<PreparedChunk>,
    chunk_dims_u32: Vec<u32>,
    element_size: NonZeroU32,
    chunk_bytes: u32,
    flags: ChunkedLayoutFlags,
    allocation: StorageAllocation,
    pipeline_message: Option<Vec<u8>>,
}

impl PreparedChunkPayload {
    /// Builds the filter pipeline and encodes dataset chunks from `raw_data`.
    ///
    /// With [`StorageAllocation::Unallocated`], returns an empty chunk list and retains
    /// [`ChunkOptions::unallocated_pipeline`] when present. With [`StorageAllocation::Allocated`],
    /// encodes every chunk through [`PreparedChunk::encode_dataset`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if a chunk exceeds [`u32::MAX`] bytes,
    /// [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension exceeds [`u32::MAX`],
    /// or [`FormatError::ValueTooLargeForPlatform`] if an element size or chunk length exceeds
    /// [`usize::MAX`]. Propagates filter-pipeline errors from [`ChunkOptions::build_pipeline`] and
    /// [`ChunkOptions::build_pipeline_with`], and chunk encoding errors from
    /// [`PreparedChunk::encode_dataset`].
    pub(crate) fn encode(
        options: &ChunkOptions,
        ctx: ChunkContext<'_>,
        shape: &[u64],
        fill: FillPattern<'_>,
        fill_time: FillTime,
        allocation: StorageAllocation,
        raw_data: &[u8],
    ) -> Result<Self, FormatError> {
        let chunk_dims = ctx.chunk_dims;
        let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
        let chunk_bytes: u32 = LogicalChunkSize::bounded(chunk_dims, element_size)?.narrow()?;
        let mut scratch = FilterScratch::new();
        let pipeline = match allocation {
            StorageAllocation::Allocated => {
                options.build_pipeline_with(&mut scratch, &ctx, fill)?
            }
            StorageAllocation::Unallocated if options.unallocated_pipeline.is_some() => None,
            StorageAllocation::Unallocated => options.build_pipeline(&ctx, fill)?,
        };
        let pipeline_message = match allocation {
            StorageAllocation::Unallocated if options.unallocated_pipeline.is_some() => options
                .unallocated_pipeline
                .as_ref()
                .map(|pipeline| pipeline.as_bytes().to_vec()),
            _ => pipeline.as_ref().map(FilterPipeline::to_bytes),
        };
        let flags = options.layout_flags();
        let chunks = match allocation {
            StorageAllocation::Allocated => PreparedChunk::encode_dataset(
                &mut scratch,
                pipeline.as_ref(),
                ctx,
                flags,
                shape,
                fill.for_fill_time(fill_time),
                raw_data,
            )?,
            StorageAllocation::Unallocated => Vec::new(),
        };
        let mut chunk_dims_u32 = Vec::with_capacity(chunk_dims.len());
        for &dimension in chunk_dims {
            chunk_dims_u32.push(dimension.narrow()?);
        }
        Ok(Self {
            chunks,
            chunk_dims_u32,
            element_size: ctx.element_size,
            chunk_bytes,
            flags,
            allocation,
            pipeline_message,
        })
    }

    #[cfg(test)]
    pub(crate) fn chunks(&self) -> &[PreparedChunk] {
        &self.chunks
    }

    #[cfg(test)]
    pub(crate) fn chunk_bytes(&self) -> u32 {
        self.chunk_bytes
    }

    #[cfg(test)]
    pub(crate) fn flags(&self) -> ChunkedLayoutFlags {
        self.flags
    }

    #[cfg(test)]
    pub(crate) fn pipeline_message(&self) -> Option<&[u8]> {
        self.pipeline_message.as_deref()
    }

    /// Consumes the payload and returns its encoded chunks and metadata.
    pub(crate) fn into_parts(self) -> PreparedChunkPayloadParts {
        let Self {
            chunks,
            chunk_dims_u32,
            element_size,
            chunk_bytes,
            flags,
            allocation,
            pipeline_message,
        } = self;
        PreparedChunkPayloadParts {
            chunks,
            chunk_dims_u32,
            element_size,
            chunk_bytes,
            flags,
            allocation,
            pipeline_message,
        }
    }
}

/// Owned fields extracted from [`PreparedChunkPayload`] for chunk-index assembly.
pub(crate) struct PreparedChunkPayloadParts {
    pub(crate) chunks: Vec<PreparedChunk>,
    pub(crate) chunk_dims_u32: Vec<u32>,
    pub(crate) element_size: NonZeroU32,
    pub(crate) chunk_bytes: u32,
    pub(crate) flags: ChunkedLayoutFlags,
    pub(crate) allocation: StorageAllocation,
    pub(crate) pipeline_message: Option<Vec<u8>>,
}

/// A chunk ready to be written: its stored bytes, and whether a reader runs them through the
/// filter pipeline, with the mask of a filtered chunk.
#[derive(Debug)]
pub(crate) struct PreparedChunk {
    bytes: Vec<u8>,
    filtering: ChunkFiltering,
}

impl PreparedChunk {
    /// Encodes the whole chunks of a dataset in dense row-major order.
    ///
    /// The encoder borrows complete contiguous input from `raw` for filtered chunks or gathers
    /// into one reusable full-chunk buffer. For chunks stored without filtering, the writer
    /// reuses gathered buffers as the stored bytes. Encoded chunks remain in the returned
    /// collection for layout planning and emission.
    ///
    /// The elements of a chunk past `shape` take `fill`. Where `flags` has
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`] set, a chunk that extends past `shape` is stored as its
    /// data. Every other chunk is stored as the output of `pipeline`, or as its data where
    /// `pipeline` is `None`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if a chunk is larger than [`u32::MAX`] bytes,
    /// the non-scalar geometry is invalid, or a derived count, stride, or offset exceeds
    /// [`u64::MAX`]. Returns [`FormatError::ValueTooLargeForPlatform`] if an element size, chunk
    /// count, or chunk byte length exceeds [`usize::MAX`]. Returns [`FormatError::Internal`] if
    /// a scalar input has a length other than the full logical chunk length.
    /// Returns [`FormatError::UnreadableFillValue`] if a chunk extends past `shape` and `fill` is
    /// [`FillPattern::UNKNOWN`]. Returns the errors of [`filters::compress_chunk_with`] for a
    /// filtered chunk.
    ///
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`]: crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS
    pub(crate) fn encode_dataset(
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        flags: ChunkedLayoutFlags,
        shape: &[u64],
        fill: FillPattern<'_>,
        raw: &[u8],
    ) -> Result<Vec<Self>, FormatError> {
        let element_size = ctx.element_size.narrow()?;
        LogicalChunkSize::bounded(ctx.chunk_dims, element_size)?;
        if shape.is_empty() {
            return Ok(vec![Self::encode(
                scratch,
                pipeline,
                ctx,
                ChunkEncoding::Filtered,
                raw.to_vec(),
            )?]);
        }
        let mut traversal = ChunkTraversal::new(shape, ctx.chunk_dims, element_size)?;
        let mut chunks = Vec::with_capacity(traversal.chunk_count().narrow()?);
        let mut gathered = Vec::new();
        traversal.visit(|chunk| {
            let encoding = ChunkEncoding::for_extent(flags, ctx.chunk_dims, shape, chunk.offsets());
            let prepared = match (encoding, pipeline) {
                (ChunkEncoding::Filtered, Some(pipeline)) => {
                    let logical = match chunk.contiguous(raw)? {
                        Some(logical) => logical,
                        None => {
                            gathered.resize(chunk.byte_len(), 0);
                            chunk.gather(raw, fill, &mut gathered)?;
                            &gathered
                        }
                    };
                    Self::encode_filtered(scratch, pipeline, ctx, logical)?
                }
                _ => {
                    let mut logical = vec![0; chunk.byte_len()];
                    chunk.gather(raw, fill, &mut logical)?;
                    Self::encode(scratch, pipeline, ctx, encoding, logical)?
                }
            };
            chunks.push(prepared);
            Ok(())
        })?;
        Ok(chunks)
    }

    /// Encodes `logical`, the data of a whole chunk, in the form of `encoding`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `logical` is not the size of a whole chunk of `ctx`.
    /// Returns the errors of [`LogicalChunkSize::bounded`] for the chunk size, and of
    /// [`filters::compress_chunk_with`] for a filtered chunk.
    pub(crate) fn encode(
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        encoding: ChunkEncoding,
        logical: Vec<u8>,
    ) -> Result<Self, FormatError> {
        if let (ChunkEncoding::Filtered, Some(pipeline)) = (encoding, pipeline) {
            return Self::encode_filtered(scratch, pipeline, ctx, &logical);
        }
        Self::check_logical_length(ctx, logical.len())?;
        let filtering = match encoding {
            ChunkEncoding::Filtered => ChunkFiltering::Filtered { filter_mask: 0 },
            ChunkEncoding::FiltersSkipped => ChunkFiltering::Filtered {
                filter_mask: every_filter_skipped(pipeline)?,
            },
            ChunkEncoding::Unfiltered => ChunkFiltering::Unfiltered,
        };

        Ok(Self {
            bytes: logical,
            filtering,
        })
    }

    /// Encodes borrowed full-chunk bytes through `pipeline`, recording a filter mask of zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `logical` is not the full chunk length of `ctx`.
    /// Propagates chunk-size errors from [`LogicalChunkSize::bounded`] and filter errors
    /// from [`filters::compress_chunk_with`].
    pub(crate) fn encode_filtered(
        scratch: &mut FilterScratch,
        pipeline: &FilterPipeline,
        ctx: ChunkContext<'_>,
        logical: &[u8],
    ) -> Result<Self, FormatError> {
        Self::check_logical_length(ctx, logical.len())?;
        let bytes = filters::compress_chunk_with(scratch, logical, pipeline, ctx)?;
        Ok(Self {
            bytes,
            filtering: ChunkFiltering::Filtered { filter_mask: 0 },
        })
    }

    /// Checks that `actual` equals the full logical chunk length of `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the lengths differ. Propagates chunk-size errors
    /// from [`LogicalChunkSize::bounded`].
    fn check_logical_length(ctx: ChunkContext<'_>, actual: usize) -> Result<(), FormatError> {
        let expected = LogicalChunkSize::bounded_for_context(&ctx)?;
        if actual != expected {
            return Err(FormatError::Internal(format!(
                "a chunk prepared for storage holds {actual} of its {expected} logical bytes"
            )));
        }
        Ok(())
    }

    /// Returns the bytes stored for the chunk.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the allocated byte capacity retained by this chunk.
    #[cfg(all(
        test,
        feature = "std",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn storage_capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Returns the length of [`bytes`](Self::bytes), the chunk size the index record stores.
    pub(crate) fn stored_size(&self) -> u64 {
        self.bytes.len().to_u64()
    }

    /// Returns the filter mask the index record stores.
    pub(crate) fn filter_mask(&self) -> u32 {
        match self.filtering {
            ChunkFiltering::Filtered { filter_mask } => filter_mask,
            // `H5D__chunk_flush_entry` in `H5Dchunk.c` (HDF5 1.14.6) records mask zero for a
            // chunk it stores with the filters disabled.
            ChunkFiltering::Unfiltered => 0,
        }
    }
}

/// The encoded chunk for a rank-1 single-chunk append, with any filtered replacement for a
/// completed partial tail.
#[derive(Debug)]
pub(crate) struct PreparedSingleAppendChunk {
    /// The encoded chunk for slot zero.
    pub(crate) chunk: PreparedChunk,
    /// A filtered replacement for [`chunk`](Self::chunk) when a partial edge chunk becomes full
    /// under [`AppendExtentVisibility::CurrentAndPublished`], a lossy pipeline, and
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`].
    ///
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`]: crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS
    pub(crate) completed_tail: Option<PreparedChunk>,
}

impl PreparedSingleAppendChunk {
    /// Encodes the single chunk of a rank-1 append in slot zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `ctx` or `request` is invalid, or if the
    /// append spans any slot range other than slot zero. Returns [`FormatError::OffsetOverflow`]
    /// if an element count or byte offset overflows [`u64`]. Returns
    /// [`FormatError::ValueTooLargeForPlatform`] if a byte length exceeds [`usize::MAX`]. Returns
    /// [`FormatError::UnreadableFillValue`] if padding is needed and `request.fill` is
    /// [`FillPattern::UNKNOWN`]. Returns the errors of [`LogicalChunkSize::bounded`] and
    /// [`PreparedChunk::encode`].
    pub(crate) fn encode(
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        request: AppendTailRequest<'_>,
    ) -> Result<Self, FormatError> {
        let mut tail = CheckedAppendTail::parse(ctx, request)?;
        if tail.first_slot != 0 || tail.end_slot != 1 {
            return Err(FormatError::InvalidChunkGeometry(
                "single-chunk append must span exactly one chunk",
            ));
        }
        let mut position = 0;
        let mut scratch_chunk = Vec::new();
        let (chunk, completed_tail) =
            tail.encode_slot(scratch, pipeline, ctx, 0, &mut position, &mut scratch_chunk)?;
        Ok(Self {
            chunk,
            completed_tail,
        })
    }
}

/// The encoded chunks for a rank-1 append tail, with any filtered replacement for a completed
/// partial tail.
#[derive(Debug)]
pub(crate) struct PreparedAppendChunks {
    /// The encoded chunks covering the append's affected slots in ascending slot order.
    pub(crate) chunks: Vec<PreparedChunk>,
    /// A filtered replacement for the first chunk in [`chunks`](Self::chunks) when a partial edge
    /// chunk becomes full under [`AppendExtentVisibility::CurrentAndPublished`], a lossy pipeline,
    /// and [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`].
    ///
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`]: crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS
    pub(crate) completed_tail: Option<PreparedChunk>,
}

impl PreparedAppendChunks {
    /// Encodes every chunk slot touched by a rank-1 append.
    ///
    /// The encoder assembles each chunk from any live prefix in the first slot, the appended bytes
    /// in `request.appended`, and `request.fill` for unallocated prefix or trailing padding bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `ctx` is not rank 1 or has a zero chunk
    /// dimension, or if `request` shrinks the extent or has a mismatched prefix or appended byte
    /// length. Returns [`FormatError::OffsetOverflow`] if an element count or chunk offset
    /// overflows [`u64`]. Returns [`FormatError::ValueTooLargeForPlatform`] if the chunk count or
    /// a byte length exceeds [`usize::MAX`]. Returns [`FormatError::AllocationFailed`] if
    /// reserving the output vector fails. Returns [`FormatError::UnreadableFillValue`] if padding
    /// is needed and `request.fill` is [`FillPattern::UNKNOWN`]. Returns the errors of
    /// [`LogicalChunkSize::bounded`] and [`PreparedChunk::encode`].
    pub(crate) fn encode(
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        request: AppendTailRequest<'_>,
    ) -> Result<Self, FormatError> {
        let mut tail = CheckedAppendTail::parse(ctx, request)?;
        let count = (tail.end_slot - tail.first_slot).to_usize()?;
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(count)
            .map_err(|source| FormatError::AllocationFailed {
                values: count,
                source,
            })?;

        let mut position = 0;
        let mut completed_tail = None;
        let mut scratch_chunk = Vec::new();

        for slot in tail.first_slot..tail.end_slot {
            let (chunk, slot_completed) = tail.encode_slot(
                scratch,
                pipeline,
                ctx,
                slot,
                &mut position,
                &mut scratch_chunk,
            )?;
            if slot_completed.is_some() {
                completed_tail = slot_completed;
            }
            chunks.push(chunk);
        }

        Ok(Self {
            chunks,
            completed_tail,
        })
    }
}

/// Validated rank-1 append parameters and slot bounds.
struct CheckedAppendTail<'a> {
    flags: ChunkedLayoutFlags,
    visibility: AppendExtentVisibility,
    chunk_elems: u64,
    chunk_bytes: usize,
    current_dim: u64,
    new_dim: u64,
    first_slot: u64,
    end_slot: u64,
    partial: u64,
    prefix_bytes: usize,
    live_prefix: Option<Vec<u8>>,
    appended: &'a [u8],
    fill: FillPattern<'a>,
}

impl<'a> CheckedAppendTail<'a> {
    fn parse(ctx: ChunkContext<'_>, request: AppendTailRequest<'a>) -> Result<Self, FormatError> {
        let AppendTailRequest {
            flags,
            visibility,
            current_dim,
            new_dim,
            live_prefix,
            appended,
            fill,
        } = request;

        let &[chunk_elems] = ctx.chunk_dims else {
            return Err(FormatError::InvalidChunkGeometry(
                "append chunk preparation requires a rank-1 chunk geometry",
            ));
        };
        if chunk_elems == 0 {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk dimension must be nonzero",
            ));
        }
        let chunk_bytes = LogicalChunkSize::bounded_for_context(&ctx)?;
        let element_size = u64::from(ctx.element_size.get());
        let additional =
            new_dim
                .checked_sub(current_dim)
                .ok_or(FormatError::InvalidChunkGeometry(
                    "new append extent precedes the current extent",
                ))?;
        let expected_appended =
            additional
                .checked_mul(element_size)
                .ok_or(FormatError::OffsetOverflow {
                    offset: additional,
                    length: element_size,
                })?;
        if expected_appended != appended.len().to_u64() {
            return Err(FormatError::InvalidChunkGeometry(
                "append byte count differs from its element count",
            ));
        }

        let first_slot = current_dim / chunk_elems;
        let end_slot = new_dim.div_ceil(chunk_elems);
        let partial = current_dim % chunk_elems;
        let prefix_bytes = partial
            .checked_mul(element_size)
            .ok_or(FormatError::OffsetOverflow {
                offset: partial,
                length: element_size,
            })?
            .to_usize()?;
        if let Some(prefix) = &live_prefix
            && prefix.len() != prefix_bytes
        {
            return Err(FormatError::InvalidChunkGeometry(
                "live prefix byte count differs from the partial tail length",
            ));
        }

        Ok(Self {
            flags,
            visibility,
            chunk_elems,
            chunk_bytes,
            current_dim,
            new_dim,
            first_slot,
            end_slot,
            partial,
            prefix_bytes,
            live_prefix,
            appended,
            fill,
        })
    }

    fn encode_slot(
        &mut self,
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        slot: u64,
        position: &mut usize,
        scratch_chunk: &mut Vec<u8>,
    ) -> Result<(PreparedChunk, Option<PreparedChunk>), FormatError> {
        let is_first = slot == self.first_slot;
        let slot_prefix_bytes = if is_first { self.prefix_bytes } else { 0 };
        let take = (self.appended.len() - *position).min(self.chunk_bytes - slot_prefix_bytes);
        let offset = slot
            .checked_mul(self.chunk_elems)
            .ok_or(FormatError::OffsetOverflow {
                offset: slot,
                length: self.chunk_elems,
            })?;
        let encoding = match self.visibility {
            AppendExtentVisibility::CurrentAndPublished => {
                let current = (offset < self.current_dim).then(|| {
                    ChunkDecoding::at_extent(
                        self.flags,
                        &[self.chunk_elems],
                        &[self.current_dim],
                        &[offset],
                    )
                });
                ChunkEncoding::decodable_by(
                    current,
                    ChunkDecoding::at_extent(
                        self.flags,
                        &[self.chunk_elems],
                        &[self.new_dim],
                        &[offset],
                    ),
                )
            }
            AppendExtentVisibility::PublishedOnly => ChunkEncoding::for_extent(
                self.flags,
                &[self.chunk_elems],
                &[self.new_dim],
                &[offset],
            ),
        };

        let needs_completed_tail = is_first
            && self.visibility == AppendExtentVisibility::CurrentAndPublished
            && self.partial != 0
            && self.flags.partial_edge_chunks_stored_unfiltered()
            && self.new_dim / self.chunk_elems > self.first_slot
            && pipeline.is_some_and(pipeline_is_lossy);

        if !needs_completed_tail
            && slot_prefix_bytes == 0
            && encoding == ChunkEncoding::Filtered
            && let Some(pipeline) = pipeline
        {
            let logical = if take == self.chunk_bytes {
                let slice = &self.appended[*position..*position + take];
                *position += take;
                slice
            } else {
                scratch_chunk.resize(self.chunk_bytes, 0);
                scratch_chunk[..take].copy_from_slice(&self.appended[*position..*position + take]);
                *position += take;
                scratch_chunk[take..].fill(0);
                self.fill.apply(&mut scratch_chunk[take..])?;
                &*scratch_chunk
            };
            return Ok((
                PreparedChunk::encode_filtered(scratch, pipeline, ctx, logical)?,
                None,
            ));
        }

        let mut logical = if is_first {
            match self.live_prefix.take() {
                Some(mut prefix) => {
                    prefix.resize(self.chunk_bytes, 0);
                    prefix
                }
                None => {
                    let mut buffer = vec![0; self.chunk_bytes];
                    if slot_prefix_bytes > 0 {
                        self.fill.apply(&mut buffer[..slot_prefix_bytes])?;
                    }
                    buffer
                }
            }
        } else {
            vec![0; self.chunk_bytes]
        };

        logical[slot_prefix_bytes..slot_prefix_bytes + take]
            .copy_from_slice(&self.appended[*position..*position + take]);
        *position += take;
        if slot_prefix_bytes + take < self.chunk_bytes {
            self.fill.apply(&mut logical[slot_prefix_bytes + take..])?;
        }

        let completed_tail = if needs_completed_tail && let Some(pipeline) = pipeline {
            Some(PreparedChunk::encode_filtered(
                scratch, pipeline, ctx, &logical,
            )?)
        } else {
            None
        };

        Ok((
            PreparedChunk::encode(scratch, pipeline, ctx, encoding, logical)?,
            completed_tail,
        ))
    }
}

/// Parameters for encoding the chunk slots touched by a rank-1 append.
pub(crate) struct AppendTailRequest<'a> {
    /// Layout flags governing whether partial edge chunks skip the filter pipeline.
    pub(crate) flags: ChunkedLayoutFlags,
    /// Dataset extents a reader may observe while the append writes its chunks.
    pub(crate) visibility: AppendExtentVisibility,
    /// Dataset extent before the append, in elements.
    pub(crate) current_dim: u64,
    /// Dataset extent after the append, in elements.
    pub(crate) new_dim: u64,
    /// Live element bytes read from an existing partial tail chunk, or [`None`] when the append
    /// starts on a chunk boundary or the partial tail slot is unallocated.
    pub(crate) live_prefix: Option<Vec<u8>>,
    /// Raw element bytes to append from `current_dim` to `new_dim`.
    pub(crate) appended: &'a [u8],
    /// Fill pattern applied to unallocated prefix bytes and trailing padding past `new_dim`.
    pub(crate) fill: FillPattern<'a>,
}

/// The dataset extents a reader may observe for chunks written during an append.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AppendExtentVisibility {
    /// A reader may observe either the current extent or the published extent.
    ///
    /// A chunk whose decoding differs between the two extents is stored with
    /// [`ChunkEncoding::FiltersSkipped`]. When a partial edge chunk becomes full under a lossy
    /// pipeline and [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`], the encoder also produces a filtered
    /// replacement.
    ///
    /// [`DONT_FILTER_PARTIAL_BOUND_CHUNKS`]: crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS
    CurrentAndPublished,
    /// A reader observes only the published extent.
    ///
    /// The encoder selects each chunk's encoding with [`ChunkEncoding::for_extent`] for `new_dim`
    /// and does not produce a filtered replacement.
    PublishedOnly,
}

/// The form in which a chunk is written, and the filter mask its index record stores.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChunkEncoding {
    /// The output of the filter pipeline, with a filter mask of 0.
    Filtered,
    /// The chunk's data, with a filter mask that skips every filter of the pipeline.
    FiltersSkipped,
    /// The chunk's data, with a filter mask of 0.
    Unfiltered,
}

impl ChunkEncoding {
    /// Returns the encoding for a chunk at `offsets` against the dataset extent `ds_dims`.
    pub(crate) fn for_extent(
        flags: ChunkedLayoutFlags,
        chunk_dims: &[u64],
        ds_dims: &[u64],
        offsets: &[u64],
    ) -> Self {
        Self::for_decoding(ChunkDecoding::at_extent(
            flags, chunk_dims, ds_dims, offsets,
        ))
    }

    /// Returns the encoding that a reader at the current extent and a reader at the published
    /// extent both decode to the chunk's data.
    ///
    /// `current` is how a reader at the extent before the append decodes the chunk, or `None` for
    /// a chunk past that extent, and `published` is how a reader at the extent the append
    /// publishes decodes it. Where the two readers differ, the chunk is stored as its data with
    /// every filter skipped, which both read as it is stored.
    pub(crate) fn decodable_by(current: Option<ChunkDecoding>, published: ChunkDecoding) -> Self {
        match (current, published) {
            (Some(ChunkDecoding::Verbatim), ChunkDecoding::Pipeline)
            | (Some(ChunkDecoding::Pipeline), ChunkDecoding::Verbatim) => Self::FiltersSkipped,
            (_, published) => Self::for_decoding(published),
        }
    }

    /// Returns the encoding that a reader which decodes the chunk as `decoding` decodes to the
    /// chunk's data.
    pub(crate) fn for_decoding(decoding: ChunkDecoding) -> Self {
        match decoding {
            ChunkDecoding::Pipeline => Self::Filtered,
            ChunkDecoding::Verbatim => Self::Unfiltered,
        }
    }
}

/// Returns the filter mask that skips every filter of `pipeline`.
///
/// Bit `i` of a chunk's filter mask is set when the chunk skips filter `i` of the pipeline. The
/// mask is defined in "The Extensible Array Index" of the [format specification, version
/// 4.0][spec].
///
/// The checked filter count fits the 32-bit mask. Returns zero if `pipeline` is [`None`].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_extarr
fn every_filter_skipped(pipeline: Option<&FilterPipeline>) -> Result<u32, FormatError> {
    PipelineFilterMask::all_skipped(pipeline.map_or(0, |pipeline| pipeline.filters().len()))
        .map(|mask| mask.recorded_mask().raw_bits())
}

fn pipeline_is_lossy(pipeline: &FilterPipeline) -> bool {
    !hdf5_pure_filter::__private::filters_lossless(&FilterStepsRef::new(pipeline))
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::FillTime;
    use hdf5_pure_format::__private::{FILTER_PIPELINE_VERSION_TWO, OwnedBody};
    use rstest::rstest;

    use super::*;
    use crate::FloatingPointType;
    use crate::chunked_write::{FilterKind, PartialEdgeFiltering};
    use crate::convert;
    use crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
    use crate::datatype::Datatype;
    use crate::datatype::byte_order::DatatypeByteOrder;
    use crate::datatype::layout::FloatingPointLayout;
    use crate::filter_pipeline::{
        FILTER_SCALEOFFSET, FILTER_SHUFFLE, FilterDescription, RetainedFilterPipeline,
    };
    use crate::scaleoffset::{self, FillAvailability, ScaleOffset};
    use crate::shared_message::ResolvedBody;

    #[rstest]
    #[case::no_filters(0, 0)]
    #[case::one_filter(1, 0b1)]
    #[case::two_filters(2, 0b11)]
    #[case::mask_width(32, u32::MAX)]
    fn a_chunk_stored_with_every_filter_skipped_has_one_mask_bit_per_filter(
        #[case] filters: usize,
        #[case] filter_mask: u32,
    ) {
        let chunk = PreparedChunk::encode(
            &mut FilterScratch::new(),
            Some(&shuffles(filters)),
            filters::basic_chunk_context(&[4], 4),
            ChunkEncoding::FiltersSkipped,
            vec![7; 16],
        )
        .unwrap();
        assert_eq!(
            (chunk.bytes(), chunk.stored_size(), chunk.filter_mask()),
            (&[7; 16][..], 16, filter_mask)
        );
    }

    #[rstest]
    #[case::short_unfiltered_chunk(
        ChunkEncoding::Unfiltered,
        shuffles(1),
        12,
        "a chunk prepared for storage holds 12 of its 16 logical bytes"
    )]
    #[case::long_filtered_chunk(
        ChunkEncoding::Filtered,
        shuffles(1),
        20,
        "a chunk prepared for storage holds 20 of its 16 logical bytes"
    )]
    fn a_chunk_of_another_length_is_an_internal_error(
        #[case] encoding: ChunkEncoding,
        #[case] pipeline: FilterPipeline,
        #[case] logical_len: usize,
        #[case] reason: &str,
    ) {
        let err = PreparedChunk::encode(
            &mut FilterScratch::new(),
            Some(&pipeline),
            filters::basic_chunk_context(&[4], 4),
            encoding,
            vec![7; logical_len],
        )
        .unwrap_err();
        let FormatError::Internal(detail) = &err else {
            panic!("expected Internal, got {err:?}");
        };
        assert_eq!(detail, reason);
    }

    #[rstest]
    #[case::unfiltered(ChunkEncoding::Unfiltered, false, 0)]
    #[case::skipped(ChunkEncoding::FiltersSkipped, true, 1)]
    #[case::filtered_without_pipeline(ChunkEncoding::Filtered, false, 0)]
    fn encodings_without_filtering_keep_the_owned_buffer(
        #[case] encoding: ChunkEncoding,
        #[case] with_pipeline: bool,
        #[case] mask: u32,
    ) {
        let logical = vec![7; 16];
        let pointer = logical.as_ptr();
        let pipeline = with_pipeline.then(|| shuffles(1));
        let chunk = PreparedChunk::encode(
            &mut FilterScratch::new(),
            pipeline.as_ref(),
            filters::basic_chunk_context(&[4], 4),
            encoding,
            logical,
        )
        .unwrap();
        assert_eq!(chunk.bytes().as_ptr(), pointer);
        assert_eq!(chunk.bytes(), &[7; 16]);
        assert_eq!(chunk.filter_mask(), mask);
    }

    #[rstest]
    #[case::short(12)]
    #[case::long(20)]
    fn borrowed_encoding_rejects_a_logical_chunk_of_another_length(#[case] len: usize) {
        let error = PreparedChunk::encode_filtered(
            &mut FilterScratch::new(),
            &shuffles(1),
            filters::basic_chunk_context(&[4], 4),
            &vec![7; len],
        )
        .unwrap_err();
        assert_eq!(
            error,
            FormatError::Internal(format!(
                "a chunk prepared for storage holds {len} of its 16 logical bytes"
            ))
        );
    }

    #[rstest]
    #[case::supplied_prefix(Some(i32_bytes(&[10, 11])), &[10, 11, 12, 13], &[14, -99, -99, -99])]
    #[case::unallocated_prefix(None, &[-99, -99, 12, 13], &[14, -99, -99, -99])]
    fn append_tail_assembles_prefix_appended_values_and_fill_padding(
        #[case] live_prefix: Option<Vec<u8>>,
        #[case] first_expected: &[i32; 4],
        #[case] second_expected: &[i32; 4],
    ) {
        let fill_bytes = (-99_i32).to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), convert::nz(4));
        let prepared = PreparedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            filters::basic_chunk_context(&[4], 4),
            AppendTailRequest {
                flags: ChunkedLayoutFlags::NONE,
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim: 6,
                new_dim: 9,
                live_prefix,
                appended: &i32_bytes(&[12, 13, 14]),
                fill,
            },
        )
        .unwrap();
        assert!(prepared.completed_tail.is_none());
        assert_eq!(prepared.chunks.len(), 2);
        assert_eq!(prepared.chunks[0].bytes(), i32_bytes(first_expected));
        assert_eq!(prepared.chunks[0].filter_mask(), 0);
        assert_eq!(prepared.chunks[1].bytes(), i32_bytes(second_expected));
        assert_eq!(prepared.chunks[1].filter_mask(), 0);
    }

    #[rstest]
    #[case::partial_stays_partial(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        5,
        6,
        &[0],
        &[false],
    )]
    #[case::partial_completes_under_dual_extent_visibility(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        6,
        9,
        &[0b1, 0],
        &[false, false],
    )]
    #[case::partial_completes_and_adds_full_chunk_under_dual_extent_visibility(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        6,
        13,
        &[0b1, 0, 0],
        &[false, true, false],
    )]
    #[case::partial_completes_under_published_only_visibility(
        AppendExtentVisibility::PublishedOnly,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        6,
        9,
        &[0, 0],
        &[true, false],
    )]
    #[case::filtered_partial_edges_always_filter(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::NONE,
        6,
        9,
        &[0, 0],
        &[true, true],
    )]
    fn append_tail_selects_chunk_encoding_for_visibility_and_flags(
        #[case] visibility: AppendExtentVisibility,
        #[case] flags: ChunkedLayoutFlags,
        #[case] current_dim: u64,
        #[case] new_dim: u64,
        #[case] expected_masks: &[u32],
        #[case] expected_filtered: &[bool],
    ) {
        let pipeline = shuffles(1);
        let ctx = filters::basic_chunk_context(&[4], 4);
        let partial = usize::try_from(current_dim % 4).unwrap();
        let added = usize::try_from(new_dim - current_dim).unwrap();
        let prefix_values: Vec<i32> = (100..100 + i32::try_from(partial).unwrap()).collect();
        let appended_values: Vec<i32> = (200..200 + i32::try_from(added).unwrap()).collect();
        let mut scratch = FilterScratch::new();
        let prepared = PreparedAppendChunks::encode(
            &mut scratch,
            Some(&pipeline),
            ctx,
            AppendTailRequest {
                flags,
                visibility,
                current_dim,
                new_dim,
                live_prefix: (partial > 0).then(|| i32_bytes(&prefix_values)),
                appended: &i32_bytes(&appended_values),
                fill: FillPattern::ZERO,
            },
        )
        .unwrap();
        assert!(prepared.completed_tail.is_none());
        assert_eq!(prepared.chunks.len(), expected_masks.len());
        let mut combined = prefix_values;
        combined.extend_from_slice(&appended_values);
        for (index, ((chunk, &mask), &is_filtered)) in prepared
            .chunks
            .iter()
            .zip(expected_masks)
            .zip(expected_filtered)
            .enumerate()
        {
            assert_eq!(chunk.filter_mask(), mask, "chunk {index}");
            let mut logical = [0_i32; 4];
            let start = index * 4;
            for (slot, value) in logical.iter_mut().enumerate() {
                if let Some(&item) = combined.get(start + slot) {
                    *value = item;
                }
            }
            let raw = i32_bytes(&logical);
            let expected_bytes = if is_filtered {
                PreparedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &raw)
                    .unwrap()
                    .bytes()
                    .to_vec()
            } else {
                raw
            };
            assert_eq!(chunk.bytes(), expected_bytes.as_slice(), "chunk {index}");
        }
    }

    #[rstest]
    #[case::dual_extent_completed_unfiltered_tail(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        6,
        8,
        true,
        0b1
    )]
    #[case::dual_extent_still_partial_tail(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        5,
        7,
        false,
        0
    )]
    #[case::published_only_completed_unfiltered_tail(
        AppendExtentVisibility::PublishedOnly,
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        6,
        8,
        false,
        0
    )]
    #[case::dual_extent_filtered_partial_edges(
        AppendExtentVisibility::CurrentAndPublished,
        ChunkedLayoutFlags::NONE,
        6,
        8,
        false,
        0
    )]
    fn append_tail_encodes_completed_tail_only_when_lossy_unfiltered_tail_completes(
        #[case] visibility: AppendExtentVisibility,
        #[case] flags: ChunkedLayoutFlags,
        #[case] current_dim: u64,
        #[case] new_dim: u64,
        #[case] expects_completed_tail: bool,
        #[case] expected_first_mask: u32,
    ) {
        let datatype = Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                4,
                DatatypeByteOrder::LittleEndian,
                FloatingPointLayout::IEEE754_BINARY32,
            )
            .unwrap(),
        );
        let ctx = filters::chunk_context_from_datatype(&[4], &datatype).unwrap();
        let pipeline = lossy_float_scale_offset(ctx);
        let partial = usize::try_from(current_dim % 4).unwrap();
        let added = usize::try_from(new_dim - current_dim).unwrap();
        let prefix_values: Vec<f32> = (0..partial).map(|i| 1.25 + i as f32).collect();
        let appended_values: Vec<f32> = (0..added).map(|i| 10.5 + i as f32).collect();
        let mut scratch = FilterScratch::new();
        let prepared = PreparedAppendChunks::encode(
            &mut scratch,
            Some(&pipeline),
            ctx,
            AppendTailRequest {
                flags,
                visibility,
                current_dim,
                new_dim,
                live_prefix: Some(f32_bytes(&prefix_values)),
                appended: &f32_bytes(&appended_values),
                fill: FillPattern::ZERO,
            },
        )
        .unwrap();
        assert_eq!(prepared.chunks.len(), 1);
        assert_eq!(prepared.chunks[0].filter_mask(), expected_first_mask);
        assert_eq!(prepared.completed_tail.is_some(), expects_completed_tail);
        if let Some(completed) = &prepared.completed_tail {
            assert_eq!(completed.filter_mask(), 0);
            let mut full = f32_bytes(&prefix_values);
            full.extend_from_slice(&f32_bytes(&appended_values));
            let expected =
                PreparedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &full).unwrap();
            assert_eq!(completed.bytes(), expected.bytes());
            assert_eq!(prepared.chunks[0].bytes(), full.as_slice());
        }
    }

    #[rstest]
    #[case::chunk_aligned_empty_append(4, 4, None, 0)]
    #[case::partial_empty_append(5, 5, Some(i32_bytes(&[7])), 1)]
    fn append_tail_encodes_only_partial_tail_for_zero_element_appends(
        #[case] current_dim: u64,
        #[case] new_dim: u64,
        #[case] live_prefix: Option<Vec<u8>>,
        #[case] expected_chunks: usize,
    ) {
        let prepared = PreparedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            filters::basic_chunk_context(&[4], 4),
            AppendTailRequest {
                flags: ChunkedLayoutFlags::NONE,
                visibility: AppendExtentVisibility::PublishedOnly,
                current_dim,
                new_dim,
                live_prefix,
                appended: &[],
                fill: FillPattern::ZERO,
            },
        )
        .unwrap();
        assert!(prepared.completed_tail.is_none());
        assert_eq!(prepared.chunks.len(), expected_chunks);
    }

    #[test]
    fn append_tail_rejects_unknown_fill_when_padding_is_needed() {
        let error = PreparedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            filters::basic_chunk_context(&[4], 4),
            AppendTailRequest {
                flags: ChunkedLayoutFlags::NONE,
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim: 0,
                new_dim: 2,
                live_prefix: None,
                appended: &i32_bytes(&[1, 2]),
                fill: FillPattern::UNKNOWN,
            },
        )
        .unwrap_err();
        assert_eq!(error, FormatError::UnreadableFillValue);
    }

    #[rstest]
    #[case::rank_two(
        &[2, 2],
        0,
        1,
        None,
        &[1, 2, 3, 4],
        "append chunk preparation requires a rank-1 chunk geometry",
    )]
    #[case::zero_chunk_dim(
        &[0],
        0,
        1,
        None,
        &[1, 2, 3, 4],
        "chunk dimension must be nonzero",
    )]
    #[case::shrinking_extent(
        &[4],
        4,
        3,
        None,
        &[],
        "new append extent precedes the current extent",
    )]
    #[case::mismatched_appended_length(
        &[4],
        0,
        2,
        None,
        &[1, 2, 3, 4],
        "append byte count differs from its element count",
    )]
    #[case::mismatched_prefix_length(
        &[4],
        5,
        6,
        Some(vec![0; 8]),
        &[1, 2, 3, 4],
        "live prefix byte count differs from the partial tail length",
    )]
    fn append_tail_rejects_invalid_requests(
        #[case] chunk_dims: &[u64],
        #[case] current_dim: u64,
        #[case] new_dim: u64,
        #[case] live_prefix: Option<Vec<u8>>,
        #[case] appended: &[u8],
        #[case] reason: &'static str,
    ) {
        let error = PreparedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            filters::basic_chunk_context(chunk_dims, 4),
            AppendTailRequest {
                flags: ChunkedLayoutFlags::NONE,
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim,
                new_dim,
                live_prefix,
                appended,
                fill: FillPattern::ZERO,
            },
        )
        .unwrap_err();
        assert_eq!(error, FormatError::InvalidChunkGeometry(reason));
    }

    #[test]
    fn single_append_chunk_encodes_partial_completion_and_completed_tail() {
        let datatype = Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                4,
                DatatypeByteOrder::LittleEndian,
                FloatingPointLayout::IEEE754_BINARY32,
            )
            .unwrap(),
        );
        let ctx = filters::chunk_context_from_datatype(&[4], &datatype).unwrap();
        let pipeline = lossy_float_scale_offset(ctx);
        let mut scratch = FilterScratch::new();
        let prepared = PreparedSingleAppendChunk::encode(
            &mut scratch,
            Some(&pipeline),
            ctx,
            AppendTailRequest {
                flags: ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim: 2,
                new_dim: 4,
                live_prefix: Some(f32_bytes(&[1.25, 2.25])),
                appended: &f32_bytes(&[3.5, 4.5]),
                fill: FillPattern::ZERO,
            },
        )
        .unwrap();
        let full = f32_bytes(&[1.25, 2.25, 3.5, 4.5]);
        assert_eq!(prepared.chunk.bytes(), full.as_slice());
        assert_eq!(prepared.chunk.filter_mask(), 0b1);
        let completed = prepared.completed_tail.unwrap();
        assert_eq!(completed.filter_mask(), 0);
        let expected = PreparedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &full).unwrap();
        assert_eq!(completed.bytes(), expected.bytes());
    }

    #[rstest]
    #[case::empty(0, 0, &[])]
    #[case::two_chunks(0, 5, &[1, 2, 3, 4, 5])]
    #[case::past_first_slot(4, 5, &[5])]
    fn single_append_chunk_rejects_requests_outside_slot_zero(
        #[case] current_dim: u64,
        #[case] new_dim: u64,
        #[case] values: &[i32],
    ) {
        let error = PreparedSingleAppendChunk::encode(
            &mut FilterScratch::new(),
            None,
            filters::basic_chunk_context(&[4], 4),
            AppendTailRequest {
                flags: ChunkedLayoutFlags::NONE,
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim,
                new_dim,
                live_prefix: None,
                appended: &i32_bytes(values),
                fill: FillPattern::ZERO,
            },
        )
        .unwrap_err();
        assert_eq!(
            error,
            FormatError::InvalidChunkGeometry("single-chunk append must span exactly one chunk")
        );
    }

    #[test]
    fn prepared_chunk_payload_encodes_filtered_and_partial_edge_chunks_without_index_state() {
        let mut options = ChunkOptions {
            chunk_dims: Some(vec![4]),
            partial_edge_filtering: Some(PartialEdgeFiltering::Skip),
            ..ChunkOptions::default()
        };
        options.set_filter(FilterKind::Shuffle);
        let fill_bytes = (-7_i32).to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), convert::nz(4));
        let raw = i32_bytes(&[1, 2, 3, 4, 5, 6]);
        let payload = PreparedChunkPayload::encode(
            &options,
            filters::basic_chunk_context(&[4], 4),
            &[6],
            fill,
            FillTime::IfSet,
            StorageAllocation::Allocated,
            &raw,
        )
        .unwrap();
        assert_eq!(payload.chunk_bytes(), 16);
        assert_eq!(
            payload.flags(),
            ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS)
        );
        assert!(payload.pipeline_message().is_some());
        assert_eq!(payload.chunks().len(), 2);
        assert_eq!(payload.chunks()[0].filter_mask(), 0);
        assert_ne!(payload.chunks()[0].bytes(), i32_bytes(&[1, 2, 3, 4]));
        assert_eq!(payload.chunks()[1].filter_mask(), 0);
        assert_eq!(payload.chunks()[1].bytes(), i32_bytes(&[5, 6, -7, -7]));
    }

    #[test]
    fn prepared_chunk_payload_preserves_retained_unallocated_pipeline_without_chunks() {
        let (_, retained) = RetainedFilterPipeline::from_resolved(ResolvedBody::Shared(
            OwnedBody::exact_object(shuffles(1).to_bytes()),
        ))
        .unwrap();
        let expected = retained.as_bytes().to_vec();
        let options = ChunkOptions {
            chunk_dims: Some(vec![4]),
            unallocated_pipeline: Some(retained),
            ..ChunkOptions::default()
        };
        let payload = PreparedChunkPayload::encode(
            &options,
            filters::basic_chunk_context(&[4], 4),
            &[6],
            FillPattern::ZERO,
            FillTime::IfSet,
            StorageAllocation::Unallocated,
            &[],
        )
        .unwrap();
        assert!(payload.chunks().is_empty());
        assert_eq!(payload.chunk_bytes(), 16);
        assert_eq!(payload.pipeline_message(), Some(expected.as_slice()));
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn lossy_float_scale_offset(ctx: ChunkContext<'_>) -> FilterPipeline {
        let client_data = scaleoffset::build_cd_values(
            ScaleOffset::FloatDScale(2),
            ctx.scale_offset_type.unwrap(),
            ctx.element_size.get(),
            4,
            scaleoffset::scale_offset_fill_with_value(FillAvailability::Defined, FillPattern::ZERO)
                .unwrap(),
        )
        .unwrap();
        FilterPipeline::new(
            FILTER_PIPELINE_VERSION_TWO,
            vec![FilterDescription {
                filter_id: FILTER_SCALEOFFSET,
                name: None,
                flags: 0,
                client_data,
            }],
        )
        .unwrap()
    }

    fn shuffles(count: usize) -> FilterPipeline {
        FilterPipeline::new(
            FILTER_PIPELINE_VERSION_TWO,
            vec![
                FilterDescription {
                    filter_id: FILTER_SHUFFLE,
                    name: None,
                    flags: 0,
                    client_data: Vec::new(),
                };
                count
            ],
        )
        .unwrap()
    }
}

//! The chunks a dataset creation, an append, or a chunked overwrite writes, encoded for the extent
//! the write publishes and, in an in-place append, for the extent before it.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::__private::PipelineFilterMask;
use hdf5_pure_core::{FillTime, FormatError};
use hdf5_pure_filter::__private::{ChunkContext, FilterScratch};
use hdf5_pure_format::__private::{ChunkedLayoutFlags, FilterPipeline, Narrow as _};
use hdf5_pure_metadata::__private::FilterStepsRef;
use hdf5_pure_metadata::__private::chunk_index::ChunkFiltering;

use crate::chunk_gathering::ChunkTraversal;
use crate::data_geometry::LogicalChunkSize;
use crate::fill_value::FillPattern;
use crate::filters;
use crate::read_execution::ChunkDecoding;

/// Whether the writer allocates element storage for the declared dataspace.
///
/// An unallocated dataset can have a nonempty shape. Reads return the fill value for elements
/// without storage. Callers select the allocation policy independently of the shape and payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageAllocation {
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

/// Encoded chunks and width-independent metadata for a chunked dataset.
///
/// [`EncodedChunkPayload::encode_allocated`] encodes dataset element bytes into chunks, and
/// [`EncodedChunkPayload::unallocated`] creates an unallocated payload with an empty chunk list.
/// Both run without file widths or chunk-index planning.
#[derive(Debug)]
pub struct EncodedChunkPayload {
    chunks: Vec<EncodedChunk>,
    chunk_dims_u32: Vec<u32>,
    element_size: NonZeroU32,
    chunk_bytes: u32,
    flags: ChunkedLayoutFlags,
    allocation: StorageAllocation,
    pipeline_message: Option<Vec<u8>>,
}

impl EncodedChunkPayload {
    /// Encodes dataset chunks from `raw_data` into an allocated payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if a chunk exceeds [`u32::MAX`] bytes,
    /// [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension exceeds [`u32::MAX`],
    /// or [`FormatError::ValueTooLargeForPlatform`] if an element size or chunk length exceeds
    /// [`usize::MAX`]. Propagates chunk encoding errors from [`EncodedChunk::encode_dataset`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the allocated payload constructor takes the independent chunk-encoding inputs directly"
    )]
    pub fn encode_allocated(
        scratch: &mut FilterScratch,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        flags: ChunkedLayoutFlags,
        shape: &[u64],
        fill: FillPattern<'_>,
        fill_time: FillTime,
        raw_data: &[u8],
    ) -> Result<Self, FormatError> {
        let chunk_dims = ctx.chunk_dims;
        let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
        let chunk_bytes: u32 = LogicalChunkSize::bounded(chunk_dims, element_size)?.narrow()?;
        let pipeline_message = pipeline.map(FilterPipeline::to_bytes);
        let chunks = EncodedChunk::encode_dataset(
            scratch,
            pipeline,
            ctx,
            flags,
            shape,
            fill.for_fill_time(fill_time),
            raw_data,
        )?;
        let chunk_dims_u32 = narrow_chunk_dims(chunk_dims)?;
        Ok(Self {
            chunks,
            chunk_dims_u32,
            element_size: ctx.element_size,
            chunk_bytes,
            flags,
            allocation: StorageAllocation::Allocated,
            pipeline_message,
        })
    }

    /// Builds an unallocated payload with an empty chunk list and an optional filter pipeline
    /// message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if a chunk exceeds [`u32::MAX`] bytes,
    /// [`FormatError::ValueTooLargeForRepresentation`] if a chunk dimension exceeds [`u32::MAX`],
    /// or [`FormatError::ValueTooLargeForPlatform`] if an element size or chunk length exceeds
    /// [`usize::MAX`].
    pub fn unallocated(
        ctx: ChunkContext<'_>,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<Vec<u8>>,
    ) -> Result<Self, FormatError> {
        let chunk_dims = ctx.chunk_dims;
        let element_size = ctx.element_size.narrow::<NonZeroUsize>()?;
        let chunk_bytes: u32 = LogicalChunkSize::bounded(chunk_dims, element_size)?.narrow()?;
        let chunk_dims_u32 = narrow_chunk_dims(chunk_dims)?;
        Ok(Self {
            chunks: Vec::new(),
            chunk_dims_u32,
            element_size: ctx.element_size,
            chunk_bytes,
            flags,
            allocation: StorageAllocation::Unallocated,
            pipeline_message,
        })
    }

    #[cfg(test)]
    fn chunks(&self) -> &[EncodedChunk] {
        &self.chunks
    }

    #[cfg(test)]
    fn chunk_bytes(&self) -> u32 {
        self.chunk_bytes
    }

    #[cfg(test)]
    fn flags(&self) -> ChunkedLayoutFlags {
        self.flags
    }

    #[cfg(test)]
    fn pipeline_message(&self) -> Option<&[u8]> {
        self.pipeline_message.as_deref()
    }

    /// Consumes the payload and returns its encoded chunks and metadata.
    pub fn into_parts(self) -> EncodedChunkPayloadParts {
        let Self {
            chunks,
            chunk_dims_u32,
            element_size,
            chunk_bytes,
            flags,
            allocation,
            pipeline_message,
        } = self;
        EncodedChunkPayloadParts {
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

/// Owned fields extracted from [`EncodedChunkPayload`] for chunk-index assembly.
#[derive(Debug)]
pub struct EncodedChunkPayloadParts {
    pub chunks: Vec<EncodedChunk>,
    pub chunk_dims_u32: Vec<u32>,
    pub element_size: NonZeroU32,
    pub chunk_bytes: u32,
    pub flags: ChunkedLayoutFlags,
    pub allocation: StorageAllocation,
    pub pipeline_message: Option<Vec<u8>>,
}

/// A chunk ready to be written: its stored bytes, and whether a reader runs them through the
/// filter pipeline, with the mask of a filtered chunk.
#[derive(Debug)]
pub struct EncodedChunk {
    bytes: Vec<u8>,
    filtering: ChunkFiltering,
}

impl EncodedChunk {
    /// Encodes the whole chunks of a dataset in dense row-major order.
    ///
    /// The encoder borrows complete contiguous input from `raw` for filtered chunks or gathers
    /// into one reusable full-chunk buffer. For chunks stored without filtering, the writer
    /// reuses gathered buffers as the stored bytes. Encoded chunks remain in the returned
    /// collection for layout planning and emission.
    ///
    /// The elements of a chunk past `shape` take `fill`. Where `flags` has
    /// `DONT_FILTER_PARTIAL_BOUND_CHUNKS` set, a chunk that extends past `shape` is stored as its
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
    pub fn encode_dataset(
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
            let encoded = match (encoding, pipeline) {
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
                (ChunkEncoding::Filtered, None)
                | (ChunkEncoding::FiltersSkipped | ChunkEncoding::Unfiltered, Some(_) | None) => {
                    let mut logical = vec![0; chunk.byte_len()];
                    chunk.gather(raw, fill, &mut logical)?;
                    Self::encode(scratch, pipeline, ctx, encoding, logical)?
                }
            };
            chunks.push(encoded);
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
    pub fn encode(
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
    pub fn encode_filtered(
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
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the allocated byte capacity retained by this chunk.
    pub fn storage_capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Returns the length of [`bytes`](Self::bytes), the chunk size the index record stores.
    pub fn stored_size(&self) -> u64 {
        self.bytes.len().to_u64()
    }

    /// Returns the filter mask the index record stores.
    pub fn filter_mask(&self) -> u32 {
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
pub struct EncodedSingleAppendChunk {
    /// The encoded chunk for slot zero.
    pub chunk: EncodedChunk,
    /// A filtered replacement for [`chunk`](Self::chunk) when a partial edge chunk becomes full
    /// under [`AppendExtentVisibility::CurrentAndPublished`], a lossy pipeline, and
    /// `DONT_FILTER_PARTIAL_BOUND_CHUNKS`.
    pub completed_tail: Option<EncodedChunk>,
}

impl EncodedSingleAppendChunk {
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
    /// [`EncodedChunk::encode`].
    pub fn encode(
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
pub struct EncodedAppendChunks {
    /// The encoded chunks covering the append's affected slots in ascending slot order.
    pub chunks: Vec<EncodedChunk>,
    /// A filtered replacement for the first chunk in [`chunks`](Self::chunks) when a partial edge
    /// chunk becomes full under [`AppendExtentVisibility::CurrentAndPublished`], a lossy pipeline,
    /// and `DONT_FILTER_PARTIAL_BOUND_CHUNKS`.
    pub completed_tail: Option<EncodedChunk>,
}

impl EncodedAppendChunks {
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
    /// [`LogicalChunkSize::bounded`] and [`EncodedChunk::encode`].
    pub fn encode(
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
    ) -> Result<(EncodedChunk, Option<EncodedChunk>), FormatError> {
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
                EncodedChunk::encode_filtered(scratch, pipeline, ctx, logical)?,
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
            Some(EncodedChunk::encode_filtered(
                scratch, pipeline, ctx, &logical,
            )?)
        } else {
            None
        };

        Ok((
            EncodedChunk::encode(scratch, pipeline, ctx, encoding, logical)?,
            completed_tail,
        ))
    }
}

/// Parameters for encoding the chunk slots touched by a rank-1 append.
#[derive(Debug)]
pub struct AppendTailRequest<'a> {
    /// Layout flags governing whether partial edge chunks skip the filter pipeline.
    pub flags: ChunkedLayoutFlags,
    /// Dataset extents a reader may observe while the append writes its chunks.
    pub visibility: AppendExtentVisibility,
    /// Dataset extent before the append, in elements.
    pub current_dim: u64,
    /// Dataset extent after the append, in elements.
    pub new_dim: u64,
    /// Live element bytes read from an existing partial tail chunk, or [`None`] when the append
    /// starts on a chunk boundary or the partial tail slot is unallocated.
    pub live_prefix: Option<Vec<u8>>,
    /// Raw element bytes to append from `current_dim` to `new_dim`.
    pub appended: &'a [u8],
    /// Fill pattern applied to unallocated prefix bytes and trailing padding past `new_dim`.
    pub fill: FillPattern<'a>,
}

/// The dataset extents a reader may observe for chunks written during an append.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppendExtentVisibility {
    /// A reader may observe either the current extent or the published extent.
    ///
    /// A chunk whose decoding differs between the two extents is stored with
    /// [`ChunkEncoding::FiltersSkipped`]. When a partial edge chunk becomes full under a lossy
    /// pipeline and `DONT_FILTER_PARTIAL_BOUND_CHUNKS`, the encoder also produces a filtered
    /// replacement.
    CurrentAndPublished,
    /// A reader observes only the published extent.
    ///
    /// The encoder selects each chunk's encoding from `new_dim` and does not produce a filtered
    /// replacement.
    PublishedOnly,
}

/// The form in which a chunk is written, and the filter mask its index record stores.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkEncoding {
    /// The output of the filter pipeline, with a filter mask of 0.
    Filtered,
    /// The chunk's data, with a filter mask that skips every filter of the pipeline.
    FiltersSkipped,
    /// The chunk's data, with a filter mask of 0.
    Unfiltered,
}

impl ChunkEncoding {
    /// Returns the encoding for a chunk at `offsets` against the dataset extent `ds_dims`.
    fn for_extent(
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
    fn decodable_by(current: Option<ChunkDecoding>, published: ChunkDecoding) -> Self {
        match (current, published) {
            (Some(ChunkDecoding::Verbatim), ChunkDecoding::Pipeline)
            | (Some(ChunkDecoding::Pipeline), ChunkDecoding::Verbatim) => Self::FiltersSkipped,
            (None, published)
            | (Some(ChunkDecoding::Pipeline), published @ ChunkDecoding::Pipeline)
            | (Some(ChunkDecoding::Verbatim), published @ ChunkDecoding::Verbatim) => {
                Self::for_decoding(published)
            }
        }
    }

    /// Returns the encoding that a reader which decodes the chunk as `decoding` decodes to the
    /// chunk's data.
    fn for_decoding(decoding: ChunkDecoding) -> Self {
        match decoding {
            ChunkDecoding::Pipeline => Self::Filtered,
            ChunkDecoding::Verbatim => Self::Unfiltered,
        }
    }
}

fn narrow_chunk_dims(chunk_dims: &[u64]) -> Result<Vec<u32>, FormatError> {
    let mut chunk_dims_u32 = Vec::with_capacity(chunk_dims.len());
    for &dimension in chunk_dims {
        chunk_dims_u32.push(dimension.narrow()?);
    }
    Ok(chunk_dims_u32)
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
    use hdf5_pure_core::{
        Datatype, DatatypeByteOrder, FillTime, FloatingPointLayout, FloatingPointType, OffsetWidth,
        ScaleOffset,
    };
    use hdf5_pure_filter::__private::{FILTER_SCALEOFFSET, FILTER_SHUFFLE, FillAvailability};
    use hdf5_pure_format::__private::{
        DONT_FILTER_PARTIAL_BOUND_CHUNKS, FILTER_PIPELINE_VERSION_TWO, FilterDescription,
    };
    use rstest::rstest;

    use super::*;
    use crate::scaleoffset;

    #[rstest]
    #[case::no_filters(0, 0)]
    #[case::one_filter(1, 0b1)]
    #[case::two_filters(2, 0b11)]
    #[case::mask_width(32, u32::MAX)]
    fn a_chunk_stored_with_every_filter_skipped_has_one_mask_bit_per_filter(
        #[case] filters: usize,
        #[case] filter_mask: u32,
    ) {
        let chunk = EncodedChunk::encode(
            &mut FilterScratch::new(),
            Some(&shuffles(filters)),
            basic_chunk_context(&[4], 4),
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
        let err = EncodedChunk::encode(
            &mut FilterScratch::new(),
            Some(&pipeline),
            basic_chunk_context(&[4], 4),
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
        let chunk = EncodedChunk::encode(
            &mut FilterScratch::new(),
            pipeline.as_ref(),
            basic_chunk_context(&[4], 4),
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
        let error = EncodedChunk::encode_filtered(
            &mut FilterScratch::new(),
            &shuffles(1),
            basic_chunk_context(&[4], 4),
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
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let encoded = EncodedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            basic_chunk_context(&[4], 4),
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
        assert!(encoded.completed_tail.is_none());
        assert_eq!(encoded.chunks.len(), 2);
        assert_eq!(encoded.chunks[0].bytes(), i32_bytes(first_expected));
        assert_eq!(encoded.chunks[0].filter_mask(), 0);
        assert_eq!(encoded.chunks[1].bytes(), i32_bytes(second_expected));
        assert_eq!(encoded.chunks[1].filter_mask(), 0);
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
        let ctx = basic_chunk_context(&[4], 4);
        let partial = usize::try_from(current_dim % 4).unwrap();
        let added = usize::try_from(new_dim - current_dim).unwrap();
        let prefix_values: Vec<i32> = (100..100 + i32::try_from(partial).unwrap()).collect();
        let appended_values: Vec<i32> = (200..200 + i32::try_from(added).unwrap()).collect();
        let mut scratch = FilterScratch::new();
        let encoded = EncodedAppendChunks::encode(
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
        assert!(encoded.completed_tail.is_none());
        assert_eq!(encoded.chunks.len(), expected_masks.len());
        let mut combined = prefix_values;
        combined.extend_from_slice(&appended_values);
        for (index, ((chunk, &mask), &is_filtered)) in encoded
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
                EncodedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &raw)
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
        let ctx =
            filters::chunk_context_from_datatype(&[4], &datatype, OffsetWidth::Eight).unwrap();
        let pipeline = lossy_float_scale_offset(ctx);
        let partial = usize::try_from(current_dim % 4).unwrap();
        let added = usize::try_from(new_dim - current_dim).unwrap();
        let prefix_values: Vec<f32> = (0..partial).map(|i| 1.25 + i as f32).collect();
        let appended_values: Vec<f32> = (0..added).map(|i| 10.5 + i as f32).collect();
        let mut scratch = FilterScratch::new();
        let encoded = EncodedAppendChunks::encode(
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
        assert_eq!(encoded.chunks.len(), 1);
        assert_eq!(encoded.chunks[0].filter_mask(), expected_first_mask);
        assert_eq!(encoded.completed_tail.is_some(), expects_completed_tail);
        if let Some(completed) = &encoded.completed_tail {
            assert_eq!(completed.filter_mask(), 0);
            let mut full = f32_bytes(&prefix_values);
            full.extend_from_slice(&f32_bytes(&appended_values));
            let expected =
                EncodedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &full).unwrap();
            assert_eq!(completed.bytes(), expected.bytes());
            assert_eq!(encoded.chunks[0].bytes(), full.as_slice());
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
        let encoded = EncodedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            basic_chunk_context(&[4], 4),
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
        assert!(encoded.completed_tail.is_none());
        assert_eq!(encoded.chunks.len(), expected_chunks);
    }

    #[test]
    fn append_tail_rejects_unknown_fill_when_padding_is_needed() {
        let error = EncodedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            basic_chunk_context(&[4], 4),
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
        let error = EncodedAppendChunks::encode(
            &mut FilterScratch::new(),
            None,
            basic_chunk_context(chunk_dims, 4),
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
        let ctx =
            filters::chunk_context_from_datatype(&[4], &datatype, OffsetWidth::Eight).unwrap();
        let pipeline = lossy_float_scale_offset(ctx);
        let mut scratch = FilterScratch::new();
        let encoded = EncodedSingleAppendChunk::encode(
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
        assert_eq!(encoded.chunk.bytes(), full.as_slice());
        assert_eq!(encoded.chunk.filter_mask(), 0b1);
        let completed = encoded.completed_tail.unwrap();
        assert_eq!(completed.filter_mask(), 0);
        let expected = EncodedChunk::encode_filtered(&mut scratch, &pipeline, ctx, &full).unwrap();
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
        let error = EncodedSingleAppendChunk::encode(
            &mut FilterScratch::new(),
            None,
            basic_chunk_context(&[4], 4),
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
    fn encoded_chunk_payload_encodes_filtered_and_partial_edge_chunks_without_index_state() {
        let pipeline = shuffles(1);
        let fill_bytes = (-7_i32).to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));
        let raw = i32_bytes(&[1, 2, 3, 4, 5, 6]);
        let payload = EncodedChunkPayload::encode_allocated(
            &mut FilterScratch::new(),
            Some(&pipeline),
            basic_chunk_context(&[4], 4),
            ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
            &[6],
            fill,
            FillTime::IfSet,
            &raw,
        )
        .unwrap();
        assert_eq!(payload.chunk_bytes(), 16);
        assert_eq!(
            payload.flags(),
            ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS)
        );
        assert_eq!(
            payload.pipeline_message(),
            Some(pipeline.to_bytes().as_slice())
        );
        assert_eq!(payload.chunks().len(), 2);
        assert_eq!(payload.chunks()[0].filter_mask(), 0);
        assert_ne!(payload.chunks()[0].bytes(), i32_bytes(&[1, 2, 3, 4]));
        assert_eq!(payload.chunks()[1].filter_mask(), 0);
        assert_eq!(payload.chunks()[1].bytes(), i32_bytes(&[5, 6, -7, -7]));
    }

    #[test]
    fn encoded_chunk_payload_preserves_unallocated_pipeline_message_without_chunks() {
        let expected = shuffles(1).to_bytes();
        let payload = EncodedChunkPayload::unallocated(
            basic_chunk_context(&[4], 4),
            ChunkedLayoutFlags::NONE,
            Some(expected.clone()),
        )
        .unwrap();
        assert!(payload.chunks().is_empty());
        assert_eq!(payload.chunk_bytes(), 16);
        assert_eq!(payload.pipeline_message(), Some(expected.as_slice()));
    }

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn basic_chunk_context<'a>(chunk_dims: &'a [u64], element_size: u32) -> ChunkContext<'a> {
        ChunkContext {
            element_size: NonZeroU32::new(element_size).unwrap(),
            chunk_dims,
            scale_offset_type: None,
            element_type: None,
        }
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn lossy_float_scale_offset(ctx: ChunkContext<'_>) -> FilterPipeline {
        let client_data = hdf5_pure_filter::__private::build_scale_offset_cd_values(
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

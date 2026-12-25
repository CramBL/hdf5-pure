//! Chunk splitting, index planning, layout sizing, and chunked-region emission.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

#[cfg(test)]
use hdf5_pure_core::FillTime;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
#[cfg(test)]
use hdf5_pure_data::__private::ChunkTraversal;
use hdf5_pure_data::__private::EncodedChunk;
use hdf5_pure_data::__private::EncodedChunkPayload;
use hdf5_pure_data::__private::EncodedChunkPayloadParts;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::LogicalChunkSize;
use hdf5_pure_filter::__private::ChunkContext;
use hdf5_pure_format::__private::ChunkIndexV4;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
#[cfg(test)]
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::ExtensibleArrayCreationParameters;
use hdf5_pure_format::__private::FIXED_ARRAY_PAGE_BITS;
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_format::__private::FilteredSingleChunk;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::IndexSlots;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::SlotOccupancy;
use hdf5_pure_format::__private::write;
use hdf5_pure_io::__private::ByteWriter;
use hdf5_pure_io::__private::EmissionError;
use hdf5_pure_metadata::__private::chunk_grid::{ChunkGrid, GridOrder};

use super::ArrayMeasure;
use super::ChunkOptions;
#[cfg(doc)]
use super::PartialEdgeFiltering;
use super::StorageAllocation;
#[cfg(doc)]
use super::VerbatimChunks;
use super::VerbatimPayload;
use crate::error::FormatError;

/// The maximum encoded bytes the writer permits for unoccupied chunk-index elements.
///
/// The writer applies this budget to unused logical slots for fixed arrays and unused elements
/// within allocated blocks for extensible arrays. Filtered element widths include stored sizes
/// and filter masks.
pub(super) const MAX_UNUSED_INDEX_BYTES: u64 = 32 << 20;

#[cfg(test)]
pub(super) const DEFAULT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

/// A buffered chunk region and its object-header messages for test fixtures.
#[cfg(test)]
pub(crate) struct ChunkedDataResult {
    /// Encoded chunk payloads followed by their index bytes.
    pub data_bytes: Vec<u8>,
    /// The `DataLayout` v4 message bytes.
    pub layout_message: Vec<u8>,
    /// The `FilterPipeline` message bytes, if any.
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
#[cfg(test)]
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

impl ChunkIndexKind {
    pub(crate) const fn public_index(self) -> crate::ChunkIndex {
        match self {
            Self::ExtensibleArray | Self::Unallocated(ChunkArrayKind::ExtensibleArray) => {
                crate::ChunkIndex::ExtensibleArray
            }
            Self::FixedArray | Self::Unallocated(ChunkArrayKind::FixedArray) => {
                crate::ChunkIndex::FixedArray
            }
            Self::SingleChunk => crate::ChunkIndex::SingleChunk,
        }
    }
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
        address: RelativeAddress,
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
        index_address: Option<RelativeAddress>,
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
        index_address: Option<RelativeAddress>,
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
        index_address: Option<RelativeAddress>,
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
    #[expect(
        clippy::expect_used,
        reason = "`new` built the same layout from these fields"
    )]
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

    /// Returns the encoded length of the Data Layout message in bytes.
    #[cfg(test)]
    pub(crate) fn encoded_size(&self) -> usize {
        self.as_prepared().encoded_size()
    }

    #[cfg(test)]
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        self.as_prepared().to_bytes().unwrap()
    }
}

/// Selects the chunk index kind from the maximum chunk grid and the stored chunk count.
///
/// libhdf5 reads a single-chunk layout only when the maximum shape fits in one chunk, and asserts
/// (`H5D__single_idx_get_addr`) if a dataset that can grow stores one. A single-chunk dataset
/// whose maximum shape allows more chunks therefore uses a Fixed Array.
pub(crate) fn chunk_index_kind(grid: &ChunkGrid, num_chunks: usize) -> ChunkIndexKind {
    match grid.slots() {
        // An unlimited dimension: no fixed slot count, so the extensible index.
        None => ChunkIndexKind::ExtensibleArray,
        _ if num_chunks == 0 => ChunkIndexKind::Unallocated(ChunkArrayKind::FixedArray),
        Some(1) => ChunkIndexKind::SingleChunk,
        Some(_) => ChunkIndexKind::FixedArray,
    }
}

pub(crate) fn planned_chunk_index(
    shape: &[u64],
    chunk_dims: &[u64],
    maxshape: Option<&[MaxExtent]>,
    allocation: StorageAllocation,
) -> Result<crate::ChunkIndex, FormatError> {
    let grid = index_grid(shape, chunk_dims, maxshape)?;
    Ok(select_index_kind(&grid, allocation, shape.contains(&0)).public_index())
}

/// Builds a placeholder chunked layout for object-header sizing before chunk placement.
pub(crate) fn placeholder_chunked_layout(
    widths: FormatWidths,
    shape: &[u64],
    chunk_dims: &[u64],
    element_size: NonZeroUsize,
    flags: ChunkedLayoutFlags,
    maxshape: Option<&[MaxExtent]>,
    has_filters: bool,
) -> Result<ChunkedLayout<'static>, FormatError> {
    let grid = index_grid(shape, chunk_dims, maxshape)?;
    let kind = select_index_kind(&grid, StorageAllocation::Allocated, shape.contains(&0));
    let dims_u32: Vec<u32> = chunk_dims
        .iter()
        .map(|&dim| dim.narrow())
        .collect::<Result<_, _>>()?;
    let single_chunk = [ChunkRecord {
        address: RelativeAddress::ZERO,
        stored_size: 1,
        filter_mask: 0,
    }];
    kind.build_layout(
        widths,
        flags,
        Cow::Owned(dims_u32),
        element_size,
        &single_chunk,
        Some(RelativeAddress::ZERO),
        has_filters,
    )
}

fn select_index_kind(
    grid: &ChunkGrid,
    allocation: StorageAllocation,
    has_zero_dim: bool,
) -> ChunkIndexKind {
    if allocation == StorageAllocation::Unallocated && has_zero_dim && grid.slots().is_none() {
        ChunkIndexKind::Unallocated(ChunkArrayKind::ExtensibleArray)
    } else {
        let has_chunks = allocation == StorageAllocation::Allocated && !has_zero_dim;
        chunk_index_kind(grid, usize::from(has_chunks))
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
    chunks: Vec<EncodedChunk>,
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
    /// How many slots the index spans. See [`IndexSlots`].
    index_slots: u64,
    pipeline_message: Option<Vec<u8>>,
}

impl CompressedChunkSet {
    /// Combines a planned chunk index with its encoded chunk payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `payload` and `index` have different chunk byte
    /// lengths, filter presence, allocation, or chunk counts.
    pub(crate) fn from_prepared(
        index: PlannedChunkIndex,
        payload: EncodedChunkPayload,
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
        let EncodedChunkPayloadParts {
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
    pub(crate) fn chunks(&self) -> &[EncodedChunk] {
        &self.chunks
    }

    /// Returns `true` if the dataset has a filter pipeline.
    #[cfg(test)]
    pub(crate) fn has_filters(&self) -> bool {
        self.has_filters
    }

    /// Returns the chunk indexing type and allocation state selected for this set.
    #[cfg(test)]
    pub(crate) fn kind(&self) -> ChunkIndexKind {
        self.kind
    }

    /// Returns the logical index slot of each chunk in [`Self::chunks`] order.
    #[cfg(test)]
    pub(crate) fn slot_of_chunk(&self) -> &[u64] {
        &self.slot_of_chunk
    }

    /// Returns the number of logical slots the chunk index spans, or `0` for layouts without a
    /// positional index.
    #[cfg(test)]
    pub(crate) fn slot_span(&self) -> u64 {
        self.index_slots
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
        address: RelativeAddress,
    ) -> Result<(Vec<ChunkRecord>, RelativeAddress), FormatError> {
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
    pub(crate) fn array_payload_at(
        &self,
        address: RelativeAddress,
    ) -> Result<Option<VerbatimPayload>, FormatError> {
        if self.kind.array_kind().is_none() || self.chunks.is_empty() {
            return Ok(None);
        }
        let (records, end) = self.records_at(address)?;
        let length = end.checked_distance_from(address).ok_or_else(|| {
            FormatError::Internal("chunk payload ends before its allocation".into())
        })?;
        Ok(Some(VerbatimPayload::from_parts(
            records,
            self.slot_of_chunk.clone(),
            self.index_slots,
            length,
        )))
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
        address: RelativeAddress,
    ) -> Result<RelativeAddress, FormatError> {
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
        address: RelativeAddress,
        index: RelativeAddress,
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
    /// The caller positions `writer` at the payload start. Borrows each chunk's encoded bytes.
    ///
    /// # Errors
    ///
    /// Returns the first error from [`ByteWriter::put`].
    pub(crate) fn emit_payload<W: ByteWriter>(&self, writer: &mut W) -> Result<(), W::Error> {
        self.chunks
            .iter()
            .try_for_each(|chunk| writer.put(chunk.bytes()))
    }

    /// Returns object-header messages with an undefined array index address.
    ///
    /// Returns [`None`] for single-chunk and allocated array layouts. The writer clones the
    /// prepared filter-pipeline message.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::header`].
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
        index: Option<RelativeAddress>,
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
        address: RelativeAddress,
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
    pub widths: FormatWidths,
    /// The array representation selected from the maximum chunk grid.
    pub kind: ChunkArrayKind,
    /// Occupied logical slots in ascending order.
    pub occupied: Cow<'a, [u64]>,
    /// The logical slot span, including unallocated slots.
    pub slots: u64,
    /// The unfiltered byte length of a full chunk.
    pub chunk_bytes: u64,
    /// Whether records include stored sizes and filter masks.
    pub filtered: bool,
}

impl<'a> ChunkArrayGeometry<'a> {
    /// Borrows ordered slot assignments or sorts an owned copy.
    pub(super) fn new(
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
    pub(crate) fn build_at(self, address: RelativeAddress) -> Result<Vec<u8>, FormatError> {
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
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "reached by `file_writer::preparation` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    pub(crate) fn write_at<E>(
        self,
        address: RelativeAddress,
        emit: impl FnMut(RelativeAddress, &[u8]) -> Result<(), E>,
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
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "reached by `file_writer::preparation` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    pub(crate) fn write_blocks_at<E>(
        self,
        addresses: &[RelativeAddress],
        emit: impl FnMut(RelativeAddress, &[u8]) -> Result<(), E>,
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
                address: RelativeAddress::new(0),
                stored_size: 0,
                filter_mask: 0,
            }],
            Some(RelativeAddress::new(0)),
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
/// [`EncodedChunk::encode_dataset`] for the chunks.
#[cfg(test)]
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
    // Note what this does to the two *budget* rejections further down. Both are
    // driven by the slots the index spans, an unallocated dataset's index spans
    // none, and so neither can fire for one however wide its maximum shape.
    // This holds even on a maximum shape rejected outright once a single chunk
    // is written. That is intentional: the index costs nothing
    // until something is stored, and rejecting a repack of a file the reference
    // library wrote would be worse. The budgets apply again
    // at the first chunk. The geometry `index_grid` itself rejects is a separate
    // matter and is unaffected because it never sees the count.
    let num_chunks = match allocation {
        StorageAllocation::Allocated => counts.iter().product::<u64>().to_usize()?,
        StorageAllocation::Unallocated => 0,
    };
    let kind = select_index_kind(&grid, allocation, shape.contains(&0));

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

    // A Fixed Array declares a slot for every chunk the maximum shape allows.
    // An Extensible Array only has to reach the last one written, and grows from
    // there as the dataset does. A layout with no positional index spans no
    // slots at all: the single-chunk layout stores its address in the layout
    // message, and an unallocated one stores an undefined address.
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
    // Array that is every slot but the chunks'. For an Extensible Array it is the
    // slack inside the blocks the chunks land in, since the others are not
    // written at all. This comes from the layout, because the span
    // overstates it by orders of magnitude for a sparse array.
    // Sorted already unless the rotation scattered them, which only an
    // Extensible Array past its first dimension does, so the ordinary write
    // borrows the plan without copying it.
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
            // address only so many slots. A chunk numbered past the last block
            // lands in no block at all, and the writer would drop it silently
            // while the reference library fails the read ("ring type mismatch
            // occurred for cache entry"). Rejected here because empty blocks
            // contribute zero bytes to the unused-element budget.
            let capacity = hdf5_pure_format::__private::extensible_array_capacity();
            if index_slots > capacity {
                return Err(FormatError::ChunkedReadError(format!(
                    "this shape and maximum shape number a chunk at element {} of the chunk \
                     index, past the {capacity} an extensible array can address; the chunk would \
                     be dropped\n\
                     HINT: chunk the dimensions the dataset does not grow along more coarsely, or \
                     give them a smaller maximum",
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
    let width_maximum =
        hdf5_pure_format::__private::stored_max_extent(widths.lengths, MaxExtent::unlimited());
    if let Some(width_maximum_size) = width_maximum.size()
        && maxshape.is_some_and(|maxshape| maxshape.contains(&width_maximum))
    {
        return FormatError::ChunkedReadError(format!(
            "at {}-byte lengths a maximum of {width_maximum_size}, the largest length the file \
             holds and the one an unlimited dimension is stored as, needs a chunk index holding \
             {allocated} elements for {num_chunks} chunk(s) at this chunk shape, so \
             {unused_bytes} bytes of it describe no chunk, past the {MAX_UNUSED_INDEX_BYTES} \
             this writer will emit\n\
             HINT: chunk the dimensions with that maximum more coarsely, or select eight-byte \
             lengths for a dimension declared unlimited",
            widths.lengths.get(),
        ));
    }
    FormatError::ChunkedReadError(format!(
        "this shape and maximum shape need a chunk index holding {allocated} elements for \
         {num_chunks} chunk(s), so {unused_bytes} bytes of it describe no chunk, past the \
         {MAX_UNUSED_INDEX_BYTES} this writer will emit. The unused elements come from the \
         maximum shape exceeding the shape in a dimension other than the one the dataset \
         grows along\n\
         HINT: chunk those dimensions more coarsely, or declare no maximum for them"
    ))
}

/// Builds the chunk grid over which a written dataset's index numbers its slots.
///
/// The read side builds the same grid from the dataspace it parsed in `chunk_index::traversal`.
/// Picks [`GridOrder::UnlimitedFirst`] if `maxshape` includes an unlimited dimension and
/// [`GridOrder::RowMajor`] otherwise.
///
/// # Errors
///
/// Propagates geometry errors from [`ChunkGrid::new`].
fn index_grid(
    shape: &[u64],
    chunk_dims: &[u64],
    maxshape: Option<&[MaxExtent]>,
) -> Result<ChunkGrid, FormatError> {
    let order = if maxshape.is_some_and(|ms| ms.contains(&MaxExtent::unlimited())) {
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
    data_address: RelativeAddress,
) -> Result<(Vec<ChunkRecord>, RelativeAddress), FormatError> {
    let mut cursor = data_address;
    let mut written_chunks = Vec::with_capacity(set.chunks.len());
    for chunk in &set.chunks {
        written_chunks.push(ChunkRecord {
            address: cursor,
            stored_size: chunk.stored_size(),
            filter_mask: chunk.filter_mask(),
        });
        cursor = RelativeAddress::new(cursor.get().checked_add(chunk.stored_size()).ok_or(
            FormatError::OffsetOverflow {
                offset: cursor.get(),
                length: chunk.stored_size(),
            },
        )?);
    }
    Ok((written_chunks, cursor))
}

/// Builds the chunk index that follows a chunk set's data at `index_address`.
///
/// Returns the index bytes (empty for the single-chunk layout, whose chunk address is stored in
/// the layout message instead) and the version 4 Data Layout message referencing it.
///
/// Every embedded address sits in a fixed-width field, so the returned bytes have the same length
/// for every `index_address`. The writer can therefore size an object header in one pass and emit
/// it in a later pass, and [`chunked_data_len`] can compute the region length from
/// [`chunk_index_len`] without building the index.
///
/// # Errors
///
/// Propagates array-index serialization errors and the layout errors of
/// [`ChunkIndexKind::build_layout`].
fn chunk_index_bytes<'a>(
    set: &'a CompressedChunkSet,
    written_chunks: &[ChunkRecord],
    index_address: RelativeAddress,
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

/// Builds the version 4 Data Layout message for `set` at `index_address` without serializing the
/// chunk index.
///
/// # Errors
///
/// Returns the errors of [`ChunkIndexKind::build_layout`].
fn chunk_index_layout<'a>(
    set: &'a CompressedChunkSet,
    written_chunks: &[ChunkRecord],
    index_address: Option<RelativeAddress>,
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
    let data_address = RelativeAddress::new(0);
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
    pub(super) index: Vec<u8>,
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
    data_address: RelativeAddress,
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
/// The caller positions `writer` at the region's start.
///
/// # Errors
///
/// Returns [`EmissionError::Writer`] with the error from [`ByteWriter::put`] if a write fails.
#[cfg(test)]
pub(crate) fn emit_chunked_data<W: ByteWriter>(
    writer: &mut W,
    plan: &ChunkedPlan<'_>,
) -> Result<(), EmissionError<W::Error>> {
    plan.emit(|bytes| writer.put(bytes))
        .map_err(EmissionError::Writer)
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
    data_address: RelativeAddress,
    index_address: RelativeAddress,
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
    data_address: RelativeAddress,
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
    data_address: RelativeAddress,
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
        layout_message: layout.as_prepared().to_bytes()?,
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
/// `ctx` holds `chunk_dims`, `element_size`, and (for type-aware filters like
/// ZFP) the scalar element type. Build it via
/// [`hdf5_pure_data::__private::chunk_context_from_datatype`] when a `Datatype` is in scope.
///
/// # Errors
///
/// Propagates the errors of [`compress_chunks`] and [`assemble_chunked_at`].
#[cfg(test)]
pub(crate) fn build_chunked_data_at_ext(
    raw_data: &[u8],
    shape: &[u64],
    ctx: ChunkContext<'_>,
    options: &ChunkOptions,
    data_address: RelativeAddress,
    maxshape: Option<&[MaxExtent]>,
    fill: FillPattern<'_>,
) -> Result<ChunkedDataResult, FormatError> {
    let set = compress_chunks(
        DEFAULT_WIDTHS,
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

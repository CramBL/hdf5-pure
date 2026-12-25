//! Verbatim chunk planning and streaming emission for existing encoded chunks.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private::LogicalChunkSize;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::IndexSlots;
use hdf5_pure_format::__private::Narrow as _;
#[cfg(doc)]
use hdf5_pure_format::__private::write;
use hdf5_pure_io::__private::ByteWriter;
use hdf5_pure_io::__private::EmissionError;

use super::ChunkArrayGeometry;
use super::ChunkArrayKind;
use super::ChunkIndexKind;
use super::ChunkedLayout;
use super::StorageAllocation;
use super::plan;
use crate::error::FormatError;

/// Per-chunk metadata in dense row-major grid order, enough to compute the destination layout
/// (chunk addresses and index structures) without the chunk bytes.
///
/// `compressed_size` is the exact byte count the matching [`ChunkProvider::chunk_bytes`] call must
/// return.
#[derive(Clone, Copy, Debug)]
pub struct ChunkMeta {
    /// Compressed on-disk size of this chunk, in bytes.
    pub compressed_size: u64,
    /// The chunk's filter mask from the source index, preserved verbatim.
    pub filter_mask: u32,
}

/// Supplies stored chunks on demand.
///
/// Chunked emitters request bytes in dense chunk-grid order.
///
/// The emitter reuses one scratch buffer. Provider-owned payloads and source caches have separate
/// storage.
///
/// `Send + Sync` preserves the auto traits of a `DatasetBuilder` holding a boxed provider.
pub trait ChunkProvider: Send + Sync {
    /// Appends chunk `index` to the empty scratch buffer `out`.
    ///
    /// `index` is a dense grid position and the returned length must equal the matching
    /// [`ChunkMeta::compressed_size`].
    ///
    /// The writer passes the same buffer on each call. Implementations can retain its capacity by
    /// appending bytes.
    ///
    /// # Errors
    ///
    /// Returns the provider's [`FormatError`] if the bytes cannot be supplied.
    fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError>;
}

/// Prepared records and index geometry for existing encoded chunks.
///
/// The writer copies chunk metadata into owned records, retaining logical slot assignments and
/// a borrowed filter pipeline. Payload bytes are supplied separately through [`ChunkProvider`].
pub(crate) struct VerbatimChunks<'a> {
    widths: FormatWidths,
    pub(super) records: Vec<ChunkRecord>,
    pub(super) data_address: RelativeAddress,
    chunk_dims: Vec<u32>,
    element_size: NonZeroUsize,
    flags: ChunkedLayoutFlags,
    pipeline_message: Option<&'a [u8]>,
    kind: ChunkIndexKind,
    /// Logical slots in input metadata order.
    pub(super) slot_of_chunk: Vec<u64>,
    /// The logical slot span, including unallocated positions.
    pub(super) index_slots: u64,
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
    /// not fit [`u32`]. Returns grid and capacity errors from [`plan::plan_index_slots`].
    pub(crate) fn new(
        widths: FormatWidths,
        meta: &[ChunkMeta],
        shape: &[u64],
        chunk_dims: &[u64],
        element_size: NonZeroUsize,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<&'a [u8]>,
        data_address: RelativeAddress,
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
        let (kind, slot_of_chunk, index_slots) = plan::plan_index_slots(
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
    pub(crate) fn assign_data_address(
        &mut self,
        address: RelativeAddress,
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

    /// Returns the prepared chunk records in input metadata order.
    #[cfg(test)]
    pub(crate) fn records(&self) -> &[ChunkRecord] {
        &self.records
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
    /// Occupied slots are in ascending order, borrowed when already sorted and copied otherwise.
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
        index: RelativeAddress,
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
        index: RelativeAddress,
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
    /// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if the provider
    /// returns a chunk whose length differs from its record. Propagates provider errors as
    /// [`EmissionError::Format`] and callback errors as [`EmissionError::Writer`].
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
    /// end exceeds [`u64::MAX`]. Returns index sizing and encoding errors from
    /// [`plan::chunk_index_len`], [`Self::index_slots`], and [`Self::build_layout`].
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
                len: plan::chunk_index_len(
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
    pub(super) records: Vec<ChunkRecord>,
    /// Logical slots in retained record order.
    pub(super) slot_of_chunk: Vec<u64>,
    /// The logical slot span, including unallocated positions.
    pub(super) index_slots: u64,
    length: u64,
}

impl VerbatimPayload {
    pub(super) fn from_parts(
        records: Vec<ChunkRecord>,
        slot_of_chunk: Vec<u64>,
        index_slots: u64,
        length: u64,
    ) -> Self {
        Self {
            records,
            slot_of_chunk,
            index_slots,
            length,
        }
    }

    /// Reassigns consecutive stored chunk addresses in place.
    ///
    /// Retains vector capacity, stored sizes, filter masks, and logical slots. On overflow, all
    /// record addresses remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the new payload end exceeds [`u64::MAX`].
    pub(crate) fn assign_data_address(
        &mut self,
        address: RelativeAddress,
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
    /// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if the provider
    /// returns a chunk whose length differs from its record. Propagates provider errors as
    /// [`EmissionError::Format`] and writer errors as [`EmissionError::Writer`].
    pub(crate) fn emit_payload<W: ByteWriter>(
        &self,
        writer: &mut W,
        provider: &dyn ChunkProvider,
    ) -> Result<(), EmissionError<W::Error>> {
        visit_verbatim_chunks(provider, &self.records, |bytes| writer.put(bytes))
    }
}

/// Where the chunk index goes and how long it is, without its bytes.
///
/// The index is built once, by [`emit_chunked_data_verbatim`], at the moment it
/// is written. Planning it as a length lets a
/// caller reserve the data region's span from a plan made at a provisional address
/// and then discard that plan: nothing was built to arrive at the number.
struct VerbatimIndexPlan {
    widths: FormatWidths,
    /// Which array to build. [`ChunkIndexKind::SingleChunk`] cannot appear here:
    /// a layout without a separate index uses `None` in the field holding this.
    kind: ChunkArrayKind,
    address: RelativeAddress,
    /// Whether element records store a compressed size and filter mask.
    has_filters: bool,
    /// The unfiltered byte size of one whole chunk, which sizes the element's
    /// compressed-size field. Stored on the plan for the same reason
    /// `has_filters` is: the emit builds the index from this alone, and a second
    /// derivation there could disagree with the length reserved here.
    chunk_bytes: u64,
    len: u64,
}

/// The full destination layout of a verbatim chunked dataset's data region, computed from chunk
/// sizes alone without chunk bytes.
///
/// Feeds both the object header (through the separately returned layout and pipeline messages) and
/// streaming emission through [`emit_chunked_data_verbatim`].
pub(crate) struct VerbatimPlan {
    /// One entry per grid slot, in ascending address order: where it goes and
    /// how many bytes it occupies. Slots are stored back to back, so a slot's own
    /// compressed byte count is its whole placement (the next begins where this
    /// one ends), and the index records the addresses that follow from that.
    pub chunks: Vec<ChunkRecord>,
    /// The chunk index emitted after the chunk bytes. `None` for the
    /// single-chunk layout, whose address is stored in the layout message instead.
    index: Option<VerbatimIndexPlan>,
    /// The element slot each of `chunks` occupies, and how many slots the index
    /// spans. `chunks` stays in dense grid order because that is the order the
    /// bytes are emitted and requested from the provider, so the index needs this
    /// alongside it.
    slot_of_chunk: Vec<u64>,
    index_slots: u64,
    /// Total byte length of the data region: the chunk bytes, then the index.
    pub total_len: u64,
}

/// The planned data region and object-header inputs for a verbatim chunked dataset.
pub(crate) struct VerbatimLayout {
    /// The chunk placement and index plan for streaming emission.
    pub plan: VerbatimPlan,
    /// The checked version 4 chunked data layout.
    pub layout: ChunkedLayout<'static>,
    /// The verbatim encoded Filter Pipeline message, if configured.
    pub pipeline_message: Option<Vec<u8>>,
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
/// [`u32`]. Returns the errors of [`plan::plan_index_slots`] and [`IndexSlots::new`] for the index,
/// and of [`write::DataLayout::chunked`] for the layout message.
pub(crate) fn plan_chunked_data_verbatim(
    widths: FormatWidths,
    meta: &[ChunkMeta],
    shape: &[u64],
    chunk_dims: &[u64],
    element_size: NonZeroUsize,
    flags: ChunkedLayoutFlags,
    pipeline_message: Option<&[u8]>,
    data_address: RelativeAddress,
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
/// Streams checked provider output for each chunk in record order, then serializes the
/// chunk index. The output is byte-for-byte identical to the concatenation described by
/// [`plan_chunked_data_verbatim`]. A serialization failure can leave partial output.
///
/// # Errors
///
/// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if a provider returns
/// a chunk of another length, or [`FormatError::SerializationError`] if the serialized index
/// differs in length from its plan. Propagates provider and index errors as [`EmissionError::Format`]
/// and writer errors as [`EmissionError::Writer`].
pub(crate) fn emit_chunked_data_verbatim<W: ByteWriter>(
    writer: &mut W,
    plan: &VerbatimPlan,
    provider: &dyn ChunkProvider,
) -> Result<(), EmissionError<W::Error>> {
    visit_verbatim_chunks(provider, &plan.chunks, |bytes| writer.put(bytes))?;

    // The index is built here once, at emission time: a caller may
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
        writer.put(&bytes).map_err(EmissionError::Writer)?;
    }
    Ok(())
}

/// Visits checked provider output in input record order.
///
/// Clears one scratch buffer for each provider call and invokes `emit` only after the
/// returned byte length matches the record. Stops at the first provider, length, or callback error.
///
/// # Errors
///
/// Returns [`EmissionError::Format`] with [`FormatError::ChunkedReadError`] if a returned length
/// differs from its record. Returns provider errors as [`EmissionError::Format`] and callback
/// errors as [`EmissionError::Writer`].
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
        emit(&chunk).map_err(EmissionError::Writer)?;
    }
    Ok(())
}

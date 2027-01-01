//! Prepared replacement chunks and ordered publication for finite Single Chunk appends.

use alloc::vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private as filters;
use hdf5_pure_data::__private::AppendExtentVisibility;
use hdf5_pure_data::__private::AppendTailRequest;
use hdf5_pure_data::__private::EncodedChunk;
use hdf5_pure_data::__private::EncodedSingleAppendChunk;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_filter::__private::FilterScratch;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::SingleChunkField;
use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
use hdf5_pure_space::__private::AllocationClass;

use super::ConfirmedChunk;
use super::FiniteGeometry;
use super::HeaderChunks;
use super::ObjectHeaderField;
use super::RetiredChunk;
use super::Store;
use super::TargetHeader;
use super::WalkedMessage;
use super::metadata;
use crate::chunked_read;
use crate::edit;
use crate::edit::LOSSY_TAIL_REFUSAL;
use crate::edit::LossyTailReencoding;
use crate::edit::retirement::ChunkAllocation;
use crate::error::Error;
use crate::error::FormatError;
use crate::filter_pipeline::FilterPipeline;
use crate::source::PhysicalView;

/// A located Single Chunk reference with checked geometry and local overlap checks.
///
/// The writer retains the encoded reference to reject stale plans and confirms allocation
/// publication separately before publishing each replacement.
pub(crate) struct SingleIndex {
    header_chunks: HeaderChunks,
    pub(super) geometry: FiniteGeometry,
    field: SingleChunkField,
    reference: ObjectHeaderField,
    bytes: ReferenceBytes,
    record: Option<ChunkRecord>,
}

impl SingleIndex {
    /// Checks local reference ranges, target reference count, and disjoint storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if the maximum spans more than one chunk,
    /// or [`Error::AppendUnsupported`] if the stored reference count is zero or unsupported or
    /// chunk storage overlaps its object header. Propagates range, overlap, and metadata errors.
    pub(super) fn new(
        file: &impl Store,
        header: TargetHeader,
        geometry: FiniteGeometry,
        message: &WalkedMessage,
        field: SingleChunkField,
        layout: &[u8],
        record: Option<ChunkRecord>,
    ) -> Result<Self, Error> {
        if geometry.maximum > geometry.chunk_elems {
            return Err(FormatError::InvalidChunkGeometry(
                "a single-chunk maximum spans more than one chunk",
            )
            .into());
        }
        let bytes = ReferenceBytes::new(layout.get(field.range()).ok_or_else(|| {
            FormatError::Internal("a single-chunk reference lies outside its layout".into())
        })?)?;
        let reference = ObjectHeaderField::new(message, field.range())?;
        debug_assert!(header.contains_chunk(reference.chunk));
        debug_assert!(header.contains_chunk(geometry.dimension.chunk));
        header.require_ranges(file)?;
        let header_chunks = header.into_live_chunks()?;
        let index = Self {
            header_chunks,
            geometry,
            field,
            reference,
            bytes,
            record,
        };
        if let Some(record) = record {
            index.capture(file, record)?;
        }
        Ok(index)
    }

    /// Prepares a replacement chunk and encoded extent without allocating file storage.
    ///
    /// Reads existing live values or fills an unallocated prefix, then appends `raw` and fills
    /// the remaining chunk. Retains a second filtered version when completing an unfiltered partial
    /// edge under a lossy pipeline requires publication at both extents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] for changed widths or metadata, an overflowing or
    /// excessive extent, or forbidden lossy re-encoding. Returns
    /// [`FormatError::InvalidChunkGeometry`] for inconsistent input length, or
    /// [`FormatError::LengthTooLarge`] if an extent or filtered size exceeds its encoded width.
    /// Propagates source, range, fill, and filter errors.
    pub(crate) fn plan(
        &self,
        file: &impl Store,
        datatype: &Datatype,
        spatial: &[u64],
        pipeline: Option<&FilterPipeline>,
        lossy: LossyTailReencoding,
        raw: &[u8],
        additional: NonZeroU64,
        fill: FillPattern<'_>,
    ) -> Result<SingleAppend, Error> {
        let FiniteGeometry {
            widths,
            dimension: _,
            current_dim,
            maximum,
            flags,
            chunk_elems: _,
            element_size,
            chunk_bytes: _,
        } = self.geometry;
        if widths != file.widths() {
            return Err(Error::AppendUnsupported(
                "append file widths differ from the located dataset",
            ));
        }
        let new_dim = current_dim
            .checked_add(additional.get())
            .ok_or(Error::AppendUnsupported(
                "append would overflow the dataset dimension",
            ))?;
        if new_dim > maximum {
            return Err(Error::AppendUnsupported(
                "append exceeds the dataset's maximum first dimension",
            ));
        }
        let mut dimension = [0; 8];
        hdf5_pure_format::__private::write_length_at(&mut dimension, 0, new_dim, widths.lengths)?;
        let old_length = current_dim
            .checked_mul(element_size.get().to_u64())
            .ok_or(FormatError::OffsetOverflow {
                offset: current_dim,
                length: element_size.get().to_u64(),
            })?
            .to_usize()?;
        let new_length = new_dim
            .checked_mul(element_size.get().to_u64())
            .ok_or(FormatError::OffsetOverflow {
                offset: new_dim,
                length: element_size.get().to_u64(),
            })?
            .to_usize()?;
        if raw.len() != new_length - old_length {
            return Err(FormatError::InvalidChunkGeometry(
                "append byte count differs from its element count",
            )
            .into());
        }
        self.require_current(file)?;
        if current_dim != 0
            && !flags.partial_edge_chunks_stored_unfiltered()
            && pipeline.is_some_and(|pipeline| !edit::pipeline_lossless(pipeline))
            && lossy == LossyTailReencoding::Reject
        {
            return Err(Error::AppendUnsupported(LOSSY_TAIL_REFUSAL));
        }
        let predecessor = self
            .record
            .map(|record| self.capture(file, record))
            .transpose()?;
        let context = filters::chunk_context_from_datatype(
            spatial,
            datatype,
            file.format().widths().offsets,
        )?;
        let mut scratch = FilterScratch::new();
        let live_prefix = self
            .record
            .filter(|_| current_dim > 0)
            .map(|record| {
                chunked_read::read_live_chunk_elements(
                    &PhysicalView::with_format(file, file.format()).stored(),
                    &mut scratch,
                    flags,
                    pipeline,
                    context,
                    &self.chunk(record),
                    current_dim,
                )
            })
            .transpose()?;
        let EncodedSingleAppendChunk {
            chunk,
            completed_tail: completed,
        } = EncodedSingleAppendChunk::encode(
            &mut scratch,
            pipeline,
            context,
            AppendTailRequest {
                flags,
                visibility: AppendExtentVisibility::CurrentAndPublished,
                current_dim,
                new_dim,
                live_prefix,
                appended: raw,
                fill,
            },
        )?;
        for chunk in core::iter::once(&chunk).chain(completed.iter()) {
            self.field.encode(Some(ChunkRecord {
                address: RelativeAddress::new(0),
                stored_size: chunk.stored_size(),
                filter_mask: chunk.filter_mask(),
            }))?;
        }
        Ok(SingleAppend {
            widths,
            reference: self.reference.field_range(),
            base: file.address_map().effective_base(),
            current_dim,
            bytes: self.bytes,
            dimension,
            new_dim,
            chunk,
            completed,
            predecessor,
        })
    }

    /// Publishes a prepared replacement before the new extent.
    ///
    /// Checks plan identity and current metadata before allocation. Retires each predecessor after
    /// its reference barrier. Publishes any final filtered replacement after the new extent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] for changed widths, base, index identity, reference,
    /// or extent. Propagates allocation, encoding, publication, range, and synchronization errors.
    pub(crate) fn apply(&mut self, file: &mut impl Store, plan: SingleAppend) -> Result<(), Error> {
        let SingleAppend {
            widths,
            reference,
            base,
            current_dim,
            bytes,
            dimension,
            new_dim,
            chunk,
            completed,
            predecessor,
        } = plan;
        if widths != file.widths() || widths != self.geometry.widths {
            return Err(Error::AppendUnsupported(
                "append field widths changed after planning",
            ));
        }
        if reference != self.reference.field_range() || base != file.address_map().effective_base()
        {
            return Err(Error::AppendUnsupported(
                "append plan refers to a different chunk index",
            ));
        }
        if current_dim != self.geometry.current_dim || bytes != self.bytes {
            return Err(Error::AppendUnsupported(
                "chunk reference changed after append planning",
            ));
        }
        self.require_current(file)?;
        for chunk in self.header_chunks.iter() {
            file.require_disjoint_storage(chunk)?;
        }
        if let Some(predecessor) = &predecessor {
            file.require_disjoint_storage(predecessor.range())?;
        }
        let allocation = file.allocate(chunk.bytes(), AllocationClass::Raw)?;
        let completion = completed
            .as_ref()
            .map(|chunk| file.allocate(chunk.bytes(), AllocationClass::Raw))
            .transpose()?;
        let publication = file.publish_allocations()?;
        let replacement = ConfirmedChunk {
            allocation: publication.confirm(allocation)?,
            filter_mask: chunk.filter_mask(),
        };
        let completion = completion
            .zip(completed.as_ref())
            .map(|(allocation, chunk)| {
                publication
                    .confirm(allocation)
                    .map(|allocation| ConfirmedChunk {
                        allocation,
                        filter_mask: chunk.filter_mask(),
                    })
            })
            .transpose()?;
        self.replace(file, &replacement, predecessor)?;
        self.geometry
            .dimension
            .publish(file, &dimension[..usize::from(widths.lengths.get())])?;
        file.sync()?;
        self.geometry.current_dim = new_dim;
        if let Some(completion) = completion {
            let record = self
                .record
                .ok_or_else(|| FormatError::Internal("completed single chunk is absent".into()))?;
            let predecessor = self.capture(file, record)?;
            self.replace(file, &completion, Some(predecessor))?;
        }
        Ok(())
    }

    /// Publishes a confirmed chunk reference and retires its predecessor after the barrier.
    ///
    /// # Errors
    ///
    /// Propagates confirmation, encoding, metadata publication, and synchronization errors.
    fn replace(
        &mut self,
        file: &mut impl Store,
        replacement: &ConfirmedChunk,
        predecessor: Option<ChunkAllocation>,
    ) -> Result<(), Error> {
        let record = replacement.record(file)?;
        let record = ChunkRecord {
            address: record.addr,
            stored_size: record.stored_size,
            filter_mask: record.filter_mask,
        };
        let encoded = self.field.encode(Some(record))?;
        let bytes = ReferenceBytes::new(encoded.as_bytes())?;
        self.reference.publish(file, encoded.as_bytes())?;
        file.sync()?;
        self.record = Some(record);
        self.bytes = bytes;
        if let Some(allocation) = predecessor {
            file.retire(RetiredChunk { allocation })?;
        }
        Ok(())
    }

    /// Checks both containing metadata ranges and their recorded reference and extent bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if either field changed, and propagates source,
    /// range, and encoding errors.
    fn require_current(&self, file: &impl Store) -> Result<(), Error> {
        metadata::require_range(file, self.reference.chunk)?;
        metadata::require_range(file, self.geometry.dimension.chunk)?;
        let mut bytes = self.bytes;
        file.read_into(self.reference.field_start(), bytes.as_mut_slice()?)?;
        if bytes != self.bytes {
            return Err(Error::AppendUnsupported(
                "chunk reference changed after append planning",
            ));
        }
        let mut expected = [0; 8];
        hdf5_pure_format::__private::write_length_at(
            &mut expected,
            0,
            self.geometry.current_dim,
            self.geometry.widths.lengths,
        )?;
        let mut actual = [0; 8];
        let length = usize::from(self.geometry.widths.lengths.get());
        file.read_into(self.geometry.dimension.field_start(), &mut actual[..length])?;
        if actual != expected {
            return Err(Error::AppendUnsupported(
                "dataspace extent changed after append planning",
            ));
        }
        Ok(())
    }

    /// Captures an in-bounds predecessor range disjoint from the target header and system space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if the range overlaps any target header chunk.
    /// Propagates address-conversion, range, and overlap-check errors.
    fn capture(&self, file: &impl Store, record: ChunkRecord) -> Result<ChunkAllocation, Error> {
        let allocation = ChunkAllocation::capture(file.address_map(), &self.chunk(record))?;
        metadata::require_range(file, allocation.range())?;
        if self.header_chunks.overlaps(allocation.range()) {
            return Err(Error::AppendUnsupported(
                "chunk storage overlaps its dataset's object header",
            ));
        }
        file.require_disjoint_storage(allocation.range())?;
        Ok(allocation)
    }

    fn chunk(&self, record: ChunkRecord) -> ChunkInfo {
        ChunkInfo {
            chunk_size: StoredChunkSize::v4(record.stored_size),
            filter_mask: record.filter_mask,
            offsets: vec![0],
            address: record.address,
        }
    }
}

/// Prepared payloads, field bytes, and predecessor facts bound to one located dataset.
pub(crate) struct SingleAppend {
    widths: FormatWidths,
    reference: FileRange,
    base: BaseAddress,
    current_dim: u64,
    bytes: ReferenceBytes,
    dimension: [u8; 8],
    new_dim: u64,
    chunk: EncodedChunk,
    /// The final filtered chunk when extent publication requires an intermediate unfiltered chunk.
    completed: Option<EncodedChunk>,
    predecessor: Option<ChunkAllocation>,
}

/// A bounded copy of a stored reference for stale-field checks.
#[derive(Clone, Copy, Eq, PartialEq)]
struct ReferenceBytes {
    bytes: [u8; REFERENCE_READ_BYTES],
    length: u8,
}

impl ReferenceBytes {
    /// Copies a stored reference for later stale-field comparisons.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the reference exceeds the fixed buffer.
    fn new(input: &[u8]) -> Result<Self, FormatError> {
        let length = input.len().narrow_or_else(|| {
            FormatError::Internal("a layout reference exceeds its read buffer".into())
        })?;
        let mut output = Self {
            bytes: [0; REFERENCE_READ_BYTES],
            length,
        };
        output.as_mut_slice()?.copy_from_slice(input);
        Ok(output)
    }

    /// Borrows the recorded reference prefix, excluding unused capacity.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the recorded length exceeds the buffer.
    fn as_mut_slice(&mut self) -> Result<&mut [u8], FormatError> {
        self.bytes
            .get_mut(..usize::from(self.length))
            .ok_or_else(|| {
                FormatError::Internal("a layout reference exceeds its read buffer".into())
            })
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_layout`, version 4.0: a filtered Single Chunk
// reference holds at most an 8-byte filtered size, a 4-byte filter mask, and an 8-byte address.
const REFERENCE_READ_BYTES: usize = 20;

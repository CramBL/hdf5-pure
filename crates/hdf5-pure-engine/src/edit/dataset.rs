//! Prepared datasets and writes published by an editor commit.
//!
//! Overwrite preparation reads existing storage and records payload identifiers or encoded chunks.
//! Application consumes the matching replacement buffers and resolves variable-length heap
//! addresses before writing.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use core::ops::Range;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_data::__private as filters;
use hdf5_pure_data::__private::AppendExtentVisibility;
use hdf5_pure_data::__private::AppendTailRequest;
use hdf5_pure_data::__private::ChunkTraversal;
use hdf5_pure_data::__private::EncodedAppendChunks;
use hdf5_pure_data::__private::EncodedChunk;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::LogicalChunkSize;
use hdf5_pure_data::__private::PaddingFill;
use hdf5_pure_filter::__private::FilterScratch;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::ChunkedGeometry;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutInspection;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::DenseAttrFixup;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::IndexSlots;
use hdf5_pure_format::__private::LayoutVersion;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::Parsed;
use hdf5_pure_format::__private::SlotOccupancy;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::write;
use hdf5_pure_io::__private::EmissionError;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::chunk_index;
use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::PageType;
use hdf5_pure_space::__private::ReservationRequest;

use super::LossyTailReencoding;
use super::append;
use super::array::ArrayIndexPlan;
use super::block::{BlockRequest, EncodingDependency};
use super::object_header;
use super::reservation::ReservationChoice;
use super::reservation::ReservationPlan;
use super::retirement::ChunkAllocation;
use super::staging::{CreationId, CreationKind, StagedOp};
use super::{AppendBuilder, AppendOptions, LOSSY_TAIL_REFUSAL, OhRegion, UNDEF, WriteEngine};
use crate::attribute_request::PreparedAttributes;
use crate::chunked_read;
use crate::chunked_write::ChunkArrayGeometry;
use crate::chunked_write::ChunkedHeader;
use crate::chunked_write::ChunkedLayout;
use crate::chunked_write::CompressedChunkSet;
#[cfg(doc)]
use crate::chunked_write::PartialEdgeFiltering;
use crate::chunked_write::PlannedChunkIndex;
use crate::chunked_write::VerbatimChunks;
use crate::chunked_write::{
    self, ChunkIndexKind, ChunkMeta, ChunkOptions, ChunkProvider, StorageAllocation,
};
use crate::dataset_request::{
    DatasetMetadata, InPlaceDataset, PreparedBytes, PreparedDataset, PreparedElements,
    PreparedFill, ValueOverwrite,
};
use crate::error::{Error, FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::file_writer;
use crate::file_writer::DenseAttrCreationOrder;
use crate::filter_pipeline::FilterPipeline;
use crate::object_path::{ObjectPathBuf, ObjectTarget, PathComponentBuf};
use crate::source::OpenedSource;
use crate::source::{OriginalSource as _, Source as _};
use crate::type_builders::{self, DatasetBuilder, VlStringStaging};

#[cfg(test)]
#[cfg(feature = "std")]
pub(in crate::edit) mod test_util;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "std")]
mod native_crosschecks;

impl WriteEngine {
    /// Stages a prepared dataset for creation at `path` on the next [`commit`](Self::commit) and
    /// returns its [`CreationId`].
    ///
    /// The dataset name is taken from the last component of `path`. The parent group must
    /// exist in the file or be created in the same commit. [`flatten_dataset`] prepares
    /// and checks the builder before it is stored in the staged set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root, collides with an existing
    /// object, or overlaps a live buffered appender. Returns the preparation error if
    /// [`flatten_dataset`] cannot prepare `builder`, and [`Error::Format`] with
    /// [`FormatError::PartialEdgeSkipRequiresChunking`] if `builder` sets
    /// [`PartialEdgeFiltering::Skip`] on a dataset stored contiguous.
    pub(crate) fn stage_created_dataset(
        &mut self,
        path: &ObjectPathBuf,
        builder: DatasetBuilder,
    ) -> Result<CreationId, Error> {
        self.refuse_if_claimed(path)?;
        let Some((parent, leaf)) = path.split_leaf() else {
            return Err(Error::EditUnsupported("dataset path has an empty name"));
        };
        self.refuse_creation_collision(path, CreationKind::Dataset)?;
        let fd = flatten_dataset(self.context.widths(), builder, leaf)?;
        let creation = self.creations.issue();
        self.staged.push_dataset(parent, fd, creation);
        Ok(creation)
    }

    /// Stages replacement values for an existing dataset on the next [`commit`](Self::commit).
    ///
    /// Common request invariants and overwrite capabilities are checked before staging. Shape and
    /// datatype compatibility with the committed dataset are checked during commit planning.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root or overlaps a live buffered
    /// appender, or if `builder` specifies unallocated storage, chunking, a
    /// [`PartialEdgeFiltering`] policy, attributes, fill settings, or unresolved reference targets.
    /// Returns the preparation error from [`PreparedDataset::parse`] or
    /// [`PreparedDataset::into_overwrite`] for an invalid or unsupported request.
    pub(crate) fn stage_dataset_write(
        &mut self,
        path: &ObjectPathBuf,
        builder: DatasetBuilder,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.push_staged_dataset_write(path, builder)
    }

    /// Stages an overwrite with `dataspace` or the rank-1 append length, rejecting null dataspaces.
    pub(crate) fn stage_dataset_write_preserving_shape(
        &mut self,
        path: &ObjectPathBuf,
        dataspace: &Dataspace,
        mut builder: DatasetBuilder,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        if dataspace.space_type() == DataspaceType::Null {
            return Err(Error::EditUnsupported(
                "cannot overwrite a dataset with a null dataspace",
            ));
        }
        if dataspace.dimensions().len() == 1
            && let Some(grown) = self.staged_append_dimension(path)
        {
            builder.with_shape(&[grown]);
        } else {
            builder.with_shape(dataspace.dimensions());
        }
        self.push_staged_dataset_write(path, builder)
    }

    /// Extends a staged dataset creation with the appended elements.
    ///
    /// The caller holds the session lock and has found its handle's creation staged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps `path` or an
    /// atomic batch is open. Returns the error from
    /// [`extend_staged_dataset`](Self::extend_staged_dataset) for an incompatible pending append.
    pub(crate) fn stage_dataset_append_pending(
        &mut self,
        path: &ObjectPathBuf,
        builder: &AppendBuilder,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.refuse_mid_batch()?;
        self.extend_staged_dataset(path, builder)
    }

    /// Places staged attribute heap collections and patches their references.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`place_vl_collections`](Self::place_vl_collections) when placing an
    /// attribute's heap collections.
    pub(super) fn resolve_dataset_attributes(&mut self, fd: &mut FlatDataset) -> Result<(), Error> {
        for (idx, collections) in fd.take_vl_attrs() {
            let addrs = self.place_vl_collections(&collections)?;
            type_builders::patch_vl_refs_with_width(
                self.context.widths().offsets,
                &mut fd.attrs[idx].raw_data,
                &addrs,
            )?;
        }
        Ok(())
    }

    /// Writes a prepared dataset and returns its object identity.
    pub(super) fn write_dataset_in_sector(
        &mut self,
        fd: &mut FlatDataset,
    ) -> Result<ObjectId, Error> {
        let (id, placed_vl_heaps) = if fd.chunk_options.is_chunked() || fd.maxshape.is_some() {
            (self.write_chunked_dataset_in_sector(fd)?, Vec::new())
        } else {
            self.write_contiguous_dataset_in_sector(fd)?
        };
        if !placed_vl_heaps.is_empty() {
            self.vl_overwrite_heaps
                .insert(id.header_address(), placed_vl_heaps);
        }
        Ok(id)
    }

    fn write_contiguous_dataset_in_sector(
        &mut self,
        fd: &mut FlatDataset,
    ) -> Result<(ObjectId, Vec<FileRange>), Error> {
        let base = self.context.address_map();
        let widths = self.context.widths();
        let placed_vl_heaps = self.place_and_resolve_staged_vl_collections(fd)?;
        let attr_info = self.place_dense_attrs_if_needed(fd)?;
        let header_options =
            file_writer::HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths);
        if fd.storage.raw().is_empty() {
            let layout = file_writer::contiguous_data_layout(
                self.libver(),
                RelativeAddress::new(UNDEF),
                fd.extent,
                widths,
            )?;
            let oh = file_writer::DatasetHeaderDraft::new(
                &fd.dt,
                fd.dt_location(),
                &fd.ds,
                layout,
                None,
                &fd.attrs,
                attr_info.as_ref(),
                fd.fill_time,
                fd.fill.as_ref().map(PreparedFill::as_bytes),
                header_options,
            )?
            .finish_continuation_capable(widths)?;
            let id = self.place_sector_aligned_object_header(&oh)?;
            return Ok((id, placed_vl_heaps));
        }

        let placeholder_layout = file_writer::contiguous_data_layout(
            self.libver(),
            RelativeAddress::ZERO,
            fd.extent,
            widths,
        )?;
        let draft = file_writer::DatasetHeaderDraft::new(
            &fd.dt,
            fd.dt_location(),
            &fd.ds,
            placeholder_layout,
            None,
            &fd.attrs,
            attr_info.as_ref(),
            fd.fill_time,
            fd.fill.as_ref().map(PreparedFill::as_bytes),
            header_options,
        )?;
        let preplaced_header = self.reserve_eof_dataset_header(
            fd.storage.raw().len() as u64,
            draft.continuation_capable_len(widths)?,
            None,
        )?;

        let data_addr = base.to_stored(PhysicalAddress::new(
            self.alloc_or_append_typed(fd.storage.raw(), AllocationClass::Raw)?,
        ))?;
        let final_layout =
            file_writer::contiguous_data_layout(self.libver(), data_addr, fd.extent, widths)?;
        let oh = draft.finish_continuation_capable_with_layout(
            final_layout,
            widths,
            "contiguous dataset header length changed after placing raw payload",
        )?;
        let id = self.finish_sector_dataset_header(
            preplaced_header,
            &oh,
            "contiguous dataset header length changed after placing raw payload",
        )?;
        Ok((id, placed_vl_heaps))
    }

    fn write_chunked_dataset_in_sector(&mut self, fd: &mut FlatDataset) -> Result<ObjectId, Error> {
        let widths = self.context.widths();
        let fill_time = fd.fill_time;
        let set = self.prepare_chunked_dataset(fd)?;
        let attr_info = self.place_dense_attrs_if_needed(fd)?;
        let header_options =
            file_writer::HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths);
        if self.space.page_size().is_some()
            && let Some(ChunkedHeader {
                layout,
                pipeline_message,
            }) = set.unallocated_header()?
        {
            let draft = file_writer::DatasetHeaderDraft::new(
                &fd.dt,
                fd.dt_location(),
                &fd.ds,
                layout.as_prepared(),
                pipeline_message.as_deref(),
                &fd.attrs,
                attr_info.as_ref(),
                fill_time,
                fd.fill.as_ref().map(PreparedFill::as_bytes),
                header_options,
            )?;
            if let Some(tail) = draft.tail_sector_plan(widths)? {
                let (placement, nil_padding) = self.reserve_object_header_with_sector_tail(tail)?;
                let oh = draft.finish_continuation_capable_with_nil_padding(widths, nil_padding)?;
                return self
                    .place(placement, &oh)
                    .map(PhysicalAddress::new)
                    .map(ObjectId::new);
            }
            let oh = draft.finish_continuation_capable(widths)?;
            return self.place_sector_aligned_object_header(&oh);
        }

        let min_chunk_size = set
            .chunks()
            .iter()
            .map(EncodedChunk::stored_size)
            .min()
            .unwrap_or(0);
        let placeholder_header = set.header_at(RelativeAddress::ZERO, RelativeAddress::ZERO)?;
        let draft = file_writer::DatasetHeaderDraft::new(
            &fd.dt,
            fd.dt_location(),
            &fd.ds,
            placeholder_header.layout.as_prepared(),
            placeholder_header.pipeline_message.as_deref(),
            &fd.attrs,
            attr_info.as_ref(),
            fill_time,
            fd.fill.as_ref().map(PreparedFill::as_bytes),
            header_options,
        )?;
        let tail = draft.tail_sector_plan(widths)?;
        let preplaced_header = self.reserve_eof_dataset_header(
            min_chunk_size,
            draft.continuation_capable_len(widths)?,
            tail,
        )?;

        let ChunkedHeader {
            layout,
            pipeline_message: _,
        } = if let Some(geometry) = self.select_chunk_array_geometry(&set, min_chunk_size) {
            self.write_array_chunk_set(&set, geometry)?
        } else {
            self.write_contiguous_chunk_set(&set)?
        };
        if let Some(preplaced) = preplaced_header {
            let oh = draft.finish_continuation_capable_with_layout_and_nil_padding(
                layout.as_prepared(),
                widths,
                preplaced.nil_padding,
                "chunked dataset header length changed after placing chunk payload",
            )?;
            return self.finish_sector_dataset_header(
                Some(preplaced),
                &oh,
                "chunked dataset header length changed after placing chunk payload",
            );
        }
        if let Some(tail) = tail {
            let (placement, nil_padding) = self.reserve_object_header_with_sector_tail(tail)?;
            let oh = draft.finish_continuation_capable_with_layout_and_nil_padding(
                layout.as_prepared(),
                widths,
                nil_padding,
                "chunked dataset header length changed after placing chunk payload",
            )?;
            return self
                .place(placement, &oh)
                .map(PhysicalAddress::new)
                .map(ObjectId::new);
        }
        let oh = draft.finish_continuation_capable_with_layout(
            layout.as_prepared(),
            widths,
            "chunked dataset header length changed after placing chunk payload",
        )?;
        self.place_sector_aligned_object_header(&oh)
    }

    /// Allocates appended chunks and their rebuilt index, returning the replacement layout.
    pub(super) fn place_appended_chunks_layout<'a>(
        &mut self,
        flags: ChunkedLayoutFlags,
        chunk_dims_u32: &'a [u32],
        element_size: NonZeroUsize,
        chunk_bytes: u64,
        has_filters: bool,
        index: &AppendIndex,
        kept_chunks: &[ChunkRecord],
        new_chunks: &[EncodedChunk],
    ) -> Result<write::DataLayout<'a>, Error> {
        let widths = self.context.widths();
        let base = self.context.address_map();
        let (combined, index_stored) = if self.space.is_paged() && index.kind.array_kind().is_some()
        {
            self.write_paged_appended_chunks(
                index,
                chunk_bytes,
                has_filters,
                kept_chunks,
                new_chunks,
            )?
        } else {
            let mut sizing = kept_chunks.to_vec();
            sizing.extend(new_chunks.iter().map(|chunk| ChunkRecord {
                address: RelativeAddress::ZERO,
                stored_size: chunk.stored_size(),
                filter_mask: chunk.filter_mask(),
            }));
            let index_len = index.encoded_len(widths, &sizing, chunk_bytes, has_filters)?;
            let mut requests = new_chunks
                .iter()
                .map(|chunk| {
                    NonZeroByteLength::new(chunk.stored_size())
                        .map(|size| {
                            BlockRequest::complete(
                                ReservationRequest::new(size, AllocationClass::Raw),
                                EncodingDependency::Independent,
                            )
                        })
                        .ok_or(FormatError::InvalidChunkGeometry(
                            "chunk allocation is empty",
                        ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(size) = NonZeroByteLength::new(index_len) {
                requests.push(BlockRequest::complete(
                    ReservationRequest::with_page_type(
                        size,
                        AllocationClass::Metadata,
                        PageType::Raw,
                    ),
                    EncodingDependency::Reservations,
                ));
            }
            let mut plan = self.plan_blocks(&requests)?;
            let mut combined = kept_chunks.to_vec();
            for (chunk, reservation) in new_chunks.iter().zip(plan.reservations()) {
                combined.push(ChunkRecord {
                    address: base.to_stored(reservation.range().start())?,
                    stored_size: chunk.stored_size(),
                    filter_mask: chunk.filter_mask(),
                });
            }
            for chunk in new_chunks {
                plan.write_next(chunk.bytes())?;
            }
            let index_stored = if index_len > 0 {
                let reservation = plan.reservations().last().ok_or_else(|| {
                    FormatError::Internal("append index reservation is absent".into())
                })?;
                debug_assert_eq!(
                    reservation.encoding_dependency(),
                    EncodingDependency::Reservations
                );
                let address = base.to_stored(reservation.range().start())?;
                let bytes = index.build_at(widths, &combined, chunk_bytes, has_filters, address)?;
                plan.write_next(&bytes)?;
                address
            } else {
                RelativeAddress::ZERO
            };
            plan.finish()?;
            (combined, index_stored)
        };

        Ok(index.kind.prepare_layout(
            widths,
            flags,
            chunk_dims_u32,
            element_size,
            &combined,
            Some(index_stored),
            has_filters,
        )?)
    }

    /// Writes a committed dataset's new PAGE chunks and returns its stored index address.
    ///
    /// Reserves a reusable raw allocation for the complete new payload when available, or one
    /// raw allocation per prepared chunk. Plans the chosen payload and each complete array
    /// block before emission, reserving metadata through [`ArrayIndexPlan`]. With no new
    /// chunks, reserves only index metadata.
    ///
    /// On a preferred allocation, writes the encoded chunk slices through one reserved producer.
    /// Complete reservations remain unavailable after partial emission. The caller handles
    /// allocation rollback and publication within the enclosing commit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for chunk-size arithmetic, array geometry or encoding errors, or
    /// invalid allocated addresses. Returns `Error::Io` if writing payload, metadata, or PAGE
    /// padding fails, or [`Error::AllocationPublicationUncertain`] if allocation publication is
    /// uncertain.
    fn write_paged_appended_chunks(
        &mut self,
        appended_index: &AppendIndex,
        chunk_bytes: u64,
        has_filters: bool,
        kept_chunks: &[ChunkRecord],
        new_chunks: &[EncodedChunk],
    ) -> Result<(Vec<ChunkRecord>, RelativeAddress), Error> {
        let base = self.context.address_map();
        let kind = appended_index.kind.array_kind().ok_or_else(|| {
            FormatError::Internal("a paged array append has no array index".into())
        })?;
        let index = ArrayIndexPlan::new(
            kind,
            SlotOccupancy::Slots(&appended_index.slot_of_chunk),
            appended_index.index_slots,
            chunk_bytes,
            self.context.widths(),
            has_filters,
        )?;
        let metadata = index.requests()?;
        let length = new_chunks.iter().try_fold(0_u64, |offset, chunk| {
            offset
                .checked_add(chunk.stored_size())
                .ok_or(FormatError::OffsetOverflow {
                    offset,
                    length: chunk.stored_size(),
                })
        })?;
        let (choice, mut reservations) = if let Some(length) = NonZeroByteLength::new(length) {
            self.plan_blocks_with_fallback(
                BlockRequest::complete(
                    ReservationRequest::new(length, AllocationClass::Raw),
                    EncodingDependency::Independent,
                ),
                &metadata,
                || {
                    new_chunks
                        .iter()
                        .map(|chunk| {
                            Ok(BlockRequest::complete(
                                ReservationRequest::new(
                                    NonZeroByteLength::new(chunk.stored_size()).ok_or(
                                        FormatError::InvalidChunkGeometry(
                                            "chunk allocation is empty",
                                        ),
                                    )?,
                                    AllocationClass::Raw,
                                ),
                                EncodingDependency::Independent,
                            ))
                        })
                        .collect()
                },
            )
        } else {
            self.plan_blocks(&metadata)
                .map(|plan| (ReservationChoice::Fallback, plan))
        }?;
        let mut combined = kept_chunks.to_vec();
        match choice {
            ReservationChoice::Preferred => {
                let mut address = base.to_stored(reservations.reservations()[0].range().start())?;
                for chunk in new_chunks {
                    combined.push(ChunkRecord {
                        address,
                        stored_size: chunk.stored_size(),
                        filter_mask: chunk.filter_mask(),
                    });
                    address = address.checked_add(chunk.stored_size())?;
                }
                reservations.write_next_with(|writer| {
                    new_chunks
                        .iter()
                        .try_for_each(|chunk| writer.write(chunk.bytes()))
                })?;
            }
            ReservationChoice::Fallback => {
                for (chunk, reservation) in new_chunks.iter().zip(reservations.reservations()) {
                    combined.push(ChunkRecord {
                        address: base.to_stored(reservation.range().start())?,
                        stored_size: chunk.stored_size(),
                        filter_mask: chunk.filter_mask(),
                    });
                }
                for chunk in new_chunks {
                    reservations.write_next(chunk.bytes())?;
                }
            }
        }
        let address = index.write(&appended_index.slots(&combined)?, &mut reservations)?;
        reservations.finish()?;
        Ok((combined, address))
    }

    /// Writes retained chunks and their index through one complete raw reservation.
    ///
    /// Constructs the final index and header messages at the reserved address before writing
    /// content. Submits one borrowed slice per chunk and the final index slice through the
    /// reservation plan. A zero-length region uses a scalar zero-length reservation.
    ///
    /// Complete capacity remains reserved after partial emission. The caller handles allocation
    /// rollback and reference publication within the enclosing commit.
    ///
    /// # Working memory
    ///
    /// Index preparation allocates chunk records, slot lookup storage, and encoding buffers.
    /// The final index remains allocated until header extraction. The caller retains raw input
    /// and encoded chunks, with compression scratch allocated during their preparation.
    /// Operation buffering can copy submitted slices and retain spare capacity after emission.
    /// Backend mirroring has separate storage. Physical write grouping depends on operation
    /// buffering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for chunk or index geometry, address conversion, encoding, or
    /// reservation length errors. Returns `Error::Io` if content or padding writes fail, or
    /// [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain.
    fn write_contiguous_chunk_set<'a>(
        &mut self,
        set: &'a CompressedChunkSet,
    ) -> Result<ChunkedHeader<'a>, Error> {
        let length = chunked_write::chunked_data_len(set)?;
        let Some(size) = NonZeroByteLength::new(length) else {
            let placement = self.reserve(0, AllocationClass::Raw)?;
            let address = self
                .context
                .address_map()
                .to_stored(PhysicalAddress::new(placement.address()))?;
            let header = set.header_at(address, address)?;
            self.place(placement, &[])?;
            return Ok(header);
        };
        let request = BlockRequest::complete(
            ReservationRequest::new(size, AllocationClass::Raw),
            EncodingDependency::Allocation,
        );
        let mut reservations = self.plan_blocks(core::slice::from_ref(&request))?;
        let address = reservations
            .address_map()
            .to_stored(reservations.reservations()[0].range().start())?;
        let plan = chunked_write::plan_chunked_at(set, address)?;
        if plan.data_len != length {
            return Err(FormatError::Internal(
                "chunked creation length differs from its reservation".into(),
            )
            .into());
        }
        reservations.write_next_with(|writer| plan.emit(|bytes| writer.write(bytes)))?;
        reservations.finish()?;
        Ok(plan.into_header())
    }

    /// Writes retained chunks and encodes their array index at reserved addresses.
    ///
    /// The caller obtains `geometry` from `set`. For a nonempty payload, the writer prefers one raw
    /// allocation, including the index in flat files. When attempting reuse, the writer reserves each
    /// chunk separately if the preferred allocation cannot be reserved. In paged files and the flat
    /// fallback, the writer reserves each complete index block through [`ArrayIndexPlan`]'s metadata
    /// requests. The writer encodes chunk records from the chosen stored addresses, sizes, filter
    /// masks, and logical slots.
    ///
    /// Complete capacity remains reserved after partial emission. The caller handles allocation
    /// rollback and reference publication within the enclosing commit.
    ///
    /// # Working memory
    ///
    /// The caller retains raw input and encoded chunks, with compression scratch allocated during
    /// their preparation. Placement allocates requests, reservations, and chunk records. Index
    /// preparation allocates slot lookup storage and encoding buffers. The writer submits retained
    /// chunk slices through the reservation plan. Operation buffering and backend mirroring have
    /// separate storage, and physical write grouping depends on operation buffering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for invalid geometry, addresses, slot records, or header encoding.
    /// Returns `Error::Io` if writing payload, metadata, or padding fails, or
    /// [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain.
    fn write_array_chunk_set<'a>(
        &mut self,
        set: &'a CompressedChunkSet,
        geometry: ChunkArrayGeometry<'_>,
    ) -> Result<ChunkedHeader<'a>, Error> {
        let ChunkArrayGeometry {
            widths,
            kind,
            occupied,
            slots,
            chunk_bytes,
            filtered,
        } = geometry;
        let index = ArrayIndexPlan::new(
            kind,
            SlotOccupancy::Slots(&occupied),
            slots,
            chunk_bytes,
            widths,
            filtered,
        )?;
        drop(occupied);
        let length = set.chunks().iter().try_fold(0_u64, |offset, chunk| {
            offset
                .checked_add(chunk.stored_size())
                .ok_or(FormatError::OffsetOverflow {
                    offset,
                    length: chunk.stored_size(),
                })
        })?;
        let metadata = index.requests()?;
        let paged = self.space.is_paged();
        let (choice, mut reservations) =
            self.plan_created_array_storage(set, ByteLength::new(length), &metadata)?;
        if !paged && choice == ReservationChoice::Preferred {
            let address = reservations
                .address_map()
                .to_stored(reservations.reservations()[0].range().start())?;
            let plan = chunked_write::plan_chunked_at(set, address)?;
            if plan.data_len != reservations.reservations()[0].range().length() {
                return Err(FormatError::Internal(
                    "chunked creation length differs from its reservation".into(),
                )
                .into());
            }
            reservations.write_next_with(|writer| plan.emit(|bytes| writer.write(bytes)))?;
            reservations.finish()?;
            return Ok(plan.into_header());
        }
        let mut records = Vec::with_capacity(set.chunks().len());
        if length > 0 {
            match choice {
                ReservationChoice::Preferred => {
                    let mut cursor = reservations
                        .address_map()
                        .to_stored(reservations.reservations()[0].range().start())?;
                    for chunk in set.chunks() {
                        records.push(ChunkRecord {
                            address: cursor,
                            stored_size: chunk.stored_size(),
                            filter_mask: chunk.filter_mask(),
                        });
                        cursor = cursor.checked_add(chunk.stored_size())?;
                    }
                    reservations.write_next_with(|writer| {
                        set.chunks()
                            .iter()
                            .try_for_each(|chunk| writer.write(chunk.bytes()))
                    })?;
                }
                ReservationChoice::Fallback => {
                    for (chunk, reservation) in set.chunks().iter().zip(reservations.reservations())
                    {
                        records.push(ChunkRecord {
                            address: reservations
                                .address_map()
                                .to_stored(reservation.range().start())?,
                            stored_size: chunk.stored_size(),
                            filter_mask: chunk.filter_mask(),
                        });
                    }
                    for chunk in set.chunks() {
                        reservations.write_next(chunk.bytes())?;
                    }
                }
            }
        }
        let slots = set.index_slots(&records)?;
        let address = index.write(&slots, &mut reservations)?;
        reservations.finish()?;
        Ok(set.header(&records, Some(address))?)
    }

    /// Reserves a compound payload or separate chunks with complete array index capacity.
    ///
    /// The caller passes the total stored chunk length as `length` and metadata requests from the
    /// same [`ArrayIndexPlan`]. The preferred raw allocation includes metadata in flat files.
    /// In paged files, the writer reserves metadata blocks separately.
    ///
    /// When reuse is available and a fresh PAGE boundary is not pending, the writer tries the
    /// preferred allocation through [`Self::plan_blocks_with_fallback`]. On a miss, the
    /// writer constructs independent chunk requests once. With no reusable raw space in paged
    /// files, or no reusable space in flat files, the writer plans the preferred shape directly.
    /// The caller handles rollback and publication for the complete plan, including partial
    /// reservation failures.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the preferred length overflows or a fallback chunk has zero
    /// stored length. Propagates reservation errors from [`Self::plan_blocks`] and
    /// [`Self::plan_blocks_with_fallback`].
    fn plan_created_array_storage(
        &mut self,
        set: &CompressedChunkSet,
        length: ByteLength,
        metadata: &[BlockRequest],
    ) -> Result<(ReservationChoice, ReservationPlan<'_>), Error> {
        let paged = self.space.is_paged();
        let dependency = if paged {
            EncodingDependency::Independent
        } else {
            EncodingDependency::Allocation
        };
        let reuse = self.fresh_page_boundary.is_none()
            && if paged {
                self.space.largest(AllocationClass::Raw) > ByteLength::new(0)
            } else {
                self.space.reusable_sections().next().is_some()
            };
        let preferred = if paged {
            length
        } else {
            metadata.iter().try_fold(length, |offset, request| {
                offset
                    .checked_add(request.encoded_length())
                    .ok_or(FormatError::OffsetOverflow {
                        offset: offset.get(),
                        length: request.encoded_length().get(),
                    })
            })?
        };
        if let Some(size) = preferred.nonzero()
            && reuse
        {
            self.plan_blocks_with_fallback(
                BlockRequest::complete(
                    ReservationRequest::new(size, AllocationClass::Raw),
                    dependency,
                ),
                if paged { metadata } else { &[] },
                || {
                    let mut requests = set
                        .chunks()
                        .iter()
                        .map(|chunk| {
                            Ok(BlockRequest::complete(
                                ReservationRequest::new(
                                    NonZeroByteLength::new(chunk.stored_size()).ok_or(
                                        FormatError::InvalidChunkGeometry(
                                            "chunk allocation is empty",
                                        ),
                                    )?,
                                    AllocationClass::Raw,
                                ),
                                EncodingDependency::Independent,
                            ))
                        })
                        .collect::<Result<Vec<_>, FormatError>>()?;
                    if !paged {
                        requests.extend_from_slice(metadata);
                    }
                    Ok(requests)
                },
            )
        } else {
            let mut requests = Vec::new();
            if let Some(size) = preferred.nonzero() {
                requests.push(BlockRequest::complete(
                    ReservationRequest::new(size, AllocationClass::Raw),
                    dependency,
                ));
            }
            if paged {
                requests.extend_from_slice(metadata);
            }
            self.plan_blocks(&requests)
                .map(|plan| (ReservationChoice::Preferred, plan))
        }
    }

    /// Places attributes selected for dense storage during dataset preparation.
    ///
    /// Returns an Attribute Info message for dense storage, or `None` for inline attributes.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`file_writer::finalize_dense_attrs`] and
    /// [`place_dense_attrs`](Self::place_dense_attrs) when the attributes require dense storage.
    fn place_dense_attrs_if_needed(
        &mut self,
        fd: &mut FlatDataset,
    ) -> Result<Option<AttributeInfoMessage>, Error> {
        let Some(prepared) = fd.dense_attrs.take() else {
            return Ok(None);
        };
        self.place_dense_attrs(&file_writer::finalize_dense_attrs(prepared, &fd.attrs)?)
            .map(Some)
    }

    fn reserve_eof_dataset_header(
        &mut self,
        raw_len: u64,
        reserved_len: usize,
        tail: Option<HeaderTailSectorPlan>,
    ) -> Result<Option<PreplacedDatasetHeader>, Error> {
        if !self.raw_appends_at_eof(raw_len) || self.has_metadata_window(reserved_len as u64) {
            return Ok(None);
        }
        let (header_slot, nil_padding) = match tail {
            Some(tail) => self.reserve_object_header_with_sector_tail(tail)?,
            None => (self.reserve_sector_aligned_object_header(reserved_len)?, 0),
        };
        let actual_len = header_slot.len().to_usize()?;
        let header_addr = match header_slot {
            super::Placement::Aggregated { addr, end, .. } => {
                self.pad_zeros_to(end)?;
                addr
            }
            super::Placement::Appended { addr, len } => {
                self.pad_zeros_to(addr + len)?;
                addr
            }
            super::Placement::Reused { addr, .. } => addr,
        };
        Ok(Some(PreplacedDatasetHeader {
            address: header_addr,
            reserved_len: actual_len,
            nil_padding,
        }))
    }

    fn finish_sector_dataset_header(
        &mut self,
        preplaced_header: Option<PreplacedDatasetHeader>,
        oh: &[u8],
        length_mismatch_error: &'static str,
    ) -> Result<ObjectId, Error> {
        if let Some(preplaced) = preplaced_header {
            if oh.len() != preplaced.reserved_len {
                return Err(FormatError::Internal(length_mismatch_error.into()).into());
            }
            self.write_at(preplaced.address, oh)?;
            Ok(ObjectId::new(PhysicalAddress::new(preplaced.address)))
        } else {
            self.place_sector_aligned_object_header(oh)
        }
    }

    fn place_and_resolve_staged_vl_collections(
        &mut self,
        fd: &mut FlatDataset,
    ) -> Result<Vec<FileRange>, Error> {
        let base = self.context.address_map();
        let Some(collections) = fd.storage.staged_vl_collections() else {
            return Ok(Vec::new());
        };
        let mut placed_vl_heaps = Vec::new();
        let addrs = if collections.is_empty() {
            Vec::new()
        } else {
            let placed_addrs = self.place_vl_collections(collections)?;
            placed_vl_heaps = placed_addrs
                .iter()
                .zip(collections)
                .map(|(&addr, collection)| {
                    FileRange::new(
                        base.to_physical(RelativeAddress::new(addr))?,
                        collection.len() as u64,
                    )
                })
                .collect::<Result<Vec<_>, FormatError>>()?;
            placed_addrs
        };
        fd.storage
            .resolve_vl_references(self.context.widths().offsets, &addrs)?;
        Ok(placed_vl_heaps)
    }

    fn raw_appends_at_eof(&self, raw_len: u64) -> bool {
        (self.aggregation.is_some() || self.space.page_size().is_some())
            && raw_len > 0
            && raw_len > self.space.largest(AllocationClass::Raw).get()
    }

    fn has_metadata_window(&self, header_len: u64) -> bool {
        self.aggregation
            .is_some_and(|aggr| aggr.unused_metadata_len() >= header_len)
            || self.space.largest(AllocationClass::Metadata).get() >= header_len
    }

    fn prepare_chunked_dataset(&self, fd: &FlatDataset) -> Result<CompressedChunkSet, Error> {
        let widths = self.context.widths();
        let chunk_dims = fd.chunk_options.resolve_chunk_dims(fd.ds.dimensions());
        let ctx = filters::chunk_context_from_stored_datatype(
            &chunk_dims,
            &fd.dt,
            hdf5_pure_format::__private::stored_element_size(&fd.dt, widths.offsets)?,
        );
        let elem = ctx.element_size.narrow::<NonZeroUsize>()?;
        let fill_time = fd.fill_time;
        let resolved = fd.storage.resolved_bytes()?;
        let fill = FillPattern::from_value(fd.fill.as_ref().map(PreparedFill::as_bytes), elem);
        let allocation = fd.storage.allocation();
        let index = PlannedChunkIndex::plan(
            widths,
            fd.ds.dimensions(),
            &chunk_dims,
            ctx.element_size,
            fd.maxshape.as_deref(),
            fd.chunk_options.has_filters(allocation),
            allocation,
        )?;
        let payload = fd.chunk_options.encode_payload(
            ctx,
            fd.ds.dimensions(),
            fill,
            fill_time,
            allocation,
            resolved,
        )?;
        Ok(CompressedChunkSet::from_prepared(index, payload)?)
    }

    fn select_chunk_array_geometry<'a>(
        &self,
        set: &'a CompressedChunkSet,
        min_chunk_size: u64,
    ) -> Option<ChunkArrayGeometry<'a>> {
        if self.space.page_size().is_some()
            || (!set.chunks().is_empty()
                && self.fresh_page_boundary.is_none()
                && self.space.largest(AllocationClass::Raw).get() >= min_chunk_size)
        {
            set.array_geometry()
        } else {
            None
        }
    }

    /// Allocates encoded chunks and their rebuilt index, returning the replacement layout.
    pub(super) fn place_chunked_overwrite_layout(
        &mut self,
        overwrite: &ChunkedOverwrite,
        pipeline_message: Option<&[u8]>,
        chunks: &[EncodedChunk],
    ) -> Result<ChunkedLayout<'static>, Error> {
        let meta: Vec<ChunkMeta> = chunks
            .iter()
            .map(|chunk| ChunkMeta {
                compressed_size: chunk.stored_size(),
                filter_mask: chunk.filter_mask(),
            })
            .collect();
        self.place_verbatim_chunks(
            &overwrite.geometry,
            overwrite.flags,
            pipeline_message,
            &meta,
            &PreparedChunkProvider { chunks },
        )
    }

    /// Places stored chunk bytes and their rebuilt index and returns the replacement layout.
    ///
    /// Uses the retained geometry for sizing and emission at the session's widths. Preserves
    /// encoded chunk payloads, sizes, and filter masks.
    ///
    /// # Errors
    ///
    /// Returns planning errors from [`ChunkGeometry::plan_verbatim`], reservation and placement
    /// errors from [`Self::place_relocatable`], or chunk-provider and emission errors.
    pub(super) fn place_verbatim_chunks(
        &mut self,
        geometry: &ChunkGeometry,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<&[u8]>,
        meta: &[ChunkMeta],
        chunks: &dyn ChunkProvider,
    ) -> Result<ChunkedLayout<'static>, Error> {
        let widths = self.context.widths();
        let prepared = geometry.prepare_verbatim(
            widths,
            flags,
            pipeline_message,
            meta,
            RelativeAddress::ZERO,
        )?;
        if self.space.page_size().is_some() && prepared.array_kind().is_some() {
            return self.write_paged_verbatim_chunks(prepared, chunks);
        }
        let sizing = prepared.into_layout()?;
        let (_, layout) =
            self.place_relocatable(sizing.plan.total_len, AllocationClass::Raw, |stored_base| {
                let layout =
                    geometry.plan_verbatim(widths, flags, pipeline_message, meta, stored_base)?;
                let mut buf =
                    Vec::with_capacity(usize::try_from(layout.plan.total_len).unwrap_or(0));
                chunked_write::emit_chunked_data_verbatim(&mut buf, &layout.plan, chunks)
                    .map_err(EmissionError::into_format)?;
                Ok((buf, layout.layout))
            })?;
        Ok(layout)
    }

    /// Writes a PAGE provider payload and complete metadata index, returning its checked layout.
    ///
    /// The prepared records must describe an array and a nonempty payload. The writer reserves one
    /// contiguous raw allocation and separate complete metadata blocks through [`ArrayIndexPlan`].
    /// Payload emission through [`VerbatimChunks::emit_chunks`] precedes index emission, with
    /// stored references assigned from the reservation plan's address map.
    ///
    /// Complete reservations remain unavailable after partial emission. The caller is responsible
    /// for allocation rollback and publication within the enclosing commit.
    ///
    /// # Working memory
    ///
    /// The provider scratch buffer is separate from retained source payloads, preparation and slot
    /// metadata, index encoding buffers, and image buffering or mirroring.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if array geometry is absent, the payload is empty, provider output
    /// differs from its records, or geometry, address conversion, or encoding fails. Returns
    /// provider errors through [`Error::Format`], `Error::Io` for failed writes, or
    /// [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain.
    fn write_paged_verbatim_chunks(
        &mut self,
        mut prepared: VerbatimChunks<'_>,
        provider: &dyn ChunkProvider,
    ) -> Result<ChunkedLayout<'static>, Error> {
        let ChunkArrayGeometry {
            widths,
            kind,
            occupied,
            slots,
            chunk_bytes,
            filtered,
        } = prepared.array_geometry().ok_or_else(|| {
            FormatError::Internal("a paged verbatim array has no index geometry".into())
        })?;
        let index = ArrayIndexPlan::new(
            kind,
            SlotOccupancy::Slots(&occupied),
            slots,
            chunk_bytes,
            widths,
            filtered,
        )?;
        drop(occupied);
        let length = NonZeroByteLength::new(prepared.payload_len()).ok_or(
            FormatError::InvalidChunkGeometry("verbatim chunk storage is empty"),
        )?;
        let mut requests = vec![BlockRequest::complete(
            ReservationRequest::new(length, AllocationClass::Raw),
            EncodingDependency::Independent,
        )];
        requests.extend(index.requests()?);
        let mut reservations = self.plan_blocks(&requests)?;
        let address = reservations
            .address_map()
            .to_stored(reservations.reservations()[0].range().start())?;
        prepared.assign_data_address(address)?;
        reservations.write_next_with(|writer| {
            prepared
                .emit_chunks(provider, |bytes| writer.write(bytes))
                .map_err(|error| match error {
                    EmissionError::Format(error) => Error::Format(error),
                    EmissionError::Writer(error) => error,
                })
        })?;
        let address = index.write(&prepared.index_slots()?, &mut reservations)?;
        reservations.finish()?;
        Ok(prepared.into_payload_and_layout(address)?.1)
    }

    /// Adds elements to the prepared bytes and leading dimension of a staged creation.
    ///
    /// Chunked storage and an unlimited dimension are not required. A nonempty append to an
    /// unallocated declaration first allocates an element buffer and fills the existing elements
    /// according to its fill settings. With the `provenance` feature, digest attributes are
    /// recomputed from the extended bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] for mixed or mismatched element types, unresolved
    /// per-element references, a scalar or zero-byte row, an incomplete row, arithmetic
    /// overflow, or a leading dimension beyond its declared maximum. Returns [`Error::Format`]
    /// with [`FormatError::ValueTooLargeForPlatform`] if a nonempty append would require an
    /// element buffer larger than [`isize::MAX`] bytes, or with [`FormatError::Internal`] if no
    /// dataset is staged at `path`.
    fn extend_staged_dataset(
        &mut self,
        path: &ObjectPathBuf,
        builder: &AppendBuilder,
    ) -> Result<(), Error> {
        if builder.dt_conflict() {
            return Err(Error::AppendUnsupported(
                "this append mixes element datatypes\n\
                 HINT: use one element type per append",
            ));
        }
        let fd = self.staged.dataset_at_mut(path).ok_or_else(|| {
            FormatError::Internal("no dataset is staged at the path of the append".into())
        })?;
        if !fd.storage.elements_resolved()
            || hdf5_pure_format::__private::datatype_holds_variable_length(&fd.dt)
        {
            return Err(Error::AppendUnsupported(
                "a staged variable-length-string or object-reference dataset cannot be appended \
                 to before it is committed: its per-element side table is built with the \
                 dataset\n\
                 HINT: supply every element when the dataset is created",
            ));
        }
        if let Some(dt) = builder.elem_dt()
            && !append::datatypes_match(&fd.dt, dt)
        {
            return Err(Error::AppendUnsupported(
                "appended element datatype does not match the staged dataset's datatype",
            ));
        }
        let Some((lead, inner)) = fd.ds.dimensions().split_first() else {
            return Err(Error::AppendUnsupported(
                "a scalar dataset has no dimension to append along",
            ));
        };
        let mut row_bytes = NonZeroU64::from(hdf5_pure_format::__private::stored_element_size(
            &fd.dt,
            self.context.widths().offsets,
        )?)
        .get();
        for &d in inner {
            row_bytes = row_bytes.checked_mul(d).ok_or(Error::AppendUnsupported(
                "staged dataset row size overflows",
            ))?;
        }
        if row_bytes == 0 {
            return Err(Error::AppendUnsupported(
                "a staged dataset whose rows hold no bytes cannot be appended to",
            ));
        }
        let bytes = builder.raw();
        if !(bytes.len() as u64).is_multiple_of(row_bytes) {
            return Err(Error::AppendUnsupported(
                "appended byte length is not a whole number of rows of the staged dataset",
            ));
        }
        let grown = lead
            .checked_add(bytes.len() as u64 / row_bytes)
            .ok_or(Error::AppendUnsupported("staged dataset length overflows"))?;
        if let Some(limit) = fd
            .ds
            .max_dimensions()
            .and_then(|m| m.first().copied())
            .and_then(MaxExtent::size)
            && limit < grown
        {
            return Err(Error::AppendUnsupported(
                "appending would grow the staged dataset past its maximum shape",
            ));
        }
        let extent = fd
            .extent
            .checked_add(bytes.len() as u64)
            .ok_or(Error::AppendUnsupported(
                "staged dataset byte size overflows",
            ))?;
        if !bytes.is_empty() && extent > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: extent,
                target: "staged dataset buffer",
            }
            .into());
        }
        let mut replacement =
            if fd.storage.allocation() == StorageAllocation::Unallocated && !bytes.is_empty() {
                let elem_size = hdf5_pure_format::__private::stored_element_size_usize(
                    &fd.dt,
                    self.context.widths().offsets,
                )?;
                Some(PreparedElements::Bytes(PreparedBytes::new(
                    FillPattern::new(
                        fd.fill_time,
                        fd.fill.as_ref().map(PreparedFill::as_bytes),
                        elem_size,
                    )
                    .buffer(fd.extent.to_usize()?)?,
                )))
            } else {
                None
            };
        if !bytes.is_empty() {
            let raw = replacement.as_mut().unwrap_or(&mut fd.storage).raw_mut()?;
            fd.ds.set_first_dimension(grown)?;
            raw.extend_from_slice(bytes);
        }
        if let Some(storage) = replacement {
            fd.storage = storage;
        }
        fd.extent = extent;
        #[cfg(feature = "provenance")]
        fd.rebuild_provenance();
        Ok(())
    }

    /// Returns owned replacement bytes after resolving any deferred heap references in place.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`resolve_deferred_bytes`](Self::resolve_deferred_bytes) for deferred
    /// values.
    pub(super) fn resolve_overwrite_bytes(
        &mut self,
        addr: PhysicalAddress,
        bytes: OverwriteBytes,
    ) -> Result<Vec<u8>, Error> {
        match bytes {
            OverwriteBytes::Prepared(raw) => Ok(raw),
            OverwriteBytes::Deferred(bytes) => self.resolve_deferred_bytes(addr, bytes),
        }
    }

    fn resolve_deferred_bytes(
        &mut self,
        addr: PhysicalAddress,
        bytes: DeferredBytes,
    ) -> Result<Vec<u8>, Error> {
        let DeferredBytes { mut raw, staging } = bytes;
        let superseded = self
            .vl_overwrite_heaps
            .get(&addr)
            .cloned()
            .unwrap_or_default();
        let base = self.context.address_map();
        let addrs = self.place_vl_collections(&staging.collections)?;
        type_builders::patch_vl_refs_masked_with_width(
            self.context.widths().offsets,
            &mut raw,
            &staging.patch_offsets,
            &addrs,
        )?;
        let placed = addrs
            .iter()
            .zip(&staging.collections)
            .map(|(&a, c)| {
                FileRange::new(base.to_physical(RelativeAddress::new(a))?, c.len() as u64)
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        self.vl_overwrite_heaps.insert(addr, placed);
        self.superseded_heaps.extend(superseded);
        Ok(raw)
    }

    fn push_staged_dataset_write(
        &mut self,
        path: &ObjectPathBuf,
        builder: DatasetBuilder,
    ) -> Result<(), Error> {
        if path.split_leaf().is_none() {
            return Err(Error::EditUnsupported("cannot overwrite the root group"));
        }
        let values = PreparedDataset::parse(self.context.widths().lengths, builder)?
            .into_overwrite()?
            .into_widths(self.context.widths())?;
        self.staged
            .push(StagedOp::WriteDataset(path.clone(), values));
        Ok(())
    }

    fn staged_append_dimension(&self, path: &ObjectPathBuf) -> Option<u64> {
        if self.staged.appends().is_empty() {
            return None;
        }
        let target_addr = self.resolve_existing_object_address(path)?;
        let mut matched_appends = self.staged.appends().iter().filter(|entry| {
            &entry.path == path
                || self.resolve_existing_object_address(&entry.path) == Some(target_addr)
        });
        let first = matched_appends.next()?;
        let chunks = object_header::read_header_chunks(
            &self.image(),
            PhysicalAddress::new(target_addr),
            self.context.address_map(),
            self.context.widths(),
        )
        .ok()?;
        let region = chunks.to_region(self.context.widths()).ok()?;
        let inspection = AppendHeaderInspection::parse(&region, self.context.widths()).ok()?;
        let mut current = inspection.current_dim0();
        for entry in core::iter::once(first).chain(matched_appends) {
            let added = inspection.validate_builder(&entry.op).ok()?;
            current = inspection.checked_grown_dim(current, added).ok()?;
        }
        Some(current)
    }

    fn resolve_existing_object_address(&self, path: &ObjectPathBuf) -> Option<u64> {
        group_v2::resolve_path_any(
            self.opened_source().physical_view(),
            AccessMode::ReadWrite,
            self.context.superblock(),
            &path.as_path(),
        )
        .ok()
    }
}

/// Distinguishes prepared element bytes from variable-length values awaiting heap allocation.
pub(super) enum OverwriteBytes {
    /// Variable-length elements whose heap collections must be allocated.
    Deferred(DeferredBytes),
    /// Element bytes ready to write.
    Prepared(Vec<u8>),
}

impl OverwriteBytes {
    pub(super) fn new(raw: Vec<u8>, staging: Option<VlStringStaging>) -> Self {
        match staging {
            Some(staging) => Self::Deferred(DeferredBytes { raw, staging }),
            None => Self::Prepared(raw),
        }
    }
    pub(super) fn into_prepared(self) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::Prepared(raw) => Ok(raw),
            Self::Deferred(_) => Err(FormatError::Internal(
                "deferred variable-length bytes require heap placement before writing".into(),
            )),
        }
    }
}

struct PreplacedDatasetHeader {
    address: u64,
    reserved_len: usize,
    nil_padding: usize,
}

pub(super) struct DeferredBytes {
    raw: Vec<u8>,
    staging: VlStringStaging,
}

/// A replacement chunk-index kind and slot mapping for a grown dataset.
pub(super) struct AppendIndex {
    kind: ChunkIndexKind,
    /// The index slot assigned to each chunk in logical grid order.
    slot_of_chunk: Vec<u64>,
    /// The index's total capacity, including slots outside the current extent.
    index_slots: u64,
}

impl AppendIndex {
    /// Measures the replacement array index at `widths`, or returns zero for a single chunk.
    ///
    /// # Errors
    ///
    /// Returns slot-mapping errors from [`Self::slots`] or index-sizing errors from
    /// [`chunked_write::chunk_index_len`].
    fn encoded_len(
        &self,
        widths: FormatWidths,
        chunks: &[ChunkRecord],
        chunk_bytes: u64,
        has_filters: bool,
    ) -> Result<u64, FormatError> {
        self.kind.array_kind().map_or(Ok(0), |kind| {
            chunked_write::chunk_index_len(
                kind,
                &self.slots(chunks)?,
                chunk_bytes,
                widths.offsets,
                widths.lengths,
                has_filters,
            )
        })
    }

    /// Encodes the replacement array index at its stored address and file widths.
    ///
    /// Returns an empty buffer for a single-chunk layout, whose index is stored in the message.
    ///
    /// # Errors
    ///
    /// Returns slot-mapping errors from [`Self::slots`] or array-index serialization errors.
    fn build_at(
        &self,
        widths: FormatWidths,
        chunks: &[ChunkRecord],
        chunk_bytes: u64,
        has_filters: bool,
        address: RelativeAddress,
    ) -> Result<Vec<u8>, FormatError> {
        self.kind.array_kind().map_or_else(
            || Ok(Vec::new()),
            |kind| {
                kind.build_at(
                    widths,
                    &self.slots(chunks)?,
                    chunk_bytes,
                    has_filters,
                    address,
                )
            },
        )
    }

    /// Borrows chunk records under the planned logical-slot mapping.
    ///
    /// # Errors
    ///
    /// Returns mapping and capacity errors from [`IndexSlots::new`].
    fn slots<'a>(&'a self, chunks: &'a [ChunkRecord]) -> Result<IndexSlots<'a>, FormatError> {
        IndexSlots::new(chunks, &self.slot_of_chunk, self.index_slots)
    }
}

/// A staged dataset's values, metadata, and unresolved references.
pub(super) struct FlatDataset {
    pub(super) name: PathComponentBuf,
    pub(super) dt: Datatype,
    pub(super) ds: Dataspace,
    pub(super) storage: PreparedElements,
    /// The logical byte length of all elements, including unwritten values.
    pub(super) extent: u64,
    pub(super) attrs: Vec<hdf5_pure_format::__private::AttributeMessage>,
    /// Storage options used by the shared chunk writer.
    pub(super) chunk_options: ChunkOptions,
    /// Maximum dimensions, also recorded in the dataspace.
    pub(super) maxshape: Option<Vec<MaxExtent>>,
    deferred_targets: Option<Box<DatasetDeferredTargets>>,
    /// Prepared dense storage, or `None` for inline attributes or after placement.
    ///
    /// Reference patching and digest updates preserve serialized lengths.
    pub(super) dense_attrs: Option<write::DenseAttrs>,
    /// One fill element checked against the dataset datatype, or `None` for the default.
    pub(super) fill: Option<PreparedFill>,
    /// The fill policy after default normalization.
    pub(super) fill_time: FillTime,
    /// Inputs used to rebuild generated attributes after the prepared bytes change.
    #[cfg(feature = "provenance")]
    provenance: Option<StagedProvenance>,
}

impl FlatDataset {
    pub(super) fn set_dt_location(
        &mut self,
        location: DatatypeLocation,
    ) -> Result<(), FormatError> {
        let targets = self.deferred_targets.as_deref_mut().ok_or_else(|| {
            FormatError::Internal(
                "setting a committed datatype location on a dataset without deferred targets"
                    .into(),
            )
        })?;
        targets.dt_location = location;
        Ok(())
    }

    pub(super) fn take_vl_attrs(&mut self) -> Vec<(usize, Vec<Vec<u8>>)> {
        self.deferred_targets
            .as_deref_mut()
            .map_or_else(Vec::new, |targets| core::mem::take(&mut targets.vl_attrs))
    }

    /// Recomputes generated attributes over the prepared element bytes.
    ///
    /// Attribute order and serialized lengths are preserved, including the dense-storage decision.
    #[cfg(feature = "provenance")]
    pub(super) fn rebuild_provenance(&mut self) {
        let Some(prov) = &self.provenance else {
            return;
        };
        self.attrs.truncate(prov.attrs_start);
        let rebuilt = prov.inputs.build_attrs(self.storage.raw());
        self.attrs.extend(rebuilt);
    }

    pub(super) fn dt_target(&self) -> Option<&ObjectPathBuf> {
        self.deferred_targets
            .as_deref()
            .and_then(|targets| targets.dt_target.as_ref())
    }

    pub(super) fn attr_targets(&self) -> &[(usize, ObjectPathBuf)] {
        self.deferred_targets
            .as_deref()
            .map_or(&[], |targets| targets.attr_targets.as_slice())
    }

    pub(super) fn dt_location(&self) -> &DatatypeLocation {
        self.deferred_targets
            .as_deref()
            .map_or(&DatatypeLocation::Inline, |targets| &targets.dt_location)
    }
}

struct DatasetDeferredTargets {
    vl_attrs: Vec<(usize, Vec<Vec<u8>>)>,
    dt_target: Option<ObjectPathBuf>,
    dt_location: DatatypeLocation,
    attr_targets: Vec<(usize, ObjectPathBuf)>,
}

/// Records attribute-generation inputs and the attribute range replaced when values change.
#[cfg(feature = "provenance")]
struct StagedProvenance {
    /// The inputs used to construct generated attributes.
    inputs: crate::provenance::Provenance,
    /// The first generated attribute, following caller-supplied attributes.
    attrs_start: usize,
}

/// Prepares a dataset builder for storage in the pending edit set.
///
/// Variable-length collections, object-reference targets, and committed-datatype targets remain
/// unresolved until commit application. Unallocated declarations retain the logical byte length
/// derived from their shape and stored element size at `widths`. Converts canonical
/// variable-length values, fill values, and attribute storage before sizing. The `provenance`
/// feature computes digest attributes over the prepared values.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] for providers, unavailable filters, a link name too large
/// to encode, or chunked or extensible datasets with deferred element references.
///
/// Returns [`Error::Format`] for an invalid request, as described by [`PreparedDataset::parse`],
/// or an incompatible filtering policy, as described by [`PreparedDataset::into_in_place`].
///
/// Propagates field-width, variable-length conversion, chunk-size, filter-pipeline, and
/// dense-attribute preparation errors.
pub(super) fn flatten_dataset(
    widths: FormatWidths,
    db: DatasetBuilder,
    name: PathComponentBuf,
) -> Result<FlatDataset, Error> {
    let InPlaceDataset {
        metadata,
        storage,
        vl_attrs,
        attr_committed_datatype_targets,
    } = PreparedDataset::parse(widths.lengths, db)?.into_in_place()?;
    let DatasetMetadata {
        dt,
        element_size: canonical_element_size,
        ds,
        extent: canonical_extent,
        attrs: PreparedAttributes {
            messages: mut attrs,
        },
        chunk_options,
        mut fill,
        fill_time,
        committed_datatype_target,
        #[cfg(feature = "provenance")]
        provenance,
    } = metadata;
    let dt_target = committed_datatype_target
        .map(ObjectTarget::into_path)
        .transpose()?;
    let attr_targets = attr_committed_datatype_targets
        .into_iter()
        .map(|(index, target)| Ok((index, target.into_path()?)))
        .collect::<Result<Vec<_>, FormatError>>()?;
    write::Dataspace::new(&ds, widths.lengths)?;
    let storage = storage.into_widths(widths, &dt)?;
    let stored_element_size =
        hdf5_pure_format::__private::stored_element_size(&dt, widths.offsets)?;
    let elem_size = stored_element_size.narrow::<NonZeroUsize>()?;
    let extent = (canonical_extent / canonical_element_size.get() as u64)
        .checked_mul(NonZeroU64::from(stored_element_size).get())
        .ok_or(FormatError::DatasetSizeOverflow {
            size: canonical_extent,
            dimension: NonZeroU64::from(stored_element_size).get(),
        })?;
    if let Some(fill) = &mut fill {
        fill.narrow_variable_length(&dt, widths.offsets)?;
    }
    for (_, collections) in &vl_attrs {
        crate::attribute_request::validate_collections(widths, collections)?;
    }
    crate::attribute_request::prepare_attribute_widths(widths, &mut attrs)?;
    let maxshape = ds.max_dimensions().map(<[_]>::to_vec);
    let fill_time = fill_time.unwrap_or_default();
    if chunk_options.is_chunked() || maxshape.is_some() {
        chunk_options
            .refuse_unavailable_filters()
            .map_err(Error::EditUnsupported)?;
        let chunk_dims = chunk_options.resolve_chunk_dims(ds.dimensions());
        let ctx =
            filters::chunk_context_from_stored_datatype(&chunk_dims, &dt, stored_element_size);
        LogicalChunkSize::bounded(&chunk_dims, elem_size)?;
        chunk_options.build_pipeline(
            &ctx,
            FillPattern::from_value(fill.as_ref().map(PreparedFill::as_bytes), elem_size),
        )?;
    }

    if !chunk_options.is_chunked() && maxshape.is_none() {
        write::DataLayout::contiguous(
            LayoutVersion::Three,
            Some(RelativeAddress::new(0)),
            extent,
            widths,
        )?;
    }
    let link = write::Link::hard(
        widths.offsets,
        name.as_str(),
        RelativeAddress::new(0),
        Some(0),
        CharacterSet::Ascii,
    )?;
    if link.encoded_size() > OBJECT_HEADER_MESSAGE_MAX {
        return Err(Error::EditUnsupported(
            "dataset name is too long to encode as a link message",
        ));
    }

    #[cfg(feature = "provenance")]
    let provenance = provenance.map(|inputs| {
        let attrs_start = attrs.len();
        attrs.extend(inputs.build_attrs(storage.raw()));
        StagedProvenance {
            inputs,
            attrs_start,
        }
    });
    let attrs_are_dense =
        file_writer::needs_dense_attrs_with_widths(widths, &attrs).map_err(Error::Format)?;
    let dense_attrs = if attrs_are_dense {
        let fixups =
            vl_attrs
                .iter()
                .map(|(attribute, _)| DenseAttrFixup::GlobalHeap {
                    attribute: *attribute,
                })
                .chain(attr_targets.iter().map(|(attribute, _)| {
                    DenseAttrFixup::CommittedDatatype {
                        attribute: *attribute,
                    }
                }));
        #[cfg(feature = "provenance")]
        let fixups = fixups.chain(provenance.iter().map(|prov| DenseAttrFixup::Payload {
            attribute: prov.attrs_start,
        }));
        Some(write::DenseAttrs::with_widths(
            widths,
            &attrs,
            DenseAttrCreationOrder::Untracked,
            fixups,
        )?)
    } else {
        None
    };

    let deferred_targets = if vl_attrs.is_empty() && dt_target.is_none() && attr_targets.is_empty()
    {
        None
    } else {
        Some(Box::new(DatasetDeferredTargets {
            vl_attrs,
            dt_target,
            dt_location: DatatypeLocation::Inline,
            attr_targets,
        }))
    };

    Ok(FlatDataset {
        name,
        dt,
        ds,
        storage,
        extent,
        attrs,
        chunk_options,
        maxshape,
        deferred_targets,
        dense_attrs,
        fill,
        fill_time,
        #[cfg(feature = "provenance")]
        provenance,
    })
}

/// Returns a copy of `region` with `layout` encoded as its first Data Layout message.
///
/// The rewritten record has no flag set and, where the region tracks creation order, a creation
/// index of 0. Every other record is copied unchanged, a later Data Layout message included.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if `region` lacks a Data Layout message or if the body of a
/// record it reads runs past the end of `region`. Returns [`Error::Format`] if preparing or
/// encoding the replacement record fails.
pub(super) fn replace_layout_message(
    region: &OhRegion,
    layout: write::DataLayout<'_>,
) -> Result<OhRegion, Error> {
    let splice = region
        .splice_first(MessageType::DATA_LAYOUT)?
        .ok_or(Error::EditUnsupported(
            "chunked dataset header has no data-layout message to relocate",
        ))?;
    Ok(region.with_bytes(splice.replace_typed_record(MessageFlags::NONE, 0, layout)?))
}

/// Returns a copy of `region` whose first Dataspace message has `new_dataspace_body` as its body.
///
/// The rewritten record has no flag set and, where the region tracks creation order, a creation
/// index of 0. Every other record is copied unchanged, a later Dataspace message included.
///
/// # Errors
///
/// Returns [`Error::AppendUnsupported`] if `region` lacks a Dataspace message,
/// [`Error::EditUnsupported`] if the body of a record it reads runs past the end of `region`, and
/// [`Error::Format`] if `new_dataspace_body` is longer than [`OBJECT_HEADER_MESSAGE_MAX`].
pub(super) fn replace_dataspace_message(
    region: &OhRegion,
    new_dataspace_body: &[u8],
) -> Result<OhRegion, Error> {
    let splice = region
        .splice_first(MessageType::DATASPACE)?
        .ok_or(Error::AppendUnsupported(
            "dataset header has no dataspace message to grow",
        ))?;
    Ok(region.with_bytes(splice.replace_record(MessageFlags::NONE, 0, new_dataspace_body)?))
}

/// Compares datatype structure while ignoring byte order for one-byte fixed-point types.
///
/// Compound members and base types are compared recursively. All other fields must match.
pub(super) fn overwrite_datatypes_match(disk: &Datatype, staged: &Datatype) -> bool {
    match (disk, staged) {
        (Datatype::FixedPoint(disk), Datatype::FixedPoint(staged))
            if disk.size().get() == 1 && staged.size().get() == 1 =>
        {
            disk.layout() == staged.layout()
        }
        (Datatype::Compound(disk), Datatype::Compound(staged)) => {
            disk.size() == staged.size()
                && disk.members().len() == staged.members().len()
                && disk
                    .members()
                    .iter()
                    .zip(staged.members())
                    .all(|(disk, staged)| {
                        disk.name() == staged.name()
                            && disk.byte_offset() == staged.byte_offset()
                            && overwrite_datatypes_match(disk.datatype(), staged.datatype())
                    })
        }
        (Datatype::Enumeration(disk), Datatype::Enumeration(staged)) => {
            disk.size() == staged.size()
                && disk.members() == staged.members()
                && overwrite_datatypes_match(disk.base_type(), staged.base_type())
        }
        (
            Datatype::VariableLength(VariableLengthType::String(disk)),
            Datatype::VariableLength(VariableLengthType::String(staged)),
        ) => {
            disk.padding() == staged.padding()
                && disk.charset() == staged.charset()
                && overwrite_datatypes_match(disk.base_type(), staged.base_type())
        }
        (
            Datatype::VariableLength(VariableLengthType::Sequence(disk)),
            Datatype::VariableLength(VariableLengthType::Sequence(staged)),
        ) => overwrite_datatypes_match(disk.element_type(), staged.element_type()),
        (Datatype::Array(disk), Datatype::Array(staged)) => {
            disk.dimensions() == staged.dimensions()
                && overwrite_datatypes_match(disk.base_type(), staged.base_type())
        }
        _ => disk == staged,
    }
}

pub(super) struct ExistingPartialTail {
    pub(super) chunk: ChunkInfo,
    pub(super) allocation: ChunkAllocation,
}

/// Parsed dataset header messages for validating and planning a staged append.
pub(super) struct AppendHeaderInspection<'a> {
    datatype: Datatype,
    stored_element_size: NonZeroU32,
    dataspace_body: &'a [u8],
    dataspace_dim_offset: usize,
    dataspace: Dataspace,
    layout: DataLayout,
    flags: ChunkedLayoutFlags,
    spatial: [u64; 1],
    element_size: NonZeroUsize,
    raw_size: u64,
    pipeline: Option<FilterPipeline>,
    padding: PaddingFill,
}

impl<'a> AppendHeaderInspection<'a> {
    pub(super) fn parse(region: &'a OhRegion, widths: FormatWidths) -> Result<Self, Error> {
        let mut datatype: Option<(usize, usize)> = None;
        let mut dataspace_start: Option<usize> = None;
        let mut layout: Option<(usize, usize)> = None;
        let mut filter: Option<(usize, usize)> = None;
        let mut fill_msg: Option<(MessageType, Option<(usize, usize)>)> = None;
        let mut has_link = false;
        let mut p = 0;
        while let Some(record) = region.next_record(p)? {
            let record_start = p;
            let msg_type = record.msg_type();
            let Range {
                start: body,
                end: body_end,
            } = record.body_range();
            let shared = record.flags().is_shared();
            match msg_type {
                MessageType::DATATYPE => {
                    if shared {
                        return Err(Error::AppendUnsupported(
                            "dataset has a committed (shared) datatype, dataspace, or filter pipeline",
                        ));
                    }
                    datatype = Some((body, body_end));
                }
                MessageType::DATASPACE => {
                    if shared {
                        return Err(Error::AppendUnsupported(
                            "dataset has a committed (shared) datatype, dataspace, or filter pipeline",
                        ));
                    }
                    dataspace_start = Some(record_start);
                }
                MessageType::DATA_LAYOUT => {
                    if shared {
                        return Err(Error::AppendUnsupported(
                            "dataset has a committed (shared) datatype, dataspace, or filter pipeline",
                        ));
                    }
                    layout = Some((body, body_end));
                }
                MessageType::FILTER_PIPELINE => {
                    if shared {
                        return Err(Error::AppendUnsupported(
                            "dataset has a committed (shared) datatype, dataspace, or filter pipeline",
                        ));
                    }
                    filter = Some((body, body_end));
                }
                // Prefer the versioned fill message, then the first message of that type.
                MessageType::FILL_VALUE
                    if !matches!(fill_msg, Some((MessageType::FILL_VALUE, _))) =>
                {
                    fill_msg = Some((msg_type, (!shared).then_some((body, body_end))));
                }
                MessageType::FILL_VALUE_OLD if fill_msg.is_none() => {
                    fill_msg = Some((msg_type, (!shared).then_some((body, body_end))));
                }
                MessageType::LINK | MessageType::LINK_INFO | MessageType::SYMBOL_TABLE => {
                    has_link = true;
                }
                _ => {}
            }
            p = body_end;
        }
        if has_link {
            return Err(Error::AppendUnsupported(
                "append target is a group, not a dataset",
            ));
        }
        let (dt_b, dt_e) =
            datatype.ok_or(Error::AppendUnsupported("dataset header has no datatype"))?;
        let dataspace_record_start =
            dataspace_start.ok_or(Error::AppendUnsupported("dataset header has no dataspace"))?;
        let (lb, le) = layout.ok_or(Error::AppendUnsupported(
            "dataset header has no data layout",
        ))?;

        let decoded = read::Datatype::from_record(&region[dt_b..dt_e])?;
        let stored_element_size = decoded.element_size_at(widths.offsets)?;
        let datatype = decoded.into_datatype();

        let ds_record = region
            .next_record(dataspace_record_start)?
            .ok_or(Error::AppendUnsupported("dataset header has no dataspace"))?;
        let dataspace_record =
            DataspaceRecord::decode(ds_record.body_with_origin(), widths.lengths)?;
        let dataspace_body = dataspace_record.body().body();
        let dataspace_dim_offset = dataspace_record.dimension_fields().start;
        let dataspace = dataspace_record.into_shape();
        let layout = match DataLayout::inspect_prefix(&region[lb..le], widths)? {
            DataLayoutInspection::Complete(parsed) => parsed.into_value().into_layout(),
            DataLayoutInspection::VirtualHeader(_) => {
                return Err(Error::AppendUnsupported(
                    "append requires a chunked dataset",
                ));
            }
        };

        let DataLayout::Chunked { index, flags, .. } = &layout else {
            return Err(Error::AppendUnsupported(
                "append requires a chunked dataset",
            ));
        };
        if !matches!(
            index,
            ChunkIndexLayout::BTreeV1 { .. }
                | ChunkIndexLayout::ExtensibleArray { .. }
                | ChunkIndexLayout::FixedArray { .. }
                | ChunkIndexLayout::SingleChunk { .. }
        ) {
            return Err(Error::AppendUnsupported(
                "append requires a single-chunk, Fixed Array, Extensible Array, or version 1 \
                 B-tree index",
            ));
        }

        if dataspace.space_type() != DataspaceType::Simple || dataspace.dimensions().len() != 1 {
            return Err(Error::AppendUnsupported(
                "append requires a rank-1 dataset in this release",
            ));
        }

        let ChunkedGeometry {
            spatial,
            element_size,
            raw_size,
            ..
        } = ChunkedGeometry::with_offset_width(widths.offsets, &datatype, &dataspace, &layout)?;
        let spatial = [spatial[0]];
        let flags = *flags;

        let pipeline = match filter {
            Some((fb, fe)) => {
                let parsed = FilterPipeline::decode_prefix(&region[fb..fe], ())
                    .map_err(FormatError::from)?
                    .into_value();
                if !super::pipeline_reencodable(&parsed) {
                    return Err(Error::AppendUnsupported(
                        "dataset uses a filter this engine cannot re-encode",
                    ));
                }
                Some(parsed)
            }
            None => None,
        };
        let padding = match fill_msg {
            None => PaddingFill::from_optional_message(None),
            Some((_, None)) => PaddingFill::Unknown,
            Some((mt, Some((b, e)))) => {
                PaddingFill::from_optional_message(Some((mt, &region[b..e])))
            }
        };

        Ok(Self {
            datatype,
            stored_element_size,
            dataspace_body,
            dataspace_dim_offset,
            dataspace,
            layout,
            flags,
            spatial,
            element_size,
            raw_size,
            pipeline,
            padding,
        })
    }

    pub(super) fn dataspace(&self) -> &Dataspace {
        &self.dataspace
    }

    pub(super) fn layout(&self) -> &DataLayout {
        &self.layout
    }

    pub(super) fn uses_v1_btree(&self) -> bool {
        matches!(
            self.layout,
            DataLayout::Chunked {
                index: ChunkIndexLayout::BTreeV1 { .. },
                ..
            }
        )
    }

    pub(super) fn current_dim0(&self) -> u64 {
        self.dataspace.dimensions()[0]
    }

    pub(super) fn chunk_elems(&self) -> u64 {
        self.spatial[0]
    }

    pub(super) fn flags(&self) -> ChunkedLayoutFlags {
        self.flags
    }

    pub(super) fn element_size(&self) -> NonZeroUsize {
        self.element_size
    }

    pub(super) fn raw_size(&self) -> u64 {
        self.raw_size
    }

    pub(super) fn has_filters(&self) -> bool {
        self.pipeline.is_some()
    }

    pub(super) fn padding_is_unknown(&self) -> bool {
        matches!(self.padding, PaddingFill::Unknown)
    }

    pub(super) fn validate_builder(&self, ab: &AppendBuilder) -> Result<u64, Error> {
        if ab.dt_conflict() {
            return Err(Error::AppendUnsupported(
                "one append mixes element types\n\
                 HINT: use one element type per append",
            ));
        }
        if ab.raw().len() % self.element_size != 0 {
            return Err(Error::AppendUnsupported(
                "appended byte length is not a whole number of elements",
            ));
        }
        match ab.elem_dt() {
            Some(expected) if !append::datatypes_match(&self.datatype, expected) => {
                return Err(Error::AppendUnsupported(
                    "append datatype does not match the on-disk dataset (wrong element \
                     type or byte order)",
                ));
            }
            Some(_) => {}
            None => {
                if !append::datatype_is_raw_appendable(&self.datatype) {
                    return Err(Error::AppendUnsupported(
                        "a raw append to this dataset's datatype (non-little-endian, \
                         variable-length, or reference) could misencode the bytes\n\
                         HINT: use a typed append",
                    ));
                }
            }
        }
        Ok((ab.raw().len() / self.element_size) as u64)
    }

    pub(super) fn checked_grown_dim(
        &self,
        current_dim: u64,
        additional: u64,
    ) -> Result<u64, Error> {
        let new_dim = current_dim
            .checked_add(additional)
            .ok_or(Error::AppendUnsupported(
                "append would overflow the dataset dimension",
            ))?;
        let limit = self
            .dataspace
            .max_dimensions()
            .map_or(Some(self.current_dim0()), |maximum| maximum[0].size());
        if let Some(limit) = limit
            && new_dim > limit
        {
            return Err(Error::AppendUnsupported(
                "append exceeds the dataset's maximum first dimension",
            ));
        }
        Ok(new_dim)
    }

    pub(super) fn require_consistent_index(
        &self,
        src: &OpenedSource<'_>,
        widths: FormatWidths,
    ) -> Result<(), Error> {
        let base = src.address_map();
        if base.effective_base().get() > src.len() {
            return Err(Error::AppendUnsupported(
                "userblock base address past end-of-file",
            ));
        }
        let DataLayout::Chunked { index, .. } = &self.layout else {
            return Err(Error::AppendUnsupported(
                "append requires a chunked dataset",
            ));
        };
        let indexes = src.physical_view().stored();
        let filtered_index = match *index {
            ChunkIndexLayout::ExtensibleArray {
                address: Some(address),
                ..
            } => Some(
                hdf5_pure_metadata::__private::extensible_array::read_header(
                    &indexes, widths, address,
                )?
                .is_filtered(),
            ),
            ChunkIndexLayout::FixedArray {
                address: Some(address),
            } => Some(
                hdf5_pure_metadata::__private::fixed_array::read_header(&indexes, widths, address)?
                    .is_filtered(),
            ),
            ChunkIndexLayout::SingleChunk { filtered, .. } => Some(filtered.is_some()),
            ChunkIndexLayout::BTreeV1 { .. }
            | ChunkIndexLayout::Implicit { .. }
            | ChunkIndexLayout::FixedArray { .. }
            | ChunkIndexLayout::ExtensibleArray { .. }
            | ChunkIndexLayout::BTreeV2 { .. } => None,
        };
        if filtered_index.is_some_and(|filtered| filtered != self.has_filters()) {
            return Err(Error::AppendUnsupported(
                "dataset filter metadata is inconsistent (chunk-index client id \
                 disagrees with the filter pipeline)",
            ));
        }
        Ok(())
    }

    pub(super) fn plan_dense_existing_chunks(
        &self,
        src: &OpenedSource<'_>,
        widths: FormatWidths,
    ) -> Result<(Vec<ChunkRecord>, Option<ExistingPartialTail>), Error> {
        let base = src.address_map();
        let indexes = src.physical_view().stored();
        let infos = chunk_index::enumerate_chunks(&indexes, &self.layout, &self.dataspace, widths)?;
        let grid = chunked_read::plan_dense_grid(infos, self.dataspace.dimensions(), &self.spatial)
            .ok_or(Error::AppendUnsupported(
                "dataset has a sparse or inconsistent chunk grid; cannot append",
            ))?;
        let mut grid_order = grid.grid_order;

        let current_dim0 = self.current_dim0();
        let chunk_elems = self.spatial[0];
        let n_full = (current_dim0 / chunk_elems).to_usize()?;
        let has_partial = !current_dim0.is_multiple_of(chunk_elems);

        let mut kept_chunks = Vec::with_capacity(n_full);
        for ci in grid_order.iter().take(n_full) {
            kept_chunks.push(ChunkRecord {
                address: ci.address,
                stored_size: ci.chunk_size.get(),
                filter_mask: ci.filter_mask,
            });
        }
        let partial_tail = if has_partial {
            let chunk = grid_order.swap_remove(n_full);
            let allocation = ChunkAllocation::capture(base, &chunk)?;
            Some(ExistingPartialTail { chunk, allocation })
        } else {
            None
        };
        Ok((kept_chunks, partial_tail))
    }

    /// Rejects a partly filled last chunk under a version 1 B-tree index.
    pub(super) fn require_partial_tail_index(&self) -> Result<(), Error> {
        if self.uses_v1_btree() && !self.current_dim0().is_multiple_of(self.chunk_elems()) {
            return Err(Error::AppendUnsupported(
                "append to a partly filled last chunk requires a single-chunk, Fixed Array, or \
                 Extensible Array index",
            ));
        }
        Ok(())
    }

    pub(super) fn require_partial_tail_allowed(
        &self,
        current_dim: u64,
        options: AppendOptions,
    ) -> Result<(), Error> {
        let has_partial = !current_dim.is_multiple_of(self.spatial[0]);
        if has_partial
            && !self.flags.partial_edge_chunks_stored_unfiltered()
            && options.lossy_tail_reencoding() == LossyTailReencoding::Reject
            && let Some(pl) = &self.pipeline
            && !super::pipeline_lossless(pl)
        {
            return Err(Error::AppendUnsupported(LOSSY_TAIL_REFUSAL));
        }
        Ok(())
    }

    pub(super) fn plan_index(
        &self,
        widths: FormatWidths,
        new_dim0: u64,
    ) -> Result<AppendIndex, FormatError> {
        let (kind, slot_of_chunk, index_slots) = chunked_write::plan_index_slots(
            widths,
            &[new_dim0],
            &self.spatial,
            self.dataspace.max_dimensions(),
            self.raw_size,
            self.has_filters(),
            StorageAllocation::Allocated,
        )?;
        Ok(AppendIndex {
            kind,
            slot_of_chunk,
            index_slots,
        })
    }

    pub(super) fn placeholder_layout(
        &self,
        widths: FormatWidths,
        index: &AppendIndex,
    ) -> Result<ChunkedLayout<'static>, FormatError> {
        let dims_u32 = self.chunk_dims_u32()?;
        let single_chunk = [ChunkRecord {
            address: RelativeAddress::ZERO,
            stored_size: 1,
            filter_mask: 0,
        }];
        index.kind.build_layout(
            widths,
            self.flags,
            Cow::Owned(dims_u32),
            self.element_size,
            &single_chunk,
            Some(RelativeAddress::ZERO),
            self.has_filters(),
        )
    }

    pub(super) fn chunk_dims_u32(&self) -> Result<Vec<u32>, FormatError> {
        self.spatial
            .iter()
            .map(|&dim| dim.narrow::<u32>())
            .collect()
    }

    pub(super) fn new_dataspace_body(
        &self,
        widths: FormatWidths,
        new_dim0: u64,
    ) -> Result<Vec<u8>, FormatError> {
        if new_dim0 == UNDEF {
            return Err(FormatError::DatasetDimensionUnlimited { dimension: 0 });
        }
        let maximum = self
            .dataspace
            .max_dimensions()
            .map_or(Some(self.current_dim0()), |max| max[0].size());
        if let Some(maximum) = maximum
            && new_dim0 > maximum
        {
            return Err(FormatError::DataspaceMaximumTooSmall {
                dimension: 0,
                current: new_dim0,
                maximum,
            });
        }
        let mut updated = self.dataspace_body.to_vec();
        hdf5_pure_format::__private::write_length_at(
            &mut updated,
            self.dataspace_dim_offset,
            new_dim0,
            widths.lengths,
        )?;
        Ok(updated)
    }

    pub(super) fn into_encoder(self) -> ChunkedAppendEncoder {
        ChunkedAppendEncoder {
            datatype: self.datatype,
            stored_element_size: self.stored_element_size,
            flags: self.flags,
            spatial: self.spatial,
            element_size: self.element_size,
            pipeline: self.pipeline,
            padding: self.padding,
        }
    }
}

/// Encodes partial-tail and appended chunks for a rank-1 chunked dataset.
pub(super) struct ChunkedAppendEncoder {
    datatype: Datatype,
    stored_element_size: NonZeroU32,
    flags: ChunkedLayoutFlags,
    spatial: [u64; 1],
    element_size: NonZeroUsize,
    pipeline: Option<FilterPipeline>,
    padding: PaddingFill,
}

impl ChunkedAppendEncoder {
    pub(super) fn encode_chunks(
        &self,
        src: &OpenedSource<'_>,
        partial_tail: Option<&ChunkInfo>,
        current_dim: u64,
        new_dim: u64,
        appended: &[u8],
    ) -> Result<Vec<EncodedChunk>, Error> {
        let ctx = filters::chunk_context_from_stored_datatype(
            &self.spatial,
            &self.datatype,
            self.stored_element_size,
        );
        let mut scratch = FilterScratch::new();
        let live_prefix = match partial_tail {
            Some(partial) => {
                let indexes = src.physical_view().stored();
                Some(chunked_read::read_live_chunk_elements(
                    &indexes,
                    &mut scratch,
                    self.flags,
                    self.pipeline.as_ref(),
                    ctx,
                    partial,
                    current_dim,
                )?)
            }
            None => None,
        };
        let EncodedAppendChunks {
            chunks,
            completed_tail: _,
        } = EncodedAppendChunks::encode(
            &mut scratch,
            self.pipeline.as_ref(),
            ctx,
            AppendTailRequest {
                flags: self.flags,
                visibility: AppendExtentVisibility::PublishedOnly,
                current_dim,
                new_dim,
                live_prefix,
                appended,
                fill: self.padding.pattern(self.element_size),
            },
        )?;
        Ok(chunks)
    }
}

/// Parsed dataset header messages for validating and planning an overwrite.
pub(super) struct OverwriteHeaderInspection {
    datatype: Datatype,
    dataspace: Dataspace,
    layout: Range<usize>,
    filter: Option<Range<usize>>,
    fill: Option<(MessageType, Range<usize>)>,
}

impl OverwriteHeaderInspection {
    pub(super) fn parse(region: &OhRegion, widths: FormatWidths) -> Result<Self, Error> {
        let mut datatype: Option<Range<usize>> = None;
        let mut dataspace: Option<Range<usize>> = None;
        let mut layout: Option<Range<usize>> = None;
        let mut filter: Option<Range<usize>> = None;
        let mut fill: Option<(MessageType, Range<usize>)> = None;
        let mut has_link = false;
        let mut p = 0;
        while let Some((msg_type, body, body_end)) = region.next_message(p)? {
            match msg_type {
                MessageType::DATATYPE => datatype = Some(body..body_end),
                MessageType::DATASPACE => dataspace = Some(body..body_end),
                // libhdf5 reads the first Data Layout message of a header
                // (`H5O_msg_read_oh` in `H5Omessage.c`, HDF5 2.2.0).
                MessageType::DATA_LAYOUT if layout.is_none() => layout = Some(body..body_end),
                MessageType::FILTER_PIPELINE => filter = Some(body..body_end),
                MessageType::FILL_VALUE if !matches!(fill, Some((MessageType::FILL_VALUE, _))) => {
                    fill = Some((msg_type, body..body_end));
                }
                MessageType::FILL_VALUE_OLD if fill.is_none() => {
                    fill = Some((msg_type, body..body_end));
                }
                MessageType::LINK | MessageType::LINK_INFO | MessageType::SYMBOL_TABLE => {
                    has_link = true;
                }
                _ => {}
            }
            p = body_end;
        }

        if has_link {
            return Err(Error::EditUnsupported(
                "overwrite target is a group, not a dataset",
            ));
        }
        let dt_range = datatype.ok_or(Error::EditUnsupported("dataset header has no datatype"))?;
        let ds_range =
            dataspace.ok_or(Error::EditUnsupported("dataset header has no dataspace"))?;
        let layout = layout.ok_or(Error::EditUnsupported("dataset header has no data layout"))?;
        let datatype = read::Datatype::from_record(&region[dt_range])?.into_datatype();
        let dataspace = Dataspace::from_record(&region[ds_range], widths.lengths)?;
        Ok(Self {
            datatype,
            dataspace,
            layout,
            filter,
            fill,
        })
    }

    pub(super) fn dataspace(&self) -> &Dataspace {
        &self.dataspace
    }

    pub(super) fn require_compatible(&self, overwrite: &ValueOverwrite) -> Result<(), Error> {
        self.require_datatype_compatible(overwrite)?;
        if self.dataspace.space_type() != overwrite.ds.space_type()
            || self.dataspace.dimensions() != overwrite.ds.dimensions()
        {
            return Err(Error::EditUnsupported(OVERWRITE_SHAPE_MISMATCH));
        }
        Ok(())
    }

    pub(super) fn require_compatible_with_dim(
        &self,
        overwrite: &ValueOverwrite,
        current_dim: u64,
    ) -> Result<(), Error> {
        self.require_datatype_compatible(overwrite)?;
        if overwrite.ds.space_type() != DataspaceType::Simple
            || overwrite.ds.dimensions() != [current_dim]
        {
            return Err(Error::EditUnsupported(OVERWRITE_SHAPE_MISMATCH));
        }
        Ok(())
    }

    fn require_datatype_compatible(&self, overwrite: &ValueOverwrite) -> Result<(), Error> {
        if !overwrite_datatypes_match(&self.datatype, &overwrite.dt) {
            return Err(Error::EditUnsupported(
                "dataset overwrite datatype does not match the on-disk dataset (overwrite, not \
                 retype)",
            ));
        }
        Ok(())
    }

    pub(super) fn decode_layout(
        &self,
        region: &OhRegion,
        widths: FormatWidths,
    ) -> Result<(LayoutVersion, OverwriteLayout), Error> {
        let body = &region[self.layout.clone()];
        if body.len() < 2 {
            return Err(Error::EditUnsupported("malformed data-layout message"));
        }
        let version = match body[0] {
            3 => LayoutVersion::Three,
            4 => LayoutVersion::Four,
            _ => {
                return Err(Error::EditUnsupported(
                    "an unsupported data-layout version cannot be overwritten in place yet",
                ));
            }
        };
        let layout = match body[1] {
            0 => OverwriteLayout::Compact,
            1 => {
                let decoded = match DataLayout::decode_prefix(body, widths) {
                    Err(FormatError::UnexpectedEof { .. }) => {
                        return Err(Error::EditUnsupported("malformed contiguous data layout"));
                    }
                    result => result?.into_value().into_layout(),
                };
                let DataLayout::Contiguous { address, size } = decoded else {
                    return Err(FormatError::Internal(
                        "a contiguous layout has another class".into(),
                    )
                    .into());
                };
                OverwriteLayout::Contiguous { address, size }
            }
            2 => {
                let decoded = DataLayout::decode_prefix(body, widths)?
                    .into_value()
                    .into_layout();
                if !matches!(decoded, DataLayout::Chunked { .. }) {
                    return Err(Error::EditUnsupported("dataset is not chunked"));
                }
                OverwriteLayout::Chunked(decoded)
            }
            _ => {
                return Err(Error::EditUnsupported(
                    "an unsupported data-layout class cannot be overwritten in place yet",
                ));
            }
        };
        Ok((version, layout))
    }

    pub(super) fn prepare_chunked(
        &self,
        region: &OhRegion,
        layout: &DataLayout,
        overwrite_dt: &Datatype,
        widths: FormatWidths,
    ) -> Result<(ChunkedOverwrite, Option<Vec<u8>>), Error> {
        let DataLayout::Chunked { index, flags, .. } = *layout else {
            return Err(Error::EditUnsupported("dataset is not chunked"));
        };
        if !index.enumerable() {
            return Err(Error::EditUnsupported(
                "a chunked dataset with a version-2 B-tree chunk index cannot be \
                 overwritten in place yet",
            ));
        }

        let geometry = ChunkedGeometry::with_offset_width(
            widths.offsets,
            overwrite_dt,
            &self.dataspace,
            layout,
        )?;
        let padding = PaddingFill::from_optional_message(
            self.fill
                .as_ref()
                .map(|(msg_type, range)| (*msg_type, &region[range.clone()])),
        );
        let pipeline_message: Option<Vec<u8>> = self
            .filter
            .as_ref()
            .map(|range| region[range.clone()].to_vec());
        let pipeline = pipeline_message
            .as_deref()
            .map(|body| {
                FilterPipeline::decode_prefix(body, ())
                    .map(Parsed::into_value)
                    .map_err(FormatError::from)
            })
            .transpose()?;
        if pipeline
            .as_ref()
            .is_some_and(|pipeline| !super::pipeline_reencodable(pipeline))
        {
            return Err(Error::EditUnsupported(
                "a chunked dataset using a filter this engine cannot re-encode \
                 cannot be overwritten in place yet",
            ));
        }
        let overwrite = ChunkedOverwrite {
            geometry: ChunkGeometry::new(&self.dataspace, geometry),
            flags,
            pipeline,
            padding,
            dt: overwrite_dt.clone(),
        };
        Ok((overwrite, pipeline_message))
    }
}

pub(super) enum OverwriteLayout {
    Chunked(DataLayout),
    Compact,
    Contiguous {
        address: Option<RelativeAddress>,
        size: u64,
    },
}

/// Pairs checked chunk geometry with the encoding needed for an overwrite.
pub(super) struct ChunkedOverwrite {
    pub(super) geometry: ChunkGeometry,
    /// Layout flags used for partial-edge encoding and the replacement layout.
    pub(super) flags: ChunkedLayoutFlags,
    pub(super) pipeline: Option<FilterPipeline>,
    /// Fill bytes for elements beyond the current extent.
    pub(super) padding: PaddingFill,
    /// The datatype used to build the filter context.
    pub(super) dt: Datatype,
}

impl ChunkedOverwrite {
    /// Splits replacement values and encodes chunks for the current dataset extent.
    ///
    /// Partial edge chunks use the dataset's fill bytes. Layout flags determine whether those
    /// chunks
    /// are filtered.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for unreadable required fill metadata, invalid filter context, or
    /// chunk-encoding errors.
    pub(super) fn prepare_chunks(&self, raw: &[u8]) -> Result<Vec<EncodedChunk>, Error> {
        let Self {
            geometry,
            flags,
            pipeline,
            padding,
            dt,
        } = self;
        let ChunkGeometry {
            shape,
            spatial: chunk_dims,
            element_size,
            ..
        } = geometry;
        Ok(EncodedChunk::encode_dataset(
            &mut FilterScratch::new(),
            pipeline.as_ref(),
            filters::chunk_context_from_stored_datatype(
                chunk_dims,
                dt,
                NonZeroU32::new(element_size.get().narrow::<u32>()?).ok_or_else(|| {
                    FormatError::Internal("chunk geometry has zero-sized elements".into())
                })?,
            ),
            *flags,
            shape,
            padding.pattern(*element_size),
            raw,
        )?)
    }
    /// Validates chunk geometry and builds a placeholder layout for object-header sizing.
    pub(super) fn placeholder_layout(
        &self,
        widths: FormatWidths,
        has_filters: bool,
    ) -> Result<ChunkedLayout<'static>, FormatError> {
        let ChunkGeometry {
            shape,
            spatial: chunk_dims,
            element_size,
            maxshape,
        } = &self.geometry;
        let _ = NonZeroU32::new(element_size.get().narrow::<u32>()?).ok_or_else(|| {
            FormatError::Internal("chunk geometry has zero-sized elements".into())
        })?;
        LogicalChunkSize::bounded(chunk_dims, *element_size)?;
        if !shape.is_empty() && !shape.contains(&0) {
            let traversal = ChunkTraversal::new(shape, chunk_dims, *element_size)?;
            let _ = traversal.chunk_count().narrow::<usize>()?;
            let has_partial_edge = shape
                .iter()
                .zip(chunk_dims)
                .any(|(&dim, &chunk)| !dim.is_multiple_of(chunk));
            if has_partial_edge && matches!(self.padding, PaddingFill::Unknown) {
                return Err(FormatError::UnreadableFillValue);
            }
        }
        chunked_write::placeholder_chunked_layout(
            widths,
            shape,
            chunk_dims,
            *element_size,
            self.flags,
            maxshape.as_deref(),
            has_filters,
        )
    }
}

/// Owns chunk geometry parsed by [`ChunkedGeometry`] and the dataset's current shape.
///
/// The element size and spatial dimensions are nonzero.
pub(super) struct ChunkGeometry {
    shape: Vec<u64>,
    spatial: Vec<u64>,
    element_size: NonZeroUsize,
    maxshape: Option<Vec<MaxExtent>>,
}

impl ChunkGeometry {
    /// Copies parsed geometry and the dataset shape into an owned write plan.
    pub(super) fn new(dataspace: &Dataspace, geometry: ChunkedGeometry<'_>) -> Self {
        let ChunkedGeometry {
            spatial,
            element_size,
            raw_size: _,
            maxshape,
        } = geometry;
        Self {
            shape: dataspace.dimensions().to_vec(),
            spatial: spatial.to_vec(),
            element_size,
            maxshape: maxshape.map(<[MaxExtent]>::to_vec),
        }
    }

    /// Plans stored chunk placement and its layout at `address` without decoding payloads.
    ///
    /// Uses this geometry's current and maximum shapes, spatial dimensions, and stored element
    /// size with the supplied file widths and filter metadata.
    ///
    /// # Errors
    ///
    /// Returns layout-planning errors from `plan_chunked_data_verbatim`.
    pub(super) fn plan_verbatim(
        &self,
        widths: FormatWidths,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<&[u8]>,
        meta: &[ChunkMeta],
        address: RelativeAddress,
    ) -> Result<chunked_write::VerbatimLayout, FormatError> {
        self.prepare_verbatim(widths, flags, pipeline_message, meta, address)?
            .into_layout()
    }

    fn prepare_verbatim<'a>(
        &self,
        widths: FormatWidths,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<&'a [u8]>,
        meta: &[ChunkMeta],
        address: RelativeAddress,
    ) -> Result<VerbatimChunks<'a>, FormatError> {
        let Self {
            shape,
            spatial,
            element_size,
            maxshape,
        } = self;
        VerbatimChunks::new(
            widths,
            meta,
            shape,
            spatial,
            *element_size,
            flags,
            pipeline_message,
            address,
            maxshape.as_deref(),
        )
    }
}

/// Provides encoded chunk bytes from a chunked overwrite in dense row-major order.
struct PreparedChunkProvider<'a> {
    chunks: &'a [EncodedChunk],
}

impl ChunkProvider for PreparedChunkProvider<'_> {
    fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
        let chunk = self.chunks.get(index).ok_or_else(|| {
            FormatError::Internal(format!(
                "a verbatim plan asked for chunk {index} of {} prepared chunks",
                self.chunks.len()
            ))
        })?;
        out.extend_from_slice(chunk.bytes());
        Ok(())
    }
}

const OVERWRITE_SHAPE_MISMATCH: &str =
    "dataset overwrite shape does not match the on-disk dataset (overwrite, not reshape)";

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

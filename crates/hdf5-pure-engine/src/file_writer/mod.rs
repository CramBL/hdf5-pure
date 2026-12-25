//! HDF5 file creation with compact or dense group links and attributes.

use alloc::borrow::ToOwned as _;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::FileSpaceSettingsExt as _;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::__private::SuperblockStatus;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::LengthWidth;
#[cfg(test)]
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::AttributeMessage;
#[cfg(test)]
use hdf5_pure_format::__private::DENSE_ATTR_MAX_MANAGED_OBJECT;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::DenseAttrBlob;
pub(crate) use hdf5_pure_format::__private::DenseAttrCreationOrder;
use hdf5_pure_format::__private::DenseAttrFixup;
use hdf5_pure_format::__private::DenseAttrPlan;
use hdf5_pure_format::__private::DenseLinkImage;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::DenseLinkPlanError;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::LayoutVersion;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::ManagedHeapPlanError;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ModernSuperblockLayout;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeaderContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderWriter;
use hdf5_pure_format::__private::ObjectReferenceCountMessage;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::ShareableMessageType;
use hdf5_pure_format::__private::write::{self, HeaderMessage};
use hdf5_pure_io::__private::ByteWriter;
use hdf5_pure_io::__private::Emission;
use hdf5_pure_io::__private::EmissionError;
use hdf5_pure_io::__private::Reservation;
#[cfg(test)]
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::AllocationClass;

use self::preparation::{DsData, PreparedAttributes, PreparedDataset, VlPatch};
use crate::LinkPhaseChange;
use crate::attribute_policy::AttributePolicy;
use crate::attribute_policy::AttributeStorage;
use crate::attribute_request;
use crate::chunked_write::ChunkedLayout;
use crate::chunked_write::CompressedChunkSet;
use crate::creation_order::CreationOrder;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::file_allocation::FileAllocation;
use crate::file_create_properties::FileCreateProperties;
use crate::file_create_properties::FileCreatePropertiesExt as _;
use crate::file_space_info;
use crate::file_space_info::DEFAULT_THRESHOLD;
use crate::file_space_info::FileSpaceInfo;
#[cfg(test)]
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::FileSpaceStrategy;
use crate::free_space_manager::EncodedManager;
use crate::libver::{LibVer, WritableTarget};
use crate::link_phase_change::LinkPhaseChangeExt as _;
use crate::link_phase_change::LinkStorage;
use crate::object_path::ObjectTarget;
use crate::object_path::{LinkNameBuf, ObjectPathBuf};
use crate::type_builders::{
    self, AttrSpec, AttributeSpecs, ChildLink, ChildLinkCounts, ChildLinkOrder, CommittedDatatype,
    DatasetBuilder, DatasetBuilderExt as _, FinishedGroup, FinishedGroupExt as _,
    FinishedGroupParts, GroupBuilder, GroupBuilderExt as _, SharedHeapCollections,
};

mod layout;

mod preparation;
#[cfg_attr(
    not(any(feature = "std", test)),
    expect(
        dead_code,
        reason = "source-driven emission is reached by `repack_into`, `repack::fs`, and portable tests"
    )
)]
pub(crate) mod source;

/// The default width of file addresses.
pub(crate) const OFFSET_WIDTH: OffsetWidth = OffsetWidth::Eight;
/// The default width of file length fields.
pub(crate) const LENGTH_WIDTH: LengthWidth = LengthWidth::Eight;
/// [`OFFSET_WIDTH`] and `LENGTH_WIDTH` as one [`FormatWidths`].
pub(crate) const WIDTHS: FormatWidths = FormatWidths {
    offsets: OFFSET_WIDTH,
    lengths: LENGTH_WIDTH,
};
/// [`OFFSET_WIDTH`] as the `u8` width the writers take.
#[cfg(test)]
pub(crate) const OFFSET_SIZE: u8 = OFFSET_WIDTH.get();
/// `LENGTH_WIDTH` as the `u8` width the writers take.
#[cfg(test)]
pub(crate) const LENGTH_SIZE: u8 = LENGTH_WIDTH.get();

/// Constructs Link Info for untracked compact links at the file's offset width.
pub(crate) fn compact_link_info(offset_width: OffsetWidth) -> LinkInfoMessage {
    LinkInfoMessage::compact(offset_width, None, false)
}

// ---- OH builders ----

pub(crate) struct DatasetHeaderDraft<'ds, 'layout> {
    writer: ObjectHeaderWriter,
    layout: LayoutPlacement<'ds, 'layout>,
}

impl<'ds, 'layout> DatasetHeaderDraft<'ds, 'layout> {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors build_chunked_dataset_oh to prepare a single-build dataset object header"
    )]
    pub(crate) fn new(
        dt: &Datatype,
        dt_location: &DatatypeLocation,
        ds: &'ds Dataspace,
        layout: write::DataLayout<'layout>,
        pipeline_message: Option<&[u8]>,
        attrs: &[AttributeMessage],
        attr_info: Option<&AttributeInfoMessage>,
        fill_time: FillTime,
        fill: Option<&[u8]>,
        header: HeaderOptions<'_>,
    ) -> Result<Self, FormatError> {
        let defer_tail = layout.is_chunked() && ds.extensible_max_dimensions().is_some();
        let (mut writer, layout) =
            DatasetHeaderRecords::new(dt, dt_location, ds, fill_time, fill, header.widths)?
                .into_writer_with_layout_placement(
                    header.prefix,
                    layout,
                    pipeline_message,
                    defer_tail,
                )?;
        add_attributes(&mut writer, attrs, attr_info, header)?;
        Ok(Self { writer, layout })
    }

    pub(crate) fn continuation_capable_len(
        &self,
        widths: FormatWidths,
    ) -> Result<usize, FormatError> {
        match &self.layout {
            LayoutPlacement::Deferred(deferred) => {
                let messages_len = self.writer.records_len() + deferred.records_len();
                let compact_len = deferred.prefix.prefix_len_for_messages(messages_len)
                    + messages_len
                    + V2_HEADER_CHECKSUM_LEN;
                let min_len =
                    ObjectHeaderContinuedChunkZero::minimum_chunk_len(deferred.prefix, widths, 0)?;
                Ok(compact_len.max(min_len))
            }
            LayoutPlacement::Inline(_) => self.writer.continuation_capable_len(widths),
        }
    }

    pub(crate) fn tail_sector_plan(
        &self,
        widths: FormatWidths,
    ) -> Result<Option<HeaderTailSectorPlan>, FormatError> {
        let LayoutPlacement::Deferred(deferred) = &self.layout else {
            return Ok(None);
        };
        let messages_len = self.writer.records_len() + deferred.records_len();
        let compact_len = deferred.prefix.prefix_len_for_messages(messages_len)
            + messages_len
            + V2_HEADER_CHECKSUM_LEN;
        let min_len =
            ObjectHeaderContinuedChunkZero::minimum_chunk_len(deferred.prefix, widths, 0)?;
        if compact_len < min_len {
            return Ok(None);
        }
        Ok(HeaderTailSectorPlan::root(
            deferred.prefix,
            messages_len,
            deferred.tail_len,
        ))
    }

    pub(crate) fn finish_continuation_capable(
        self,
        widths: FormatWidths,
    ) -> Result<Vec<u8>, FormatError> {
        self.finish_continuation_capable_with_nil_padding(widths, 0)
    }

    pub(crate) fn finish_continuation_capable_with_nil_padding(
        self,
        widths: FormatWidths,
        nil_padding: usize,
    ) -> Result<Vec<u8>, FormatError> {
        match self.layout {
            LayoutPlacement::Deferred(deferred) => Self::finish_deferred(
                self.writer,
                deferred.layout,
                deferred.dataspace,
                deferred.nil_before_layout,
                nil_padding,
                widths,
            ),
            LayoutPlacement::Inline(_) => self.writer.serialize_continuation_capable(widths),
        }
    }

    pub(crate) fn finish_continuation_capable_with_layout(
        self,
        layout: write::DataLayout<'_>,
        widths: FormatWidths,
        length_mismatch_error: &'static str,
    ) -> Result<Vec<u8>, FormatError> {
        self.finish_continuation_capable_with_layout_and_nil_padding(
            layout,
            widths,
            0,
            length_mismatch_error,
        )
    }

    pub(crate) fn finish_continuation_capable_with_layout_and_nil_padding(
        mut self,
        layout: write::DataLayout<'_>,
        widths: FormatWidths,
        nil_padding: usize,
        length_mismatch_error: &'static str,
    ) -> Result<Vec<u8>, FormatError> {
        match self.layout {
            LayoutPlacement::Deferred(deferred) => {
                if layout.encoded_len() != deferred.layout.encoded_len() {
                    return Err(FormatError::Internal(length_mismatch_error.into()));
                }
                Self::finish_deferred(
                    self.writer,
                    layout,
                    deferred.dataspace,
                    deferred.nil_before_layout,
                    nil_padding,
                    widths,
                )
            }
            LayoutPlacement::Inline(range) => {
                if layout.encoded_len() != range.len() {
                    return Err(FormatError::Internal(length_mismatch_error.into()));
                }
                let slot = self
                    .writer
                    .records_mut()
                    .get_mut(range)
                    .ok_or_else(|| FormatError::Internal(length_mismatch_error.into()))?;
                let written = layout.encode_into(slot)?;
                if written != slot.len() {
                    return Err(FormatError::Internal(length_mismatch_error.into()));
                }
                self.writer.serialize_continuation_capable(widths)
            }
        }
    }

    fn finish_deferred(
        mut writer: ObjectHeaderWriter,
        layout: write::DataLayout<'_>,
        dataspace: write::Dataspace<'_>,
        nil_before_layout: bool,
        nil_padding: usize,
        widths: FormatWidths,
    ) -> Result<Vec<u8>, FormatError> {
        if nil_before_layout {
            writer.append_nil_record(nil_padding)?;
            writer.append_message(layout, MessageFlags::NONE, 0)?;
        } else {
            writer.append_message(layout, MessageFlags::NONE, 0)?;
            writer.append_nil_record(nil_padding)?;
        }
        writer.append_message(dataspace, MessageFlags::NONE, 0)?;
        writer.serialize_continuation_capable(widths)
    }
}

enum LayoutPlacement<'ds, 'layout> {
    Inline(Range<usize>),
    Deferred(DeferredExtensibleTail<'ds, 'layout>),
}

struct DeferredExtensibleTail<'ds, 'layout> {
    prefix: ObjectHeaderPrefix,
    layout: write::DataLayout<'layout>,
    dataspace: write::Dataspace<'ds>,
    tail_len: usize,
    nil_before_layout: bool,
}

impl DeferredExtensibleTail<'_, '_> {
    fn records_len(&self) -> usize {
        let prefix_len = self.prefix.layout.prefix_len();
        prefix_len + self.layout.encoded_len() + prefix_len + self.dataspace.encoded_size()
    }
}

const V2_HEADER_CHECKSUM_LEN: usize = size_of::<u32>();

pub(crate) fn contiguous_data_layout(
    libver: LibVer,
    data_addr: RelativeAddress,
    data_size: u64,
    widths: FormatWidths,
) -> Result<write::DataLayout<'static>, FormatError> {
    let address = (data_addr != UNDEF_ADDRESS && !data_addr.is_undefined(widths.offsets))
        .then_some(data_addr);
    write::DataLayout::contiguous(
        contiguous_layout_version(libver),
        address,
        data_size,
        widths,
    )
}

/// Builds a chunked dataset's object header with `layout` and an optional filter pipeline.
///
/// # Errors
///
/// Returns [`FormatError::OpaqueTagTooLong`] if an inline datatype contains an opaque tag longer
/// than 247 bytes, or [`FormatError::InvalidOpaqueTagByte`] if such a tag contains a NUL byte.
/// Propagates attribute and object-header serialization errors.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors DatasetHeaderDraft::new with optional NIL padding before trailing DATASPACE"
)]
pub(crate) fn build_chunked_dataset_oh(
    dt: &Datatype,
    dt_location: &DatatypeLocation,
    ds: &Dataspace,
    layout: write::DataLayout<'_>,
    pipeline_message: Option<&[u8]>,
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    fill_time: FillTime,
    fill: Option<&[u8]>,
    header: HeaderOptions<'_>,
    nil_padding: usize,
) -> Result<Vec<u8>, FormatError> {
    DatasetHeaderDraft::new(
        dt,
        dt_location,
        ds,
        layout,
        pipeline_message,
        attrs,
        attr_info,
        fill_time,
        fill,
        header,
    )?
    .finish_continuation_capable_with_nil_padding(header.widths, nil_padding)
}

/// Returns the superblock version and zero consistency flags for `libver`.
///
/// Version 3 arrived with HDF5 1.10. Its only difference from version 2 is the
/// meaning of the file-consistency-flags byte, which 1.10 uses to mark a file
/// held by a SWMR writer. The two encodings are otherwise identical, so the 1.8
/// format writes the same fields under the version number a 1.8 library
/// understands. That byte is why a SWMR writer needs the newer superblock, and
/// why `File::open_swmr_writer` requires one.
fn superblock_status(libver: LibVer) -> SuperblockStatus {
    if libver >= LibVer::V110 {
        SuperblockStatus::Three(0)
    } else {
        SuperblockStatus::Two(0)
    }
}

/// Writes `superblock` to `writer` using a stack buffer.
///
/// # Errors
///
/// Returns [`EmissionError::Writer`] if `writer` fails to write the bytes.
fn put_superblock<W: ByteWriter>(
    writer: &mut W,
    superblock: &write::Superblock,
) -> Result<(), EmissionError<W::Error>> {
    let mut bytes = [0; write::Superblock::MAX_ENCODED_SIZE];
    let len = superblock.write_into(&mut bytes)?;
    writer.put(&bytes[..len]).map_err(EmissionError::Writer)
}

fn put_at<W: ByteWriter>(
    writer: &mut W,
    base: BaseAddress,
    address: RelativeAddress,
    bytes: &[u8],
) -> Result<(), EmissionError<W::Error>> {
    let physical = base.resolve(address)?;
    while let Some(length) = writer.remaining_to(physical)?.nonzero() {
        writer
            .put_zeros(length.length().min(ByteLength::new(65_536)).to_usize()?)
            .map_err(EmissionError::Writer)?;
    }
    writer.put(bytes).map_err(EmissionError::Writer)
}

fn put_optional_at<W: ByteWriter>(
    writer: &mut W,
    base: BaseAddress,
    address: Option<RelativeAddress>,
    bytes: Option<&[u8]>,
) -> Result<(), EmissionError<W::Error>> {
    match (address, bytes) {
        (Some(address), Some(bytes)) => put_at(writer, base, address, bytes),
        (None, None) => Ok(()),
        _ => Err(FormatError::Internal(
            "optional metadata placement disagrees with its bytes".into(),
        )
        .into()),
    }
}

/// The data-layout message version the selected on-disk format emits for a
/// *contiguous* dataset.
///
/// Version 4 arrived with HDF5 1.10, alongside the chunk indices that are its
/// only substantive addition. For a contiguous dataset the version 3 and version
/// 4 bodies are byte-identical (address then size), so the 1.8 format writes the
/// same bytes under the version number a 1.8 library understands.
pub(crate) fn contiguous_layout_version(libver: LibVer) -> LayoutVersion {
    if libver >= LibVer::V110 {
        LayoutVersion::Four
    } else {
        LayoutVersion::Three
    }
}

/// Builds a contiguous dataset's object header, whose data layout message stores
/// `data_addr` and the `data_size` bytes there.
///
/// # Errors
///
/// Returns the same serialization errors as [`build_chunked_dataset_oh`].
pub(crate) fn build_dataset_oh(
    dt: &Datatype,
    dt_location: &DatatypeLocation,
    ds: &Dataspace,
    data_addr: RelativeAddress,
    data_size: u64,
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    fill_time: FillTime,
    fill: Option<&[u8]>,
    libver: LibVer,
    header: HeaderOptions<'_>,
) -> Result<Vec<u8>, FormatError> {
    let records = DatasetHeaderRecords::new(dt, dt_location, ds, fill_time, fill, header.widths)?;
    let address = (data_addr != UNDEF_ADDRESS && !data_addr.is_undefined(header.widths.offsets))
        .then_some(data_addr);
    let layout = write::DataLayout::contiguous(
        contiguous_layout_version(libver),
        address,
        data_size,
        header.widths,
    )?;
    let mut w = records.into_writer(header.prefix, layout, None)?;
    add_attributes(&mut w, attrs, attr_info, header)?;
    w.serialize_continuation_capable(header.widths)
}

/// Prepared bodies for a dataset's datatype, dataspace, and fill value records.
struct DatasetHeaderRecords<'a, 'ds> {
    datatype: DatasetDatatype<'a>,
    dataspace: write::Dataspace<'ds>,
    fill_value: write::FillValue<'a>,
}

/// A dataset's inline type or its prepared reference to a committed datatype.
enum DatasetDatatype<'a> {
    Committed(write::SharedReference),
    Inline(write::Datatype<'a>),
}

impl<'a, 'ds> DatasetHeaderRecords<'a, 'ds> {
    /// Prepares the datatype, dataspace, and fill value bodies.
    ///
    /// Uses the offset width for the datatype or its committed reference and the length width
    /// for the dataspace.
    ///
    /// # Errors
    ///
    /// Propagates errors preparing the datatype, dataspace, or fill value.
    fn new(
        dt: &'a Datatype,
        location: &DatatypeLocation,
        ds: &'ds Dataspace,
        fill_time: FillTime,
        fill: Option<&'a [u8]>,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        let datatype = match location {
            DatatypeLocation::Committed(address) => DatasetDatatype::Committed(
                write::SharedReference::object_header(widths.offsets, *address)?,
            ),
            DatatypeLocation::Inline => {
                DatasetDatatype::Inline(write::Datatype::new(dt, widths.offsets)?)
            }
        };
        Ok(Self {
            datatype,
            dataspace: write::Dataspace::new(ds, widths.lengths)?,
            fill_value: write::FillValue::new(fill_time, fill)?,
        })
    }

    /// Starts the header with the datatype, dataspace, fill value, and layout, followed by
    /// the filter pipeline when present.
    ///
    /// Writes a committed datatype reference with [`MessageFlags::SHARED`].
    ///
    /// # Errors
    ///
    /// Propagates header message preparation errors and errors from
    /// [`ObjectHeaderWriter::with_records`].
    fn into_writer(
        self,
        prefix: ObjectHeaderPrefix,
        layout: write::DataLayout<'_>,
        pipeline: Option<&[u8]>,
    ) -> Result<ObjectHeaderWriter, FormatError> {
        Ok(self
            .into_writer_with_layout_placement(prefix, layout, pipeline, false)?
            .0)
    }

    fn into_writer_with_layout_placement<'layout>(
        self,
        prefix: ObjectHeaderPrefix,
        layout: write::DataLayout<'layout>,
        pipeline: Option<&[u8]>,
        defer_tail: bool,
    ) -> Result<(ObjectHeaderWriter, LayoutPlacement<'ds, 'layout>), FormatError> {
        let Self {
            datatype,
            dataspace,
            fill_value,
        } = self;
        let record_layout = prefix.layout;
        let committed;
        let inline;
        let (datatype, datatype_len) = match &datatype {
            DatasetDatatype::Committed(reference) => {
                committed = HeaderMessage::shared(
                    record_layout,
                    MessageFlags::CONSTANT,
                    0,
                    ShareableMessageType::Datatype,
                    *reference,
                )?;
                (committed.as_record(), committed.encoded_len())
            }
            DatasetDatatype::Inline(datatype) => {
                inline = HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, datatype)?;
                (inline.as_record(), inline.encoded_len())
            }
        };
        let fill = HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, fill_value)?;
        let pipeline = pipeline
            .map(|body| {
                HeaderMessage::raw(
                    record_layout,
                    MessageFlags::NONE,
                    0,
                    MessageType::FILTER_PIPELINE,
                    body,
                )
            })
            .transpose()?;
        if defer_tail {
            let dim_start = dataspace.dimension_fields_start().ok_or_else(|| {
                FormatError::Internal(
                    "an extensible chunked dataspace has no dimension fields".into(),
                )
            })?;
            let prefix_len = record_layout.prefix_len();
            let layout_record_len = prefix_len + layout.encoded_len();
            let ds_body_len = dataspace.encoded_size();
            let ds_record_len = prefix_len + ds_body_len;
            let combined_tail_len = layout_record_len + ds_record_len + V2_HEADER_CHECKSUM_LEN;
            let (tail_len, nil_before_layout) = if combined_tail_len as u64 <= PHYSICAL_SECTOR_SIZE
            {
                (combined_tail_len, true)
            } else {
                ((ds_body_len - dim_start) + V2_HEADER_CHECKSUM_LEN, false)
            };
            let extra_capacity = layout_record_len + ds_record_len;
            let writer = ObjectHeaderWriter::with_records_and_extra_capacity(
                prefix,
                &[
                    Some(datatype),
                    Some(fill.as_record()),
                    pipeline.as_ref().map(HeaderMessage::as_record),
                ],
                extra_capacity,
            )?;
            let deferred = DeferredExtensibleTail {
                prefix,
                layout,
                dataspace,
                tail_len,
                nil_before_layout,
            };
            Ok((writer, LayoutPlacement::Deferred(deferred)))
        } else {
            let layout_body_len = layout.encoded_len();
            let layout = HeaderMessage::new(record_layout, MessageFlags::NONE, 0, layout)?;
            let dataspace = HeaderMessage::new(record_layout, MessageFlags::NONE, 0, dataspace)?;
            let layout_body_start = datatype_len
                + dataspace.encoded_len()
                + fill.encoded_len()
                + record_layout.prefix_len();
            let writer = ObjectHeaderWriter::with_records(
                prefix,
                &[
                    Some(datatype),
                    Some(dataspace.as_record()),
                    Some(fill.as_record()),
                    Some(layout.as_record()),
                    pipeline.as_ref().map(HeaderMessage::as_record),
                ],
            )?;
            Ok((
                writer,
                LayoutPlacement::Inline(layout_body_start..layout_body_start + layout_body_len),
            ))
        }
    }
}

/// Builds an object header for a committed datatype.
///
/// Writes constant datatype metadata with sharing forbidden. Writes an Object Reference Count
/// message when `references` exceeds one. The count includes hard links and shared datatype
/// references.
///
/// # Errors
///
/// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if the datatype message exceeds the
/// object-header message size limit, or [`FormatError::AllocationFailed`] if reserving output
/// space fails.
pub(crate) fn build_committed_datatype_oh(
    widths: FormatWidths,
    datatype: write::Datatype<'_>,
    references: u32,
) -> Result<Vec<u8>, FormatError> {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let datatype = HeaderMessage::new(
        prefix.layout,
        MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING,
        0,
        datatype,
    )?;
    let count = (references > 1)
        .then(|| {
            HeaderMessage::new(
                prefix.layout,
                MessageFlags::FORBID_SHARING,
                0,
                ObjectReferenceCountMessage::new(references),
            )
        })
        .transpose()?;
    ObjectHeaderWriter::with_records(
        prefix,
        &[
            Some(datatype.as_record()),
            count.as_ref().map(HeaderMessage::as_record),
        ],
    )?
    .serialize_continuation_capable(widths)
}

/// Builds a version 2 group header with compact or dense link storage.
///
/// Writes the supplied Link Info message or constructs compact defaults when `link_info` is
/// [`None`]. Writes the inline links when the Link Info heap address is undefined.
/// Writes `attr_info` in place of compact attributes when supplied. Writes the thresholds
/// and estimates from `group_info`.
///
/// # Errors
///
/// Returns [`FormatError::AttributeFieldTooLong`] if a compact attribute field exceeds its
/// encoding, [`FormatError::ObjectHeaderMessageTooLarge`] if a message exceeds the
/// object-header message size limit, or [`FormatError::Internal`] if the Link Info offset
/// width differs from the file's. Propagates inline link encoding errors from
/// [`LinkMessage::encoding`] and header errors from [`ObjectHeaderWriter::for_group`] and
/// [`ObjectHeaderWriter::serialize_continuation_capable`].
pub(crate) fn build_group_oh(
    widths: FormatWidths,
    links: &[LinkMessage],
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    link_info: Option<&LinkInfoMessage>,
    group_info: GroupInfo,
) -> Result<Vec<u8>, FormatError> {
    group_header(
        links.iter().map(|link| link.encoding(widths.offsets)),
        attrs,
        attr_info,
        link_info.unwrap_or(&compact_link_info(widths.offsets)),
        group_info,
        HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths),
    )
}

fn group_header<'a>(
    links: impl ExactSizeIterator<Item = Result<write::Link<'a>, FormatError>>,
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    link_info: &LinkInfoMessage,
    group_info: GroupInfo,
    header: HeaderOptions<'_>,
) -> Result<Vec<u8>, FormatError> {
    if link_info.offset_width() != header.widths.offsets {
        return Err(FormatError::Internal(
            "the Link Info encoding uses a different offset width from its file".into(),
        ));
    }
    // libhdf5 requires Group Info when inserting a link into a group with Link Info
    // (`H5G_obj_insert` in `H5Gobj.c`, HDF5 2.2.0).
    let count = if link_info.fractal_heap_address().is_none() {
        links.len()
    } else {
        0
    };
    let mut w =
        ObjectHeaderWriter::for_group(header.prefix, link_info, &group_info, links.take(count))?;
    add_attributes(&mut w, attrs, attr_info, header)?;
    w.serialize_continuation_capable(header.widths)
}

/// Serializes dense links at the reserved address and checks the reserved length.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if the links require compact storage or the serialized
/// length differs from the reservation. Propagates errors from [`dense_links_plan`] and
/// [`DenseLinkPlan::serialize`].
fn dense_links_image(
    widths: FormatWidths,
    links: &[LinkMessage],
    (address, reserved): (RelativeAddress, ByteLength),
    phase_change: GroupPhaseChange,
    creation_order: CreationOrder,
) -> Result<DenseLinkImage, FormatError> {
    let plan = dense_links_plan(widths, links, phase_change, creation_order)?
        .ok_or_else(|| FormatError::Internal("a reserved dense group has compact links".into()))?;
    let image = plan.serialize(address).map_err(dense_link_error)?;
    if ByteLength::new(image.bytes.len().to_u64()) != reserved {
        return Err(FormatError::Internal(
            "dense group link emission differs from its reserved length".into(),
        ));
    }
    Ok(image)
}

/// Plans a group's dense link storage from its phase-change thresholds and creation-order policy.
///
/// Returns [`None`] for compact storage. Plans a managed fractal heap, a name index, and a
/// creation-order index when `creation_order` is [`CreationOrder::Indexed`].
///
/// # Errors
///
/// Returns [`FormatError::DenseLinkObjectTooLarge`] if an encoded link exceeds the
/// managed-object size limit, [`FormatError::DenseLinkStorageTooLarge`] if the heap or
/// indexes exceed their supported size, or [`FormatError::DuplicateLinkName`] if link names
/// repeat. Propagates errors from link parsing and heap planning.
fn dense_links_plan(
    widths: FormatWidths,
    links: &[LinkMessage],
    phase_change: GroupPhaseChange,
    creation_order: CreationOrder,
) -> Result<Option<DenseLinkPlan>, FormatError> {
    if LinkPhaseChange::from_group_phase_change(phase_change).select_initial(links.len())
        == LinkStorage::Compact
    {
        return Ok(None);
    }
    let links = links
        .iter()
        .map(|link| OwnedLink::from_text(link, widths.offsets))
        .collect::<Result<Vec<_>, _>>()?;
    let storage = GroupLinkStorage::new(
        &creation_order.compact_link_info(widths.offsets, links.len()),
        links,
    )
    .map_err(link_storage_error)?;
    DenseLinkPlan::new(storage, widths.lengths)
        .map(Some)
        .map_err(dense_link_error)
}

fn dense_link_error(error: DenseLinkPlanError) -> FormatError {
    match error {
        DenseLinkPlanError::Format(error) => error,
        DenseLinkPlanError::Link(error) => link_storage_error(error),
        DenseLinkPlanError::Heap(ManagedHeapPlanError::ObjectSize { size, maximum }) => {
            FormatError::DenseLinkObjectTooLarge {
                size,
                limit: maximum,
            }
        }
        DenseLinkPlanError::Heap(ManagedHeapPlanError::Host { bytes }) => {
            FormatError::ValueTooLargeForPlatform {
                value: bytes,
                target: "usize",
            }
        }
        DenseLinkPlanError::Heap(ManagedHeapPlanError::HeapSpace)
        | DenseLinkPlanError::IndexGeometry
        | DenseLinkPlanError::LengthOverflow => FormatError::DenseLinkStorageTooLarge,
        DenseLinkPlanError::Heap(ManagedHeapPlanError::Geometry) => {
            FormatError::Internal("the group link heap geometry is invalid".into())
        }
    }
}

fn link_storage_error(error: LinkStorageError) -> FormatError {
    match error {
        LinkStorageError::Format(error) => error,
        LinkStorageError::DuplicateName(name) => {
            FormatError::DuplicateLinkName(String::from_utf8_lossy(&name).into_owned())
        }
        LinkStorageError::InvalidName(name) => {
            FormatError::InvalidLinkName(String::from_utf8_lossy(&name).into_owned())
        }
        error => {
            FormatError::Internal(format!("generated group link metadata is invalid: {error}"))
        }
    }
}

/// Appends Attribute Info and compact Attribute records to an object header.
///
/// For dense storage, writes only the supplied `attr_info`. For compact storage, prepares each
/// body at the file widths and uses the creation indexes from `header`. Writes Attribute Info
/// for tracked empty sets.
///
/// # Errors
///
/// Returns the errors of [`write::AttributeBody::new`] or [`ObjectHeaderWriter::append_message`].
fn add_attributes(
    w: &mut ObjectHeaderWriter,
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    header: HeaderOptions<'_>,
) -> Result<(), FormatError> {
    if let Some(message) = attr_info {
        return w.append_message(message, MessageFlags::NONE, 0);
    }
    if !attrs.is_empty() || matches!(header.creation, DenseAttrCreationOrder::Tracked { .. }) {
        w.append_message(
            compact_attribute_info(header.creation, header.widths.offsets),
            MessageFlags::NONE,
            0,
        )?;
    }
    for (index, attr) in attrs.iter().enumerate() {
        w.append_message(
            write::AttributeBody::new(attr, header.widths)?,
            MessageFlags::NONE,
            header.creation.index_at(index).unwrap_or_default(),
        )?;
    }
    Ok(())
}

/// Prefix properties and attribute creation metadata for header measurement and emission.
#[derive(Clone, Copy)]
pub(crate) struct HeaderOptions<'a> {
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    /// Creation indexes in the serialized attribute order, with their counter and indexing policy.
    creation: &'a DenseAttrCreationOrder,
}

impl HeaderOptions<'_> {
    /// An untracked header with no optional prefix fields.
    pub(crate) const UNTRACKED_WITHOUT_OPTIONAL_FIELDS: Self = Self {
        prefix: ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths: WIDTHS,
        creation: &DenseAttrCreationOrder::Untracked,
    };
    /// Selects the file widths for header messages and references.
    pub(crate) const fn with_widths(mut self, widths: FormatWidths) -> Self {
        self.widths = widths;
        self
    }

    /// Selects the object-header prefix properties.
    #[cfg(test)]
    pub(crate) const fn with_prefix(mut self, prefix: ObjectHeaderPrefix) -> Self {
        self.prefix = prefix;
        self
    }
}

/// Returns the link name `name` spells.
///
/// A builder takes a name and returns a builder, so the write is where a name that is not a
/// component of an object path is rejected.
///
/// # Errors
///
/// Returns [`FormatError::InvalidLinkName`] if `name` is the empty name, `.`, or a name
/// holding `/`.
fn link_name(name: String) -> Result<LinkNameBuf, FormatError> {
    match LinkNameBuf::new(&name) {
        Some(link_name) => Ok(link_name),
        None => Err(FormatError::InvalidLinkName(name)),
    }
}

/// Returns a hard Link message that binds `name` to the object header at `addr`, with no creation
/// index.
#[cfg(test)]
pub(crate) fn make_link(name: &str, addr: RelativeAddress) -> LinkMessage {
    make_hard_link(name, addr, None)
}

fn make_hard_link(name: &str, addr: RelativeAddress, creation_order: Option<u64>) -> LinkMessage {
    LinkMessage {
        name: name.to_owned(),
        link_target: LinkTarget::Hard {
            object_header_address: addr,
        },
        creation_order,
        charset: CharacterSet::Ascii,
    }
}

/// Resolves prepared dense storage from the attributes' completed references and payloads.
///
/// The caller passes the same attribute set in its prepared order, after placing global-heap
/// collections, resolving committed datatypes, and completing deferred payloads. Only declared
/// updates are copied into the encoded messages. Heap and index geometry are preserved.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if a prepared attribute is absent, a committed datatype is
/// inline, or a payload changes length. Propagates address and reference-read errors from
/// [`write::DenseAttrs::finalize`].
pub(crate) fn finalize_dense_attrs(
    prepared: write::DenseAttrs,
    attrs: &[AttributeMessage],
) -> Result<DenseAttrPlan, FormatError> {
    let attribute = |index: usize| {
        attrs.get(index).ok_or_else(|| {
            FormatError::Internal("a prepared dense attribute is absent during finalization".into())
        })
    };
    prepared.finalize(
        |index| match attribute(index)?.datatype_location {
            DatatypeLocation::Committed(address) => Ok(address),
            DatatypeLocation::Inline => Err(FormatError::Internal(
                "a prepared committed attribute has an inline datatype".into(),
            )),
        },
        |index| Ok(attribute(index)?.raw_data.as_slice()),
    )
}

/// Returns `true` if `attrs` require dense storage.
///
/// Selects dense storage when the attribute count exceeds
/// [`DEFAULT_MAX_COMPACT`](crate::attribute_policy::DEFAULT_MAX_COMPACT) or a compact message
/// exceeds [`OBJECT_HEADER_MESSAGE_MAX`] bytes. Measures compact messages through
/// [`write::AttributeBody::new`], including the character-set byte for non-ASCII names.
///
/// # Errors
///
/// Returns [`FormatError::AttributeFieldTooLong`] if an attribute's name, datatype, or dataspace
/// is longer than its 2-byte size field can hold.
pub(crate) fn needs_dense_attrs(attrs: &[AttributeMessage]) -> Result<bool, FormatError> {
    needs_dense_attrs_with_widths(WIDTHS, attrs)
}

/// Selects compact or dense attribute storage after measuring at `widths`.
///
/// # Errors
///
/// Returns the errors of [`write::AttributeBody::new`].
pub(crate) fn needs_dense_attrs_with_widths(
    widths: FormatWidths,
    attrs: &[AttributeMessage],
) -> Result<bool, FormatError> {
    select_attribute_storage(
        widths,
        attrs,
        AttributePolicy::DEFAULT,
        AttributeStorage::Compact,
        0,
    )
    .map(|storage| storage == AttributeStorage::Dense)
}

/// Selects storage from count history and compact message sizes.
///
/// Measures individual bodies when the policy permits compact storage. Any body larger than
/// [`OBJECT_HEADER_MESSAGE_MAX`] requires dense storage.
///
/// # Errors
///
/// Propagates attribute encoding errors when measuring a compact candidate.
fn select_attribute_storage(
    widths: FormatWidths,
    attrs: &[AttributeMessage],
    policy: AttributePolicy,
    current: AttributeStorage,
    previous_count: usize,
) -> Result<AttributeStorage, FormatError> {
    if policy.select(current, previous_count, attrs.len(), true) == AttributeStorage::Dense {
        return Ok(AttributeStorage::Dense);
    }
    for attr in attrs {
        if write::AttributeBody::new(attr, widths)?.encoded_size() > OBJECT_HEADER_MESSAGE_MAX {
            return Ok(AttributeStorage::Dense);
        }
    }
    Ok(AttributeStorage::Compact)
}

/// The provisional heap address used to size object headers.
///
/// The writer sizes headers with [`write::DenseAttrs::attribute_info_for_heap`] before reserving
/// their space. The message length is independent of the chosen heap address.
const DUMMY_DENSE_BASE: RelativeAddress = RelativeAddress::ZERO;

/// Constructs compact Attribute Info with the supplied creation-order metadata.
///
/// Uses undefined heap and index addresses. Retains the creation counter and indexing policy
/// for tracked attributes. Version 0 fields are defined in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
fn compact_attribute_info(
    creation: &DenseAttrCreationOrder,
    offset_width: OffsetWidth,
) -> AttributeInfoMessage {
    let (maximum, indexed) = match creation {
        DenseAttrCreationOrder::Tracked { max, indexed, .. } => (Some(*max), *indexed),
        DenseAttrCreationOrder::Untracked => (None, false),
    };
    AttributeInfoMessage::compact(offset_width, maximum, indexed)
}

/// The undefined address at the default [`OFFSET_WIDTH`].
///
/// The writer stores it in a data layout message for a dataset with no storage
/// allocated, and in an object reference whose path it places nowhere. The
/// undefined address is defined in "Appendix A: Definitions" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#sec_fmt4_appendixa
pub(crate) const UNDEF_ADDRESS: RelativeAddress = RelativeAddress::undefined(OffsetWidth::Eight);

// ---- FileWriter ----

/// An in-memory builder for an HDF5 file.
///
/// Stores links compactly in each group's object header up to that group's phase-change maximum
/// (eight by default), and writes a fractal heap and version 2 B-tree indexes above it. Limits
/// encoded dense link messages to 4096 bytes, and applies each group's [`CreationOrder`] policy
/// (untracked by default).
pub(crate) struct FileWriter {
    widths: FormatWidths,
    root_datasets: Vec<DatasetBuilder>,
    root_attrs: AttributeSpecs,
    root_committed: Vec<CommittedDatatype>,
    root_link_phase_change: LinkPhaseChange,
    root_link_creation_order: CreationOrder,
    root_link_order: ChildLinkOrder,
    groups: Vec<FinishedGroup>,
    userblock_size: UserblockSize,
    /// Bytes written at the start of the prefix, from
    /// [`with_userblock_content`](FileWriter::with_userblock_content). The writer fills the
    /// remaining prefix with zeros.
    userblock_content: Vec<u8>,
    /// Requested library-version bounds (low, high), validated in `finish`.
    /// `None` means no constraint (any output the writer produces is accepted).
    libver_bounds: Option<(LibVer, LibVer)>,
    file_space_settings: Option<FileSpaceSettings>,
}

impl Default for FileWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl FileWriter {
    /// Creates an empty file writer with eight-byte widths and default settings.
    pub(crate) fn new() -> Self {
        Self {
            widths: WIDTHS,
            root_datasets: Vec::new(),
            root_attrs: AttributeSpecs::default(),
            root_committed: Vec::new(),
            root_link_phase_change: LinkPhaseChange::default(),
            root_link_creation_order: CreationOrder::Untracked,
            root_link_order: ChildLinkOrder::default(),
            groups: Vec::new(),
            userblock_size: UserblockSize::NONE,
            userblock_content: Vec::new(),
            libver_bounds: None,
            file_space_settings: None,
        }
    }

    /// Sets bounds on the superblock and layout profile and emitted content.
    ///
    /// See [`FileBuilder::with_libver_bounds`](crate::FileBuilder::with_libver_bounds) for
    /// supported profiles and content requirements. The writer checks these bounds before output.
    pub(crate) fn with_libver_bounds(&mut self, low: LibVer, high: LibVer) -> &mut Self {
        self.libver_bounds = Some((low, high));
        self
    }

    /// Replaces all creation properties, including widths and defaults for unset settings.
    ///
    /// See [`FileBuilder::with_create_properties`](crate::FileBuilder::with_create_properties).
    pub(crate) fn apply_create_properties(&mut self, properties: &FileCreateProperties) {
        self.widths = properties.widths();
        self.userblock_size = properties.userblock();
        self.libver_bounds = properties.libver_bounds();
        self.file_space_settings = properties.file_space_settings();
        self.root_link_phase_change = properties.root_group_link_phase_change();
        self.root_link_creation_order = properties.root_group_link_creation_order();
    }

    /// Sets the address width independently of length fields.
    pub(crate) fn with_offset_width(&mut self, width: OffsetWidth) -> &mut Self {
        self.widths.offsets = width;
        self
    }

    /// Sets the length width independently of address fields.
    pub(crate) fn with_length_width(&mut self, width: LengthWidth) -> &mut Self {
        self.widths.lengths = width;
        self
    }

    /// Parses bounds into a profile and explicit feature ceiling before layout planning.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverBoundsUnsatisfiable`] if the bounds are inverted or their
    /// upper bound is [`LibVer::Earliest`].
    fn resolve_libver(&self) -> Result<WritableTarget, FormatError> {
        WritableTarget::parse(self.libver_bounds)
    }

    /// Sets the size of the reserved prefix before the HDF5 signature.
    ///
    /// The writer fills the prefix with zeros unless content is supplied through
    /// [`with_userblock_content`](Self::with_userblock_content).
    pub(crate) fn with_userblock(&mut self, size: UserblockSize) -> &mut Self {
        self.userblock_size = size;
        self
    }

    /// Sets the bytes at the start of the reserved userblock.
    ///
    /// The writer fills the remaining prefix with zeros. [`finish`](Self::finish) returns
    /// [`FormatError::UserblockContentTooLarge`] if the content exceeds the configured size.
    pub(crate) fn with_userblock_content(&mut self, content: &[u8]) -> &mut Self {
        self.userblock_content = content.to_vec();
        self
    }

    /// Emit the userblock region: the caller's content, then zeros out to `ub`.
    /// Callers have already checked that the content fits.
    fn put_userblock<W: ByteWriter>(
        writer: &mut W,
        ub: usize,
        content: &[u8],
    ) -> Result<(), EmissionError<W::Error>> {
        if ub == 0 {
            return Ok(());
        }
        writer.put(content).map_err(EmissionError::Writer)?;
        writer
            .put_zeros(ub - content.len())
            .map_err(EmissionError::Writer)
    }

    /// Sets the complete file-space configuration for the emitted File Space Info message.
    pub(crate) fn with_file_space_settings(
        &mut self,
        settings: impl Into<FileSpaceSettings>,
    ) -> &mut Self {
        self.file_space_settings = Some(settings.into());
        self
    }

    /// Returns a builder for a root-level group named `name`.
    pub(crate) fn create_group(&mut self, name: &str) -> GroupBuilder {
        GroupBuilder::new(name)
    }

    /// Configures and attaches a group in the root group after the callback succeeds.
    ///
    /// See [`FileBuilder::create_group_with`](crate::FileBuilder::create_group_with) for the
    /// callback and attachment behavior.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if `name` is empty, is `.`, or contains `/`,
    /// before calling `configure`. Returns the callback's error if `configure` fails.
    pub(crate) fn create_group_with(
        &mut self,
        name: &str,
        configure: impl FnOnce(&mut GroupBuilder) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        let group = GroupBuilder::build_with(name, configure)?;
        self.root_link_order.record_group(self.groups.len());
        self.groups.push(group);
        Ok(())
    }

    /// Attaches a finished group to the root group.
    pub(crate) fn add_group(&mut self, group: FinishedGroup) {
        self.root_link_order.record_group(self.groups.len());
        self.groups.push(group);
    }

    /// Stages a dataset in the root group under `name` and returns its builder.
    pub(crate) fn create_dataset(&mut self, name: &str) -> &mut DatasetBuilder {
        self.root_link_order.record_dataset(ChildLinkCounts {
            datasets: self.root_datasets.len(),
            committed: self.root_committed.len(),
            groups: self.groups.len(),
        });
        self.root_datasets.push(DatasetBuilder::new(name));
        self.root_datasets.last_mut().unwrap()
    }

    /// Commit `datatype` in the root group under `name`.
    ///
    /// See [`FileBuilder::commit_datatype`](crate::FileBuilder::commit_datatype).
    pub(crate) fn commit_datatype(&mut self, name: &str, datatype: Datatype) {
        self.root_link_order.record_committed(ChildLinkCounts {
            datasets: self.root_datasets.len(),
            committed: self.root_committed.len(),
            groups: self.groups.len(),
        });
        self.root_committed.push(CommittedDatatype {
            name: name.to_owned(),
            datatype,
        });
    }

    /// Stages a root-group attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`.
    /// See [`Self::set_root_attr`] for replacement and ordering.
    pub(crate) fn set_root_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) {
        self.root_attrs.insert(
            name.to_owned(),
            type_builders::committed_attr_spec(value, path),
        );
    }

    /// Stages an attribute for the root group.
    ///
    /// The writer replaces a staged attribute with the same name and preserves its first insertion
    /// position. The replacement includes its value and datatype information.
    pub(crate) fn set_root_attr(&mut self, name: &str, value: AttrValue) {
        self.root_attrs
            .insert(name.to_owned(), AttrSpec::Value(value));
    }

    /// Attaches an already-encoded attribute message to the root group, written as given except
    /// for its datatype location.
    ///
    /// See [`Self::set_root_attr`] for replacement and ordering.
    ///
    /// When `committed_datatype_target` is set, the writer resolves the committed datatype target
    /// to its destination address. See [`AttrSpec::Verbatim`] for what this preserves that
    /// `set_root_attr` cannot, and for the datatypes it must not be used with.
    pub(crate) fn set_root_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) {
        self.root_attrs.insert(
            message.name.clone(),
            AttrSpec::Verbatim {
                message,
                committed_datatype_target,
            },
        );
    }

    /// Attaches a variable-length string attribute to the root group with the datatype and
    /// dataspace of `message`, staging `strings` into a heap of this file's own.
    ///
    /// See [`Self::set_root_attr`] for replacement and ordering.
    ///
    /// When `committed_datatype_target` is set, the writer resolves the committed datatype target
    /// to its destination address. See [`AttrSpec::VerbatimVarLen`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds
    /// [`u32::MAX`] bytes.
    pub(crate) fn set_root_attr_var_len_verbatim(
        &mut self,
        mut message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError> {
        message.raw_data = hdf5_pure_data::__private::vl_string_reference_bytes(&strings)?;
        self.root_attrs.insert(
            message.name.clone(),
            AttrSpec::VerbatimVarLen {
                message,
                strings,
                committed_datatype_target,
            },
        );
        Ok(())
    }

    /// Serializes the staged file into memory at its configured widths.
    ///
    /// # Errors
    ///
    /// Returns the format errors of [`Self::finish_to_writer`] for preparation, layout, reservation,
    /// or serialization failures.
    pub(crate) fn finish(self) -> Result<Vec<u8>, FormatError> {
        let mut buf = Vec::new();
        self.finish_to_writer(&mut buf)
            .map_err(EmissionError::into_format)?;
        Ok(buf)
    }

    /// Assembles the file and writes it to `writer` in ascending-address order.
    ///
    /// Buffered and streaming [`ByteWriter`] implementations receive byte-identical files.
    /// [`FileWriter`] reads a streamed dataset's chunk bytes from its provider one chunk at a time.
    ///
    /// # Errors
    ///
    /// Returns [`EmissionError::Format`] if planning or serialization fails, including
    /// [`FormatError::DuplicateLinkName`] if two children in the same group share a name or
    /// capacity errors from [`ByteWriter::reserve`]. Returns [`EmissionError::Writer`] with the
    /// original output error if a write fails. Either kind of failure can leave partially written
    /// output.
    pub(crate) fn finish_to_writer<W: ByteWriter>(
        self,
        writer: &mut W,
    ) -> Result<(), EmissionError<W::Error>> {
        let widths = self.widths;
        let superblock_layout = ModernSuperblockLayout::new(widths);
        let superblock_size = superblock_layout.encoded_size();
        let target = self.resolve_libver()?;
        let libver = target.profile();
        let file_space = self.file_space_settings;
        let reuse_threshold = match file_space {
            None => Some(ByteLength::new(DEFAULT_THRESHOLD)),
            Some(settings) if settings.strategy() == FileSpaceStrategy::FsmAggr => {
                Some(settings.threshold_length())
            }
            Some(_) => None,
        };
        let aggregated = reuse_threshold.is_some()
            || file_space.is_some_and(|settings| settings.strategy() == FileSpaceStrategy::Aggr);
        let mut allocation = FileAllocation::with_widths(
            widths,
            BaseAddress::new(self.userblock_size.get()),
            RelativeAddress::new(superblock_size as u64),
            aggregated,
            reuse_threshold,
        )?;

        // File-space settings are recorded in a File Space Info message, which
        // arrived with HDF5 1.10. Rejected beside the bounds themselves so the
        // error does not depend on how far into the layout the writer got.
        if file_space.is_some() {
            target.require_file_space_settings()?;
        }

        // Checked before any layout work: content that overruns its region would
        // otherwise displace the superblock and produce a corrupt file.
        if self.userblock_content.len() as u64 > self.userblock_size.get() {
            return Err(FormatError::UserblockContentTooLarge {
                content: self.userblock_content.len() as u64,
                userblock: self.userblock_size.get(),
            }
            .into());
        }

        // Genuine paged allocation: page-align every allocation and, when
        // persisting, emit per-page-type free-space managers. Gated entirely on
        // the Page strategy so every other strategy keeps its exact byte layout.
        let paged = match file_space {
            Some(settings) if settings.strategy() == FileSpaceStrategy::Page => {
                let page_size = settings.page_size();
                // File-space pages are measured from the file base. The layout
                // below is base-relative, so base-relative boundaries coincide
                // with absolute ones only when the userblock is a whole number of
                // pages (zero trivially qualifies).
                if !self.userblock_size.get().is_multiple_of(page_size.get()) {
                    return Err(FormatError::UserblockNotPageAligned(
                        self.userblock_size.get(),
                        page_size.get(),
                    )
                    .into());
                }
                Some((page_size, settings.persist(), settings.threshold_length()))
            }
            _ => None,
        };

        // The superblock-extension header (carrying a File Space Info message)
        // is independent of the file layout, so build it up front and place it
        // after all other content below.
        let ext_oh = file_space
            .map(|settings| {
                file_space_extension_oh(widths, &file_space_placeholder(widths, settings))
            })
            .transpose()?;
        // The writer needs final manager addresses and EOA for persistent File Space Info.
        // Retain the settings for the rewrite after placement.
        let nonpaged_persist = file_space.filter(|settings| {
            settings.strategy() != FileSpaceStrategy::Page && settings.persist()
        });
        struct GrpFlat {
            /// Link name in the owning group.
            name: LinkNameBuf,
            link_phase_change: LinkPhaseChange,
            link_creation_order: CreationOrder,
            attrs: Vec<AttributeMessage>,
            /// Attribute indices paired with committed datatype targets for address resolution.
            attr_committed_datatype_targets: Vec<(usize, ObjectTarget)>,
            ds_indices: Vec<usize>,
            sub_group_indices: Vec<usize>,
            committed_indices: Vec<usize>,
            link_order: ChildLinkOrder,
        }

        /// One committed datatype object, flattened out of the group tree.
        struct CtFlat {
            /// Link name in the owning group.
            name: LinkNameBuf,
            dt: Datatype,
        }

        let mut all_ds: Vec<PreparedDataset> = Vec::new();
        let mut groups: Vec<GrpFlat> = Vec::new();
        let mut committed: Vec<CtFlat> = Vec::new();
        let mut root_ds_indices: Vec<usize> = Vec::new();
        let mut root_group_indices: Vec<usize> = Vec::new();

        /// Prepares a dataset and appends its metadata and attribute heap patches.
        ///
        /// Returns its index in `datasets`.
        ///
        /// # Errors
        ///
        /// Propagates errors from [`PreparedDataset::prepare`].
        fn flatten_dataset(
            widths: FormatWidths,
            builder: DatasetBuilder,
            datasets: &mut Vec<PreparedDataset>,
            heaps: &mut Vec<Vec<VlPatch>>,
            attr_heap: &mut SharedHeapCollections,
        ) -> Result<usize, FormatError> {
            let (dataset, patches) =
                PreparedDataset::prepare_with_widths(widths, builder, attr_heap)?;
            let index = datasets.len();
            datasets.push(dataset);
            heaps.push(patches);
            Ok(index)
        }

        /// Prepares committed datatype objects and returns their indices in `committed`.
        ///
        /// # Errors
        ///
        /// Returns [`FormatError::ZeroSizedDatatype`] if a datatype has zero element width.
        /// Propagates datatype-size and link-name errors.
        fn flatten_committed(
            offset_width: OffsetWidth,
            types: Vec<CommittedDatatype>,
            committed: &mut Vec<CtFlat>,
        ) -> Result<Vec<usize>, FormatError> {
            types
                .into_iter()
                .map(|ct| {
                    let _ = ct.datatype.stored_size(offset_width)?;
                    committed.push(CtFlat {
                        name: link_name(ct.name)?,
                        dt: ct.datatype,
                    });
                    Ok(committed.len() - 1)
                })
                .collect()
        }

        fn flatten_group(
            widths: FormatWidths,
            g: FinishedGroup,
            all_ds: &mut Vec<PreparedDataset>,
            groups: &mut Vec<GrpFlat>,
            committed: &mut Vec<CtFlat>,
            grp_vl: &mut Vec<Vec<VlPatch>>,
            ds_vl: &mut Vec<Vec<VlPatch>>,
            attr_heap: &mut SharedHeapCollections,
        ) -> Result<usize, FormatError> {
            let FinishedGroupParts {
                name,
                link_phase_change,
                link_creation_order,
                datasets,
                sub_groups,
                attrs,
                committed: group_committed,
                link_order,
            } = g.into_parts();
            let name = name?;
            let PreparedAttributes {
                messages: gattrs,
                committed_datatype_targets: attr_committed_datatype_targets,
                heaps: patches,
            } = PreparedAttributes::with_widths(widths, &attrs, attr_heap)?;
            let committed_idx = flatten_committed(widths.offsets, group_committed, committed)?;
            let mut ds_idx = Vec::new();
            for db in datasets {
                ds_idx.push(flatten_dataset(widths, db, all_ds, ds_vl, attr_heap)?);
            }
            let mut sub_grp_idx = Vec::new();
            for sg in sub_groups {
                sub_grp_idx.push(flatten_group(
                    widths, sg, all_ds, groups, committed, grp_vl, ds_vl, attr_heap,
                )?);
            }
            let global_link_order =
                link_order.resolve(link_creation_order, &ds_idx, &committed_idx, &sub_grp_idx)?;
            require_unique_link_names(
                ds_idx
                    .iter()
                    .map(|&index| all_ds[index].name.as_str())
                    .chain(
                        committed_idx
                            .iter()
                            .map(|&index| committed[index].name.as_str()),
                    )
                    .chain(sub_grp_idx.iter().map(|&index| groups[index].name.as_str())),
            )?;
            let gi = groups.len();
            groups.push(GrpFlat {
                name,
                link_phase_change,
                link_creation_order,
                attrs: gattrs,
                attr_committed_datatype_targets,
                ds_indices: ds_idx,
                sub_group_indices: sub_grp_idx,
                committed_indices: committed_idx,
                link_order: global_link_order,
            });
            grp_vl.push(patches);
            Ok(gi)
        }

        let mut grp_vl: Vec<Vec<VlPatch>> = Vec::new();
        let mut ds_vl: Vec<Vec<VlPatch>> = Vec::new();
        // A collection takes at least 4096 bytes, so the strings of every attribute in the file
        // share collections, as libhdf5 shares them across objects.
        let mut attr_heap = SharedHeapCollections::new();

        let root_committed_indices =
            flatten_committed(widths.offsets, self.root_committed, &mut committed)?;

        for db in self.root_datasets {
            root_ds_indices.push(flatten_dataset(
                widths,
                db,
                &mut all_ds,
                &mut ds_vl,
                &mut attr_heap,
            )?);
        }

        for g in self.groups.into_iter() {
            root_group_indices.push(flatten_group(
                widths,
                g,
                &mut all_ds,
                &mut groups,
                &mut committed,
                &mut grp_vl,
                &mut ds_vl,
                &mut attr_heap,
            )?);
        }

        let root_link_order = self.root_link_order.resolve(
            self.root_link_creation_order,
            &root_ds_indices,
            &root_committed_indices,
            &root_group_indices,
        )?;

        require_unique_link_names(
            root_ds_indices
                .iter()
                .map(|&index| all_ds[index].name.as_str())
                .chain(
                    root_committed_indices
                        .iter()
                        .map(|&index| committed[index].name.as_str()),
                )
                .chain(
                    root_group_indices
                        .iter()
                        .map(|&index| groups[index].name.as_str()),
                ),
        )?;

        /// Points the references of each attribute of `patches` at its strings in the shared
        /// collections at `addresses`.
        ///
        /// # Errors
        ///
        /// Returns the errors of [`type_builders::patch_vl_refs_at`].
        fn patch_shared_vl_refs(
            offsets: OffsetWidth,
            patches: &[VlPatch],
            attrs: &mut [AttributeMessage],
            addresses: &[u64],
        ) -> Result<(), FormatError> {
            for patch in patches {
                let attr = attrs.get_mut(patch.attr_index).ok_or_else(|| {
                    FormatError::Internal("a variable-length attribute is absent".into())
                })?;
                type_builders::patch_vl_refs_at(
                    offsets,
                    &mut attr.raw_data,
                    addresses,
                    &patch.locations,
                )?;
            }
            Ok(())
        }

        /// Reserves raw collection allocations and returns addresses for reference patching.
        ///
        /// If `retain` is set, appends the addresses to `retained` for address-ordered emission.
        /// Under direct placement, the writer derives emission addresses from collection lengths.
        ///
        /// # Errors
        ///
        /// Returns [`FormatError::OffsetOverflow`] if a reservation exceeds [`u64::MAX`], or
        /// [`FormatError::Internal`] if an aggregate extends beyond the writer's EOA.
        fn place_collections(
            collections: &[Vec<u8>],
            allocation: &mut FileAllocation,
            retained: &mut Vec<RelativeAddress>,
            retain: bool,
        ) -> Result<Vec<u64>, FormatError> {
            let mut addresses = Vec::with_capacity(collections.len());
            for collection in collections {
                let address = allocation.reserve(
                    ByteLength::new(collection.len().to_u64()),
                    AllocationClass::Raw,
                )?;
                if retain {
                    retained.push(address);
                }
                addresses.push(address.get());
            }
            Ok(addresses)
        }

        let PreparedAttributes {
            messages: mut root_attrs,
            committed_datatype_targets: root_attr_committed_datatype_targets,
            heaps: vl_root,
        } = PreparedAttributes::with_widths(widths, &self.root_attrs, &mut attr_heap)?;
        let attr_collections = attr_heap.finish()?;
        attribute_request::validate_collections(widths, &attr_collections)?;

        target.require_datatypes(
            all_ds
                .iter()
                .map(PreparedDataset::datatype)
                .chain(committed.iter().map(|datatype| &datatype.dt))
                .chain(root_attrs.iter().map(|attribute| &attribute.datatype))
                .chain(
                    groups
                        .iter()
                        .flat_map(|group| group.attrs.iter().map(|attribute| &attribute.datatype)),
                )
                .chain(
                    all_ds.iter().flat_map(|dataset| {
                        dataset.attrs.iter().map(|attribute| &attribute.datatype)
                    }),
                ),
        )?;

        // ---- Committed datatypes: paths, reference counts, and agreement ----
        //
        // Done before any sizing, because a committed type's own header carries
        // its reference count and so changes length with it, and because a
        // dataset that refers to a type the file does not commit must be rejected
        // before the layout is half built.
        let committed_by_path: BTreeMap<ObjectPathBuf, usize> = {
            fn walk(
                prefix: &ObjectPathBuf,
                gi: usize,
                groups: &[GrpFlat],
                committed: &[CtFlat],
                out: &mut BTreeMap<ObjectPathBuf, usize>,
            ) {
                for &ci in &groups[gi].committed_indices {
                    out.insert(prefix.join(&committed[ci].name), ci);
                }
                for &sgi in &groups[gi].sub_group_indices {
                    walk(&prefix.join(&groups[sgi].name), sgi, groups, committed, out);
                }
            }
            let root = ObjectPathBuf::root();
            let mut out: BTreeMap<ObjectPathBuf, usize> = root_committed_indices
                .iter()
                .map(|&ci| (root.join(&committed[ci].name), ci))
                .collect();
            for &gi in &root_group_indices {
                walk(
                    &root.join(&groups[gi].name),
                    gi,
                    &groups,
                    &committed,
                    &mut out,
                );
            }
            out
        };

        /// Counts a shared reference after checking the datatype at the destination offset width.
        ///
        /// The object header stores a shared reference to the committed datatype body. The reader
        /// uses that body to interpret the dataset or attribute values.
        ///
        /// # Errors
        ///
        /// Returns [`FormatError::UnknownCommittedDatatype`] if the target path is absent from
        /// the committed datatype index, or [`FormatError::CommittedDatatypeMismatch`] if the
        /// encoded bodies differ.
        /// Calls `user` for the name in the mismatch error. Propagates path resolution and
        /// datatype preparation errors.
        fn register_committed_use(
            committed: &mut [(write::Datatype<'_>, u32)],
            by_path: &BTreeMap<ObjectPathBuf, usize>,
            target: &ObjectTarget,
            dt: &Datatype,
            user: impl FnOnce() -> String,
        ) -> Result<(), FormatError> {
            let path = target.path()?;
            let Some(&ci) = by_path.get(path) else {
                return Err(FormatError::UnknownCommittedDatatype(path.to_string()));
            };
            let (body, references) = &mut committed[ci];
            if !body.matches_datatype(dt)? {
                return Err(FormatError::CommittedDatatypeMismatch {
                    path: path.to_string(),
                    user: user(),
                });
            }
            *references = references.saturating_add(1);
            Ok(())
        }

        let mut committed_bodies = committed
            .iter()
            .map(|ct| {
                attribute_request::require_reference_width(widths, &ct.dt)?;
                Ok((write::Datatype::new(&ct.dt, widths.offsets)?, 1))
            })
            .collect::<Result<Vec<_>, FormatError>>()?;

        for (index, target) in &root_attr_committed_datatype_targets {
            let attr = &root_attrs[*index];
            register_committed_use(
                &mut committed_bodies,
                &committed_by_path,
                target,
                &attr.datatype,
                || format!("root attribute {:?}", attr.name),
            )?;
        }
        for g in &groups {
            for (index, target) in &g.attr_committed_datatype_targets {
                let attr = &g.attrs[*index];
                register_committed_use(
                    &mut committed_bodies,
                    &committed_by_path,
                    target,
                    &attr.datatype,
                    || format!("attribute {:?} of group {:?}", attr.name, g.name.as_str()),
                )?;
            }
        }
        for d in &all_ds {
            if let Some(target) = &d.committed_datatype_target {
                register_committed_use(
                    &mut committed_bodies,
                    &committed_by_path,
                    target,
                    d.datatype(),
                    || format!("dataset {:?}", d.name.as_str()),
                )?;
            }
            for (index, target) in &d.attr_committed_datatype_targets {
                let attr = &d.attrs[*index];
                register_committed_use(
                    &mut committed_bodies,
                    &committed_by_path,
                    target,
                    &attr.datatype,
                    || format!("attribute {:?} of dataset {:?}", attr.name, d.name.as_str()),
                )?;
            }
        }

        // Every committed type's header is now final: its content is a datatype
        // and a reference count, neither of which depends on where anything in
        // the file lands. So it is built once here and only placed below, unlike
        // every other header, which is sized against dummy addresses and rebuilt.
        let committed_oh: Vec<Vec<u8>> = committed_bodies
            .into_iter()
            .map(|(body, references)| build_committed_datatype_oh(widths, body, references))
            .collect::<Result<_, _>>()?;

        /// Everything a link can name, paired with the address assigned to it.
        ///
        /// The sizing pass and the two emission paths differ only in which
        /// addresses they hold (dummy zeros against real ones), so they build
        /// this and share one link assembly path.
        struct LinkTables<'a> {
            all_ds: &'a [PreparedDataset],
            committed: &'a [CtFlat],
            groups: &'a [GrpFlat],
            ds_addrs: &'a [RelativeAddress],
            committed_addrs: &'a [RelativeAddress],
            group_addrs: &'a [RelativeAddress],
        }

        impl LinkTables<'_> {
            /// Builds the [`LinkMessage`] sequence for one group.
            ///
            /// Under [`CreationOrder::Untracked`], lists datasets, committed datatypes, then
            /// subgroups without creation-order values. Under [`CreationOrder::Tracked`] or
            /// [`CreationOrder::Indexed`], lists children in `link_order` with zero-based
            /// creation-order values.
            ///
            /// The sizing pass and both emission paths call this method so they produce the
            /// exact same messages and header length.
            fn links(
                &self,
                ds_indices: &[usize],
                committed_indices: &[usize],
                sub_group_indices: &[usize],
                link_order: &ChildLinkOrder,
                creation_order: CreationOrder,
            ) -> Vec<LinkMessage> {
                let tracked = creation_order != CreationOrder::Untracked;
                if let (true, Some(entries)) = (tracked, link_order.explicit()) {
                    return entries
                        .iter()
                        .enumerate()
                        .map(|(order, &entry)| {
                            let (name, addr) = match entry {
                                ChildLink::Dataset(i) => {
                                    (self.all_ds[i].name.as_str(), self.ds_addrs[i])
                                }
                                ChildLink::Committed(ci) => {
                                    (self.committed[ci].name.as_str(), self.committed_addrs[ci])
                                }
                                ChildLink::Group(gi) => {
                                    (self.groups[gi].name.as_str(), self.group_addrs[gi])
                                }
                            };
                            make_hard_link(name, addr, Some(order.to_u64()))
                        })
                        .collect();
                }
                let mut links = Vec::with_capacity(
                    ds_indices.len() + committed_indices.len() + sub_group_indices.len(),
                );
                let mut push_link = |name: &str, addr: RelativeAddress| {
                    let order = tracked.then_some(links.len().to_u64());
                    links.push(make_hard_link(name, addr, order));
                };
                for &i in ds_indices {
                    push_link(self.all_ds[i].name.as_str(), self.ds_addrs[i]);
                }
                for &ci in committed_indices {
                    push_link(self.committed[ci].name.as_str(), self.committed_addrs[ci]);
                }
                for &gi in sub_group_indices {
                    push_link(self.groups[gi].name.as_str(), self.group_addrs[gi]);
                }
                links
            }
        }

        // Addresses the sizing pass uses. A link's byte length does not depend on
        // the address it carries, so zeros give the real header size.
        let dummy_ds_addrs = vec![RelativeAddress::new(0); all_ds.len()];
        let dummy_ct_addrs = vec![RelativeAddress::new(0); committed.len()];
        let dummy_grp_addrs = vec![RelativeAddress::new(0); groups.len()];

        let root_dense = needs_dense_attrs_with_widths(widths, &root_attrs)?;
        let group_dense: Vec<bool> = groups
            .iter()
            .map(|g| needs_dense_attrs_with_widths(widths, &g.attrs))
            .collect::<Result<_, _>>()?;
        let ds_dense: Vec<bool> = all_ds
            .iter()
            .map(|d| needs_dense_attrs_with_widths(widths, &d.attrs))
            .collect::<Result<_, _>>()?;

        /// Prepares dense geometry and deferred updates.
        ///
        /// # Errors
        ///
        /// Propagates errors from [`write::DenseAttrs::with_widths`].
        fn prepare_dense(
            widths: FormatWidths,
            attrs: &[AttributeMessage],
            dense: bool,
            patches: &[VlPatch],
            payload: Option<usize>,
        ) -> Result<Option<write::DenseAttrs>, FormatError> {
            if !dense {
                return Ok(None);
            }
            let fixups = patches
                .iter()
                .map(|patch| DenseAttrFixup::GlobalHeap {
                    attribute: patch.attr_index,
                })
                .chain(attrs.iter().enumerate().filter_map(|(attribute, attr)| {
                    attr.datatype_location
                        .is_committed()
                        .then_some(DenseAttrFixup::CommittedDatatype { attribute })
                }))
                .chain(payload.map(|attribute| DenseAttrFixup::Payload { attribute }));
            write::DenseAttrs::with_widths(widths, attrs, DenseAttrCreationOrder::Untracked, fixups)
                .map(Some)
        }
        let root_dense_plan = prepare_dense(widths, &root_attrs, root_dense, &vl_root, None)?;
        let group_dense_plans = groups
            .iter()
            .enumerate()
            .map(|(i, group)| prepare_dense(widths, &group.attrs, group_dense[i], &grp_vl[i], None))
            .collect::<Result<Vec<_>, _>>()?;
        let ds_dense_plans = all_ds
            .iter()
            .enumerate()
            .map(|(i, dataset)| {
                #[cfg(feature = "provenance")]
                let payload = dataset.pending_hash.as_ref().map(|hash| hash.attribute);
                #[cfg(not(feature = "provenance"))]
                let payload = None;
                prepare_dense(widths, &dataset.attrs, ds_dense[i], &ds_vl[i], payload)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let is_chunked: Vec<bool> = all_ds.iter().map(PreparedDataset::is_chunked).collect();

        // Chunked storage here means a version 4 layout message and one of
        // the chunk indices HDF5 1.10 introduced (extensible array, fixed array,
        // single chunk, implicit). The 1.8 format indexes chunks with a version 1
        // B-tree instead, which this crate reads but does not write, so there is
        // no older encoding to fall back to. `FileWriter` rejects this combination once
        // the flattened datasets are known, before writing any bytes to `writer`.
        //
        // A filter or an unlimited dimension arrives here too: both require
        // chunked storage, so `is_chunked` already covers them.
        if is_chunked.contains(&true) {
            target.require_chunked_storage()?;
        }

        // Reserve chunked datasets' global heaps before encoding their references into chunks.
        // Under PAGE, reserve every collection in raw pages before the object headers. Under
        // other strategies, reserve the remaining collections after reserving dataset data.
        let mut early_gcol: Vec<usize> = Vec::new();
        let mut paged_collection_addresses = Vec::new();
        let mut aggregate_collection_addresses = Vec::new();
        let mut collection_sections = layout::CollectionSections::default();
        let early_gcol_size = if let Some((page_size, _, _)) = paged {
            let mut placements = layout::PagedCollections::new(
                RelativeAddress::new(superblock_size as u64),
                page_size,
            );
            let mut place = |collections: &[Vec<u8>]| -> Result<Vec<u64>, FormatError> {
                collections.iter().try_fold(
                    Vec::with_capacity(collections.len()),
                    |mut addrs, collection| {
                        let placed =
                            placements.reserve(ByteLength::new(collection.len().to_u64()))?;
                        paged_collection_addresses.push(placed.address.get());
                        addrs.push(placed.address.get());
                        Ok(addrs)
                    },
                )
            };
            let addrs = place(&attr_collections)?;
            patch_shared_vl_refs(widths.offsets, &vl_root, &mut root_attrs, &addrs)?;
            for (gi, patches) in grp_vl.iter().enumerate() {
                patch_shared_vl_refs(widths.offsets, patches, &mut groups[gi].attrs, &addrs)?;
            }
            for (di, patches) in ds_vl.iter().enumerate() {
                patch_shared_vl_refs(widths.offsets, patches, &mut all_ds[di].attrs, &addrs)?;
            }
            for (i, dataset) in all_ds.iter_mut().enumerate() {
                if dataset.storage.chunks().is_some() {
                    continue;
                }
                if let Some(collections) = dataset.storage.staged_vl_collections() {
                    let addrs = place(collections)?;
                    dataset
                        .storage
                        .resolve_vl_references(widths.offsets, &addrs)?;
                    early_gcol.push(i);
                }
            }
            collection_sections = placements.sections;
            placements
                .end
                .checked_distance_from(RelativeAddress::new(superblock_size as u64))
                .ok_or_else(|| {
                    FormatError::Internal("collection placement precedes the superblock".into())
                })?
        } else {
            for i in 0..all_ds.len() {
                if !is_chunked[i] || all_ds[i].storage.chunks().is_some() {
                    continue;
                }
                let Some(collections) = all_ds[i].storage.staged_vl_collections() else {
                    continue;
                };
                let addrs = place_collections(
                    collections,
                    &mut allocation,
                    &mut aggregate_collection_addresses,
                    aggregated,
                )?;
                all_ds[i]
                    .storage
                    .resolve_vl_references(widths.offsets, &addrs)?;
                early_gcol.push(i);
            }
            allocation
                .end()
                .checked_distance_from(RelativeAddress::new(superblock_size as u64))
                .ok_or_else(|| {
                    FormatError::Internal("collection allocation precedes the superblock".into())
                })?
        };

        #[cfg(feature = "provenance")]
        for dataset in &mut all_ds {
            if dataset.storage.elements_resolved()
                && let Some(hash) = dataset.pending_hash.take()
            {
                hash.complete(&mut dataset.attrs, dataset.storage.raw())?;
            }
        }

        let mut chunk_sets: Vec<Option<CompressedChunkSet>> = all_ds
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if is_chunked[i] && d.storage.chunks().is_none() && d.storage.elements_resolved() {
                    d.compress_chunks().map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<_, FormatError>>()?;

        /// Prepared dense storage paired with its reserved file address for each object.
        struct DenseReservations {
            root: Option<(RelativeAddress, write::DenseAttrs)>,
            groups: Vec<Option<(RelativeAddress, write::DenseAttrs)>>,
            datasets: Vec<Option<(RelativeAddress, write::DenseAttrs)>>,
        }

        /// File addresses of the emitted dense heaps, in object order.
        struct DenseSpans {
            root: Option<RelativeAddress>,
            groups: Vec<Option<RelativeAddress>>,
            datasets: Vec<Option<RelativeAddress>>,
        }

        /// Serialized dense heaps and Attribute Info messages, in object order.
        struct DenseBlobs {
            root: Option<DenseAttrBlob>,
            groups: Vec<Option<DenseAttrBlob>>,
            datasets: Vec<Option<DenseAttrBlob>>,
        }

        impl DenseReservations {
            /// Finalizes and serializes each heap at its reserved address.
            ///
            /// The caller completes attribute references and element digests before emission.
            /// Each prepared value retains the geometry used to reserve its file space.
            ///
            /// # Errors
            ///
            /// Returns [`FormatError::Internal`] if an element digest is pending. Propagates
            /// errors from [`finalize_dense_attrs`] and [`DenseAttrPlan::build`], including an
            /// emitted length that differs from its reservation.
            fn build(
                self,
                root_attrs: &[AttributeMessage],
                groups: &[GrpFlat],
                datasets: &[PreparedDataset],
            ) -> Result<(DenseSpans, DenseBlobs), FormatError> {
                let Self {
                    root,
                    groups: group_reservations,
                    datasets: dataset_reservations,
                } = self;
                #[cfg(feature = "provenance")]
                if datasets
                    .iter()
                    .any(|dataset| dataset.pending_hash.is_some())
                {
                    return Err(FormatError::Internal(
                        "a provenance digest is incomplete before attribute encoding".into(),
                    ));
                }
                fn one(
                    attrs: &[AttributeMessage],
                    span: Option<(RelativeAddress, write::DenseAttrs)>,
                ) -> Result<Option<DenseEmission>, FormatError> {
                    match span {
                        Some((address, prepared)) => {
                            let blob = finalize_dense_attrs(prepared, attrs)?.build(address)?;
                            Ok(Some(DenseEmission { address, blob }))
                        }
                        None => Ok(None),
                    }
                }
                let split = |emission: Option<DenseEmission>| match emission {
                    Some(DenseEmission { address, blob }) => (Some(address), Some(blob)),
                    None => (None, None),
                };
                let (root_span, root_blob) = split(one(root_attrs, root)?);
                let mut group_spans = Vec::with_capacity(groups.len());
                let mut group_blobs = Vec::with_capacity(groups.len());
                for (group, reservation) in groups.iter().zip(group_reservations) {
                    let (address, blob) = split(one(&group.attrs, reservation)?);
                    group_spans.push(address);
                    group_blobs.push(blob);
                }
                let mut dataset_spans = Vec::with_capacity(datasets.len());
                let mut dataset_blobs = Vec::with_capacity(datasets.len());
                for (dataset, reservation) in datasets.iter().zip(dataset_reservations) {
                    let (address, blob) = split(one(&dataset.attrs, reservation)?);
                    dataset_spans.push(address);
                    dataset_blobs.push(blob);
                }
                Ok((
                    DenseSpans {
                        root: root_span,
                        groups: group_spans,
                        datasets: dataset_spans,
                    },
                    DenseBlobs {
                        root: root_blob,
                        groups: group_blobs,
                        datasets: dataset_blobs,
                    },
                ))
            }
        }

        struct DenseEmission {
            address: RelativeAddress,
            blob: DenseAttrBlob,
        }

        // Size object headers at provisional addresses using the prepared dense metadata.
        // Borrow the object tables after variable-length staging and chunk compression.
        let dummy_tables = LinkTables {
            all_ds: &all_ds,
            committed: &committed,
            groups: &groups,
            ds_addrs: &dummy_ds_addrs,
            committed_addrs: &dummy_ct_addrs,
            group_addrs: &dummy_grp_addrs,
        };
        let mut group_oh_sizes: Vec<usize> = Vec::with_capacity(groups.len());
        let mut group_link_lens = Vec::with_capacity(groups.len());
        for (gi, g) in groups.iter().enumerate() {
            let dummy_links = dummy_tables.links(
                &g.ds_indices,
                &g.committed_indices,
                &g.sub_group_indices,
                &g.link_order,
                g.link_creation_order,
            );
            let link_plan = dense_links_plan(
                widths,
                &dummy_links,
                g.link_phase_change.group_phase_change(),
                g.link_creation_order,
            )?;
            let dense_link_info = link_plan
                .as_ref()
                .map(|plan| plan.link_info(DUMMY_DENSE_BASE))
                .transpose()
                .map_err(dense_link_error)?;
            let link_info = g.link_creation_order.group_link_info(
                widths.offsets,
                dummy_links.len(),
                dense_link_info.as_ref(),
            );
            group_link_lens.push(
                link_plan
                    .as_ref()
                    .map(|plan| plan.serialized_len().to_usize())
                    .transpose()?,
            );
            let attr_info = group_dense_plans[gi]
                .as_ref()
                .map(|plan| plan.attribute_info_for_heap(DUMMY_DENSE_BASE))
                .transpose()?;
            let oh = build_group_oh(
                widths,
                &dummy_links,
                &g.attrs,
                attr_info.as_ref(),
                Some(&link_info),
                g.link_phase_change.group_info(),
            )?;
            group_oh_sizes.push(oh.len());
        }

        let root_dummy_links = dummy_tables.links(
            &root_ds_indices,
            &root_committed_indices,
            &root_group_indices,
            &root_link_order,
            self.root_link_creation_order,
        );
        let root_link_plan = dense_links_plan(
            widths,
            &root_dummy_links,
            self.root_link_phase_change.group_phase_change(),
            self.root_link_creation_order,
        )?;
        let root_dense_link_info = root_link_plan
            .as_ref()
            .map(|plan| plan.link_info(DUMMY_DENSE_BASE))
            .transpose()
            .map_err(dense_link_error)?;
        let root_link_info = self.root_link_creation_order.group_link_info(
            widths.offsets,
            root_dummy_links.len(),
            root_dense_link_info.as_ref(),
        );
        let root_link_len = root_link_plan
            .as_ref()
            .map(|plan| plan.serialized_len().to_usize())
            .transpose()?;
        let root_attr_info = root_dense_plan
            .as_ref()
            .map(|plan| plan.attribute_info_for_heap(DUMMY_DENSE_BASE))
            .transpose()?;
        let root_oh_size = build_group_oh(
            widths,
            &root_dummy_links,
            &root_attrs,
            root_attr_info.as_ref(),
            Some(&root_link_info),
            self.root_link_phase_change.group_info(),
        )?
        .len();

        drop(root_link_plan);

        // Pass 1: compute dataset object-header sizes from a dummy layout. No
        // data bytes are materialized here. The object-header size depends only
        // on the layout/pipeline messages, and a chunk index's byte size is a
        // function of chunk count/size, not of the (dummy) data address. For a
        // streamed (lazy) dataset this skips chunk byte reads.
        let mut actual_ds_oh_sizes: Vec<usize> = Vec::with_capacity(all_ds.len());
        let non_sector_page =
            paged.is_some_and(|(page_size, _, _)| page_size.get() % PHYSICAL_SECTOR_SIZE != 0);
        let mut ds_oh_tails: Vec<(usize, HeaderTailSectorPlan)> = Vec::new();
        // Data-region measurements for allocation and PAGE free-space planning. Reference-bearing
        // chunks have a zero placeholder until their target addresses are resolved and their
        // encoded sizes are known.
        let mut ds_data_measures: Vec<layout::DataMeasure> = Vec::with_capacity(all_ds.len());
        let mut dummy_cursor = RelativeAddress::ZERO;
        for (i, d) in all_ds.iter().enumerate() {
            let dense_plan = ds_dense_plans[i].as_ref();
            let dense_attr_info = dense_plan
                .as_ref()
                .map(|plan| plan.attribute_info_for_heap(DUMMY_DENSE_BASE))
                .transpose()?;
            let measured = d.measure(
                dummy_cursor,
                chunk_sets[i].as_ref(),
                dense_attr_info.as_ref(),
                libver,
                HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths),
            )?;
            if is_chunked[i] {
                dummy_cursor = dummy_cursor.checked_add(measured.data.length()?.get())?;
            }
            ds_data_measures.push(measured.data);
            actual_ds_oh_sizes.push(measured.header_len);
            if let Some(tail) = measured.header_tail
                && (measured.header_len.to_u64() > PHYSICAL_SECTOR_SIZE || non_sector_page)
            {
                ds_oh_tails.push((i, tail));
            }
        }

        // Pass 2: compute real addresses.
        // The allocator returns stored addresses relative to the userblock base.
        let ub = self.userblock_size.get().to_usize()?;
        // Under direct placement, reserve the root after the early collections and PAGE padding.
        // Under aggregation, reserve the root header through the metadata aggregate.
        let advance =
            |cursor: &mut RelativeAddress, len: u64| -> Result<RelativeAddress, FormatError> {
                let addr = *cursor;
                *cursor = cursor.checked_add(len)?;
                Ok(addr)
            };
        if let Some((page_size, _, _)) = paged {
            allocation = FileAllocation::paged(
                widths,
                BaseAddress::new(self.userblock_size.get()),
                RelativeAddress::new(superblock_size as u64 + early_gcol_size),
                page_size,
            )?;
        }
        let reserve = |allocation: &mut FileAllocation,
                       header: ByteLength,
                       header_tail: Option<HeaderTailSectorPlan>,
                       dense: Option<write::DenseAttrs>,
                       links: Option<ByteLength>|
         -> Result<_, FormatError> {
            let layout::ObjectAllocation {
                header,
                header_nil_padding,
                attributes,
                links: placed_links,
            } = layout::ObjectMeasure {
                header,
                header_tail,
                attributes: dense.as_ref().map(|plan| ByteLength::new(plan.blob_len())),
                links,
            }
            .reserve(allocation)?;
            let attributes = match (attributes, dense) {
                (Some(span), Some(plan)) => Some((span.address, plan)),
                (None, None) => None,
                _ => {
                    return Err(FormatError::Internal(
                        "dense attribute placement is absent".into(),
                    ));
                }
            };
            let links =
                placed_links.map(|layout::Allocation { address, length }| (address, length));
            Ok((header, header_nil_padding, attributes, links))
        };
        let (root_group_alloc, _, root_dense_span, root_link_span) = reserve(
            &mut allocation,
            ByteLength::new(root_oh_size.to_u64()),
            None,
            root_dense_plan,
            root_link_len.map(|length| ByteLength::new(length.to_u64())),
        )?;
        let root_group_addr = root_group_alloc.address;
        let mut group_link_spans = Vec::with_capacity(groups.len());
        let mut group_dense_spans = Vec::with_capacity(groups.len());
        let group_addrs2: Vec<RelativeAddress> = group_oh_sizes
            .iter()
            .zip(group_dense_plans)
            .enumerate()
            .try_fold(
                Vec::with_capacity(group_oh_sizes.len()),
                |mut addrs, (gi, (&size, dense))| {
                    let (header, _, attributes, links) = reserve(
                        &mut allocation,
                        ByteLength::new(size.to_u64()),
                        None,
                        dense,
                        group_link_lens[gi].map(|length| ByteLength::new(length.to_u64())),
                    )?;
                    group_dense_spans.push(attributes);
                    group_link_spans.push(links);
                    addrs.push(header.address);
                    Ok::<_, FormatError>(addrs)
                },
            )?;
        let committed_addrs: Vec<RelativeAddress> = committed_oh.iter().try_fold(
            Vec::with_capacity(committed_oh.len()),
            |mut addrs, header| {
                let placed = layout::ObjectMeasure {
                    header: ByteLength::new(header.len().to_u64()),
                    header_tail: None,
                    attributes: None,
                    links: None,
                }
                .reserve(&mut allocation)?;
                addrs.push(placed.header.address);
                Ok::<_, FormatError>(addrs)
            },
        )?;
        let mut ds_dense_spans = Vec::with_capacity(all_ds.len());
        let mut ds_header_nil_paddings: Vec<(usize, usize)> = Vec::new();
        let mut next_tail = ds_oh_tails.into_iter().peekable();
        let ds_oh_addrs2: Vec<RelativeAddress> = actual_ds_oh_sizes
            .iter_mut()
            .zip(ds_dense_plans)
            .enumerate()
            .try_fold(
                Vec::with_capacity(all_ds.len()),
                |mut addrs, (index, (size, dense))| {
                    let tail = next_tail
                        .next_if(|&(tail_index, _)| tail_index == index)
                        .map(|(_, plan)| plan);
                    let (header, nil_padding, attributes, _) = reserve(
                        &mut allocation,
                        ByteLength::new(size.to_u64()),
                        tail,
                        dense,
                        None,
                    )?;
                    *size = header.length.to_usize()?;
                    if nil_padding > 0 {
                        ds_header_nil_paddings.push((index, nil_padding));
                    }
                    ds_dense_spans.push(attributes);
                    addrs.push(header.address);
                    Ok::<_, FormatError>(addrs)
                },
            )?;

        let dense_reservations = DenseReservations {
            root: root_dense_span,
            groups: group_dense_spans,
            datasets: ds_dense_spans,
        };

        // Resolve path-based references now that all addresses are known.
        if all_ds
            .iter()
            .any(|d| d.storage.reference_targets().is_some())
        {
            // Build a path->address map for the root group, datasets, groups, and committed datatypes.
            // Root-level datasets: dataset name
            // Group-level datasets: group/dataset (recursive)
            // Groups: group (recursive)
            let mut path_map = BTreeMap::<ObjectPathBuf, RelativeAddress>::new();
            let root = ObjectPathBuf::root();
            // An object reference can point at the root group, which the map holds
            // under its own path, the one with no components (repack resolves a
            // reference to the source root group to that path).
            path_map.insert(root.clone(), root_group_addr);
            for &i in &root_ds_indices {
                path_map.insert(root.join(&all_ds[i].name), ds_oh_addrs2[i]);
            }
            // A committed datatype is an object like any other, so an object
            // reference can point at one. Its path was already computed, above.
            for (path, &ci) in &committed_by_path {
                path_map.insert(path.clone(), committed_addrs[ci]);
            }
            for &gi in &root_group_indices {
                fn register_group(
                    prefix: &ObjectPathBuf,
                    gi: usize,
                    groups: &[GrpFlat],
                    ds_addrs: &[RelativeAddress],
                    grp_addrs: &[RelativeAddress],
                    all_ds: &[PreparedDataset],
                    map: &mut BTreeMap<ObjectPathBuf, RelativeAddress>,
                ) {
                    map.insert(prefix.clone(), grp_addrs[gi]);
                    for &di in &groups[gi].ds_indices {
                        map.insert(prefix.join(&all_ds[di].name), ds_addrs[di]);
                    }
                    for &sgi in &groups[gi].sub_group_indices {
                        register_group(
                            &prefix.join(&groups[sgi].name),
                            sgi,
                            groups,
                            ds_addrs,
                            grp_addrs,
                            all_ds,
                            map,
                        );
                    }
                }
                register_group(
                    &root.join(&groups[gi].name),
                    gi,
                    &groups,
                    &ds_oh_addrs2,
                    &group_addrs2,
                    &all_ds,
                    &mut path_map,
                );
            }

            // Patch reference datasets: a path target resolves to its object's
            // destination address (an unknown path falls back to the undefined
            // address). A raw target is written verbatim (null / undefined).
            for (i, d) in all_ds.iter_mut().enumerate() {
                if d.storage.reference_targets().is_none() {
                    continue;
                }
                d.storage.resolve_object_references(|target| match target {
                    type_builders::ObjectRefTarget::Path(path) => {
                        Ok(path_map.get(path).copied().unwrap_or(UNDEF_ADDRESS))
                    }
                    type_builders::ObjectRefTarget::Raw(addr) => Ok(*addr),
                    type_builders::ObjectRefTarget::SourceIndex(_) => Err(FormatError::Internal(
                        "a source object index reaches a whole-file reference writer".into(),
                    )),
                })?;
                #[cfg(feature = "provenance")]
                if d.storage.elements_resolved()
                    && let Some(hash) = d.pending_hash.take()
                {
                    hash.complete(&mut d.attrs, d.storage.resolved_bytes()?)?;
                }
                if is_chunked[i] {
                    let set = d.compress_chunks()?;
                    ds_data_measures[i] = d
                        .measure_chunked_storage(RelativeAddress::ZERO, Some(&set))?
                        .1;
                    chunk_sets[i] = Some(set);
                }
            }
        }

        // Resolve every committed-datatype reference, now that the objects have
        // addresses. From here on no staged path is left unresolved: the loops
        // below cover every dataset and every attribute in the file, which is
        // exactly the set `register_committed_use` walked to validate the paths.
        {
            let committed_location =
                |target: &ObjectTarget| -> Result<DatatypeLocation, FormatError> {
                    let path = target.path()?;
                    let ci = *committed_by_path.get(path).expect(
                        "every committed-datatype path was resolved against this same map \
                     before any header was sized",
                    );
                    Ok(DatatypeLocation::Committed(committed_addrs[ci]))
                };
            let resolve_attrs = |attrs: &mut [AttributeMessage],
                                 targets: &[(usize, ObjectTarget)]|
             -> Result<(), FormatError> {
                for (index, target) in targets {
                    attrs[*index].datatype_location = committed_location(target)?;
                }
                Ok(())
            };
            resolve_attrs(&mut root_attrs, &root_attr_committed_datatype_targets)?;
            for g in &mut groups {
                resolve_attrs(&mut g.attrs, &g.attr_committed_datatype_targets)?;
            }
            for d in &mut all_ds {
                if let Some(target) = &d.committed_datatype_target {
                    d.dt_location = committed_location(target)?;
                }
                resolve_attrs(&mut d.attrs, &d.attr_committed_datatype_targets)?;
            }
        }

        struct DsLayout<'a> {
            data: DsData<'a>,
            data_addr: RelativeAddress,
            chunked_msgs: Option<(ChunkedLayout<'a>, Option<Vec<u8>>)>,
        }

        /// Build every dataset's object header from its final layout.
        ///
        /// The paged and non-paged paths reach this point with different
        /// addresses and the same datasets, so they share the build: a header
        /// field added on one path and missed on the other would be a file that
        /// changes shape with a property that is supposed to change only where
        /// its bytes land.
        fn build_ds_ohs(
            widths: FormatWidths,
            all_ds: &[PreparedDataset],
            ds_layouts: &[DsLayout<'_>],
            ds_dense_blobs: &[Option<DenseAttrBlob>],
            ds_header_nil_paddings: &[(usize, usize)],
            libver: LibVer,
        ) -> Result<Vec<Vec<u8>>, FormatError> {
            let mut oh_bytes: Vec<Vec<u8>> = Vec::with_capacity(all_ds.len());
            let mut next_nil = ds_header_nil_paddings.iter().copied().peekable();
            for (i, d) in all_ds.iter().enumerate() {
                let layout = &ds_layouts[i];
                let nil_padding = next_nil
                    .next_if(|&(index, _)| index == i)
                    .map_or(0, |(_, padding)| padding);
                let oh = d.build_header_with_nil_padding(
                    layout.data_addr,
                    layout
                        .chunked_msgs
                        .as_ref()
                        .map(|(chunked, pipeline)| (chunked.as_prepared(), pipeline.as_deref())),
                    ds_dense_blobs[i].as_ref().map(|blob| &blob.attribute_info),
                    libver,
                    HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths),
                    nil_padding,
                )?;
                oh_bytes.push(oh);
            }
            Ok(oh_bytes)
        }

        let tables = LinkTables {
            all_ds: &all_ds,
            committed: &committed,
            groups: &groups,
            ds_addrs: &ds_oh_addrs2,
            committed_addrs: &committed_addrs,
            group_addrs: &group_addrs2,
        };
        let root_link_image = root_link_span
            .map(|span| {
                dense_links_image(
                    widths,
                    &tables.links(
                        &root_ds_indices,
                        &root_committed_indices,
                        &root_group_indices,
                        &root_link_order,
                        self.root_link_creation_order,
                    ),
                    span,
                    self.root_link_phase_change.group_phase_change(),
                    self.root_link_creation_order,
                )
            })
            .transpose()?;
        let group_link_images = groups
            .iter()
            .zip(&group_link_spans)
            .map(|(group, &span)| {
                span.map(|span| {
                    dense_links_image(
                        widths,
                        &tables.links(
                            &group.ds_indices,
                            &group.committed_indices,
                            &group.sub_group_indices,
                            &group.link_order,
                            group.link_creation_order,
                        ),
                        span,
                        group.link_phase_change.group_phase_change(),
                        group.link_creation_order,
                    )
                })
                .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;

        // ---- Paged file-space layout + emission ----
        // Lay the metadata (object headers, dense blobs, global heaps, the
        // superblock extension, and the free-space-manager blocks) into a
        // page-0+ metadata region, then start the raw data on a fresh page
        // boundary. Small (< page) raw data packs into its own page run. Each
        // large (>= page) block gets its own page-aligned run. Every region's
        // page tail is tracked in a per-page-type free-space manager (SUPER for
        // metadata, DRAW for small raw, generic-large for large fragments) when
        // persisting. Emission is address-driven: gaps are zero-filled so the
        // physical file reaches the page-aligned end-of-allocation.
        if let Some((page_size, persist_paged, fs_threshold)) = paged {
            let base = BaseAddress::new(ub as u64);
            let (
                dense_spans,
                DenseBlobs {
                    root: root_dense_blob,
                    groups: group_dense_blobs,
                    datasets: ds_dense_blobs,
                },
            ) = dense_reservations.build(&root_attrs, &groups, &all_ds)?;
            let (metadata_gaps, large_gaps) = allocation.take_paged_sections();
            collection_sections.metadata.extend(metadata_gaps);
            collection_sections.large.extend(large_gaps);
            let layout::PagedLayout {
                extension:
                    layout::Allocation {
                        address: extension_address,
                        length: ext_len,
                    },
                data: ds_layouts,
                arrays,
                small: small_indices,
                large: large_indices,
                slots,
                managers,
                metadata_end: meta_end,
                raw_start,
                small_end: small_raw_end,
                end: eoa_pre_fsm,
            } = layout::PagedLayout::new(
                widths,
                page_size,
                persist_paged,
                allocation.end(),
                ext_oh.as_ref().map_or(ByteLength::new(0), |bytes| {
                    ByteLength::new(bytes.len().to_u64())
                }),
                ds_data_measures.iter(),
                collection_sections,
                |i, placed: Option<layout::Allocation>, array: Option<&layout::ArrayAllocation>| {
                    let dataset = &mut all_ds[i];
                    let address = placed.map_or(
                        UNDEF_ADDRESS,
                        |layout::Allocation { address, length: _ }| address,
                    );
                    if is_chunked[i] {
                        let built = dataset.build_chunked(
                            address,
                            chunk_sets[i].as_ref(),
                            &ds_data_measures[i],
                            array.map(layout::ArrayAllocation::address).transpose()?,
                        )?;
                        if ByteLength::new(built.data.len()) != ds_data_measures[i].length()? {
                            return Err(FormatError::Internal(
                                "chunk data differs from its allocation".into(),
                            ));
                        }
                        Ok(DsLayout {
                            data: built.data,
                            data_addr: address,
                            chunked_msgs: Some((built.layout, built.pipeline_message)),
                        })
                    } else {
                        Ok(DsLayout {
                            data: dataset.contiguous_data(),
                            data_addr: address,
                            chunked_msgs: None,
                        })
                    }
                },
            )?;
            let ext_addr = extension_address;
            let small_raw_total =
                small_raw_end
                    .checked_distance_from(raw_start)
                    .ok_or_else(|| {
                        FormatError::Internal("small raw regions end before their start".into())
                    })?;
            let eof_addr2 = base.resolve(eoa_pre_fsm)?;

            allocation.require_end(eoa_pre_fsm)?;
            let ds_oh_bytes = build_ds_ohs(
                widths,
                &all_ds,
                &ds_layouts,
                &ds_dense_blobs,
                &ds_header_nil_paddings,
                libver,
            )?;
            debug_assert_eq!(
                ds_oh_bytes.iter().map(Vec::len).collect::<Vec<_>>(),
                actual_ds_oh_sizes
            );

            // Rebuild the superblock-extension header. For persisting
            // files this replaces the placeholder (empty-manager) message with
            // the per-page-type manager addresses, and its length is unchanged.
            let real_ext_oh = if persist_paged {
                let info = file_space_info::persistent_managers(
                    FileSpaceStrategy::Page,
                    fs_threshold,
                    page_size,
                    slots,
                    eoa_pre_fsm,
                );
                file_space_extension_oh(widths, &info)?
            } else {
                ext_oh
                    .clone()
                    .expect("a paged file always emits a File Space Info message")
            };
            debug_assert_eq!(ByteLength::new(real_ext_oh.len().to_u64()), ext_len);

            let superblock = write::Superblock::from_fields(
                superblock_layout,
                superblock_status(libver),
                base,
                Some(ext_addr),
                eof_addr2,
                root_group_addr,
            )?;
            writer.reserve(ByteLength::new(eof_addr2.get()))?;
            Self::put_userblock(writer, ub, &self.userblock_content)?;
            put_superblock(writer, &superblock)?;

            let collections = core::iter::once(attr_collections.as_slice())
                .chain(
                    early_gcol
                        .iter()
                        .filter_map(|&i| all_ds[i].storage.heap_collections()),
                )
                .flatten();
            for (address, collection) in paged_collection_addresses.iter().zip(collections) {
                let physical = base.resolve(RelativeAddress::new(*address))?;
                writer
                    .put_zeros(writer.remaining_to(physical)?.to_usize()?)
                    .map_err(EmissionError::Writer)?;
                writer.put(collection).map_err(EmissionError::Writer)?;
            }
            let root_physical = base.resolve(root_group_addr)?;
            writer
                .put_zeros(writer.remaining_to(root_physical)?.to_usize()?)
                .map_err(EmissionError::Writer)?;

            // Root group object header and dense blob.
            let tables = LinkTables {
                all_ds: &all_ds,
                committed: &committed,
                groups: &groups,
                ds_addrs: &ds_oh_addrs2,
                committed_addrs: &committed_addrs,
                group_addrs: &group_addrs2,
            };
            let root_links = tables.links(
                &root_ds_indices,
                &root_committed_indices,
                &root_group_indices,
                &root_link_order,
                self.root_link_creation_order,
            );
            let root_link_info = self.root_link_creation_order.group_link_info(
                widths.offsets,
                root_links.len(),
                root_link_image.as_ref().map(|image| &image.info),
            );
            let root_oh = build_group_oh(
                widths,
                &root_links,
                &root_attrs,
                root_dense_blob.as_ref().map(|b| &b.attribute_info),
                Some(&root_link_info),
                self.root_link_phase_change.group_info(),
            )?;
            if root_oh.len() != root_oh_size {
                return Err(FormatError::Internal(
                    "the root group header differs from its reserved length".into(),
                )
                .into());
            }
            put_at(writer, base, root_group_addr, &root_oh)?;
            put_optional_at(
                writer,
                base,
                dense_spans.root,
                root_dense_blob.as_ref().map(|blob| blob.blob.as_slice()),
            )?;
            put_optional_at(
                writer,
                base,
                root_link_span.map(|(address, _)| address),
                root_link_image.as_ref().map(|image| image.bytes.as_slice()),
            )?;
            // Group object headers and dense blobs.
            for (gi, g) in groups.iter().enumerate() {
                let links = tables.links(
                    &g.ds_indices,
                    &g.committed_indices,
                    &g.sub_group_indices,
                    &g.link_order,
                    g.link_creation_order,
                );
                let link_info = g.link_creation_order.group_link_info(
                    widths.offsets,
                    links.len(),
                    group_link_images[gi].as_ref().map(|image| &image.info),
                );
                let oh = build_group_oh(
                    widths,
                    &links,
                    &g.attrs,
                    group_dense_blobs[gi].as_ref().map(|b| &b.attribute_info),
                    Some(&link_info),
                    g.link_phase_change.group_info(),
                )?;
                if oh.len() != group_oh_sizes[gi] {
                    return Err(FormatError::Internal(
                        "a group header differs from its reserved length".into(),
                    )
                    .into());
                }
                put_at(writer, base, group_addrs2[gi], &oh)?;
                put_optional_at(
                    writer,
                    base,
                    dense_spans.groups[gi],
                    group_dense_blobs[gi]
                        .as_ref()
                        .map(|blob| blob.blob.as_slice()),
                )?;
                put_optional_at(
                    writer,
                    base,
                    group_link_spans[gi].map(|(address, _)| address),
                    group_link_images[gi]
                        .as_ref()
                        .map(|image| image.bytes.as_slice()),
                )?;
            }
            // Committed datatype object headers, at the addresses their references store.
            for (&address, oh) in committed_addrs.iter().zip(&committed_oh) {
                put_at(writer, base, address, oh)?;
            }
            // Dataset object headers and dense blobs.
            for (i, oh) in ds_oh_bytes.iter().enumerate() {
                put_at(writer, base, ds_oh_addrs2[i], oh)?;
                put_optional_at(
                    writer,
                    base,
                    dense_spans.datasets[i],
                    ds_dense_blobs[i].as_ref().map(|blob| blob.blob.as_slice()),
                )?;
            }
            for (index, array) in &arrays {
                ds_layouts[*index]
                    .data
                    .emit_array_at(writer, base, &array.addresses)?;
            }
            let mut tail = core::iter::once((ext_addr, real_ext_oh.as_slice()))
                .chain(managers.iter().flatten().flat_map(EncodedManager::blocks))
                .map(|(address, bytes)| {
                    Reservation::new(base, address, ByteLength::new(bytes.len().to_u64()), bytes)
                });
            Emission::new([&mut tail]).emit(writer, base.resolve(meta_end)?, |writer, bytes| {
                writer.put(bytes).map_err(EmissionError::Writer)
            })?;
            debug_assert_eq!(writer.position(), base.resolve(meta_end)?);

            // Raw data region: metadata page tail, then small data, DRAW tail,
            // large runs (with their fragments), padded to the page-aligned EOA.
            writer
                .put_zeros(
                    raw_start
                        .checked_distance_from(meta_end)
                        .ok_or_else(|| {
                            FormatError::Internal("raw data begins before metadata ends".into())
                        })?
                        .to_usize()?,
                )
                .map_err(EmissionError::Writer)?;
            for &i in &small_indices {
                let at = base.resolve(ds_layouts[i].data_addr)?;
                debug_assert_eq!(writer.position(), at);
                ds_layouts[i]
                    .data
                    .emit_payload(writer, &all_ds[i].storage)?;
            }
            if small_raw_total > 0 {
                writer
                    .put_zeros(
                        ((page_size.get() - small_raw_end.get() % page_size.get())
                            % page_size.get())
                        .to_usize()?,
                    )
                    .map_err(EmissionError::Writer)?;
            }
            for &i in &large_indices {
                let gap = writer.remaining_to(base.resolve(ds_layouts[i].data_addr)?)?;
                writer
                    .put_zeros(gap.to_usize()?)
                    .map_err(EmissionError::Writer)?;
                ds_layouts[i]
                    .data
                    .emit_payload(writer, &all_ds[i].storage)?;
                let end_rel = base.relative(writer.position())?.get();
                writer
                    .put_zeros(
                        ((page_size.get() - end_rel % page_size.get()) % page_size.get())
                            .to_usize()?,
                    )
                    .map_err(EmissionError::Writer)?;
            }
            let final_pad = writer.remaining_to(eof_addr2)?;
            writer
                .put_zeros(final_pad.to_usize()?)
                .map_err(EmissionError::Writer)?;
            debug_assert_eq!(writer.position(), eof_addr2);
            return Ok(());
        }

        let mut ds_layouts: Vec<DsLayout<'_>> = Vec::with_capacity(all_ds.len());
        for (i, d) in all_ds.iter_mut().enumerate() {
            if is_chunked[i] {
                let span = ds_data_measures[i]
                    .reserve(&mut allocation)?
                    .ok_or_else(|| {
                        FormatError::Internal("chunk data allocation is absent".into())
                    })?;
                let data_address = span.address;
                let built = d.build_chunked(
                    data_address,
                    chunk_sets[i].as_ref(),
                    &ds_data_measures[i],
                    ds_data_measures[i].array_address(data_address)?,
                )?;
                if ByteLength::new(built.data.len()) != ds_data_measures[i].length()? {
                    return Err(FormatError::Internal(
                        "chunk data differs from its allocation".into(),
                    )
                    .into());
                }
                ds_layouts.push(DsLayout {
                    data: built.data,
                    data_addr: data_address,
                    chunked_msgs: Some((built.layout, built.pipeline_message)),
                });
            } else {
                let data = d.contiguous_data();
                let addr = layout::DataMeasure::new(
                    ByteLength::new(data.len()),
                    layout::DataKind::Contiguous,
                )
                .reserve(&mut allocation)?
                .map_or(UNDEF_ADDRESS, |span| span.address);
                ds_layouts.push(DsLayout {
                    data,
                    data_addr: addr,
                    chunked_msgs: None,
                });
            }
        }

        // Reserve the remaining global heaps as raw allocations and patch their references.
        // Reserve the shared attribute collections, then dataset-element collections. With
        // aggregation enabled, retain every address for emission.
        let has_vl = !attr_collections.is_empty()
            || all_ds.iter().any(|d| d.storage.has_staged_vl_references());

        let gcol_start = allocation.end();
        if has_vl {
            let addrs = place_collections(
                &attr_collections,
                &mut allocation,
                &mut aggregate_collection_addresses,
                aggregated,
            )?;
            patch_shared_vl_refs(widths.offsets, &vl_root, &mut root_attrs, &addrs)?;
            for (gi, patches) in grp_vl.iter().enumerate() {
                patch_shared_vl_refs(widths.offsets, patches, &mut groups[gi].attrs, &addrs)?;
            }
            for (di, patches) in ds_vl.iter().enumerate() {
                patch_shared_vl_refs(widths.offsets, patches, &mut all_ds[di].attrs, &addrs)?;
            }
            for (i, d) in all_ds.iter_mut().enumerate() {
                if let Some(collections) = d.storage.staged_vl_collections() {
                    if !matches!(ds_layouts[i].data, DsData::InMemory { .. }) {
                        return Err(preparation::vl_element_bytes_absent(d.name.as_str()).into());
                    }
                    let addrs = place_collections(
                        collections,
                        &mut allocation,
                        &mut aggregate_collection_addresses,
                        aggregated,
                    )?;
                    d.storage.resolve_vl_references(widths.offsets, &addrs)?;
                    #[cfg(feature = "provenance")]
                    if d.storage.elements_resolved()
                        && let Some(hash) = d.pending_hash.take()
                    {
                        hash.complete(&mut d.attrs, d.storage.resolved_bytes()?)?;
                    }
                }
            }
        }

        let (
            dense_spans,
            DenseBlobs {
                root: root_dense_blob,
                groups: group_dense_blobs,
                datasets: ds_dense_blobs,
            },
        ) = dense_reservations.build(&root_attrs, &groups, &all_ds)?;

        // Build dataset object headers once attributes are patched. Only the header bytes
        // are kept here. Each dataset's data is emitted directly from
        // `ds_layouts` in the assembly loop (a streamed dataset has no data
        // bytes to keep at all).
        let ds_oh_bytes2 = build_ds_ohs(
            widths,
            &all_ds,
            &ds_layouts,
            &ds_dense_blobs,
            &ds_header_nil_paddings,
            libver,
        )?;

        let actual_ds_oh_sizes2: Vec<usize> = ds_oh_bytes2.iter().map(Vec::len).collect();
        debug_assert_eq!(actual_ds_oh_sizes, actual_ds_oh_sizes2);

        // Reserve the superblock extension as metadata after reserving the global heaps.
        // Its stored address can lie in an earlier aggregate window.
        let ext_len = ext_oh
            .as_ref()
            .map(|bytes| ByteLength::new(bytes.len().to_u64()));
        let layout::ClassicLayout {
            extension,
            end: cursor2,
            manager,
        } = layout::ClassicLayout::finish(allocation, ext_len, nonpaged_persist.is_some())?;
        let ext_addr = extension.map(|layout::Allocation { address, length: _ }| address);

        // `eof_address` is absolute file size (includes userblock + GCOLs + ext)
        let base = BaseAddress::new(ub as u64);
        let eof_addr2 = base.resolve(cursor2)?;

        let superblock = write::Superblock::from_fields(
            superblock_layout,
            superblock_status(libver),
            base,
            ext_addr,
            eof_addr2,
            root_group_addr,
        )?;

        // Buffered writers reserve the complete output capacity. Streaming writers ignore the hint.
        writer.reserve(ByteLength::new(eof_addr2.get()))?;

        // Userblock: the caller's header bytes, then zeros.
        Self::put_userblock(writer, ub, &self.userblock_content)?;
        put_superblock(writer, &superblock)?;

        /// Identifies borrowed bytes or a deferred dataset or group serialization.
        enum FileData<'a> {
            Bytes(&'a [u8]),
            Dataset(usize),
            Group(usize),
        }

        let early_count = early_gcol
            .iter()
            .map(|&i| {
                all_ds[i]
                    .storage
                    .heap_collections()
                    .expect("early_gcol only holds datasets with heap collections")
                    .len()
            })
            .sum::<usize>();
        let (early_addresses, late_addresses) =
            aggregate_collection_addresses.split_at(if aggregated { early_count } else { 0 });
        let mut early_addresses = early_addresses.iter();
        let mut late_addresses = late_addresses.iter();
        let mut early_collections = early_gcol
            .iter()
            .flat_map(|&i| {
                all_ds[i]
                    .storage
                    .heap_collections()
                    .expect("early_gcol only holds datasets with heap collections")
                    .iter()
            })
            .scan(
                RelativeAddress::new(superblock_size as u64),
                |cursor, collection| {
                    Some(
                        (if aggregated {
                            early_addresses.next().copied().ok_or_else(|| {
                                FormatError::Internal("global heap placement is absent".into())
                            })
                        } else {
                            advance(cursor, collection.len() as u64)
                        })
                        .and_then(|address| {
                            Reservation::new(
                                base,
                                address,
                                ByteLength::new(collection.len() as u64),
                                FileData::Bytes(collection),
                            )
                        }),
                    )
                },
            );
        let attribute_collections = attr_collections.iter();
        let late_collections = all_ds
            .iter()
            .enumerate()
            .filter(|(i, _)| !early_gcol.contains(i))
            .filter_map(|(_, d)| d.storage.heap_collections())
            .flatten();
        let mut late_collections =
            attribute_collections
                .chain(late_collections)
                .scan(gcol_start, |cursor, collection| {
                    Some(
                        (if aggregated {
                            late_addresses.next().copied().ok_or_else(|| {
                                FormatError::Internal("global heap placement is absent".into())
                            })
                        } else {
                            advance(cursor, collection.len() as u64)
                        })
                        .and_then(|address| {
                            Reservation::new(
                                base,
                                address,
                                ByteLength::new(collection.len() as u64),
                                FileData::Bytes(collection),
                            )
                        }),
                    )
                });

        let tables = LinkTables {
            all_ds: &all_ds,
            committed: &committed,
            groups: &groups,
            ds_addrs: &ds_oh_addrs2,
            committed_addrs: &committed_addrs,
            group_addrs: &group_addrs2,
        };
        let root_links = tables.links(
            &root_ds_indices,
            &root_committed_indices,
            &root_group_indices,
            &root_link_order,
            self.root_link_creation_order,
        );
        let root_link_info = self.root_link_creation_order.group_link_info(
            widths.offsets,
            root_links.len(),
            root_link_image.as_ref().map(|image| &image.info),
        );
        let root_oh = build_group_oh(
            widths,
            &root_links,
            &root_attrs,
            root_dense_blob.as_ref().map(|b| &b.attribute_info),
            Some(&root_link_info),
            self.root_link_phase_change.group_info(),
        )?;
        if root_oh.len() != root_oh_size {
            return Err(FormatError::Internal(
                "the root group header differs from its reserved length".into(),
            )
            .into());
        }
        let mut root_header = core::iter::once(Reservation::new(
            base,
            root_group_addr,
            ByteLength::new(root_oh.len() as u64),
            FileData::Bytes(&root_oh),
        ));
        let mut group_headers = group_addrs2.iter().enumerate().map(|(gi, &address)| {
            Reservation::new(
                base,
                address,
                ByteLength::new(group_oh_sizes[gi] as u64),
                FileData::Group(gi),
            )
        });
        let mut committed_headers =
            committed_addrs
                .iter()
                .zip(&committed_oh)
                .map(|(&address, oh)| {
                    Reservation::new(
                        base,
                        address,
                        ByteLength::new(oh.len() as u64),
                        FileData::Bytes(oh),
                    )
                });
        let mut dataset_headers = ds_oh_addrs2
            .iter()
            .zip(&ds_oh_bytes2)
            .map(|(&address, oh)| {
                Reservation::new(
                    base,
                    address,
                    ByteLength::new(oh.len() as u64),
                    FileData::Bytes(oh),
                )
            });
        let mut dense_blobs = dense_spans
            .root
            .iter()
            .chain(dense_spans.groups.iter().flatten())
            .chain(dense_spans.datasets.iter().flatten())
            .zip(
                root_dense_blob
                    .iter()
                    .chain(group_dense_blobs.iter().flatten())
                    .chain(ds_dense_blobs.iter().flatten()),
            )
            .map(|(span, blob)| {
                Reservation::new(
                    base,
                    *span,
                    ByteLength::new(blob.blob.len() as u64),
                    FileData::Bytes(&blob.blob),
                )
            });
        let mut link_blobs = root_link_span
            .iter()
            .chain(group_link_spans.iter().flatten())
            .zip(
                root_link_image
                    .iter()
                    .chain(group_link_images.iter().flatten()),
            )
            .map(|(span, image)| {
                Reservation::new(
                    base,
                    span.0,
                    ByteLength::new(image.bytes.len().to_u64()),
                    FileData::Bytes(&image.bytes),
                )
            });
        let mut dataset_regions = ds_layouts
            .iter()
            .enumerate()
            .filter(|(_, layout)| layout.data.len() != 0)
            .map(|(i, layout)| {
                Reservation::new(
                    base,
                    layout.data_addr,
                    ByteLength::new(layout.data.len()),
                    FileData::Dataset(i),
                )
            });

        // Replace the placeholder with the manager address and final EOA. The message has
        // the same length with or without a manager.
        let real_ext_oh = match (&ext_oh, nonpaged_persist) {
            (Some(_), Some(settings)) => {
                let info = match &manager {
                    Some(manager) => file_space_info::persistent_single_manager(
                        widths.offsets,
                        settings.strategy(),
                        settings.threshold_length(),
                        settings.page_size(),
                        manager.header_address,
                        cursor2,
                    ),
                    None => file_space_info::persistent_empty(
                        widths.offsets,
                        settings.strategy(),
                        settings.threshold_length(),
                        settings.page_size(),
                        cursor2,
                    ),
                };
                Some(file_space_extension_oh(widths, &info)?)
            }
            (other, _) => other.clone(),
        };
        debug_assert_eq!(
            real_ext_oh
                .as_ref()
                .map(|bytes| ByteLength::new(bytes.len().to_u64())),
            ext_len,
            "rebuilt extension header length must match the reserved length"
        );
        let mut extension = match (real_ext_oh.as_ref(), ext_addr) {
            (Some(bytes), Some(address)) => Some(Reservation::new(
                base,
                address,
                ByteLength::new(bytes.len() as u64),
                FileData::Bytes(bytes),
            )),
            (None, None) => None,
            _ => {
                return Err(FormatError::Internal(
                    "a superblock extension has no output reservation".into(),
                )
                .into());
            }
        }
        .into_iter();
        // Under direct placement, supply each source in ascending physical order. With aggregation
        // enabled, a small reservation can precede a large one already placed outside its window,
        // so sort the reservations before emission.
        let mut manager_blocks =
            manager
                .iter()
                .flat_map(EncodedManager::blocks)
                .map(|(address, bytes)| {
                    Reservation::new(
                        base,
                        address,
                        ByteLength::new(bytes.len() as u64),
                        FileData::Bytes(bytes),
                    )
                });
        let sources: [&mut dyn Iterator<Item = Result<Reservation<FileData<'_>>, FormatError>>;
            11] = [
            &mut early_collections,
            &mut root_header,
            &mut group_headers,
            &mut committed_headers,
            &mut dataset_headers,
            &mut dense_blobs,
            &mut link_blobs,
            &mut dataset_regions,
            &mut late_collections,
            &mut extension,
            &mut manager_blocks,
        ];
        let emit = |writer: &mut W, emission| match emission {
            FileData::Bytes(bytes) => writer.put(bytes).map_err(EmissionError::Writer),
            FileData::Group(gi) => {
                let g = &groups[gi];
                let links = tables.links(
                    &g.ds_indices,
                    &g.committed_indices,
                    &g.sub_group_indices,
                    &g.link_order,
                    g.link_creation_order,
                );
                let link_info = g.link_creation_order.group_link_info(
                    widths.offsets,
                    links.len(),
                    group_link_images[gi].as_ref().map(|image| &image.info),
                );
                let oh = build_group_oh(
                    widths,
                    &links,
                    &g.attrs,
                    group_dense_blobs[gi].as_ref().map(|b| &b.attribute_info),
                    Some(&link_info),
                    g.link_phase_change.group_info(),
                )?;
                if oh.len() != group_oh_sizes[gi] {
                    return Err(FormatError::Internal(
                        "a group header differs from its reserved length".into(),
                    )
                    .into());
                }
                writer.put(&oh).map_err(EmissionError::Writer)
            }
            FileData::Dataset(i) => ds_layouts[i].data.emit(writer, base, &all_ds[i].storage),
        };
        if aggregated {
            let count = aggregate_collection_addresses.len()
                + 1
                + group_addrs2.len()
                + committed_addrs.len()
                + ds_oh_addrs2.len()
                + usize::from(dense_spans.root.is_some())
                + dense_spans.groups.iter().flatten().count()
                + dense_spans.datasets.iter().flatten().count()
                + usize::from(root_link_span.is_some())
                + group_link_spans.iter().flatten().count()
                + ds_layouts
                    .iter()
                    .filter(|layout| layout.data.len() != 0)
                    .count()
                + usize::from(real_ext_oh.is_some())
                + 2 * usize::from(manager.is_some());
            let mut reservations = Vec::with_capacity(count);
            for reservation in sources.into_iter().flatten() {
                reservations.push(reservation?);
            }
            reservations.sort_unstable_by_key(Reservation::start);
            Emission::new([&mut reservations.into_iter().map(Ok)]).emit(writer, eof_addr2, emit)?;
        } else {
            Emission::new(sources).emit(writer, eof_addr2, emit)?;
        }

        Ok(())
    }
}

impl fmt::Debug for FileWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileBuilder")
            .field("datasets", &self.root_datasets.len())
            .field("groups", &self.groups.len())
            .field("named_datatypes", &self.root_committed.len())
            .field("attributes", &self.root_attrs.len())
            .field("userblock_size", &self.userblock_size)
            .field("libver_bounds", &self.libver_bounds)
            .field("file_space_settings", &self.file_space_settings)
            .finish_non_exhaustive()
    }
}

/// Returns the File Space Info message used to size the superblock extension.
///
/// Persistent manager addresses and the end of allocation are undefined until
/// placement is complete.
fn file_space_placeholder(widths: FormatWidths, settings: FileSpaceSettings) -> FileSpaceInfo {
    if settings.persist() {
        file_space_info::persistent_placeholder(
            settings.strategy(),
            settings.threshold_length(),
            settings.page_size(),
        )
    } else {
        file_space_info::non_persistent(
            widths.offsets,
            settings.strategy(),
            settings.threshold_length(),
            settings.page_size(),
        )
    }
}

/// Serializes the object header of the superblock extension, with `info` as its one message.
///
/// # Errors
///
/// Returns [`FormatError::LengthTooLarge`] or [`FormatError::AddressTooLarge`] if a value of
/// `info` does not fit its field at the writer's widths.
fn file_space_extension_oh(
    widths: FormatWidths,
    info: &FileSpaceInfo,
) -> Result<Vec<u8>, FormatError> {
    let mut oh = ObjectHeaderWriter::new();
    // The flags libhdf5 writes for this message (`H5Fsuper.c`,
    // HDF5 2.2.0). Neither must-understand bit is among them, so an older reader
    // still opens the file.
    oh.append_message(
        write::FileSpaceInfo::new(widths, info)?,
        MessageFlags::FORBID_SHARING | MessageFlags::MARK_IF_UNKNOWN,
        0,
    )?;
    oh.serialize()
}

fn require_unique_link_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), FormatError> {
    let mut names = names.into_iter();
    let Some(first) = names.next() else {
        return Ok(());
    };
    let Some(second) = names.next() else {
        return Ok(());
    };
    if first == second {
        return Err(FormatError::DuplicateLinkName(second.to_owned()));
    }
    let Some(third) = names.next() else {
        return Ok(());
    };
    let mut seen = BTreeSet::from([first, second]);
    for name in core::iter::once(third).chain(names) {
        if !seen.insert(name) {
            return Err(FormatError::DuplicateLinkName(name.to_owned()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

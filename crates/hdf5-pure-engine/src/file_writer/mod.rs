//! HDF5 file creation with compact or dense group links and attributes.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::iter;
use core::ops::{Index, Range};
use core::slice;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::FileSpaceSettingsExt as _;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::__private::SuperblockStatus;
#[cfg(test)]
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::LengthWidth;
#[cfg(test)]
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SoftLink;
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
#[cfg(test)]
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkStorageError;
#[cfg(test)]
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
use hdf5_pure_format::__private::OwnedLinkTarget;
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
use crate::object_path::{ObjectPathBuf, PathComponentBuf};
use crate::type_builders::{
    self, ChildLink, ChildLinkOrder, CommittedDatatype, DatasetBuilder, GroupContents,
    GroupLinkExtras, SharedHeapCollections, StagedSymbolicLink, StagedSymbolicTarget,
};
#[cfg(test)]
use crate::type_builders::{DatasetBuilderExt as _, GroupBuilder, GroupBuilderExt as _};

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

/// Builds a contiguous dataset's object header with `layout`.
///
/// # Errors
///
/// Returns the same serialization errors as [`build_chunked_dataset_oh`].
pub(crate) fn build_dataset_oh(
    dt: &Datatype,
    dt_location: &DatatypeLocation,
    ds: &Dataspace,
    layout: write::DataLayout<'_>,
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    fill_time: FillTime,
    fill: Option<&[u8]>,
    header: HeaderOptions<'_>,
) -> Result<Vec<u8>, FormatError> {
    let records = DatasetHeaderRecords::new(dt, dt_location, ds, fill_time, fill, header.widths)?;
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
#[cfg(test)]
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

fn build_group_oh_from_links(
    widths: FormatWidths,
    links: &[GroupLink<'_>],
    attrs: &[AttributeMessage],
    attr_info: Option<&AttributeInfoMessage>,
    link_info: &LinkInfoMessage,
    group_info: GroupInfo,
) -> Result<Vec<u8>, FormatError> {
    group_header(
        links.iter().map(|link| link.encoding(widths.offsets)),
        attrs,
        attr_info,
        link_info,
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
/// length differs from the reservation. Propagates errors from [`dense_group_links_plan`] and
/// [`DenseLinkPlan::serialize`].
fn dense_links_image(
    widths: FormatWidths,
    links: &[GroupLink<'_>],
    (address, reserved): (RelativeAddress, ByteLength),
    phase_change: GroupPhaseChange,
    creation_order: CreationOrder,
) -> Result<DenseLinkImage, FormatError> {
    let plan = dense_group_links_plan(widths, links, phase_change, creation_order)?
        .ok_or_else(|| FormatError::Internal("a reserved dense group has compact links".into()))?;
    let image = plan.serialize(address).map_err(dense_link_error)?;
    if ByteLength::new(image.bytes.len().to_u64()) != reserved {
        return Err(FormatError::Internal(
            "dense group link emission differs from its reserved length".into(),
        ));
    }
    Ok(image)
}

#[cfg(test)]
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
    dense_links_plan_from_owned(widths, links, creation_order)
}

fn dense_group_links_plan(
    widths: FormatWidths,
    links: &[GroupLink<'_>],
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
        .map(GroupLink::to_owned_link)
        .collect::<Result<Vec<_>, _>>()?;
    dense_links_plan_from_owned(widths, links, creation_order)
}

fn dense_links_plan_from_owned(
    widths: FormatWidths,
    links: Vec<OwnedLink>,
    creation_order: CreationOrder,
) -> Result<Option<DenseLinkPlan>, FormatError> {
    let storage = GroupLinkStorage::new(
        &creation_order.compact_link_info(widths.offsets, links.len()),
        links,
    )
    .map_err(link_storage_error)?;
    DenseLinkPlan::new(&storage, widths.lengths)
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
        error @ (LinkStorageError::CreationOrderCounter { .. }
        | LinkStorageError::CreationOrderCounterRange { .. }
        | LinkStorageError::CreationOrderExhausted
        | LinkStorageError::CreationOrderPresence
        | LinkStorageError::DuplicateCreationOrder(_)
        | LinkStorageError::ExternalValue
        | LinkStorageError::ExternalVersionFlags(_)
        | LinkStorageError::Flags(_)
        | LinkStorageError::IndexingWithoutTracking
        | LinkStorageError::InvalidTarget
        | LinkStorageError::LengthOverflow
        | LinkStorageError::NotHardLink
        | LinkStorageError::StorageAddresses
        | LinkStorageError::TargetLength(_)
        | LinkStorageError::TrailingBytes
        | LinkStorageError::UndefinedAddress) => {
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
/// Returns [`FormatError::InvalidLinkName`] if `name` is empty, is `.`, or contains `/` or a
/// NUL byte.
fn link_name(name: String) -> Result<PathComponentBuf, FormatError> {
    match PathComponentBuf::new(&name) {
        Some(link_name) => Ok(link_name),
        None => Err(FormatError::InvalidLinkName(name)),
    }
}

/// Returns a hard Link message that binds `name` to the object header at `addr`, with no creation
/// index.
#[cfg(test)]
pub(crate) fn make_link(name: &str, addr: RelativeAddress) -> LinkMessage {
    LinkMessage {
        name: name.to_owned(),
        link_target: LinkTarget::Hard {
            object_header_address: addr,
        },
        creation_order: None,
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
    root: GroupContents,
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
            root: GroupContents::default(),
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
        self.root
            .set_link_phase_change(properties.root_group_link_phase_change());
        self.root
            .set_link_creation_order(properties.root_group_link_creation_order());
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

    pub(crate) fn root_mut(&mut self) -> &mut GroupContents {
        &mut self.root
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

        let mut all_ds: Vec<PreparedDataset> = Vec::new();
        let mut subgroups: Vec<GrpFlat> = Vec::new();
        let mut committed: Vec<CtFlat> = Vec::new();

        let mut subgroup_vl: Vec<Vec<VlPatch>> = Vec::new();
        let mut ds_vl: Vec<Vec<VlPatch>> = Vec::new();
        // A collection takes at least 4096 bytes, so the strings of every attribute in the file
        // share collections, as libhdf5 shares them across objects.
        let mut attr_heap = SharedHeapCollections::new();

        let (root_group, root_vl) = flatten_group(
            widths,
            None,
            self.root,
            &mut all_ds,
            &mut subgroups,
            &mut committed,
            &mut subgroup_vl,
            &mut ds_vl,
            &mut attr_heap,
        )?;
        let mut groups = GroupTable::new(root_group, subgroups);
        let grp_vl = GroupTable::new(root_vl, subgroup_vl);
        let attr_collections = attr_heap.finish()?;
        attribute_request::validate_collections(widths, &attr_collections)?;

        target.require_datatypes(
            all_ds
                .iter()
                .map(PreparedDataset::datatype)
                .chain(committed.iter().map(|datatype| &datatype.dt))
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
                groups: &GroupTable<GrpFlat>,
                committed: &[CtFlat],
                out: &mut BTreeMap<ObjectPathBuf, usize>,
            ) -> Result<(), FormatError> {
                for &ci in &groups[gi].committed_indices {
                    out.insert(prefix.join(&committed[ci].name), ci);
                }
                for &sgi in &groups[gi].sub_group_indices {
                    walk(
                        &prefix.join(groups[sgi].link_name()?),
                        sgi,
                        groups,
                        committed,
                        out,
                    )?;
                }
                Ok(())
            }
            let mut out = BTreeMap::new();
            walk(
                &ObjectPathBuf::root(),
                ROOT_GROUP_INDEX,
                &groups,
                &committed,
                &mut out,
            )?;
            out
        };

        let mut committed_bodies = committed
            .iter()
            .map(|ct| {
                attribute_request::require_reference_width(widths, &ct.dt)?;
                Ok((write::Datatype::new(&ct.dt, widths.offsets)?, 1))
            })
            .collect::<Result<Vec<_>, FormatError>>()?;

        for g in &groups {
            for (index, target) in &g.attr_committed_datatype_targets {
                let attr = &g.attrs[*index];
                register_committed_use(
                    &mut committed_bodies,
                    &committed_by_path,
                    target,
                    &attr.datatype,
                    || g.committed_mismatch_user(&attr.name),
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

        // Addresses the sizing pass uses. A link's byte length does not depend on
        // the address it carries, so zeros give the real header size.
        let dummy_ds_addrs = vec![RelativeAddress::new(0); all_ds.len()];
        let dummy_ct_addrs = vec![RelativeAddress::new(0); committed.len()];
        let dummy_grp_addrs = GroupTable::new(
            RelativeAddress::new(0),
            vec![RelativeAddress::new(0); groups.subgroup_count()],
        );

        let group_dense =
            groups.try_map_ref(|_, g| needs_dense_attrs_with_widths(widths, &g.attrs))?;
        let ds_dense: Vec<bool> = all_ds
            .iter()
            .map(|d| needs_dense_attrs_with_widths(widths, &d.attrs))
            .collect::<Result<_, _>>()?;

        let group_dense_plans = groups.try_map_ref(|gi, group| {
            prepare_dense(widths, &group.attrs, group_dense[gi], &grp_vl[gi], None)
        })?;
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
            for (group, patches) in groups.iter_mut().zip(&grp_vl) {
                patch_shared_vl_refs(widths.offsets, patches, &mut group.attrs, &addrs)?;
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
        let (group_oh_sizes, group_link_lens) = groups.try_unzip_pair(|gi, g| {
            let dummy_links = dummy_tables.links(g)?;
            let link_plan = dense_group_links_plan(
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
            let link_len = link_plan
                .as_ref()
                .map(|plan| plan.serialized_len().to_usize())
                .transpose()?;
            let attr_info = group_dense_plans[gi]
                .as_ref()
                .map(|plan| plan.attribute_info_for_heap(DUMMY_DENSE_BASE))
                .transpose()?;
            let oh = build_group_oh_from_links(
                widths,
                &dummy_links,
                &g.attrs,
                attr_info.as_ref(),
                &link_info,
                g.link_phase_change.group_info(),
            )?;
            Ok::<_, FormatError>((oh.len(), link_len))
        })?;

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
        let GroupTriple(group_addrs2, group_dense_spans, group_link_spans) = group_dense_plans
            .try_unzip_triple(|gi, dense| {
                let (header, _, attributes, links) = reserve(
                    &mut allocation,
                    ByteLength::new(group_oh_sizes[gi].to_u64()),
                    None,
                    dense,
                    group_link_lens[gi].map(|length| ByteLength::new(length.to_u64())),
                )?;
                Ok::<_, FormatError>((header.address, attributes, links))
            })?;
        let root_group_addr = group_addrs2[ROOT_GROUP_INDEX];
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
            groups: group_dense_spans,
            datasets: ds_dense_spans,
        };

        // Resolve path-based references now that all addresses are known.
        if all_ds
            .iter()
            .any(|d| d.storage.reference_targets().is_some())
        {
            fn register_group(
                prefix: &ObjectPathBuf,
                gi: usize,
                groups: &GroupTable<GrpFlat>,
                ds_addrs: &[RelativeAddress],
                grp_addrs: &GroupTable<RelativeAddress>,
                all_ds: &[PreparedDataset],
                map: &mut BTreeMap<ObjectPathBuf, RelativeAddress>,
            ) -> Result<(), FormatError> {
                map.insert(prefix.clone(), grp_addrs[gi]);
                for &di in &groups[gi].ds_indices {
                    map.insert(prefix.join(&all_ds[di].name), ds_addrs[di]);
                }
                for &sgi in &groups[gi].sub_group_indices {
                    register_group(
                        &prefix.join(groups[sgi].link_name()?),
                        sgi,
                        groups,
                        ds_addrs,
                        grp_addrs,
                        all_ds,
                        map,
                    )?;
                }
                Ok(())
            }
            // Build a path->address map for the root group, datasets, groups, and committed datatypes.
            // Root-level datasets: dataset name
            // Group-level datasets: group/dataset (recursive)
            // Groups: group (recursive)
            let mut path_map = BTreeMap::<ObjectPathBuf, RelativeAddress>::new();
            // A committed datatype is an object like any other, so an object
            // reference can point at one. Its path was already computed, above.
            for (path, &ci) in &committed_by_path {
                path_map.insert(path.clone(), committed_addrs[ci]);
            }
            // An object reference can point at the root group, which the map holds
            // under its own path, the one with no components (repack resolves a
            // reference to the source root group to that path).
            register_group(
                &ObjectPathBuf::root(),
                ROOT_GROUP_INDEX,
                &groups,
                &ds_oh_addrs2,
                &group_addrs2,
                &all_ds,
                &mut path_map,
            )?;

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
                    let ci = *committed_by_path.get(path).ok_or_else(|| {
                        FormatError::Internal("a committed datatype has no planned address".into())
                    })?;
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

        let tables = LinkTables {
            all_ds: &all_ds,
            committed: &committed,
            groups: &groups,
            ds_addrs: &ds_oh_addrs2,
            committed_addrs: &committed_addrs,
            group_addrs: &group_addrs2,
        };
        let group_link_images = groups.try_map_ref(|gi, group| {
            group_link_spans[gi]
                .map(|span| {
                    dense_links_image(
                        widths,
                        &tables.links(group)?,
                        span,
                        group.link_phase_change.group_phase_change(),
                        group.link_creation_order,
                    )
                })
                .transpose()
        })?;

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
                    groups: group_dense_blobs,
                    datasets: ds_dense_blobs,
                },
            ) = dense_reservations.build(&groups, &all_ds)?;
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
                ext_oh.clone().ok_or_else(|| {
                    FormatError::Internal("a paged file has no superblock extension".into())
                })?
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

            let collections = iter::once(attr_collections.as_slice())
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

            // Group object headers and dense blobs.
            let tables = LinkTables {
                all_ds: &all_ds,
                committed: &committed,
                groups: &groups,
                ds_addrs: &ds_oh_addrs2,
                committed_addrs: &committed_addrs,
                group_addrs: &group_addrs2,
            };
            for (gi, g) in groups.iter().enumerate() {
                let oh = build_flat_group_oh(
                    widths,
                    &tables,
                    g,
                    group_dense_blobs[gi].as_ref().map(|b| &b.attribute_info),
                    group_link_images[gi].as_ref().map(|image| &image.info),
                    group_oh_sizes[gi],
                )?;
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
            let mut tail = iter::once((ext_addr, real_ext_oh.as_slice()))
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
            for (group, patches) in groups.iter_mut().zip(&grp_vl) {
                patch_shared_vl_refs(widths.offsets, patches, &mut group.attrs, &addrs)?;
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
                groups: group_dense_blobs,
                datasets: ds_dense_blobs,
            },
        ) = dense_reservations.build(&groups, &all_ds)?;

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

        let early_count = early_gcol
            .iter()
            .filter_map(|&i| all_ds[i].storage.heap_collections())
            .map(<[_]>::len)
            .sum::<usize>();
        let (early_addresses, late_addresses) =
            aggregate_collection_addresses.split_at(if aggregated { early_count } else { 0 });
        let mut early_addresses = early_addresses.iter();
        let mut late_addresses = late_addresses.iter();
        let mut early_collections = early_gcol
            .iter()
            .filter_map(|&i| all_ds[i].storage.heap_collections())
            .flatten()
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
            .groups
            .iter()
            .flatten()
            .chain(dense_spans.datasets.iter().flatten())
            .zip(
                group_dense_blobs
                    .iter()
                    .flatten()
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
        let mut link_blobs = group_link_spans
            .iter()
            .flatten()
            .zip(group_link_images.iter().flatten())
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
            10] = [
            &mut early_collections,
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
                let oh = build_flat_group_oh(
                    widths,
                    &tables,
                    &groups[gi],
                    group_dense_blobs[gi].as_ref().map(|b| &b.attribute_info),
                    group_link_images[gi].as_ref().map(|image| &image.info),
                    group_oh_sizes[gi],
                )?;
                writer.put(&oh).map_err(EmissionError::Writer)
            }
            FileData::Dataset(i) => ds_layouts[i].data.emit(writer, base, &all_ds[i].storage),
        };
        if aggregated {
            let count = aggregate_collection_addresses.len()
                + group_addrs2.len()
                + committed_addrs.len()
                + ds_oh_addrs2.len()
                + dense_spans.groups.iter().flatten().count()
                + dense_spans.datasets.iter().flatten().count()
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
        let mut debug = f.debug_struct("FileBuilder");
        self.root.format_debug_fields(&mut debug);
        debug
            .field("userblock_size", &self.userblock_size)
            .field("libver_bounds", &self.libver_bounds)
            .field("file_space_settings", &self.file_space_settings)
            .finish_non_exhaustive()
    }
}

struct GroupTable<T> {
    root: T,
    subgroups: Vec<T>,
}

impl<T> GroupTable<T> {
    fn new(root: T, subgroups: Vec<T>) -> Self {
        Self { root, subgroups }
    }

    fn iter_mut(&mut self) -> iter::Chain<iter::Once<&mut T>, slice::IterMut<'_, T>> {
        iter::once(&mut self.root).chain(self.subgroups.iter_mut())
    }

    fn len(&self) -> usize {
        1 + self.subgroups.len()
    }

    fn subgroup_count(&self) -> usize {
        self.subgroups.len()
    }

    fn iter(&self) -> iter::Chain<iter::Once<&T>, slice::Iter<'_, T>> {
        iter::once(&self.root).chain(self.subgroups.iter())
    }

    fn try_map_ref<U, E>(
        &self,
        mut f: impl FnMut(usize, &T) -> Result<U, E>,
    ) -> Result<GroupTable<U>, E> {
        let root = f(ROOT_GROUP_INDEX, &self.root)?;
        let mut subgroups = Vec::with_capacity(self.subgroups.len());
        for (index, item) in self.subgroups.iter().enumerate() {
            subgroups.push(f(index + 1, item)?);
        }
        Ok(GroupTable { root, subgroups })
    }

    fn try_unzip_pair<A, B, E>(
        &self,
        mut f: impl FnMut(usize, &T) -> Result<(A, B), E>,
    ) -> Result<(GroupTable<A>, GroupTable<B>), E> {
        let (root_a, root_b) = f(ROOT_GROUP_INDEX, &self.root)?;
        let mut sub_a = Vec::with_capacity(self.subgroups.len());
        let mut sub_b = Vec::with_capacity(self.subgroups.len());
        for (index, item) in self.subgroups.iter().enumerate() {
            let (a, b) = f(index + 1, item)?;
            sub_a.push(a);
            sub_b.push(b);
        }
        Ok((
            GroupTable {
                root: root_a,
                subgroups: sub_a,
            },
            GroupTable {
                root: root_b,
                subgroups: sub_b,
            },
        ))
    }

    fn try_unzip_pair_owned<A, B, E>(
        self,
        mut f: impl FnMut(usize, T) -> Result<(A, B), E>,
    ) -> Result<(GroupTable<A>, GroupTable<B>), E> {
        let (root_a, root_b) = f(ROOT_GROUP_INDEX, self.root)?;
        let mut sub_a = Vec::with_capacity(self.subgroups.len());
        let mut sub_b = Vec::with_capacity(self.subgroups.len());
        for (index, item) in self.subgroups.into_iter().enumerate() {
            let (a, b) = f(index + 1, item)?;
            sub_a.push(a);
            sub_b.push(b);
        }
        Ok((
            GroupTable {
                root: root_a,
                subgroups: sub_a,
            },
            GroupTable {
                root: root_b,
                subgroups: sub_b,
            },
        ))
    }

    fn try_unzip_triple<A, B, C, E>(
        self,
        mut f: impl FnMut(usize, T) -> Result<(A, B, C), E>,
    ) -> Result<GroupTriple<A, B, C>, E> {
        let (root_a, root_b, root_c) = f(ROOT_GROUP_INDEX, self.root)?;
        let mut sub_a = Vec::with_capacity(self.subgroups.len());
        let mut sub_b = Vec::with_capacity(self.subgroups.len());
        let mut sub_c = Vec::with_capacity(self.subgroups.len());
        for (index, item) in self.subgroups.into_iter().enumerate() {
            let (a, b, c) = f(index + 1, item)?;
            sub_a.push(a);
            sub_b.push(b);
            sub_c.push(c);
        }
        Ok(GroupTriple(
            GroupTable {
                root: root_a,
                subgroups: sub_a,
            },
            GroupTable {
                root: root_b,
                subgroups: sub_b,
            },
            GroupTable {
                root: root_c,
                subgroups: sub_c,
            },
        ))
    }
}

impl<T> Index<usize> for GroupTable<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        if index == ROOT_GROUP_INDEX {
            &self.root
        } else {
            &self.subgroups[index - 1]
        }
    }
}

impl<'a, T> IntoIterator for &'a GroupTable<T> {
    type Item = &'a T;
    type IntoIter = iter::Chain<iter::Once<&'a T>, slice::Iter<'a, T>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut GroupTable<T> {
    type Item = &'a mut T;
    type IntoIter = iter::Chain<iter::Once<&'a mut T>, slice::IterMut<'a, T>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

struct GroupTriple<A, B, C>(GroupTable<A>, GroupTable<B>, GroupTable<C>);

const ROOT_GROUP_INDEX: usize = 0;

struct GrpFlat {
    /// Link name in the owning group, or `None` for the root group.
    name: Option<PathComponentBuf>,
    link_phase_change: LinkPhaseChange,
    link_creation_order: CreationOrder,
    attrs: Vec<AttributeMessage>,
    /// Attribute indices paired with committed datatype targets for address resolution.
    attr_committed_datatype_targets: Vec<(usize, ObjectTarget)>,
    ds_indices: Vec<usize>,
    sub_group_indices: Vec<usize>,
    committed_indices: Vec<usize>,
    extras: Option<Box<FlatGroupLinkExtras>>,
}

impl GrpFlat {
    fn link_name(&self) -> Result<&PathComponentBuf, FormatError> {
        self.name
            .as_ref()
            .ok_or_else(|| FormatError::Internal("a child group has no link name".into()))
    }

    fn committed_mismatch_user(&self, attr_name: &str) -> String {
        match &self.name {
            Some(name) => format!("attribute {attr_name:?} of group {:?}", name.as_str()),
            None => format!("root attribute {attr_name:?}"),
        }
    }

    fn explicit_link_order(&self) -> Option<&[ChildLink]> {
        self.extras
            .as_deref()
            .and_then(|extras| extras.link_order.explicit())
    }

    fn symbolic_links(&self) -> &[SymLinkFlat] {
        self.extras
            .as_deref()
            .map_or(&[], |extras| extras.symbolic_links.as_slice())
    }
}

struct FlatGroupLinkExtras {
    link_order: ChildLinkOrder,
    symbolic_links: Vec<SymLinkFlat>,
}

struct SymLinkFlat {
    name: PathComponentBuf,
    target: StagedSymbolicTarget,
}

/// One committed datatype object, flattened out of the group tree.
struct CtFlat {
    /// Link name in the owning group.
    name: PathComponentBuf,
    dt: Datatype,
}

/// Prepares a dataset and appends its metadata and attribute heap patches.
///
/// Returns its index in `datasets`.
///
/// # Errors
///
/// Propagates errors from [`PreparedDataset::prepare_with_widths`].
fn flatten_dataset(
    widths: FormatWidths,
    builder: DatasetBuilder,
    datasets: &mut Vec<PreparedDataset>,
    heaps: &mut Vec<Vec<VlPatch>>,
    attr_heap: &mut SharedHeapCollections,
) -> Result<usize, FormatError> {
    let (dataset, patches) = PreparedDataset::prepare_with_widths(widths, builder, attr_heap)?;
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
    name: Option<PathComponentBuf>,
    contents: GroupContents,
    all_ds: &mut Vec<PreparedDataset>,
    subgroups: &mut Vec<GrpFlat>,
    committed: &mut Vec<CtFlat>,
    subgroup_vl: &mut Vec<Vec<VlPatch>>,
    ds_vl: &mut Vec<Vec<VlPatch>>,
    attr_heap: &mut SharedHeapCollections,
) -> Result<(GrpFlat, Vec<VlPatch>), FormatError> {
    let GroupContents {
        link_phase_change,
        link_creation_order,
        datasets,
        sub_groups,
        attrs,
        committed: group_committed,
        extras,
    } = contents;
    let (link_order, staged_symbolic) = match extras {
        Some(extras) => {
            let GroupLinkExtras {
                link_order,
                symbolic_links,
            } = *extras;
            (link_order, symbolic_links)
        }
        None => (ChildLinkOrder::default(), Vec::new()),
    };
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
        let (sg_name, sg_contents) = sg.into_parts();
        let sg_name = sg_name?;
        let (flat, sg_patches) = flatten_group(
            widths,
            Some(sg_name),
            sg_contents,
            all_ds,
            subgroups,
            committed,
            subgroup_vl,
            ds_vl,
            attr_heap,
        )?;
        let table_index = 1 + subgroups.len();
        subgroups.push(flat);
        subgroup_vl.push(sg_patches);
        sub_grp_idx.push(table_index);
    }
    let symbolic_links = flatten_symbolic_links(staged_symbolic)?;
    let global_link_order = link_order.resolve(
        link_creation_order,
        &ds_idx,
        &committed_idx,
        &sub_grp_idx,
        symbolic_links.len(),
    )?;
    require_unique_link_names(
        ds_idx
            .iter()
            .map(|&index| Ok(all_ds[index].name.as_str()))
            .chain(
                committed_idx
                    .iter()
                    .map(|&index| Ok(committed[index].name.as_str())),
            )
            .chain(sub_grp_idx.iter().map(|&index| {
                let subgroup_index = index.checked_sub(1).ok_or_else(|| {
                    FormatError::Internal("the root group cannot be a child link".into())
                })?;
                subgroups[subgroup_index]
                    .link_name()
                    .map(PathComponentBuf::as_str)
            }))
            .chain(symbolic_links.iter().map(|link| Ok(link.name.as_str()))),
    )?;
    let extras =
        (global_link_order.explicit().is_some() || !symbolic_links.is_empty()).then(|| {
            Box::new(FlatGroupLinkExtras {
                link_order: global_link_order,
                symbolic_links,
            })
        });
    Ok((
        GrpFlat {
            name,
            link_phase_change,
            link_creation_order,
            attrs: gattrs,
            attr_committed_datatype_targets,
            ds_indices: ds_idx,
            sub_group_indices: sub_grp_idx,
            committed_indices: committed_idx,
            extras,
        },
        patches,
    ))
}

fn flatten_symbolic_links(
    staged: Vec<StagedSymbolicLink>,
) -> Result<Vec<SymLinkFlat>, FormatError> {
    staged
        .into_iter()
        .map(|StagedSymbolicLink { name, target }| {
            Ok(SymLinkFlat {
                name: link_name(name)?,
                target,
            })
        })
        .collect()
}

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
        let attr = attrs
            .get_mut(patch.attr_index)
            .ok_or_else(|| FormatError::Internal("a variable-length attribute is absent".into()))?;
        type_builders::patch_vl_refs_at(offsets, &mut attr.raw_data, addresses, &patch.locations)?;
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

/// Everything a link can name, paired with the address assigned to it.
///
/// The sizing pass and the two emission paths differ only in which
/// addresses they hold (dummy zeros against real ones), so they build
/// this and share one link assembly path.
struct LinkTables<'a> {
    all_ds: &'a [PreparedDataset],
    committed: &'a [CtFlat],
    groups: &'a GroupTable<GrpFlat>,
    ds_addrs: &'a [RelativeAddress],
    committed_addrs: &'a [RelativeAddress],
    group_addrs: &'a GroupTable<RelativeAddress>,
}

impl<'a> LinkTables<'a> {
    fn links(&'a self, group: &'a GrpFlat) -> Result<Vec<GroupLink<'a>>, FormatError> {
        let tracked = group.link_creation_order != CreationOrder::Untracked;
        let symbolic = group.symbolic_links();
        if let (true, Some(entries)) = (tracked, group.explicit_link_order()) {
            let mut links = Vec::with_capacity(entries.len());
            for (order, &entry) in entries.iter().enumerate() {
                let (name, target) = match entry {
                    ChildLink::Dataset(i) => (
                        self.all_ds[i].name.as_str(),
                        GroupLinkTarget::Hard(self.ds_addrs[i]),
                    ),
                    ChildLink::Committed(ci) => (
                        self.committed[ci].name.as_str(),
                        GroupLinkTarget::Hard(self.committed_addrs[ci]),
                    ),
                    ChildLink::Group(gi) => (
                        self.groups[gi].link_name()?.as_str(),
                        GroupLinkTarget::Hard(self.group_addrs[gi]),
                    ),
                    ChildLink::Symbolic(si) => {
                        let link = symbolic.get(si).ok_or_else(|| {
                            FormatError::Internal(
                                "group link call order refers to an absent symbolic link".into(),
                            )
                        })?;
                        let target = match &link.target {
                            StagedSymbolicTarget::Soft(target) => GroupLinkTarget::Soft(target),
                            StagedSymbolicTarget::External(target) => {
                                GroupLinkTarget::External(target)
                            }
                        };
                        (link.name.as_str(), target)
                    }
                };
                links.push(GroupLink {
                    name,
                    target,
                    creation_order: Some(order.to_u64()),
                });
            }
            return Ok(links);
        }
        let mut links = Vec::with_capacity(
            group.ds_indices.len()
                + group.committed_indices.len()
                + group.sub_group_indices.len()
                + symbolic.len(),
        );
        let mut push_link = |name: &'a str, target: GroupLinkTarget<'a>| {
            let creation_order = tracked.then_some(links.len().to_u64());
            links.push(GroupLink {
                name,
                target,
                creation_order,
            });
        };
        for &i in &group.ds_indices {
            push_link(
                self.all_ds[i].name.as_str(),
                GroupLinkTarget::Hard(self.ds_addrs[i]),
            );
        }
        for &ci in &group.committed_indices {
            push_link(
                self.committed[ci].name.as_str(),
                GroupLinkTarget::Hard(self.committed_addrs[ci]),
            );
        }
        for &gi in &group.sub_group_indices {
            push_link(
                self.groups[gi].link_name()?.as_str(),
                GroupLinkTarget::Hard(self.group_addrs[gi]),
            );
        }
        for link in symbolic {
            let target = match &link.target {
                StagedSymbolicTarget::Soft(target) => GroupLinkTarget::Soft(target),
                StagedSymbolicTarget::External(target) => GroupLinkTarget::External(target),
            };
            push_link(link.name.as_str(), target);
        }
        Ok(links)
    }
}

struct GroupLink<'a> {
    name: &'a str,
    target: GroupLinkTarget<'a>,
    creation_order: Option<u64>,
}

impl<'a> GroupLink<'a> {
    fn encoding(&self, offset_width: OffsetWidth) -> Result<write::Link<'a>, FormatError> {
        match self.target {
            GroupLinkTarget::Hard(address) => write::Link::hard(
                offset_width,
                self.name,
                address,
                self.creation_order,
                CharacterSet::Ascii,
            ),
            GroupLinkTarget::Soft(target) => write::Link::soft_bytes(
                self.name,
                target.as_bytes(),
                self.creation_order,
                CharacterSet::Ascii,
            ),
            GroupLinkTarget::External(target) => write::Link::external_bytes(
                self.name,
                target.filename_bytes(),
                target.object_path_bytes(),
                self.creation_order,
                CharacterSet::Ascii,
            ),
        }
    }

    fn to_owned_link(&self) -> Result<OwnedLink, FormatError> {
        let target = match self.target {
            GroupLinkTarget::Hard(address) => OwnedLinkTarget::Hard {
                object_header_address: address,
            },
            GroupLinkTarget::Soft(target) => OwnedLinkTarget::soft(target.as_bytes().to_vec()),
            GroupLinkTarget::External(target) => OwnedLinkTarget::external(
                target.filename_bytes().to_vec(),
                target.object_path_bytes().to_vec(),
            ),
        };
        OwnedLink::new(
            self.name.as_bytes().to_vec(),
            CharacterSet::Ascii,
            target,
            self.creation_order,
        )
        .map_err(link_storage_error)
    }
}

enum GroupLinkTarget<'a> {
    External(&'a ExternalLink),
    Hard(RelativeAddress),
    Soft(&'a SoftLink),
}

fn build_flat_group_oh(
    widths: FormatWidths,
    tables: &LinkTables<'_>,
    group: &GrpFlat,
    dense_attr_info: Option<&AttributeInfoMessage>,
    dense_link_info: Option<&LinkInfoMessage>,
    expected_len: usize,
) -> Result<Vec<u8>, FormatError> {
    let links = tables.links(group)?;
    let link_info =
        group
            .link_creation_order
            .group_link_info(widths.offsets, links.len(), dense_link_info);
    let header = build_group_oh_from_links(
        widths,
        &links,
        &group.attrs,
        dense_attr_info,
        &link_info,
        group.link_phase_change.group_info(),
    )?;
    if header.len() != expected_len {
        return Err(FormatError::Internal(
            "a group header differs from its reserved length".into(),
        ));
    }
    Ok(header)
}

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

/// Prepared dense storage paired with its reserved file address for each object.
struct DenseReservations {
    groups: GroupTable<Option<(RelativeAddress, write::DenseAttrs)>>,
    datasets: Vec<Option<(RelativeAddress, write::DenseAttrs)>>,
}

/// File addresses of the emitted dense heaps, in object order.
struct DenseSpans {
    groups: GroupTable<Option<RelativeAddress>>,
    datasets: Vec<Option<RelativeAddress>>,
}

/// Serialized dense heaps and Attribute Info messages, in object order.
struct DenseBlobs {
    groups: GroupTable<Option<DenseAttrBlob>>,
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
        groups: &GroupTable<GrpFlat>,
        datasets: &[PreparedDataset],
    ) -> Result<(DenseSpans, DenseBlobs), FormatError> {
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

        let Self {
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
        let split = |emission: Option<DenseEmission>| match emission {
            Some(DenseEmission { address, blob }) => (Some(address), Some(blob)),
            None => (None, None),
        };
        let (group_spans, group_blobs) =
            group_reservations.try_unzip_pair_owned(|gi, reservation| {
                Ok::<_, FormatError>(split(one(&groups[gi].attrs, reservation)?))
            })?;
        let mut dataset_spans = Vec::with_capacity(datasets.len());
        let mut dataset_blobs = Vec::with_capacity(datasets.len());
        for (dataset, reservation) in datasets.iter().zip(dataset_reservations) {
            let (address, blob) = split(one(&dataset.attrs, reservation)?);
            dataset_spans.push(address);
            dataset_blobs.push(blob);
        }
        Ok((
            DenseSpans {
                groups: group_spans,
                datasets: dataset_spans,
            },
            DenseBlobs {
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

struct DsLayout<'a> {
    data: DsData<'a>,
    data_addr: RelativeAddress,
    chunked_msgs: Option<(ChunkedLayout<'a>, Option<Vec<u8>>)>,
}

/// Builds every dataset's object header from its paged or non-paged layout.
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

/// Identifies borrowed bytes or a deferred dataset or group serialization.
enum FileData<'a> {
    Bytes(&'a [u8]),
    Dataset(usize),
    Group(usize),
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
    names: impl IntoIterator<Item = Result<&'a str, FormatError>>,
) -> Result<(), FormatError> {
    let mut names = names.into_iter();
    let Some(first) = names.next().transpose()? else {
        return Ok(());
    };
    let Some(second) = names.next().transpose()? else {
        return Ok(());
    };
    if first == second {
        return Err(FormatError::DuplicateLinkName(second.to_owned()));
    }
    let Some(third) = names.next().transpose()? else {
        return Ok(());
    };
    let mut seen = BTreeSet::from([first, second]);
    for name in iter::once(Ok(third)).chain(names) {
        let name = name?;
        if !seen.insert(name) {
            return Err(FormatError::DuplicateLinkName(name.to_owned()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

//! Group-link inspection, storage selection, and placement for staged edits.

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{FileRange, NonZeroByteLength};
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
#[cfg(test)]
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::DenseLinkPlanError;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo as GroupInfoMessage;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkCreationPolicy;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectReferenceCountMessage;
use hdf5_pure_format::__private::ShareableMessageType;
use hdf5_pure_format::__private::SymbolTableMessage;
use hdf5_pure_format::__private::{
    LinkMessageView, LinkProjectionError, LinkTargetView, LinkWireError, write,
};
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_space::__private::{AllocationClass, ReservationRequest};

use super::WriteEngine;
use super::block::{BlockRequest, EncodingDependency};
use super::group_links;
use super::object_header::reference_count::HeaderCountError;
use super::object_header::{self, OhRegion, V1_MESSAGE_ALIGNMENT};
use crate::error::Error;
use crate::error::FormatError;
use crate::error::OBJECT_HEADER_MESSAGE_MAX;
use crate::filter_pipeline::FilterPipeline;
use crate::link_phase_change::{LinkPhaseChange, LinkPhaseChangeExt, LinkStorage};
use crate::object_path::LinkNameBuf;
use crate::source::OriginalSource;
use crate::source::SourceReader;

mod hard_link;
mod link_patches;

pub(super) use hard_link::PreparedHardLinkRecord;
pub(super) use link_patches::LinkPatches;

impl WriteEngine {
    /// Converts the group whose version 1 object header is at `addr` to a version 2 message
    /// region.
    ///
    /// For a symbol-table group, the region is compact and holds one Link message per symbol
    /// table entry, hard or soft. For a group that stores its links in Link Info, Group Info, and
    /// Link messages, the region retains those messages and any Filter Pipeline, see
    /// [`link_message_region`]. Attribute bodies are copied in both cases, with shared-message
    /// references re-encoded. Other messages, including the symbol table, are omitted.
    ///
    /// Appends an Object Reference Count message for a non-one prefix count unless the source
    /// header also contains a count message. Leaves a prefix count of one implicit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the object is a dataset, the header contains
    /// Attribute Info, the header stores a symbol table beside link storage messages, the links
    /// or their storage messages are inconsistent or cannot be reproduced, or an attribute is
    /// too large or has flags the conversion cannot preserve. Returns
    /// [`FormatError::PathNotFound`] if the object is not a group. Returns
    /// parsing and source-read errors as reported by the group, object-header, heap, and index
    /// readers.
    pub(super) fn reconstruct_v1_group(&self, addr: ObjectId) -> Result<GroupInfo, Error> {
        let base = self.context.address_map();
        let oh = hdf5_pure_metadata::__private::object_header::parse_from_source(
            &SourceReader::new(&self.image()),
            AccessMode::ReadWrite,
            addr.header_address().get(),
            self.context.widths(),
            base.effective_base(),
        )?;
        if oh.has_message(MessageType::DATA_LAYOUT) {
            return Err(Error::EditUnsupported(
                "a target path names a dataset, not a group",
            ));
        }
        if !oh.is_group() {
            return Err(
                FormatError::PathNotFound(String::from("object header is not a group")).into(),
            );
        }
        if oh.has_message(MessageType::ATTRIBUTE_INFO) {
            return Err(Error::EditUnsupported(
                "a version 1 group's Attribute Info message cannot be preserved by conversion",
            ));
        }
        let mut region = match oh
            .message_bodies()
            .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
        {
            Some((_, body)) => {
                if oh
                    .messages
                    .iter()
                    .any(|m| is_link_storage_message(m.msg_type))
                {
                    return Err(Error::EditUnsupported(
                        "a group mixes symbol-table storage with modern link storage",
                    ));
                }
                self.symbol_table_region(
                    &body
                        .decode::<SymbolTableMessage>(self.context.widths().offsets)?
                        .into_value(),
                )?
            }
            None => link_message_region(&oh, self.context.widths())?,
        };
        for m in &oh.messages {
            if m.msg_type == MessageType::ATTRIBUTE {
                if m.data.len() > OBJECT_HEADER_MESSAGE_MAX {
                    return Err(Error::EditUnsupported(
                        "a v0/v1 group attribute is too large to convert in place",
                    ));
                }
                if !m.flags.difference(MessageFlags::SHARED).is_empty() {
                    // The conversion supports only the shared flag.
                    return Err(Error::EditUnsupported(
                        "a v0/v1 group attribute message carries an object-header flag this \
                         conversion cannot reproduce",
                    ));
                }
                if m.flags.is_shared() {
                    // Re-encode the reference for the version 2 header before writing its record.
                    region.push_shared_record(
                        ShareableMessageType::Attribute,
                        MessageFlags::NONE,
                        0,
                        object_header::modernize_shared_reference(&m.data, self.context.widths())?,
                    )?;
                    continue;
                }
                // Preserve the attribute body in the new record layout.
                region.push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &m.data)?;
            }
        }
        region.preserve_v1_count(&oh)?;
        let links = group_links::inspect(&self.opened_source(), self.context.widths(), &region)?;
        Ok(GroupInfo { region, links })
    }
    /// Reads a group's message region and compact or dense links.
    ///
    /// Converts a symbol-table group through [`Self::reconstruct_v1_group`]. For a version 2
    /// header, retains encoded names and targets, collects continuation chunks, and appends a
    /// Group Info message if one is absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the object is a dataset, a version 1 header contains
    /// Attribute Info, link metadata is inconsistent or unsupported, or a version 2 header has no
    /// Link Info message. Dense storage is limited to unfiltered managed objects with seven-byte
    /// heap IDs and encoded links of at most 4096 bytes. Returns parsing and source-read errors
    /// from the object header, heap, and index readers.
    pub(super) fn inspect_group(&self, addr: ObjectId) -> Result<GroupInfo, Error> {
        let sig = self
            .image()
            .read_metadata_at(addr.header_address().get(), 4);
        if sig.as_deref() != Ok(&b"OHDR"[..]) {
            return self.reconstruct_v1_group(addr);
        }
        let mut region = Self::gather_oh_messages(
            &self.image(),
            addr.header_address(),
            self.context.address_map(),
            self.context.widths(),
        )?;
        let links = group_links::inspect(&self.opened_source(), self.context.widths(), &region)?;
        ensure_group_info(&mut region)?;
        Ok(GroupInfo { region, links })
    }

    /// Returns a compact-link region with one Link message per entry of the version 1 group
    /// `symbol_table` describes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a link cannot be reproduced as a Link message, and
    /// the parsing and source-read errors of the group readers.
    fn symbol_table_region(&self, symbol_table: &SymbolTableMessage) -> Result<OhRegion, Error> {
        let widths = self.context.widths();
        let k = group_v1::group_leaf_node_k(self.context.superblock());
        let source = self.opened_source();
        let physical = source.physical_view();
        let links = match physical.resident() {
            Some(bytes) => {
                group_v1::resolve_v1_group_links_from_bytes(bytes, symbol_table, widths, k)
            }
            None => group_v1::resolve_v1_group_links(physical, symbol_table, k),
        }
        .map_err(group_links::storage_error)?;
        let mut region = fresh_group_region(widths)?;
        for link in links {
            let link = link
                .encoding(widths.offsets)
                .map_err(group_links::storage_error)?;
            region
                .push_message(link, MessageFlags::NONE, 0)
                .map_err(|error| match error {
                    FormatError::ObjectHeaderMessageTooLarge { .. } => Error::EditUnsupported(
                        "a version 1 group's link is too large to convert in place",
                    ),
                    error => error.into(),
                })?;
        }
        Ok(region)
    }

    pub(super) fn convert_symbol_table_region(
        &self,
        original_region: &OhRegion,
    ) -> Result<ConvertedSymbolTableGroup, Error> {
        let widths = original_region.widths();
        let is_v1 = original_region.is_v1();
        let mut retained = Vec::with_capacity(original_region.len());
        let mut symbol_table = None;
        let mut pos = 0;

        while let Some(record) = original_region.next_record(pos)? {
            match record.msg_type() {
                MessageType::DATA_LAYOUT => {
                    return Err(Error::EditUnsupported(
                        "a target path names a dataset, not a group",
                    ));
                }
                MessageType::ATTRIBUTE_INFO if is_v1 => {
                    return Err(Error::EditUnsupported(
                        "a version 1 group's Attribute Info message cannot be preserved by \
                         conversion",
                    ));
                }
                MessageType::LINK_INFO | MessageType::GROUP_INFO | MessageType::LINK => {
                    return Err(Error::EditUnsupported(
                        "a group mixes symbol-table storage with modern link storage",
                    ));
                }
                MessageType::SYMBOL_TABLE => {
                    if !record.flags().difference(MessageFlags::CONSTANT).is_empty() {
                        return Err(Error::EditUnsupported(
                            "a group's link metadata has object-header flags this editor cannot \
                             reproduce",
                        ));
                    }
                    let decoded = decode_symbol_table_body(is_v1, record.body(), widths.offsets)?;
                    if symbol_table.replace(decoded).is_some() {
                        return Err(Error::EditUnsupported(
                            "a group has repeated symbol-table messages",
                        ));
                    }
                }
                MessageType::NIL => {}
                _ => {
                    retained.extend_from_slice(&original_region[record.range()]);
                }
            }
            pos = record.range().end;
        }

        let symbol_table = symbol_table.ok_or_else(|| {
            FormatError::Internal(
                "symbol-table conversion requires a symbol-table message in the region".into(),
            )
        })?;

        let k = group_v1::group_leaf_node_k(self.context.superblock());
        let source = self.opened_source();
        let physical = source.physical_view();
        let (links, storage_ranges) = match physical.resident() {
            Some(bytes) => group_v1::resolve_v1_group_links_with_storage_from_bytes(
                bytes,
                &symbol_table,
                widths,
                k,
            ),
            None => group_v1::resolve_v1_group_links_with_storage(physical, &symbol_table, k),
        }
        .map_err(group_links::storage_error)?;

        let mut region = original_region.with_bytes(retained);
        region.push_message(
            crate::file_writer::compact_link_info(widths.offsets),
            MessageFlags::NONE,
            0,
        )?;
        region.push_message(GroupInfoMessage::DEFAULT, MessageFlags::NONE, 0)?;
        for link in links {
            let link = link
                .encoding(widths.offsets)
                .map_err(group_links::storage_error)?;
            region
                .push_message(link, MessageFlags::NONE, 0)
                .map_err(|error| match error {
                    FormatError::ObjectHeaderMessageTooLarge { .. } => Error::EditUnsupported(
                        "a version 1 group's link is too large to convert in place",
                    ),
                    error => error.into(),
                })?;
        }
        let links = group_links::inspect(&source, widths, &region)?;
        Ok(ConvertedSymbolTableGroup {
            info: GroupInfo { region, links },
            storage_ranges,
        })
    }
}

pub(super) struct ConvertedSymbolTableGroup {
    pub(super) info: GroupInfo,
    pub(super) storage_ranges: Vec<FileRange>,
}

pub(super) fn decode_symbol_table_body(
    is_v1: bool,
    body: &[u8],
    offsets: OffsetWidth,
) -> Result<SymbolTableMessage, FormatError> {
    if is_v1 {
        let parsed = SymbolTableMessage::decode_prefix(body, offsets)?;
        if body.len() - parsed.consumed() >= V1_MESSAGE_ALIGNMENT {
            return Err(FormatError::TrailingMetadataBytes {
                consumed: parsed.consumed(),
                frame_len: body.len(),
            });
        }
        Ok(parsed.into_value())
    } else {
        SymbolTableMessage::decode_frame(body, offsets)
    }
}

pub(super) fn symbol_table_message_in_region(
    region: &OhRegion,
) -> Result<Option<SymbolTableMessage>, Error> {
    let widths = region.widths();
    let is_v1 = region.is_v1();
    let mut found = None;
    let mut pos = 0;
    while let Some(record) = region.next_record(pos)? {
        if record.msg_type() == MessageType::SYMBOL_TABLE {
            if !record.flags().difference(MessageFlags::CONSTANT).is_empty() {
                return Err(Error::EditUnsupported(
                    "a group's link metadata has object-header flags this editor cannot reproduce",
                ));
            }
            let decoded = decode_symbol_table_body(is_v1, record.body(), widths.offsets)?;
            if found.replace(decoded).is_some() {
                return Err(Error::EditUnsupported(
                    "a group has repeated symbol-table messages",
                ));
            }
        }
        pos = record.range().end;
    }
    Ok(found)
}

/// A group's message region and links with their encoded names, targets, and creation order.
pub(super) struct GroupInfo {
    pub(super) region: OhRegion,
    pub(super) links: GroupLinkStorage,
}

impl GroupInfo {
    /// Returns inline Link records and UTF-8 names for staged editing.
    ///
    /// Expands dense links into the region and clears their storage addresses while preserving
    /// the creation-order policy, counter, and per-link indexes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a link name is not valid UTF-8. Returns a
    /// serialization error if a link cannot be encoded.
    pub(super) fn into_compact(self) -> Result<(OhRegion, Vec<String>), Error> {
        let Self {
            mut region,
            mut links,
        } = self;
        let dense = links.info().fractal_heap_address().is_some();
        let names = links
            .links()
            .iter()
            .map(|link| {
                String::from_utf8(link.name().to_vec()).map_err(|_error| {
                    Error::EditUnsupported(
                        "a group's link name cannot be represented by the editor's UTF-8 paths",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if dense {
            links.use_compact_storage();
            region.replace_link_info(&links.info())?;
            for link in links.links() {
                let link = link
                    .encoding(region.widths().offsets)
                    .map_err(group_links::storage_error)?;
                region.push_message(link, MessageFlags::NONE, 0)?;
            }
        }
        Ok((region, names))
    }
}

impl WriteEngine {
    /// Selects link storage from the final count and checks dense encoding before placement.
    ///
    /// Reads phase-change thresholds from Group Info, using the defaults when omitted.
    /// Uses the minimum dense count if `was_dense` is `true` and the maximum compact count
    /// otherwise. Checks Filter Pipeline messages before planning dense storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a shared or nonempty Filter Pipeline is present when
    /// dense storage is selected, or if link metadata, thresholds, or the selected dense
    /// representation cannot be reproduced. Returns parsing and source-read errors from inspection.
    pub(super) fn plan_group_links(
        &self,
        region: &OhRegion,
        was_dense: bool,
    ) -> Result<bool, Error> {
        let links = group_links::inspect(&self.opened_source(), self.context.widths(), region)?;
        let mut pos = 0;
        let mut thresholds = GroupPhaseChange::DEFAULT;
        let mut filtered = false;
        while let Some(record) = region.next_record(pos)? {
            match record.msg_type() {
                MessageType::GROUP_INFO => {
                    thresholds =
                        group_links::phase_change_for_version(region.version(), record.body())?;
                }
                MessageType::FILTER_PIPELINE => {
                    filtered |= record.flags().is_shared()
                        || !record
                            .body_with_origin()
                            .decode::<FilterPipeline>(())?
                            .into_value()
                            .filters()
                            .is_empty();
                }
                _ => {}
            }
            pos = record.body_range().end;
        }
        let current = if was_dense {
            LinkStorage::Dense
        } else {
            LinkStorage::Compact
        };
        let dense = LinkPhaseChange::from_group_phase_change(thresholds)
            .select(current, links.links().len())
            == LinkStorage::Dense;
        if dense {
            if filtered {
                return Err(Error::EditUnsupported(
                    "a group's link filters cannot be reproduced in dense storage",
                ));
            }
            dense_link_plan(links, self.context.widths().lengths)?;
        }
        Ok(dense)
    }

    /// Places dense link metadata and replaces inline Link records with its addresses.
    ///
    /// Preserves the region when `dense` is `false`. The caller passes the storage decision
    /// from [`Self::plan_group_links`] after resolving hard-link targets.
    ///
    /// In PAGE files, reserves and writes each heap and index block separately. Complete blocks
    /// smaller than a page stay within one page. Blocks at least one page long start at a page
    /// boundary. Reserves one contiguous allocation for other strategies.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if link storage cannot be reproduced or Link Info is
    /// absent. Returns inspection, serialization, allocation, and write errors during placement.
    pub(super) fn place_group_links(
        &mut self,
        region: &mut OhRegion,
        dense: bool,
    ) -> Result<(), Error> {
        if !dense {
            return Ok(());
        }
        let storage = group_links::inspect(&self.opened_source(), self.context.widths(), region)?;
        let plan = dense_link_plan(storage, self.context.widths().lengths)?;
        let info = if self.space.is_paged() {
            let requests = plan
                .block_lengths()
                .map(|length| {
                    NonZeroByteLength::new(length)
                        .map(|length| {
                            BlockRequest::complete(
                                ReservationRequest::new(length, AllocationClass::Metadata)
                                    .for_block(),
                                EncodingDependency::Reservations,
                            )
                        })
                        .ok_or_else(|| FormatError::Internal("a dense link block is empty".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let base = self.context.address_map();
            let mut reservations = self.plan_blocks(&requests)?;
            let addresses = reservations
                .reservations()
                .iter()
                .map(|reservation| base.to_stored(reservation.range().start()))
                .collect::<Result<Vec<_>, _>>()?;
            let placement = plan.place(&addresses)?;
            let mut buffer = Vec::new();
            for (_, block) in placement.block_encodings()? {
                buffer.resize(block.encoded_len(), 0);
                let written = block.encode_into(&mut buffer).map_err(FormatError::from)?;
                reservations.write_next(&buffer[..written])?;
            }
            reservations.finish()?;
            *placement.link_info()
        } else {
            self.place_relocatable(plan.serialized_len(), AllocationClass::Metadata, |base| {
                let image = plan.serialize(base).map_err(dense_link_error)?;
                Ok((image.bytes, image.info))
            })?
            .1
        };
        let mut bytes = Vec::new();
        let mut pos = 0;
        while let Some((kind, _, end)) = region.next_message(pos)? {
            if kind != MessageType::LINK {
                bytes.extend_from_slice(&region[pos..end]);
            }
            pos = end;
        }
        *region = region.with_bytes(bytes);
        region.replace_link_info(&info)
    }
}

fn dense_link_plan(
    storage: GroupLinkStorage,
    length_width: LengthWidth,
) -> Result<DenseLinkPlan, Error> {
    DenseLinkPlan::new(storage, length_width).map_err(dense_link_error)
}

fn dense_link_error(error: DenseLinkPlanError) -> Error {
    match error {
        DenseLinkPlanError::Format(error) => error.into(),
        _ => Error::EditUnsupported("a group's resulting links cannot be encoded in dense storage"),
    }
}

/// The version 0 Group Info body with both sets of optional fields omitted.
///
/// The fields are defined in "The Group Info Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_groupinfo
#[cfg(test)]
pub(super) const GROUP_INFO_BODY: [u8; 2] = GroupInfoMessage::DEFAULT_BODY;

/// Creates an empty compact-link region with Link Info and Group Info messages.
///
/// # Errors
///
/// Propagates errors from [`OhRegion::push_message`].
pub(super) fn fresh_group_region(widths: FormatWidths) -> Result<OhRegion, FormatError> {
    let mut region = OhRegion::empty(
        widths,
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    region.push_message(
        crate::file_writer::compact_link_info(widths.offsets),
        MessageFlags::NONE,
        0,
    )?;
    region.push_message(GroupInfoMessage::DEFAULT, MessageFlags::NONE, 0)?;
    Ok(region)
}

/// Returns a region with the link storage messages of the version 1 header `object_header`, and a
/// Group Info message if the header has none.
///
/// Retains Link Info, Group Info, Link, and Filter Pipeline messages with their types and flags.
/// Parses and serializes Filter Pipeline bodies to remove header padding. Removes padding from
/// the other bodies through [`unpadded_body`].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a link storage message has a flag other than the
/// constant flag. Propagates Filter Pipeline parsing and serialization errors, and the errors of
/// [`unpadded_body`] and [`ensure_group_info`].
pub(super) fn link_message_region(
    object_header: &ObjectHeader,
    widths: FormatWidths,
) -> Result<OhRegion, Error> {
    let mut region = OhRegion::empty(
        widths,
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    for (message, body) in object_header
        .message_bodies()
        .filter(|(m, _)| is_link_storage_message(m.msg_type))
    {
        if !message.flags.difference(MessageFlags::CONSTANT).is_empty() {
            return Err(Error::EditUnsupported(
                "a group's link metadata has object-header flags this editor cannot reproduce",
            ));
        }
        if message.msg_type == MessageType::FILTER_PIPELINE {
            let pipeline = body.decode::<FilterPipeline>(())?.into_value();
            region.push_message(
                write::FilterPipeline::from_pipeline(&pipeline),
                message.flags,
                0,
            )?;
            continue;
        }
        let body = unpadded_body(message, widths.offsets)?;
        region.push_raw_record(message.msg_type, message.flags, 0, body)?;
    }
    ensure_group_info(&mut region)?;
    Ok(region)
}

/// Returns the body of the link storage message `message` without its trailing padding.
///
/// In a version 1 object header, each message body is padded to a multiple of eight bytes and the
/// padding is included in the message size, as defined in "Version 1 Data Object Header Prefix"
/// of the [format specification, version 4.0][spec]. The length of the body is read from the
/// message's own fields.
/// For a Link message, the reader retains the parsed extent and checks that the editor supports
/// its target kind before returning the body.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] for a user-defined link or other link metadata the editor
/// cannot reproduce. Returns the parse errors of the Link Info, Group Info, or Link message,
/// and [`FormatError::Internal`] for any other message type.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
fn unpadded_body(message: &HeaderMessage, offset_width: OffsetWidth) -> Result<&[u8], Error> {
    let data = message.data.as_slice();
    let len = match message.msg_type {
        MessageType::LINK_INFO => LinkInfoMessage::decode_prefix(data, offset_width)?.consumed(),
        MessageType::GROUP_INFO => GroupInfoMessage::decode_prefix(data, ())
            .map_err(group_links::group_info_error)?
            .consumed(),
        MessageType::LINK => {
            let parsed = LinkMessageView::decode_prefix(data, offset_width)
                .map_err(|error| group_links::storage_error(LinkWireError::from(error)))?;
            if let LinkTargetView::UserDefined { kind, .. } = parsed.value().target() {
                return Err(group_links::storage_error(
                    LinkProjectionError::UnsupportedKind(kind),
                ));
            }
            parsed.consumed()
        }
        _ => {
            return Err(FormatError::Internal(
                "only link storage messages have their padding removed".into(),
            )
            .into());
        }
    };
    Ok(data.get(..len).ok_or_else(|| {
        FormatError::Internal("a parsed link storage message is longer than its body".into())
    })?)
}

fn is_link_storage_message(msg_type: MessageType) -> bool {
    matches!(
        msg_type,
        MessageType::LINK_INFO
            | MessageType::GROUP_INFO
            | MessageType::LINK
            | MessageType::FILTER_PIPELINE
    )
}

/// Appends a minimal Group Info message if one is absent.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a message body extends past the region.
pub(super) fn ensure_group_info(region: &mut OhRegion) -> Result<(), Error> {
    let mut p = 0;
    while let Some((msg_type, _body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::GROUP_INFO {
            return Ok(());
        }
        p = body_end;
    }
    region.push_message(GroupInfoMessage::DEFAULT, MessageFlags::NONE, 0)?;
    Ok(())
}

/// Replaces the address of the hard link named `name`, preserving its other fields.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a message body extends past the region, the named
/// link is absent or symbolic, or its body has bytes after the address field. Returns an
/// address-encoding error if `new_addr` does not fit the editor's address width.
#[cfg(test)]
pub(super) fn patch_link_target(
    region: &mut OhRegion,
    name: &str,
    new_addr: RelativeAddress,
) -> Result<(), Error> {
    LinkPatches::new(region, core::iter::once(name)).patch_next(new_addr)
}

/// The creation counter for links added to one group in a commit.
///
/// The counter is read from the Link Info message, separate from the attribute creation order
/// in the object-header prefix. An untracked group has no counter. `H5G_obj_insert` assigns
/// the recorded maximum and then increments it (`H5Gobj.c`, HDF5 2.2.0).
pub(super) struct LinkCreationOrder {
    /// The tracking and indexing policy with a checked next-index counter.
    policy: LinkCreationPolicy,
    /// Whether an index has been assigned and the counter needs writing.
    assigned: bool,
}

impl LinkCreationOrder {
    /// Reads the group's next link creation index from its Link Info message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a message body extends past the region, indexing is
    /// enabled without tracking, or the counter exceeds [`i64::MAX`].
    pub(super) fn for_region(region: &OhRegion) -> Result<Self, Error> {
        let policy = find_link_info(region)?
            .map(|(_, _, info)| LinkCreationPolicy::from_info(&info))
            .transpose()
            .map_err(|_error| {
                Error::EditUnsupported("a group's link creation-order policy cannot be reproduced")
            })?
            .unwrap_or(LinkCreationPolicy::Untracked);
        Ok(Self {
            policy,
            assigned: false,
        })
    }

    /// Returns the next creation index, or `None` for an untracked group.
    ///
    /// Assigns indexes in insertion order and increments the counter after each assignment.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the counter is [`i64::MAX`]. An error leaves the
    /// assignment state unchanged.
    pub(super) fn take(&mut self) -> Result<Option<u64>, Error> {
        let Self { policy, assigned } = self;
        let index = policy.take().map_err(|_error| {
            Error::EditUnsupported(
                "a group has assigned every link creation index its link-info message can record",
            )
        })?;
        *assigned |= index.is_some();
        Ok(index)
    }

    /// Writes the incremented counter into the group's Link Info message.
    ///
    /// Preserves the record if no index has been assigned. The caller passes the region from
    /// which [`Self::for_region`] read the counter, with its Link Info message retained.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a message body extends past the region, or the Link
    /// Info message is absent or too short to store the counter.
    pub(super) fn record(&self, region: &mut OhRegion) -> Result<(), Error> {
        if !self.assigned {
            return Ok(());
        }
        let Some(next) = self.policy.next_index() else {
            return Ok(());
        };
        let (_, body, mut info) = find_link_info(region)?.ok_or(Error::EditUnsupported(
            "a group's link-info message went missing while its links were being added",
        ))?;
        if info.max_creation_order().is_none() {
            return Err(Error::EditUnsupported(
                "a group's link-info message has no next creation index",
            ));
        }
        info.set_max_creation_order(Some(next));
        info.write_into(&mut region.bytes_mut()[body])?;
        Ok(())
    }
}

/// Returns the first parsed Link Info message, with its record start and body range.
///
/// Returns [`None`] if the region contains no Link Info message.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a message body extends past the region, and propagates
/// errors from decoding [`LinkInfoMessage`].
pub(super) fn find_link_info(
    region: &OhRegion,
) -> Result<Option<(usize, core::ops::Range<usize>, LinkInfoMessage)>, Error> {
    let mut p = 0;
    while let Some((msg_type, body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::LINK_INFO {
            let info =
                LinkInfoMessage::decode_prefix(&region[body..body_end], region.widths().offsets)?
                    .into_value();
            return Ok(Some((p, body..body_end, info)));
        }
        p = body_end;
    }
    Ok(None)
}

/// Copies the region without the named Link records, preserving every surviving byte.
///
/// Compares encoded name bytes and removes each distinct name once in a single region walk.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a message body extends past the region or a named link is
/// absent. Propagates errors from reading encoded Link names.
pub(super) fn remove_links_from_region<'name>(
    region: &OhRegion,
    names: impl IntoIterator<Item = &'name LinkNameBuf>,
) -> Result<OhRegion, Error> {
    let mut remaining: BTreeSet<&[u8]> = names
        .into_iter()
        .map(|name| name.as_str().as_bytes())
        .collect();
    let mut out = Vec::with_capacity(region.len());
    let mut p = 0;
    while let Some((msg_type, body, body_end)) = region.next_message(p)? {
        let skip = msg_type == MessageType::LINK
            && remaining.remove(LinkMessage::name_bytes(&region[body..body_end])?);
        if !skip {
            out.extend_from_slice(&region[p..body_end]);
        }
        p = body_end;
    }
    out.extend_from_slice(&region[p..]);
    if !remaining.is_empty() {
        return Err(Error::EditUnsupported(
            "link to delete not found in its parent group",
        ));
    }
    Ok(region.with_bytes(out))
}

impl OhRegion {
    /// Appends a hard Link record with an optional link creation index.
    ///
    /// The caller obtains `creation_order` from [`LinkCreationOrder`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if `name` is not a valid path component.
    /// Returns [`Error::EditUnsupported`] if the encoded Link body exceeds
    /// [`OBJECT_HEADER_MESSAGE_MAX`]. Propagates address-encoding errors.
    #[cfg(test)]
    pub(super) fn push_link(
        &mut self,
        name: &str,
        addr: RelativeAddress,
        creation_order: Option<u64>,
    ) -> Result<(), Error> {
        let name =
            LinkNameBuf::new(name).ok_or_else(|| FormatError::InvalidLinkName(name.to_string()))?;
        let mut record = PreparedHardLinkRecord::new(
            self.widths().offsets,
            self.record_format(),
            name,
            creation_order,
        )?;
        record.patch_target(addr)?;
        self.push_bytes(record.as_bytes());
        Ok(())
    }

    /// Appends a count record for a supported non-one version 1 prefix count.
    ///
    /// The caller passes a region reconstructed from `header` without count records. Leaves the
    /// region unchanged if the prefix count is absent or one, or if the source header contains
    /// a count message beside its prefix count.
    ///
    /// # Errors
    ///
    /// Returns framing errors from the owned count projection, or [`FormatError::Internal`] if
    /// the reconstructed region contains ambiguous or unsupported count records.
    fn preserve_v1_count(&mut self, header: &ObjectHeader) -> Result<(), Error> {
        let Some(count) = header
            .reference_count
            .filter(|count| *count != ObjectReferenceCountMessage::IMPLICIT_ONE.count())
        else {
            return Ok(());
        };
        if header
            .messages
            .iter()
            .any(|message| message.msg_type == MessageType::OBJECT_REFERENCE_COUNT)
        {
            return Ok(());
        }
        let projection = self
            .reference_count_mut()
            .map_err(HeaderCountError::into_reconstructed_group_error)?;
        debug_assert_eq!(
            projection.count(),
            ObjectReferenceCountMessage::IMPLICIT_ONE.count()
        );
        projection
            .set(count)
            .map_err(HeaderCountError::into_reconstructed_group_error)
    }

    /// Replaces the first Link Info body, preserving the record's flags and creation index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the region has no Link Info record and
    /// [`FormatError::Internal`] if `info` uses a different offset width from the region.
    /// Propagates record framing and allocation errors. Leaves the original region unchanged
    /// on error.
    fn replace_link_info(&mut self, info: &LinkInfoMessage) -> Result<(), Error> {
        let splice = self
            .splice_first(MessageType::LINK_INFO)?
            .ok_or(Error::EditUnsupported(
                "a target group's object header has no link-info message",
            ))?;
        if info.offset_width() != self.widths().offsets {
            return Err(FormatError::Internal(
                "the Link Info encoding uses a different offset width from its region".into(),
            )
            .into());
        }
        *self = self.with_bytes(splice.replace_typed_body(info)?);
        Ok(())
    }
}

impl HeaderCountError {
    /// Maps unusable reconstructed counts to an internal error, preserving framing errors.
    fn into_reconstructed_group_error(self) -> Error {
        match self {
            Self::Framing(error) => error.into(),
            Self::Ambiguous | Self::Unsupported(_) => FormatError::Internal(
                "a reconstructed version 1 group contains unsupported count records".into(),
            )
            .into(),
        }
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::MessageType;
    #[cfg(test)]
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::MessageFlags;
    use hdf5_pure_format::__private::MessageRecordLayout;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use rstest::rstest;
    use test_util::filter_pipeline;
    use test_util::object_header::v2::HeaderFlags;

    use super::OhRegion;
    use crate::Error;
    use crate::FileBuilder;
    use crate::LinkPhaseChange;
    use crate::edit::test_util as edit_test_util;
    use crate::file_writer;
    use crate::link_phase_change::LinkPhaseChangeExt;
    use crate::object_path::LinkNameBuf;

    mod link_messages;
    mod reference_count;

    #[test]
    fn link_creation_order_rejects_reserved_link_info_flags() {
        let widths = hdf5_pure_format::__private::FormatWidths::from_sizes(2, 8).unwrap();
        let mut region = OhRegion::empty(
            widths,
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        );
        region.push_fixture_message(MessageType::LINK_INFO, &[0, 0x80, 0xff, 0xff, 0xff, 0xff]);
        let Err(Error::Format(error)) = super::LinkCreationOrder::for_region(&region) else {
            panic!("expected a Link Info format error");
        };
        assert_eq!(
            error,
            hdf5_pure_core::FormatError::InvalidLinkInfoFlags(0x80)
        );
    }

    #[test]
    fn replacing_link_info_preserves_the_record_metadata_and_surrounding_bytes() {
        use hdf5_pure_format::__private::{FormatWidths, LinkInfoMessage};
        use test_util::link_info::{Body, CreationIndex, Width};

        let widths = FormatWidths::from_sizes(2, 8).unwrap();
        let layout = MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0);
        let mut region = OhRegion::empty(widths, ObjectHeaderPrefix::with_layout(layout));
        let source = Body::new(Width::Two, None, None, None, CreationIndex::Absent)
            .unwrap()
            .build();
        region.push_fixture_message(MessageType::GROUP_INFO, b"before");
        let before = region.len();
        region.push_bytes(&edit_test_util::fixture_record(
            layout,
            MessageType::LINK_INFO,
            MessageFlags::FORBID_SHARING,
            7,
            &source,
        ));
        let after = region.len();
        region.push_fixture_message(MessageType::GROUP_INFO, b"after");
        let original = region.clone();

        let expected = Body::new(Width::Two, Some(3), None, None, CreationIndex::Undefined)
            .unwrap()
            .build();
        let replacement = LinkInfoMessage::compact(widths.offsets, Some(3), true);
        region.replace_link_info(&replacement).unwrap();
        let record = layout.next_message(&region, before).unwrap().unwrap();
        assert_eq!(record.msg_type(), MessageType::LINK_INFO);
        assert_eq!(record.flags(), MessageFlags::FORBID_SHARING);
        assert_eq!(record.creation_index(), Some(7));
        assert_eq!(record.body(), expected);
        assert_eq!(&region[..before], &original[..before]);
        assert_eq!(&region[record.body_range().end..], &original[after..]);
    }

    #[rstest]
    #[case::ends(&["a", "c"], &["b"])]
    #[case::middle(&["b"], &["a", "c"])]
    #[case::all(&["a", "b", "c"], &[])]
    #[case::none(&[], &["a", "b", "c"])]
    fn bulk_link_deletion_preserves_every_surviving_record(
        #[case] deleted: &[&str],
        #[case] surviving: &[&str],
        #[values(HeaderFlags::default(), HeaderFlags::TRACKS_CREATION_ORDER)] flags: HeaderFlags,
    ) {
        let mut before = OhRegion::empty(
            crate::file_writer::WIDTHS,
            ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        );
        before.push_fixture_message(MessageType::ATTRIBUTE, b"retained\0");
        let mut expected = before.clone();
        for name in ["a", "b", "c"] {
            before
                .push_link(name, RelativeAddress::new(100), None)
                .unwrap();
        }
        for name in surviving {
            expected
                .push_link(name, RelativeAddress::new(100), None)
                .unwrap();
        }
        before.push_bytes(&[0, 0, 0]);
        expected.push_bytes(&[0, 0, 0]);
        let deleted = deleted
            .iter()
            .map(|name| LinkNameBuf::new(name).unwrap())
            .collect::<Vec<_>>();
        let after = super::remove_links_from_region(&before, &deleted).unwrap();
        assert_eq!(*after, *expected);
        assert_eq!(after.layout(), expected.layout());
    }

    #[test]
    fn bulk_link_deletion_rejects_an_absent_name() {
        let region = super::fresh_group_region(crate::file_writer::WIDTHS).unwrap();
        let error =
            super::remove_links_from_region(&region, &[LinkNameBuf::new("absent").unwrap()])
                .unwrap_err();
        assert!(
            matches!(
                error,
                Error::EditUnsupported("link to delete not found in its parent group")
            ),
            "{error:?}"
        );
    }

    #[rstest]
    #[case::empty(filter_pipeline::empty(), MessageFlags::CONSTANT, false)]
    #[case::empty_unshareable(filter_pipeline::empty(), MessageFlags::FORBID_SHARING, false)]
    #[case::user_filter(filter_pipeline::user_filter(true), MessageFlags::NONE, true)]
    #[case::shared(Vec::new(), MessageFlags::SHARED, true)]
    fn dense_link_planning_checks_effective_filters(
        #[case] pipeline: Vec<u8>,
        #[case] flags: MessageFlags,
        #[case] unsupported: bool,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("filters.h5");
        FileBuilder::new().write(&path).unwrap();
        let engine = edit_test_util::open_engine(&path);
        let mut region = OhRegion::empty(
            crate::file_writer::WIDTHS,
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        );
        region
            .push_message(
                file_writer::compact_link_info(file_writer::OFFSET_WIDTH),
                MessageFlags::NONE,
                0,
            )
            .unwrap();
        region.push_fixture_message(
            MessageType::GROUP_INFO,
            &LinkPhaseChange::AlwaysDense
                .group_info()
                .to_bytes()
                .unwrap(),
        );
        region
            .push_link("child", RelativeAddress::new(100), None)
            .unwrap();
        let record = edit_test_util::fixture_record(
            region.layout(),
            MessageType::FILTER_PIPELINE,
            flags,
            0,
            &pipeline,
        );
        region.push_bytes(&record);
        let result = engine.plan_group_links(&region, false);
        if unsupported {
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error,
                    Error::EditUnsupported(
                        "a group's link filters cannot be reproduced in dense storage"
                    )
                ),
                "{error:?}"
            );
        } else {
            assert!(result.unwrap());
        }
        drop(engine);
        directory.close().unwrap();
    }
}

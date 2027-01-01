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
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::DenseLinkPlanError;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo as GroupInfoMessage;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::LinkCreationPolicy;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::SymbolTableMessage;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_space::__private::{AllocationClass, ReservationRequest};

use super::WriteEngine;
use super::block::{BlockRequest, EncodingDependency};
use super::group_links;
use super::object_header::{OhRegion, V1_MESSAGE_ALIGNMENT};
use crate::creation_order::CreationOrder;
use crate::error::Error;
use crate::error::FormatError;
use crate::filter_pipeline::FilterPipeline;
use crate::link_phase_change::{LinkPhaseChange, LinkPhaseChangeExt as _, LinkStorage};
use crate::object_path::PathComponentBuf;
use crate::source::OriginalSource as _;

mod link_patches;
mod link_record;

pub(super) use link_patches::LinkPatches;
pub(super) use link_record::PreparedLinkRecord;

impl WriteEngine {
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
                .map_err(|error| {
                    if matches!(error, FormatError::ObjectHeaderMessageTooLarge { .. }) {
                        Error::EditUnsupported(
                            "a version 1 group's link is too large to convert in place",
                        )
                    } else {
                        error.into()
                    }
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
            dense_link_plan(&links, self.context.widths().lengths)?;
        }
        Ok(dense)
    }

    /// Places dense link metadata and replaces inline Link records with its addresses.
    ///
    /// Preserves the region when `dense` is `false`. The caller passes the storage decision
    /// from [`Self::plan_group_links`] after resolving hard-link targets.
    ///
    /// In paged files, reserves and writes each heap and index block separately. Complete blocks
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
        let plan = dense_link_plan(
            &group_links::inspect(&self.opened_source(), self.context.widths(), region)?,
            self.context.widths().lengths,
        )?;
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
    storage: &GroupLinkStorage,
    length_width: LengthWidth,
) -> Result<DenseLinkPlan, Error> {
    DenseLinkPlan::new(storage, length_width).map_err(dense_link_error)
}

fn dense_link_error(error: DenseLinkPlanError) -> Error {
    match error {
        DenseLinkPlanError::Format(error) => error.into(),
        DenseLinkPlanError::Heap(_)
        | DenseLinkPlanError::IndexGeometry
        | DenseLinkPlanError::LengthOverflow
        | DenseLinkPlanError::Link(_) => {
            Error::EditUnsupported("a group's resulting links cannot be encoded in dense storage")
        }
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
#[cfg(test)]
pub(super) fn fresh_group_region(widths: FormatWidths) -> Result<OhRegion, FormatError> {
    fresh_group_region_with_properties(widths, LinkPhaseChange::default(), CreationOrder::Untracked)
}

pub(super) fn fresh_group_region_with_properties(
    widths: FormatWidths,
    phase_change: LinkPhaseChange,
    creation_order: CreationOrder,
) -> Result<OhRegion, FormatError> {
    let mut region = OhRegion::empty(
        widths,
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    region.push_message(
        creation_order.compact_link_info(widths.offsets, 0),
        MessageFlags::NONE,
        0,
    )?;
    region.push_message(phase_change.group_info(), MessageFlags::NONE, 0)?;
    Ok(region)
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

    pub(super) const fn is_tracked(&self) -> bool {
        !matches!(self.policy, LinkCreationPolicy::Untracked)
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
    names: impl IntoIterator<Item = &'name PathComponentBuf>,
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
        let name = PathComponentBuf::new(name)
            .ok_or_else(|| FormatError::InvalidLinkName(name.to_owned()))?;
        let mut record = PreparedLinkRecord::hard(
            self.widths().offsets,
            self.record_format(),
            &name,
            creation_order,
        )?;
        record.patch_target(addr)?;
        self.push_bytes(record.as_bytes());
        Ok(())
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

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::MessageType;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::Encode as _;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_format::__private::MessageFlags;
    use hdf5_pure_format::__private::MessageRecordLayout;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};
    use rstest::rstest;
    use test_util::filter_pipeline;
    use test_util::object_header::v2::HeaderFlags;

    use super::OhRegion;
    use crate::CreationOrder;
    use crate::Error;
    use crate::FileBuilder;
    use crate::LinkPhaseChange;
    use crate::edit::group_links;
    use crate::edit::test_util as edit_test_util;
    use crate::file_writer;
    use crate::link_phase_change::LinkPhaseChangeExt as _;
    use crate::object_path::PathComponentBuf;
    use crate::source::{BytesSource, OpenedSource};

    #[test]
    fn link_creation_order_rejects_reserved_link_info_flags() {
        let widths = FormatWidths::from_sizes(2, 8).unwrap();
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
            file_writer::WIDTHS,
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
            .map(|name| PathComponentBuf::new(name).unwrap())
            .collect::<Vec<_>>();
        let after = super::remove_links_from_region(&before, &deleted).unwrap();
        assert_eq!(*after, *expected);
        assert_eq!(after.v2_layout(), expected.v2_layout());
    }

    #[test]
    fn bulk_link_deletion_rejects_an_absent_name() {
        let region = super::fresh_group_region(file_writer::WIDTHS).unwrap();
        let error =
            super::remove_links_from_region(&region, &[PathComponentBuf::new("absent").unwrap()])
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
            file_writer::WIDTHS,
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
            region.v2_layout().unwrap(),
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

    #[rstest]
    #[case::two(FormatWidths::from_sizes(2, 8).unwrap())]
    #[case::four(FormatWidths::from_sizes(4, 8).unwrap())]
    #[case::eight(file_writer::WIDTHS)]
    fn fresh_group_region_matches_default_properties(#[case] widths: FormatWidths) {
        let default_region = super::fresh_group_region(widths).unwrap();
        let explicit_region = super::fresh_group_region_with_properties(
            widths,
            LinkPhaseChange::default(),
            CreationOrder::Untracked,
        )
        .unwrap();
        assert_eq!(*default_region, *explicit_region);
        assert_eq!(default_region.v2_layout(), explicit_region.v2_layout());
    }

    #[rstest]
    #[case::default_thresholds(LinkPhaseChange::default())]
    #[case::always_dense(LinkPhaseChange::AlwaysDense)]
    #[case::custom_thresholds(LinkPhaseChange::from_constants::<2, 1>())]
    fn fresh_group_region_with_properties_encodes_link_info_and_group_info(
        #[case] phase_change: LinkPhaseChange,
        #[values(
            CreationOrder::Untracked,
            CreationOrder::Tracked,
            CreationOrder::Indexed
        )]
        creation_order: CreationOrder,
        #[values(
            FormatWidths::from_sizes(2, 8).unwrap(),
            FormatWidths::from_sizes(4, 8).unwrap(),
            file_writer::WIDTHS
        )]
        widths: FormatWidths,
    ) {
        let mut region =
            super::fresh_group_region_with_properties(widths, phase_change, creation_order)
                .unwrap();
        let mut msg_types = Vec::new();
        let mut pos = 0;
        let mut group_info_body = None;
        while let Some(record) = region.next_record(pos).unwrap() {
            msg_types.push(record.msg_type());
            if record.msg_type() == MessageType::GROUP_INFO {
                group_info_body = Some(record.body().to_vec());
            }
            pos = record.body_range().end;
        }
        assert_eq!(msg_types, [MessageType::LINK_INFO, MessageType::GROUP_INFO]);
        assert_eq!(
            group_links::phase_change_for_version(region.version(), &group_info_body.unwrap())
                .unwrap(),
            phase_change.group_phase_change()
        );

        let src = BytesSource::new(Vec::new());
        let opened = OpenedSource::from_source(
            &src,
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        );
        let inspected = group_links::inspect(&opened, widths, &region).unwrap();
        assert!(inspected.links().is_empty());
        assert_eq!(inspected.info().offset_width(), widths.offsets);
        assert_eq!(
            CreationOrder::from_link_info(&inspected.info()).unwrap(),
            creation_order
        );
        assert_eq!(
            inspected.info().max_creation_order(),
            (!matches!(creation_order, CreationOrder::Untracked)).then_some(0)
        );
        assert_eq!(
            inspected.info().indexes_creation_order(),
            matches!(creation_order, CreationOrder::Indexed)
        );

        let mut order = super::LinkCreationOrder::for_region(&region).unwrap();
        let first = order.take().unwrap();
        let second = order.take().unwrap();
        if matches!(creation_order, CreationOrder::Untracked) {
            assert_eq!((first, second), (None, None));
        } else {
            assert_eq!((first, second), (Some(0), Some(1)));
        }
        region
            .push_link("first", RelativeAddress::new(0x100), first)
            .unwrap();
        region
            .push_link("second", RelativeAddress::new(0x200), second)
            .unwrap();
        order.record(&mut region).unwrap();

        let after = group_links::inspect(&opened, widths, &region).unwrap();
        assert_eq!(after.links().len(), 2);
        assert_eq!(after.links()[0].creation_order(), first);
        assert_eq!(after.links()[1].creation_order(), second);
        assert_eq!(
            after.info().max_creation_order(),
            (!matches!(creation_order, CreationOrder::Untracked)).then_some(2)
        );
        assert_eq!(
            after.info().indexes_creation_order(),
            matches!(creation_order, CreationOrder::Indexed)
        );
    }

    #[rstest]
    #[case::default_empty(LinkPhaseChange::default(), 0, false, false)]
    #[case::default_at_compact_max(LinkPhaseChange::default(), 8, false, false)]
    #[case::default_above_compact_max(LinkPhaseChange::default(), 9, false, true)]
    #[case::always_dense_empty(LinkPhaseChange::AlwaysDense, 0, false, false)]
    #[case::always_dense_single(LinkPhaseChange::AlwaysDense, 1, false, true)]
    #[case::custom_at_compact_max(LinkPhaseChange::from_constants::<2, 1>(), 2, false, false)]
    #[case::custom_above_compact_max(LinkPhaseChange::from_constants::<2, 1>(), 3, false, true)]
    #[case::custom_at_dense_min(LinkPhaseChange::from_constants::<2, 1>(), 1, true, true)]
    #[case::custom_below_dense_min(LinkPhaseChange::from_constants::<2, 1>(), 0, true, false)]
    fn plan_group_links_honors_fresh_group_region_properties(
        #[case] phase_change: LinkPhaseChange,
        #[case] link_count: usize,
        #[case] was_dense: bool,
        #[case] expected_dense: bool,
        #[values(
            CreationOrder::Untracked,
            CreationOrder::Tracked,
            CreationOrder::Indexed
        )]
        creation_order: CreationOrder,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("group_properties.h5");
        FileBuilder::new().write(&path).unwrap();
        let engine = edit_test_util::open_engine(&path);
        let mut region = super::fresh_group_region_with_properties(
            file_writer::WIDTHS,
            phase_change,
            creation_order,
        )
        .unwrap();
        let mut order = super::LinkCreationOrder::for_region(&region).unwrap();
        for index in 0..link_count {
            let link_name = alloc::format!("child_{index}");
            let address = RelativeAddress::new(0x100 + u64::try_from(index).unwrap() * 0x10);
            region
                .push_link(&link_name, address, order.take().unwrap())
                .unwrap();
        }
        order.record(&mut region).unwrap();
        assert_eq!(
            engine.plan_group_links(&region, was_dense).unwrap(),
            expected_dense
        );
        drop(engine);
        directory.close().unwrap();
    }
}

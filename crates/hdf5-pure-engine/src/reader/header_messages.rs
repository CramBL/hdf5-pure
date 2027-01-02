//! [`HeaderMessages`], the parsers of the messages in an object header.

use alloc::vec::Vec;
use core::cell::Cell;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::LegacyModificationTime;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::ObjectTimestamps;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::BodyOrigin;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutBody;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::FillValueMessage;
use hdf5_pure_format::__private::FillValueView;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::ObjectModificationTimeMessage;
use hdf5_pure_format::__private::ObjectModificationTimeOldMessage;
use hdf5_pure_format::__private::read;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;

use super::read_section::ReadSection;
use crate::LinkPhaseChange;
use crate::creation_order::CreationOrder;
use crate::error::{Error, FormatError};
use crate::filter_pipeline::FilterPipeline;
use crate::layout_info::{Filter, FilterExt as _};
use crate::link_phase_change::LinkPhaseChangeExt as _;

/// Parsers of the messages in one object header, which follow a shared message only with a
/// [`ReadSection`].
pub(super) struct HeaderMessages<'a> {
    header: &'a ObjectHeader,
    widths: FormatWidths,
    section: Option<&'a ReadSection<'a>>,
    needs_section: Cell<bool>,
}

impl<'a> HeaderMessages<'a> {
    /// Returns parsers that read inline messages only.
    pub(super) const fn inline(header: &'a ObjectHeader, widths: FormatWidths) -> Self {
        Self {
            header,
            widths,
            section: None,
            needs_section: Cell::new(false),
        }
    }

    /// Returns parsers that follow shared messages in `section`.
    pub(super) fn in_section(header: &'a ObjectHeader, section: &'a ReadSection<'a>) -> Self {
        Self {
            header,
            widths: section.format_widths(),
            section: Some(section),
            needs_section: Cell::new(false),
        }
    }

    pub(super) fn dataspace(&self) -> Result<Dataspace, Error> {
        let entry = super::find_message_body(self.header, MessageType::DATASPACE)?;
        Ok(
            DataspaceRecord::decode(self.message_body(entry)?.as_body(), self.widths.lengths)?
                .into_shape(),
        )
    }

    pub(super) fn datatype(&self) -> Result<read::Datatype, Error> {
        let entry = super::find_message_body(self.header, MessageType::DATATYPE)?;
        Ok(self
            .message_body(entry)?
            .as_body()
            .decode::<read::Datatype>(())?
            .into_value())
    }

    /// Parses the Fill Value message, falling back to the Fill Value (Old) message.
    pub(super) fn fill_value(&self) -> Result<Option<FillValueMessage>, Error> {
        self.with_fill_value(|view| view.to_owned())
    }

    /// Calls `read` on the borrowed message that [`fill_value`](Self::fill_value) parses, if the
    /// header has one.
    pub(super) fn with_fill_value<R>(
        &self,
        read: impl FnOnce(FillValueView<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        let Ok(entry) = super::find_message_body(self.header, MessageType::FILL_VALUE)
            .or_else(|_| super::find_message_body(self.header, MessageType::FILL_VALUE_OLD))
        else {
            return Ok(None);
        };
        let msg_type = entry.0.msg_type;
        let body = self.message_body(entry)?;
        let view = body
            .as_body()
            .decode::<FillValueView<'_>>(msg_type)?
            .into_value();
        Ok(Some(read(view)))
    }

    pub(super) fn has_external_storage(&self) -> bool {
        self.header.has_message(MessageType::EXTERNAL_DATA_FILES)
    }

    pub(super) fn data_layout(&self) -> Result<DataLayout, Error> {
        let entry = super::find_message_body(self.header, MessageType::DATA_LAYOUT)?;
        Ok(
            match DataLayout::inspect_body(self.message_body(entry)?.as_body(), self.widths)? {
                DataLayoutBody::Complete(decoded) => decoded.into_value().into_layout(),
                DataLayoutBody::VirtualHeader(_) => DataLayout::Virtual,
            },
        )
    }

    pub(super) fn link_phase_change(&self) -> Result<LinkPhaseChange, Error> {
        Ok(LinkPhaseChange::from_group_phase_change(
            self.group_info()?.phase_change(),
        ))
    }

    pub(super) fn link_creation_order(&self) -> Result<CreationOrder, Error> {
        if self.header.is_v1_group() {
            return Ok(CreationOrder::Untracked);
        }
        let Some(info) = self.link_info()? else {
            return Ok(CreationOrder::Untracked);
        };
        Ok(CreationOrder::from_link_info(&info)?)
    }

    pub(super) fn attribute_creation_order(&self) -> Result<CreationOrder, Error> {
        if self.header.prefix.is_none() {
            return Ok(CreationOrder::Untracked);
        }
        let info = self.attribute_info()?;
        self.attribute_creation_order_with_info(info.as_ref())
    }

    pub(super) fn attribute_creation_order_with_info(
        &self,
        info: Option<&AttributeInfoMessage>,
    ) -> Result<CreationOrder, Error> {
        let Some(prefix) = self.header.prefix else {
            return Ok(CreationOrder::Untracked);
        };
        let tracked = prefix.layout.tracks_creation_order();
        let indexed = prefix.layout.indexes_creation_order();
        if indexed && !tracked {
            return Err(FormatError::AttributeCreationOrderIndexedWithoutTracking.into());
        }
        if let Some(info) = info {
            let info_tracked = info.max_creation_index().is_some();
            let info_indexed = info.indexes_creation_order();
            if info_indexed && !info_tracked {
                return Err(FormatError::AttributeCreationOrderIndexedWithoutTracking.into());
            }
            if info_tracked != tracked || info_indexed != indexed {
                return Err(FormatError::AttributeCreationOrderMetadataMismatch.into());
            }
        }
        if !tracked {
            return Ok(CreationOrder::Untracked);
        }
        Ok(if indexed {
            CreationOrder::Indexed
        } else {
            CreationOrder::Tracked
        })
    }

    pub(super) fn attribute_info(&self) -> Result<Option<AttributeInfoMessage>, Error> {
        let mut messages = self
            .header
            .message_bodies()
            .filter(|(message, _)| message.msg_type == MessageType::ATTRIBUTE_INFO);
        let Some(entry) = messages.next() else {
            return Ok(None);
        };
        if messages.next().is_some() {
            return Err(FormatError::DuplicateAttributeInfo.into());
        }
        let resolved = self.message_body(entry)?;
        let body = resolved.as_body();
        let info = match body.origin() {
            BodyOrigin::ObjectHeaderRecord {
                version: ObjectHeaderVersion::One,
            } => {
                AttributeInfoMessage::decode_prefix(body.bytes(), self.widths.offsets)?.into_value()
            }
            BodyOrigin::ObjectHeaderRecord {
                version: ObjectHeaderVersion::Two,
            }
            | BodyOrigin::ExactObject => {
                AttributeInfoMessage::decode_frame(body.bytes(), self.widths.offsets)?
            }
        };
        Ok(Some(info))
    }

    /// Reads Group Info, using defaults when the header omits the message.
    pub(super) fn group_info(&self) -> Result<GroupInfo, Error> {
        let mut messages = self
            .header
            .message_bodies()
            .filter(|(message, _)| message.msg_type == MessageType::GROUP_INFO);
        let Some(entry) = messages.next() else {
            return Ok(GroupInfo::DEFAULT);
        };
        if messages.next().is_some() {
            return Err(FormatError::DuplicateGroupInfo.into());
        }
        Ok(LinkPhaseChange::stored_group_info(
            self.message_body(entry)?.as_body().bytes(),
            self.header.version,
        )?)
    }

    pub(super) fn link_info(&self) -> Result<Option<LinkInfoMessage>, Error> {
        let mut messages = self
            .header
            .message_bodies()
            .filter(|(message, _)| message.msg_type == MessageType::LINK_INFO);
        let Some(entry) = messages.next() else {
            return Ok(None);
        };
        if messages.next().is_some() {
            return Err(FormatError::DuplicateLinkInfo.into());
        }
        let resolved = self.message_body(entry)?;
        let body = resolved.as_body();
        let info = match body.origin() {
            BodyOrigin::ObjectHeaderRecord {
                version: ObjectHeaderVersion::One,
            } => LinkInfoMessage::decode_prefix(body.bytes(), self.widths.offsets)?.into_value(),
            BodyOrigin::ObjectHeaderRecord {
                version: ObjectHeaderVersion::Two,
            }
            | BodyOrigin::ExactObject => {
                LinkInfoMessage::decode_frame(body.bytes(), self.widths.offsets)?
            }
        };
        Ok(Some(info))
    }

    pub(super) fn filter_pipeline_body(&self) -> Result<Option<ResolvedBody<'a>>, Error> {
        let Ok(entry) = super::find_message_body(self.header, MessageType::FILTER_PIPELINE) else {
            return Ok(None);
        };
        self.message_body(entry).map(Some)
    }

    pub(super) fn filter_pipeline(&self) -> Result<Option<FilterPipeline>, Error> {
        let Some(body) = self.filter_pipeline_body()? else {
            return Ok(None);
        };
        Ok(Some(
            body.as_body().decode::<FilterPipeline>(())?.into_value(),
        ))
    }

    pub(super) fn filters(&self) -> Result<Vec<Filter>, Error> {
        self.filter_pipeline()?
            .into_iter()
            .flat_map(FilterPipeline::into_filters)
            .map(Filter::from_description)
            .collect::<Result<_, _>>()
            .map_err(Error::from)
    }

    /// Returns the header's stored reference count, or else that of its Object Reference Count
    /// message, or else 1.
    pub(super) fn reference_count(&self) -> Result<u32, Error> {
        if let Some(count) = self.header.reference_count {
            return Ok(count);
        }
        let Ok(entry) = super::find_message_body(self.header, MessageType::OBJECT_REFERENCE_COUNT)
        else {
            return Ok(1);
        };
        // version(1) + count(4).
        let resolved = self.message_body(entry)?;
        let body = resolved.as_body().bytes();
        if body.len() < 5 {
            return Err(Error::Format(FormatError::UnexpectedEof {
                expected: 5,
                available: body.len(),
            }));
        }
        Ok(u32::from_le_bytes([body[1], body[2], body[3], body[4]]))
    }

    pub(super) fn timestamps(&self) -> Result<Option<ObjectTimestamps>, Error> {
        let mut legacy_messages = self.header.message_bodies().filter_map(|(message, body)| {
            let kind = match message.msg_type {
                MessageType::OBJECT_MODIFICATION_TIME => LegacyTimestampKind::EpochSeconds,
                MessageType::OBJECT_MODIFICATION_TIME_OLD => LegacyTimestampKind::OldUtc,
                _ => return None,
            };
            Some((kind, (message, body)))
        });
        if let Some(times) = self.header.prefix.and_then(|prefix| prefix.times) {
            if legacy_messages.next().is_some() {
                return Err(FormatError::ConflictingObjectTimestamps.into());
            }
            return Ok(Some(ObjectTimestamps::V2(times)));
        }
        let Some((kind, entry)) = legacy_messages.next() else {
            return Ok(None);
        };
        if legacy_messages.next().is_some() {
            return Err(FormatError::DuplicateObjectModificationTime.into());
        }
        let resolved = self.message_body(entry)?;
        let legacy = decode_legacy_modification_time(kind, resolved.as_body())?;
        Ok(Some(ObjectTimestamps::Legacy(legacy)))
    }

    /// Whether a parser stopped at a shared message because it has no section to read it in.
    pub(super) const fn needs_section(&self) -> bool {
        self.needs_section.get()
    }

    /// Returns the body of a header message, following a shared reference to its target.
    fn message_body(
        &self,
        (message, body): (&HeaderMessage, BorrowedBody<'a>),
    ) -> Result<ResolvedBody<'a>, Error> {
        if !message.flags.is_shared() {
            return Ok(ResolvedBody::Inline(body));
        }
        let Some(section) = self.section else {
            // `Dataset::with_messages` discards this error and parses again in a section.
            self.needs_section.set(true);
            return Err(Error::MissingMessage(message.msg_type));
        };
        section.shared_message_body(message.msg_type, body)
    }
}

#[derive(Clone, Copy)]
enum LegacyTimestampKind {
    EpochSeconds,
    OldUtc,
}

fn decode_legacy_modification_time(
    kind: LegacyTimestampKind,
    body: BorrowedBody<'_>,
) -> Result<LegacyModificationTime, FormatError> {
    Ok(match kind {
        LegacyTimestampKind::EpochSeconds => LegacyModificationTime::EpochSeconds(
            decode_for_origin::<ObjectModificationTimeMessage>(body)?.seconds(),
        ),
        LegacyTimestampKind::OldUtc => LegacyModificationTime::OldUtc(
            decode_for_origin::<ObjectModificationTimeOldMessage>(body)?.timestamp(),
        ),
    })
}

fn decode_for_origin<'a, T>(body: BorrowedBody<'a>) -> Result<T, FormatError>
where
    T: DecodePrefix<'a, Context = (), Error = FormatError>
        + DecodeFrame<'a, Context = (), Error = FormatError>,
{
    match body.origin() {
        BodyOrigin::ObjectHeaderRecord {
            version: ObjectHeaderVersion::One,
        } => Ok(T::decode_prefix(body.bytes(), ())?.into_value()),
        BodyOrigin::ObjectHeaderRecord {
            version: ObjectHeaderVersion::Two,
        }
        | BodyOrigin::ExactObject => T::decode_frame(body.bytes(), ()),
    }
}

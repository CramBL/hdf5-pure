//! [`HeaderMessages`], the parsers of the messages in an object header.

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutBody;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::FillValueMessage;
use hdf5_pure_format::__private::FillValueView;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::read;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;

use crate::LinkPhaseChange;
use crate::error::{Error, FormatError};
use crate::filter_pipeline::{FilterPipeline, RetainedFilterPipeline};
use crate::link_phase_change::LinkPhaseChangeExt;

/// Parsers of header messages for a type that can read the target of a shared message.
pub(super) trait HeaderMessages {
    fn format_widths(&self) -> FormatWidths;

    /// Returns the body of a header message, following a shared reference to its target.
    fn message_body<'m>(
        &self,
        entry: (&HeaderMessage, BorrowedBody<'m>),
    ) -> Result<ResolvedBody<'m>, Error>;

    fn datatype(&self, header: &ObjectHeader) -> Result<read::Datatype, Error> {
        Ok(self
            .message_body(super::find_message_body(header, MessageType::DATATYPE)?)?
            .as_body()
            .decode::<read::Datatype>(())?
            .into_value())
    }

    fn dataspace(&self, header: &ObjectHeader) -> Result<Dataspace, Error> {
        let entry = super::find_message_body(header, MessageType::DATASPACE)?;
        Ok(DataspaceRecord::decode(
            self.message_body(entry)?.as_body(),
            self.format_widths().lengths,
        )?
        .into_shape())
    }

    fn data_layout(&self, header: &ObjectHeader) -> Result<DataLayout, Error> {
        let entry = super::find_message_body(header, MessageType::DATA_LAYOUT)?;
        Ok(
            match DataLayout::inspect_body(
                self.message_body(entry)?.as_body(),
                self.format_widths(),
            )? {
                DataLayoutBody::Complete(decoded) => decoded.into_value().into_layout(),
                DataLayoutBody::VirtualHeader(_) => DataLayout::Virtual,
            },
        )
    }

    /// Parses the Fill Value message, falling back to the Fill Value (Old) message.
    fn fill_value(&self, header: &ObjectHeader) -> Result<Option<FillValueMessage>, Error> {
        let Ok(entry) = super::find_message_body(header, MessageType::FILL_VALUE)
            .or_else(|_| super::find_message_body(header, MessageType::FILL_VALUE_OLD))
        else {
            return Ok(None);
        };
        let msg_type = entry.0.msg_type;
        let body = self.message_body(entry)?;
        let view = body
            .as_body()
            .decode::<FillValueView<'_>>(msg_type)?
            .into_value();
        Ok(Some(view.to_owned()))
    }

    /// Reads Group Info, using defaults when `header` omits the message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::DuplicateGroupInfo`] for repeated messages.
    /// Propagates source read and Group Info parsing errors.
    fn group_info(&self, header: &ObjectHeader) -> Result<GroupInfo, Error> {
        let mut messages = header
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
            header.version,
        )?)
    }

    fn filter_pipeline<'h>(
        &self,
        header: &'h ObjectHeader,
    ) -> Result<Option<(FilterPipeline, RetainedFilterPipeline<'h>)>, Error> {
        let Ok(entry) = super::find_message_body(header, MessageType::FILTER_PIPELINE) else {
            return Ok(None);
        };
        let body = self.message_body(entry)?;
        Ok(Some(RetainedFilterPipeline::from_resolved(body)?))
    }

    fn reference_count(&self, header: &ObjectHeader) -> Result<u32, Error> {
        if let Some(count) = header.reference_count {
            return Ok(count);
        }
        let Ok(entry) = super::find_message_body(header, MessageType::OBJECT_REFERENCE_COUNT)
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
}

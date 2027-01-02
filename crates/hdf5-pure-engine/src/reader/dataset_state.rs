//! [`DatasetState`], what a [`Dataset`] handle keeps of one version of its dataset.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::ObjectTimestamps;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FillValueMessage;
use hdf5_pure_format::__private::FillValueView;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_format::__private::read;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;

#[cfg(doc)]
use super::Dataset;
use super::Resolution;
use super::header_messages::HeaderMessages;
use super::read_section::ReadSection;
use super::sync::{Shared, WriteOnce};
use crate::creation_order::CreationOrder;
use crate::error::{Error, FormatError};
use crate::filter_pipeline::FilterPipeline;
use crate::filter_pipeline::RetainedFilterPipeline;
use crate::layout_info::Filter;
use crate::swmr_source::ChecksumMismatchError as _;

/// A [`Dataset`] handle's object header, its address, and the values decoded from that header.
pub(crate) struct DatasetState {
    /// The header's address, and the file revisions at which it was resolved and the header parsed.
    /// [`Resolution::address`] is base-adjusted and file-absolute.
    pub(super) at: Resolution,
    pub(super) header: ObjectHeader,
    // Only a successful decode fills a memo, since a later read of a shared message can succeed.
    datatype: WriteOnce<Shared<read::Datatype>>,
    dataspace: WriteOnce<Dataspace>,
    /// Filled by element reads only: a query such as [`Dataset::filters`] decodes what it returns.
    storage: WriteOnce<StorageSettings>,
}

impl DatasetState {
    pub(super) const fn new(at: Resolution, header: ObjectHeader) -> Self {
        Self {
            at,
            header,
            datatype: WriteOnce::new(),
            dataspace: WriteOnce::new(),
            storage: WriteOnce::new(),
        }
    }

    /// Returns parsers that read inline messages of this state's header.
    pub(super) const fn inline_messages(&self, widths: FormatWidths) -> DatasetMessages<'_> {
        DatasetMessages {
            state: self,
            messages: HeaderMessages::inline(&self.header, widths),
        }
    }

    /// Returns parsers of this state's header messages that follow shared messages in `section`.
    pub(super) fn messages_in<'a>(&'a self, section: &'a ReadSection<'a>) -> DatasetMessages<'a> {
        DatasetMessages {
            state: self,
            messages: section.messages(&self.header),
        }
    }

    pub(super) fn kept_datatype(&self) -> Option<&Shared<read::Datatype>> {
        self.datatype.get()
    }

    pub(super) fn kept_dataspace(&self) -> Option<&Dataspace> {
        self.dataspace.get()
    }

    pub(super) fn kept_read_metadata(
        &self,
    ) -> Option<(&Shared<read::Datatype>, &Dataspace, &StorageSettings)> {
        let storage = self.storage.get()?;
        Some((self.datatype.get()?, self.dataspace.get()?, storage))
    }

    pub(super) fn kept_chunked_read_metadata(
        &self,
    ) -> Option<(&Shared<read::Datatype>, &Dataspace, &StorageSettings)> {
        let (datatype, dataspace, storage) = self.kept_read_metadata()?;
        matches!(storage.layout, DataLayout::Chunked { .. })
            .then_some((datatype, dataspace, storage))
    }

    pub(super) fn with_storage<R>(
        &self,
        messages: &DatasetMessages<'_>,
        section: &ReadSection<'_>,
        read: impl FnOnce(&StorageSettings) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let decoded;
        let storage = if let Some(kept) = self.storage.get() {
            kept
        } else {
            decoded = StorageSettings::decode(messages, section)?;
            if decoded.can_be_kept() {
                self.storage.get_or_init(|| decoded)
            } else {
                &decoded
            }
        };
        read(storage)
    }

    /// Parses `shared_body`, or else the header's Filter Pipeline message, and retains the body,
    /// or returns [`None`] if there is neither.
    pub(crate) fn filter_pipeline(
        &self,
        shared_body: Option<OwnedBody>,
    ) -> Result<Option<(FilterPipeline, RetainedFilterPipeline<'_>)>, Error> {
        let body = if let Some(body) = shared_body {
            ResolvedBody::Shared(body)
        } else if let Ok((_, body)) =
            super::find_message_body(&self.header, MessageType::FILTER_PIPELINE)
        {
            ResolvedBody::Inline(body)
        } else {
            return Ok(None);
        };
        Ok(Some(RetainedFilterPipeline::from_resolved(body)?))
    }
}

/// Parsers of a [`DatasetState`]'s header messages that keep decoded datatypes and dataspaces in
/// that state.
pub(super) struct DatasetMessages<'a> {
    state: &'a DatasetState,
    messages: HeaderMessages<'a>,
}

impl<'a> DatasetMessages<'a> {
    pub(super) fn datatype(&self) -> Result<&'a Shared<read::Datatype>, Error> {
        if let Some(kept) = self.state.datatype.get() {
            return Ok(kept);
        }
        let decoded = Shared::new(self.messages.datatype()?);
        Ok(self.state.datatype.get_or_init(|| decoded))
    }

    pub(super) fn dataspace(&self) -> Result<&'a Dataspace, Error> {
        if let Some(kept) = self.state.dataspace.get() {
            return Ok(kept);
        }
        let decoded = self.messages.dataspace()?;
        Ok(self.state.dataspace.get_or_init(|| decoded))
    }

    pub(super) fn filter_pipeline_body(&self) -> Result<Option<ResolvedBody<'a>>, Error> {
        self.messages.filter_pipeline_body()
    }

    pub(super) fn data_layout(&self) -> Result<DataLayout, Error> {
        self.messages.data_layout()
    }

    pub(super) fn has_external_storage(&self) -> bool {
        self.messages.has_external_storage()
    }

    pub(super) fn fill_value(&self) -> Result<Option<FillValueMessage>, Error> {
        self.messages.fill_value()
    }

    pub(super) fn with_fill_value<R>(
        &self,
        read: impl FnOnce(FillValueView<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        self.messages.with_fill_value(read)
    }

    pub(super) fn filter_pipeline(&self) -> Result<Option<FilterPipeline>, Error> {
        self.messages.filter_pipeline()
    }

    pub(super) fn filters(&self) -> Result<Vec<Filter>, Error> {
        self.messages.filters()
    }

    pub(super) fn attribute_creation_order(&self) -> Result<CreationOrder, Error> {
        self.messages.attribute_creation_order()
    }

    pub(super) fn timestamps(&self) -> Result<Option<ObjectTimestamps>, Error> {
        self.messages.timestamps()
    }

    pub(super) const fn needs_section(&self) -> bool {
        self.messages.needs_section()
    }
}

/// What an element read takes from the header besides the datatype and the dataspace.
pub(super) struct StorageSettings {
    pub(super) layout: DataLayout,
    pub(super) pipeline: Option<FilterPipeline>,
    pub(super) element_size: NonZeroUsize,
    pub(super) fill_value: Result<Option<FillValueMessage>, Error>,
}

impl StorageSettings {
    /// Decodes the dataset's storage messages, or rejects external storage.
    #[inline(never)]
    fn decode(messages: &DatasetMessages<'_>, section: &ReadSection<'_>) -> Result<Self, Error> {
        if messages.has_external_storage() {
            return Err(FormatError::UnsupportedExternalStorage.into());
        }
        let layout = messages.data_layout()?;
        let pipeline = messages.filter_pipeline()?;
        let element_size = hdf5_pure_format::__private::stored_element_size_usize(
            messages.datatype()?.datatype(),
            section.format_widths().offsets,
        )?;
        let fill_value = match messages.fill_value() {
            Err(error) if error.is_checksum_mismatch() && !section.is_last_attempt() => {
                return Err(error);
            }
            fill_value => fill_value,
        };
        Ok(Self {
            layout,
            pipeline,
            element_size,
            fill_value,
        })
    }

    fn can_be_kept(&self) -> bool {
        // A later fill value decode can succeed, and a compact layout copies the header's elements.
        self.fill_value.is_ok() && !matches!(self.layout, DataLayout::Compact { .. })
    }
}

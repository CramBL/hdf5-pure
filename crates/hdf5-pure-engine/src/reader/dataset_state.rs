//! [`DatasetState`], what a [`Dataset`] handle keeps of one version of its dataset.

use core::num::NonZeroUsize;
use core::ops::Deref;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FillValueMessage;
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
use crate::error::{Error, FormatError};
use crate::filter_pipeline::FilterPipeline;
use crate::filter_pipeline::RetainedFilterPipeline;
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

    /// Returns the kept datatype, or else decodes it from `messages` and keeps it.
    pub(super) fn datatype(
        &self,
        messages: &HeaderMessages<'_>,
    ) -> Result<&Shared<read::Datatype>, Error> {
        if let Some(kept) = self.datatype.get() {
            return Ok(kept);
        }
        let decoded = Shared::new(messages.datatype()?);
        Ok(self.datatype.get_or_init(|| decoded))
    }

    /// Returns the kept dataspace, or else decodes it from `messages` and keeps it.
    pub(super) fn dataspace(&self, messages: &HeaderMessages<'_>) -> Result<&Dataspace, Error> {
        if let Some(kept) = self.dataspace.get() {
            return Ok(kept);
        }
        let decoded = messages.dataspace()?;
        Ok(self.dataspace.get_or_init(|| decoded))
    }

    /// Returns the kept storage settings, or else decodes them.
    pub(super) fn storage(
        &self,
        section: &ReadSection<'_>,
        datatype: &Datatype,
    ) -> Result<ReadStorage<'_>, Error> {
        if let Some(kept) = self.storage.get() {
            return Ok(ReadStorage::Kept(kept));
        }
        let decoded = StorageSettings::decode(&self.header, section, datatype)?;
        Ok(if decoded.can_be_kept() {
            ReadStorage::Kept(self.storage.get_or_init(|| decoded))
        } else {
            ReadStorage::Decoded(decoded)
        })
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

/// Storage settings, kept in a [`DatasetState`] or decoded for one element read.
pub(super) enum ReadStorage<'a> {
    Decoded(StorageSettings),
    Kept(&'a StorageSettings),
}

impl Deref for ReadStorage<'_> {
    type Target = StorageSettings;

    fn deref(&self) -> &StorageSettings {
        match self {
            Self::Decoded(settings) => settings,
            Self::Kept(settings) => settings,
        }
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
    /// Decodes the storage messages of `header`, or rejects external storage.
    fn decode(
        header: &ObjectHeader,
        section: &ReadSection<'_>,
        datatype: &Datatype,
    ) -> Result<Self, Error> {
        let messages = section.messages(header);
        if messages.has_external_storage() {
            return Err(FormatError::UnsupportedExternalStorage.into());
        }
        let layout = messages.data_layout()?;
        let pipeline = messages.filter_pipeline()?;
        let element_size = hdf5_pure_format::__private::stored_element_size_usize(
            datatype,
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

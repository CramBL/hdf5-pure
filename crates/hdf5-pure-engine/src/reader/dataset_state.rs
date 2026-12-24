use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;

#[cfg(doc)]
use super::Dataset;
use super::Resolution;
use crate::error::Error;
use crate::filter_pipeline::FilterPipeline;
use crate::filter_pipeline::RetainedFilterPipeline;

/// A [`Dataset`] handle's memo: where its object header sits, what that header
/// says, and what both hold as of.
///
/// The handle holds the dataset's path. This is a memo of what that path resolved to.
/// See [`Dataset::resolved`].
pub(crate) struct DatasetState {
    /// Where the header sits, and the revisions the address and the parse hold as of.
    /// [`Resolution::address`] is base-adjusted and file-absolute.
    pub(super) at: Resolution,
    pub(super) header: ObjectHeader,
}

impl DatasetState {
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

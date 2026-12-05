use alloc::borrow::Cow;

#[cfg(any(feature = "std", test))]
use crate::error::FormatError;
#[cfg(any(feature = "std", test))]
use crate::shared_message::ResolvedBody;

pub use hdf5_pure_filter::__private::FILTER_DEFLATE;
pub use hdf5_pure_filter::__private::FILTER_FLETCHER32;
pub use hdf5_pure_filter::__private::FILTER_LZF;
pub use hdf5_pure_filter::__private::FILTER_SCALEOFFSET;
pub use hdf5_pure_filter::__private::FILTER_SHUFFLE;
#[cfg(feature = "zfp")]
pub use hdf5_pure_filter::__private::FILTER_ZFP;
pub use hdf5_pure_filter::__private::H5Z_FLAG_OPTIONAL;
pub use hdf5_pure_format::__private::FilterDescription;
pub use hdf5_pure_format::__private::FilterPipeline;

/// An original Filter Pipeline body checked by the decoder and retained for verbatim emission.
///
/// Retains the full bytes of an object header record, including any bytes after the last declared
/// filter.
#[derive(Clone, Debug)]
pub(crate) struct RetainedFilterPipeline<'a>(Cow<'a, [u8]>);

impl<'a> RetainedFilterPipeline<'a> {
    /// Decodes the pipeline descriptions using the origin of `body` and retains its complete
    /// source bytes.
    ///
    /// Retains bytes after the last declared filter in an object header record, and rejects
    /// trailing bytes in a standalone object.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`BorrowedBody::decode`], including
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the pipeline in a standalone
    /// object.
    ///
    /// [`BorrowedBody::decode`]: hdf5_pure_format::__private::BorrowedBody::decode
    #[cfg(any(feature = "std", test))]
    pub(crate) fn from_resolved(
        body: ResolvedBody<'a>,
    ) -> Result<(FilterPipeline, Self), FormatError> {
        let pipeline = body.as_body().decode::<FilterPipeline>(())?.into_value();
        Ok((pipeline, Self(body.into_bytes())))
    }

    /// Returns an owned body, copying the bytes if they are borrowed.
    #[cfg(feature = "std")]
    pub(crate) fn into_owned(self) -> RetainedFilterPipeline<'static> {
        RetainedFilterPipeline(Cow::Owned(self.0.into_owned()))
    }

    /// Returns the original body bytes.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Presents a pipeline's stored filter descriptions to the filter routines.
pub(crate) struct FilterStepsRef<'a>(&'a [FilterDescription]);

impl<'a> FilterStepsRef<'a> {
    pub(crate) fn new(pipeline: &'a FilterPipeline) -> Self {
        Self(pipeline.filters())
    }
}

impl hdf5_pure_filter::__private::FilterSteps for FilterStepsRef<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn id(&self, index: usize) -> u16 {
        self.0[index].filter_id
    }

    fn flags(&self, index: usize) -> u16 {
        self.0[index].flags
    }

    fn client_data(&self, index: usize) -> &[u32] {
        &self.0[index].client_data
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_format::__private::{AccessMode, ObjectHeader, OwnedBody};
    use test_util::filter_pipeline::{Pipeline, Version};
    use test_util::object_header::{Message, MessageType as RecordType, v1, v2};

    use super::*;
    use crate::message_type::MessageType;

    #[rstest::rstest]
    #[case::version_one(Version::One)]
    #[case::version_two(Version::Two)]
    fn retained_pipeline_keeps_inline_suffix_and_rejects_shared_trailing_bytes(
        #[case] version: Version,
    ) {
        let mut fixture = Pipeline::new(version);
        fixture.push(300, Some("custom"), 0x80, &[7, 13]).unwrap();
        let body = fixture.build();
        let mut source = body.clone();
        source.extend_from_slice(&[0xa5; 5]);
        let mut record_source = source.clone();
        if version == Version::One {
            record_source.resize(
                record_source.len().next_multiple_of(v1::MESSAGE_ALIGNMENT),
                0,
            );
        }
        let header_bytes = match version {
            Version::One => v1::Header::new()
                .message(Message::new(RecordType::FILTER_PIPELINE, &record_source))
                .build(),
            Version::Two => v2::Header::new()
                .message(Message::new(RecordType::FILTER_PIPELINE, &record_source))
                .build(),
        };
        let header = ObjectHeader::parse(
            &header_bytes,
            AccessMode::ReadOnly,
            0,
            crate::file_writer::WIDTHS,
        )
        .unwrap();
        let (_, record_body) = header
            .message_bodies()
            .find(|(message, _)| message.msg_type == MessageType::FILTER_PIPELINE)
            .unwrap();
        let expected_bytes = record_body.bytes().to_vec();
        let (pipeline, retained) =
            RetainedFilterPipeline::from_resolved(ResolvedBody::Inline(record_body)).unwrap();

        assert_eq!(pipeline.version(), version.byte());
        assert_eq!(
            pipeline.filters(),
            &[FilterDescription {
                filter_id: 300,
                name: Some("custom".into()),
                flags: 0x80,
                client_data: vec![7, 13],
            }]
        );
        assert_eq!(pipeline.to_bytes(), body);
        assert_eq!(retained.as_bytes(), expected_bytes);
        assert_eq!(
            RetainedFilterPipeline::from_resolved(ResolvedBody::Shared(OwnedBody::exact_object(
                source
            )))
            .unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: body.len(),
                frame_len: body.len() + 5,
            }
        );
    }
}

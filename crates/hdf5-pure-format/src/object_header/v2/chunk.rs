//! The chunks of a version 2 object header, chunk 0 and its continuation blocks, as their
//! message records.
//!
//! Chunk 0 is defined in ["Version 2 Data Object Header Prefix"][prefix] and a continuation block
//! in ["The Object Header Continuation Message"][continuation] of the format specification,
//! version 4.0.
//!
//! [prefix]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
//! [continuation]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::checksum;
use crate::codec::DecodePrefix;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::ObjectHeaderChunk;
use crate::object_header::context::ParseContext;
use crate::object_header::v2;
use crate::object_header::v2::MessageRecord;
use crate::object_header::v2::MessageRecordLayout;
use crate::object_header::v2::ObjectHeaderContinuation;
use crate::object_header::v2::ParsedObjectHeaderPrefix;

/// Chunk 0 of a version 2 object header, with the prefix that opens it.
pub(super) struct RootChunk<'a> {
    pub(super) prefix: ParsedObjectHeaderPrefix,
    pub(super) chunk: HeaderChunk<'a>,
}

impl<'a> RootChunk<'a> {
    /// Returns chunk 0 of the header whose prefix is `prefix`, from `image`, the bytes of the chunk
    /// from the signature to the end of the checksum.
    ///
    /// # Errors
    ///
    /// Returns the errors [`checksummed`] returns.
    pub(super) fn parse(
        prefix: ParsedObjectHeaderPrefix,
        image: &'a [u8],
    ) -> Result<Self, FormatError> {
        Ok(Self {
            prefix,
            chunk: HeaderChunk {
                region: checksummed(image)?,
                records_start: prefix.consumed(),
                layout: prefix.prefix().layout,
            },
        })
    }
}

/// The message records of one chunk of a version 2 object header, chunk 0 or a continuation
/// block.
///
/// [`RootChunk::parse`] and [`continuation`](Self::continuation) verify the checksum of the chunk
/// where the `checksum` feature is enabled.
#[derive(Clone, Copy)]
pub(super) struct HeaderChunk<'a> {
    /// The bytes of the chunk before its checksum.
    region: &'a [u8],
    /// The offset of the first message record in `region`.
    records_start: usize,
    layout: MessageRecordLayout,
}

impl<'a> HeaderChunk<'a> {
    /// Returns the chunk of the continuation block `block`, from its `OCHK` signature to the end of
    /// its checksum, whose records are in `layout`.
    ///
    /// # Errors
    ///
    /// Returns the errors [`v2::continuation_block_messages`] returns, and the errors
    /// [`checksummed`] returns.
    pub(super) fn continuation(
        layout: MessageRecordLayout,
        block: &'a [u8],
    ) -> Result<Self, FormatError> {
        let records_start = v2::continuation_block_messages(block)?.start;
        Ok(Self {
            region: checksummed(block)?,
            records_start,
            layout,
        })
    }

    /// Associates the message bytes with the complete physical chunk `allocation`.
    ///
    /// `allocation` includes the prefix or signature and the trailing checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the message start is outside the chunk.
    /// Returns range errors from [`FileRange::new`] and [`FileRegion::new`].
    pub(super) fn observation(
        self,
        allocation: FileRange,
    ) -> Result<ObjectHeaderChunk<'a>, FormatError> {
        let records = self
            .region
            .get(self.records_start..)
            .ok_or(FormatError::UnexpectedEof {
                expected: self.records_start,
                available: self.region.len(),
            })?;
        let start = allocation
            .start()
            .checked_add(self.records_start.to_u64())?;
        Ok(ObjectHeaderChunk::new(
            allocation,
            FileRegion::new(FileRange::new(start, records.len().to_u64())?, records)?,
            Some(self.layout),
        ))
    }

    /// Classifies the chunk's message records under `context`.
    ///
    /// Yields errors from [`message_records`](Self::message_records) and
    /// [`ChunkRecord::classify`].
    pub(super) fn records(
        self,
        context: ParseContext,
    ) -> impl Iterator<Item = Result<ChunkRecord<'a>, FormatError>> {
        self.message_records()
            .map(move |record| ChunkRecord::classify(context, record?))
    }

    /// Yields records in chunk order, ending at a gap shorter than a record prefix.
    ///
    /// Yields [`FormatError::UnexpectedEof`] and ends if a complete prefix declares a body that
    /// extends into the chunk checksum or beyond it.
    fn message_records(self) -> impl Iterator<Item = Result<MessageRecord<'a>, FormatError>> {
        let mut next_start = Some(self.records_start);
        core::iter::from_fn(move || {
            let record = self
                .layout
                .next_message(self.region, next_start.take()?)
                .transpose()?;
            if let Ok(record) = &record {
                next_start = Some(record.body_range.end);
            }
            Some(record)
        })
    }
}

/// A message record of a chunk, by what a parse does with it.
pub(super) enum ChunkRecord<'a> {
    /// An Object Header Continuation message, which refers to a continuation block to read.
    Continuation(ObjectHeaderContinuation),
    /// A message of any other type, which a filter may keep.
    Message(MessageRecord<'a>),
    /// A Nil message, which a parse skips.
    Nil,
}

impl<'a> ChunkRecord<'a> {
    /// Classifies `record` by its type, and parses the body of a continuation message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedMessage`] if `record` is of a type this crate does not
    /// recognize and its flags mark it as one to reject under `context.access_mode`, and the errors
    /// [`ObjectHeaderContinuation::parse_prefix`] returns for a continuation message.
    fn classify(context: ParseContext, record: MessageRecord<'a>) -> Result<Self, FormatError> {
        if let Some(id) = record.msg_type.unknown_id()
            && record.flags.must_be_understood(context.access_mode)
        {
            return Err(FormatError::UnsupportedMessage(id));
        }
        Ok(match record.msg_type {
            MessageType::NIL => Self::Nil,
            MessageType::OBJECT_HEADER_CONTINUATION => {
                // The address is not narrowed here, so that a parse through a
                // `MetadataSource` can read a continuation block past 4 GiB on a
                // 32-bit host.
                Self::Continuation(
                    ObjectHeaderContinuation::decode_prefix(record.body, context.widths)?
                        .into_value(),
                )
            }
            _ => Self::Message(record),
        })
    }
}

/// Verifies the checksum that ends `image` and returns the bytes before it.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if `image` is shorter than the checksum, and
/// [`FormatError::ChecksumMismatch`] if the `checksum` feature is enabled and the checksum does
/// not match the bytes before it.
fn checksummed(image: &[u8]) -> Result<&[u8], FormatError> {
    checksum::verify_trailing(image)?;
    image
        .split_last_chunk::<CHECKSUM_LEN>()
        .map(|(covered, _)| covered)
        .ok_or(FormatError::UnexpectedEof {
            expected: CHECKSUM_LEN,
            available: image.len(),
        })
}

/// The length in bytes of the checksum that ends a chunk.
pub(in crate::object_header) const CHECKSUM_LEN: usize = 4;

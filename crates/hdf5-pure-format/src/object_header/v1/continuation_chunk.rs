use core::num::NonZeroU16;

use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::object_header::v1::chunk::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use crate::object_header::v1::encode::{self, ObjectHeaderV1ChunkEncoding};
use crate::object_header::v1::header_message::{
    self, MESSAGE_ALIGNMENT, ObjectHeaderV1ContinuationMessage,
};
use crate::object_header::v1::padding::V1ChunkPadding;
use crate::object_header::v1::records::CheckedV1Records;
use crate::object_header::v2::ObjectHeaderContinuation;
use crate::width::{self, FormatWidths};

#[derive(Debug)]
pub struct ObjectHeaderV1ContinuationChunk<'a> {
    widths: FormatWidths,
    records: CheckedV1Records<'a>,
    len: usize,
    padding: V1ChunkPadding,
    next: Option<ObjectHeaderContinuation>,
    message_count: NonZeroU16,
}

impl<'a> ObjectHeaderV1ContinuationChunk<'a> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(widths: FormatWidths, messages: &'a [u8]) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(messages)?;
        // H5O__cont_decode in H5Ocont.c, HDF5 2.2.0, rejects a zero-length continuation chunk, so
        // an empty version 1 continuation block emits one 8-byte NIL record.
        let chunk_len = if records.is_empty() {
            OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN
        } else {
            records.len()
        };
        Self::build(widths, chunk_len.to_u64(), records, None)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_length(
        widths: FormatWidths,
        chunk_len: u64,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(messages)?;
        Self::build(widths, chunk_len, records, None)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_continuation(
        widths: FormatWidths,
        chunk_len: u64,
        messages: &'a [u8],
        next: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(messages)?;
        header_message::require_v1_continuation(next, widths, 2)?;
        Self::build(widths, chunk_len, records, Some(next))
    }

    pub fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub fn continuation(&self) -> Option<ObjectHeaderContinuation> {
        self.next
    }

    pub fn message_count(&self) -> NonZeroU16 {
        self.message_count
    }

    pub fn encoding(&self) -> ObjectHeaderV1ChunkEncoding<'_> {
        let next = self.next.map(|continuation| {
            ObjectHeaderV1ContinuationMessage::from_checked(self.widths, continuation)
        });
        ObjectHeaderV1ChunkEncoding::continuation_checked(
            &self.records,
            self.len,
            self.padding,
            next,
        )
    }

    fn build(
        widths: FormatWidths,
        chunk_len: u64,
        records: CheckedV1Records<'a>,
        next: Option<ObjectHeaderContinuation>,
    ) -> Result<Self, FormatError> {
        if chunk_len < OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN.to_u64()
            || !chunk_len.is_multiple_of(MESSAGE_ALIGNMENT.to_u64())
        {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: chunk_len,
            });
        }
        if !width::length_width_holds(widths.lengths, chunk_len) {
            return Err(FormatError::LengthTooLarge {
                length: chunk_len,
                length_size: widths.lengths.get(),
            });
        }
        if chunk_len > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: chunk_len,
                target: "version 1 object header continuation chunk",
            });
        }
        let len = chunk_len.to_usize()?;
        let next_len = next.map_or(0, |_| ObjectHeaderV1ContinuationMessage::record_len(widths));
        let occupied = records.len().checked_add(next_len).ok_or(
            FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: chunk_len,
            },
        )?;
        let slack =
            len.checked_sub(occupied)
                .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                    index: 1,
                    length: chunk_len,
                })?;
        let padding = V1ChunkPadding::new(1, chunk_len, slack)?;
        let raw_count = records
            .count()
            .checked_add(padding.record_count())
            .and_then(|total| total.checked_add(usize::from(next.is_some())))
            .ok_or(FormatError::ValueTooLargeForRepresentation {
                value: u64::MAX,
                target: "the version 1 object header message count",
            })?;
        let count_u16 = encode::checked_message_count(raw_count)?;
        let message_count = NonZeroU16::new(count_u16).ok_or_else(|| {
            FormatError::Internal(
                "a non-empty version 1 continuation chunk has zero records".into(),
            )
        })?;
        Ok(Self {
            widths,
            records,
            len,
            padding,
            next,
            message_count,
        })
    }
}

impl Encode for ObjectHeaderV1ContinuationChunk<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.encoding().encode_into(output)
    }
}

impl Sealed for ObjectHeaderV1ContinuationChunk<'_> {}

#[cfg(test)]
#[path = "tests/continuation_chunk.rs"]
mod tests;

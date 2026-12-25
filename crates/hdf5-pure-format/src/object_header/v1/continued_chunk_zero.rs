use core::num::{NonZeroU16, NonZeroUsize};
use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;

use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::object_header::v1::chunk::{
    OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN, ObjectHeaderV1RootChunk,
};
use crate::object_header::v1::encode::{self, ObjectHeaderV1ChunkEncoding};
use crate::object_header::v1::header_message::{
    self, MESSAGE_ALIGNMENT, ObjectHeaderV1ContinuationMessage,
};
use crate::object_header::v1::padding::V1ChunkPadding;
use crate::object_header::v1::prefix::OBJECT_HEADER_V1_PREFIX_LEN;
use crate::object_header::v1::records::CheckedV1Records;
use crate::object_header::v2::ObjectHeaderContinuation;
use crate::width::FormatWidths;

#[derive(Debug)]
pub struct ObjectHeaderV1ContinuedChunkZero<'a> {
    message_count: u16,
    chunk_message_count: u16,
    reference_count: u32,
    header_size: u32,
    widths: FormatWidths,
    len: usize,
    records: CheckedV1Records<'a>,
    padding: V1ChunkPadding,
    continuation: ObjectHeaderContinuation,
}

impl<'a> ObjectHeaderV1ContinuedChunkZero<'a> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format sizing helper behind #[doc(hidden)] __private"
    )]
    pub fn minimum_chunk_len(
        widths: FormatWidths,
        retained_records_len: usize,
    ) -> Result<usize, FormatError> {
        let continuation_len = ObjectHeaderV1ContinuationMessage::record_len(widths);
        let payload = retained_records_len
            .checked_add(continuation_len)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: retained_records_len.to_u64(),
                length: continuation_len.to_u64(),
            })?;
        let chunk_len = OBJECT_HEADER_V1_PREFIX_LEN
            .checked_add(payload)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: OBJECT_HEADER_V1_PREFIX_LEN.to_u64(),
                length: payload.to_u64(),
            })?;
        if !retained_records_len.is_multiple_of(MESSAGE_ALIGNMENT)
            || u32::try_from(payload).is_err()
        {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk_len.to_u64(),
            });
        }
        Ok(chunk_len)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format range helper behind #[doc(hidden)] __private"
    )]
    pub fn switch_physical_range(
        chunk_start: PhysicalAddress,
        switch: Range<usize>,
    ) -> Result<FileRange, FormatError> {
        FileRange::new(
            chunk_start.checked_add(switch.start.to_u64())?,
            switch.len().to_u64(),
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_minimum_len(
        reference_count: u32,
        widths: FormatWidths,
        retained_messages: &'a [u8],
        continuation: ObjectHeaderContinuation,
        continuation_message_count: NonZeroU16,
    ) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(retained_messages)?;
        let len = Self::minimum_chunk_len(widths, records.len())?;
        Self::build(
            reference_count,
            widths,
            len.to_u64(),
            records,
            continuation,
            continuation_message_count,
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(
        reference_count: u32,
        widths: FormatWidths,
        chunk_len: u64,
        retained_messages: &'a [u8],
        continuation: ObjectHeaderContinuation,
        continuation_message_count: NonZeroU16,
    ) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(retained_messages)?;
        Self::build(
            reference_count,
            widths,
            chunk_len,
            records,
            continuation,
            continuation_message_count,
        )
    }

    pub fn reference_count(&self) -> u32 {
        self.reference_count
    }

    pub fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub fn header_size(&self) -> u32 {
        self.header_size
    }

    pub fn message_count(&self) -> u16 {
        self.message_count
    }

    pub fn chunk_message_count(&self) -> u16 {
        self.chunk_message_count
    }

    pub fn continuation(&self) -> ObjectHeaderContinuation {
        self.continuation
    }

    pub fn retained_records_range(&self) -> Range<usize> {
        OBJECT_HEADER_V1_PREFIX_LEN..OBJECT_HEADER_V1_PREFIX_LEN + self.records.len()
    }

    pub fn continuation_body_range(&self) -> Range<usize> {
        let start = self.continuation_body_start();
        start..start + ObjectHeaderContinuation::body_len(self.widths)
    }

    pub fn continuation_switch_range(&self) -> Range<usize> {
        self.continuation_body_range()
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn encode_switch_into(
        &self,
        previous: ObjectHeaderV1RootChunk<'_>,
        output: &mut [u8],
    ) -> Result<Range<usize>, FormatError> {
        self.encoding().encode_switch_into(previous, output)
    }

    pub fn encoding(&self) -> ObjectHeaderV1ChunkEncoding<'_> {
        ObjectHeaderV1ChunkEncoding::root_checked(
            self.message_count,
            self.reference_count,
            self.header_size,
            &self.records,
            self.len,
            self.padding,
            Some(ObjectHeaderV1ContinuationMessage::from_checked(
                self.widths,
                self.continuation,
            )),
        )
    }

    fn build(
        reference_count: u32,
        widths: FormatWidths,
        chunk_len: u64,
        records: CheckedV1Records<'a>,
        continuation: ObjectHeaderContinuation,
        continuation_message_count: NonZeroU16,
    ) -> Result<Self, FormatError> {
        header_message::require_v1_continuation(continuation, widths, 1)?;
        let (len, header_size) =
            encode::checked_root_chunk_len(chunk_len, "version 1 object header chunk 0")?;
        let continuation_len = ObjectHeaderV1ContinuationMessage::record_len(widths);
        let occupied = OBJECT_HEADER_V1_PREFIX_LEN
            .checked_add(records.len())
            .and_then(|total| total.checked_add(continuation_len))
            .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk_len,
            })?;
        let slack =
            len.checked_sub(occupied)
                .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                    index: 0,
                    length: chunk_len,
                })?;
        let padding = V1ChunkPadding::new(0, chunk_len, slack)?;
        let chunk_messages = records
            .count()
            .checked_add(padding.record_count())
            .and_then(|total| total.checked_add(1))
            .ok_or(FormatError::ValueTooLargeForRepresentation {
                value: u64::MAX,
                target: "the version 1 object header message count",
            })?;
        let total_messages = chunk_messages
            .checked_add(NonZeroUsize::from(continuation_message_count).get())
            .ok_or(FormatError::ValueTooLargeForRepresentation {
                value: u64::MAX,
                target: "the version 1 object header message count",
            })?;
        let message_count = encode::checked_message_count(total_messages)?;
        let chunk_message_count = encode::checked_message_count(chunk_messages)?;
        Ok(Self {
            message_count,
            chunk_message_count,
            reference_count,
            header_size,
            widths,
            len,
            records,
            padding,
            continuation,
        })
    }

    fn continuation_body_start(&self) -> usize {
        OBJECT_HEADER_V1_PREFIX_LEN
            + self.records.len()
            + self.padding.encoded_len()
            + OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN
    }
}

impl Encode for ObjectHeaderV1ContinuedChunkZero<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.encoding().encode_into(output)
    }
}

impl Sealed for ObjectHeaderV1ContinuedChunkZero<'_> {}

#[cfg(test)]
#[path = "tests/continued_chunk_zero.rs"]
mod tests;

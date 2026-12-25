use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::message_type::MessageType;
use crate::object_header::v2::continuation::MIN_CONTINUATION_CHUNK_LEN;
use crate::object_header::v2::{MessageRecordLayout, ObjectHeaderContinuation};
use crate::width::{self, FormatWidths};

use super::chunk::ChunkPadding;
use super::encode::{ContinuationTarget, ObjectHeaderChunkEncoding};
use super::records::CheckedRecords;

#[derive(Debug)]
pub struct ObjectHeaderContinuationChunk<'a> {
    layout: MessageRecordLayout,
    widths: FormatWidths,
    records: CheckedRecords<'a>,
    trailing: Option<TrailingRecord<'a>>,
    len: usize,
    padding: ChunkPadding,
    next: Option<ObjectHeaderContinuation>,
}

impl<'a> ObjectHeaderContinuationChunk<'a> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(
        layout: MessageRecordLayout,
        widths: FormatWidths,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(layout, messages)?;
        let len = MIN_CONTINUATION_CHUNK_LEN
            .checked_add(records.len())
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: MIN_CONTINUATION_CHUNK_LEN.to_u64(),
                length: records.len().to_u64(),
            })?;
        let chunk_len = len.to_u64();
        Self::build(layout, widths, chunk_len, records, None)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_length(
        layout: MessageRecordLayout,
        widths: FormatWidths,
        chunk_len: u64,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(layout, messages)?;
        Self::build(layout, widths, chunk_len, records, None)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_continuation(
        layout: MessageRecordLayout,
        widths: FormatWidths,
        chunk_len: u64,
        messages: &'a [u8],
        next: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(layout, messages)?;
        next.require_widths(widths)?;
        if next.length() < MIN_CONTINUATION_CHUNK_LEN.to_u64() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 2,
                length: next.length(),
            });
        }
        Self::build(layout, widths, chunk_len, records, Some(next))
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_nil_before_trailing(
        layout: MessageRecordLayout,
        widths: FormatWidths,
        leading_messages: &'a [u8],
        nil_record_len: usize,
        trailing_message: &'a [u8],
    ) -> Result<Self, FormatError> {
        let leading = CheckedRecords::parse(layout, leading_messages)?;
        let trailing = CheckedRecords::parse(layout, trailing_message)?;
        if trailing.is_empty() {
            return Err(FormatError::Internal(
                "trailing message for NIL-padded continuation chunk is empty".into(),
            ));
        }
        let nil_body_size = if nil_record_len == 0 {
            None
        } else {
            let body_len = nil_record_len
                .checked_sub(layout.prefix_len())
                .ok_or_else(|| {
                    FormatError::Internal(
                        "NIL padding record length is shorter than its prefix".into(),
                    )
                })?;
            if body_len > OBJECT_HEADER_MESSAGE_MAX {
                return Err(FormatError::ObjectHeaderMessageTooLarge {
                    message_type: MessageType::NIL.to_u16(),
                    size: body_len,
                });
            }
            let body_size = u16::try_from(body_len).map_err(|_error| {
                FormatError::ObjectHeaderMessageTooLarge {
                    message_type: MessageType::NIL.to_u16(),
                    size: body_len,
                }
            })?;
            Some(body_size)
        };
        let len = MIN_CONTINUATION_CHUNK_LEN
            .checked_add(leading.len())
            .and_then(|total| total.checked_add(nil_record_len))
            .and_then(|total| total.checked_add(trailing.len()))
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: MIN_CONTINUATION_CHUNK_LEN.to_u64(),
                length: leading.len().to_u64(),
            })?;
        let chunk_len = len.to_u64();
        if !width::length_width_holds(widths.lengths, chunk_len) {
            return Err(FormatError::LengthTooLarge {
                length: chunk_len,
                length_size: widths.lengths.get(),
            });
        }
        if chunk_len > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: chunk_len,
                target: "object header continuation chunk",
            });
        }
        Ok(Self {
            layout,
            widths,
            records: leading,
            trailing: Some(TrailingRecord {
                nil_body_len: nil_body_size,
                records: trailing,
            }),
            len,
            padding: ChunkPadding::Gap(0),
            next: None,
        })
    }

    pub fn layout(&self) -> MessageRecordLayout {
        self.layout
    }

    pub fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub fn continuation(&self) -> Option<ObjectHeaderContinuation> {
        self.next
    }

    pub fn encoding(&self) -> ObjectHeaderChunkEncoding<'_> {
        let next = self.next.map(|continuation| ContinuationTarget {
            continuation,
            widths: self.widths,
        });
        match &self.trailing {
            Some(trailing) => ObjectHeaderChunkEncoding::continuation_with_nil_before_trailing(
                self.layout,
                &self.records,
                trailing.nil_body_len,
                &trailing.records,
                self.len,
            ),
            None => ObjectHeaderChunkEncoding::continuation_checked(
                self.layout,
                &self.records,
                self.len,
                self.padding,
                next,
            ),
        }
    }

    fn build(
        layout: MessageRecordLayout,
        widths: FormatWidths,
        chunk_len: u64,
        records: CheckedRecords<'a>,
        next: Option<ObjectHeaderContinuation>,
    ) -> Result<Self, FormatError> {
        if !width::length_width_holds(widths.lengths, chunk_len) {
            return Err(FormatError::LengthTooLarge {
                length: chunk_len,
                length_size: widths.lengths.get(),
            });
        }
        if chunk_len > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: chunk_len,
                target: "object header continuation chunk",
            });
        }
        let len = chunk_len.to_usize()?;
        let next_len = next.map_or(0, |_| ObjectHeaderContinuation::record_len(layout, widths));
        let occupied = MIN_CONTINUATION_CHUNK_LEN
            .checked_add(records.len())
            .and_then(|total| total.checked_add(next_len))
            .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: chunk_len,
            })?;
        let slack =
            len.checked_sub(occupied)
                .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                    index: 1,
                    length: chunk_len,
                })?;
        // H5O__chunk_deserialize in H5Ocache.c, HDF5 2.2.0, checks for a trailing gap only after
        // decoding a message record, so a chunk with no records and a nonzero gap shorter than a
        // record prefix fails to deserialize.
        if records.is_empty() && next.is_none() && slack > 0 && slack < layout.prefix_len() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: chunk_len,
            });
        }
        let padding = ChunkPadding::new(layout, slack)?;
        Ok(Self {
            layout,
            widths,
            records,
            trailing: None,
            len,
            padding,
            next,
        })
    }
}

impl Encode for ObjectHeaderContinuationChunk<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.encoding().encode_into(output)
    }
}

impl Sealed for ObjectHeaderContinuationChunk<'_> {}

#[derive(Debug)]
struct TrailingRecord<'a> {
    nil_body_len: Option<u16>,
    records: CheckedRecords<'a>,
}

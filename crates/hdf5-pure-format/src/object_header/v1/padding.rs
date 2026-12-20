use crate::error::FormatError;
use crate::object_header::v1::chunk::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use crate::object_header::v1::header_message::{
    MAX_MESSAGE_BODY_U16, MESSAGE_ALIGNMENT, OBJECT_HEADER_V1_MESSAGE_BODY_MAX,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct V1ChunkPadding {
    full_records: usize,
    tail_body: Option<u16>,
}

impl V1ChunkPadding {
    pub(super) fn new(index: usize, chunk_len: u64, slack: usize) -> Result<Self, FormatError> {
        if !slack.is_multiple_of(MESSAGE_ALIGNMENT) {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index,
                length: chunk_len,
            });
        }
        let full_records = slack / MAX_NIL_RECORD_LEN;
        let remainder = slack % MAX_NIL_RECORD_LEN;
        let tail_body = if remainder == 0 {
            None
        } else {
            let body = remainder
                .checked_sub(OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN)
                .and_then(|value| u16::try_from(value).ok())
                .ok_or_else(|| {
                    FormatError::Internal("version 1 NIL padding remainder out of range".into())
                })?;
            Some(body)
        };
        Ok(Self {
            full_records,
            tail_body,
        })
    }

    pub(super) const fn encoded_len(self) -> usize {
        self.full_records * MAX_NIL_RECORD_LEN
            + match self.tail_body {
                Some(body) => OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + body as usize,
                None => 0,
            }
    }

    pub(super) const fn record_count(self) -> usize {
        self.full_records + if self.tail_body.is_some() { 1 } else { 0 }
    }

    pub(super) const fn full_records(self) -> usize {
        self.full_records
    }

    pub(super) const fn tail_body(self) -> Option<u16> {
        self.tail_body
    }
}

pub(super) const MAX_NIL_RECORD_LEN: usize =
    OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + OBJECT_HEADER_V1_MESSAGE_BODY_MAX;
pub(super) const MAX_NIL_BODY_U16: u16 = MAX_MESSAGE_BODY_U16;

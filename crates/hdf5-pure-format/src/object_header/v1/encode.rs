use core::ops::Range;

use crate::bytes::{SliceWriter, UnexpectedEof};
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::chunk::{
    OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN, ObjectHeaderV1RootChunk,
};
use crate::object_header::v1::header_message::{
    self, MESSAGE_ALIGNMENT, ObjectHeaderV1ContinuationMessage,
};
use crate::object_header::v1::padding::{MAX_NIL_BODY_U16, V1ChunkPadding};
use crate::object_header::v1::prefix::{OBJECT_HEADER_V1_PREFIX_LEN, ObjectHeaderV1Prefix};
use crate::object_header::v1::records::CheckedV1Records;

#[derive(Clone, Copy, Debug)]
pub struct ObjectHeaderV1ChunkEncoding<'a> {
    len: usize,
    kind: ChunkKind<'a>,
}

impl<'a> ObjectHeaderV1ChunkEncoding<'a> {
    pub(super) fn root_checked(
        message_count: u16,
        reference_count: u32,
        header_size: u32,
        records: &'a CheckedV1Records<'a>,
        len: usize,
        padding: V1ChunkPadding,
        next: Option<ObjectHeaderV1ContinuationMessage>,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Root {
                message_count,
                reference_count,
                header_size,
                records,
                padding,
                next,
            },
        }
    }

    pub(super) fn continuation_checked(
        records: &'a CheckedV1Records<'a>,
        len: usize,
        padding: V1ChunkPadding,
        next: Option<ObjectHeaderV1ContinuationMessage>,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Continuation {
                records,
                padding,
                next,
            },
        }
    }

    pub(super) fn write_into_exact(&self, chunk: &mut [u8]) {
        assert_eq!(
            chunk.len(),
            self.len,
            "a planned version 1 header chunk has its exact owned length"
        );
        let mut output = SliceWriter::new(chunk);
        match self.kind {
            ChunkKind::Root {
                message_count,
                reference_count,
                header_size,
                records,
                padding,
                next,
            } => {
                ObjectHeaderV1Prefix::write_into(
                    output.take(OBJECT_HEADER_V1_PREFIX_LEN),
                    message_count,
                    reference_count,
                    header_size,
                );
                write_records(&mut output, records);
                write_padding(&mut output, padding);
                if let Some(continuation) = next {
                    continuation.write_into_exact(output.take(continuation.encoded_len()));
                }
            }
            ChunkKind::Continuation {
                records,
                padding,
                next,
            } => {
                write_records(&mut output, records);
                write_padding(&mut output, padding);
                if let Some(continuation) = next {
                    continuation.write_into_exact(output.take(continuation.encoded_len()));
                }
            }
        }
        assert!(
            output.is_empty(),
            "a planned version 1 header chunk has its exact owned length"
        );
    }

    pub(super) fn encode_switch_into(
        &self,
        previous: ObjectHeaderV1RootChunk<'_>,
        output: &mut [u8],
    ) -> Result<Range<usize>, FormatError> {
        if self.len > previous.frame().chunk_len() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: self.len.to_u64(),
            });
        }
        let available = output.len();
        let encoded = output
            .get_mut(..self.len)
            .ok_or(FormatError::UnexpectedEof {
                expected: self.len,
                available,
            })?;
        self.write_into_exact(encoded);
        Ok(diff_range(encoded, &previous.frame().bytes()[..self.len]))
    }
}

impl Encode for ObjectHeaderV1ChunkEncoding<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let available = output.len();
        let chunk = output
            .get_mut(..self.len)
            .ok_or_else(|| UnexpectedEof::new(self.len, available))?;
        self.write_into_exact(chunk);
        Ok(self.len)
    }
}

impl Sealed for ObjectHeaderV1ChunkEncoding<'_> {}

#[derive(Clone, Copy, Debug)]
enum ChunkKind<'a> {
    Root {
        message_count: u16,
        reference_count: u32,
        header_size: u32,
        records: &'a CheckedV1Records<'a>,
        padding: V1ChunkPadding,
        next: Option<ObjectHeaderV1ContinuationMessage>,
    },
    Continuation {
        records: &'a CheckedV1Records<'a>,
        padding: V1ChunkPadding,
        next: Option<ObjectHeaderV1ContinuationMessage>,
    },
}

fn write_records(output: &mut SliceWriter<'_>, records: &CheckedV1Records<'_>) {
    for slice in records.slices() {
        output.write_bytes(slice);
    }
}

fn write_padding(output: &mut SliceWriter<'_>, padding: V1ChunkPadding) {
    for _ in 0..padding.full_records() {
        header_message::write_record_prefix(
            output.take(OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN),
            MessageType::NIL,
            MAX_NIL_BODY_U16,
            MessageFlags::NONE,
        );
        output.take(usize::from(MAX_NIL_BODY_U16)).fill(0);
    }
    if let Some(body_len) = padding.tail_body() {
        header_message::write_record_prefix(
            output.take(OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN),
            MessageType::NIL,
            body_len,
            MessageFlags::NONE,
        );
        output.take(usize::from(body_len)).fill(0);
    }
}

fn diff_range(encoded: &[u8], previous: &[u8]) -> Range<usize> {
    debug_assert_eq!(encoded.len(), previous.len());
    let Some(start) = encoded
        .iter()
        .zip(previous)
        .position(|(new, old)| new != old)
    else {
        return encoded.len()..encoded.len();
    };
    let end = encoded
        .iter()
        .zip(previous)
        .rposition(|(new, old)| new != old)
        .map_or(start + 1, |last| last + 1);
    start..end
}

pub(super) fn checked_message_count(count: usize) -> Result<u16, FormatError> {
    u16::try_from(count).map_err(|_error| FormatError::ValueTooLargeForRepresentation {
        value: count.to_u64(),
        target: "the version 1 object header message count",
    })
}

pub(super) fn checked_root_chunk_len(
    chunk_len: u64,
    target: &'static str,
) -> Result<(usize, u32), FormatError> {
    let prefix_len = OBJECT_HEADER_V1_PREFIX_LEN.to_u64();
    let Some(header_size_u64) = chunk_len.checked_sub(prefix_len) else {
        return Err(FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        });
    };
    if !header_size_u64.is_multiple_of(MESSAGE_ALIGNMENT.to_u64()) {
        return Err(FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        });
    }
    let header_size = u32::try_from(header_size_u64).map_err(|_error| {
        FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        }
    })?;
    if chunk_len > isize::MAX as u64 {
        return Err(FormatError::ValueTooLargeForPlatform {
            value: chunk_len,
            target,
        });
    }
    let len = chunk_len.to_usize()?;
    Ok((len, header_size))
}

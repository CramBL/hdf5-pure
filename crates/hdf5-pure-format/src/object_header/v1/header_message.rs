use alloc::vec::Vec;
use core::ops::Range;

use crate::attribute_message;
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::link;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::chunk::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use crate::object_header::v2::{MessageBody, ObjectHeaderContinuation, ShareableMessageType};
use crate::shared_message;
use crate::width::FormatWidths;

#[derive(Debug)]
pub struct HeaderMessageV1<B> {
    message_type: MessageType,
    aligned_body_len: u16,
    flags: MessageFlags,
    payload_len: usize,
    body: B,
}

impl<B: MessageBody> HeaderMessageV1<B> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(flags: MessageFlags, body: B) -> Result<Self, FormatError> {
        let message_type = B::MESSAGE_TYPE;
        // H5O__chunk_deserialize in H5Ocache.c, HDF5 2.2.0, rejects reference-count messages in
        // version 1 object headers because the count lives in the 16-byte prefix.
        if message_type == MessageType::OBJECT_REFERENCE_COUNT {
            return Err(FormatError::UnsupportedMessage(message_type.to_u16()));
        }
        let payload_len = body.encoded_len();
        let aligned_body_len = checked_v1_body_len(message_type, payload_len)?;
        if flags.is_shared() {
            return Err(FormatError::SharedFlagForInlineMessage {
                message_type: message_type.to_u16(),
                flags: flags.get(),
            });
        }
        Ok(Self {
            message_type,
            aligned_body_len,
            flags,
            payload_len,
            body,
        })
    }
}

impl<'a> HeaderMessageV1<&'a [u8]> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn raw(
        flags: MessageFlags,
        message_type: MessageType,
        body: &'a [u8],
    ) -> Result<Self, FormatError> {
        let payload_len = body.len();
        let aligned_body_len = checked_v1_body_len(message_type, payload_len)?;
        Ok(Self {
            message_type,
            aligned_body_len,
            flags,
            payload_len,
            body,
        })
    }
}

impl HeaderMessageV1<shared_message::write::SharedReference> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn shared(
        flags: MessageFlags,
        message_type: ShareableMessageType,
        reference: shared_message::write::SharedReference,
    ) -> Result<Self, FormatError> {
        let resolved_type = message_type.message_type();
        // H5O__chunk_deserialize in H5Ocache.c, HDF5 2.2.0, rejects the shared flag combined with
        // the forbid-sharing flag.
        if flags.contains(MessageFlags::FORBID_SHARING) {
            return Err(FormatError::SharedMessageForbidsSharing {
                message_type: resolved_type.to_u16(),
                flags: flags.get(),
            });
        }
        let payload_len = reference.encoded_len();
        let aligned_body_len = checked_v1_body_len(resolved_type, payload_len)?;
        Ok(Self {
            message_type: resolved_type,
            aligned_body_len,
            flags: flags | MessageFlags::SHARED,
            payload_len,
            body: reference,
        })
    }
}

impl<B> HeaderMessageV1<B> {
    pub fn encoded_size(&self) -> usize {
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + usize::from(self.aligned_body_len)
    }

    pub fn aligned_body_len(&self) -> u16 {
        self.aligned_body_len
    }
}

impl<B: Encode<Error: Into<FormatError>>> HeaderMessageV1<B> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        self.encode_into(output)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn append_to(&self, output: &mut Vec<u8>) -> Result<(), FormatError> {
        let len = self.encoded_size();
        output
            .try_reserve(len)
            .map_err(|source| FormatError::AllocationFailed {
                values: len,
                source,
            })?;
        let start = output.len();
        output.resize(start + len, 0);
        let result = self.write_record(&mut output[start..]);
        if result.is_err() {
            output.truncate(start);
        }
        result
    }

    fn write_record(&self, output: &mut [u8]) -> Result<(), FormatError> {
        let (prefix, aligned_body) = output.split_at_mut(OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN);
        let (payload, padding) = aligned_body.split_at_mut(self.payload_len);
        self.body.encode_into(payload).map_err(Into::into)?;
        padding.fill(0);
        write_record_prefix(prefix, self.message_type, self.aligned_body_len, self.flags);
        Ok(())
    }
}

impl HeaderMessageV1<link::write::Link<'_>> {
    pub fn hard_link_address_range(&self) -> Option<Range<usize>> {
        self.body.hard_link_address_range().map(|field| {
            OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + field.start
                ..OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + field.end
        })
    }
}

impl HeaderMessageV1<attribute_message::write::AttributeBody<'_>> {
    pub fn datatype_range(&self) -> Range<usize> {
        let datatype = self.body.fields().datatype();
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + datatype.start
            ..OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + datatype.end
    }

    pub fn value_range(&self) -> Range<usize> {
        let values = self.body.fields().values();
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + values.start
            ..OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + values.end
    }
}

impl<B: Encode<Error: Into<FormatError>>> Encode for HeaderMessageV1<B> {
    type Error = FormatError;

    fn encoded_len(&self) -> usize {
        self.encoded_size()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let len = self.encoded_len();
        let available = output.len();
        let destination = output
            .get_mut(..len)
            .ok_or_else(|| UnexpectedEof::new(len, available))?;
        self.write_record(destination)?;
        Ok(len)
    }
}

impl<B> Sealed for HeaderMessageV1<B> {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderV1ContinuationMessage {
    widths: FormatWidths,
    continuation: ObjectHeaderContinuation,
}

impl ObjectHeaderV1ContinuationMessage {
    pub const fn aligned_body_len(widths: FormatWidths) -> usize {
        Self::aligned_body_len_u16(widths) as usize
    }

    pub const fn record_len(widths: FormatWidths) -> usize {
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + Self::aligned_body_len(widths)
    }

    const fn aligned_body_len_u16(widths: FormatWidths) -> u16 {
        if ObjectHeaderContinuation::body_len(widths) <= MESSAGE_ALIGNMENT {
            8
        } else {
            16
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(
        widths: FormatWidths,
        continuation: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        require_v1_continuation(continuation, widths, 1)?;
        Ok(Self {
            widths,
            continuation,
        })
    }

    pub fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub fn continuation(&self) -> ObjectHeaderContinuation {
        self.continuation
    }

    pub(super) const fn from_checked(
        widths: FormatWidths,
        continuation: ObjectHeaderContinuation,
    ) -> Self {
        Self {
            widths,
            continuation,
        }
    }

    pub(super) fn write_into_exact(self, output: &mut [u8]) {
        let raw_body_len = ObjectHeaderContinuation::body_len(self.widths);
        let body_size = Self::aligned_body_len_u16(self.widths);
        assert_eq!(
            output.len(),
            OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + usize::from(body_size),
            "a version 1 continuation message has its exact aligned record length"
        );
        let (prefix, body) = output.split_at_mut(OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN);
        write_record_prefix(
            prefix,
            MessageType::OBJECT_HEADER_CONTINUATION,
            body_size,
            MessageFlags::NONE,
        );
        let (fields, padding) = body.split_at_mut(raw_body_len);
        self.continuation.encode_body_into(self.widths, fields);
        padding.fill(0);
    }
}

impl Encode for ObjectHeaderV1ContinuationMessage {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        Self::record_len(self.widths)
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let len = self.encoded_len();
        let available = output.len();
        let destination = output
            .get_mut(..len)
            .ok_or_else(|| UnexpectedEof::new(len, available))?;
        self.write_into_exact(destination);
        Ok(len)
    }
}

impl Sealed for ObjectHeaderV1ContinuationMessage {}

pub(super) fn write_record_prefix(
    output: &mut [u8],
    message_type: MessageType,
    aligned_body_len: u16,
    flags: MessageFlags,
) {
    assert_eq!(
        output.len(),
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN,
        "a version 1 message record prefix is 8 bytes"
    );
    let [type_0, type_1] = message_type.to_u16().to_le_bytes();
    let [size_0, size_1] = aligned_body_len.to_le_bytes();
    output.copy_from_slice(&[type_0, type_1, size_0, size_1, flags.get(), 0, 0, 0]);
}

pub(super) fn require_v1_continuation(
    continuation: ObjectHeaderContinuation,
    widths: FormatWidths,
    chunk_index: usize,
) -> Result<(), FormatError> {
    continuation.require_widths(widths)?;
    // H5O__cont_decode in H5Ocont.c and H5O__chunk_deserialize in H5Ocache.c, HDF5 2.2.0, reject
    // zero-length continuation blocks and sub-8-byte gaps in version 1 object headers.
    let length = continuation.length();
    if length < OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN.to_u64()
        || !length.is_multiple_of(MESSAGE_ALIGNMENT.to_u64())
    {
        return Err(FormatError::InvalidObjectHeaderChunkLength {
            index: chunk_index,
            length,
        });
    }
    Ok(())
}

fn checked_v1_body_len(message_type: MessageType, payload_len: usize) -> Result<u16, FormatError> {
    let aligned = align_up_8(payload_len).ok_or(FormatError::ObjectHeaderMessageTooLarge {
        message_type: message_type.to_u16(),
        size: payload_len,
    })?;
    if aligned > OBJECT_HEADER_V1_MESSAGE_BODY_MAX {
        return Err(FormatError::ObjectHeaderMessageTooLarge {
            message_type: message_type.to_u16(),
            size: aligned,
        });
    }
    u16::try_from(aligned).map_err(|_error| FormatError::ObjectHeaderMessageTooLarge {
        message_type: message_type.to_u16(),
        size: aligned,
    })
}

const fn align_up_8(len: usize) -> Option<usize> {
    let rem = len % MESSAGE_ALIGNMENT;
    if rem == 0 {
        Some(len)
    } else {
        len.checked_add(MESSAGE_ALIGNMENT - rem)
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_prefix_one`, version 4.0, aligns version 1 message
// bodies to 8-byte boundaries inside a 16-bit size field, so the largest valid body size is 65528.
pub const OBJECT_HEADER_V1_MESSAGE_BODY_MAX: usize = 65_528;

pub(super) const MESSAGE_ALIGNMENT: usize = 8;
pub(super) const MAX_MESSAGE_BODY_U16: u16 = 65_528;

#[cfg(test)]
#[path = "tests/header_message.rs"]
mod tests;

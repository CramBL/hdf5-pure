use core::iter::FusedIterator;

use crate::bytes::ByteCursor;
use crate::codec::{DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v1::prefix::HeaderPrefix;
use crate::object_header::{BorrowedBody, ObjectHeaderVersion};

/// The root chunk of a version 1 object header: the 16-byte prefix from the version byte, and the
/// message records the Object Header Size field declares.
///
/// The chunk is defined in "Version 1 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
#[derive(Debug)]
pub(super) struct RootChunk<'a> {
    prefix: HeaderPrefix,
    frame: ChunkFrame<'a>,
}

impl<'a> RootChunk<'a> {
    pub(super) fn prefix(&self) -> &HeaderPrefix {
        &self.prefix
    }

    /// Returns the frame of the chunk, whose records start after the prefix.
    pub(super) fn frame(&self) -> ChunkFrame<'a> {
        self.frame
    }
}

impl<'a> DecodePrefix<'a> for RootChunk<'a> {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &'a [u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let (prefix, records_start) = HeaderPrefix::decode_prefix(input, ())?.into_parts();
        let chunk = ByteCursor::new(input).take(prefix.chunk_len().to_usize()?)?;
        let frame = ChunkFrame {
            bytes: chunk,
            records_start,
            records: ByteCursor::with_position(chunk, records_start)?.remaining(),
        };
        Ok(Parsed::from_prefix(Self { prefix, frame }, chunk))
    }
}

impl Sealed for RootChunk<'_> {}

/// One chunk of a version 1 object header, the root chunk or a continuation block, and the offset
/// of its first message record.
///
/// A version 1 chunk has no signature, checksum, or gap, and a continuation block consists of
/// message records alone. [`records`](Self::records) reads to the end of the chunk and reports a
/// partial record prefix as an error. `H5O__chunk_deserialize` rejects a gap in a version 1 header
/// (`H5Ocache.c`, HDF5 2.2.0).
#[derive(Clone, Copy, Debug)]
pub(super) struct ChunkFrame<'a> {
    bytes: &'a [u8],
    records_start: usize,
    records: &'a [u8],
}

impl<'a> ChunkFrame<'a> {
    /// Returns an iterator over the message records, with error positions from the start of the
    /// chunk.
    pub(super) fn records(self) -> MessageRecords<'a> {
        MessageRecords {
            chunk: self.bytes,
            next: Some(self.records_start),
        }
    }

    /// Returns the offset of the first message record: 16 in the root chunk, 0 in a continuation
    /// block.
    pub(super) fn records_start(self) -> usize {
        self.records_start
    }

    /// Returns the bytes from the first message record to the end of the chunk.
    pub(super) fn records_region(self) -> &'a [u8] {
        self.records
    }
}

impl<'a> DecodeFrame<'a> for ChunkFrame<'a> {
    type Context = ();
    type Error = FormatError;

    fn decode_frame(block: &'a [u8], (): ()) -> Result<Self, FormatError> {
        Ok(Self {
            bytes: block,
            records_start: 0,
            records: block,
        })
    }
}

impl Sealed for ChunkFrame<'_> {}

/// A version 1 object header message with a complete, aligned body.
///
/// The body borrows from the current header chunk. The type, size, flags,
/// reserved bytes, and data layout are defined in "Version 1 Data Object
/// Header Prefix" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MessageRecord<'a> {
    msg_type: MessageType,
    flags: MessageFlags,
    body: &'a [u8],
}

impl<'a> MessageRecord<'a> {
    /// Reads the record at the position of `cursor` and moves `cursor` past its body.
    ///
    /// Checks that the declared body length is a multiple of eight before it reads the body.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidObjectHeaderMessageSize`] if the declared body length is not
    /// a multiple of eight, and [`FormatError::UnexpectedEof`], with positions from the start of
    /// the buffer of `cursor`, if the buffer ends inside the prefix or the body.
    fn read(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        let mut prefix = ByteCursor::new(cursor.take(MESSAGE_PREFIX_LEN)?);
        let msg_type = MessageType::from_u16(prefix.u16()?);
        let body_len = prefix.u16()?;
        let flags = MessageFlags::new(prefix.u8()?);
        if !body_len.is_multiple_of(MESSAGE_ALIGNMENT) {
            return Err(FormatError::InvalidObjectHeaderMessageSize(body_len));
        }
        Ok(Self {
            msg_type,
            flags,
            body: cursor.take(usize::from(body_len))?,
        })
    }

    pub(super) fn msg_type(&self) -> MessageType {
        self.msg_type
    }

    pub(super) fn flags(&self) -> MessageFlags {
        self.flags
    }

    pub(super) fn body(&self) -> &'a [u8] {
        self.body
    }

    pub(super) fn body_with_origin(&self) -> BorrowedBody<'a> {
        BorrowedBody::object_header_record(self.body, ObjectHeaderVersion::One)
    }
}

impl<'a> DecodePrefix<'a> for MessageRecord<'a> {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &'a [u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let record = Self::read(&mut cursor)?;
        Ok(Parsed::from_cursor(record, &cursor))
    }
}

impl Sealed for MessageRecord<'_> {}

/// An iterator over the message records of a version 1 chunk, from [`ChunkFrame::records`].
///
/// Ends at the end of the chunk. Yields an error and ends where the chunk ends inside a record or
/// a record has a body length that is not a multiple of eight.
pub(super) struct MessageRecords<'a> {
    chunk: &'a [u8],
    next: Option<usize>,
}

impl<'a> Iterator for MessageRecords<'a> {
    type Item = Result<MessageRecord<'a>, FormatError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut cursor = ByteCursor::with_position(self.chunk, self.next.take()?).ok()?;
        if cursor.remaining().is_empty() {
            return None;
        }
        // Rejects a partial record prefix, as libhdf5 1.14 and later do. 1.10 and 1.12 accept it.
        let record = MessageRecord::read(&mut cursor);
        if record.is_ok() {
            self.next = Some(cursor.position());
        }
        Some(record)
    }
}

impl FusedIterator for MessageRecords<'_> {}

/// The length in bytes of the prefix of a version 1 message record.
///
/// The prefix contains a two-byte type, two-byte data size, one-byte flags
/// field, and three reserved bytes. The layout is defined in "Version 1 Data
/// Object Header Prefix" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
pub(super) const MESSAGE_PREFIX_LEN: usize = 8;

// "Version 1 Data Object Header Prefix" in the format specification, version 4.0, includes
// padding to a multiple of eight bytes in the message body size.
const MESSAGE_ALIGNMENT: u16 = 8;

#[cfg(test)]
#[path = "tests/chunk.rs"]
mod tests;

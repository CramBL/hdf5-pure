use core::iter::FusedIterator;
use core::ops::Range;

use crate::bytes::ByteCursor;
use crate::codec::{DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::{BorrowedBody, ObjectHeaderVersion};

/// The layout of the message records of a version 2 object header, from bits 2 and 3 of its flags.
///
/// Every record opens with a type byte, a 2-byte body size, and a flags byte. In a header that
/// tracks attribute creation order, bit 2, every record follows them with a 2-byte creation index,
/// for a 6-byte record prefix. A header that indexes attribute creation order as well, bit 3,
/// keeps a creation-order index beside the name index once its attributes are in dense storage.
/// `H5Pset_attr_creation_order` sets bit 2 for `H5P_CRT_ORDER_TRACKED` and bit 3 for
/// `H5P_CRT_ORDER_INDEXED`.
///
/// The bits apply to the whole header, so chunk 0 and every continuation block of a header share
/// one layout. The layout is defined in "Version 2 Data Object Header Prefix" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MessageRecordLayout {
    /// Every record stores a 2-byte creation index (object header flags bit 2).
    tracked: bool,
    /// The header indexes attribute creation order (object header flags bit 3).
    indexed: bool,
}

/// Bit 2 of the flags of a version 2 object header, set where the header tracks attribute
/// creation order and every message record stores a creation index.
///
/// The bit is defined in "Version 2 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
const OH_FLAG_CREATION_ORDER_TRACKED: u8 = 0x04;

/// Bit 3 of the flags, set where the header indexes attribute creation order as well as tracking
/// it, from the same section as [`OH_FLAG_CREATION_ORDER_TRACKED`].
const OH_FLAG_CREATION_ORDER_INDEXED: u8 = 0x08;

impl MessageRecordLayout {
    /// The layout of a header that does not track creation order, whose record prefixes are 4
    /// bytes long.
    pub const CREATION_ORDER_UNTRACKED: Self = Self {
        tracked: false,
        indexed: false,
    };

    /// Returns the layout that the flags byte of a version 2 object header declares.
    pub const fn from_header_flags(flags: u8) -> Self {
        Self {
            tracked: flags & OH_FLAG_CREATION_ORDER_TRACKED != 0,
            indexed: flags & OH_FLAG_CREATION_ORDER_INDEXED != 0,
        }
    }

    /// Returns the length in bytes of a message record before its body: 4, or 6 with a creation
    /// index.
    pub const fn prefix_len(self) -> usize {
        if self.tracked {
            RECORD_PREFIX_LEN + CREATION_INDEX_LEN
        } else {
            RECORD_PREFIX_LEN
        }
    }

    /// Returns the flag bits of this layout.
    pub(super) const fn header_flags(self) -> u8 {
        let tracked = if self.tracked {
            OH_FLAG_CREATION_ORDER_TRACKED
        } else {
            0
        };
        let indexed = if self.indexed {
            OH_FLAG_CREATION_ORDER_INDEXED
        } else {
            0
        };
        tracked | indexed
    }

    /// Returns `true` if every message record stores a creation index.
    pub const fn tracks_creation_order(self) -> bool {
        self.tracked
    }

    /// Returns `true` if the header indexes attribute creation order, with a creation-order index
    /// beside the name index once its attributes are in dense storage.
    pub const fn indexes_creation_order(self) -> bool {
        self.indexed
    }

    /// Returns the message record at `msg_start` in the message region `region`, or `None` where
    /// fewer bytes remain than a record prefix.
    ///
    /// A chunk may end in a gap shorter than a record prefix, as the specification allows.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the body of the record runs past the end of
    /// `region`.
    pub fn next_message<'a>(
        self,
        region: &'a [u8],
        msg_start: usize,
    ) -> Result<Option<MessageRecord<'a>>, FormatError> {
        Ok(MessageRecords::new(self, region, msg_start)
            .next()
            .transpose()?
            .and_then(MessageRecordEntry::record))
    }

    /// Returns the creation index, or `None` if the layout omits it or the field is truncated.
    ///
    /// Pass the starting offset of a message record in `region` as `msg_start`.
    pub fn creation_index(self, region: &[u8], msg_start: usize) -> Option<u16> {
        let mut cursor = ByteCursor::with_position(region, msg_start).ok()?;
        RecordPrefix::read(&mut cursor, self).ok()?.creation_index
    }
}

/// A message record of a version 2 object header: its prefix fields and its body.
///
/// [`MessageRecords`] and [`MessageRecordLayout::next_message`] read the whole body the size field
/// declares before a caller interprets the type, and return [`FormatError::UnexpectedEof`] for a
/// body that runs past the end of the region.
///
/// The ranges are offsets in the bytes the record was read from: the chunk for
/// [`ObjectHeaderChunkFrame::records`](super::ObjectHeaderChunkFrame::records), and `region` for
/// [`next_message`](MessageRecordLayout::next_message).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MessageRecord<'a> {
    /// The type of the message.
    msg_type: MessageType,
    /// The message flags.
    flags: MessageFlags,
    /// The creation index, where the layout tracks creation order.
    creation_index: Option<u16>,
    /// The offset of the type byte.
    start: usize,
    /// The offset of the first byte of the body.
    body_start: usize,
    /// The body of the message.
    body: &'a [u8],
}

impl<'a> MessageRecord<'a> {
    /// Reads the record at the position of `cursor` and moves `cursor` past its body.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`], with positions from the start of the buffer of
    /// `cursor`, if the buffer ends inside the prefix or the body.
    pub(super) fn read(
        cursor: &mut ByteCursor<'a>,
        layout: MessageRecordLayout,
    ) -> Result<Self, FormatError> {
        let start = cursor.position();
        let RecordPrefix {
            msg_type,
            flags,
            body_len,
            creation_index,
        } = RecordPrefix::read(cursor, layout)?;
        Ok(Self {
            msg_type,
            flags,
            creation_index,
            start,
            body_start: cursor.position(),
            body: cursor.take(usize::from(body_len))?,
        })
    }

    /// Returns the message type from the one-byte type field.
    pub fn msg_type(&self) -> MessageType {
        self.msg_type
    }

    /// Returns the flags byte of the record.
    pub fn flags(&self) -> MessageFlags {
        self.flags
    }

    /// Returns the creation index, or `None` where the layout does not track creation order.
    pub fn creation_index(&self) -> Option<u16> {
        self.creation_index
    }

    /// Returns the body, as many bytes as the size field declares.
    pub fn body(&self) -> &'a [u8] {
        self.body
    }

    /// Returns the body with the origin of a record in a version 2 object header.
    pub fn body_with_origin(&self) -> BorrowedBody<'a> {
        BorrowedBody::object_header_record(self.body, ObjectHeaderVersion::Two)
    }

    /// Returns the range of the whole record, from the type byte to the end of the body.
    pub fn range(&self) -> Range<usize> {
        self.start..self.body_range().end
    }

    /// Returns the range of the body, which follows the prefix.
    pub fn body_range(&self) -> Range<usize> {
        self.body_start..self.body_start + self.body.len()
    }
}

impl<'a> DecodePrefix<'a> for MessageRecord<'a> {
    type Context = MessageRecordLayout;
    type Error = FormatError;

    fn decode_prefix(
        input: &'a [u8],
        layout: MessageRecordLayout,
    ) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let record = Self::read(&mut cursor, layout)?;
        Ok(Parsed::from_cursor(record, &cursor))
    }
}

impl Sealed for MessageRecord<'_> {}

/// The fields of a message record before its body.
struct RecordPrefix {
    msg_type: MessageType,
    body_len: u16,
    flags: MessageFlags,
    creation_index: Option<u16>,
}

impl RecordPrefix {
    fn read(cursor: &mut ByteCursor<'_>, layout: MessageRecordLayout) -> Result<Self, FormatError> {
        let mut fields = ByteCursor::new(cursor.take(layout.prefix_len())?);
        let msg_type = MessageType::from_u16(u16::from(fields.u8()?));
        let body_len = fields.u16()?;
        let flags = MessageFlags::new(fields.u8()?);
        let creation_index = layout.tracked.then(|| fields.u16()).transpose()?;
        Ok(Self {
            msg_type,
            body_len,
            flags,
            creation_index,
        })
    }
}

/// An iterator over the message records of one chunk of a version 2 object header, and any gap
/// after them.
///
/// Yields a [`MessageRecordEntry::Record`] for each record. Where fewer bytes remain than the
/// record prefix of the layout, the creation index included, it yields them as a
/// [`MessageRecordEntry::Gap`] and ends. It yields [`FormatError::UnexpectedEof`] and ends where
/// the body of a record runs past the end of the region.
///
/// The gap is defined in "Version 2 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec], which bounds it by a prefix without the creation index. libhdf5 reads a
/// gap as this iterator does, shorter than the prefix with the creation index where the header
/// tracks creation order (`H5O__chunk_deserialize` in `H5Ocache.c`, HDF5 2.2.0).
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[derive(Clone, Debug)]
pub struct MessageRecords<'a> {
    layout: MessageRecordLayout,
    region: &'a [u8],
    next: Option<usize>,
}

impl<'a> MessageRecords<'a> {
    /// Returns the iterator over the records of `region` from the offset `start`.
    pub(super) fn new(layout: MessageRecordLayout, region: &'a [u8], start: usize) -> Self {
        Self {
            layout,
            region,
            next: Some(start),
        }
    }
}

impl<'a> Iterator for MessageRecords<'a> {
    type Item = Result<MessageRecordEntry<'a>, FormatError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut cursor = ByteCursor::with_position(self.region, self.next.take()?).ok()?;
        let remaining = cursor.remaining();
        if remaining.is_empty() {
            return None;
        }
        if remaining.len() < self.layout.prefix_len() {
            return Some(Ok(MessageRecordEntry::Gap(ObjectHeaderGap {
                start: cursor.position(),
                bytes: remaining,
            })));
        }
        let record = MessageRecord::read(&mut cursor, self.layout);
        if record.is_ok() {
            self.next = Some(cursor.position());
        }
        Some(record.map(MessageRecordEntry::Record))
    }
}

impl FusedIterator for MessageRecords<'_> {}

/// An item of [`MessageRecords`]: a message record, or the gap that ends the records of a chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MessageRecordEntry<'a> {
    /// The bytes after the last record, fewer than a record prefix.
    Gap(ObjectHeaderGap<'a>),
    /// A message record with its whole body.
    Record(MessageRecord<'a>),
}

impl<'a> MessageRecordEntry<'a> {
    /// Returns the record, or `None` for a gap.
    pub fn record(self) -> Option<MessageRecord<'a>> {
        match self {
            Self::Gap(_) => None,
            Self::Record(record) => Some(record),
        }
    }
}

/// The bytes between the last message record of a version 2 object header chunk and its checksum,
/// fewer than a record prefix.
///
/// The checksum of the chunk covers the gap, and its bytes are not checked.
/// `H5O__chunk_deserialize` skips a gap without reading its bytes, and `H5O__chunk_serialize`
/// writes zeros over it (`H5Ocache.c`, HDF5 2.2.0).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderGap<'a> {
    start: usize,
    bytes: &'a [u8],
}

impl<'a> ObjectHeaderGap<'a> {
    /// Returns the bytes of the gap as the chunk stores them.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the range of the gap in the chunk, which ends where the checksum begins.
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.bytes.len()
    }
}

// The type, size and flags fields of a record prefix, and its creation index, as "Version 2 Data
// Object Header Prefix" of the format specification, version 4.0, defines them.
const RECORD_PREFIX_LEN: usize = 4;
const CREATION_INDEX_LEN: usize = 2;

#[cfg(test)]
#[path = "tests/record.rs"]
mod tests;

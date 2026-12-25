use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::bytes::{ByteCursor, UnexpectedEof};
use crate::codec::{DecodePrefix, Encode, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::message_flags::MessageFlags;
use crate::object_header::MessageRecord;
use crate::object_header::v1;

/// An observed object-reference-count encoding, including implicit and unusable forms.
///
/// An observation establishes encoding and physical associations. The caller determines whether
/// the value is authoritative for an editing operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectReferenceCount {
    /// Multiple version 2 count messages, or a version 1 header with a count message.
    Ambiguous,
    /// A version 2 header without an observed count message.
    ImplicitOne,
    /// An encoding or association that cannot supply a supported count observation.
    Unsupported(ObjectReferenceCountIssue),
    /// A four-byte count in a version 1 object-header prefix.
    Version1(ObjectReferenceCountField),
    /// A version 0 count message in a version 2 object header.
    Version2(ObjectReferenceCountField),
}

impl ObjectReferenceCount {
    /// Associates a version 1 prefix count with its four-byte field in the initial chunk.
    ///
    /// Returns an unsupported observation for a missing count or a field outside the chunk.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the field address or its end exceeds
    /// [`u64::MAX`].
    pub fn from_prefix(chunk: FileRange, count: Option<u32>) -> Result<Self, FormatError> {
        let Some(value) = count else {
            return Ok(Self::Unsupported(
                ObjectReferenceCountIssue::MissingPrefixCount,
            ));
        };
        let range = FileRange::new(
            chunk
                .start()
                .checked_add(v1::OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET)?,
            COUNT_LENGTH.to_u64(),
        )?;
        if !chunk.contains(range) {
            return Ok(Self::Unsupported(ObjectReferenceCountIssue::InitialChunk));
        }
        Ok(Self::Version1(ObjectReferenceCountField {
            value,
            range,
            chunk,
            flags: None,
        }))
    }

    /// Associates a version 2 reference-count record with its four-byte field in `chunk`.
    ///
    /// Returns [`Self::Unsupported`] if `record` is shared or its body is not a valid version 0
    /// count message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the field address or its end exceeds
    /// [`u64::MAX`], or [`FormatError::InsufficientRegion`] if the count field lies outside
    /// `records`.
    pub fn from_record(
        chunk: FileRange,
        records: FileRegion<'_>,
        record: MessageRecord<'_>,
    ) -> Result<Self, FormatError> {
        let flags = record.flags();
        if flags.is_shared() {
            return Ok(Self::Unsupported(ObjectReferenceCountIssue::Shared));
        }
        let message = match ObjectReferenceCountMessage::decode_prefix(record.body(), ()) {
            Ok(message) => message.into_value(),
            Err(issue) => return Ok(Self::Unsupported(issue)),
        };
        let start = chunk
            .start()
            .checked_add(record.body_range().start.to_u64())?
            .checked_add(MESSAGE_COUNT_OFFSET.to_u64())?;
        let range = FileRange::new(start, COUNT_LENGTH.to_u64())?;
        records.subregion(range)?;
        Ok(Self::Version2(ObjectReferenceCountField {
            value: message.count(),
            range,
            chunk,
            flags: Some(flags),
        }))
    }
}

/// The unsigned count in a version 0 object-reference-count message.
///
/// The parser reads the version byte and four-byte count defined in "The Object Reference Count
/// Message" of the [format specification, version 4.0][spec], accepting trailing body bytes. The
/// encoder writes only the five-byte message body. The caller checks record flags, message
/// uniqueness, and allocation ownership separately.
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::__private::{Encode, ObjectReferenceCountMessage};
///
/// let message = ObjectReferenceCountMessage::new(0x1234_5678);
/// let mut bytes = [0; 5];
/// assert_eq!(message.encode_into(&mut bytes).unwrap(), 5);
/// assert_eq!(bytes, [0, 0x78, 0x56, 0x34, 0x12]);
/// let mut padded = bytes.to_vec();
/// padded.extend_from_slice(&[0xA5, 0x5A]);
/// let (parsed, consumed) = ObjectReferenceCountMessage::parse_prefix(&padded).unwrap();
/// assert_eq!(parsed, message);
/// assert_eq!(consumed, message.encoded_len());
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_refcount
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectReferenceCountMessage {
    count: u32,
}

impl ObjectReferenceCountMessage {
    /// Creates a version 0 message with any unsigned 32-bit count, including zero.
    pub const fn new(count: u32) -> Self {
        Self { count }
    }

    /// Parses the version byte and count at the start of `body` and returns the message with the
    /// number of bytes read, which is 5.
    ///
    /// Ignores any bytes after the count field.
    ///
    /// # Errors
    ///
    /// Returns [`ObjectReferenceCountIssue::BodyLength`] if `body` is empty or a version 0 body
    /// is shorter than five bytes. Returns [`ObjectReferenceCountIssue::MessageVersion`] if the
    /// first byte is not zero.
    pub fn parse_prefix(body: &[u8]) -> Result<(Self, usize), ObjectReferenceCountIssue> {
        Ok(Self::decode_prefix(body, ())?.into_parts())
    }

    /// Returns the unsigned count independently of any physical field association.
    pub const fn count(self) -> u32 {
        self.count
    }

    /// The count assumed for a version 2 object header without a count message.
    pub const IMPLICIT_ONE: Self = Self::new(1);
}

impl Encode for ObjectReferenceCountMessage {
    type Error = UnexpectedEof;

    /// Returns the five-byte encoded length of a version 0 count message.
    fn encoded_len(&self) -> usize {
        MESSAGE_LENGTH
    }

    /// Writes the version byte and little-endian count at the start of `output`, returning 5.
    ///
    /// Preserves any bytes in `output` after the message.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than five bytes, leaving `output`
    /// unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, UnexpectedEof> {
        let available = output.len();
        let destination = output
            .get_mut(..MESSAGE_LENGTH)
            .ok_or_else(|| UnexpectedEof::new(MESSAGE_LENGTH, available))?;
        let [count_0, count_1, count_2, count_3] = self.count.to_le_bytes();
        destination.copy_from_slice(&[MESSAGE_VERSION, count_0, count_1, count_2, count_3]);
        Ok(MESSAGE_LENGTH)
    }
}

impl DecodePrefix<'_> for ObjectReferenceCountMessage {
    type Context = ();
    type Error = ObjectReferenceCountIssue;

    fn decode_prefix(body: &[u8], (): ()) -> Result<Parsed<Self>, ObjectReferenceCountIssue> {
        let truncated = |error: UnexpectedEof| {
            ObjectReferenceCountIssue::BodyLength(
                u16::try_from(error.available).unwrap_or(u16::MAX),
            )
        };
        let mut cursor = ByteCursor::new(body);
        let version = cursor.u8().map_err(truncated)?;
        if version != MESSAGE_VERSION {
            return Err(ObjectReferenceCountIssue::MessageVersion(version));
        }
        let count = cursor.u32().map_err(truncated)?;
        Ok(Parsed::from_cursor(Self::new(count), &cursor))
    }
}

impl Sealed for ObjectReferenceCountMessage {}

/// A decoded count and its four-byte physical field within a complete header chunk.
///
/// The chunk association includes framing and, for version 2, the checksum. The caller
/// establishes source freshness and allocation ownership separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectReferenceCountField {
    value: u32,
    range: FileRange,
    chunk: FileRange,
    flags: Option<MessageFlags>,
}

impl ObjectReferenceCountField {
    /// Returns the decoded unsigned count, independently of any retirement policy.
    pub const fn value(self) -> u32 {
        self.value
    }

    /// Returns the four-byte physical count field without surrounding prefix or record bytes.
    pub const fn range(self) -> FileRange {
        self.range
    }

    /// Returns the complete containing physical chunk as reported by the parser.
    pub const fn chunk(self) -> FileRange {
        self.chunk
    }

    /// Returns the original version 2 record flags, or `None` for a version 1 prefix field.
    pub const fn flags(self) -> Option<MessageFlags> {
        self.flags
    }
}

/// The reason an observation cannot supply a supported count field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectReferenceCountIssue {
    /// A count-message body shorter than five bytes, with its observed length.
    BodyLength(u16),
    /// A missing or mismatched initial chunk, or one too short for the version 1 count.
    InitialChunk,
    /// A count-message version other than 0.
    MessageVersion(u8),
    /// A parsed version 1 header without its prefix count.
    MissingPrefixCount,
    /// A shared count message whose body is not an inline count.
    Shared,
}

// "The Object Reference Count Message" of the format specification, version 4.0, defines a
// version byte of 0 followed by an unsigned 32-bit reference count.
const MESSAGE_VERSION: u8 = 0;
pub(super) const MESSAGE_LENGTH: usize = 5;
pub(super) const MESSAGE_COUNT_OFFSET: usize = 1;
pub(super) const COUNT_LENGTH: usize = 4;

#[cfg(test)]
#[path = "tests/update.rs"]
mod tests;

use crate::bytes::ByteCursor;
use crate::codec::{DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;

/// The complete prefix of a version 1 object header, from the version byte to the first message
/// record.
#[derive(Debug)]
pub(super) struct HeaderPrefix {
    fields: LengthProbe,
}

impl HeaderPrefix {
    /// Returns the Total Number of Header Messages field, which counts the messages in the
    /// continuation blocks as well.
    pub(super) fn message_count(&self) -> u16 {
        self.fields.message_count
    }

    pub(super) fn reference_count(&self) -> u32 {
        self.fields.reference_count
    }

    pub(super) fn chunk_len(&self) -> u64 {
        self.fields.chunk_len()
    }
}

impl DecodePrefix<'_> for HeaderPrefix {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let fields = LengthProbe::read(&mut cursor)?;
        cursor.take_array::<{ PREFIX_LEN - PROBE_LEN }>()?;
        Ok(Parsed::from_cursor(Self { fields }, &cursor))
    }
}

impl Sealed for HeaderPrefix {}

/// The fields of a version 1 object header prefix before its four trailing reserved bytes.
///
/// A reader decodes the probe for the length of the root chunk, then reads the whole chunk.
#[derive(Debug)]
pub(super) struct LengthProbe {
    message_count: u16,
    reference_count: u32,
    header_size: u32,
}

impl LengthProbe {
    /// Parses the fields at the position of `cursor` and moves `cursor` past them.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if fewer than 12 bytes remain at `cursor`, and
    /// [`FormatError::InvalidObjectHeaderVersion`] if the version byte is not 1.
    pub(super) fn read(cursor: &mut ByteCursor<'_>) -> Result<Self, FormatError> {
        let mut fields = ByteCursor::new(cursor.take_array::<PROBE_LEN>()?);
        let [version, _reserved] = fields.array()?;
        if version != VERSION {
            return Err(FormatError::InvalidObjectHeaderVersion(version));
        }
        Ok(Self {
            message_count: fields.u16()?,
            reference_count: fields.u32()?,
            header_size: fields.u32()?,
        })
    }

    /// Returns the length of the root chunk in bytes, from the version byte to the end of its
    /// last message record.
    pub(super) fn chunk_len(&self) -> u64 {
        PREFIX_LEN.to_u64() + u64::from(self.header_size)
    }
}

impl DecodePrefix<'_> for LengthProbe {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let probe = Self::read(&mut cursor)?;
        Ok(Parsed::from_cursor(probe, &cursor))
    }
}

impl Sealed for LengthProbe {}

// "Version 1 Data Object Header Prefix" of the format specification, version 4.0, defines
// version 1 of the object header. Its prefix stores the version, a reserved byte, the message
// count, the reference count and the Object Header Size field in 12 bytes, then four reserved
// bytes, since header messages are aligned on 8-byte boundaries.
const VERSION: u8 = 1;
pub(super) const PROBE_LEN: usize = 12;
const PREFIX_LEN: usize = 16;

// The same section places the reference count after the version, the reserved byte and the
// two-byte message count.
pub(in crate::object_header) const REFERENCE_COUNT_OFFSET: u64 = 4;

#[cfg(test)]
#[path = "tests/prefix.rs"]
mod tests;

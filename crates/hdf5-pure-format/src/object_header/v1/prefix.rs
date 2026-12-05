use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;

/// The complete prefix of a version 1 object header, from the version byte to the first message
/// record.
#[derive(Debug)]
pub struct ObjectHeaderV1Prefix {
    fields: ObjectHeaderV1LengthProbe,
}

impl ObjectHeaderV1Prefix {
    /// Returns the Total Number of Header Messages field, which counts the messages in the
    /// continuation blocks as well.
    pub fn message_count(&self) -> u16 {
        self.fields.message_count
    }

    /// Returns the Object Reference Count field.
    pub fn reference_count(&self) -> u32 {
        self.fields.reference_count
    }

    /// Returns the length of the root chunk in bytes, from the version byte to the end of its
    /// last message record.
    pub fn chunk_len(&self) -> u64 {
        self.fields.chunk_len()
    }
}

impl DecodePrefix<'_> for ObjectHeaderV1Prefix {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let fields = ObjectHeaderV1LengthProbe::read(&mut cursor)?;
        cursor.take_array::<{ PREFIX_LEN - OBJECT_HEADER_V1_PROBE_LEN }>()?;
        Ok(Parsed::from_cursor(Self { fields }, &cursor))
    }
}

impl Sealed for ObjectHeaderV1Prefix {}

/// The fields of a version 1 object header prefix before its four trailing reserved bytes.
///
/// A reader decodes the probe for the length of the root chunk, then reads the whole chunk.
#[derive(Debug)]
pub struct ObjectHeaderV1LengthProbe {
    message_count: u16,
    reference_count: u32,
    header_size: u32,
}

impl ObjectHeaderV1LengthProbe {
    /// Parses the fields at the position of `cursor` and moves `cursor` past them.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if fewer than 12 bytes remain at `cursor`, and
    /// [`FormatError::InvalidObjectHeaderVersion`] if the version byte is not 1.
    pub(super) fn read(cursor: &mut ByteCursor<'_>) -> Result<Self, FormatError> {
        let mut fields = ByteCursor::new(cursor.take_array::<OBJECT_HEADER_V1_PROBE_LEN>()?);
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
    pub fn chunk_len(&self) -> u64 {
        PREFIX_LEN.to_u64() + u64::from(self.header_size)
    }
}

impl DecodePrefix<'_> for ObjectHeaderV1LengthProbe {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let probe = Self::read(&mut cursor)?;
        Ok(Parsed::from_cursor(probe, &cursor))
    }
}

impl DecodeFrame<'_> for ObjectHeaderV1LengthProbe {
    type Context = ();
    type Error = FormatError;

    fn decode_frame(frame: &[u8], (): ()) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, ())?)
    }
}

impl Sealed for ObjectHeaderV1LengthProbe {}

// "Version 1 Data Object Header Prefix" of the format specification, version 4.0, defines
// version 1 of the object header. Its prefix stores the version, a reserved byte, the message
// count, the reference count and the Object Header Size field in 12 bytes, then four reserved
// bytes, since header messages are aligned on 8-byte boundaries.
const VERSION: u8 = 1;
const PREFIX_LEN: usize = 16;

/// The length in bytes of the fields in a version 1 object header prefix before its four trailing
/// reserved bytes.
///
/// Defined in "Version 1 Data Object Header Prefix" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
pub const OBJECT_HEADER_V1_PROBE_LEN: usize = 12;

/// The byte offset of the Object Reference Count field within a version 1 object header prefix.
///
/// Defined in "Version 1 Data Object Header Prefix" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
pub const OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET: u64 = 4;

#[cfg(test)]
#[path = "tests/prefix.rs"]
mod tests;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;

use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;

/// The complete prefix of a version 1 object header, from the version byte to the first message
/// record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderV1Prefix {
    fields: ObjectHeaderV1LengthProbe,
}

impl ObjectHeaderV1Prefix {
    pub(super) fn write_into(
        output: &mut [u8],
        message_count: u16,
        reference_count: u32,
        header_size: u32,
    ) {
        assert_eq!(
            output.len(),
            OBJECT_HEADER_V1_PREFIX_LEN,
            "a version 1 object header prefix is 16 bytes"
        );
        let [count_0, count_1] = message_count.to_le_bytes();
        let [ref_0, ref_1, ref_2, ref_3] = reference_count.to_le_bytes();
        let [size_0, size_1, size_2, size_3] = header_size.to_le_bytes();
        output.copy_from_slice(&[
            VERSION, 0, count_0, count_1, ref_0, ref_1, ref_2, ref_3, size_0, size_1, size_2,
            size_3, 0, 0, 0, 0,
        ]);
    }

    /// Returns the Total Number of Header Messages field, which counts the messages in the
    /// continuation blocks as well.
    pub fn message_count(&self) -> u16 {
        self.fields.message_count
    }

    /// Returns the Object Reference Count field.
    pub fn reference_count(&self) -> u32 {
        self.fields.reference_count
    }

    pub fn header_size(&self) -> u32 {
        self.fields.header_size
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
        cursor.take_array::<{ OBJECT_HEADER_V1_PREFIX_LEN - OBJECT_HEADER_V1_PROBE_LEN }>()?;
        Ok(Parsed::from_cursor(Self { fields }, &cursor))
    }
}

impl Sealed for ObjectHeaderV1Prefix {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderV1ReferenceCountPatch {
    range: FileRange,
    bytes: [u8; REFERENCE_COUNT_LEN],
}

impl ObjectHeaderV1ReferenceCountPatch {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(chunk_start: PhysicalAddress, reference_count: u32) -> Result<Self, FormatError> {
        let start = chunk_start.checked_add(OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET)?;
        let range = FileRange::new(start, REFERENCE_COUNT_LEN.to_u64())?;
        Ok(Self {
            range,
            bytes: reference_count.to_le_bytes(),
        })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn for_chunk(chunk: FileRange, reference_count: u32) -> Result<Self, FormatError> {
        if chunk.length() < OBJECT_HEADER_V1_PREFIX_LEN.to_u64() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk.length(),
            });
        }
        Self::new(chunk.start(), reference_count)
    }

    pub const fn range(self) -> FileRange {
        self.range
    }

    pub const fn bytes(&self) -> &[u8; REFERENCE_COUNT_LEN] {
        &self.bytes
    }
}

/// The fields of a version 1 object header prefix before its four trailing reserved bytes.
///
/// A reader decodes the probe for the length of the root chunk, then reads the whole chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
        OBJECT_HEADER_V1_PREFIX_LEN.to_u64() + u64::from(self.header_size)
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
const REFERENCE_COUNT_LEN: usize = 4;

pub const OBJECT_HEADER_V1_PREFIX_LEN: usize = 16;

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

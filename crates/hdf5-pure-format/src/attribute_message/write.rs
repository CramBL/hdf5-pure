//! Checked encoder for Attribute messages.

use alloc::vec;
use alloc::vec::Vec;

use super::message::{
    self, AttributeFieldRanges, AttributeMessage, FLAG_SHARED_DATASPACE, FLAG_SHARED_DATATYPE,
    V1_V2_PREFIX_SIZE, Version,
};
use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow;
use crate::dataspace;
use crate::datatype::{self, CharacterSet};
use crate::error::FormatError;
use crate::shared_message::PreparedSharedReference;

/// An Attribute message borrowed for encoding at the selected file widths.
///
/// The writer writes the fixed prefix, the name with its terminator, the datatype field, the
/// dataspace field, and the element bytes in that order. The datatype field holds an inline
/// description or a reference to a committed datatype, and the dataspace field an inline
/// description or a shared message reference. Version 1 pads the name, datatype, and dataspace
/// fields with zeros to multiples of 8 bytes, and versions 2 and 3 have no padding. Use
/// [`HeaderMessage::new`][record] to write the body in a version 2 object header
/// record.
///
/// [record]: crate::object_header::v2::HeaderMessage::new
#[derive(Debug)]
pub struct PreparedAttributeBody<'a> {
    message: &'a AttributeMessage,
    version: Version,
    name_size: u16,
    datatype_size: u16,
    dataspace_size: u16,
    charset: CharacterSet,
    datatype: PreparedField<datatype::write::Datatype<'a>>,
    dataspace: PreparedField<dataspace::write::Dataspace<'a>>,
    len: usize,
}

impl<'a> PreparedAttributeBody<'a> {
    /// Checks the fields of `message` for `version` and computes the body length.
    pub(super) fn new(
        message: &'a AttributeMessage,
        version: Version,
        datatype: PreparedField<datatype::write::Datatype<'a>>,
        dataspace: PreparedField<dataspace::write::Dataspace<'a>>,
    ) -> Result<Self, FormatError> {
        if message.name.contains('\0') {
            return Err(FormatError::InvalidAttributeName {
                name: message.name.clone(),
            });
        }
        let name_size = message.field_size("name", message.name.len() + 1)?;
        let datatype_size = message.field_size("datatype", datatype.encoded_len())?;
        let dataspace_size = message.field_size("dataspace", dataspace.encoded_len())?;
        const { assert!(usize::BITS >= 32) };
        let data_at = version.prefix_size()
            + [name_size, datatype_size, dataspace_size]
                .into_iter()
                .map(|size| version.field_extent(usize::from(size)))
                .sum::<usize>();
        let len = data_at
            .checked_add(message.raw_data.len())
            .filter(|&len| len <= isize::MAX.cast_unsigned())
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: data_at.to_u64(),
                length: message.raw_data.len().to_u64(),
            })?;
        Ok(Self {
            message,
            version,
            name_size,
            datatype_size,
            dataspace_size,
            charset: if message.name.is_ascii() {
                CharacterSet::Ascii
            } else {
                CharacterSet::Utf8
            },
            datatype,
            dataspace,
            len,
        })
    }

    /// Replaces the inline dataspace with `reference` and sets the flag that marks the dataspace
    /// as shared.
    ///
    /// The caller passes a reference to a Dataspace message equal to
    /// [`AttributeMessage::dataspace`], since the reader sizes the values from it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AttributeVersionTooOld`] for a version 1 body, which has no flags,
    /// or [`FormatError::OffsetOverflow`] if the body with the reference exceeds [`isize::MAX`]
    /// bytes.
    pub fn with_shared_dataspace(
        self,
        reference: PreparedSharedReference,
    ) -> Result<Self, FormatError> {
        let Self {
            message,
            version,
            datatype,
            ..
        } = self;
        if version == Version::One {
            return Err(message.version_too_old(version, Version::Two));
        }
        Self::new(message, version, datatype, PreparedField::Shared(reference))
    }

    /// Returns the exact length of the complete body in bytes.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Returns the byte ranges of the fields in the encoded body.
    ///
    /// The ranges are those [`DecodedAttribute::fields`] returns for the encoded body.
    pub fn fields(&self) -> AttributeFieldRanges {
        let Self {
            message,
            version,
            name_size,
            datatype_size,
            dataspace_size,
            ..
        } = self;
        let mut start = version.prefix_size();
        let mut field = |size: usize| {
            let range = start..start + size;
            start += version.field_extent(size);
            range
        };
        AttributeFieldRanges {
            name: field(usize::from(*name_size)),
            datatype: field(usize::from(*datatype_size)),
            dataspace: field(usize::from(*dataspace_size)),
            values: field(message.raw_data.len()),
        }
    }

    /// Writes the body to the start of `output` and returns the number of bytes written.
    ///
    /// Leaves bytes after the body untouched.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than [`Self::encoded_size`],
    /// leaving the entire slice untouched.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_format::{__private as format, Datatype, FormatError, LengthWidth, OffsetWidth};
    ///
    /// let message = format::AttributeMessage {
    ///     name: "é".into(),
    ///     datatype: Datatype::Opaque { size: 1, tag: vec![] },
    ///     dataspace: format::Dataspace::scalar(),
    ///     raw_data: vec![7],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let prepared = message.prepare(format::FormatWidths {
    ///     offsets: OffsetWidth::Two,
    ///     lengths: LengthWidth::Four,
    /// })?;
    /// let mut output = [0xff; 26];
    /// assert_eq!(prepared.write_into(&mut output)?, prepared.encoded_size());
    /// assert_eq!(output, [
    ///     3, 0, 3, 0, 8, 0, 4, 0, 1,
    ///     0xc3, 0xa9, 0,
    ///     0x15, 0, 0, 0, 1, 0, 0, 0,
    ///     2, 0, 0, 0,
    ///     7, 0xff,
    /// ]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        Ok(self.encode_into(output)?)
    }

    /// Writes the body to a newly allocated vector of [`Self::encoded_size`] bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.len];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "the vector holds the prepared body length"
        );
        bytes
    }

    /// Returns the flags byte, which marks each field that holds a shared message reference.
    fn flags(&self) -> u8 {
        self.datatype.shared_flag(FLAG_SHARED_DATATYPE)
            | self.dataspace.shared_flag(FLAG_SHARED_DATASPACE)
    }
}

impl Encode for PreparedAttributeBody<'_> {
    type Error = bytes::UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let Self {
            message,
            version,
            name_size,
            datatype_size,
            dataspace_size,
            charset,
            datatype,
            dataspace,
            len,
        } = self;
        let available = output.len();
        let body = output
            .get_mut(..*len)
            .ok_or_else(|| bytes::UnexpectedEof::new(*len, available))?;
        let (prefix, fields) = body.split_at_mut(version.prefix_size());
        let (name, fields) = fields.split_at_mut(version.field_extent(usize::from(*name_size)));
        let (datatype_field, fields) =
            fields.split_at_mut(version.field_extent(usize::from(*datatype_size)));
        let (dataspace_field, values) =
            fields.split_at_mut(version.field_extent(usize::from(*dataspace_size)));

        let [name_low, name_high] = name_size.to_le_bytes();
        let [datatype_low, datatype_high] = datatype_size.to_le_bytes();
        let [dataspace_low, dataspace_high] = dataspace_size.to_le_bytes();
        let (fixed, character_set) = prefix.split_at_mut(V1_V2_PREFIX_SIZE);
        fixed.copy_from_slice(&[
            version.get(),
            self.flags(),
            name_low,
            name_high,
            datatype_low,
            datatype_high,
            dataspace_low,
            dataspace_high,
        ]);
        if let [character_set] = character_set {
            *character_set = message::name_character_set(charset);
        }
        let (name, padding) = name.split_at_mut(message.name.len());
        name.copy_from_slice(message.name.as_bytes());
        padding.fill(0);
        let (datatype_field, padding) = datatype_field.split_at_mut(usize::from(*datatype_size));
        datatype.write_body(datatype_field);
        padding.fill(0);
        let (dataspace_field, padding) = dataspace_field.split_at_mut(usize::from(*dataspace_size));
        dataspace.write_body(dataspace_field);
        padding.fill(0);
        values.copy_from_slice(&message.raw_data);
        Ok(*len)
    }
}

impl Sealed for PreparedAttributeBody<'_> {}

/// An attribute field that holds an inline `T` or a shared message reference.
#[derive(Debug)]
pub(super) enum PreparedField<T> {
    Inline(T),
    Shared(PreparedSharedReference),
}

impl<T: Encode> PreparedField<T> {
    fn encoded_len(&self) -> usize {
        match self {
            Self::Inline(body) => body.encoded_len(),
            Self::Shared(reference) => reference.encoded_len(),
        }
    }

    /// Returns `flag` for a shared message reference and 0 for an inline body.
    fn shared_flag(&self, flag: u8) -> u8 {
        match self {
            Self::Inline(_) => 0,
            Self::Shared(_) => flag,
        }
    }

    /// Writes the inline body or the reference into `field`.
    ///
    /// # Panics
    ///
    /// Panics if `field` differs in length from the encoded field.
    fn write_body(&self, field: &mut [u8]) {
        let written = match self {
            Self::Inline(body) => body.encode_into(field).ok(),
            Self::Shared(reference) => reference.encode_into(field).ok(),
        };
        assert_eq!(
            written,
            Some(field.len()),
            "the attribute reserves the prepared length of each field"
        );
    }
}

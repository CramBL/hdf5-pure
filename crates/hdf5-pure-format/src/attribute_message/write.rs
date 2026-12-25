//! Checked encoder for Attribute messages.

use super::message::{
    self, AttributeFieldRanges, AttributeMessage, FLAG_SHARED_DATASPACE, FLAG_SHARED_DATATYPE,
    V1_V2_PREFIX_SIZE, Version,
};
use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::dataspace;
use crate::datatype::{self, CharacterSet};
use crate::error::FormatError;
use crate::shared_message::{self, DatatypeLocation};
use crate::width::{FormatWidths, OffsetWidth};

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
pub struct AttributeBody<'a> {
    message: &'a AttributeMessage,
    version: Version,
    name_size: u16,
    datatype_size: u16,
    dataspace_size: u16,
    charset: CharacterSet,
    datatype: AttributeField<datatype::write::Datatype<'a>>,
    dataspace: AttributeField<dataspace::write::Dataspace<'a>>,
    len: usize,
}

impl<'a> AttributeBody<'a> {
    /// Borrows `message` for version 2 encoding with an ASCII name or version 3 with a non-ASCII
    /// name.
    ///
    /// Uses `widths.offsets` for a committed datatype address or for sizing variable-length
    /// descriptors in an inline datatype. Uses `widths.lengths` for the inline dataspace.
    /// The caller supplies [`AttributeMessage::raw_data`] in the file's stored representation.
    /// The writer copies those bytes verbatim.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`datatype::write::Datatype::new`] for an inline datatype, or
    /// [`FormatError::AddressTooLarge`] or [`FormatError::DefinedAddressIsUndefined`] for a
    /// committed datatype address that exceeds the range of the offset width or equals its
    /// undefined marker.
    /// Propagates errors from [`dataspace::write::Dataspace::new`] after checking the datatype.
    ///
    /// Returns [`FormatError::InvalidAttributeName`] if the name contains a null byte.
    /// Returns [`FormatError::AttributeFieldTooLong`] if the name with its NUL terminator, the
    /// datatype field, or the dataspace field exceeds [`u16::MAX`] bytes, checking in that order.
    /// Returns [`FormatError::OffsetOverflow`] if the complete body exceeds [`isize::MAX`] bytes.
    ///
    /// Then checks the values. Propagates the errors of [`stored_element_size`] and of
    /// [`DataspaceExt::byte_length`](hdf5_pure_core::__private::DataspaceExt::byte_length), and
    /// returns [`FormatError::ValueTooLargeForPlatform`]
    /// if the expected length of the values exceeds [`usize::MAX`]. Returns
    /// [`FormatError::DataSizeMismatch`] if [`AttributeMessage::raw_data`] does not hold one
    /// stored element per dataspace element.
    ///
    /// # Examples
    ///
    /// Encodes an attribute whose variable-length values use two-byte heap addresses.
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_format::{
    ///     __private as format, Dataspace, Datatype, FormatError, LengthWidth, OffsetWidth,
    ///     OpaqueType, VariableLengthType,
    /// };
    /// use format::{DecodePrefix, Encode};
    ///
    /// let widths = format::FormatWidths {
    ///     offsets: OffsetWidth::Two,
    ///     lengths: LengthWidth::Four,
    /// };
    /// let message = format::AttributeMessage {
    ///     name: "empty".into(),
    ///     datatype: Datatype::VariableLength(VariableLengthType::sequence(Datatype::Opaque(
    ///         OpaqueType::untagged(NonZeroU32::new(1).unwrap()),
    ///     ))),
    ///     dataspace: Dataspace::scalar(),
    ///     raw_data: vec![0; 10],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let body = format::write::AttributeBody::new(&message, widths)?.to_bytes()?;
    /// let parsed = format::read::Attribute::decode_prefix(
    ///     &body,
    ///     format::AttributeContext::without_resolver(widths),
    /// )?
    /// .into_value()
    /// .into_message();
    /// assert_eq!(parsed, message);
    /// assert_eq!(parsed.raw_data.len(), 10);
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// [`stored_element_size`]: crate::__private::stored_element_size
    pub fn new(message: &'a AttributeMessage, widths: FormatWidths) -> Result<Self, FormatError> {
        Self::build_body(
            message,
            Self::build_datatype(message, widths.offsets)?,
            widths,
            Version::for_name(&message.name),
        )
    }

    /// Borrows `message` for version 3 encoding with an ASCII or UTF-8 name declaration.
    ///
    /// Uses the same widths and fields as [`Self::new`], with a character-set byte for
    /// either kind of name.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new`] in the same order.
    pub fn v3(message: &'a AttributeMessage, widths: FormatWidths) -> Result<Self, FormatError> {
        Self::build_body(
            message,
            Self::build_datatype(message, widths.offsets)?,
            widths,
            Version::Three,
        )
    }

    /// Borrows `message` for version 1 encoding with an ASCII name and an inline datatype.
    ///
    /// Pads the name, datatype, and dataspace fields with zeros to multiples of 8 bytes, and uses
    /// the same widths as [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AttributeVersionTooOld`] if the name is not ASCII or the datatype is
    /// committed, since version 1 stores neither a character set nor a shared datatype. Checks the
    /// name first, and returns the errors of [`Self::new`] after both checks.
    pub fn v1(message: &'a AttributeMessage, widths: FormatWidths) -> Result<Self, FormatError> {
        if !message.name.is_ascii() {
            return Err(message.version_too_old(Version::One, Version::Three));
        }
        if message.datatype_location.is_committed() {
            return Err(message.version_too_old(Version::One, Version::Two));
        }
        Self::build_body(
            message,
            Self::build_datatype(message, widths.offsets)?,
            widths,
            Version::One,
        )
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
        reference: shared_message::write::SharedReference,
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
        Self::from_fields(
            message,
            version,
            datatype,
            AttributeField::Shared(reference),
        )
    }

    /// Returns the exact length of the complete body in bytes.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Returns the byte ranges of the fields in the encoded body.
    ///
    /// The ranges are those [`super::read::Attribute::fields`] returns for the encoded body.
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
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_format::{
    ///     __private as format, Dataspace, Datatype, FormatError, LengthWidth, OffsetWidth,
    ///     OpaqueType,
    /// };
    ///
    /// let message = format::AttributeMessage {
    ///     name: "é".into(),
    ///     datatype: Datatype::Opaque(OpaqueType::untagged(NonZeroU32::new(1).unwrap())),
    ///     dataspace: Dataspace::scalar(),
    ///     raw_data: vec![7],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let encoded = format::write::AttributeBody::new(&message, format::FormatWidths {
    ///     offsets: OffsetWidth::Two,
    ///     lengths: LengthWidth::Four,
    /// })?;
    /// let mut output = [0xff; 26];
    /// assert_eq!(encoded.write_into(&mut output)?, encoded.encoded_size());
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

    fn build_datatype(
        message: &'a AttributeMessage,
        offset_width: OffsetWidth,
    ) -> Result<AttributeField<datatype::write::Datatype<'a>>, FormatError> {
        Ok(match message.datatype_location {
            DatatypeLocation::Inline => AttributeField::Inline(datatype::write::Datatype::new(
                &message.datatype,
                offset_width,
            )?),
            DatatypeLocation::Committed(address) => AttributeField::Shared(
                shared_message::write::SharedReference::object_header(offset_width, address)?,
            ),
        })
    }

    fn build_body(
        message: &'a AttributeMessage,
        datatype: AttributeField<datatype::write::Datatype<'a>>,
        widths: FormatWidths,
        version: Version,
    ) -> Result<Self, FormatError> {
        let dataspace = dataspace::write::Dataspace::new(&message.dataspace, widths.lengths)?;
        let body = Self::from_fields(
            message,
            version,
            datatype,
            AttributeField::Inline(dataspace),
        )?;
        message.require_value_extent(widths.offsets)?;
        Ok(body)
    }

    /// Checks the fields of `message` for `version` and computes the body length.
    fn from_fields(
        message: &'a AttributeMessage,
        version: Version,
        datatype: AttributeField<datatype::write::Datatype<'a>>,
        dataspace: AttributeField<dataspace::write::Dataspace<'a>>,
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

    /// Returns the flags byte, which marks each field that holds a shared message reference.
    fn flags(&self) -> u8 {
        self.datatype.shared_flag(FLAG_SHARED_DATATYPE)
            | self.dataspace.shared_flag(FLAG_SHARED_DATASPACE)
    }
}

impl Encode for AttributeBody<'_> {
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

impl Sealed for AttributeBody<'_> {}

/// An attribute field that holds an inline `T` or a shared message reference.
#[derive(Debug)]
enum AttributeField<T> {
    Inline(T),
    Shared(shared_message::write::SharedReference),
}

impl<T: Encode> AttributeField<T> {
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

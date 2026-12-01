//! The Attribute message, which stores the name, datatype, dataspace, and data of one attribute.
//!
//! The message is defined in "The Attribute Message" of the [format specification, version
//! 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use core::num::NonZeroU64;
use core::ops::Range;

use hdf5_pure_core::__private::ElementSize;

use crate::bytes;
use crate::bytes::{ByteCursor, UnexpectedEof};
use crate::codec::{DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::convert::Narrow;
use crate::dataspace::{Dataspace, DataspaceRecord, PreparedDataspace};
use crate::datatype;
use crate::datatype::CharacterSet;
use crate::datatype::message::PreparedDatatype;
use crate::datatype::{Datatype, DecodedDatatype};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::shared_message::DatatypeLocation;
use crate::shared_message::PreparedSharedReference;
use crate::shared_message::SharedResolver;
use crate::shared_message::Unresolvable;
use crate::shared_message::{SharedLocation, SharedMessageRef};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

/// An Attribute message: the name, datatype, dataspace, and data of one attribute.
///
/// The parsers read message versions 1, 2, and 3. [`Self::prepare`] and [`Self::serialize`]
/// select version 2 for ASCII names and version 3 for non-ASCII names. [`Self::prepare_v3`]
/// and [`Self::serialize_v3`] select version 3 for either character set, and
/// [`Self::prepare_v1`] selects version 1. The message is defined in "The Attribute Message" of
/// the [format specification, version 4.0][spec].
///
/// Two messages are equal when every field is equal, so a message that refers to a committed
/// datatype is not equal to one that encodes the same datatype.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeMessage {
    /// The attribute's name, without the null terminator the message stores.
    pub name: String,
    /// The datatype of the attribute's elements, wherever the message stores it.
    pub datatype: Datatype,
    /// The attribute's dataspace.
    pub dataspace: Dataspace,
    /// The attribute's element bytes in their stored representation.
    /// The caller supplies the number of elements times the stored element size. That size
    /// depends on the file's offset width for variable-length descriptors and arrays of them.
    pub raw_data: Vec<u8>,
    /// Whether the message refers to a committed datatype for [`datatype`](Self::datatype).
    pub datatype_location: DatatypeLocation,
}

impl AttributeMessage {
    /// Parses the name of the attribute message in `data`, without decoding its datatype or
    /// dataspace.
    ///
    /// The name field comes before the datatype field in every version, so a caller without
    /// access to the file reads the name of a message that refers to a committed datatype. Returns
    /// the name with the number of bytes read, which ends at the end of the name field.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] if the version is not 1, 2, or 3, and
    /// [`FormatError::UnexpectedEof`] if `data` ends before the end of the name.
    pub fn parse_name(data: &[u8]) -> Result<AttributeInspection<String>, FormatError> {
        let mut cursor = ByteCursor::new(data);
        let header = Header::acquire(&mut cursor)?;
        let name = Field::take(&mut cursor, header.name_size)?;
        Ok(AttributeInspection::from_cursor(
            extract_name(name.bytes),
            &cursor,
        ))
    }

    /// Returns `true` if the flags byte of the attribute message in `data` marks its datatype or
    /// dataspace as shared.
    ///
    /// A shared field holds a reference to a message elsewhere in the file, so a caller checks
    /// this before it copies the message bytes to another file. Returns `false` for a version 1
    /// message, which has no flags byte. Returns `true` for a message too short to hold a flags
    /// byte and for a version other than 1, 2, or 3, so a caller rejects a message it cannot read.
    pub fn shares_a_field(data: &[u8]) -> bool {
        match data.first().copied() {
            // Version 1 has no flags byte. The field after the version is unused.
            Some(VERSION_ONE) => false,
            Some(VERSION_TWO | VERSION_THREE) => {
                data.get(1).is_none_or(|flags| flags & FLAG_ALL != 0)
            }
            _ => true,
        }
    }

    /// Decodes the reference in the datatype field when the attribute marks the field as shared.
    ///
    /// Checks field boundaries and flags for versions 2 and 3, and decodes the reference under the
    /// file's `widths`. Returns `None` for an inline datatype or a version 1 message with a
    /// complete fixed prefix. The version 1 result requires only that prefix.
    ///
    /// The reference can refer to a committed datatype or the shared-message heap. Datatype and
    /// dataspace decoding and value validation remain with the caller. Name and value bytes remain
    /// uninterpreted.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] if the version is not 1, 2, or 3,
    /// [`FormatError::InvalidAttributeFlags`] if a version 2 or 3 flags byte sets an undefined bit,
    /// and [`FormatError::UnexpectedEof`] if `data` ends within the required prefix or a version
    /// 2 or 3 name, datatype, or dataspace field. Returns
    /// [`FormatError::InvalidSharedMessageVersion`] if the reference version is not 1, 2, or 3,
    /// [`FormatError::UnexpectedEof`] if the datatype field ends inside the reference, and
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the reference in the field.
    pub fn shared_datatype_reference(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<Option<SharedMessageRef>, FormatError> {
        let mut cursor = ByteCursor::new(data);
        let header = Header::acquire(&mut cursor)?;
        if header.version == Version::One {
            return Ok(None);
        }
        header.padded_field(&mut cursor, header.name_size)?;
        let datatype = header.padded_field(&mut cursor, header.datatype_size)?;
        header.padded_field(&mut cursor, header.dataspace_size)?;
        if !SharedFields::new(header.flags)?.datatype() {
            return Ok(None);
        }
        SharedMessageRef::decode_frame(datatype.bytes, widths).map(Some)
    }

    /// Parses an attribute message without access to the file it came from.
    ///
    /// A message whose datatype or dataspace is shared cannot be parsed this way. Use
    /// [`parse_resolving`](Self::parse_resolving) where the file is available.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLengthSize`] if `length_size` is not 2, 4, or 8. Returns
    /// [`FormatError::UnresolvedSharedMessage`] if the flags byte marks the datatype or dataspace
    /// as shared, and the errors of [`parse_with_length_width`](Self::parse_with_length_width) in
    /// the cases it lists.
    pub fn parse(data: &[u8], length_size: u8) -> Result<AttributeMessage, FormatError> {
        Self::parse_with_length_width(data, LengthWidth::try_from(length_size)?)
    }

    /// Parses an attribute message using the file's validated length width.
    ///
    /// A message whose datatype or dataspace is shared cannot be parsed this way. Use
    /// [`parse_resolving_with_length_width`](Self::parse_resolving_with_length_width) where the
    /// file is available. Assumes eight-byte file addresses for variable-length element storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnresolvedSharedMessage`] if the flags byte marks the datatype or
    /// dataspace as shared, and the errors of
    /// [`parse_resolving_with_length_width`](Self::parse_resolving_with_length_width) in the cases
    /// it lists.
    pub fn parse_with_length_width(
        data: &[u8],
        length_width: LengthWidth,
    ) -> Result<AttributeMessage, FormatError> {
        Self::parse_resolving_with_length_width(data, length_width, &Unresolvable)
    }

    /// Reads an attribute's datatype without reading its dataspace or values.
    ///
    /// Reads the prefix, the name field with its version 1 padding, and the datatype field, so
    /// `data` may end after the datatype field. Decodes a shared reference in the datatype field
    /// at `widths` and resolves it through `resolver`. Returns the datatype with the number of
    /// bytes read, which ends at the end of the datatype field.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] for an unsupported version,
    /// [`FormatError::UnexpectedEof`] if the prefix, name, or datatype is truncated,
    /// [`FormatError::InvalidAttributePadding`] if the padding after a version 1 name holds a
    /// nonzero byte, or [`FormatError::InvalidAttributeFlags`] for unsupported flags. Returns
    /// [`FormatError::TrailingMetadataBytes`] if an inline datatype or a shared reference ends
    /// before its field does. Propagates other datatype-decoding, reference-decoding, and resolver
    /// errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_format::{__private as format, Datatype, FormatError, LengthWidth,
    ///     MessageType, OffsetWidth, ReferenceType};
    ///
    /// struct InlineOnly;
    /// impl format::SharedResolver for InlineOnly {
    ///     fn resolve(&self, _: &format::SharedMessageRef, target: MessageType)
    ///         -> Result<format::OwnedBody, FormatError>
    ///     {
    ///         Err(FormatError::UnresolvedSharedMessage(target.to_u16()))
    ///     }
    /// }
    ///
    /// let datatype = Datatype::Reference { size: 8, ref_type: ReferenceType::Object };
    /// let attribute = format::AttributeMessage {
    ///     name: "target".into(),
    ///     datatype: datatype.clone(),
    ///     dataspace: format::Dataspace::scalar(),
    ///     raw_data: vec![0; 8],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let body = attribute.serialize(OffsetWidth::Two, 4)?;
    /// let widths = format::FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Four };
    /// assert_eq!(
    ///     format::AttributeMessage::parse_datatype_resolving(&body, widths, &InlineOnly)?
    ///         .into_value(),
    ///     datatype,
    /// );
    /// let error = format::AttributeMessage::parse_inspecting_datatype(
    ///     &body,
    ///     widths,
    ///     &InlineOnly,
    ///     |datatype| match datatype {
    ///         Datatype::Reference { .. } => Err(FormatError::ReferenceWidthUnsupported {
    ///             offset_size: 2,
    ///         }),
    ///         _ => Ok(()),
    ///     },
    /// ).unwrap_err();
    /// assert_eq!(error, FormatError::ReferenceWidthUnsupported { offset_size: 2 });
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn parse_datatype_resolving(
        data: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<AttributeInspection<Datatype>, FormatError> {
        let mut cursor = ByteCursor::new(data);
        let leading =
            Header::acquire(&mut cursor)?.decode_leading_fields(&mut cursor, widths, resolver)?;
        Ok(AttributeInspection::from_cursor(
            leading.decoded.into_datatype(),
            &cursor,
        ))
    }

    /// Parses an attribute body with independently selected address and length widths.
    ///
    /// Reads dataspace dimensions at `widths.lengths` and sizes variable-length element storage
    /// at `widths.offsets`. Shared datatype or dataspace fields require
    /// [`Self::parse_resolving_with_widths`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnresolvedSharedMessage`] if either field is shared, or the parsing
    /// errors of [`Self::parse_resolving_at_with_widths`].
    pub fn parse_with_widths(
        data: &[u8],
        widths: FormatWidths,
    ) -> Result<AttributeMessage, FormatError> {
        Self::parse_resolving_with_widths(data, widths, &Unresolvable)
    }

    /// Parses an attribute body and resolves its shared datatype or dataspace fields.
    ///
    /// The caller supplies a `resolver` for the same file as `widths`. Reads variable-length
    /// element storage at `widths.offsets` and dataspace dimensions at `widths.lengths`.
    ///
    /// # Errors
    ///
    /// Returns the parsing and resolution errors of [`Self::parse_resolving_at_with_widths`].
    pub fn parse_resolving_with_widths(
        data: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<AttributeMessage, FormatError> {
        Self::parse_resolving_at_with_widths(data, widths, resolver)
            .map(|parsed| parsed.into_value().into_message())
    }

    /// Parses an attribute message, and resolves its datatype or dataspace through `resolver`
    /// where the flags byte marks the field as shared.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLengthSize`] if `length_size` is not 2, 4, or 8. Returns the
    /// errors of
    /// [`parse_resolving_with_length_width`](Self::parse_resolving_with_length_width) in the cases
    /// it lists.
    pub fn parse_resolving(
        data: &[u8],
        length_size: u8,
        resolver: &dyn SharedResolver,
    ) -> Result<AttributeMessage, FormatError> {
        Self::parse_resolving_with_length_width(data, LengthWidth::try_from(length_size)?, resolver)
    }

    /// Parses an attribute message using the file's validated length width.
    ///
    /// The parser resolves a datatype or dataspace through `resolver` where the flags byte marks
    /// the field as shared. Assumes eight-byte file addresses for shared references and
    /// variable-length element storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] if the version is not 1, 2, or 3,
    /// [`FormatError::InvalidAttributeFlags`] if the flags byte sets a bit the format does not
    /// define, [`FormatError::UnexpectedEof`] if `data` ends inside a field,
    /// [`FormatError::InvalidAttributePadding`] if the padding after a version 1 field holds a
    /// nonzero byte, [`FormatError::OffsetOverflow`] if the element count times the element size
    /// overflows a `u64`, and [`FormatError::ValueTooLargeForPlatform`] if the product does not
    /// fit a `usize`.
    /// Returns the error of `resolver` if it fails, and the error of the reference, datatype, or
    /// dataspace decoder if the field does not decode.
    pub fn parse_resolving_with_length_width(
        data: &[u8],
        length_width: LengthWidth,
        resolver: &dyn SharedResolver,
    ) -> Result<AttributeMessage, FormatError> {
        Self::parse_resolving_at_with_length_width(data, length_width, resolver)
            .map(|parsed| parsed.into_value().into_message())
    }

    /// Parses an attribute message and returns it with the ranges of its fields.
    ///
    /// A caller that rewrites an element in the file, such as a stored object reference, finds it
    /// through [`AttributeFieldRanges::values`]. Version 1 pads the name, datatype, and dataspace
    /// fields to multiples of 8 bytes and versions 2 and 3 do not, so the ranges come from the
    /// same parse that reads [`raw_data`](Self::raw_data).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLengthSize`] if `length_size` is not 2, 4, or 8. Returns the
    /// errors of
    /// [`parse_resolving_at_with_length_width`](Self::parse_resolving_at_with_length_width) in the
    /// cases it lists.
    pub fn parse_resolving_at(
        data: &[u8],
        length_size: u8,
        resolver: &dyn SharedResolver,
    ) -> Result<Parsed<DecodedAttribute>, FormatError> {
        Self::parse_resolving_at_with_length_width(
            data,
            LengthWidth::try_from(length_size)?,
            resolver,
        )
    }

    /// Parses an attribute message and returns it with the ranges of its fields.
    ///
    /// The parser uses the file's validated length width and resolves shared datatype or dataspace
    /// fields through `resolver`. Assumes eight-byte file addresses for shared references and
    /// variable-length elements.
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`parse_resolving_with_length_width`](Self::parse_resolving_with_length_width) in the cases
    /// it lists.
    pub fn parse_resolving_at_with_length_width(
        data: &[u8],
        length_width: LengthWidth,
        resolver: &dyn SharedResolver,
    ) -> Result<Parsed<DecodedAttribute>, FormatError> {
        Self::parse_resolving_at_with_widths(
            data,
            FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: length_width,
            },
            resolver,
        )
    }

    /// Parses an attribute body and returns it with the ranges of its fields.
    ///
    /// Decodes shared datatype and dataspace references at `widths` and resolves them through
    /// `resolver`. Reads dimensions at `widths.lengths` and sizes variable-length element storage
    /// at `widths.offsets`. Reads the name, datatype, and dataspace fields and their version 1
    /// padding before it decodes any of them, and reads `data` only to the end of the values. The
    /// ranges and the consumed length are measured from the start of `data`.
    /// [`Self::parse_inspecting_datatype`] decodes the datatype before it reads the dataspace
    /// field.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] if the version is unsupported, or
    /// [`FormatError::UnexpectedEof`] if a field is truncated. Returns
    /// [`FormatError::InvalidAttributePadding`] if the padding after a version 1 field holds a
    /// nonzero byte, or [`FormatError::InvalidAttributeFlags`] for unsupported flags. Returns
    /// [`FormatError::OffsetOverflow`] if the element count times its stored size exceeds
    /// [`u64::MAX`], or [`FormatError::ValueTooLargeForPlatform`] if it exceeds [`usize::MAX`].
    /// Returns [`FormatError::TrailingMetadataBytes`] if an inline datatype or dataspace, or a
    /// shared reference, ends before its declared field does. Propagates datatype, dataspace,
    /// stored-element-size, reference-decoding, and resolver errors.
    pub fn parse_resolving_at_with_widths(
        data: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<Parsed<DecodedAttribute>, FormatError> {
        DecodedAttribute::decode_prefix(data, AttributeContext::new(widths, resolver))
    }

    /// Parses an attribute after inspecting its resolved datatype.
    ///
    /// Calls `inspect` once after decoding the datatype, before reading the dataspace field or
    /// copying values. Resolves shared fields once each. If `inspect` returns an error, returns
    /// that error immediately. Reads accepted values at `widths` as in
    /// [`Self::parse_resolving_with_widths`].
    ///
    /// # Errors
    ///
    /// Returns the error from `inspect` or the parsing and resolution errors of
    /// [`Self::parse_resolving_at_with_widths`].
    ///
    /// # Examples
    ///
    /// See [`Self::parse_datatype_resolving`] for datatype inspection before reading values.
    pub fn parse_inspecting_datatype(
        data: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
        mut inspect: impl FnMut(&Datatype) -> Result<(), FormatError>,
    ) -> Result<AttributeMessage, FormatError> {
        DecodedAttribute::decode_prefix(
            data,
            AttributeContext::new(widths, resolver).screening_datatype(&mut inspect),
        )
        .map(|parsed| parsed.into_value().into_message())
    }

    /// Serializes the message as version 2 for an ASCII name or version 3 otherwise.
    ///
    /// Uses the file widths and field layout described in [`Self::prepare`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prepare`]. Returns [`FormatError::InvalidLengthSize`] if
    /// `length_size` is other than 2, 4, or 8. Checks the datatype before the length width, then
    /// makes the remaining checks of [`Self::prepare`] in its order.
    pub fn serialize(
        &self,
        offset_width: OffsetWidth,
        length_size: u8,
    ) -> Result<Vec<u8>, FormatError> {
        self.serialize_version(Version::for_name(&self.name), offset_width, length_size)
    }

    /// Serializes the message as version 3 with its name's character set.
    ///
    /// Writes ASCII for an ASCII name and UTF-8 otherwise. Uses the file widths and field layout
    /// described in [`Self::prepare_v3`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::serialize`] in the same order.
    pub fn serialize_v3(
        &self,
        offset_width: OffsetWidth,
        length_size: u8,
    ) -> Result<Vec<u8>, FormatError> {
        self.serialize_version(Version::Three, offset_width, length_size)
    }

    /// Prepares version 2 encoding for an ASCII name or version 3 for a non-ASCII name.
    ///
    /// Uses `widths.offsets` for a committed datatype address or for sizing variable-length
    /// descriptors in an inline datatype. Uses `widths.lengths` for the inline dataspace.
    /// The caller supplies [`Self::raw_data`] in the file's stored representation. The writer
    /// copies those bytes verbatim.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`PreparedDatatype::new`] for an inline datatype, or
    /// [`FormatError::AddressTooLarge`] or [`FormatError::DefinedAddressIsUndefined`] for a
    /// committed datatype address that exceeds the range of the offset width or equals its
    /// undefined marker.
    /// Propagates errors from [`Dataspace::prepare`] after checking the datatype.
    ///
    /// Returns [`FormatError::InvalidAttributeName`] if the name contains a null byte.
    /// Returns [`FormatError::AttributeFieldTooLong`] if the name with its NUL terminator, the
    /// datatype field, or the dataspace field exceeds [`u16::MAX`] bytes, checking in that order.
    /// Returns [`FormatError::OffsetOverflow`] if the complete body exceeds [`isize::MAX`] bytes.
    ///
    /// Then checks the values. Propagates the errors of [`stored_element_size`] and of
    /// [`Dataspace::byte_length`], and returns [`FormatError::ValueTooLargeForPlatform`] if the
    /// expected length of the values exceeds [`usize::MAX`]. Returns
    /// [`FormatError::DataSizeMismatch`] if [`Self::raw_data`] does not hold one stored element per
    /// dataspace element.
    ///
    /// # Examples
    ///
    /// Prepares an attribute whose variable-length values use two-byte heap addresses.
    ///
    /// ```
    /// use hdf5_pure_format::{
    ///     __private as format, Datatype, FormatError, LengthWidth, OffsetWidth, VariableLengthType,
    /// };
    /// let widths = format::FormatWidths {
    ///     offsets: OffsetWidth::Two,
    ///     lengths: LengthWidth::Four,
    /// };
    /// let message = format::AttributeMessage {
    ///     name: "empty".into(),
    ///     datatype: Datatype::VariableLength(VariableLengthType::sequence(Datatype::Opaque {
    ///         size: 1,
    ///         tag: vec![],
    ///     })),
    ///     dataspace: format::Dataspace::scalar(),
    ///     raw_data: vec![0; 10],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let body = message.prepare(widths)?.to_bytes();
    /// let parsed = format::AttributeMessage::parse_with_widths(&body, widths)?;
    /// assert_eq!(parsed, message);
    /// assert_eq!(parsed.raw_data.len(), 10);
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// [`stored_element_size`]: crate::__private::stored_element_size
    pub fn prepare(&self, widths: FormatWidths) -> Result<PreparedAttributeBody<'_>, FormatError> {
        self.prepare_body(
            self.prepare_datatype(widths.offsets)?,
            widths,
            Version::for_name(&self.name),
        )
    }

    /// Borrows the message for version 3 encoding with an ASCII or UTF-8 name declaration.
    ///
    /// Uses the same widths and fields as [`Self::prepare`], with a character-set byte for
    /// either kind of name.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prepare`] in the same order.
    pub fn prepare_v3(
        &self,
        widths: FormatWidths,
    ) -> Result<PreparedAttributeBody<'_>, FormatError> {
        self.prepare_body(
            self.prepare_datatype(widths.offsets)?,
            widths,
            Version::Three,
        )
    }

    /// Prepares version 1 encoding for an ASCII name and an inline datatype.
    ///
    /// Pads the name, datatype, and dataspace fields with zeros to multiples of 8 bytes, and uses
    /// the same widths as [`Self::prepare`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AttributeVersionTooOld`] if the name is not ASCII or the datatype is
    /// committed, since version 1 stores neither a character set nor a shared datatype. Checks the
    /// name first, and returns the errors of [`Self::prepare`] after both checks.
    pub fn prepare_v1(
        &self,
        widths: FormatWidths,
    ) -> Result<PreparedAttributeBody<'_>, FormatError> {
        if !self.name.is_ascii() {
            return Err(self.version_too_old(Version::One, Version::Three));
        }
        if self.datatype_location.is_committed() {
            return Err(self.version_too_old(Version::One, Version::Two));
        }
        self.prepare_body(self.prepare_datatype(widths.offsets)?, widths, Version::One)
    }

    fn prepare_datatype(
        &self,
        offset_width: OffsetWidth,
    ) -> Result<PreparedField<PreparedDatatype<'_>>, FormatError> {
        Ok(match self.datatype_location {
            DatatypeLocation::Inline => {
                PreparedField::Inline(PreparedDatatype::new(&self.datatype, offset_width)?)
            }
            DatatypeLocation::Committed(address) => PreparedField::Shared(
                PreparedSharedReference::object_header(offset_width, address)?,
            ),
        })
    }

    fn serialize_version(
        &self,
        version: Version,
        offset_width: OffsetWidth,
        length_size: u8,
    ) -> Result<Vec<u8>, FormatError> {
        let datatype = self.prepare_datatype(offset_width)?;
        let widths = FormatWidths {
            offsets: offset_width,
            lengths: LengthWidth::try_from(length_size)?,
        };
        Ok(self.prepare_body(datatype, widths, version)?.to_bytes())
    }

    fn prepare_body<'a>(
        &'a self,
        datatype: PreparedField<PreparedDatatype<'a>>,
        widths: FormatWidths,
        version: Version,
    ) -> Result<PreparedAttributeBody<'a>, FormatError> {
        let dataspace = self.dataspace.prepare(widths.lengths)?;
        let prepared =
            PreparedAttributeBody::new(self, version, datatype, PreparedField::Inline(dataspace))?;
        self.require_value_extent(widths.offsets)?;
        Ok(prepared)
    }

    /// Checks that the values hold one stored element per dataspace element, with
    /// variable-length descriptors sized for `offset_width`-byte heap addresses.
    fn require_value_extent(&self, offset_width: OffsetWidth) -> Result<(), FormatError> {
        let element_size = datatype::stored_element_size(&self.datatype, offset_width)?;
        let expected = self
            .dataspace
            .byte_length(ElementSize::from(NonZeroU64::from(element_size)))?
            .to_usize()?;
        if self.raw_data.len() != expected {
            return Err(FormatError::DataSizeMismatch {
                expected,
                actual: self.raw_data.len(),
            });
        }
        Ok(())
    }

    fn field_size(&self, field: &'static str, size: usize) -> Result<u16, FormatError> {
        size.narrow_or_else(|| FormatError::AttributeFieldTooLong {
            name: self.name.clone(),
            field,
            size,
            limit: usize::from(u16::MAX),
        })
    }

    fn version_too_old(&self, version: Version, required: Version) -> FormatError {
        FormatError::AttributeVersionTooOld {
            name: self.name.clone(),
            version: version.get(),
            required: required.get(),
        }
    }
}

/// An Attribute message decoded with the ranges of its fields.
///
/// [`DecodePrefix::decode_prefix`] reads from the version byte to the end of the values and
/// reports that length as consumed. The values have no size field of their own, since the datatype
/// and dataspace define their size, so the bytes after them are not part of the message. In a
/// version 1 object header, those bytes are the padding that aligns the message record on an
/// 8-byte boundary, as defined in "Version 1 Data Object Header Prefix" of the [format
/// specification, version 4.0][spec-header].
///
/// Version 1 pads the name, datatype, and dataspace fields with zero bytes to multiples of 8 bytes,
/// as defined in "The Attribute Message" of the [format specification, version 4.0][spec]. The
/// decoder reads that padding and rejects a nonzero byte in it. A caller selects through
/// [`AttributeContext`] the order in which the decoder reads and decodes the fields.
///
/// # Examples
///
/// A version 2 message stores the name `abc` and its null terminator in bytes `8..12`, and the
/// decoder leaves the byte after the values unread:
///
/// ```
/// use hdf5_pure_format::{
///     __private as format, Datatype, FormatError, LengthWidth, MessageType, OffsetWidth,
/// };
/// use format::{AttributeContext, DecodePrefix, DecodedAttribute};
///
/// struct InlineOnly;
/// impl format::SharedResolver for InlineOnly {
///     fn resolve(&self, _: &format::SharedMessageRef, target: MessageType)
///         -> Result<format::OwnedBody, FormatError>
///     {
///         Err(FormatError::UnresolvedSharedMessage(target.to_u16()))
///     }
/// }
///
/// let widths = format::FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Eight };
/// let message = format::AttributeMessage {
///     name: "abc".into(),
///     datatype: Datatype::Opaque { size: 2, tag: vec![] },
///     dataspace: format::Dataspace::scalar(),
///     raw_data: vec![7, 9],
///     datatype_location: format::DatatypeLocation::Inline,
/// };
/// let mut input = message.prepare(widths)?.to_bytes();
/// let end = input.len();
/// input.push(0xa5);
///
/// let (decoded, consumed) =
///     DecodedAttribute::decode_prefix(&input, AttributeContext::new(widths, &InlineOnly))?
///         .into_parts();
/// assert_eq!(consumed, end);
/// assert_eq!(decoded.fields().name(), 8..12);
/// assert_eq!(decoded.fields().values(), end - 2..end);
/// assert_eq!(decoded.into_message(), message);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute
/// [spec-header]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAttribute {
    message: AttributeMessage,
    fields: AttributeFieldRanges,
}

impl DecodedAttribute {
    /// Returns the name, datatype, dataspace, and values of the attribute.
    pub fn message(&self) -> &AttributeMessage {
        &self.message
    }

    /// Returns the byte ranges of the fields in the decoded input.
    pub fn fields(&self) -> &AttributeFieldRanges {
        &self.fields
    }

    /// Returns the message and discards the field ranges.
    pub fn into_message(self) -> AttributeMessage {
        self.message
    }

    /// Returns the message and the ranges of its fields.
    pub fn into_parts(self) -> (AttributeMessage, AttributeFieldRanges) {
        (self.message, self.fields)
    }
}

impl<'input> DecodePrefix<'input> for DecodedAttribute {
    type Context = AttributeContext<'input>;
    type Error = FormatError;

    fn decode_prefix(
        input: &'input [u8],
        context: AttributeContext<'input>,
    ) -> Result<Parsed<Self>, FormatError> {
        let AttributeContext {
            widths,
            resolver,
            acquisition,
        } = context;
        let mut cursor = ByteCursor::new(input);
        let header = Header::acquire(&mut cursor)?;
        let DecodedFields {
            shared,
            name,
            datatype,
            dataspace,
            decoded,
            datatype_location,
        } = match acquisition {
            Acquisition::AllFields => header.decode_fields(&mut cursor, widths, resolver)?,
            Acquisition::DatatypeFirst(screen) => {
                header.decode_fields_screening(&mut cursor, widths, resolver, screen)?
            }
        };
        let shape = shared.decode_dataspace(dataspace.bytes, widths, resolver)?;
        let element_size =
            ElementSize::from(NonZeroU64::from(decoded.element_size_at(widths.offsets)?));
        let values = Field::take(&mut cursor, shape.byte_length(element_size)?.to_usize()?)?;
        Ok(Parsed::from_cursor(
            Self {
                message: AttributeMessage {
                    name: extract_name(name.bytes),
                    datatype: decoded.into_datatype(),
                    dataspace: shape,
                    raw_data: values.bytes.to_vec(),
                    datatype_location,
                },
                fields: AttributeFieldRanges {
                    name: name.range(),
                    datatype: datatype.range(),
                    dataspace: dataspace.range(),
                    values: values.range(),
                },
            },
            &cursor,
        ))
    }
}

impl Sealed for DecodedAttribute {}

/// The byte ranges of the name, datatype, dataspace, and values of an Attribute message, from the
/// start of the message.
///
/// Each range covers the bytes the message declares for its field. The padding after a version 1
/// field is outside the range.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttributeFieldRanges {
    name: Range<usize>,
    datatype: Range<usize>,
    dataspace: Range<usize>,
    values: Range<usize>,
}

impl AttributeFieldRanges {
    /// Returns the range of the name, with its null terminator.
    pub fn name(&self) -> Range<usize> {
        self.name.clone()
    }

    /// Returns the range of the datatype field, which holds a datatype or a shared reference.
    pub fn datatype(&self) -> Range<usize> {
        self.datatype.clone()
    }

    /// Returns the range of the dataspace field, which holds a dataspace or a shared reference.
    pub fn dataspace(&self) -> Range<usize> {
        self.dataspace.clone()
    }

    /// Returns the range of the element bytes, which ends at the end of the message.
    pub fn values(&self) -> Range<usize> {
        self.values.clone()
    }
}

/// The file widths, the resolver of shared fields, and the order of reads for decoding a
/// [`DecodedAttribute`].
///
/// With a context from [`Self::new`], the decoder reads the name, datatype, and dataspace fields
/// and their version 1 padding before it decodes any of them, so it returns
/// [`FormatError::UnexpectedEof`] for a message that ends inside one of those fields or its
/// padding, before it checks the flags byte or the datatype. With a context from
/// [`Self::screening_datatype`], the decoder decodes the datatype and passes it to a check before
/// it reads the dataspace field.
pub struct AttributeContext<'a> {
    widths: FormatWidths,
    resolver: &'a dyn SharedResolver,
    acquisition: Acquisition<'a>,
}

impl<'a> AttributeContext<'a> {
    /// Returns the context with which the decoder reads the name, datatype, and dataspace fields
    /// before it decodes any of them.
    ///
    /// The decoder decodes shared references at `widths`, reads dimensions at `widths.lengths`,
    /// and sizes variable-length element storage at `widths.offsets`. It resolves shared fields
    /// through `resolver`.
    pub fn new(widths: FormatWidths, resolver: &'a dyn SharedResolver) -> Self {
        Self {
            widths,
            resolver,
            acquisition: Acquisition::AllFields,
        }
    }

    /// Returns the context with which the decoder passes the decoded datatype to `screen` before
    /// it reads the dataspace field.
    ///
    /// The decoder calls `screen` once, and returns the error `screen` returns.
    pub fn screening_datatype(
        self,
        screen: &'a mut dyn FnMut(&Datatype) -> Result<(), FormatError>,
    ) -> Self {
        Self {
            acquisition: Acquisition::DatatypeFirst(screen),
            ..self
        }
    }
}

/// A value read from the start of an Attribute message, and the number of bytes read for it.
///
/// [`AttributeMessage::parse_name`] stops at the end of the name field and
/// [`AttributeMessage::parse_datatype_resolving`] at the end of the datatype field, so the rest of
/// the message is unread and [`Self::inspected_len`] is not the length of the message. The decoder
/// of [`DecodedAttribute`] reads the whole message and returns its length in [`Parsed::consumed`].
///
/// # Examples
///
/// The name field of a version 2 message named `abc` ends 12 bytes in, and the bytes after it may
/// be absent:
///
/// ```
/// use hdf5_pure_format::{__private as format, Datatype, FormatError, LengthWidth, OffsetWidth};
///
/// let message = format::AttributeMessage {
///     name: "abc".into(),
///     datatype: Datatype::Opaque { size: 1, tag: vec![] },
///     dataspace: format::Dataspace::scalar(),
///     raw_data: vec![7],
///     datatype_location: format::DatatypeLocation::Inline,
/// };
/// let widths = format::FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Eight };
/// let body = message.prepare(widths)?.to_bytes();
/// let name = format::AttributeMessage::parse_name(&body[..12])?;
/// assert_eq!(name.value(), "abc");
/// assert_eq!(name.inspected_len(), 12);
/// # Ok::<(), FormatError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AttributeInspection<T> {
    value: T,
    inspected_len: usize,
}

impl<T> AttributeInspection<T> {
    fn from_cursor(value: T, cursor: &ByteCursor<'_>) -> Self {
        Self {
            value,
            inspected_len: cursor.position(),
        }
    }

    /// Returns a reference to the value.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Returns the value and discards the inspected length.
    pub fn into_value(self) -> T {
        self.value
    }

    /// Returns the number of bytes read from the start of the message, to the end of the last
    /// field read and without its version 1 padding.
    pub fn inspected_len(&self) -> usize {
        self.inspected_len
    }
}

/// The order in which [`DecodedAttribute`] reads and decodes the fields.
enum Acquisition<'a> {
    /// The name, datatype, and dataspace fields and their padding, then the datatype.
    AllFields,
    /// The name and the datatype, then the check, then the dataspace field.
    DatatypeFirst(&'a mut dyn FnMut(&Datatype) -> Result<(), FormatError>),
}

/// An Attribute message borrowed for encoding at the selected file widths.
///
/// The writer writes the fixed prefix, the name with its terminator, the datatype field, the
/// dataspace field, and the element bytes in that order. The datatype field holds an inline
/// description or a reference to a committed datatype, and the dataspace field an inline
/// description or a shared message reference. Version 1 pads the name, datatype, and dataspace
/// fields with zeros to multiples of 8 bytes, and versions 2 and 3 have no padding. Use
/// [`MessageRecordLayout::prepare_record`][record] to write the body in a version 2 object header
/// record.
///
/// [record]: crate::object_header::MessageRecordLayout::prepare_record
#[derive(Debug)]
pub struct PreparedAttributeBody<'a> {
    message: &'a AttributeMessage,
    version: Version,
    name_size: u16,
    datatype_size: u16,
    dataspace_size: u16,
    charset: CharacterSet,
    datatype: PreparedField<PreparedDatatype<'a>>,
    dataspace: PreparedField<PreparedDataspace<'a>>,
    len: usize,
}

impl<'a> PreparedAttributeBody<'a> {
    /// Checks the fields of `message` for `version` and computes the body length.
    fn new(
        message: &'a AttributeMessage,
        version: Version,
        datatype: PreparedField<PreparedDatatype<'a>>,
        dataspace: PreparedField<PreparedDataspace<'a>>,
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
            *character_set = name_character_set(charset);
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
enum PreparedField<T> {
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

/// The version, the flags, and the declared field sizes of an Attribute message.
#[derive(Clone, Copy)]
struct Header {
    version: Version,
    flags: u8,
    name_size: usize,
    datatype_size: usize,
    dataspace_size: usize,
}

impl Header {
    /// Reads the prefix, and skips the name character set of version 3.
    fn acquire(cursor: &mut ByteCursor<'_>) -> Result<Self, FormatError> {
        let [version, flags] = cursor.array()?;
        let (version, flags) = match version {
            // Version 1 has no flags byte. The field after the version is unused.
            VERSION_ONE => (Version::One, 0),
            VERSION_TWO => (Version::Two, flags),
            VERSION_THREE => (Version::Three, flags),
            version => return Err(FormatError::InvalidAttributeVersion(version)),
        };
        let [
            name_low,
            name_high,
            datatype_low,
            datatype_high,
            dataspace_low,
            dataspace_high,
        ] = match version {
            Version::Three => {
                let [sizes @ .., _character_set] = cursor.array::<{ V3_PREFIX_SIZE - 2 }>()?;
                sizes
            }
            Version::One | Version::Two => cursor.array::<{ V1_V2_PREFIX_SIZE - 2 }>()?,
        };
        Ok(Self {
            version,
            flags,
            name_size: usize::from(u16::from_le_bytes([name_low, name_high])),
            datatype_size: usize::from(u16::from_le_bytes([datatype_low, datatype_high])),
            dataspace_size: usize::from(u16::from_le_bytes([dataspace_low, dataspace_high])),
        })
    }

    /// Reads the three fields and their padding, checks the padding, and decodes the datatype.
    fn decode_fields<'a>(
        self,
        cursor: &mut ByteCursor<'a>,
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<DecodedFields<'a>, FormatError> {
        let name = self.padded_field(cursor, self.name_size)?;
        let datatype = self.padded_field(cursor, self.datatype_size)?;
        let dataspace = self.padded_field(cursor, self.dataspace_size)?;
        for field in [name, datatype, dataspace] {
            field.require_zero_padding()?;
        }
        let shared = SharedFields::new(self.flags)?;
        let (decoded, datatype_location) =
            shared.decode_datatype(datatype.bytes, widths, resolver)?;
        Ok(DecodedFields {
            shared,
            name,
            datatype,
            dataspace,
            decoded,
            datatype_location,
        })
    }

    /// Decodes the datatype and passes it to `screen` before it reads the padding of the datatype
    /// field and the dataspace field.
    fn decode_fields_screening<'a>(
        self,
        cursor: &mut ByteCursor<'a>,
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
        screen: &mut dyn FnMut(&Datatype) -> Result<(), FormatError>,
    ) -> Result<DecodedFields<'a>, FormatError> {
        let LeadingFields {
            shared,
            name,
            datatype,
            decoded,
            datatype_location,
        } = self.decode_leading_fields(cursor, widths, resolver)?;
        screen(decoded.datatype())?;
        let datatype = self.pad(cursor, datatype)?;
        let dataspace = self.padded_field(cursor, self.dataspace_size)?;
        for field in [datatype, dataspace] {
            field.require_zero_padding()?;
        }
        Ok(DecodedFields {
            shared,
            name,
            datatype,
            dataspace,
            decoded,
            datatype_location,
        })
    }

    /// Reads the name field with its padding and the datatype field without its padding, and
    /// decodes the datatype.
    fn decode_leading_fields<'a>(
        self,
        cursor: &mut ByteCursor<'a>,
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<LeadingFields<'a>, FormatError> {
        let name = self.padded_field(cursor, self.name_size)?;
        let datatype = Field::take(cursor, self.datatype_size)?;
        name.require_zero_padding()?;
        let shared = SharedFields::new(self.flags)?;
        let (decoded, datatype_location) =
            shared.decode_datatype(datatype.bytes, widths, resolver)?;
        Ok(LeadingFields {
            shared,
            name,
            datatype,
            decoded,
            datatype_location,
        })
    }

    /// Takes a field of `len` bytes and its version 1 padding.
    fn padded_field<'a>(
        self,
        cursor: &mut ByteCursor<'a>,
        len: usize,
    ) -> Result<Field<'a>, UnexpectedEof> {
        let field = Field::take(cursor, len)?;
        self.pad(cursor, field)
    }

    /// Takes the padding that rounds a version 1 `field` up to a multiple of 8 bytes. Versions 2
    /// and 3 have no padding.
    fn pad<'a>(
        self,
        cursor: &mut ByteCursor<'a>,
        field: Field<'a>,
    ) -> Result<Field<'a>, UnexpectedEof> {
        let len = field.bytes.len();
        Ok(Field {
            padding: cursor.take(self.version.field_extent(len) - len)?,
            ..field
        })
    }
}

/// The three fields of a message and its decoded datatype.
struct DecodedFields<'a> {
    shared: SharedFields,
    name: Field<'a>,
    datatype: Field<'a>,
    dataspace: Field<'a>,
    decoded: DecodedDatatype,
    datatype_location: DatatypeLocation,
}

/// The name and datatype fields of a message and its decoded datatype.
struct LeadingFields<'a> {
    shared: SharedFields,
    name: Field<'a>,
    datatype: Field<'a>,
    decoded: DecodedDatatype,
    datatype_location: DatatypeLocation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Version {
    One,
    Two,
    Three,
}

impl Version {
    /// Returns version 2 for an ASCII name and version 3 otherwise.
    fn for_name(name: &str) -> Self {
        if name.is_ascii() {
            Self::Two
        } else {
            Self::Three
        }
    }

    fn get(self) -> u8 {
        match self {
            Self::One => VERSION_ONE,
            Self::Two => VERSION_TWO,
            Self::Three => VERSION_THREE,
        }
    }

    /// Returns the length of the fixed prefix, which in version 3 ends with the character set.
    fn prefix_size(self) -> usize {
        match self {
            Self::One | Self::Two => V1_V2_PREFIX_SIZE,
            Self::Three => V3_PREFIX_SIZE,
        }
    }

    /// Returns the length that a field of `len` bytes occupies with its version 1 padding.
    fn field_extent(self, len: usize) -> usize {
        match self {
            Self::One => len.next_multiple_of(V1_FIELD_ALIGNMENT),
            Self::Two | Self::Three => len,
        }
    }
}

/// A field of an Attribute message: its offset, the bytes the message declares for it, and its
/// version 1 padding.
#[derive(Clone, Copy)]
struct Field<'a> {
    start: usize,
    bytes: &'a [u8],
    padding: &'a [u8],
}

impl<'a> Field<'a> {
    fn take(cursor: &mut ByteCursor<'a>, len: usize) -> Result<Self, UnexpectedEof> {
        let start = cursor.position();
        Ok(Self {
            start,
            bytes: cursor.take(len)?,
            padding: &[],
        })
    }

    /// Returns the range of the declared bytes, without the padding.
    fn range(&self) -> Range<usize> {
        self.start..self.start + self.bytes.len()
    }

    /// Checks that every byte of the padding is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributePadding`] with the offset of the first nonzero byte
    /// in the padding.
    fn require_zero_padding(&self) -> Result<(), FormatError> {
        match self
            .padding
            .iter()
            .zip(self.range().end..)
            .find(|&(&byte, _)| byte != 0)
        {
            Some((&byte, offset)) => Err(FormatError::InvalidAttributePadding { offset, byte }),
            None => Ok(()),
        }
    }
}

/// A flags byte that sets no bit other than the shared datatype and shared dataspace bits.
#[derive(Clone, Copy)]
struct SharedFields(u8);

impl SharedFields {
    fn new(flags: u8) -> Result<Self, FormatError> {
        // libhdf5 rejects a flags byte that sets any other bit (`H5Oattr.c`, HDF5 2.1.0).
        if flags & !FLAG_ALL != 0 {
            return Err(FormatError::InvalidAttributeFlags(flags));
        }
        Ok(Self(flags))
    }

    fn datatype(self) -> bool {
        self.0 & FLAG_SHARED_DATATYPE != 0
    }

    fn dataspace(self) -> bool {
        self.0 & FLAG_SHARED_DATASPACE != 0
    }

    /// Decodes an inline datatype, or decodes the shared reference in `field` as an exact frame and
    /// then resolves it.
    fn decode_datatype(
        self,
        field: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<(DecodedDatatype, DatatypeLocation), FormatError> {
        if !self.datatype() {
            return Ok((
                DecodedDatatype::decode_frame(field, ())?,
                DatatypeLocation::Inline,
            ));
        }
        let reference = SharedMessageRef::decode_frame(field, widths)?;
        let body = resolver.resolve(&reference, MessageType::DATATYPE)?;
        Ok((
            body.as_body().decode::<DecodedDatatype>(())?.into_value(),
            // A shared datatype is either a committed object every user names, or one anonymous
            // copy in the file's shared-message heap. Only the first has an address and a path,
            // so a heap-stored one is reported as inline and written back spelled out.
            match reference.location {
                SharedLocation::ObjectHeader(address) => DatatypeLocation::Committed(address),
                SharedLocation::SohmHeap(_) => DatatypeLocation::Inline,
            },
        ))
    }

    /// Decodes an inline dataspace, or decodes the shared reference in `field` as an exact frame
    /// and then resolves it.
    fn decode_dataspace(
        self,
        field: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<Dataspace, FormatError> {
        if !self.dataspace() {
            return Dataspace::parse(field, widths.lengths);
        }
        let reference = SharedMessageRef::decode_frame(field, widths)?;
        let body = resolver.resolve(&reference, MessageType::DATASPACE)?;
        DataspaceRecord::decode(body.as_body(), widths.lengths).map(DataspaceRecord::into_shape)
    }
}

/// Returns the name in `bytes` up to its first null byte, with invalid UTF-8 replaced.
fn extract_name(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

// The "Name Character Set Encoding" values of "The Attribute Message", format specification
// version 4.0.
fn name_character_set(charset: &CharacterSet) -> u8 {
    match charset {
        CharacterSet::Ascii => 0,
        CharacterSet::Utf8 => 1,
    }
}

/// Bit 0 of an attribute message's flags byte: the datatype field holds a shared message
/// reference, to a committed datatype or into the shared-message heap, in place of the encoding
/// (`H5O_ATTR_FLAG_TYPE_SHARED`).
const FLAG_SHARED_DATATYPE: u8 = 0x01;

/// Bit 1: the same for the dataspace field (`H5O_ATTR_FLAG_SPACE_SHARED`).
const FLAG_SHARED_DATASPACE: u8 = 0x02;

/// Every flag bit the format defines (`H5O_ATTR_FLAG_ALL`).
const FLAG_ALL: u8 = FLAG_SHARED_DATATYPE | FLAG_SHARED_DATASPACE;

// The versions, the prefix sizes and the version 1 field alignment of "The Attribute Message",
// format specification version 4.0.
const VERSION_ONE: u8 = 1;
const VERSION_TWO: u8 = 2;
const VERSION_THREE: u8 = 3;
const V1_V2_PREFIX_SIZE: usize = 8;
const V3_PREFIX_SIZE: usize = 9;
const V1_FIELD_ALIGNMENT: usize = 8;

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use hdf5_pure_core::{FixedPointType, StringPadding};
    use rstest::rstest;
    use test_util::attribute;
    use test_util::dataspace;
    use test_util::datatype;
    use test_util::shared_message::{COMMITTED, HEAP};

    use super::*;
    use crate::address::StoredAddress;
    use crate::address::StoredAddressExt;
    use crate::datatype::byte_order::DatatypeByteOrder;
    use crate::object_header::OwnedBody;
    use crate::shared_message;

    #[rstest]
    #[case::version_one(AttributeVersion::One, attribute::Flags::NONE, false)]
    #[case::inline_v2(AttributeVersion::Two, attribute::Flags::NONE, false)]
    #[case::inline_v3(AttributeVersion::Three, attribute::Flags::NONE, false)]
    #[case::datatype_v2(AttributeVersion::Two, attribute::Flags::SHARED_DATATYPE, true)]
    #[case::datatype_v3(AttributeVersion::Three, attribute::Flags::SHARED_DATATYPE, true)]
    #[case::dataspace_only(AttributeVersion::Two, attribute::Flags::SHARED_DATASPACE, false)]
    #[case::both_fields(
        AttributeVersion::Three,
        attribute::Flags::SHARED_DATATYPE | attribute::Flags::SHARED_DATASPACE,
        true
    )]
    fn shared_datatype_reference_decodes_the_flagged_field(
        #[case] version: AttributeVersion,
        #[case] flags: attribute::Flags,
        #[case] shared: bool,
    ) {
        let reference = datatype::committed_reference(0x320);
        let dataspace = dataspace::scalar();
        let fixture = attribute::Attribute::new("type", &reference, &dataspace, &[]);
        let fixture = match version {
            AttributeVersion::One => fixture,
            AttributeVersion::Two => fixture.flags(flags),
            AttributeVersion::Three => fixture.flags(flags).character_set(ASCII_NAME_CHARACTER_SET),
        };
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&fixture.build(), WIDTHS).unwrap(),
            shared.then(|| committed_reference(0x320))
        );
    }

    #[rstest]
    #[case::v2_prefix(VERSION_TWO, 7, 8)]
    #[case::v3_prefix(VERSION_THREE, 8, 9)]
    #[case::v2_name(VERSION_TWO, 9, 10)]
    #[case::v3_name(VERSION_THREE, 10, 11)]
    #[case::v2_datatype(VERSION_TWO, 12, 13)]
    #[case::v3_datatype(VERSION_THREE, 13, 14)]
    #[case::v2_dataspace(VERSION_TWO, 14, 15)]
    #[case::v3_dataspace(VERSION_THREE, 15, 16)]
    fn borrowed_and_owned_attribute_fields_report_the_same_truncation(
        #[case] version: u8,
        #[case] available: usize,
        #[case] expected: usize,
    ) {
        let fixture = attribute::Attribute::new("a", &[0xa5; 3], &[0xc3; 2], &[])
            .flags(attribute::Flags::SHARED_DATATYPE);
        let mut bytes = if version == VERSION_THREE {
            fixture.character_set(ASCII_NAME_CHARACTER_SET).build()
        } else {
            fixture.build()
        };
        bytes.truncate(available);
        let error = FormatError::UnexpectedEof {
            expected,
            available,
        };
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap_err(),
            error
        );
        assert_eq!(AttributeMessage::parse(&bytes, 8).unwrap_err(), error);
    }

    #[rstest]
    #[case::empty(Vec::new(), FormatError::UnexpectedEof { expected: 2, available: 0 })]
    #[case::version_only(vec![VERSION_ONE], FormatError::UnexpectedEof { expected: 2, available: 1 })]
    #[case::short_v1(vec![VERSION_ONE, 0], FormatError::UnexpectedEof { expected: 8, available: 2 })]
    #[case::unknown_version(vec![5, 0], FormatError::InvalidAttributeVersion(5))]
    #[case::unknown_flags(
        attribute::Attribute::new("a", &[], &[], &[]).flags(attribute::Flags(0x80)).build(),
        FormatError::InvalidAttributeFlags(0x80)
    )]
    fn borrowed_and_owned_attributes_report_the_same_prefix_error(
        #[case] bytes: Vec<u8>,
        #[case] error: FormatError,
    ) {
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap_err(),
            error
        );
        assert_eq!(AttributeMessage::parse(&bytes, 8).unwrap_err(), error);
    }

    #[test]
    fn shared_datatype_reference_ignores_v1_reserved_flags() {
        let mut bytes = attribute::Attribute::new("a", &[], &[], &[]).build();
        bytes[1] = u8::MAX;
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
            None
        );
    }

    #[test]
    fn shared_datatype_reference_decodes_a_heap_reference() {
        let reference =
            PreparedSharedReference::heap([0xa5; shared_message::FHEAP_ID_LEN]).to_bytes();
        let bytes = attribute::Attribute::new("a", &reference, &[], &[])
            .flags(attribute::Flags::SHARED_DATATYPE)
            .build();
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
            Some(SharedMessageRef {
                version: 3,
                ref_type: HEAP,
                location: SharedLocation::SohmHeap([0xa5; shared_message::FHEAP_ID_LEN]),
            })
        );
    }

    #[test]
    fn shared_datatype_reference_decodes_fields_with_absent_and_large_values() {
        let mut bytes = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
        bytes.truncate(bytes.len() - 8);
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
            Some(committed_reference(0x320))
        );
        let resolver = StubResolver(crate::datatype::serialize_datatype(&i32_datatype()).unwrap());
        assert_eq!(
            AttributeMessage::parse_resolving_at_with_length_width(
                &bytes,
                LengthWidth::Eight,
                &resolver
            )
            .unwrap_err(),
            FormatError::UnexpectedEof {
                expected: bytes.len() + 4,
                available: bytes.len()
            }
        );
        let prefix = bytes.len();
        bytes.resize(prefix + 4_000_000, 0xa5);
        assert_eq!(
            AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
            Some(committed_reference(0x320))
        );
    }

    #[rstest]
    #[case::ascii_v2("scale", false, VERSION_TWO, ASCII_NAME_CHARACTER_SET)]
    #[case::ascii_forced_v3("scale", true, VERSION_THREE, ASCII_NAME_CHARACTER_SET)]
    #[case::utf8_auto_v3("échelle", false, VERSION_THREE, UTF8_NAME_CHARACTER_SET)]
    #[case::utf8_forced_v3("échelle", true, VERSION_THREE, UTF8_NAME_CHARACTER_SET)]
    fn serialized_name_declares_its_character_set(
        #[case] name: &str,
        #[case] version_three: bool,
        #[case] version: u8,
        #[case] character_set: u8,
    ) {
        let message = AttributeMessage {
            name: name.into(),
            datatype: i32_datatype(),
            dataspace: Dataspace::scalar(),
            raw_data: 7i32.to_le_bytes().to_vec(),
            datatype_location: DatatypeLocation::Inline,
        };
        let bytes = if version_three {
            message.serialize_v3(OffsetWidth::Eight, 8).unwrap()
        } else {
            message.serialize(OffsetWidth::Eight, 8).unwrap()
        };
        let datatype = crate::datatype::serialize_datatype(&i32_datatype()).unwrap();
        let dataspace = dataspace::scalar();
        let value = 7i32.to_le_bytes();
        let expected = attribute::Attribute::new(name, &datatype, &dataspace, &value);
        let expected = if version == VERSION_THREE {
            expected.character_set(character_set).build()
        } else {
            expected.flags(attribute::Flags::NONE).build()
        };
        assert_eq!(bytes, expected);
        assert_eq!(AttributeMessage::parse(&bytes, 8).unwrap(), message);
    }

    #[rstest]
    #[case::version_1(
        attribute::Attribute::new(
            "temp",
            &datatype::f64_le(),
            &dataspace::scalar(),
            &98.6f64.to_le_bytes(),
        )
        .build(),
        "temp",
        98.6f64.to_le_bytes().to_vec()
    )]
    #[case::version_1_short_name(
        attribute::Attribute::new(
            "x",
            &datatype::f64_le(),
            &dataspace::scalar(),
            &42.0f64.to_le_bytes(),
        )
        .build(),
        "x",
        42.0f64.to_le_bytes().to_vec()
    )]
    #[case::version_2_fixed_string(
        attribute::Attribute::new("label", &datatype::fixed_string(5), &dataspace::scalar(), b"hello")
            .flags(attribute::Flags::NONE)
            .build(),
        "label",
        b"hello".to_vec()
    )]
    #[case::version_2_short_fields(
        attribute::Attribute::new("ab", &datatype::fixed_string(2), &dataspace::scalar(), b"hi")
            .flags(attribute::Flags::NONE)
            .build(),
        "ab",
        b"hi".to_vec()
    )]
    #[case::version_2_array(
        attribute::Attribute::new(
            "vals",
            &datatype::f64_le(),
            &dataspace::v1(1, dataspace::Flags::NONE, &[3], None),
            &[1.0f64, 2.0, 3.0].map(f64::to_le_bytes).concat(),
        )
        .flags(attribute::Flags::NONE)
        .build(),
        "vals",
        [1.0f64, 2.0, 3.0].map(f64::to_le_bytes).concat()
    )]
    #[case::version_3_utf8_name(
        attribute::Attribute::new("note", &datatype::fixed_string(3), &dataspace::scalar(), b"abc")
            .character_set(1)
            .build(),
        "note",
        b"abc".to_vec()
    )]
    fn a_message_parses_to_its_name_and_value(
        #[case] message: Vec<u8>,
        #[case] attr_name: &str,
        #[case] raw_data: Vec<u8>,
    ) {
        let attr = AttributeMessage::parse(&message, 8).unwrap();
        assert_eq!(
            (attr.name.as_str(), attr.raw_data, attr.datatype_location),
            (attr_name, raw_data, DatatypeLocation::Inline)
        );
    }

    #[test]
    fn a_one_byte_message_is_unexpected_eof() {
        let data = [1u8];
        let err = AttributeMessage::parse(&data, 8).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: 2,
                available: 1
            }
        );
    }

    #[test]
    fn version_5_is_an_invalid_attribute_version() {
        let data = [5u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let err = AttributeMessage::parse(&data, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidAttributeVersion(5));
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum AttributeVersion {
        One,
        Two,
        Three,
    }

    /// Returns a version 2 attribute message with the flags byte `flags`, whose datatype field is
    /// a 10-byte reference to the committed type at address `0x320`, laid out as libhdf5 1.14.6
    /// wrote one.
    fn attr_with_committed_reference(flags: u8) -> Vec<u8> {
        attribute::Attribute::new(
            "shared_attr",
            &datatype::committed_reference(0x320),
            &dataspace::v1(1, dataspace::Flags::NONE, &[1], None),
            &7.0f64.to_le_bytes(),
        )
        .flags(attribute::Flags(flags))
        .build()
    }

    /// A resolver that returns one fixed message body, standing in for the
    /// object header a committed datatype lives in.
    struct StubResolver(Vec<u8>);

    impl SharedResolver for StubResolver {
        fn resolve(
            &self,
            _reference: &SharedMessageRef,
            _target: MessageType,
        ) -> Result<OwnedBody, FormatError> {
            Ok(OwnedBody::exact_object(self.0.clone()))
        }
    }

    #[test]
    fn a_shared_datatype_field_is_resolved_not_decoded() {
        let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
        let attr =
            AttributeMessage::parse_resolving(&data, 8, &StubResolver(datatype::f64_le())).unwrap();

        assert_eq!(attr.name, "shared_attr");
        assert!(matches!(
            attr.datatype,
            Datatype::FloatingPoint(numeric) if numeric.size().get() == 8
        ));
        assert_eq!(
            attr.datatype_location,
            DatatypeLocation::Committed(StoredAddress::new(0x320)),
            "the attribute must record which committed object it named, not just that it named one"
        );
    }

    #[test]
    fn an_unflagged_reference_reports_datatype_version_zero() {
        let data = attr_with_committed_reference(0);
        let err = AttributeMessage::parse(&data, 8).unwrap_err();

        assert_eq!(err, FormatError::InvalidDatatypeMessageVersion(0));
    }

    #[test]
    fn a_datatype_field_without_the_flag_is_recorded_as_inline() {
        let name = b"inline_attr\0";
        let dt_bytes = datatype::f64_le();
        let ds_bytes = dataspace::v1(1, dataspace::Flags::NONE, &[1], None);

        let mut data = vec![2u8, 0];
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(&1.5f64.to_le_bytes());

        let attr = AttributeMessage::parse(&data, 8).unwrap();

        assert_eq!(attr.name, "inline_attr");
        assert!(matches!(
            attr.datatype,
            Datatype::FloatingPoint(numeric) if numeric.size().get() == 8
        ));
        assert_eq!(attr.datatype_location, DatatypeLocation::Inline);
    }

    #[test]
    fn a_shared_datatype_field_is_rejected_without_a_resolver() {
        let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
        let err = AttributeMessage::parse(&data, 8).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnresolvedSharedMessage(MessageType::DATATYPE.to_u16())
        );
    }

    #[test]
    fn an_undefined_attribute_flag_bit_is_rejected() {
        let data = attr_with_committed_reference(0x04);
        let err = AttributeMessage::parse(&data, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidAttributeFlags(0x04));
    }

    #[test]
    fn a_name_reads_out_of_a_message_whose_datatype_is_a_reference() {
        let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
        assert_eq!(
            AttributeMessage::parse_name(&data).unwrap().into_value(),
            "shared_attr"
        );
        assert_eq!(
            AttributeMessage::parse(&data, 8),
            Err(FormatError::UnresolvedSharedMessage(
                MessageType::DATATYPE.to_u16()
            ))
        );
    }

    #[rstest]
    #[case::shared_datatype(attr_with_committed_reference(FLAG_SHARED_DATATYPE), true)]
    #[case::shared_dataspace(attr_with_committed_reference(FLAG_SHARED_DATASPACE), true)]
    #[case::no_shared_field(attr_with_committed_reference(0), false)]
    #[case::version_1_second_byte_unused(vec![1, 0xFF, 0, 0], false)]
    #[case::truncated(vec![2], true)]
    #[case::empty(Vec::new(), true)]
    #[case::unknown_version(vec![9, 0], true)]
    fn shares_a_field_reads_the_flags_byte(#[case] message: Vec<u8>, #[case] shares_a_field: bool) {
        assert_eq!(AttributeMessage::shares_a_field(&message), shares_a_field);
    }

    #[test]
    fn a_null_dataspace_attribute_ignores_record_padding() {
        // Five trailing zero bytes provide the record's 8-byte alignment padding.
        let name = b"empty\0";
        let dt_bytes = datatype::f64_le();
        let ds_bytes = vec![2u8, 0, 0, 2];

        let name_size = u16::try_from(name.len()).unwrap();
        let dt_size = u16::try_from(dt_bytes.len()).unwrap();
        let ds_size = u16::try_from(ds_bytes.len()).unwrap();

        let mut data = Vec::new();
        data.push(3);
        data.push(0);
        data.extend_from_slice(&name_size.to_le_bytes());
        data.extend_from_slice(&dt_size.to_le_bytes());
        data.extend_from_slice(&ds_size.to_le_bytes());
        data.push(1);
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(&[0u8; 5]);

        let attr = AttributeMessage::parse(&data, 8).unwrap();
        assert_eq!(attr.raw_data, Vec::<u8>::new());
    }

    #[test]
    fn a_truncated_attribute_payload_is_rejected() {
        let name = b"truncated\0";
        let dt_bytes = datatype::f64_le();
        let ds_bytes = dataspace::scalar();

        let name_size = u16::try_from(name.len()).unwrap();
        let dt_size = u16::try_from(dt_bytes.len()).unwrap();
        let ds_size = u16::try_from(ds_bytes.len()).unwrap();

        let mut data = Vec::new();
        data.push(3);
        data.push(0);
        data.extend_from_slice(&name_size.to_le_bytes());
        data.extend_from_slice(&dt_size.to_le_bytes());
        data.extend_from_slice(&ds_size.to_le_bytes());
        data.push(1);
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(&[0u8; 4]);

        let err = AttributeMessage::parse(&data, 8).unwrap_err();
        let FormatError::UnexpectedEof {
            expected,
            available,
        } = err
        else {
            panic!("expected UnexpectedEof, got {err:?}");
        };
        assert_eq!(available, data.len());
        assert_eq!(expected, data.len() + 4);
    }

    #[rstest]
    #[case::inline(
        DatatypeLocation::Inline,
        crate::datatype::serialize_datatype(&i32_datatype()).unwrap(),
        attribute::Flags::NONE
    )]
    #[case::committed(
        DatatypeLocation::Committed(StoredAddress::new(800)),
        datatype::committed_reference(800),
        attribute::Flags::SHARED_DATATYPE
    )]
    fn a_version_3_message_round_trips_with_an_inline_or_committed_datatype(
        #[case] datatype_location: DatatypeLocation,
        #[case] datatype_field: Vec<u8>,
        #[case] flags: attribute::Flags,
    ) {
        let attribute = AttributeMessage {
            name: "scale".into(),
            datatype: i32_datatype(),
            dataspace: Dataspace::scalar(),
            raw_data: 7i32.to_le_bytes().to_vec(),
            datatype_location,
        };
        let bytes = attribute.serialize_v3(OffsetWidth::Eight, 8).unwrap();

        assert_eq!(
            bytes,
            attribute::Attribute::new(
                "scale",
                &datatype_field,
                &dataspace::scalar(),
                &7i32.to_le_bytes(),
            )
            .flags(flags)
            .character_set(0)
            .build()
        );
        assert_eq!(
            AttributeMessage::parse_name(&bytes).map(AttributeInspection::into_value),
            Ok("scale".into())
        );
        assert_eq!(
            AttributeMessage::shares_a_field(&bytes),
            flags != attribute::Flags::NONE
        );
        let (decoded, consumed) = AttributeMessage::parse_resolving_at(&bytes, 8, &CommittedI32)
            .unwrap()
            .into_parts();
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded.fields().values(), bytes.len() - 4..bytes.len());
        assert_eq!(decoded.into_message(), attribute);
    }

    /// A resolver that returns the `i32` datatype for every reference, as if it were committed at
    /// the address the reference holds.
    struct CommittedI32;

    impl SharedResolver for CommittedI32 {
        fn resolve(
            &self,
            _reference: &SharedMessageRef,
            _target: MessageType,
        ) -> Result<OwnedBody, FormatError> {
            crate::datatype::serialize_datatype(&i32_datatype()).map(OwnedBody::exact_object)
        }
    }

    #[rstest]
    #[case::version_one(VERSION_ONE)]
    #[case::version_two(VERSION_TWO)]
    #[case::version_three(VERSION_THREE)]
    fn datatype_metadata_reads_types_from_messages_with_truncated_values(#[case] version: u8) {
        let datatype = datatype::fixed_string(4);
        let dataspace = dataspace::scalar();
        let message = attribute::Attribute::new("label", &datatype, &dataspace, &[]);
        let message = match version {
            VERSION_TWO => message.flags(attribute::Flags::NONE),
            VERSION_THREE => message.character_set(0),
            _ => message,
        };
        let bytes = message.build();
        assert_eq!(
            AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable)
                .unwrap()
                .into_value(),
            Datatype::String {
                size: 4,
                padding: StringPadding::NullPad,
                charset: CharacterSet::Ascii,
            }
        );
        assert_eq!(
            AttributeMessage::parse(&bytes, 8).unwrap_err(),
            FormatError::UnexpectedEof {
                expected: bytes.len() + 4,
                available: bytes.len(),
            }
        );
    }

    #[test]
    fn datatype_metadata_reads_inline_types_with_a_shared_dataspace() {
        let reference =
            PreparedSharedReference::heap([0xa5; shared_message::FHEAP_ID_LEN]).to_bytes();
        let bytes = attribute::Attribute::new("label", &datatype::fixed_string(4), &reference, &[])
            .flags(attribute::Flags(FLAG_SHARED_DATASPACE))
            .build();
        let datatype = AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable)
            .unwrap()
            .into_value();
        assert_eq!(
            datatype,
            Datatype::String {
                size: 4,
                padding: StringPadding::NullPad,
                charset: CharacterSet::Ascii,
            }
        );
        assert_eq!(
            AttributeMessage::parse(&bytes, 8).unwrap_err(),
            FormatError::UnresolvedSharedMessage(MessageType::DATASPACE.to_u16())
        );
    }

    #[rstest]
    #[case::accepted(false)]
    #[case::rejected(true)]
    fn datatype_inspection_resolves_shared_fields_once(#[case] reject: bool) {
        let bytes = attribute::Attribute::new(
            "label",
            &datatype::committed_reference(0x320),
            &datatype::committed_reference(0x640),
            b"abcd",
        )
        .flags(attribute::Flags(
            FLAG_SHARED_DATATYPE | FLAG_SHARED_DATASPACE,
        ))
        .build();
        let resolver = InspectionResolver {
            datatypes: Cell::new(0),
            dataspaces: Cell::new(0),
        };
        let inspected = Cell::new(0);
        let result = AttributeMessage::parse_inspecting_datatype(
            &bytes,
            FormatWidths::from_sizes(8, 8).unwrap(),
            &resolver,
            |datatype| {
                inspected.set(inspected.get() + 1);
                assert_eq!(datatype.type_size(), 4);
                if reject {
                    Err(FormatError::ResourceLimit {
                        limit: 0,
                        required: 1,
                    })
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(inspected.get(), 1);
        assert_eq!(resolver.datatypes.get(), 1);
        assert_eq!(resolver.dataspaces.get(), usize::from(!reject));
        if reject {
            assert_eq!(
                result.unwrap_err(),
                FormatError::ResourceLimit {
                    limit: 0,
                    required: 1
                }
            );
        } else {
            let parsed = result.unwrap();
            assert_eq!(parsed.name, "label");
            assert_eq!(parsed.raw_data, b"abcd");
            assert_eq!(
                parsed.datatype_location,
                DatatypeLocation::Committed(StoredAddress::new(0x320))
            );
            assert_eq!(parsed.dataspace, Dataspace::scalar());
        }
    }

    struct InspectionResolver {
        datatypes: Cell<usize>,
        dataspaces: Cell<usize>,
    }

    impl SharedResolver for InspectionResolver {
        fn resolve(
            &self,
            _reference: &SharedMessageRef,
            target: MessageType,
        ) -> Result<OwnedBody, FormatError> {
            match target {
                MessageType::DATATYPE => {
                    self.datatypes.set(self.datatypes.get() + 1);
                    Ok(OwnedBody::exact_object(datatype::fixed_string(4)))
                }
                MessageType::DATASPACE => {
                    self.dataspaces.set(self.dataspaces.get() + 1);
                    Ok(OwnedBody::exact_object(dataspace::scalar()))
                }
                _ => Err(FormatError::UnresolvedSharedMessage(target.to_u16())),
            }
        }
    }

    #[test]
    fn datatype_metadata_resolves_shared_types_from_prefix_fields() {
        let bytes =
            attribute::Attribute::new("label", &datatype::committed_reference(0x320), &[], &[])
                .flags(attribute::Flags(FLAG_SHARED_DATATYPE))
                .build();
        assert_eq!(
            AttributeMessage::parse_datatype_resolving(
                &bytes,
                WIDTHS,
                &StubResolver(datatype::fixed_string(4))
            )
            .unwrap()
            .into_value(),
            Datatype::String {
                size: 4,
                padding: StringPadding::NullPad,
                charset: CharacterSet::Ascii,
            }
        );
    }

    #[rstest]
    #[case::version(vec![5, 0], FormatError::InvalidAttributeVersion(5))]
    #[case::short(vec![VERSION_ONE], FormatError::UnexpectedEof { expected: 2, available: 1 })]
    #[case::prefix(vec![VERSION_THREE, 0], FormatError::UnexpectedEof { expected: V3_PREFIX_SIZE, available: 2 })]
    fn datatype_metadata_rejects_malformed_prefixes(
        #[case] bytes: Vec<u8>,
        #[case] expected: FormatError,
    ) {
        assert_eq!(
            AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable).unwrap_err(),
            expected
        );
    }

    fn committed_reference(address: u64) -> SharedMessageRef {
        SharedMessageRef {
            version: 2,
            ref_type: COMMITTED,
            location: SharedLocation::ObjectHeader(StoredAddress::new(address)),
        }
    }

    fn i32_datatype() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )
    }

    const WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };

    // "The Attribute Message" in format specification, version 4.0, defines the
    // version 3 Name Character Set Encoding values.
    const ASCII_NAME_CHARACTER_SET: u8 = 0;
    const UTF8_NAME_CHARACTER_SET: u8 = 1;
}

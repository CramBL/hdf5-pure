use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;
use core::ops::Range;

use hdf5_pure_core::__private::{DataspaceExt as _, ElementSize};
use hdf5_pure_core::Dataspace;

use crate::bytes::{ByteCursor, UnexpectedEof};
use crate::codec::{DecodeFrame as _, DecodePrefix as _};
use crate::convert::Narrow as _;
use crate::dataspace::{DataspaceFormatExt as _, DataspaceRecord, StoredDataspace};
use crate::datatype::{self, CharacterSet, Datatype};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::shared_message::{
    DatatypeLocation, SharedLocation, SharedMessageRef, SharedResolver, Unresolvable,
};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

/// An Attribute message: the name, datatype, dataspace, and data of one attribute.
///
/// [`super::read::Attribute`] decodes message versions 1, 2, and 3. [`super::write::AttributeBody::new`] selects
/// version 2 for ASCII names and version 3 for non-ASCII names. [`super::write::AttributeBody::v3`] selects
/// version 3 for either character set, and [`super::write::AttributeBody::v1`] selects version 1. The message is
/// defined in "The Attribute Message" of the [format specification, version 4.0][spec].
///
/// Two messages are equal when every field is equal, so a message that refers to a committed
/// datatype is not equal to one that encodes the same datatype.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute
#[derive(Clone, Debug, Eq, PartialEq)]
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

    /// Returns the raw name bytes of the attribute message in `data` up to the first null byte,
    /// without decoding its datatype or dataspace.
    ///
    /// Borrows the stored bytes verbatim without UTF-8 replacement. [`Self::parse_name`] decodes
    /// the same slice with lossy UTF-8 conversion and returns the inspected byte length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeVersion`] if the version is not 1, 2, or 3, and
    /// [`FormatError::UnexpectedEof`] if `data` ends before the end of the name field.
    pub fn name_bytes(data: &[u8]) -> Result<&[u8], FormatError> {
        let mut cursor = ByteCursor::new(data);
        let header = Header::acquire(&mut cursor)?;
        let name = Field::take(&mut cursor, header.name_size)?;
        Ok(trim_name_bytes(name.bytes))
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

    /// Replaces shared-heap fields in `data` with resolved bodies and keeps committed datatypes.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format method behind #[doc(hidden)] __private"
    )]
    pub fn inline_shared_heap_fields(
        data: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<InlineAttributeFields, FormatError> {
        let mut cursor = ByteCursor::new(data);
        let header = Header::acquire(&mut cursor)?;
        if header.version == Version::One {
            return Ok(InlineAttributeFields::Unchanged);
        }
        let shared = SharedFields::new(header.flags)?;
        if !shared.datatype() && !shared.dataspace() {
            return Ok(InlineAttributeFields::Unchanged);
        }
        let name = header.padded_field(&mut cursor, header.name_size)?;
        let datatype = header.padded_field(&mut cursor, header.datatype_size)?;
        let dataspace = header.padded_field(&mut cursor, header.dataspace_size)?;
        let values = cursor.remaining();

        let mut flags = header.flags;
        let inlined_datatype = if shared.datatype() {
            let reference = SharedMessageRef::decode_frame(datatype.bytes, widths)?;
            match reference.location {
                SharedLocation::ObjectHeader(_) => None,
                SharedLocation::SohmHeap(_) => {
                    flags &= !FLAG_SHARED_DATATYPE;
                    Some(
                        resolver
                            .resolve(&reference, MessageType::DATATYPE)?
                            .into_bytes(),
                    )
                }
            }
        } else {
            None
        };
        let inlined_dataspace = if shared.dataspace() {
            let reference = SharedMessageRef::decode_frame(dataspace.bytes, widths)?;
            match reference.location {
                SharedLocation::ObjectHeader(_) => {
                    return Ok(InlineAttributeFields::UnsupportedCommittedDataspace);
                }
                SharedLocation::SohmHeap(_) => {
                    flags &= !FLAG_SHARED_DATASPACE;
                    Some(
                        resolver
                            .resolve(&reference, MessageType::DATASPACE)?
                            .into_bytes(),
                    )
                }
            }
        } else {
            None
        };

        if inlined_datatype.is_none() && inlined_dataspace.is_none() {
            return Ok(InlineAttributeFields::Unchanged);
        }

        let datatype_bytes = inlined_datatype.as_deref().unwrap_or(datatype.bytes);
        let dataspace_bytes = inlined_dataspace.as_deref().unwrap_or(dataspace.bytes);
        let name_len = field_len_u16(name.bytes, "name", name.bytes.len())?;
        let datatype_len = field_len_u16(name.bytes, "datatype", datatype_bytes.len())?;
        let dataspace_len = field_len_u16(name.bytes, "dataspace", dataspace_bytes.len())?;

        let prefix_and_fields = header
            .version
            .prefix_size()
            .checked_add(name.bytes.len())
            .and_then(|n| n.checked_add(datatype_bytes.len()))
            .and_then(|n| n.checked_add(dataspace_bytes.len()))
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: header.version.prefix_size().to_u64(),
                length: name.bytes.len().to_u64(),
            })?;
        let total = prefix_and_fields
            .checked_add(values.len())
            .filter(|&len| len <= isize::MAX.cast_unsigned())
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: prefix_and_fields.to_u64(),
                length: values.len().to_u64(),
            })?;
        let mut out = Vec::with_capacity(total);
        out.push(header.version.get());
        out.push(flags);
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&datatype_len.to_le_bytes());
        out.extend_from_slice(&dataspace_len.to_le_bytes());
        if let Some(character_set) = header.character_set {
            out.push(character_set);
        }
        out.extend_from_slice(name.bytes);
        out.extend_from_slice(datatype_bytes);
        out.extend_from_slice(dataspace_bytes);
        out.extend_from_slice(values);
        Ok(InlineAttributeFields::Rewritten(out))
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
    /// The parser returns the same datatype from the whole message and from the bytes up to the
    /// end of the datatype field:
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_format::{__private as format, Dataspace, Datatype, FormatError, LengthWidth,
    ///     MessageType, OffsetWidth, ReferenceKind, ReferenceType};
    /// use format::Encode;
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
    /// let datatype = Datatype::Reference(ReferenceType::new(
    ///     NonZeroU32::new(8).unwrap(),
    ///     ReferenceKind::Object,
    /// ));
    /// let attribute = format::AttributeMessage {
    ///     name: "target".into(),
    ///     datatype: datatype.clone(),
    ///     dataspace: Dataspace::scalar(),
    ///     raw_data: vec![0; 8],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let widths = format::FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Four };
    /// let body = format::write::AttributeBody::new(&attribute, widths)?.to_bytes()?;
    /// let inspection = format::AttributeMessage::parse_datatype_resolving(&body, widths, &InlineOnly)?;
    /// let end = inspection.inspected_len();
    /// assert!(end < body.len());
    /// assert_eq!(inspection.into_value(), datatype);
    /// assert_eq!(
    ///     format::AttributeMessage::parse_datatype_resolving(&body[..end], widths, &InlineOnly)?
    ///         .into_value(),
    ///     datatype,
    /// );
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

    /// Checks that the values hold one stored element per dataspace element, with
    /// variable-length descriptors sized for `offset_width`-byte heap addresses.
    pub(super) fn require_value_extent(
        &self,
        offset_width: OffsetWidth,
    ) -> Result<(), FormatError> {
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

    pub(super) fn field_size(&self, field: &'static str, size: usize) -> Result<u16, FormatError> {
        size.narrow_or_else(|| FormatError::AttributeFieldTooLong {
            name: self.name.clone(),
            field,
            size,
            limit: usize::from(u16::MAX),
        })
    }

    pub(super) fn version_too_old(&self, version: Version, required: Version) -> FormatError {
        FormatError::AttributeVersionTooOld {
            name: self.name.clone(),
            version: version.get(),
            required: required.get(),
        }
    }
}

/// The byte ranges of the name, datatype, dataspace, and values of an Attribute message, from the
/// start of the message.
///
/// Each range covers the bytes the message declares for its field. The padding after a version 1
/// field is outside the range.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttributeFieldRanges {
    pub(super) name: Range<usize>,
    pub(super) datatype: Range<usize>,
    pub(super) dataspace: Range<usize>,
    pub(super) values: Range<usize>,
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
/// [`super::read::Attribute`].
///
/// With a context from [`Self::new`], the decoder reads the name, datatype, and dataspace fields
/// and their version 1 padding before it decodes any of them, so it returns
/// [`FormatError::UnexpectedEof`] for a message that ends inside one of those fields or its
/// padding, before it checks the flags byte or the datatype. With a context from
/// [`Self::screening_datatype`], the decoder decodes the datatype and passes it to a check before
/// it reads the dataspace field.
pub struct AttributeContext<'a> {
    pub(super) widths: FormatWidths,
    pub(super) resolver: &'a dyn SharedResolver,
    pub(super) acquisition: Acquisition<'a>,
}

impl<'a> AttributeContext<'a> {
    /// Returns the context of [`Self::new`] for a caller without access to the file.
    ///
    /// The decoder returns [`FormatError::UnresolvedSharedMessage`] for a shared datatype or
    /// dataspace.
    pub fn without_resolver(widths: FormatWidths) -> Self {
        Self::new(widths, &Unresolvable)
    }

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
    ///
    /// # Examples
    ///
    /// The decoder returns the error of a screen that rejects reference datatypes, even from a body
    /// cut at the end of the datatype field:
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_format::{
    ///     __private as format, Dataspace, Datatype, FormatError, LengthWidth, OffsetWidth,
    ///     ReferenceKind, ReferenceType,
    /// };
    /// use format::{AttributeContext, DecodePrefix, Encode, read};
    ///
    /// let widths = format::FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Four };
    /// let attribute = format::AttributeMessage {
    ///     name: "target".into(),
    ///     datatype: Datatype::Reference(ReferenceType::new(
    ///         NonZeroU32::new(8).unwrap(),
    ///         ReferenceKind::Object,
    ///     )),
    ///     dataspace: Dataspace::scalar(),
    ///     raw_data: vec![0; 8],
    ///     datatype_location: format::DatatypeLocation::Inline,
    /// };
    /// let body = format::write::AttributeBody::new(&attribute, widths)?.to_bytes()?;
    /// let end = read::Attribute::decode_prefix(&body, AttributeContext::without_resolver(widths))?
    ///     .into_value()
    ///     .fields()
    ///     .datatype()
    ///     .end;
    ///
    /// let mut screen = |datatype: &Datatype| match datatype {
    ///     Datatype::Reference(_) => Err(FormatError::ReferenceWidthUnsupported {
    ///         offset_size: 2,
    ///     }),
    ///     _ => Ok(()),
    /// };
    /// let context = AttributeContext::without_resolver(widths).screening_datatype(&mut screen);
    /// assert_eq!(
    ///     read::Attribute::decode_prefix(&body[..end], context).unwrap_err(),
    ///     FormatError::ReferenceWidthUnsupported { offset_size: 2 },
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    #[must_use]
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

impl fmt::Debug for AttributeContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AttributeContext")
            .field("widths", &self.widths)
            .finish_non_exhaustive()
    }
}

/// A value read from the start of an Attribute message, and the number of bytes read for it.
///
/// [`AttributeMessage::parse_name`] stops at the end of the name field and
/// [`AttributeMessage::parse_datatype_resolving`] at the end of the datatype field, so the rest of
/// the message is unread and [`Self::inspected_len`] is not the length of the message. The decoder
/// of [`super::read::Attribute`] reads the whole message and returns its length in
/// [`Parsed::consumed`](crate::codec::Parsed::consumed).
///
/// # Examples
///
/// The name field of a version 2 message named `abc` ends 12 bytes in, and the bytes after it may
/// be absent:
///
/// ```
/// use core::num::NonZeroU32;
/// use hdf5_pure_format::{
///     __private as format, Dataspace, Datatype, FormatError, LengthWidth, OffsetWidth, OpaqueType,
/// };
/// use format::Encode;
///
/// let message = format::AttributeMessage {
///     name: "abc".into(),
///     datatype: Datatype::Opaque(OpaqueType::untagged(NonZeroU32::new(1).unwrap())),
///     dataspace: Dataspace::scalar(),
///     raw_data: vec![7],
///     datatype_location: format::DatatypeLocation::Inline,
/// };
/// let widths = format::FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Eight };
/// let body = format::write::AttributeBody::new(&message, widths)?.to_bytes()?;
/// let name = format::AttributeMessage::parse_name(&body[..12])?;
/// assert_eq!(name.value(), "abc");
/// assert_eq!(name.inspected_len(), 12);
/// # Ok::<(), FormatError>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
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

/// The result of [`AttributeMessage::inline_shared_heap_fields`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InlineAttributeFields {
    /// An attribute message body with shared-heap fields written inline.
    Rewritten(Vec<u8>),
    /// Every field in the input message is inline or a committed datatype.
    Unchanged,
    /// The dataspace field holds a committed object-header reference.
    UnsupportedCommittedDataspace,
}

/// The order in which [`super::read::Attribute`] reads and decodes the fields.
pub(super) enum Acquisition<'a> {
    /// The name, datatype, and dataspace fields and their padding, then the datatype.
    AllFields,
    /// The name and the datatype, then the check, then the dataspace field.
    DatatypeFirst(&'a mut dyn FnMut(&Datatype) -> Result<(), FormatError>),
}

/// The version, the flags, and the declared field sizes of an Attribute message.
#[derive(Clone, Copy)]
pub(super) struct Header {
    version: Version,
    flags: u8,
    name_size: usize,
    datatype_size: usize,
    dataspace_size: usize,
    character_set: Option<u8>,
}

impl Header {
    /// Reads the prefix, including the name character set of version 3.
    pub(super) fn acquire(cursor: &mut ByteCursor<'_>) -> Result<Self, FormatError> {
        let [version, flags] = cursor.array()?;
        let (version, flags) = match version {
            // Version 1 has no flags byte. The field after the version is unused.
            VERSION_ONE => (Version::One, 0),
            VERSION_TWO => (Version::Two, flags),
            VERSION_THREE => (Version::Three, flags),
            version => return Err(FormatError::InvalidAttributeVersion(version)),
        };
        let (
            [
                name_low,
                name_high,
                datatype_low,
                datatype_high,
                dataspace_low,
                dataspace_high,
            ],
            character_set,
        ) = match version {
            Version::Three => {
                let [sizes @ .., character_set] = cursor.array::<{ V3_PREFIX_SIZE - 2 }>()?;
                (sizes, Some(character_set))
            }
            Version::One | Version::Two => (cursor.array::<{ V1_V2_PREFIX_SIZE - 2 }>()?, None),
        };
        Ok(Self {
            version,
            flags,
            name_size: usize::from(u16::from_le_bytes([name_low, name_high])),
            datatype_size: usize::from(u16::from_le_bytes([datatype_low, datatype_high])),
            dataspace_size: usize::from(u16::from_le_bytes([dataspace_low, dataspace_high])),
            character_set,
        })
    }

    pub(super) fn version(self) -> Version {
        self.version
    }

    /// Reads the three fields and their padding, checks the padding, and decodes the datatype.
    pub(super) fn decode_fields<'a>(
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
    pub(super) fn decode_fields_screening<'a>(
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
pub(super) struct DecodedFields<'a> {
    pub(super) shared: SharedFields,
    pub(super) name: Field<'a>,
    pub(super) datatype: Field<'a>,
    pub(super) dataspace: Field<'a>,
    pub(super) decoded: datatype::read::Datatype,
    pub(super) datatype_location: DatatypeLocation,
}

/// The name and datatype fields of a message and its decoded datatype.
struct LeadingFields<'a> {
    shared: SharedFields,
    name: Field<'a>,
    datatype: Field<'a>,
    decoded: datatype::read::Datatype,
    datatype_location: DatatypeLocation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Version {
    One,
    Two,
    Three,
}

impl Version {
    /// Returns version 2 for an ASCII name and version 3 otherwise.
    pub(super) fn for_name(name: &str) -> Self {
        if name.is_ascii() {
            Self::Two
        } else {
            Self::Three
        }
    }

    pub(super) fn get(self) -> u8 {
        match self {
            Self::One => VERSION_ONE,
            Self::Two => VERSION_TWO,
            Self::Three => VERSION_THREE,
        }
    }

    /// Returns the length of the fixed prefix, which in version 3 ends with the character set.
    pub(super) fn prefix_size(self) -> usize {
        match self {
            Self::One | Self::Two => V1_V2_PREFIX_SIZE,
            Self::Three => V3_PREFIX_SIZE,
        }
    }

    /// Returns the length that a field of `len` bytes occupies with its version 1 padding.
    pub(super) fn field_extent(self, len: usize) -> usize {
        match self {
            Self::One => len.next_multiple_of(V1_FIELD_ALIGNMENT),
            Self::Two | Self::Three => len,
        }
    }
}

/// A field of an Attribute message: its offset, the bytes the message declares for it, and its
/// version 1 padding.
#[derive(Clone, Copy)]
pub(super) struct Field<'a> {
    start: usize,
    pub(super) bytes: &'a [u8],
    padding: &'a [u8],
}

impl<'a> Field<'a> {
    pub(super) fn take(cursor: &mut ByteCursor<'a>, len: usize) -> Result<Self, UnexpectedEof> {
        let start = cursor.position();
        Ok(Self {
            start,
            bytes: cursor.take(len)?,
            padding: &[],
        })
    }

    /// Returns the range of the declared bytes, without the padding.
    pub(super) fn range(&self) -> Range<usize> {
        self.start..self.start + self.bytes.len()
    }

    /// Checks that every byte of the padding is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributePadding`] with the offset of the first nonzero byte
    /// in the padding.
    fn require_zero_padding(&self) -> Result<(), FormatError> {
        require_zero_padding(self.padding, self.range().end)
    }
}

/// A flags byte that sets no bit other than the shared datatype and shared dataspace bits.
#[derive(Clone, Copy)]
pub(super) struct SharedFields(u8);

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
    ) -> Result<(datatype::read::Datatype, DatatypeLocation), FormatError> {
        if !self.datatype() {
            return Ok((
                datatype::read::Datatype::decode_frame(field, ())?,
                DatatypeLocation::Inline,
            ));
        }
        let reference = SharedMessageRef::decode_frame(field, widths)?;
        let body = resolver.resolve(&reference, MessageType::DATATYPE)?;
        Ok((
            body.as_body()
                .decode::<datatype::read::Datatype>(())?
                .into_value(),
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
    pub(super) fn decode_dataspace(
        self,
        version: Version,
        field: Field<'_>,
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<Dataspace, FormatError> {
        if !self.dataspace() {
            return decode_inline_dataspace(version, field, widths.lengths);
        }
        let reference = SharedMessageRef::decode_frame(field.bytes, widths)?;
        let body = resolver.resolve(&reference, MessageType::DATASPACE)?;
        DataspaceRecord::decode(body.as_body(), widths.lengths).map(DataspaceRecord::into_shape)
    }
}

// `H5O__attr_decode` (`H5Oattr.c`) and `H5O__sdspace_decode` (`H5Osdspace.c`), HDF5 2.2.0, decode
// the dataspace prefix and align version 1 fields to 8 bytes. Older libhdf5 releases wrote a
// version 1 inline dataspace field length already rounded up to 8 bytes with zero padding inside
// the declared field.
fn decode_inline_dataspace(
    version: Version,
    field: Field<'_>,
    width: LengthWidth,
) -> Result<Dataspace, FormatError> {
    if version != Version::One {
        return Dataspace::parse(field.bytes, width);
    }
    let parsed = StoredDataspace::decode_prefix(field.bytes, width)?;
    let consumed = parsed.consumed();
    let trailing = &field.bytes[consumed..];
    if !trailing.is_empty() {
        if field.bytes.len() != version.field_extent(consumed) {
            return Err(FormatError::TrailingMetadataBytes {
                consumed,
                frame_len: field.bytes.len(),
            });
        }
        require_zero_padding(trailing, field.range().start + consumed)?;
    }
    parsed.into_value().into_dataspace()
}

fn require_zero_padding(padding: &[u8], start_offset: usize) -> Result<(), FormatError> {
    match padding
        .iter()
        .zip(start_offset..)
        .find(|&(&byte, _)| byte != 0)
    {
        Some((&byte, offset)) => Err(FormatError::InvalidAttributePadding { offset, byte }),
        None => Ok(()),
    }
}

fn field_len_u16(name_bytes: &[u8], field: &'static str, size: usize) -> Result<u16, FormatError> {
    size.narrow_or_else(|| FormatError::AttributeFieldTooLong {
        name: extract_name(name_bytes),
        field,
        size,
        limit: usize::from(u16::MAX),
    })
}

/// Returns the name in `bytes` up to its first null byte, with invalid UTF-8 replaced.
pub(super) fn extract_name(bytes: &[u8]) -> String {
    String::from_utf8_lossy(trim_name_bytes(bytes)).into_owned()
}

fn trim_name_bytes(bytes: &[u8]) -> &[u8] {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    &bytes[..end]
}

// The "Name Character Set Encoding" values of "The Attribute Message", format specification
// version 4.0.
pub(super) fn name_character_set(charset: &CharacterSet) -> u8 {
    match charset {
        CharacterSet::Ascii => 0,
        CharacterSet::Utf8 => 1,
    }
}

/// Bit 0 of an attribute message's flags byte: the datatype field holds a shared message
/// reference, to a committed datatype or into the shared-message heap, in place of the encoding
/// (`H5O_ATTR_FLAG_TYPE_SHARED`).
pub(super) const FLAG_SHARED_DATATYPE: u8 = 0x01;

/// Bit 1: the same for the dataspace field (`H5O_ATTR_FLAG_SPACE_SHARED`).
pub(super) const FLAG_SHARED_DATASPACE: u8 = 0x02;

/// Every flag bit the format defines (`H5O_ATTR_FLAG_ALL`).
const FLAG_ALL: u8 = FLAG_SHARED_DATATYPE | FLAG_SHARED_DATASPACE;

// The versions, the prefix sizes and the version 1 field alignment of "The Attribute Message",
// format specification version 4.0.
pub(super) const VERSION_ONE: u8 = 1;
pub(super) const VERSION_TWO: u8 = 2;
pub(super) const VERSION_THREE: u8 = 3;
pub(super) const V1_V2_PREFIX_SIZE: usize = 8;
pub(super) const V3_PREFIX_SIZE: usize = 9;
const V1_FIELD_ALIGNMENT: usize = 8;

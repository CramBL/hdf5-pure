//! Decoded wire representation of Attribute messages.

use core::num::NonZeroU64;

use hdf5_pure_core::__private::{DataspaceExt as _, ElementSize};

use super::message::{
    self, Acquisition, AttributeContext, AttributeFieldRanges, AttributeMessage, DecodedFields,
    Field, Header,
};
use crate::bytes::ByteCursor;
use crate::codec::{DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;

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
/// decoder reads that padding and rejects a nonzero byte in it. When a version 1 inline dataspace
/// field declares a length already rounded up to a multiple of 8 bytes, the decoder accepts zero
/// alignment padding inside the declared field and rejects nonzero padding or any other trailing
/// bytes. A caller selects through [`AttributeContext`] the order in which the decoder reads and
/// decodes the fields.
///
/// # Examples
///
/// A version 2 message stores the name `abc` and its null terminator in bytes `8..12`, and the
/// decoder leaves the byte after the values unread:
///
/// ```
/// use core::num::NonZeroU32;
/// use hdf5_pure_format::{
///     __private as format, Dataspace, Datatype, FormatError, LengthWidth, OffsetWidth, OpaqueType,
/// };
/// use format::{AttributeContext, DecodePrefix, Encode, read};
///
/// let widths = format::FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Eight };
/// let message = format::AttributeMessage {
///     name: "abc".into(),
///     datatype: Datatype::Opaque(OpaqueType::untagged(NonZeroU32::new(2).unwrap())),
///     dataspace: Dataspace::scalar(),
///     raw_data: vec![7, 9],
///     datatype_location: format::DatatypeLocation::Inline,
/// };
/// let mut input = format::write::AttributeBody::new(&message, widths)?.to_bytes()?;
/// let end = input.len();
/// input.push(0xa5);
///
/// let (decoded, consumed) =
///     read::Attribute::decode_prefix(&input, AttributeContext::without_resolver(widths))?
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
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attribute {
    message: AttributeMessage,
    fields: AttributeFieldRanges,
}

impl Attribute {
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

impl<'input> DecodePrefix<'input> for Attribute {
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
        let shape = shared.decode_dataspace(header.version(), dataspace, widths, resolver)?;
        let element_size =
            ElementSize::from(NonZeroU64::from(decoded.element_size_at(widths.offsets)?));
        let values = Field::take(&mut cursor, shape.byte_length(element_size)?.to_usize()?)?;
        Ok(Parsed::from_cursor(
            Self {
                message: AttributeMessage {
                    name: message::extract_name(name.bytes),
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

impl Sealed for Attribute {}

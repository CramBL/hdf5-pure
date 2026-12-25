//! Attribute names and message preparation.

use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::FormatWidths;

use crate::error::FormatError;
use crate::type_builders::{self, AttrSpec, AttributeSpecs};

/// Encoded attributes, whose variable-length values hold placeholder heap addresses.
///
/// A writer places the strings of those values in global heap collections of its choosing.
#[derive(Debug)]
pub struct PreparedAttributes {
    pub messages: Vec<AttributeMessage>,
}

impl PreparedAttributes {
    /// Prepares every attribute message.
    ///
    /// # Errors
    ///
    /// Returns the error from parsing a name or encoding a value in an invalid specification.
    pub fn parse(specs: &AttributeSpecs) -> Result<Self, FormatError> {
        let mut messages = Vec::with_capacity(specs.len());
        for (name, spec) in specs {
            messages.push(AttributeName::try_from(name.as_str())?.to_message(spec)?);
        }
        Ok(Self { messages })
    }
}

/// A nonempty attribute name without null bytes.
///
/// The name and its null terminator fit in the two-byte "Name Size" field of attribute message
/// versions 1, 2, and 3, defined in "The Attribute Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute
#[derive(Debug)]
pub struct AttributeName<'a>(&'a str);

impl AttributeName<'_> {
    /// Encodes `value` using this attribute name.
    ///
    /// Variable-length values use placeholder heap addresses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length string
    /// exceeds [`u32::MAX`] bytes.
    pub fn build_value(&self, value: &AttrValue) -> Result<AttributeMessage, FormatError> {
        type_builders::build_attr_message(self.0, value)
    }

    /// Encodes or copies an attribute through [`AttrSpec::to_message`].
    ///
    /// Uses this name for decoded values and preserves the name of a copied message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length string
    /// exceeds [`u32::MAX`] bytes.
    pub fn to_message(&self, spec: &AttrSpec) -> Result<AttributeMessage, FormatError> {
        spec.to_message(self.0)
    }
}

impl<'a> TryFrom<&'a str> for AttributeName<'a> {
    type Error = FormatError;

    /// Parses an attribute name for creation or editing.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeName`] if `name` is empty or contains a null byte.
    /// Returns [`FormatError::AttributeFieldTooLong`] if `name` and its null terminator exceed
    /// [`u16::MAX`] bytes.
    fn try_from(name: &'a str) -> Result<Self, FormatError> {
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(FormatError::InvalidAttributeName { name: name.into() });
        }
        if name.len() >= usize::from(u16::MAX) {
            return Err(FormatError::AttributeFieldTooLong {
                name: name.into(),
                field: "name",
                size: name.len().saturating_add(1),
                limit: usize::from(u16::MAX),
            });
        }
        Ok(Self(name))
    }
}

/// Checks the creation policy for object and dataset-region references.
///
/// # Errors
///
/// Returns [`FormatError::ReferenceWidthUnsupported`] if an address-bearing datatype is paired
/// with two- or four-byte file offsets, including nested occurrences.
pub fn require_reference_width(
    widths: FormatWidths,
    datatype: &Datatype,
) -> Result<(), FormatError> {
    if widths.offsets != OffsetWidth::Eight
        && hdf5_pure_format::__private::datatype_holds_object_address(datatype)
    {
        return Err(FormatError::ReferenceWidthUnsupported {
            offset_size: widths.offsets.get(),
        });
    }
    Ok(())
}

/// Checks existing collection byte lengths against the selected length width.
///
/// # Errors
///
/// Returns [`FormatError::LengthTooLarge`] if a collection exceeds `widths.lengths`.
pub fn validate_collections(
    widths: FormatWidths,
    collections: &[Vec<u8>],
) -> Result<(), FormatError> {
    let maximum = u64::MAX >> (64 - 8 * widths.lengths.get());
    for collection in collections {
        if collection.len() as u64 > maximum {
            return Err(FormatError::LengthTooLarge {
                length: collection.len() as u64,
                length_size: widths.lengths.get(),
            });
        }
    }
    Ok(())
}

/// Checks attribute reference policy and converts canonical variable-length raw values.
///
/// # Errors
///
/// Returns the errors of [`require_reference_width`]. Propagates variable-length conversion
/// errors for invalid layouts, buffer ranges, or addresses.
pub fn prepare_attribute_widths(
    widths: FormatWidths,
    messages: &mut [AttributeMessage],
) -> Result<(), FormatError> {
    for message in messages {
        require_reference_width(widths, &message.datatype)?;
        hdf5_pure_format::__private::narrow_variable_length_references(
            widths.offsets,
            &message.datatype,
            &mut message.raw_data,
            None,
        )?;
    }
    Ok(())
}

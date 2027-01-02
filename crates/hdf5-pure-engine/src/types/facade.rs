//! High-level attribute decoding over [`Source`] and the global heap.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::Source;
use hdf5_pure_data::__private::{self as data, AttrValueDecodeError, DecodedAttrValue};
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_io::__private::SourceReader;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::global_heap;

use crate::error::Error;

/// Decodes a slice of attribute messages into a name-to-value map.
///
/// Omits attributes whose datatype has no [`AttrValue`] representation.
///
/// # Errors
///
/// Returns [`Error::AttributeDecode`] with the failing attribute's name if
/// decoding any supported attribute fails.
pub(crate) fn attrs_to_map(
    attrs: &[AttributeMessage],
    source: &(impl Source + ?Sized),
    widths: FormatWidths,
    addresses: AddressMap,
) -> Result<BTreeMap<String, AttrValue>, Error> {
    let mut map = BTreeMap::new();
    for attr in attrs {
        match decode_attr_value(attr, source, widths, addresses).map_err(|source| {
            Error::AttributeDecode {
                name: attr.name.clone(),
                source,
            }
        })? {
            DecodedAttrValue::Value(value) => {
                map.insert(attr.name.clone(), value);
            }
            DecodedAttrValue::Unsupported => {}
        }
    }
    Ok(map)
}

/// Decodes one [`AttributeMessage`] into an [`AttrValue`].
///
/// # Errors
///
/// Returns [`Error::AttributeDatatypeUnsupported`] if the attribute's datatype has no
/// [`AttrValue`] representation, or [`Error::AttributeDecode`] with the attribute's name if
/// decoding a supported attribute fails.
#[cfg(any(feature = "provenance", test))]
pub(crate) fn attr_to_value(
    attr: &AttributeMessage,
    source: &(impl Source + ?Sized),
    widths: FormatWidths,
    addresses: AddressMap,
) -> Result<AttrValue, Error> {
    decode_attr_to_value(attr, widths.offsets, |descriptors, visit| {
        global_heap::visit_descriptor_payloads(
            &SourceReader::new(source),
            ImageFormat::new(widths, addresses),
            descriptors,
            1,
            |payload| visit(payload.into_bytes()),
        )
        .map_err(|source| Error::AttributeDecode {
            name: attr.name.clone(),
            source,
        })
    })
}

pub(crate) fn decode_attr_to_value(
    attr: &AttributeMessage,
    offset_width: OffsetWidth,
    resolve_vlen_payloads: impl FnOnce(
        &[VariableLengthDescriptor],
        &mut dyn FnMut(Option<Vec<u8>>),
    ) -> Result<(), Error>,
) -> Result<AttrValue, Error> {
    let decoded = data::decode_stored_attr_value(
        &attr.datatype,
        &attr.dataspace,
        &attr.raw_data,
        offset_width,
        resolve_vlen_payloads,
    )
    .map_err(|error| match error {
        AttrValueDecodeError::Format(source) => Error::AttributeDecode {
            name: attr.name.clone(),
            source,
        },
        AttrValueDecodeError::Resolve(error) => error,
    })?;
    match decoded {
        DecodedAttrValue::Value(value) => Ok(value),
        DecodedAttrValue::Unsupported => Err(Error::AttributeDatatypeUnsupported {
            name: attr.name.clone(),
            datatype: attr.datatype.clone(),
        }),
    }
}

/// Decodes one [`AttributeMessage`], resolving variable-length string payloads
/// from the global heap in `source`.
///
/// # Errors
///
/// Returns a [`FormatError`] if decoding the attribute or reading a referenced
/// global-heap payload fails.
pub(super) fn decode_attr_value(
    attr: &AttributeMessage,
    source: &(impl Source + ?Sized),
    widths: FormatWidths,
    addresses: AddressMap,
) -> Result<DecodedAttrValue, FormatError> {
    data::decode_stored_attr_value(
        &attr.datatype,
        &attr.dataspace,
        &attr.raw_data,
        widths.offsets,
        |descriptors, visit| {
            global_heap::visit_descriptor_payloads(
                &SourceReader::new(source),
                ImageFormat::new(widths, addresses),
                descriptors,
                1,
                |payload| visit(payload.into_bytes()),
            )
        },
    )
    .map_err(|error| match error {
        AttrValueDecodeError::Format(error) | AttrValueDecodeError::Resolve(error) => error,
    })
}

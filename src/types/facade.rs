//! High-level attribute map decoding over [`Source`] and the global heap.

use std::collections::HashMap;
use std::string::String;

use crate::address::{AddressMap, ImageFormat};
use crate::attribute::AttributeMessage;
use crate::error::{Error, FormatError};
use crate::global_heap;
use crate::source::{Source, SourceReader};
use crate::type_builders::AttrValue;
use crate::types::attr_decode::{self, DecodedAttrValue};
use crate::width::FormatWidths;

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
) -> Result<HashMap<String, AttrValue>, Error> {
    let mut map = HashMap::new();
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
    attr_decode::decode_stored_attr_value(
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
}

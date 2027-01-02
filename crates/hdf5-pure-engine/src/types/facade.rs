//! High-level attribute decoding over [`Source`] and the global heap.

use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::OffsetWidth;
#[cfg(any(doc, feature = "provenance", test))]
use hdf5_pure_core::Source;
use hdf5_pure_data::__private::{self as data, AttrValueDecodeError, DecodedAttrValue};
use hdf5_pure_format::__private::AttributeMessage;
#[cfg(any(feature = "provenance", test))]
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::VariableLengthDescriptor;
#[cfg(any(feature = "provenance", test))]
use hdf5_pure_io::__private::SourceReader;
#[cfg(any(feature = "provenance", test))]
use hdf5_pure_metadata::__private::AddressMap;
#[cfg(any(feature = "provenance", test))]
use hdf5_pure_metadata::__private::ImageFormat;
#[cfg(any(feature = "provenance", test))]
use hdf5_pure_metadata::__private::global_heap;

use crate::error::Error;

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

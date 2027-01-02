//! Attribute-value helpers shared by integration tests.

use alloc::collections::BTreeMap;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_engine::{Attrs, Error};
#[cfg(feature = "libhdf5")]
use libhdf5::Location;
#[cfg(feature = "libhdf5")]
use libhdf5::types::VarLenUnicode;

#[expect(
    clippy::missing_panics_doc,
    reason = "workspace-private test helper has no doc comment"
)]
#[track_caller]
pub fn attrs_map(attrs: Attrs) -> BTreeMap<String, AttrValue> {
    collect_attrs(attrs).unwrap()
}

#[expect(
    clippy::missing_panics_doc,
    reason = "workspace-private test helper has no doc comment"
)]
#[track_caller]
pub fn supported_attrs_map(attrs: Attrs) -> BTreeMap<String, AttrValue> {
    collect_supported_attrs(attrs).unwrap()
}

#[expect(
    clippy::missing_panics_doc,
    reason = "workspace-private test helper has no doc comment"
)]
#[track_caller]
pub fn attr_datatypes_map(attrs: Attrs) -> BTreeMap<String, Datatype> {
    collect_attr_datatypes(attrs).unwrap()
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private test helper has no doc comment"
)]
pub fn collect_attrs(attrs: Attrs) -> Result<BTreeMap<String, AttrValue>, Error> {
    attrs
        .map(|attr| {
            let attr = attr?;
            let value = attr.value()?;
            Ok((attr.name().to_owned(), value))
        })
        .collect()
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private test helper has no doc comment"
)]
pub fn collect_supported_attrs(attrs: Attrs) -> Result<BTreeMap<String, AttrValue>, Error> {
    let mut map = BTreeMap::new();
    for attr in attrs {
        let attr = attr?;
        match attr.value() {
            Ok(value) => {
                map.insert(attr.name().to_owned(), value);
            }
            Err(Error::AttributeDatatypeUnsupported { .. }) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(map)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private test helper has no doc comment"
)]
pub fn collect_attr_datatypes(attrs: Attrs) -> Result<BTreeMap<String, Datatype>, Error> {
    attrs
        .map(|attr| {
            let attr = attr?;
            Ok((attr.name().to_owned(), attr.datatype().clone()))
        })
        .collect()
}

/// Returns the strings in an array-of-strings attribute.
///
/// Accepts either variable-length ASCII character arrays or fixed-width string arrays, since the
/// reader may represent equivalent HDF5 string-array datatypes with either variant.
///
/// # Panics
///
/// Panics if the attribute `name` is absent or does not hold an array of strings.
#[track_caller]
pub fn string_array(attrs: &BTreeMap<String, AttrValue>, name: &str) -> Vec<String> {
    match attrs.get(name) {
        Some(AttrValue::VarLenAsciiCharArray(values) | AttrValue::StringArray(values)) => {
            values.clone()
        }
        other => panic!("expected an array-of-strings attribute {name:?}, got {other:?}"),
    }
}

/// Writes a one-dimensional native variable-length Unicode attribute.
///
/// # Panics
///
/// Panics if a value contains a NUL byte or libhdf5 cannot create or write the attribute.
#[cfg(feature = "libhdf5")]
pub fn write_unicode_array(location: &Location, name: &str, values: &[&str]) {
    let strings = values
        .iter()
        .map(|value| value.parse::<VarLenUnicode>().unwrap())
        .collect::<Vec<_>>();
    location
        .new_attr::<VarLenUnicode>()
        .shape(values.len())
        .create(name)
        .unwrap()
        .write_raw(&strings)
        .unwrap();
}

/// Reads a native variable-length Unicode attribute into owned strings.
///
/// # Panics
///
/// Panics if libhdf5 cannot open or read the attribute as variable-length Unicode strings.
#[cfg(feature = "libhdf5")]
pub fn unicode_array(location: &Location, name: &str) -> Vec<String> {
    location
        .attr(name)
        .unwrap()
        .read_raw::<VarLenUnicode>()
        .unwrap()
        .iter()
        .map(|value| value.as_str().to_owned())
        .collect()
}

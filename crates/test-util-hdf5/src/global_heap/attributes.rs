//! Native fixtures for variable-length ASCII attributes.

use libhdf5::Location;
use libhdf5::types::VarLenAscii;

/// Writes `value` to a new scalar variable-length ASCII attribute at `location`.
///
/// # Panics
///
/// Panics if `value` is not ASCII, contains a NUL byte, or the attribute cannot be created or
/// written.
pub fn write_ascii(location: &Location, attr_name: &str, value: &str) {
    location
        .new_attr::<VarLenAscii>()
        .shape(())
        .create(attr_name)
        .unwrap()
        .write_scalar(&VarLenAscii::from_ascii(value.as_bytes()).unwrap())
        .unwrap();
}

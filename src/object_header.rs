//! Object header parsing, object classification, and reference-count observation.

pub(crate) use hdf5_pure_format::__private::HeaderMessage;
pub(crate) use hdf5_pure_format::__private::ObjectHeader;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse;
pub(crate) use hdf5_pure_metadata::__private::object_header::parse_with_base;

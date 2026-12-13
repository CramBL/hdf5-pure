//! Object header parsing, object classification, and reference-count observation.

pub use hdf5_pure_format::__private::HeaderMessage;
pub use hdf5_pure_format::__private::MessageFilter;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::ObjectClass;
pub use hdf5_pure_format::__private::ObjectHeader;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse_from_source_filtered;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse_with_base;
pub(crate) use hdf5_pure_metadata::__private::object_header::{
    parse_from_source, parse_from_source_with_chunk_observer,
};
pub(crate) use hdf5_pure_metadata::__private::{CountObservation, HeaderCountAllocation};

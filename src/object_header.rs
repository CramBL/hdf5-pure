//! Object header parsing, object classification, and reference-count observation.

pub use hdf5_pure_format::__private::HeaderMessage;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::MessageFilter;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::ObjectClass;
pub use hdf5_pure_format::__private::ObjectHeader;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::object_header::parse_from_source_filtered;
pub(crate) use hdf5_pure_metadata::__private::object_header::parse_with_base;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::object_header::{
    parse_from_source, parse_from_source_with_chunk_observer,
};
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_metadata::__private::{CountObservation, HeaderCountAllocation};

//! Attribute names and message preparation.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::attribute_request::AttributeName;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::attribute_request::PreparedAttributes;

//! Simplified datatype summaries and attribute value conversion.

mod attr_decode;
mod attr_encode;
mod dtype;
#[cfg(feature = "std")]
mod facade;
#[cfg(test)]
mod tests;

pub(crate) use hdf5_pure_data::__private::derived_string_width;

#[cfg(feature = "std")]
pub use crate::file_writer::AttrValue;

pub(crate) use self::attr_encode::checked_fixed_width;
pub(crate) use self::attr_encode::encode_attr_value;
#[cfg(feature = "provenance")]
pub(crate) use self::attr_encode::encode_fixed_string_scalar;
pub(crate) use self::attr_encode::encode_fixed_string_values;
#[cfg(feature = "std")]
pub use self::dtype::DType;
#[cfg(feature = "std")]
pub(crate) use self::dtype::classify_datatype;
#[cfg(feature = "std")]
pub(crate) use self::facade::attrs_to_map;

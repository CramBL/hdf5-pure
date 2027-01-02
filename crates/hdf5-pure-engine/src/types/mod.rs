//! Simplified datatype summaries and attribute map decoding.

mod dtype;
mod facade;
#[cfg(test)]
mod tests;

#[expect(deprecated, reason = "re-exports deprecated DType for compatibility")]
pub use self::dtype::DType;
pub(crate) use self::dtype::classify_datatype;
#[cfg(feature = "provenance")]
pub(crate) use self::facade::attr_to_value;
pub(crate) use self::facade::attrs_to_map;
pub(crate) use self::facade::decode_attr_to_value;

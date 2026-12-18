//! Simplified datatype summaries and attribute map decoding.

mod dtype;
mod facade;
#[cfg(test)]
mod tests;

#[expect(deprecated, reason = "re-exports deprecated DType for compatibility")]
pub use self::dtype::DType;
pub use self::dtype::classify_datatype;
pub use self::facade::attr_to_value;
pub use self::facade::attrs_to_map;

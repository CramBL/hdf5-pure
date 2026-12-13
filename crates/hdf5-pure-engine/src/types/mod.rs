//! Simplified datatype summaries and attribute map decoding.

mod dtype;
#[cfg(feature = "std")]
mod facade;
#[cfg(test)]
mod tests;

pub use self::dtype::DType;
pub use self::dtype::classify_datatype;
#[cfg(feature = "std")]
pub use self::facade::attrs_to_map;

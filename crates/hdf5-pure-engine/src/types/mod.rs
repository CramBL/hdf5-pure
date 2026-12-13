//! Simplified datatype summaries and attribute map decoding.

mod dtype;
mod facade;
#[cfg(test)]
mod tests;

pub use self::dtype::DType;
pub use self::dtype::classify_datatype;
pub use self::facade::attrs_to_map;

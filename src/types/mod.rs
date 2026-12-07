//! Simplified datatype summaries and attribute map decoding.

mod dtype;
#[cfg(feature = "std")]
mod facade;
#[cfg(test)]
mod tests;

#[cfg(feature = "std")]
pub use self::dtype::DType;
#[cfg(feature = "std")]
pub(crate) use self::dtype::classify_datatype;
#[cfg(feature = "std")]
pub(crate) use self::facade::attrs_to_map;

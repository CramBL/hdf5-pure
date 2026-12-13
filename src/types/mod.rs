//! Simplified datatype summaries and attribute map decoding.

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::attrs_to_map;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::classify_datatype;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::DType;

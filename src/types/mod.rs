//! Simplified datatype summaries and attribute map decoding.

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

pub(crate) use hdf5_pure_engine::__private::attrs_to_map;
pub(crate) use hdf5_pure_engine::__private::classify_datatype;
pub(crate) use hdf5_pure_engine::DType;

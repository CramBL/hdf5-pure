//! Simplified datatype summaries and attribute map decoding.

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

#[cfg(feature = "serde")]
pub(crate) use hdf5_pure_engine::DType;

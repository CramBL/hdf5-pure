//! Builders for creating HDF5 files and groups.

pub(crate) use hdf5_pure_engine::__private::FileBuilderExt;
pub use hdf5_pure_engine::FileBuilder;

#[cfg(test)]
mod tests;

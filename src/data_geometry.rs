//! Checked row-major strides, dense chunk grids, and chunked read geometry.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_data::__private::LogicalChunkSize;
#[cfg(doc)]
pub(crate) use hdf5_pure_data::__private::MAX_CHUNK_ALLOCATION_BYTES;
pub(crate) use hdf5_pure_data::__private::{ChunkedReadGeometry, DenseGridGeometry};

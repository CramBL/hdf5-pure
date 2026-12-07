//! Checked row-major strides, dense chunk grids, and chunked read geometry.

#[cfg(doc)]
pub(crate) use hdf5_pure_data::__private::MAX_CHUNK_ALLOCATION_BYTES;
pub(crate) use hdf5_pure_data::__private::{
    ChunkedExtentGeometry, ChunkedReadGeometry, DenseCoverage, DenseGridGeometry, LogicalChunkSize,
    row_major_strides_usize,
};

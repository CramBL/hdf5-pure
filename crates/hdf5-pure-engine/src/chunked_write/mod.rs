//! Chunked dataset writing: chunk splitting, compression, index building.

mod array;
mod options;
mod plan;
mod verbatim;
mod zfp;

pub(crate) use hdf5_pure_data::__private::StorageAllocation;

pub(crate) use self::array::ArrayMeasure;
pub(crate) use self::options::PartialEdgeFilteringExt;
pub use self::options::{ChunkOptions, FilterKind, FilterSpec, PartialEdgeFiltering};
#[cfg(test)]
use self::plan::DEFAULT_WIDTHS;
#[cfg(test)]
use self::plan::MAX_UNUSED_INDEX_BYTES;
pub(crate) use self::plan::{
    ChunkArrayGeometry, ChunkArrayKind, ChunkIndexKind, ChunkedHeader, ChunkedLayout,
    ChunkedMeasure, CompressedChunkSet, EmptyChunkIndex, PlannedChunkIndex, chunk_index_len,
    chunked_data_len, measure_chunked_at, measure_chunked_header, plan_chunked_at,
    plan_index_slots,
};
#[cfg(test)]
pub(crate) use self::plan::{
    ChunkedDataResult, assemble_chunked_at, build_chunked_data_at_ext, compress_chunks,
    emit_chunked_data, split_into_chunks,
};
pub(crate) use self::plan::{placeholder_chunked_layout, planned_chunk_index};
pub use self::verbatim::{ChunkMeta, ChunkProvider};
pub(crate) use self::verbatim::{
    VerbatimChunks, VerbatimLayout, VerbatimPayload, emit_chunked_data_verbatim,
    plan_chunked_data_verbatim,
};

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;
#[cfg(test)]
mod tests;

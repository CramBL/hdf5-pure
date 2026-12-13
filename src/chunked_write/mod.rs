//! Chunked dataset writing: chunk splitting, compression, index building.

mod array;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;
mod options;
mod plan;
#[cfg(test)]
mod tests;
mod verbatim;
mod zfp;

#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_data::__private::ChunkTraversal;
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
pub use self::plan::{ChunkedDataResult, build_chunked_data_at_ext};
#[cfg(test)]
pub(crate) use self::plan::{assemble_chunked_at, emit_chunked_data};
#[cfg(any(test, doc))]
pub(crate) use self::plan::{compress_chunks, split_into_chunks};
pub(crate) use self::verbatim::{
    ChunkMeta, ChunkProvider, VerbatimChunks, VerbatimLayout, VerbatimPayload,
    emit_chunked_data_verbatim, plan_chunked_data_verbatim,
};

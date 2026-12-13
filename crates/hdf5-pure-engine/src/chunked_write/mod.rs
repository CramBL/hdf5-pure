//! Chunked dataset writing: chunk splitting, compression, index building.

mod array;
mod options;
mod plan;
mod verbatim;
mod zfp;

pub use hdf5_pure_data::__private::StorageAllocation;

pub use self::array::ArrayMeasure;
pub use self::options::{
    ChunkOptions, FilterKind, FilterSpec, PartialEdgeFiltering, PartialEdgeFilteringExt,
};
#[cfg(test)]
use self::plan::DEFAULT_WIDTHS;
#[cfg(test)]
use self::plan::MAX_UNUSED_INDEX_BYTES;
#[cfg(test)]
pub(crate) use self::plan::build_chunked_data_at_ext;
pub use self::plan::{
    ChunkArrayGeometry, ChunkArrayKind, ChunkIndexKind, ChunkedDataResult, ChunkedHeader,
    ChunkedLayout, ChunkedMeasure, ChunkedPlan, CompressedChunkSet, EmptyChunkIndex,
    PlannedChunkIndex, assemble_chunked_at, chunk_index_len, chunked_data_len, compress_chunks,
    emit_chunked_data, measure_chunked_at, measure_chunked_header, plan_chunked_at,
    plan_index_slots, split_into_chunks,
};
pub use self::verbatim::{
    ChunkMeta, ChunkProvider, VerbatimChunks, VerbatimLayout, VerbatimPayload, VerbatimPlan,
    emit_chunked_data_verbatim, plan_chunked_data_verbatim,
};

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;
#[cfg(test)]
mod tests;

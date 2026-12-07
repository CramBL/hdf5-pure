//! The chunks a dataset creation, an append, or a chunked overwrite writes, encoded for the extent
//! the write publishes and, in an in-place append, for the extent before it.

#[cfg(all(
    test,
    feature = "std",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use hdf5_pure_data::__private::ChunkEncoding;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_data::__private::{
    AppendExtentVisibility, AppendTailRequest, PreparedAppendChunks, PreparedSingleAppendChunk,
};
pub(crate) use hdf5_pure_data::__private::{
    PreparedChunk, PreparedChunkPayload, PreparedChunkPayloadParts,
};

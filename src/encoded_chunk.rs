//! The chunks a dataset creation, an append, or a chunked overwrite writes.

#[cfg(all(
    test,
    feature = "std",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use hdf5_pure_data::__private::ChunkEncoding;
pub(crate) use hdf5_pure_data::__private::EncodedChunk;

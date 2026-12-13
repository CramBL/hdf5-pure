//! Public introspection of a dataset's on-disk storage layout and filter pipeline.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::ChunkExt;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::ChunkIndexExt;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::FilterExt;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::Chunk;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::ChunkIndex;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::Filter;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::FilterId;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::Layout;

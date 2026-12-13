//! Errors from HDF5 file operations and their format and filter dependencies.

pub(crate) use hdf5_pure_engine::__private::FormatError;
pub(crate) use hdf5_pure_engine::__private::OBJECT_HEADER_MESSAGE_MAX;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_engine::__private::ResolveError;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::Error;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::HeapCompactionState;

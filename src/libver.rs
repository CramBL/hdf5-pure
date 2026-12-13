//! Library-version boundaries for output format selection.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::LibVerExt;
pub(crate) use hdf5_pure_engine::__private::WritableTarget;
pub(crate) use hdf5_pure_engine::LibVer;

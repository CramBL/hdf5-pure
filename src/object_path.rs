//! The path of an object in a file, parsed into the sequence of link names to walk.

pub(crate) use hdf5_pure_engine::__private::LinkName;
pub(crate) use hdf5_pure_engine::__private::LinkNameBuf;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::ObjectPath;
pub(crate) use hdf5_pure_engine::__private::ObjectPathBuf;
pub(crate) use hdf5_pure_engine::__private::ObjectTarget;

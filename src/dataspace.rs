#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::MaxExtent;
pub use hdf5_pure_format::__private::Dataspace;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::DataspaceType;

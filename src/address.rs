//! Address interpretation for an opened HDF5 image.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_core::__private::BaseAddressExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_core::__private::StoredAddressExt;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::BaseAddress;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::DecodedStoredAddress;
pub use hdf5_pure_core::StoredAddress;
pub(crate) use hdf5_pure_metadata::__private::AddressMap;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::ImageBounds;
pub(crate) use hdf5_pure_metadata::__private::ImageFormat;

//! Address interpretation for an opened HDF5 image.

pub(crate) use hdf5_pure_core::BaseAddress;
pub(crate) use hdf5_pure_core::DecodedRelativeAddress;
pub(crate) use hdf5_pure_core::RelativeAddress;
pub(crate) use hdf5_pure_metadata::__private::AddressMap;
#[test_util_hdf5::hdf5_1_10_tests]
pub(crate) use hdf5_pure_metadata::__private::ImageBounds;
pub(crate) use hdf5_pure_metadata::__private::ImageFormat;

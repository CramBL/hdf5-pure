//! Dataset requests, backend preparation, and deferred element references.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::DatasetMetadata;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::InPlaceDataset;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedBytes;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedDataset;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedElements;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedFill;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::StagedFill;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::dataset_request::ValueOverwrite;

//! Dataset requests, backend preparation, and deferred element references.

pub(crate) use hdf5_pure_engine::__private::dataset_request::DatasetMetadata;
pub(crate) use hdf5_pure_engine::__private::dataset_request::InPlaceDataset;
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedBytes;
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedDataset;
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedElements;
pub(crate) use hdf5_pure_engine::__private::dataset_request::PreparedFill;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::dataset_request::StagedFill;
pub(crate) use hdf5_pure_engine::__private::dataset_request::ValueOverwrite;

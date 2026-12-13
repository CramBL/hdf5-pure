//! Builder types for HDF5 datatypes, attributes, datasets, and groups.

pub(crate) use hdf5_pure_engine::__private::type_builders::DatasetBuilderExt;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::FinishedGroupExt;
pub(crate) use hdf5_pure_engine::__private::type_builders::GroupBuilderExt;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::ObjectRefPatch;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::ObjectRefTarget;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::make_object_reference_type;
pub use hdf5_pure_engine::{DatasetBuilder, make_i32_type, make_u8_type};

#[cfg(test)]
mod tests;

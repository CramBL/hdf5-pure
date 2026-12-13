//! HDF5 file creation with compact or dense group links and attributes.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::attribute_request::prepare_attribute_widths;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::attribute_request::require_reference_width;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::attribute_request::validate_collections;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::DenseAttrCreationOrder;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::FileWriter;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::HeaderOptions;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::LENGTH_SIZE;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::OFFSET_SIZE;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::OFFSET_WIDTH;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::WIDTHS;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_chunked_dataset_oh;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_committed_datatype_oh;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_dataset_oh;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_group_oh;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::compact_link_info;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::finalize_dense_attrs;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::make_link;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::needs_dense_attrs;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::needs_dense_attrs_with_widths;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::file_writer::source;

#[cfg(test)]
mod tests;

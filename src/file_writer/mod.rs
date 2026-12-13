//! HDF5 file creation with compact or dense group links and attributes.

#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::FileWriter;
pub(crate) use hdf5_pure_engine::__private::file_writer::HeaderOptions;
pub(crate) use hdf5_pure_engine::__private::file_writer::OFFSET_WIDTH;
pub(crate) use hdf5_pure_engine::__private::file_writer::WIDTHS;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_committed_datatype_oh;
pub(crate) use hdf5_pure_engine::__private::file_writer::build_dataset_oh;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::build_group_oh;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::file_writer::make_link;
pub(crate) use hdf5_pure_engine::__private::file_writer::source;

#[cfg(test)]
mod tests;

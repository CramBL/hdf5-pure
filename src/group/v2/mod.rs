//! Group child lookup, hard link listings, and path resolution through hard and soft links.

pub(crate) use hdf5_pure_metadata::__private::group::v2::GroupEntryProjection;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_dense_entries_from_source;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_group_entries_from_bytes;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_path_any;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_path_any_from_bytes;

#[cfg(test)]
mod test_util;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

#[cfg(test)]
mod tests;

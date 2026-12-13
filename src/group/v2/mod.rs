//! Group child lookup, hard link listings, and path resolution through hard and soft links.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::ChildLookup;
pub(crate) use hdf5_pure_metadata::__private::group::v2::GroupEntryProjection;
pub(crate) use hdf5_pure_metadata::__private::group::v2::collect_dense_group_index_storage_extents;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::find_child_target;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::find_child_target_from_bytes;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_dense_entries_from_source;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_group_entries;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_group_entries_from_bytes;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_link_path;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_path_any;
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_path_any_from_bytes;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_read_path_any;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::group::v2::resolve_read_path_any_from_bytes;
pub(crate) use hdf5_pure_metadata::__private::group::v2::storage;

#[cfg(test)]
mod test_util;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

#[cfg(test)]
mod tests;

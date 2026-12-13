//! Link lookup and hard-link listings for version 1 symbol-table groups.

#[test_util_hdf5::hdf5_1_10_tests]
pub(crate) use hdf5_pure_metadata::__private::group::v1::GroupEntry;
pub(crate) use hdf5_pure_metadata::__private::group::v1::group_leaf_node_k;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::group::v1::resolve_v1_group_entries_from_bytes;
pub(crate) use hdf5_pure_metadata::__private::group::v1::resolve_v1_group_links;
#[test_util_hdf5::hdf5_1_10_tests]
pub(crate) use hdf5_pure_metadata::__private::group::v1::resolve_v1_group_links_from_bytes;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

#[cfg(test)]
mod tests;

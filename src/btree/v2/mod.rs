//! Traverses version 2 B-trees to read their records or enumerate their allocated storage.

#[cfg(test)]
pub(crate) use hdf5_pure_format::__private::BTreeV2Header;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_metadata::__private::btree_v2::BTreeV2Source;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::btree_v2::collect_btree_v2_records;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_metadata::__private::btree_v2::collect_btree_v2_records_from_source;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_metadata::__private::btree_v2::collect_btree_v2_storage_extents;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_metadata::__private::btree_v2::search_btree_v2;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

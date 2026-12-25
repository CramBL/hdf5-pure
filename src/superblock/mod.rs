//! The superblock search and read over a byte slice or a `ReadAt`.

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;

pub(crate) use hdf5_pure_core::Superblock;
pub(crate) use hdf5_pure_metadata::__private::superblock::find_signature;
#[test_util_hdf5::hdf5_1_10_tests]
pub(crate) use hdf5_pure_metadata::__private::superblock::read_with_range;
pub(crate) use hdf5_pure_metadata::__private::superblock::{LocatedSuperblock, read};

#[cfg(all(test, feature = "std"))]
mod tests;

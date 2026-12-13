//! The superblock search and read over a byte slice or a `ReadAt`.

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(all(test, feature = "std"))]
mod native_crosschecks;

pub use hdf5_pure_core::Superblock;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::superblock::find_signature;
pub(crate) use hdf5_pure_metadata::__private::superblock::{
    LocatedSuperblock, read, read_with_range,
};

#[cfg(all(test, feature = "std"))]
mod tests;

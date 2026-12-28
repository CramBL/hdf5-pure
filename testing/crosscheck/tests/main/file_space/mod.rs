#![cfg(feature = "__libhdf5-1.10")]
//! Cross-validation of the file-space strategy (`H5Pset_file_space_strategy`)
//! against the reference HDF5 C library: a strategy hdf5-pure writes is read back
//! by the C library, and a strategy the C library writes is read back by
//! hdf5-pure, including a persisted (`persist=true`) file whose File Space Info
//! message stores free-space-manager addresses.

mod managers;
mod native_root;
mod paged;
mod paged_mutations;
mod persisted;
mod strategies;
mod support;
mod thresholds;
mod version_0;

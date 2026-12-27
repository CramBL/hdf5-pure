//! Global heap fixtures created through the reference HDF5 C library.

pub mod attributes;
mod fixtures;

pub use self::fixtures::{STRING_COUNT, create_libhdf5_file, strings};

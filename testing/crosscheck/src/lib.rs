//! Protocols shared by native fixture binaries and the crosscheck integration tests.

extern crate alloc;

#[cfg(feature = "__libhdf5-1.10")]
pub mod dense_attributes;
#[cfg(feature = "__libhdf5-1.10")]
pub mod swmr_reader;

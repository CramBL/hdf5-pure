//! HDF5 file reading, writing, editing, and repacking engine.
//!
//! Builds with `no_std` and `alloc` and performs no filesystem I/O under its default features.
//! Optional `std` and `fs` features enable standard-library support and filesystem operations
//! through `hdf5-pure-fs`.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(not(any(test, feature = "std")), no_std)]

extern crate alloc;

#[doc(hidden)]
pub mod __private;

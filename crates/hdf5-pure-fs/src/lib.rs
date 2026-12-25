//! HDF5 filesystem storage: OS file backends, whole-file output, file identity, and advisory file
//! locking.
//!
//! Requires `std` and performs operating-system file I/O.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

mod error;
mod file_backend;
mod file_identity;
mod file_input;
mod file_output;
mod lock;
mod regular_file;
#[cfg(windows)]
mod windows_file;
#[cfg(any(windows, test))]
mod windows_file_id;

#[doc(hidden)]
pub mod __private;

#[cfg(test)]
mod observations;
#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests;

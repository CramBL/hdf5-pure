//! Portable HDF5 storage I/O: sources, caching, byte writers, emission, chunk-span reading,
//! mutable byte images, write buffering, and zero emission.
//!
//! Builds with `no_std` and `alloc` by default, with an optional `std` feature, and performs no
//! filesystem I/O.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

#![cfg_attr(not(any(test, feature = "std")), no_std)]

extern crate alloc;

mod byte_writer;
mod chunk_span;
mod emission;
mod image;
mod metadata_cache;
mod source;
#[cfg(all(
    test,
    feature = "std",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod test_util;

#[doc(hidden)]
pub mod __private;

//! HDF5 stored-value processing, selection, chunk planning, and output assembly.
//!
//! Builds with `no_std` and `alloc` and performs no file I/O.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

mod attr;
mod chunk_gathering;
mod chunk_window;
mod compound;
mod data_geometry;
mod decode;
mod element;
mod encoded_chunk;
mod fill_value;
mod filters;
mod fixed_string;
mod numeric;
mod parsed_chunk_index;
mod primitive;
mod primitive_bytes;
mod read_execution;
mod read_region;
mod read_spec;
mod scaleoffset;
mod vl_data;

#[doc(hidden)]
pub mod __private;

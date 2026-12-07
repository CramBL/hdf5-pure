//! Serde serializer for MATLAB v7.3 (`.mat`) files.
//!
//! Each top-level field of a serialized struct or string-keyed map becomes a
//! MATLAB variable in the produced `.mat` file, which begins with the 512-byte
//! MAT v7.3 userblock header.
//!
//! Use [`to_bytes`], [`to_writer`], [`to_path`], or [`to_file`] with default
//! [`Options`](crate::Options), or [`to_bytes_with_options`],
//! [`to_writer_with_options`], [`to_path_with_options`], and
//! [`to_file_with_options`] to configure writer options.

mod emit;
mod emit_with_builder;
mod root;
mod value;
mod value_ser;

pub use root::{
    to_bytes, to_bytes_with_options, to_file, to_file_with_options, to_path, to_path_with_options,
    to_writer, to_writer_with_options,
};

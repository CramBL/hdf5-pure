//! `serde` serializer that writes Rust values to MATLAB v7.3 (`.mat`) files.
//!
//! Top-level structs and string-keyed maps serialize to MATLAB root variables through
//! [`to_bytes`], [`to_bytes_with_options`], and (when `std` or `fs` is enabled) the writer and
//! file functions.

mod emit;
mod emit_with_builder;
mod root;
pub(crate) mod value;
pub(crate) mod value_ser;

pub use self::root::to_bytes;
pub use self::root::to_bytes_with_options;
#[cfg(feature = "fs")]
pub use self::root::to_file;
#[cfg(feature = "fs")]
pub use self::root::to_file_with_options;
#[cfg(feature = "std")]
pub use self::root::to_writer;
#[cfg(feature = "std")]
pub use self::root::to_writer_with_options;

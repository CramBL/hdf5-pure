//! MATLAB v7.3 (`.mat`) file conventions, builders, typed views, and `serde` serialization and
//! deserialization on top of HDF5.
//!
//! Builds with `no_std` and `alloc` and performs no filesystem I/O under its default features.
//! Optional features forward to `hdf5-pure-engine` and enable additional APIs:
//!
//! - `std` adds `std::io::Error` support to [`MatError`] and enables `MatBuilder::finish_to`
//!   (and, with `serde`, `to_writer` and `to_writer_with_options`)
//! - `fs` enables `std` and adds `MatBuilder::write` (and, with `serde`, `to_file`,
//!   `to_file_with_options`, and `from_file`)
//! - `serde` adds `serde` implementations for [`Options`] and [`MatError`], the MAT v7.3
//!   serializer and deserializer, and typed views for matrices, complex values, MCOS opaque
//!   classes, and tables
//! - `num-complex` enables `serde` and implements `ComplexElement` for `num_complex::Complex`
//! - `deflate` and `fast-deflate` enable Deflate dataset compression
//!
//! The crate exports MAT v7.3 builders, streaming producers, convention types, and `serde`-gated
//! serialization and deserialization APIs:
//!
//! - [`MatBuilder`], [`StructWriter`], and [`CellWriter`] for writing MAT v7.3 files, structs, and
//!   cell arrays
//! - [`DataProducer`], [`Block`], [`Blocking`], and [`BlockElement`] for streaming contiguous
//!   datasets one block at a time
//! - [`MatClass`] for `MATLAB_class` attribute values
//! - [`Options`] and its policy enums for MAT v7.3 writer configuration
//! - [`userblock`] for writing and verifying 512-byte MAT v7.3 userblock headers
//! - [`MatError`] for MAT v7.3 format, configuration, and I/O errors
//! - `to_bytes`, `to_bytes_with_options`, `to_writer`, `to_writer_with_options`, `to_file`, and
//!   `to_file_with_options` for serializing Rust structs and string-keyed maps (behind `serde`,
//!   with `std` and `fs` for writer and file outputs)
//! - `from_bytes` and `from_file` for deserializing MAT v7.3 files into Rust types (behind
//!   `serde`, with `fs` for file input)
//! - `Matrix`, `MatElement`, `ComplexElement`, the `Complex*` scalar types, and `complex` array
//!   helpers for matrices and complex arrays (behind `serde`)
//! - `MatDatetime`, `MatDuration`, `MatCategorical`, `MatEnum`, `MatColumn`, `MatTable`, and
//!   `MatTimetable` for deserializing decoded MATLAB MCOS objects and tables (behind `serde`)

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(not(any(test, feature = "std")), no_std)]
#![deny(
    clippy::std_instead_of_core,
    clippy::std_instead_of_alloc,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
#![warn(
    unreachable_pub,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::checked_conversions,
    clippy::collapsible_if,
    clippy::derive_partial_eq_without_eq,
    clippy::doc_markdown,
    clippy::explicit_iter_loop,
    clippy::get_unwrap,
    clippy::items_after_statements,
    clippy::iter_over_hash_type,
    clippy::let_underscore_must_use,
    clippy::manual_is_multiple_of,
    clippy::manual_let_else,
    clippy::match_same_arms,
    clippy::missing_fields_in_debug,
    clippy::redundant_closure_for_method_calls,
    clippy::same_item_push,
    clippy::str_to_string,
    clippy::string_slice,
    clippy::uninlined_format_args
)]
#![cfg_attr(
    not(test),
    warn(
        clippy::cast_possible_truncation,
        clippy::unwrap_in_result,
        clippy::wildcard_enum_match_arm
    )
)]

extern crate alloc;

mod builder;
mod class;
#[cfg(feature = "serde")]
pub mod complex;
#[cfg(feature = "serde")]
mod de;
mod dims;
mod error;
mod identifier;
#[cfg(feature = "serde")]
mod matrix;
#[cfg(feature = "serde")]
mod opaque;
mod options;
mod producer;
#[cfg(feature = "serde")]
mod ser;
mod string_object;
#[cfg(feature = "serde")]
mod table;
#[cfg(feature = "serde")]
mod transpose;
pub mod userblock;
mod utf16;
#[cfg(feature = "serde")]
mod value;

pub use builder::CellWriter;
pub use builder::MatBuilder;
pub use builder::StructWriter;
pub use class::MatClass;
#[cfg(feature = "serde")]
pub use complex::numbers::Complex32;
#[cfg(feature = "serde")]
pub use complex::numbers::Complex64;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexElement;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexI8;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexI16;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexI32;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexI64;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexU8;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexU16;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexU32;
#[cfg(feature = "serde")]
pub use complex::numbers::ComplexU64;
#[cfg(feature = "serde")]
pub use de::from_bytes;
#[cfg(all(feature = "fs", feature = "serde"))]
pub use de::from_file;
pub use error::MatError;
#[cfg(feature = "serde")]
pub use matrix::MatElement;
#[cfg(feature = "serde")]
pub use matrix::Matrix;
#[cfg(feature = "serde")]
pub use opaque::MatCategorical;
#[cfg(feature = "serde")]
pub use opaque::MatDatetime;
#[cfg(feature = "serde")]
pub use opaque::MatDuration;
#[cfg(feature = "serde")]
pub use opaque::MatEnum;
pub use options::Compression;
pub use options::EmptyMarkerEncoding;
pub use options::EmptySequencePolicy;
pub use options::InvalidNamePolicy;
pub use options::NullPolicy;
pub use options::OneDimensionalMode;
pub use options::Options;
pub use options::StringClass;
pub use options::UnitVariantEncoding;
pub use producer::Block;
pub use producer::BlockElement;
pub use producer::Blocking;
pub use producer::DataProducer;
#[cfg(feature = "serde")]
pub use ser::to_bytes;
#[cfg(feature = "serde")]
pub use ser::to_bytes_with_options;
#[cfg(all(feature = "fs", feature = "serde"))]
pub use ser::to_file;
#[cfg(all(feature = "fs", feature = "serde"))]
pub use ser::to_file_with_options;
#[cfg(all(feature = "std", feature = "serde"))]
pub use ser::to_writer;
#[cfg(all(feature = "std", feature = "serde"))]
pub use ser::to_writer_with_options;
#[cfg(feature = "serde")]
pub use table::MatColumn;
#[cfg(feature = "serde")]
pub use table::MatTable;
#[cfg(feature = "serde")]
pub use table::MatTimetable;

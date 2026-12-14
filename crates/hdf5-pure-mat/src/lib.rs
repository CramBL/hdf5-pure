//! MATLAB v7.3 (`.mat`) file conventions and builders on top of HDF5.
//!
//! Builds with `no_std` and `alloc` and performs no filesystem I/O under its default features.
//! Optional features forward to `hdf5-pure-engine` and enable additional APIs:
//!
//! - `std` adds `std::io::Error` support to [`MatError`] and enables `MatBuilder::finish_to`
//! - `fs` enables `std` and adds `MatBuilder::write`
//! - `serde` adds `serde` implementations for [`Options`] and [`MatError`]
//! - `deflate` and `fast-deflate` enable Deflate dataset compression
//!
//! The crate exports MAT v7.3 builders, streaming producers, and convention types:
//!
//! - [`MatBuilder`], [`StructWriter`], and [`CellWriter`] for writing MAT v7.3 files, structs, and
//!   cell arrays
//! - [`DataProducer`], [`Block`], [`Blocking`], and [`BlockElement`] for streaming contiguous
//!   datasets one block at a time
//! - [`MatClass`] for `MATLAB_class` attribute values
//! - [`Options`] and its policy enums for MAT v7.3 writer configuration
//! - [`userblock`] for writing and verifying 512-byte MAT v7.3 userblock headers
//! - [`MatError`] for MAT v7.3 format, configuration, and I/O errors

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
mod dims;
mod error;
mod identifier;
mod options;
mod producer;
mod string_object;
pub mod userblock;
mod utf16;

pub use builder::CellWriter;
pub use builder::MatBuilder;
pub use builder::StructWriter;
pub use class::MatClass;
pub use error::MatError;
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

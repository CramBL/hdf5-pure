//! MATLAB v7.3 (`.mat`) file conventions on top of HDF5.
//!
//! Builds with `no_std` and `alloc` and performs no filesystem I/O under its default features.
//! The optional `std` feature adds `std::io::Error` support to [`MatError`], the optional `serde`
//! feature adds `serde` implementations for [`Options`] and [`MatError`], and optional features
//! forward to `hdf5-pure-engine`.
//!
//! The crate exports MAT v7.3 convention types and helpers:
//!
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

mod class;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "crate-internal convention helpers are only called from unit tests"
    )
)]
mod dims;
mod error;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "crate-internal convention helpers are only called from unit tests"
    )
)]
mod identifier;
mod options;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "crate-internal convention helpers are only called from unit tests"
    )
)]
mod string_object;
pub mod userblock;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "crate-internal convention helpers are only called from unit tests"
    )
)]
mod utf16;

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

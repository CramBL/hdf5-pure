//! HDF5 filesystem storage: OS file backends, whole-file output, file identity, and advisory file
//! locking.
//!
//! Requires `std` and performs operating-system file I/O.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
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
    clippy::missing_errors_doc,
    clippy::missing_fields_in_debug,
    clippy::missing_panics_doc,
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

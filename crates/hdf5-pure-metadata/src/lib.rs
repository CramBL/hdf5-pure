//! HDF5 metadata interpretation, traversal, resolution, and planning.
//!
//! Builds with `no_std` and `alloc` and performs no file I/O.
//!
//! The project supports `hdf5-pure` as its public API entry point. Workspace crates use the hidden
//! [`__private`] module, whose contents may change in any release.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(not(test), no_std)]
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

extern crate alloc;

mod address;
#[cfg(test)]
mod array_test;
mod attribute;
mod attribute_policy;
mod btree_v1;
mod btree_v2;
mod chunk_grid;
mod chunk_index;
mod chunk_window;
mod dense_storage;
mod extensible_array;
mod extension;
mod filter_steps;
#[cfg(test)]
mod filter_test_data;
mod fixed_array;
mod fractal_heap;
mod fractal_heap_storage;
mod free_sections;
mod free_space_manager;
mod global_heap;
mod group;
mod object_graph;
mod object_header;
mod object_path;
#[cfg(test)]
mod placed_source;
mod shared_message;
mod sohm;
mod superblock;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod test_util;
mod view;

#[doc(hidden)]
pub mod __private;

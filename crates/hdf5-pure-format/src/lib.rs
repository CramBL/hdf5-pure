//! HDF5 on-disk structures and their byte encodings.
//!
//! Besides a hidden module, the crate root holds only re-exports of `hdf5-pure-core` items, such
//! as [`Datatype`], [`Superblock`], and [`FormatError`]. The crate exports its parsers and its
//! writers to the workspace crates alone, through that module, which may change in any release.
//! File navigation, storage access, and filter execution belong to `hdf5-pure` and
//! `hdf5-pure-filter`.
//!
//! The project supports `hdf5-pure` as its API entry point. A type that `hdf5-pure` re-exports
//! follows the compatibility policy of `hdf5-pure`.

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

#[doc(hidden)]
pub mod __private;

mod access_mode;
mod address;
mod attribute_info;
mod attribute_message;
mod btree;
mod btree_k_values;
mod bytes;
mod checksum;
mod chunk_record;
mod chunked_geometry;
mod codec;
mod convert;
mod data_layout;
mod dataspace;
mod datatype;
mod dense_attribute_write;
mod error;
mod extensible_array;
mod file_space_info;
mod fill_value;
mod filter_pipeline;
mod fixed_array;
#[cfg(test)]
mod fixture;
mod fractal_heap;
mod free_space_manager;
mod global_heap;
mod group_info;
mod link;
mod local_heap;
mod message_flags;
mod message_type;
mod object_header;
mod shared_message;
mod signature;
mod sohm;
mod superblock;
mod symbol_table;
mod variable_length_descriptor;
mod variable_length_write;
mod width;

pub use hdf5_pure_core::BaseAddress;
pub use hdf5_pure_core::FileSpaceInfo;
pub use hdf5_pure_core::FileSpaceStrategy;
pub use hdf5_pure_core::Superblock;

pub use hdf5_pure_core::AttributeInfoField;
pub use hdf5_pure_core::FormatError;
pub use hdf5_pure_core::MessageType;

pub use hdf5_pure_core::ArrayType;
pub use hdf5_pure_core::BitFieldType;
pub use hdf5_pure_core::CharacterSet;
pub use hdf5_pure_core::ComplexType;
pub use hdf5_pure_core::CompoundMember;
pub use hdf5_pure_core::CompoundType;
pub use hdf5_pure_core::Dataspace;
pub use hdf5_pure_core::DataspaceType;
pub use hdf5_pure_core::Datatype;
pub use hdf5_pure_core::DatatypeByteOrder;
pub use hdf5_pure_core::DatatypeMemberName;
pub use hdf5_pure_core::EnumMember;
pub use hdf5_pure_core::EnumerationType;
pub use hdf5_pure_core::FillTime;
pub use hdf5_pure_core::FixedPointLayout;
pub use hdf5_pure_core::FixedPointType;
pub use hdf5_pure_core::FloatingPointField;
pub use hdf5_pure_core::FloatingPointLayout;
pub use hdf5_pure_core::FloatingPointType;
pub use hdf5_pure_core::LengthWidth;
pub use hdf5_pure_core::MaxExtent;
pub use hdf5_pure_core::OffsetWidth;
pub use hdf5_pure_core::OpaqueType;
pub use hdf5_pure_core::ReferenceKind;
pub use hdf5_pure_core::ReferenceType;
pub use hdf5_pure_core::StringPadding;
pub use hdf5_pure_core::StringType;
pub use hdf5_pure_core::TimeType;
pub use hdf5_pure_core::VariableLengthSequenceType;
pub use hdf5_pure_core::VariableLengthStringType;
pub use hdf5_pure_core::VariableLengthType;

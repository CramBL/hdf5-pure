//! The portable shared types of the stable `hdf5-pure` API.
//!
//! This crate owns the types whose identity the workspace crates share, and `hdf5-pure`
//! re-exports them. Its documented public API is compatibility-checked and follows the same
//! versioning as `hdf5-pure`. Most users depend on `hdf5-pure`, which is the recommended entry
//! point. The hidden `__private` module is not part of that API.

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
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::checked_conversions,
    clippy::collapsible_if,
    clippy::derive_partial_eq_without_eq,
    clippy::doc_markdown,
    clippy::explicit_iter_loop,
    clippy::get_unwrap,
    clippy::indexing_slicing,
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
    clippy::uninlined_format_args,
    clippy::unwrap_in_result,
    clippy::wildcard_enum_match_arm
)]
extern crate alloc;

mod address;
mod address_range;
mod attr_value;
mod compound;
mod dataspace;
mod datatype;
mod deflate_level;
mod display;
mod edit_storage_conflict;
mod error;
mod file_space_info;
mod fill_time;
mod filter_id;
mod filter_mask;
mod fixed_ascii;
mod hyperslab;
mod message_type;
mod metadata_bytes;
mod quantity;
mod read_at;
mod region;
mod scale_offset;
mod source;
mod superblock;
mod traversal_limit;
mod userblock_size;
mod vlen_string_read_options;
mod width;
mod zfp_rate;

#[doc(hidden)]
pub mod __private;

pub use address::Address;
pub use address::BaseAddress;
pub use address::DecodedRelativeAddress;
#[expect(
    deprecated,
    reason = "re-exports the deprecated DecodedStoredAddress alias for compatibility"
)]
pub use address::DecodedStoredAddress;
pub use address::EofAddress;
pub use address::PhysicalAddress;
pub use address::RelativeAddress;
#[expect(
    deprecated,
    reason = "re-exports the deprecated StoredAddress alias for compatibility"
)]
pub use address::StoredAddress;
pub use address_range::AddressRange;
pub use attr_value::AttrValue;
pub use compound::H5Compound;
pub use compound::H5CompoundField;
pub use dataspace::Dataspace;
pub use dataspace::DataspaceType;
pub use dataspace::MaxExtent;
pub use datatype::array::ArrayType;
pub use datatype::byte_order::DatatypeByteOrder;
pub use datatype::complex::ComplexType;
pub use datatype::compound::CompoundType;
pub use datatype::compound_builder::CompoundTypeBuilder;
pub use datatype::compound_builder::ExplicitCompoundTypeBuilder;
pub use datatype::compound_member::CompoundMember;
pub use datatype::definition::Datatype;
pub use datatype::enumeration::EnumMember;
pub use datatype::enumeration::EnumerationType;
pub use datatype::enumeration_builder::EnumTypeBuilder;
pub use datatype::layout::BitFieldType;
pub use datatype::layout::BitFieldTypeBuilder;
pub use datatype::layout::FixedPointLayout;
pub use datatype::layout::FixedPointType;
pub use datatype::layout::FixedPointTypeBuilder;
pub use datatype::layout::FloatingPointField;
pub use datatype::layout::FloatingPointLayout;
pub use datatype::layout::FloatingPointType;
pub use datatype::layout::FloatingPointTypeBuilder;
pub use datatype::layout::MantissaNormalization;
pub use datatype::layout::NumericDatatypeProperty;
pub use datatype::layout::TimeType;
pub use datatype::member_name::DatatypeMemberName;
pub use datatype::numeric_kind::NumericKind;
pub use datatype::opaque::OpaqueType;
pub use datatype::reference::ReferenceKind;
pub use datatype::reference::ReferenceType;
pub use datatype::string::CharacterSet;
pub use datatype::string::StringPadding;
pub use datatype::string::StringType;
pub use datatype::variable_length::VariableLengthSequenceType;
pub use datatype::variable_length::VariableLengthStringType;
pub use datatype::variable_length::VariableLengthType;
pub use deflate_level::DeflateLevel;
pub use edit_storage_conflict::EditStorageConflict;
pub use error::AttributeInfoField;
pub use error::FormatError;
pub use file_space_info::FileSpaceInfo;
pub use file_space_info::FileSpacePageSize;
pub use file_space_info::FileSpaceSettings;
pub use file_space_info::FileSpaceStrategy;
pub use file_space_info::ManagedFileSpaceSettings;
pub use fill_time::FillTime;
pub use filter_id::CustomFilterId;
pub use filter_id::FilterId;
pub use filter_mask::FilterMask;
pub use fixed_ascii::FixedAscii;
pub use hyperslab::Hyperslab;
pub use message_type::MessageType;
pub use metadata_bytes::MetadataBytes;
pub use scale_offset::ScaleOffset;
pub use source::MetadataCacheConfig;
pub use source::MetadataCacheStats;
pub use source::Source;
pub use superblock::Superblock;
pub use superblock::SuperblockStatusFlag;
pub use superblock::SuperblockStatusFlags;
pub use superblock::SuperblockVersion;
pub use traversal_limit::TraversalLimit;
pub use userblock_size::UserblockSize;
pub use vlen_string_read_options::VlenStringReadOptions;
pub use width::LengthWidth;
pub use width::OffsetWidth;
pub use zfp_rate::ZfpRate;

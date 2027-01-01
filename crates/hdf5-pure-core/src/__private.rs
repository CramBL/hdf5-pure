//! Re-exports of constructors and helpers for the workspace crates.
//!
//! This module serves the workspace crates only. It is outside the crate's compatibility
//! guarantee and may change in any release.

pub use crate::address::BaseAddressExt;
pub use crate::address::DecodedRelativeAddress;
pub use crate::address_range::AddressRangeExt;
pub use crate::address_range::NonEmptyRange;
pub use crate::attr_value::attr_var_len_strings;
pub use crate::attr_value::checked_fixed_width;
pub use crate::dataspace::{DataspaceExt, DataspaceTypeExt, max_extent_from_length};
pub use crate::datatype::compound::CheckedCompoundBuilder;
pub use crate::datatype::enumeration::{enumeration_base_offsets, enumeration_from_stored_parts};
pub use crate::datatype::opaque::opaque_from_decoded;
pub use crate::datatype::stored_size::{
    DatatypeOffsets, array_type_size, variable_length_descriptor_size,
};
pub use crate::display::DISPLAY_MAX_MEMBERS;
pub use crate::display::Dims;
pub use crate::display::EscapedName;
pub use crate::display::QuotedBytes;
pub use crate::display::write_elided;
pub use crate::error::OBJECT_HEADER_MESSAGE_MAX;
pub use crate::fallible_alloc::{
    collect_exact_size, copy_slice, extend_vec_from_slice, filled_vec, push_vec, push_vec_bounded,
    reserve_string, reserve_string_exact, reserve_vec, reserve_vec_exact, resize_vec,
    resize_vec_exact, string_with_capacity, string_with_exact_capacity, vec_from_array,
    vec_with_capacity, vec_with_exact_capacity, zeroed_bytes,
};
pub use crate::file_space_info::{
    FileSpaceInfoExt, FileSpaceInfoFields, FileSpaceInfoVersion1Fields, FileSpaceSettingsExt,
};
pub use crate::filter_mask::FILTER_COUNT_MAX;
pub use crate::filter_mask::PipelineFilterMask;
pub use crate::fixed_ascii::FixedAsciiWidth;
pub use crate::hyperslab::{
    HyperslabExt, MAX_HYPERSLAB_RANK, ResolvedAxis, ResolvedHyperslab, resolve_range_against_extent,
};
pub use crate::link::{
    external_link_from_bytes, is_valid_link_name, is_valid_symbolic_link_path, link_from_parts,
    link_name_from_bytes, soft_link_from_bytes,
};
pub use crate::metadata_bytes::MetadataBytes;
pub use crate::metadata_bytes::MetadataBytesExt;
pub use crate::metadata_bytes::MetadataFrame;
pub use crate::quantity::ByteLength;
pub use crate::quantity::ChunkSlot;
pub use crate::quantity::ElementCount;
pub use crate::quantity::ElementSize;
pub use crate::quantity::NonZeroByteLength;
pub use crate::quantity::NonZeroElementCount;
pub use crate::quantity::SlotCount;
pub use crate::read_at::ReadAt;
pub use crate::read_at::ResidentReadAt;
pub use crate::region::FileRange;
pub use crate::region::FileRegion;
pub use crate::region::PHYSICAL_SECTOR_SIZE;
pub use crate::source::MetadataCacheStatsFields;
pub use crate::superblock::{
    SuperblockExt, SuperblockFields, SuperblockStatus, SuperblockStatusFlagsExt,
    superblock_status_flags,
};

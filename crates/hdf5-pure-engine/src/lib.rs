//! HDF5 file reading, writing, editing, and repacking engine.
//!
//! Builds with `no_std` and `alloc` and performs no filesystem I/O under its default features.
//! Optional `std` and `fs` features enable standard-library support and filesystem operations
//! through `hdf5-pure-fs`.
//!
//! The crate root exports the public engine types that `hdf5-pure` re-exports. The project
//! supports `hdf5-pure` as its public API entry point, and types re-exported by `hdf5-pure`
//! follow its compatibility policy. Workspace crates use the hidden [`__private`] module, whose
//! contents may change in any release.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(not(any(test, feature = "std")), no_std)]

extern crate alloc;

mod appender;
mod attribute_policy;
mod attribute_request;
mod bytes;
mod chunk_cache;
mod chunk_index_inplace;
mod chunk_span;
mod chunked_read;
mod chunked_write;
mod data_read;
mod dataset_create_properties;
mod dataset_request;
mod edit;
mod element;
mod error;
mod file_allocation;
mod file_create_properties;
mod file_lock;
mod file_space_info;
mod file_writer;
mod filter_pipeline;
mod free_sections;
mod free_space_manager;
mod image;
mod layout_info;
mod libver;
mod link_phase_change;
#[cfg(feature = "ndarray")]
mod ndarray_support;
#[cfg(any(not(feature = "std"), test))]
mod nosync;
#[cfg(test)]
mod object_header;
mod object_path;
#[cfg(all(test, feature = "fs"))]
mod page_publication_failure;
#[cfg(test)]
mod placed_source;
#[cfg(feature = "provenance")]
mod provenance;
mod reader;
mod reference_patch;
#[cfg_attr(
    not(any(feature = "std", test)),
    expect(
        dead_code,
        reason = "staging helpers are reached by `repack_into`, `repack::fs`, and portable repack tests"
    )
)]
mod repack;
mod scaleoffset;
mod source;
mod swmr_source;
#[cfg(all(test, feature = "std"))]
mod test_data;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod test_util;
mod type_builders;
mod types;
mod writer;

#[doc(hidden)]
pub mod __private;

pub use appender::BufferedAppender;
pub use appender::OwnedBufferedAppender;
pub use chunk_cache::ChunkCacheConfig;
pub use chunk_cache::ChunkCacheStats;
pub use chunked_write::PartialEdgeFiltering;
pub use dataset_create_properties::DatasetCreateProperties;
pub use edit::AppendBuilder;
pub use edit::AppendOptions;
pub use edit::LossyTailReencoding;
pub use edit::PersistedFreeSpacePolicy;
pub use edit::SyncPolicy;
pub use element::H5Element;
pub use error::Error;
pub use error::HeapCompactionState;
pub use file_create_properties::FileCreateProperties;
pub use file_lock::FileLocking;
pub use file_lock::WriteMarkPolicy;
pub use free_sections::FreeSection;
pub use free_sections::FreeSections;
pub use free_sections::FreeSpaceManagerRole;
pub use free_sections::FreeSpaceManagerSections;
pub use free_sections::PersistedFreeSections;
pub use free_sections::ReusableSpaceStats;
pub use layout_info::Chunk;
pub use layout_info::ChunkFilterView;
pub use layout_info::ChunkIndex;
pub use layout_info::CustomFilterId;
pub use layout_info::Filter;
pub use layout_info::FilterDisposition;
pub use layout_info::FilterId;
pub use layout_info::FilterParameters;
pub use layout_info::Layout;
pub use layout_info::ScaleOffsetParameters;
pub use libver::LibVer;
pub use link_phase_change::CompactReversion;
pub use link_phase_change::LinkPhaseChange;
pub use link_phase_change::LinkPhaseChangeBuilder;
pub use link_phase_change::LinkThresholds;
pub use link_phase_change::LinkThresholdsBuilder;
#[cfg(feature = "provenance")]
pub use provenance::VerifyResult;
pub use reader::Dataset;
pub use reader::DatasetAccessProperties;
pub use reader::File;
pub use reader::FileAccessProperties;
pub use reader::Group;
pub use reader::Object;
pub use reader::StagedGroup;
#[cfg(feature = "fs")]
pub use reader::is_hdf5;
pub use reader::is_hdf5_bytes;
pub use repack::RepackOptions;
#[cfg(feature = "fs")]
pub use repack::repack;
#[cfg(feature = "std")]
pub use repack::repack_into;
#[cfg(feature = "fs")]
pub use repack::repack_to_path;
pub use scaleoffset::ScaleOffset;
#[cfg(feature = "std")]
pub use source::ReadSeekSource;
pub use type_builders::CompoundTypeBuilder;
pub use type_builders::DatasetBlock;
pub use type_builders::DatasetBuilder;
pub use type_builders::DatasetDataProducer;
pub use type_builders::EnumTypeBuilder;
pub use type_builders::ExplicitCompoundTypeBuilder;
pub use type_builders::FinishedGroup;
pub use type_builders::GroupBuilder;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_f32_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_f64_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_i8_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_i16_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_i32_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_i64_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_u8_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_u16_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_u32_type;
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use type_builders::make_u64_type;
#[expect(deprecated, reason = "re-exports deprecated DType for compatibility")]
pub use types::DType;
pub use writer::FileBuilder;

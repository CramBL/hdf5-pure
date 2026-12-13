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

mod attribute_policy;
mod error;
mod file_create_properties;
mod file_lock;
mod file_space_info;
mod free_sections;
mod libver;
mod link_phase_change;
mod object_path;
mod scaleoffset;
mod types;

#[doc(hidden)]
pub mod __private;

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
pub use libver::LibVer;
pub use link_phase_change::CompactReversion;
pub use link_phase_change::LinkPhaseChange;
pub use link_phase_change::LinkPhaseChangeBuilder;
pub use link_phase_change::LinkThresholds;
pub use link_phase_change::LinkThresholdsBuilder;
pub use scaleoffset::ScaleOffset;
pub use types::DType;

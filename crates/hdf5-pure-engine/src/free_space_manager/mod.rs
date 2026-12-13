//! Adapts persistent free-space managers between storage, semantic manager sets, and the wire
//! codec.

mod plan;

pub use hdf5_pure_metadata::__private::free_space_manager::PersistedSections;
pub use hdf5_pure_metadata::__private::free_space_manager::read_persisted_allocations;
pub use hdf5_pure_metadata::__private::free_space_manager::read_persisted_sections;

pub use self::plan::EncodedManager;
pub use self::plan::ManagerBlock;
pub use self::plan::ManagerPlan;
pub use self::plan::ManagerProjection;
pub use self::plan::ManagerSectionSizes;
pub use self::plan::manager_blocks_len;
pub use self::plan::manager_kind;
pub use crate::file_space_info::manager_wire;

#[cfg(test)]
mod tests;

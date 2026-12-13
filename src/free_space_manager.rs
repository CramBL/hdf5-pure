//! Adapts persistent free-space managers between storage, semantic manager sets, and the wire
//! codec.

pub(crate) use hdf5_pure_engine::__private::free_space_manager::EncodedManager;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::ManagerProjection;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::ManagerSectionSizes;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::PersistedSections;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_blocks_len;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_kind;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_wire;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::read_persisted_allocations;
pub(crate) use hdf5_pure_engine::__private::free_space_manager::read_persisted_sections;

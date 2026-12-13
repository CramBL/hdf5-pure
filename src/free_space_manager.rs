//! Adapts persistent free-space managers between storage, semantic manager sets, and the wire
//! codec.

pub(crate) use hdf5_pure_engine::__private::free_space_manager::EncodedManager;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::ManagerProjection;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::ManagerSectionSizes;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::PersistedSections;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_blocks_len;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_kind;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::manager_wire;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::read_persisted_allocations;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::free_space_manager::read_persisted_sections;

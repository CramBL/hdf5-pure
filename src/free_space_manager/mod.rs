//! Adapts persistent free-space managers between storage, semantic manager sets, and the wire
//! codec.

mod plan;
#[cfg(test)]
mod tests;

pub(crate) use self::plan::EncodedManager;
#[cfg(test)]
pub(crate) use self::plan::manager_blocks_len;
#[cfg(any(feature = "std", test))]
pub(crate) use self::plan::manager_kind;
#[cfg(any(feature = "std", test))]
pub(crate) use self::plan::{ManagerProjection, ManagerSectionSizes};
pub(crate) use crate::file_space_info::manager_wire;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::free_space_manager::PersistedSections;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::free_space_manager::read_persisted_allocations;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::free_space_manager::read_persisted_sections;

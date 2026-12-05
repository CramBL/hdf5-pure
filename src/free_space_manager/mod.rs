//! Adapts persistent free-space managers between storage, semantic manager sets, and the wire
//! codec.

mod plan;
mod read;
#[cfg(test)]
mod tests;

pub(crate) use self::plan::EncodedManager;
#[cfg(test)]
pub(crate) use self::plan::manager_blocks_len;
#[cfg(any(feature = "std", test))]
pub(crate) use self::plan::manager_kind;
pub(crate) use self::plan::manager_wire;
#[cfg(any(feature = "std", test))]
pub(crate) use self::plan::{ManagerProjection, ManagerSectionSizes};
#[cfg(any(feature = "std", test))]
pub(crate) use self::read::PersistedSections;
#[cfg(any(feature = "std", test))]
pub(crate) use self::read::read_persisted_allocations;
#[cfg(any(feature = "std", test))]
pub(crate) use self::read::read_persisted_sections;

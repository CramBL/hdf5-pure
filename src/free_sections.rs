//! Checked free sections and reports of persisted manager contents or session reuse.

pub(crate) use hdf5_pure_engine::__private::FreeSectionExt;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_engine::__private::FreeSectionsError;
pub(crate) use hdf5_pure_engine::__private::FreeSectionsExt;
pub(crate) use hdf5_pure_engine::__private::ManagerLocation;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::PersistedFreeSectionsExt;
pub(crate) use hdf5_pure_engine::__private::PersistedManagerSet;
pub(crate) use hdf5_pure_engine::__private::PersistedManagerSource;
pub(crate) use hdf5_pure_engine::__private::ReusableSpaceStatsExt;
pub(crate) use hdf5_pure_engine::FreeSection;
pub(crate) use hdf5_pure_engine::FreeSections;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_engine::FreeSpaceManagerRole;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::PersistedFreeSections;
pub(crate) use hdf5_pure_engine::ReusableSpaceStats;

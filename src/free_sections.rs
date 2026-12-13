//! Checked free sections and reports of persisted manager contents or session reuse.

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::FreeSectionExt;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_engine::__private::FreeSectionsError;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::FreeSectionsExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::ManagerLocation;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::PersistedFreeSectionsExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::PersistedManagerSet;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::PersistedManagerSource;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::ReusableSpaceStatsExt;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::FreeSection;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::FreeSections;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_engine::FreeSpaceManagerRole;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::PersistedFreeSections;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::ReusableSpaceStats;

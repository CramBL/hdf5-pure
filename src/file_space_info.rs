//! The File Space Info messages the writers write, with and without persisted free space.

pub(crate) use hdf5_pure_engine::__private::DEFAULT_THRESHOLD;
pub use hdf5_pure_engine::__private::FileSpaceInfo;
pub use hdf5_pure_engine::__private::FileSpacePageSize;
pub use hdf5_pure_engine::__private::FileSpaceStrategy;
pub(crate) use hdf5_pure_engine::__private::NUM_FILE_FSM_MANAGERS;
pub(crate) use hdf5_pure_engine::__private::manager_wire;
pub(crate) use hdf5_pure_engine::__private::non_persistent;
pub(crate) use hdf5_pure_engine::__private::persistent_empty;
pub(crate) use hdf5_pure_engine::__private::persistent_managers;
pub(crate) use hdf5_pure_engine::__private::persistent_placeholder;
pub(crate) use hdf5_pure_engine::__private::persistent_single_manager;

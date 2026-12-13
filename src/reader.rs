//! Reader handles re-exported from `hdf5-pure-engine` for facade internals.

#[cfg(feature = "serde")]
pub(crate) use hdf5_pure_engine::Group;
pub(crate) use hdf5_pure_engine::{Dataset, File, Object};

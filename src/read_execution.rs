//! Dataset read planning, chunk decoding, and output assembly without I/O.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_data::__private::{RegionReadPlan, plan_region_read};
pub(crate) use hdf5_pure_data::__private::{WholeReadPlan, plan_whole_read};

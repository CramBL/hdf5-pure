//! Checked unit-stride dataset selections and their byte geometry.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_data::__private::RegionRequest;
pub(crate) use hdf5_pure_data::__private::{ReadRegion, RegionAxis, RowRegion};

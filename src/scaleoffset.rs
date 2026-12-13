//! Scale-offset compression modes and filter parameter encoding.

pub(crate) use hdf5_pure_engine::__private::FillAvailability;
pub(crate) use hdf5_pure_engine::__private::ScaleOffsetExt;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::ScaleOffsetFill;
pub(crate) use hdf5_pure_engine::__private::build_cd_values;
pub(crate) use hdf5_pure_engine::__private::scale_offset_fill_with_value;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::scale_offset_mode;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::scale_offset_type_from_datatype;
pub(crate) use hdf5_pure_engine::ScaleOffset;

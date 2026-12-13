//! Scale-offset compression modes and filter parameter encoding.

#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::FillAvailability;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::ScaleOffsetFill;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::build_cd_values;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::scale_offset_mode;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::scale_offset_type_from_datatype;
pub(crate) use hdf5_pure_engine::ScaleOffset;

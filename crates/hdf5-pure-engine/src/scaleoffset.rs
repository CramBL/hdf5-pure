//! Scale-offset compression modes and filter parameter encoding.

use alloc::vec::Vec;

use hdf5_pure_core::{FormatError, ScaleOffset};
pub use hdf5_pure_data::__private::scale_offset_fill_with_value;
pub use hdf5_pure_data::__private::scale_offset_type_from_datatype;
pub use hdf5_pure_filter::__private::FillAvailability;
pub use hdf5_pure_filter::__private::ScaleOffsetFill;
pub use hdf5_pure_filter::__private::ScaleOffsetType;

/// Builds scale-offset filter parameters for one chunk of scalar elements.
///
/// `nelmts` is the number of elements in the chunk. Fill bytes use the dataset's byte order.
///
/// # Errors
///
/// Returns [`FormatError::FilterError`] if `mode` does not match `ty`, `size` is outside `1..=8`,
/// `mode` is [`ScaleOffset::Integer`] with a minimum bit width wider than `size * 8`, or the
/// supplied fill value has the wrong length.
pub fn build_cd_values(
    mode: ScaleOffset,
    ty: ScaleOffsetType,
    size: u32,
    nelmts: u32,
    fill: ScaleOffsetFill<'_>,
) -> Result<Vec<u32>, FormatError> {
    hdf5_pure_filter::__private::build_scale_offset_cd_values(mode, ty, size, nelmts, fill)
        .map_err(FormatError::from)
}

/// Reads a scale-offset mode and fill availability from filter parameters.
///
/// Returns [`None`] if `cd_values` is too short, specifies float E-scale or an unknown mode, or
/// has an invalid fill-availability value.
pub fn scale_offset_mode(cd_values: &[u32]) -> Option<(ScaleOffset, FillAvailability)> {
    hdf5_pure_filter::__private::scale_offset_mode(cd_values)
}

/// Returns whether stored scale-offset parameters encode integer data without loss.
///
/// Returns `true` for integer mode with an element size in `1..=8` bytes and a minimum bit
/// width of `0` (automatic) or `size * 8` (pass-through).
pub(crate) fn scale_offset_is_lossless(cd_values: &[u32]) -> bool {
    hdf5_pure_filter::__private::scale_offset_is_lossless(cd_values)
}

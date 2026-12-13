//! Scale-offset compression modes and filter parameter encoding.

use alloc::vec::Vec;

use hdf5_pure_core::FormatError;
pub use hdf5_pure_data::__private::scale_offset_fill_with_value;
pub use hdf5_pure_data::__private::scale_offset_type_from_datatype;
pub use hdf5_pure_filter::__private::FillAvailability;
pub use hdf5_pure_filter::__private::ScaleOffsetFill;
pub use hdf5_pure_filter::__private::ScaleOffsetType;

/// Scale-offset compression mode requested by the writer.
///
/// Mirrors the two variants the reference HDF5 library exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleOffset {
    /// Integer scale-offset (lossless). `0` lets the encoder auto-compute the
    /// minimum bit width from each chunk's value range, which is the usual
    /// choice and the only one this encoder acts on.
    ///
    /// A value equal to the datatype's bit width selects the reference
    /// library's pass-through mode, where the filter stores the chunk
    /// unchanged. Anything in between is *recorded* in the filter's parameters
    /// and read back by `Dataset::filter_pipeline`,
    /// but the encoder still picks each chunk's width from its own range. It
    /// never packs narrower than the data needs, where the reference would and
    /// would truncate values that did not fit.
    Integer(u32),
    /// Floating-point decimal scaling (lossy). The value is the number of
    /// decimal digits of precision retained (the "D" scale factor).
    FloatDScale(i32),
}

/// Internal filter-mode conversions of [`ScaleOffset`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait ScaleOffsetExt: Sized {
    /// Converts a filter-crate scale-offset mode into [`ScaleOffset`].
    fn from_filter_mode(mode: hdf5_pure_filter::__private::ScaleOffset) -> Self;

    /// Converts this mode into the filter crate's representation.
    fn to_filter_mode(self) -> hdf5_pure_filter::__private::ScaleOffset;
}

impl ScaleOffsetExt for ScaleOffset {
    fn from_filter_mode(mode: hdf5_pure_filter::__private::ScaleOffset) -> Self {
        match mode {
            hdf5_pure_filter::__private::ScaleOffset::Integer(bits) => Self::Integer(bits),
            hdf5_pure_filter::__private::ScaleOffset::FloatDScale(decimals) => {
                Self::FloatDScale(decimals)
            }
        }
    }

    fn to_filter_mode(self) -> hdf5_pure_filter::__private::ScaleOffset {
        match self {
            Self::Integer(bits) => hdf5_pure_filter::__private::ScaleOffset::Integer(bits),
            Self::FloatDScale(decimals) => {
                hdf5_pure_filter::__private::ScaleOffset::FloatDScale(decimals)
            }
        }
    }
}

/// Builds scale-offset filter parameters for one chunk of scalar elements.
///
/// `nelmts` is the number of elements in the chunk. Fill bytes use the dataset's byte order.
///
/// # Errors
///
/// Returns [`FormatError::FilterError`] if `mode` does not match `ty`, `size` is outside `1..=8`,
/// or the supplied fill value has the wrong length.
pub fn build_cd_values(
    mode: ScaleOffset,
    ty: ScaleOffsetType,
    size: u32,
    nelmts: u32,
    fill: ScaleOffsetFill<'_>,
) -> Result<Vec<u32>, FormatError> {
    hdf5_pure_filter::__private::build_scale_offset_cd_values(
        mode.to_filter_mode(),
        ty,
        size,
        nelmts,
        fill,
    )
    .map_err(FormatError::from)
}

/// Reads a scale-offset mode and fill availability from filter parameters.
///
/// Returns [`None`] if `cd_values` is too short, specifies float E-scale or an unknown mode, or
/// has an invalid fill-availability value.
pub fn scale_offset_mode(cd_values: &[u32]) -> Option<(ScaleOffset, FillAvailability)> {
    hdf5_pure_filter::__private::scale_offset_mode(cd_values)
        .map(|(mode, fill)| (ScaleOffset::from_filter_mode(mode), fill))
}

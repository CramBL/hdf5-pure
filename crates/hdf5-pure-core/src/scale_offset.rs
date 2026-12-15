use core::fmt;

/// Scale-offset compression mode for HDF5 filter ID 6.
///
/// libhdf5 sets this mode with `H5Pset_scaleoffset`. [`fmt::Display`] formats [`Self::Integer`]
/// as `integer(<minbits>)` and [`Self::FloatDScale`] as `float-dscale(<decimals>)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScaleOffset {
    /// Integer scale-offset mode (`H5Z_SO_INT`) with a minimum bit width per element.
    ///
    /// With `0`, the encoder computes the minimum bit width from each chunk's non-fill value
    /// range without loss. With a width equal to the datatype's bit width, the filter stores
    /// each chunk unchanged without a scale-offset header. With a width between `1` and one
    /// less than the datatype's bit width, the encoder packs each offset into that bit width,
    /// truncating high bits of offsets that exceed it. Filter parameter validation and chunk
    /// filtering reject a width greater than the datatype's bit width.
    Integer(u32),
    /// Lossy floating-point decimal scaling (`H5Z_SO_FLOAT_DSCALE`).
    ///
    /// The parameter is the decimal scale factor `D`, the number of decimal digits retained
    /// after scaling each value by `10^D` and rounding to an integer before offset packing.
    FloatDScale(i32),
}

impl fmt::Display for ScaleOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(minbits) => write!(f, "integer({minbits})"),
            Self::FloatDScale(decimals) => write!(f, "float-dscale({decimals})"),
        }
    }
}

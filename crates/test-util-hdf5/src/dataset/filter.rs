//! Filter pipeline definitions and builder helpers for dataset fixtures.

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_engine::DatasetBuilder;

/// One stage of a dataset filter pipeline.
///
/// [`apply_filters`] configures stages on a [`DatasetBuilder`] in slice order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Filter {
    Deflate(DeflateLevel),
    Shuffle,
    Fletcher32,
    ScaleOffset(ScaleOffset),
    Lzf,
}

/// A filter pipeline shared by tests and benchmarks.
#[derive(Clone, Copy, Debug)]
pub enum Pipeline {
    /// Storage without filters.
    Unfiltered,
    /// Shuffle followed by deflate at level 6.
    ShuffleDeflate,
}

impl Pipeline {
    /// Every pipeline, in declaration order.
    pub const ALL: [Self; 2] = [Self::Unfiltered, Self::ShuffleDeflate];

    /// Returns the ordered filters used to create the dataset.
    pub fn filters(self) -> &'static [Filter] {
        match self {
            Self::Unfiltered => &[],
            Self::ShuffleDeflate => SHUFFLE_DEFLATE_6,
        }
    }
}

/// Applies `filters` to a dataset builder in the order they are listed.
pub fn apply_filters(builder: &mut DatasetBuilder, filters: &[Filter]) {
    for filter in filters {
        match *filter {
            Filter::Deflate(level) => builder.with_deflate(level),
            Filter::Shuffle => builder.with_shuffle(),
            Filter::Fletcher32 => builder.with_fletcher32(),
            Filter::ScaleOffset(mode) => builder.with_scale_offset(mode),
            Filter::Lzf => builder.with_lzf(),
        };
    }
}

#[cfg(feature = "__libhdf5-1.10")]
pub(super) fn libhdf5_scale_offset(mode: ScaleOffset) -> libhdf5::filters::ScaleOffset {
    match mode {
        ScaleOffset::Integer(minbits) => libhdf5::filters::ScaleOffset::Integer(
            u16::try_from(minbits).expect("a minimum bit count libhdf5 takes"),
        ),
        ScaleOffset::FloatDScale(scale) => libhdf5::filters::ScaleOffset::FloatDScale(
            u8::try_from(scale).expect("a decimal scale factor libhdf5 takes"),
        ),
    }
}

/// Shuffle followed by deflate at level 6, the common append interoperability pipeline.
pub const SHUFFLE_DEFLATE_6: &[Filter] = &[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)];

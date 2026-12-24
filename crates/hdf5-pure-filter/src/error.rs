use alloc::format;
use alloc::string::String;
use core::fmt;

use hdf5_pure_core::{FilterId, FormatError};

/// Reports an invalid filter stream or codec configuration.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    /// Reports a decoded chunk whose length differs from its full chunk size.
    DataSizeMismatch {
        /// Number of bytes required by the chunk dimensions and element size.
        expected: usize,
        /// Number of bytes returned by the filter pipeline.
        actual: usize,
    },
    /// Reports Deflate output beyond the caller's size limit.
    DeflateSizeExceeded {
        /// The decoder's output limit in bytes.
        limit: usize,
        /// A lower bound on the decoded stream length in bytes.
        required: usize,
    },
    /// Reports malformed Deflate or Shuffle input, or a filter operation that failed.
    FilterError(alloc::string::String),
    /// Reports a Fletcher32 checksum that differs from the stored checksum.
    Fletcher32Mismatch {
        /// Checksum stored after the payload.
        expected: u32,
        /// Checksum calculated from the payload.
        computed: u32,
    },
    /// Reports a Deflate compression parameter outside `0..=9`.
    InvalidDeflateLevel {
        /// The encoded compression level.
        level: u32,
    },
    /// Reports a malformed LZF token or back-reference.
    InvalidLzfStream(&'static str),
    /// Reports LZF output beyond the caller's size limit.
    LzfSizeExceeded {
        /// The decoder's output limit in bytes.
        limit: usize,
        /// The output length through the first token that exceeds the limit.
        required: usize,
    },
    /// Reports a pipeline whose filter count exceeds the mask's 32 positions.
    Pipeline(FormatError),
    /// Reports invalid scale-offset parameters or input bytes.
    ScaleOffset(alloc::string::String),
    /// Reports a scale-offset element count that exceeds the platform's index width.
    ScaleOffsetValueTooLargeForPlatform {
        /// Element count read from the filter parameters.
        value: u64,
        /// Platform index type that cannot hold the value.
        target: &'static str,
    },
    /// Reports fewer encoded bytes than the ZFP chunk requires.
    #[cfg(feature = "zfp")]
    TruncatedZfpStream {
        /// Number of encoded bytes required for the chunk.
        expected: usize,
        /// Number of encoded bytes present.
        actual: usize,
    },
    /// Reports a filter without an available encoder or decoder.
    UnsupportedFilter {
        /// Identifier of the unsupported filter.
        id: FilterId,
        /// Filter name recorded in the pipeline message, if present.
        name: Option<String>,
    },
    /// Reports a ZFP configuration the codec cannot encode.
    #[cfg(feature = "zfp")]
    UnsupportedZfp(alloc::string::String),
    /// Reports a dimension that does not fit the platform's index width.
    #[cfg(feature = "zfp")]
    ValueTooLargeForPlatform {
        /// Dimension read from the chunk shape.
        value: u64,
        /// Platform index type that cannot hold the value.
        target: &'static str,
    },
    /// Reports an invalid ZFP request or a rate incompatible with the chunk.
    #[cfg(feature = "zfp")]
    ZfpConfiguration(FormatError),
    /// Reports invalid ZFP parameters or input bytes.
    #[cfg(feature = "zfp")]
    ZfpFilter(alloc::string::String),
    /// Reports a float block whose header exceeds the fixed-rate bit budget.
    #[cfg(feature = "zfp")]
    ZfpHeaderTooLarge {
        /// Number of bits available at the configured rate.
        budget: usize,
        /// Number of bits required by the block header.
        required: usize,
    },
    /// Reports an overflow while calculating a ZFP chunk size.
    #[cfg(feature = "zfp")]
    ZfpSizeOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataSizeMismatch { expected, actual } => {
                write!(f, "data size mismatch: expected {expected}, got {actual}")
            }
            Self::DeflateSizeExceeded { limit, .. } => write!(
                f,
                "deflate: output exceeds expected chunk size of {limit} bytes (possible decompression bomb)"
            ),
            Self::LzfSizeExceeded { .. } => f.write_str("lzf: output exceeds expected chunk size"),
            Self::FilterError(reason) => write!(f, "filter error: {reason}"),
            Self::Fletcher32Mismatch { expected, computed } => write!(
                f,
                "fletcher32 checksum mismatch: expected {expected}, computed {computed}"
            ),
            Self::InvalidDeflateLevel { level } => {
                write!(f, "deflate level {level} is outside 0 to 9")
            }
            Self::InvalidLzfStream(reason) => write!(f, "lzf: {reason}"),
            Self::Pipeline(error) => error.fmt(f),
            Self::ScaleOffset(reason) => write!(f, "filter error: {reason}"),
            Self::ScaleOffsetValueTooLargeForPlatform { value, target } => write!(
                f,
                "scaleoffset: value {value} does not fit in {target} on this platform"
            ),
            #[cfg(feature = "zfp")]
            Self::TruncatedZfpStream { expected, actual } => {
                write!(f, "ZFP: encoded chunk needs {expected} bytes, got {actual}")
            }
            Self::UnsupportedFilter { id, name } => match id.name() {
                Some(known) => write!(f, "unsupported filter: {known} (id {})", id.get()),
                None => match name.as_deref().filter(|s| !s.is_empty()) {
                    Some(recorded) => {
                        write!(f, "unsupported filter: {recorded:?} (id {})", id.get())
                    }
                    None => write!(f, "unsupported filter: {}", id.get()),
                },
            },
            #[cfg(feature = "zfp")]
            Self::UnsupportedZfp(reason) => write!(f, "unsupported ZFP configuration: {reason}"),
            #[cfg(feature = "zfp")]
            Self::ValueTooLargeForPlatform { value, target } => write!(
                f,
                "ZFP chunk dimension {value} does not fit in {target} on this platform"
            ),
            #[cfg(feature = "zfp")]
            Self::ZfpConfiguration(error) => error.fmt(f),
            #[cfg(feature = "zfp")]
            Self::ZfpFilter(reason) => write!(f, "filter error: {reason}"),
            #[cfg(feature = "zfp")]
            Self::ZfpHeaderTooLarge { budget, required } => write!(
                f,
                "ZFP: nonzero float block needs {required} header bits, rate allows {budget} bits"
            ),
            #[cfg(feature = "zfp")]
            Self::ZfpSizeOverflow => {
                write!(
                    f,
                    "ZFP: chunk dimensions or encoded size overflow the address space"
                )
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

impl From<Error> for FormatError {
    fn from(error: Error) -> Self {
        match error {
            Error::DeflateSizeExceeded { limit, .. } => Self::FilterError(format!(
                "deflate: output exceeds expected chunk size of {limit} bytes (possible decompression bomb)"
            )),
            Error::LzfSizeExceeded { .. } => {
                Self::FilterError("lzf: output exceeds expected chunk size".into())
            }
            Error::Pipeline(error) => error,
            Error::InvalidDeflateLevel { level } => Self::InvalidDeflateLevel { level },
            Error::InvalidLzfStream(reason) => Self::FilterError(format!("lzf: {reason}")),
            Error::ScaleOffset(reason) => Self::FilterError(reason),
            Error::FilterError(reason) => Self::FilterError(reason),
            Error::UnsupportedFilter { id, name } => Self::UnsupportedFilter { id, name },
            Error::DataSizeMismatch { expected, actual } => {
                Self::DataSizeMismatch { expected, actual }
            }
            Error::Fletcher32Mismatch { expected, computed } => {
                Self::Fletcher32Mismatch { expected, computed }
            }
            Error::ScaleOffsetValueTooLargeForPlatform { value, target } => {
                Self::ValueTooLargeForPlatform { value, target }
            }
            #[cfg(feature = "zfp")]
            Error::ZfpConfiguration(error) => error,
            #[cfg(feature = "zfp")]
            Error::ZfpFilter(reason) => Self::FilterError(reason),
            #[cfg(feature = "zfp")]
            Error::UnsupportedZfp(reason) => Self::UnsupportedZfp(reason),
            #[cfg(feature = "zfp")]
            Error::ValueTooLargeForPlatform { value, target } => {
                Self::ValueTooLargeForPlatform { value, target }
            }
            #[cfg(feature = "zfp")]
            Error::TruncatedZfpStream { expected, actual } => Self::FilterError(format!(
                "ZFP: encoded chunk needs {expected} bytes, got {actual}"
            )),
            #[cfg(feature = "zfp")]
            Error::ZfpSizeOverflow => Self::FilterError(
                "ZFP: chunk dimensions or encoded size overflow the address space".into(),
            ),
            #[cfg(feature = "zfp")]
            Error::ZfpHeaderTooLarge { budget, required } => Self::FilterError(format!(
                "ZFP: nonzero float block needs {required} header bits, rate allows {budget} bits"
            )),
        }
    }
}

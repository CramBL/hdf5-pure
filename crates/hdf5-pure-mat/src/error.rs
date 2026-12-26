//! Error type for MAT v7.3 operations.

use alloc::boxed::Box;
use alloc::string::String;
#[cfg(feature = "serde")]
use alloc::string::ToString as _;
use alloc::vec::Vec;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::FormatError;
use hdf5_pure_engine::Error as Hdf5Error;

/// Errors returned by MAT v7.3 reading, writing, and convention helpers.
#[non_exhaustive]
#[derive(Debug)]
pub enum MatError {
    /// A block producer wrote a byte count that does not match the planned block size.
    BlockSizeMismatch {
        /// Zero-based index of the block requested from the producer.
        block: usize,
        /// Exact byte count required for the block.
        expected: usize,
        /// Byte count written by the producer.
        actual: usize,
    },
    /// Compression was requested with an HDF5 format bound older than
    /// [`hdf5_pure_engine::LibVer::V110`].
    ///
    /// Select `V110` with [`Options::with_libver`](crate::Options::with_libver).
    CompressionNeedsNewerFormat,
    /// Compression was requested on a producer-backed dataset whose block sizes must be known
    /// before layout.
    CompressionUnsupportedForBlocks,
    /// A free-form error message, including messages from `serde` error traits.
    Custom(String),
    /// An underlying HDF5 format error.
    Format(FormatError),
    /// An underlying HDF5 engine error.
    Hdf5(Hdf5Error),
    /// A MAT v7.3 userblock header is invalid.
    InvalidUserblock(&'static str),
    /// An operating-system I/O error.
    #[cfg(feature = "std")]
    Io(std::io::Error),
    /// A required struct field is absent from the input.
    MissingField(String),
    /// A sequence contains elements of different primitive types.
    MixedSequenceElementTypes,
    /// The top-level serialized value is not a struct with named fields.
    RootMustBeStruct,
    /// A dataset's stored dimensions do not match the expected shape.
    ShapeMismatch {
        /// Description of the expected shape.
        expected: String,
        /// Description of the stored shape.
        actual: String,
    },
    /// A caller-supplied error preserved as a boxed [`core::error::Error`].
    ///
    /// [`core::error::Error::source`] returns the wrapped error so callers can recover it with
    /// `downcast_ref`, and [`fmt::Display`] formats the inner error directly.
    Source(Box<dyn CoreError + Send + Sync + 'static>),
    /// A struct-array field has different stored dimensions from the array.
    StructArrayFieldShape {
        /// Name of the field with mismatched dimensions.
        field: String,
        /// Stored dimensions of the struct array.
        expected: Vec<u64>,
        /// Stored dimensions of `field`.
        actual: Vec<u64>,
    },
    /// A `MATLAB_class` attribute value is not recognized.
    UnknownClass(String),
    /// A recognized MATLAB class is not supported for reading.
    UnsupportedMatlabClass(String),
    /// A Rust type or value has no MAT v7.3 encoding.
    UnsupportedType(&'static str),
    /// UTF-16 decoding of a `char` dataset failed.
    Utf16Decode(String),
}

impl MatError {
    /// Wraps a caller-supplied error in [`MatError::Source`].
    ///
    /// Accepts either a concrete `core::error::Error + Send + Sync + 'static` type or an
    /// already-boxed trait object.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::error::Error;
    /// use core::fmt;
    ///
    /// use hdf5_pure_mat::MatError;
    ///
    /// #[derive(Debug, Eq, PartialEq)]
    /// struct EncodeError;
    ///
    /// impl fmt::Display for EncodeError {
    ///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    ///         f.write_str("encoding failed")
    ///     }
    /// }
    ///
    /// impl Error for EncodeError {}
    ///
    /// let err = MatError::from_source(EncodeError);
    /// assert_eq!(
    ///     err.source().and_then(|source| source.downcast_ref::<EncodeError>()),
    ///     Some(&EncodeError),
    /// );
    /// ```
    pub fn from_source<E>(source: E) -> Self
    where
        E: Into<Box<dyn CoreError + Send + Sync + 'static>>,
    {
        Self::Source(source.into())
    }
}

impl fmt::Display for MatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockSizeMismatch {
                block,
                expected,
                actual,
            } => {
                let unit = if *actual == 1 { "byte" } else { "bytes" };
                write!(
                    f,
                    "block producer wrote {actual} {unit} for block {block}, expected {expected}"
                )
            }
            Self::CompressionNeedsNewerFormat => write!(
                f,
                "compression requires chunked storage and the HDF5 1.10 format, but \
                 the options select the 1.8 format\n\
                 HINT: select the HDF5 1.10 format to compress"
            ),
            Self::CompressionUnsupportedForBlocks => write!(
                f,
                "a producer-backed dataset cannot be compressed: its blocks' on-disk sizes must be \
                 known before the file is laid out"
            ),
            Self::Custom(message) => write!(f, "{message}"),
            Self::Format(error) => write!(f, "HDF5 format error: {error}"),
            Self::Hdf5(error) => write!(f, "HDF5 error: {error}"),
            Self::InvalidUserblock(reason) => write!(f, "invalid MAT v7.3 userblock: {reason}"),
            #[cfg(feature = "std")]
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::MissingField(field_name) => write!(f, "missing required field: {field_name:?}"),
            Self::MixedSequenceElementTypes => write!(
                f,
                "sequence elements have mixed primitive types; all elements of a numeric array \
                 must share a type"
            ),
            Self::RootMustBeStruct => write!(
                f,
                "top-level value must be a struct with named fields; each field becomes a MATLAB \
                 variable"
            ),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            Self::Source(error) => write!(f, "{error}"),
            Self::StructArrayFieldShape {
                field,
                expected,
                actual,
            } => write!(
                f,
                "struct array field {field:?} has dimensions {actual:?}, not the array's \
                 {expected:?}"
            ),
            Self::UnknownClass(class_name) => write!(f, "unknown MATLAB_class: {class_name:?}"),
            Self::UnsupportedMatlabClass(class_name) => write!(
                f,
                "MATLAB class {class_name:?} is not supported for reading"
            ),
            Self::UnsupportedType(description) => {
                write!(f, "unsupported for MAT v7.3: {description}")
            }
            Self::Utf16Decode(message) => write!(f, "UTF-16 decode: {message}"),
        }
    }
}

impl CoreError for MatError {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            Self::Format(error) => Some(error),
            Self::Hdf5(error) => Some(error),
            #[cfg(feature = "std")]
            Self::Io(error) => Some(error),
            Self::Source(error) => Some(&**error),
            Self::BlockSizeMismatch { .. }
            | Self::CompressionNeedsNewerFormat
            | Self::CompressionUnsupportedForBlocks
            | Self::Custom(_)
            | Self::InvalidUserblock(_)
            | Self::MissingField(_)
            | Self::MixedSequenceElementTypes
            | Self::RootMustBeStruct
            | Self::ShapeMismatch { .. }
            | Self::StructArrayFieldShape { .. }
            | Self::UnknownClass(_)
            | Self::UnsupportedMatlabClass(_)
            | Self::UnsupportedType(_)
            | Self::Utf16Decode(_) => None,
        }
    }
}

impl From<Hdf5Error> for MatError {
    fn from(error: Hdf5Error) -> Self {
        Self::Hdf5(error)
    }
}

impl From<FormatError> for MatError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for MatError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(feature = "serde")]
impl serde::ser::Error for MatError {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self::Custom(message.to_string())
    }
}

#[cfg(feature = "serde")]
impl serde::de::Error for MatError {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self::Custom(message.to_string())
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use core::error::Error as CoreError;
    use core::fmt;

    use super::*;

    #[derive(Debug, Eq, PartialEq)]
    struct EmbedderError {
        code: u32,
    }

    impl fmt::Display for EmbedderError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "embedder failed with code {}", self.code)
        }
    }

    impl CoreError for EmbedderError {}

    #[test]
    fn source_error_downcasts_to_concrete_type() {
        let err = MatError::from_source(EmbedderError { code: 7 });

        let source = err.source().expect("Source stores its error");
        assert_eq!(
            source.downcast_ref::<EmbedderError>(),
            Some(&EmbedderError { code: 7 })
        );
    }

    #[test]
    fn source_error_displays_inner_message() {
        let err = MatError::from_source(EmbedderError { code: 7 });
        assert_eq!(err.to_string(), "embedder failed with code 7");
    }

    #[test]
    fn boxed_source_error_downcasts_to_concrete_type() {
        let boxed: Box<dyn CoreError + Send + Sync + 'static> = Box::new(EmbedderError { code: 7 });
        let err = MatError::from_source(boxed);

        assert_eq!(
            err.source().and_then(|s| s.downcast_ref::<EmbedderError>()),
            Some(&EmbedderError { code: 7 })
        );
    }

    #[test]
    fn compression_needs_newer_format_formats_the_hint_on_its_own_line() {
        assert_eq!(
            MatError::CompressionNeedsNewerFormat.to_string(),
            "compression requires chunked storage and the HDF5 1.10 format, but the options select \
             the 1.8 format\n\
             HINT: select the HDF5 1.10 format to compress"
        );
    }

    #[test]
    fn mat_error_implements_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MatError>();
    }

    #[rstest::rstest]
    #[case::zero_bytes(0, "block producer wrote 0 bytes for block 2, expected 8")]
    #[case::one_byte(1, "block producer wrote 1 byte for block 2, expected 8")]
    #[case::two_bytes(2, "block producer wrote 2 bytes for block 2, expected 8")]
    fn block_size_mismatch_formats_singular_and_plural_bytes(
        #[case] actual: usize,
        #[case] expected: &str,
    ) {
        let err = MatError::BlockSizeMismatch {
            block: 2,
            expected: 8,
            actual,
        };
        assert_eq!(err.to_string(), expected);
    }

    #[rstest::rstest]
    #[case::u128("u128", "unsupported for MAT v7.3: u128")]
    #[case::i128(
        "i128 (MATLAB has no 128-bit integer)",
        "unsupported for MAT v7.3: i128 (MATLAB has no 128-bit integer)"
    )]
    #[case::null(
        "null value, which the options reject",
        "unsupported for MAT v7.3: null value, which the options reject"
    )]
    #[case::non_string_map(
        "map with non-string keys",
        "unsupported for MAT v7.3: map with non-string keys"
    )]
    fn unsupported_type_formats_types_and_rejected_values(
        #[case] description: &'static str,
        #[case] expected: &str,
    ) {
        assert_eq!(MatError::UnsupportedType(description).to_string(), expected);
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_error_converts_and_exposes_source() {
        let err = MatError::from(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "missing file",
        ));
        assert!(matches!(err, MatError::Io(_)), "{err:?}");
        assert!(err.source().is_some());
        assert_eq!(err.to_string(), "I/O error: missing file");
    }
}

//! Error type for MATLAB v7.3 operations.

use core::fmt;

use hdf5_pure::{Error as Hdf5Error, FormatError};

/// Errors returned when reading, writing, or configuring MATLAB v7.3 files.
///
/// Marked `#[non_exhaustive]` so additional variants can be added without a
/// breaking change.
#[derive(Debug)]
#[non_exhaustive]
pub enum MatError {
    /// An error from [`hdf5_pure`].
    Hdf5(Hdf5Error),
    /// An HDF5 format parse or encoding error.
    Format(FormatError),
    /// An I/O error from reading or writing a file.
    Io(std::io::Error),
    /// Top-level value is not a struct with named fields.
    RootMustBeStruct,
    /// A Rust type with no MATLAB v7.3 encoding.
    UnsupportedType(&'static str),
    /// A sequence contains elements of different primitive types.
    MixedSequenceElementTypes,
    /// A dataset's on-disk shape does not match the target Rust type.
    ShapeMismatch {
        /// Expected shape description.
        expected: String,
        /// On-disk shape description.
        actual: String,
    },
    /// A field of a struct array has different dimensions from the array's first field.
    ///
    /// Every field holds one reference per array element, so all fields share the array's
    /// dimensions.
    StructArrayFieldShape {
        /// The field whose dimensions differ.
        field: String,
        /// The array's dimensions, as the file stores them.
        expected: Vec<u64>,
        /// The field's dimensions, as the file stores them.
        actual: Vec<u64>,
    },
    /// A required struct field is absent from the file.
    MissingField(String),
    /// A `MATLAB_class` attribute value is unrecognized.
    UnknownClass(String),
    /// A recognized MATLAB class whose decoder is unsupported.
    ///
    /// Covers MCOS opaque classes such as `datetime`, `categorical`, `table`,
    /// `containers.Map`, `dictionary`, enumerations, and user `classdef` types.
    /// The `string` class is supported.
    UnsupportedMatlabClass(String),
    /// UTF-16 decoding of a `char` dataset failed.
    Utf16Decode(String),
    /// A block producer wrote a different number of bytes than expected for a block.
    ///
    /// A wrong block size would shift every subsequent file address, so the
    /// writer rejects the block before writing it.
    BlockSizeMismatch {
        /// Zero-based index of the block.
        block: usize,
        /// Expected byte length of the block.
        expected: usize,
        /// Byte length written by the producer.
        actual: usize,
    },
    /// A block-produced dataset was configured with compression.
    ///
    /// Block-produced layouts require each block's exact on-disk size before
    /// writing, which cannot be determined for compressed blocks without
    /// buffering the compressed output.
    CompressionUnsupportedForBlocks,
    /// [`Options::compression`](crate::Options::compression) is enabled with an
    /// [`Options::libver`](crate::Options::libver) bound older than HDF5 1.10.
    ///
    /// Compression requires chunked storage with HDF5 1.10 chunk indices, while
    /// the default [`LibVer::V18`](hdf5_pure::LibVer::V18) preserves
    /// compatibility with MATLAB's `load`. Set `libver` to
    /// [`LibVer::V110`](hdf5_pure::LibVer::V110) to enable compression.
    CompressionNeedsNewerFormat,
    /// A message error, such as one produced by `serde::ser::Error::custom` or
    /// `serde::de::Error::custom`.
    Custom(String),
    /// An error from a caller, preserved as a trait object.
    ///
    /// Unlike [`MatError::Custom`], which keeps only the formatted text, this
    /// variant retains the original error so callers can inspect it through
    /// [`std::error::Error::source`] and `downcast_ref`.
    ///
    /// `Display` forwards to the inner error, matching [`std::io::Error`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::error::Error;
    /// use hdf5_pure_mat::MatError;
    ///
    /// #[derive(Debug)]
    /// struct EncodeError(&'static str);
    ///
    /// impl std::fmt::Display for EncodeError {
    ///     fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    ///         f.write_str(self.0)
    ///     }
    /// }
    ///
    /// impl Error for EncodeError {}
    ///
    /// let err = MatError::from_source(EncodeError("no MAT encoding"));
    /// let original = err.source().unwrap().downcast_ref::<EncodeError>().unwrap();
    /// assert_eq!(original.0, "no MAT encoding");
    /// ```
    Source(Box<dyn std::error::Error + Send + Sync + 'static>),
}

impl MatError {
    /// Wraps a caller error in [`MatError::Source`].
    ///
    /// Accepts either a concrete error type or a boxed
    /// `dyn std::error::Error + Send + Sync + 'static`, matching
    /// `std::io::Error::other`.
    ///
    /// Plain strings also satisfy the bound, though they cannot be recovered
    /// with `downcast_ref`. Use [`MatError::Custom`] for message-only errors.
    pub fn from_source<E>(source: E) -> Self
    where
        E: Into<Box<dyn std::error::Error + Send + Sync + 'static>>,
    {
        MatError::Source(source.into())
    }
}

impl fmt::Display for MatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatError::Hdf5(e) => write!(f, "HDF5 error: {e}"),
            MatError::Format(e) => write!(f, "HDF5 format error: {e}"),
            MatError::Io(e) => write!(f, "I/O error: {e}"),
            MatError::RootMustBeStruct => write!(
                f,
                "top-level value must be a struct with named fields; each field becomes a MATLAB variable"
            ),
            MatError::UnsupportedType(t) => write!(f, "unsupported Rust type for MAT v7.3: {t}"),
            MatError::MixedSequenceElementTypes => write!(
                f,
                "sequence elements have mixed primitive types; all elements of a numeric array must share a type"
            ),
            MatError::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            MatError::StructArrayFieldShape {
                field,
                expected,
                actual,
            } => write!(
                f,
                "struct array field {field:?} has dimensions {actual:?}, not the array's {expected:?}"
            ),
            MatError::MissingField(name) => write!(f, "missing required field: {name}"),
            MatError::UnknownClass(c) => write!(f, "unknown MATLAB_class: {c:?}"),
            MatError::UnsupportedMatlabClass(c) => write!(
                f,
                "MATLAB class {c:?} is not yet supported for reading (modern `string` is; \
                 other MCOS opaque classes such as datetime/categorical/table are refused for now)"
            ),
            MatError::Utf16Decode(msg) => write!(f, "UTF-16 decode: {msg}"),
            MatError::BlockSizeMismatch {
                block,
                expected,
                actual,
            } => write!(
                f,
                "block producer wrote {actual} bytes for block {block}, which must carry exactly \
                 {expected}"
            ),
            MatError::CompressionUnsupportedForBlocks => write!(
                f,
                "a producer-backed dataset cannot be compressed: its blocks' on-disk sizes must be \
                 known before the file is laid out"
            ),
            MatError::CompressionNeedsNewerFormat => write!(
                f,
                "compression needs chunked storage, which needs the HDF5 1.10 format, but \
                 Options::libver asks for 1.8 so MATLAB's MAT v7.3 loader can read the file; \
                 set libver to LibVer::V110 to compress"
            ),
            MatError::Custom(msg) => write!(f, "{msg}"),
            MatError::Source(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MatError::Hdf5(e) => Some(e),
            MatError::Format(e) => Some(e),
            MatError::Io(e) => Some(e),
            MatError::Source(e) => Some(&**e),
            _ => None,
        }
    }
}

impl From<Hdf5Error> for MatError {
    fn from(e: Hdf5Error) -> Self {
        MatError::Hdf5(e)
    }
}

impl From<FormatError> for MatError {
    fn from(e: FormatError) -> Self {
        MatError::Format(e)
    }
}

impl From<std::io::Error> for MatError {
    fn from(e: std::io::Error) -> Self {
        MatError::Io(e)
    }
}

#[cfg(feature = "serde")]
impl serde::ser::Error for MatError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        MatError::Custom(msg.to_string())
    }
}

#[cfg(feature = "serde")]
impl serde::de::Error for MatError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        MatError::Custom(msg.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[derive(Debug, PartialEq)]
    struct EmbedderError {
        code: u32,
    }

    impl fmt::Display for EmbedderError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "embedder failed with code {}", self.code)
        }
    }

    impl Error for EmbedderError {}

    #[test]
    fn source_error_downcasts_to_original_type() {
        let err = MatError::from_source(EmbedderError { code: 7 });

        let source = err.source().expect("Source carries its error");
        assert_eq!(
            source.downcast_ref::<EmbedderError>(),
            Some(&EmbedderError { code: 7 }),
            "the whole point of the variant: the type survives the boundary"
        );
    }

    #[test]
    fn source_error_displays_inner_message() {
        let err = MatError::from_source(EmbedderError { code: 7 });
        assert_eq!(err.to_string(), "embedder failed with code 7");
    }

    #[test]
    fn from_source_accepts_boxed_error() {
        // `Box<dyn Error + Send + Sync>` does not implement `Error`, so `from_source`
        // takes `Into<Box<...>>`.
        let boxed: Box<dyn Error + Send + Sync + 'static> = Box::new(EmbedderError { code: 7 });
        let err = MatError::from_source(boxed);

        assert!(
            err.source()
                .and_then(|s| s.downcast_ref::<EmbedderError>())
                .is_some()
        );
    }

    #[test]
    fn mat_error_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MatError>();
    }
}

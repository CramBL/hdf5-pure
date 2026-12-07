//! Public deserialization entry points.

use std::fs;
use std::io::Read;
use std::path::Path;

use serde::de::DeserializeOwned;

use super::reader;
use super::value_de::MatValueDeserializer;
use crate::error::MatError;
use crate::value::MatValue;

/// Deserializes a MATLAB v7.3 (`.mat`) file from `bytes` into `T`.
///
/// Each top-level MATLAB variable in the file becomes a field of a
/// deserialized struct or an entry of a string-keyed map.
///
/// # Errors
///
/// Returns [`MatError::Hdf5`] if `bytes` is not a valid HDF5 file or reading
/// an HDF5 object fails, [`MatError::Format`] if structure nesting exceeds the
/// depth limit, an array dimension overflows `usize`, or a complex component
/// has an unexpected byte length, [`MatError::UnknownClass`] or
/// [`MatError::UnsupportedMatlabClass`] on an unrecognized or unsupported
/// `MATLAB_class`, [`MatError::Utf16Decode`] if a `char` dataset or MCOS
/// `string` payload contains invalid UTF-16,
/// [`MatError::StructArrayFieldShape`] if fields of a struct array have
/// different shapes, [`MatError::UnsupportedType`] if `T` requests a non-unit
/// enum variant or decodes an enum from a non-index scalar, or
/// [`MatError::Custom`] if decoding the file or deserializing into `T` fails.
///
/// # Examples
///
/// ```
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Debug, Deserialize, PartialEq, Serialize)]
/// struct Run {
///     gain: f64,
///     samples: Vec<i32>,
/// }
///
/// let original = Run {
///     gain: 2.5,
///     samples: vec![1, 2, 3],
/// };
/// let bytes = hdf5_pure_mat::to_bytes(&original)?;
/// let decoded: Run = hdf5_pure_mat::from_bytes(&bytes)?;
/// assert_eq!(decoded, original);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn from_bytes<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, MatError> {
    from_vec(bytes.to_vec())
}

/// Deserializes a MATLAB v7.3 (`.mat`) file from `reader` into `T`.
///
/// Reads all bytes from `reader` into memory before parsing the HDF5 file.
///
/// # Errors
///
/// Returns [`MatError::Io`] if reading from `reader` fails, or any HDF5,
/// format, class, or deserialization error returned by [`from_bytes`].
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Debug, Deserialize, PartialEq, Serialize)]
/// struct Run {
///     gain: f64,
/// }
///
/// let original = Run { gain: 2.5 };
/// let bytes = hdf5_pure_mat::to_bytes(&original)?;
/// let decoded: Run = hdf5_pure_mat::from_reader(Cursor::new(bytes))?;
/// assert_eq!(decoded, original);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn from_reader<T: DeserializeOwned, R: Read>(mut reader: R) -> Result<T, MatError> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).map_err(MatError::Io)?;
    from_vec(bytes)
}

/// Deserializes a MATLAB v7.3 (`.mat`) file at `path` into `T`.
///
/// Reads the file at `path` into memory before parsing the HDF5 file.
///
/// # Errors
///
/// Returns [`MatError::Io`] if reading `path` fails, or any HDF5, format,
/// class, or deserialization error returned by [`from_bytes`].
pub fn from_path<T: DeserializeOwned, P: AsRef<Path>>(path: P) -> Result<T, MatError> {
    let bytes = fs::read(path).map_err(MatError::Io)?;
    from_vec(bytes)
}

/// Deserializes a MATLAB v7.3 (`.mat`) file at `path` into `T`.
///
/// Equivalent to [`from_path`].
///
/// # Errors
///
/// Returns [`MatError::Io`] if reading `path` fails, or any HDF5, format,
/// class, or deserialization error returned by [`from_bytes`].
pub fn from_file<T: DeserializeOwned, P: AsRef<Path>>(path: P) -> Result<T, MatError> {
    from_path(path)
}

fn from_vec<T: DeserializeOwned>(bytes: Vec<u8>) -> Result<T, MatError> {
    let fields = reader::read_file(bytes)?;
    let root = MatValue::Struct(fields);
    T::deserialize(MatValueDeserializer::new(root))
}

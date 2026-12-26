//! Top-level MAT v7.3 `serde` entry points and root serializer.
//!
//! Each field of a root struct or entry of a string-keyed root map becomes a MATLAB root variable
//! in the emitted `.mat` file.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::io::Write;
#[cfg(feature = "fs")]
use std::path::Path;

#[cfg(feature = "fs")]
use hdf5_pure_engine::Error as Hdf5Error;
use serde::ser::{Impossible, Serialize, SerializeMap, SerializeStruct, Serializer};

use super::emit;
use super::emit_with_builder;
use super::value::{Leaf, Value};
use super::value_ser::{self, ValueSerializer};
use crate::error::MatError;
use crate::options::Options;

/// Serializes `value` to MAT v7.3 file bytes using [`Options::default`].
///
/// Top-level struct fields and string-keyed map entries become MATLAB root variables. Passing
/// `None`, `()`, or a unit struct at the root writes an empty MAT v7.3 file.
///
/// # Errors
///
/// Returns [`MatError::RootMustBeStruct`] if `value` does not serialize as a struct, map, `None`,
/// or unit value. Returns [`MatError::UnsupportedType`] if `value` contains an unsupported Rust
/// type or value, [`MatError::Custom`] for non-string root map keys, invalid MATLAB names, or
/// malformed matrix and complex payloads, or [`MatError::Hdf5`] if HDF5 file emission fails.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::to_bytes;
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Sample {
///     gain: f64,
///     values: Vec<i32>,
/// }
///
/// let bytes = to_bytes(&Sample {
///     gain: 2.5,
///     values: vec![1, 2, 3],
/// })?;
///
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("gain")?.read::<f64>()?, vec![2.5]);
/// assert_eq!(file.dataset("values")?.read::<i32>()?, vec![1, 2, 3]);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
pub fn to_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file(fields)
}

/// Serializes `value` to MAT v7.3 file bytes configured with `options`.
///
/// Top-level struct fields and string-keyed map entries become MATLAB root variables. Applies
/// [`Options`] policies for string class, 1-D vector orientation, empty sequences, null values,
/// enum unit variants, MATLAB identifier validation, compression, and HDF5 format bounds.
///
/// # Errors
///
/// Returns [`MatError::RootMustBeStruct`] if `value` does not serialize as a struct, map, `None`,
/// or unit value. Returns [`MatError::UnsupportedType`] if `value` contains an unsupported Rust
/// type or value, or a null value under [`NullPolicy::Error`](crate::NullPolicy::Error),
/// [`MatError::CompressionNeedsNewerFormat`] if compression is enabled with a format bound older
/// than [`LibVer::V110`](hdf5_pure_engine::LibVer::V110), [`MatError::Custom`] for invalid MATLAB
/// names under [`InvalidNamePolicy::Error`](crate::InvalidNamePolicy::Error), non-string root
/// map keys, or malformed matrix and complex payloads, or [`MatError::Hdf5`] if HDF5 file emission
/// fails.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::{OneDimensionalMode, Options, to_bytes_with_options};
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Sample {
///     values: Vec<f64>,
/// }
///
/// let options = Options::with_modern_strings()
///     .with_one_dimensional_mode(OneDimensionalMode::RowVector);
/// let bytes = to_bytes_with_options(&Sample { values: vec![1.0, 2.0, 3.0] }, &options)?;
///
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("values")?.shape()?, vec![3, 1]);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
pub fn to_bytes_with_options<T: Serialize + ?Sized>(
    value: &T,
    options: &Options,
) -> Result<Vec<u8>, MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options(fields, options)
}

/// Serializes `value` as a MAT v7.3 file directly to `writer` using [`Options::default`].
///
/// Emits the same bytes as [`to_bytes`] without buffering the finished file in memory.
///
/// # Errors
///
/// Returns the same serialization and HDF5 errors as [`to_bytes`], including write failures
/// propagated through [`MatError::Hdf5`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_mat::{to_bytes, to_writer};
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Sample {
///     gain: f64,
/// }
///
/// let sample = Sample { gain: 2.5 };
/// let mut buf = Vec::new();
/// to_writer(&sample, &mut buf)?;
/// assert_eq!(buf, to_bytes(&sample)?);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
#[cfg(feature = "std")]
pub fn to_writer<T: Serialize + ?Sized, W: Write>(value: &T, writer: W) -> Result<(), MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file_to(fields, writer)
}

/// Serializes `value` as a MAT v7.3 file directly to `writer` configured with `options`.
///
/// Emits the same bytes as [`to_bytes_with_options`] without buffering the finished file in
/// memory.
///
/// # Errors
///
/// Returns the same serialization, configuration, and HDF5 errors as [`to_bytes_with_options`],
/// including write failures propagated through [`MatError::Hdf5`].
#[cfg(feature = "std")]
pub fn to_writer_with_options<T: Serialize + ?Sized, W: Write>(
    value: &T,
    options: &Options,
    writer: W,
) -> Result<(), MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options_to(fields, options, writer)
}

/// Serializes `value` to a MAT v7.3 file at `path` using [`Options::default`], replacing any file
/// there.
///
/// Serializes `value` before opening `path`, leaving any existing file untouched if serialization
/// fails. The call then takes an exclusive lock on `path` and truncates it, so a lock that another
/// handle holds also leaves the file untouched. A failure after the truncation leaves a partial
/// file and loses the previous contents.
///
/// # Errors
///
/// Returns [`MatError::Io`] if opening or writing `path` fails, [`MatError::Hdf5`] with
/// [`Error::FileLocked`](hdf5_pure_engine::Error::FileLocked) if another handle holds a
/// conflicting lock on `path`, such as the shared lock of
/// [`File::open`](hdf5_pure_engine::File::open), and the same serialization and HDF5 errors as
/// [`to_bytes`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::to_file;
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Sample {
///     gain: f64,
/// }
///
/// # let dir = tempfile::tempdir()?;
/// let path = dir.path().join("sample.mat");
/// to_file(&Sample { gain: 2.5 }, &path)?;
///
/// let file = File::open(&path)?;
/// assert_eq!(file.dataset("gain")?.read::<f64>()?, vec![2.5]);
/// drop(file);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
#[cfg(feature = "fs")]
pub fn to_file<T: Serialize + ?Sized, P: AsRef<Path>>(value: &T, path: P) -> Result<(), MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file_to_path(fields, path.as_ref()).map_err(unwrap_io_error)
}

/// Serializes `value` to a MAT v7.3 file at `path` configured with `options`, replacing any file
/// there.
///
/// Completes `serde` serialization, compression-bound checks, and builder staging before opening
/// `path`, leaving any existing file untouched if validation or serialization fails. The call then
/// takes an exclusive lock on `path` and truncates it, so a lock that another handle holds also
/// leaves the file untouched. A failure after the truncation leaves a partial file and loses the
/// previous contents.
///
/// # Errors
///
/// Returns [`MatError::Io`] if opening or writing `path` fails, [`MatError::Hdf5`] with
/// [`Error::FileLocked`](hdf5_pure_engine::Error::FileLocked) if another handle holds a
/// conflicting lock on `path`, such as the shared lock of
/// [`File::open`](hdf5_pure_engine::File::open), and the same serialization, configuration, and
/// HDF5 errors as [`to_bytes_with_options`].
#[cfg(feature = "fs")]
pub fn to_file_with_options<T: Serialize + ?Sized, P: AsRef<Path>>(
    value: &T,
    path: P,
    options: &Options,
) -> Result<(), MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options_to_path(fields, options, path.as_ref())
        .map_err(unwrap_io_error)
}

/// Reports an I/O failure of the file writer as [`MatError::Io`] in place of [`MatError::Hdf5`].
#[cfg(feature = "fs")]
fn unwrap_io_error(error: MatError) -> MatError {
    if let MatError::Hdf5(Hdf5Error::Io(error)) = error {
        MatError::Io(error)
    } else {
        error
    }
}

/// Serializer that enforces a struct, string-keyed map, `Option`, or unit root value.
pub(crate) struct RootSerializer<'a> {
    opts: &'a Options,
}

impl<'a> RootSerializer<'a> {
    pub(crate) fn new(opts: &'a Options) -> Self {
        Self { opts }
    }

    fn root_null(self) -> Result<Vec<(String, Value)>, MatError> {
        value_ser::null_value(self.opts)?;
        Ok(Vec::new())
    }
}

impl<'a> Serializer for RootSerializer<'a> {
    type Ok = Vec<(String, Value)>;
    type Error = MatError;

    type SerializeSeq = Impossible<Vec<(String, Value)>, MatError>;
    type SerializeTuple = Impossible<Vec<(String, Value)>, MatError>;
    type SerializeTupleStruct = Impossible<Vec<(String, Value)>, MatError>;
    type SerializeTupleVariant = Impossible<Vec<(String, Value)>, MatError>;
    type SerializeMap = RootMapSer<'a>;
    type SerializeStruct = RootStructSer<'a>;
    type SerializeStructVariant = Impossible<Vec<(String, Value)>, MatError>;

    fn serialize_bool(self, _: bool) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_i8(self, _: i8) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_i16(self, _: i16) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_i32(self, _: i32) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_i64(self, _: i64) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_i128(self, _: i128) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_u8(self, _: u8) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_u16(self, _: u16) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_u32(self, _: u32) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_u64(self, _: u64) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_u128(self, _: u128) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_f32(self, _: f32) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_f64(self, _: f64) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_char(self, _: char) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_str(self, _: &str) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_none(self) -> Result<Self::Ok, MatError> {
        self.root_null()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, MatError> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, MatError> {
        self.root_null()
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, MatError> {
        self.root_null()
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
    ) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, MatError> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Self::Ok, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, MatError> {
        Err(MatError::RootMustBeStruct)
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<RootMapSer<'a>, MatError> {
        Ok(RootMapSer::new(self.opts))
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<RootStructSer<'a>, MatError> {
        Ok(RootStructSer::new(self.opts))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, MatError> {
        Err(MatError::RootMustBeStruct)
    }
}

pub(crate) struct RootStructSer<'a> {
    fields: Vec<(String, Value)>,
    opts: &'a Options,
}

impl<'a> RootStructSer<'a> {
    fn new(opts: &'a Options) -> Self {
        Self {
            fields: Vec::new(),
            opts,
        }
    }
}

impl SerializeStruct for RootStructSer<'_> {
    type Ok = Vec<(String, Value)>;
    type Error = MatError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), MatError> {
        let v = value_ser::to_value(value, self.opts)?;
        if !matches!(v, Value::Omit) {
            self.fields.push((String::from(key), v));
        }
        Ok(())
    }

    fn end(self) -> Result<Vec<(String, Value)>, MatError> {
        Ok(self.fields)
    }
}

pub(crate) struct RootMapSer<'a> {
    fields: Vec<(String, Value)>,
    pending_key: Option<String>,
    opts: &'a Options,
}

impl<'a> RootMapSer<'a> {
    fn new(opts: &'a Options) -> Self {
        Self {
            fields: Vec::new(),
            pending_key: None,
            opts,
        }
    }
}

impl SerializeMap for RootMapSer<'_> {
    type Ok = Vec<(String, Value)>;
    type Error = MatError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), MatError> {
        let key_val = key.serialize(ValueSerializer::new(self.opts))?;
        match key_val {
            Value::Leaf(Leaf::String(s)) => {
                self.pending_key = Some(s);
                Ok(())
            }
            other @ (Value::Cell(_)
            | Value::Leaf(
                Leaf::ComplexMatrix { .. }
                | Leaf::ComplexScalar(_)
                | Leaf::ComplexVec1D(_)
                | Leaf::EmptyStructArray
                | Leaf::Matrix { .. }
                | Leaf::Scalar(_)
                | Leaf::Vec1D(_),
            )
            | Value::Omit
            | Value::Struct(_)) => Err(MatError::Custom(format!(
                "root map keys must be strings, got {}",
                other.kind()
            ))),
        }
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        let key = self.pending_key.take().ok_or_else(|| {
            MatError::Custom(String::from("a map value was written before its key"))
        })?;
        let v = value_ser::to_value(value, self.opts)?;
        if !matches!(v, Value::Omit) {
            self.fields.push((key, v));
        }
        Ok(())
    }

    fn end(self) -> Result<Vec<(String, Value)>, MatError> {
        Ok(self.fields)
    }
}

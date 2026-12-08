//! Top-level serializer and public serialization entry points.

use std::fs::File as StdFile;
use std::io::Write;
use std::path::Path;

use serde::ser::{Impossible, Serialize, SerializeMap, SerializeStruct, Serializer};

use super::emit;
use super::emit_with_builder;
use super::value::{Leaf, Value};
use super::value_ser::{self, ValueSerializer};
use crate::error::MatError;
use crate::options::Options;

/// Serializes `value` into MATLAB v7.3 (`.mat`) file bytes using default
/// [`Options`].
///
/// Each top-level field of a struct or string-keyed map becomes a MATLAB
/// variable in the produced `.mat` file, which begins with the 512-byte MAT
/// v7.3 userblock header. A root `None`, `()`, or unit struct produces a valid
/// file with zero variables.
///
/// # Errors
///
/// Returns [`MatError::RootMustBeStruct`] if `value` is not a struct, a map,
/// or a root null value. Returns [`MatError::UnsupportedType`] if `value`
/// contains a type with no MATLAB encoding, [`MatError::Custom`] if a root map
/// key is not a string or `T::serialize` fails, or [`MatError::Hdf5`] if
/// encoding the HDF5 file fails.
///
/// # Examples
///
/// ```
/// use hdf5_pure::File;
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Run {
///     gain: f64,
///     samples: Vec<i32>,
/// }
///
/// let bytes = hdf5_pure_mat::to_bytes(&Run {
///     gain: 2.5,
///     samples: vec![1, 2, 3],
/// })?;
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("gain")?.read_f64()?, vec![2.5]);
/// assert_eq!(file.dataset("samples")?.read_i32()?, vec![1, 2, 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file(fields)
}

/// Serializes `value` into MATLAB v7.3 (`.mat`) file bytes using `options`.
///
/// Behaves like [`to_bytes`], applying `options` for string encoding, 1-D
/// vector orientation, null and empty-sequence policies, invalid-name handling,
/// compression, and format version bounds.
///
/// # Errors
///
/// Returns [`MatError::RootMustBeStruct`] if `value` is not a struct, a map,
/// or a root null value. Returns [`MatError::UnsupportedType`] if `value`
/// contains an unsupported type or a null value under
/// [`NullPolicy::Error`](crate::NullPolicy::Error),
/// [`MatError::CompressionNeedsNewerFormat`] if compression is enabled with an
/// incompatible format bound, [`MatError::Custom`] on a non-string root map
/// key, an invalid name under
/// [`InvalidNamePolicy::Error`](crate::InvalidNamePolicy::Error), or a
/// serializer error, or [`MatError::Hdf5`] if encoding the HDF5 file fails.
///
/// # Examples
///
/// ```
/// use hdf5_pure::File;
/// use hdf5_pure_mat::{OneDimensionalMode, Options};
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Run {
///     samples: Vec<f64>,
/// }
///
/// let mut options = Options::default();
/// options.one_dimensional_mode = OneDimensionalMode::RowVector;
///
/// let bytes = hdf5_pure_mat::to_bytes_with_options(
///     &Run {
///         samples: vec![1.0, 2.0, 3.0],
///     },
///     &options,
/// )?;
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("samples")?.shape()?, vec![3, 1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_bytes_with_options<T: Serialize + ?Sized>(
    value: &T,
    options: &Options,
) -> Result<Vec<u8>, MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options(fields, options)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file into `w` using default
/// [`Options`].
///
/// Writes the HDF5 file directly to `w` without assembling the final file
/// bytes in memory.
///
/// # Errors
///
/// Returns the same serialization and HDF5 errors as [`to_bytes`], including
/// I/O failures reported through [`MatError::Hdf5`] while writing to `w`.
///
/// # Examples
///
/// ```
/// use hdf5_pure::File;
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Run {
///     gain: f64,
/// }
///
/// let mut buf = Vec::new();
/// hdf5_pure_mat::to_writer(&Run { gain: 2.5 }, &mut buf)?;
/// let file = File::from_bytes(buf)?;
/// assert_eq!(file.dataset("gain")?.read_f64()?, vec![2.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_writer<T: Serialize + ?Sized, W: Write>(value: &T, w: W) -> Result<(), MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file_to(fields, w)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file into `w` using `options`.
///
/// Writes the HDF5 file directly to `w` without assembling the final file
/// bytes in memory.
///
/// # Errors
///
/// Returns the same serialization, option, and HDF5 errors as
/// [`to_bytes_with_options`], including I/O failures reported through
/// [`MatError::Hdf5`] while writing to `w`.
pub fn to_writer_with_options<T: Serialize + ?Sized, W: Write>(
    value: &T,
    options: &Options,
    w: W,
) -> Result<(), MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options_to(fields, options, w)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file at `path` using default
/// [`Options`].
///
/// Leaves any existing file at `path` untouched if serializing `value` fails.
///
/// # Errors
///
/// Returns [`MatError::Io`] if creating `path` fails, or any serialization or
/// HDF5 error returned by [`to_bytes`].
pub fn to_path<T: Serialize + ?Sized, P: AsRef<Path>>(value: &T, path: P) -> Result<(), MatError> {
    let options = Options::default();
    let fields = value.serialize(RootSerializer::new(&options))?;
    emit::emit_file_to(fields, create_destination(path)?)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file at `path` using `options`.
///
/// Leaves any existing file at `path` untouched if serializing `value` fails.
///
/// # Errors
///
/// Returns [`MatError::Io`] if creating `path` fails, or any serialization,
/// option, or HDF5 error returned by [`to_bytes_with_options`].
pub fn to_path_with_options<T: Serialize + ?Sized, P: AsRef<Path>>(
    value: &T,
    path: P,
    options: &Options,
) -> Result<(), MatError> {
    let fields = value.serialize(RootSerializer::new(options))?;
    emit_with_builder::emit_file_with_options_to(fields, options, create_destination(path)?)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file at `path` using default
/// [`Options`].
///
/// Equivalent to [`to_path`].
///
/// # Errors
///
/// Returns [`MatError::Io`] if creating `path` fails, or any serialization or
/// HDF5 error returned by [`to_bytes`].
pub fn to_file<T: Serialize + ?Sized, P: AsRef<Path>>(value: &T, path: P) -> Result<(), MatError> {
    to_path(value, path)
}

/// Serializes `value` as a MATLAB v7.3 (`.mat`) file at `path` using `options`.
///
/// Equivalent to [`to_path_with_options`].
///
/// # Errors
///
/// Returns [`MatError::Io`] if creating `path` fails, or any serialization,
/// option, or HDF5 error returned by [`to_bytes_with_options`].
pub fn to_file_with_options<T: Serialize + ?Sized, P: AsRef<Path>>(
    value: &T,
    path: P,
    options: &Options,
) -> Result<(), MatError> {
    to_path_with_options(value, path, options)
}

fn create_destination<P: AsRef<Path>>(path: P) -> Result<StdFile, MatError> {
    StdFile::create(path).map_err(MatError::Io)
}

struct RootSerializer<'a> {
    opts: &'a Options,
}

impl<'a> RootSerializer<'a> {
    fn new(opts: &'a Options) -> Self {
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

struct RootStructSer<'a> {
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
            self.fields.push((key.to_owned(), v));
        }
        Ok(())
    }

    fn end(self) -> Result<Vec<(String, Value)>, MatError> {
        Ok(self.fields)
    }
}

struct RootMapSer<'a> {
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
            other => Err(MatError::Custom(format!(
                "root map keys must be strings, got {}",
                other.kind()
            ))),
        }
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        let k = self
            .pending_key
            .take()
            .ok_or_else(|| MatError::Custom("serialize_value before serialize_key".into()))?;
        let v = value_ser::to_value(value, self.opts)?;
        if !matches!(v, Value::Omit) {
            self.fields.push((k, v));
        }
        Ok(())
    }

    fn end(self) -> Result<Vec<(String, Value)>, MatError> {
        Ok(self.fields)
    }
}

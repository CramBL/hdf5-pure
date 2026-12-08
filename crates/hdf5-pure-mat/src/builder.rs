//! Low-level builder for MATLAB v7.3 (`.mat`) files.
//!
//! [`MatBuilder`] assembles MATLAB variables (scalars, numeric and complex
//! arrays, strings, structs, cells, and block-produced datasets), writes the
//! 512-byte MAT userblock header, and emits the HDF5 file through
//! [`MatBuilder::finish`], [`MatBuilder::finish_to`], or [`MatBuilder::write`].
//! [`StructWriter`] and [`CellWriter`] populate nested struct fields and cell
//! elements within closures.

use core::mem;
use core::num::NonZeroU64;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use hdf5_pure::{
    AttrValue, CompoundTypeBuilder, DatasetBuilder, Datatype, Error as Hdf5Error, FileBuilder,
    FormatError, GroupBuilder, LibVer, UserblockSize,
};

use crate::class::MatClass;
use crate::dims::{self, STORAGE_DIMS_BUF_LEN};
use crate::error::MatError;
use crate::identifier;
use crate::options::{Compression, EmptyMarkerEncoding, InvalidNamePolicy, Options, StringClass};
use crate::producer::{self, BlockElement, DataProducer, ProducerChunks};
use crate::string_object;
use crate::userblock;
use crate::utf16;

/// Builder for MATLAB v7.3 (`.mat`) files.
///
/// Assembles root-level MATLAB variables on top of [`FileBuilder`], converting
/// MATLAB column-major shapes to HDF5 row-major storage, attaching MATLAB
/// metadata attributes, managing `#refs#` and `#subsystem#` groups when needed,
/// and writing the 512-byte MAT v7.3 userblock header on finalization.
///
/// # Examples
///
/// ```
/// use hdf5_pure::File;
/// use hdf5_pure_mat::{MatBuilder, Options};
///
/// let mut builder = MatBuilder::new(Options::default());
/// builder
///     .write_scalar_f64("gain", 2.5)?
///     .write_i32("samples", &[2, 2], &[1, 2, 3, 4])?
///     .struct_("meta", |s| {
///         s.write_char("label", "run1")?;
///         Ok(())
///     })?;
///
/// let bytes = builder.finish()?;
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("gain")?.read_f64()?, vec![2.5]);
/// assert_eq!(file.dataset("samples")?.shape()?, vec![2, 2]);
/// assert_eq!(file.dataset("samples")?.read_i32()?, vec![1, 2, 3, 4]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct MatBuilder {
    file: FileBuilder,
    options: Options,
    refs: Option<GroupBuilder>,
    next_ref_id: u64,
    string_object_payload_paths: Vec<String>,
    root_used_names: HashSet<String>,
    open_structs: Vec<OpenStruct>,
    next_target: Option<NextTarget>,
    producer_error: Arc<Mutex<Option<MatError>>>,
}

impl MatBuilder {
    /// Creates an empty builder configured with `options`.
    ///
    /// Configures the underlying [`FileBuilder`] with a 512-byte userblock and
    /// format version bounds from [`LibVer::Earliest`] to `options.libver`.
    pub fn new(options: Options) -> Self {
        let mut file = FileBuilder::new();
        file.with_userblock(UserblockSize::MIN);
        file.with_libver_bounds(LibVer::Earliest, options.libver);
        Self {
            file,
            options,
            refs: None,
            next_ref_id: 0,
            string_object_payload_paths: Vec::new(),
            root_used_names: HashSet::new(),
            open_structs: Vec::new(),
            next_target: None,
            producer_error: Arc::new(Mutex::new(None)),
        }
    }

    /// Allocates a unique object name for the `#refs#` group.
    ///
    /// Returns sequential names of the form `ref_<16-hex-digits>`.
    pub fn alloc_ref_name(&mut self) -> String {
        let name = format!("ref_{:016x}", self.next_ref_id);
        self.next_ref_id += 1;
        name
    }

    /// Writes a scalar MATLAB `logical` (`1x1`) variable named `name`.
    ///
    /// Stores `value` as a single `uint8` (`0` or `1`) with
    /// `MATLAB_class = "logical"` and `MATLAB_int_decode = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_logical(&mut self, name: &str, value: bool) -> Result<&mut Self, MatError> {
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_u8_data(&[u8::from(value)]).with_shape(&[1, 1]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(MatClass::Logical.as_str().into()),
        );
        ds.set_attr("MATLAB_int_decode", AttrValue::I32(1));
        Ok(self)
    }

    /// Writes a scalar MATLAB `double` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_f64(&mut self, name: &str, value: f64) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Double, |ds| {
            ds.with_f64_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `single` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_f32(&mut self, name: &str, value: f32) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Single, |ds| {
            ds.with_f32_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `int8` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_i8(&mut self, name: &str, value: i8) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Int8, |ds| {
            ds.with_i8_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `int16` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_i16(&mut self, name: &str, value: i16) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Int16, |ds| {
            ds.with_i16_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `int32` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_i32(&mut self, name: &str, value: i32) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Int32, |ds| {
            ds.with_i32_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `int64` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_i64(&mut self, name: &str, value: i64) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::Int64, |ds| {
            ds.with_i64_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `uint8` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_u8(&mut self, name: &str, value: u8) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::UInt8, |ds| {
            ds.with_u8_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `uint16` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_u16(&mut self, name: &str, value: u16) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::UInt16, |ds| {
            ds.with_u16_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `uint32` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_u32(&mut self, name: &str, value: u32) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::UInt32, |ds| {
            ds.with_u32_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a scalar MATLAB `uint64` (`1x1`) variable named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_scalar_u64(&mut self, name: &str, value: u64) -> Result<&mut Self, MatError> {
        self.write_scalar_inner(name, MatClass::UInt64, |ds| {
            ds.with_u64_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a MATLAB `double` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_f64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[f64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Double,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_f64_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `single` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_f32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[f32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Single,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_f32_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int8` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_i8(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i8],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Int8,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_i8_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int16` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_i16(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i16],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Int16,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_i16_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int32` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_i32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Int32,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_i32_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int64` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_i64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::Int64,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_i64_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint8` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_u8(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::UInt8,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_u8_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint16` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_u16(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u16],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::UInt16,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_u16_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint32` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_u32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::UInt32,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_u32_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint64` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Elements in `data` follow MATLAB column-major order. Writes an empty
    /// marker through [`Self::write_empty`] when `data` is empty. Applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_u64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_inner(
            name,
            MatClass::UInt64,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_u64_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `logical` array named `name` with MATLAB shape `matlab_dims`.
    ///
    /// Stores `data` as `uint8` values with `MATLAB_int_decode = 1` in MATLAB
    /// column-major order. Writes an empty marker through [`Self::write_empty`]
    /// when `data` is empty. Applies [`Options::compression`] to non-empty
    /// arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_logical(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        if data.is_empty() {
            return self.write_empty(name, MatClass::Logical, matlab_dims);
        }
        self.write_array_inner(
            name,
            MatClass::Logical,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_u8_data(data).with_shape(shape);
                ds.set_attr("MATLAB_int_decode", AttrValue::I32(1));
            },
        )
    }

    /// Writes `value` as a MATLAB `char` array (UTF-16 code units) named `name`.
    ///
    /// Stores UTF-16 `uint16` code units with `MATLAB_int_decode = 2`. Writes a
    /// `0x0` empty `char` marker when `value` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_char(&mut self, name: &str, value: &str) -> Result<&mut Self, MatError> {
        let units = utf16::encode_utf16(value);
        if units.is_empty() {
            return self.write_empty(name, MatClass::Char, &[0, 0]);
        }
        let n = units.len() as u64;
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_u16_data(&units).with_shape(&[n, 1]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(MatClass::Char.as_str().into()),
        );
        ds.set_attr("MATLAB_int_decode", AttrValue::I32(2));
        Ok(self)
    }

    /// Stages a dataset named `name` whose raw bytes are supplied on demand by
    /// `producer`.
    ///
    /// Partitions the dataset according to [`Blocking::plan`](crate::Blocking::plan)
    /// and invokes `producer` block by block during finalization. Writes an
    /// empty marker without calling `producer` when `matlab_dims` contains a
    /// zero dimension.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionUnsupportedForBlocks`] if
    ///   [`Options::compression`] is not [`Compression::None`].
    /// - Returns [`MatError::Hdf5`] wrapping
    ///   [`FormatError::ValueTooLargeForPlatform`] if the block layout overflows
    ///   `usize`.
    /// - Returns [`MatError::Format`] if `matlab_dims` exceeds 32 dimensions
    ///   ([`FormatError::DatasetRankUnsupported`]), contains an unlimited extent
    ///   ([`FormatError::DatasetDimensionUnlimited`]), or fails producer staging.
    /// - Returns [`MatError::Custom`] if `name` is invalid under
    ///   [`InvalidNamePolicy::Error`].
    pub fn write_blocks<T: BlockElement>(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        producer: Box<dyn DataProducer>,
    ) -> Result<&mut Self, MatError> {
        if self.options.compression != Compression::None {
            return Err(MatError::CompressionUnsupportedForBlocks);
        }

        let blocking =
            producer::plan_blocking(producer::total_elements(matlab_dims), T::ELEMENT_SIZE)?;
        let Some(block_elements) = NonZeroU64::new(blocking.block_elements) else {
            return self.write_empty(name, T::CLASS, matlab_dims);
        };

        let storage = dims::storage_dims_u64(matlab_dims);
        if storage.len() > usize::from(MAX_DATASET_RANK) {
            return Err(FormatError::DatasetRankUnsupported {
                rank: storage.len(),
                maximum: MAX_DATASET_RANK,
            }
            .into());
        }
        if let Some(dimension) = storage.iter().position(|&size| size == UNLIMITED_DIMENSION) {
            return Err(FormatError::DatasetDimensionUnlimited { dimension }.into());
        }

        let error = Arc::clone(&self.producer_error);
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_data_producer(
            T::datatype(),
            &storage,
            block_elements,
            Box::new(ProducerChunks { producer, error }),
        )?;
        if let Some(decode) = T::INT_DECODE {
            ds.set_attr("MATLAB_int_decode", AttrValue::I32(decode));
        }
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(T::CLASS.as_str().into()),
        );
        Ok(self)
    }

    /// Writes a MATLAB `string` object array (`mxOPAQUE_CLASS`) named `name`
    /// with MATLAB shape `matlab_dims`.
    ///
    /// Encodes `values` into an MCOS saveobj payload stored under `#refs#` and
    /// records the payload for `#subsystem#/MCOS` emission on finalization.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::Custom`] if the product of `matlab_dims` overflows
    ///   `usize`, does not equal `values.len()`, or if `name` is invalid under
    ///   [`InvalidNamePolicy::Error`].
    /// - Returns [`MatError::Hdf5`] wrapping
    ///   [`FormatError::ValueTooLargeForPlatform`] if the number of string
    ///   objects exceeds `u32::MAX`.
    pub fn write_string_object(
        &mut self,
        name: &str,
        values: &[String],
        matlab_dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        let payload = string_object::encode_string_saveobj_payload(values, matlab_dims)?;
        let payload_ref = self.alloc_ref_name();
        let payload_path = format!("{REFS_GROUP}/{payload_ref}");
        let payload_shape: [u64; 2] = [1, payload.len() as u64];
        {
            let refs = self.refs_mut();
            let ds = refs.create_dataset(&payload_ref);
            ds.set_attr("H5PATH", refs_h5path(&payload_ref));
            ds.with_u64_data(&payload).with_shape(&payload_shape);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(MatClass::UInt64.as_str().into()),
            );
        }

        self.string_object_payload_paths.push(payload_path);
        let object_id = u32::try_from(self.string_object_payload_paths.len())
            .ok()
            .ok_or_else(|| {
                MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
                    value: self.string_object_payload_paths.len() as u64,
                    target: "u32",
                }))
            })?;

        let metadata = string_object::create_string_object_metadata(object_id);
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_u32_data(&metadata)
            .with_shape(&[1, metadata.len() as u64]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(string_object::MATLAB_CLASS_STRING.into()),
        );
        ds.set_attr(
            "MATLAB_object_decode",
            AttrValue::I32(string_object::MATLAB_OBJECT_DECODE_OPAQUE),
        );
        Ok(self)
    }

    /// Writes an empty MATLAB array marker of `class` with MATLAB shape
    /// `matlab_dims`.
    ///
    /// Uses [`Options::empty_marker_encoding`] to store either `matlab_dims` as
    /// a `uint64` payload or a typed zero-element dataset, and sets
    /// `MATLAB_empty = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_empty(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        let target = self.resolve_target(name)?;
        let encoding = self.options.empty_marker_encoding;
        let ds = self.dataset_at_target(&target);
        emit_empty_storage(ds, encoding, class, matlab_dims);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(class.as_str().into()),
        );
        ds.set_attr("MATLAB_empty", AttrValue::U32(1));
        Ok(self)
    }

    /// Writes an empty `0x0` MATLAB `struct` array (`struct([])`) named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    pub fn write_empty_struct_array(&mut self, name: &str) -> Result<&mut Self, MatError> {
        self.write_empty(name, MatClass::Struct, &[0, 0])
    }

    /// Writes a MATLAB `struct` variable named `name`, populated by `fill`.
    ///
    /// Creates an HDF5 group with `MATLAB_class = "struct"` and a
    /// `MATLAB_fields` attribute listing the normalized field names in
    /// insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or any error returned by `fill`.
    pub fn struct_<F>(&mut self, name: &str, fill: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    {
        let (group_name, parent) = match self.next_target.take() {
            Some(t) => (t.ref_name, ParentKind::Refs),
            None => {
                if let Some(top) = self.open_structs.last_mut() {
                    let resolved = Self::normalize_name(
                        name,
                        &mut top.used_names,
                        self.options.invalid_name_policy,
                    )?;
                    top.fields.push(resolved.clone());
                    (resolved, ParentKind::StructAt(self.open_structs.len() - 1))
                } else {
                    let resolved = Self::normalize_name(
                        name,
                        &mut self.root_used_names,
                        self.options.invalid_name_policy,
                    )?;
                    (resolved, ParentKind::Root)
                }
            }
        };

        let mut group = self.file.create_group(&group_name);
        if matches!(parent, ParentKind::Refs) {
            group.set_attr("H5PATH", refs_h5path(&group_name));
        }
        self.open_structs.push(OpenStruct {
            group,
            used_names: HashSet::new(),
            fields: Vec::new(),
            parent,
        });

        let res = {
            let mut sw = StructWriter { mb: self };
            fill(&mut sw)
        };

        let close_res = self.close_struct();
        res?;
        close_res?;
        Ok(self)
    }

    /// Writes a MATLAB `cell` array named `name` with MATLAB shape
    /// `matlab_dims`, populated by `fill`.
    ///
    /// Stores each pushed element under `#refs#` and writes an HDF5
    /// object-reference dataset pointing to those elements. If `fill` pushes no
    /// elements, writes an empty `cell` marker.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or any error returned by `fill`.
    pub fn cell<F>(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        fill: F,
    ) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    {
        let parent_target = self.resolve_target(name)?;

        let mut paths: Vec<String> = Vec::new();
        let res = {
            let mut cw = CellWriter {
                mb: self,
                paths: &mut paths,
            };
            fill(&mut cw)
        };
        res?;

        let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let storage = dims::storage_dims_u64_into(matlab_dims, &mut storage_buf);
        if paths.is_empty() {
            let encoding = self.options.empty_marker_encoding;
            let ds = self.dataset_at_target(&parent_target);
            emit_empty_storage(ds, encoding, MatClass::Cell, matlab_dims);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(MatClass::Cell.as_str().into()),
            );
            ds.set_attr("MATLAB_empty", AttrValue::U32(1));
            return Ok(self);
        }

        let path_strs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let ds = self.dataset_at_target(&parent_target);
        ds.with_path_references(&path_strs).with_shape(storage);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(MatClass::Cell.as_str().into()),
        );
        Ok(self)
    }

    /// Finalizes the MAT file and returns its bytes.
    ///
    /// Emits `#subsystem#` and `#refs#` when needed, writes the 512-byte MAT
    /// v7.3 userblock header, and serializes the HDF5 file into memory.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionNeedsNewerFormat`] if compression is
    ///   enabled with `options.libver` older than [`LibVer::V110`].
    /// - Returns a [`DataProducer`] error or [`MatError::BlockSizeMismatch`] if
    ///   a block producer fails during serialization.
    /// - Returns [`MatError::Hdf5`] if HDF5 file emission fails.
    pub fn finish(mut self) -> Result<Vec<u8>, MatError> {
        self.finalize("finish")?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .finish()
            .map_err(|e| Self::attribute_failure(&stash, e))
    }

    /// Finalizes the MAT file and streams its bytes to `w`.
    ///
    /// Emits `#subsystem#` and `#refs#` when needed, writes the 512-byte MAT
    /// v7.3 userblock header, and writes the HDF5 file to `w`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::finish`], plus I/O errors from `w`.
    pub fn finish_to<W: Write>(mut self, w: W) -> Result<(), MatError> {
        self.finalize("finish_to")?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .finish_to(w)
            .map_err(|e| Self::attribute_failure(&stash, e))
    }

    /// Finalizes the MAT file and writes it to `path`.
    ///
    /// Emits `#subsystem#` and `#refs#` when needed, writes the 512-byte MAT
    /// v7.3 userblock header, and writes the HDF5 file to `path`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::finish`], plus filesystem I/O errors.
    pub fn write<P: AsRef<Path>>(mut self, path: P) -> Result<(), MatError> {
        self.finalize("write")?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .write(path)
            .map_err(|e| Self::attribute_failure(&stash, e))
    }

    /// Returns the writer [`Options`] for this builder.
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Returns the MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        dims::vector_dims(len, self.options.one_dimensional_mode)
    }

    /// Returns the MATLAB shape for `extents` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        dims::matrix_dims(extents, self.options.one_dimensional_mode)
    }

    fn refs_mut(&mut self) -> &mut GroupBuilder {
        if self.refs.is_none() {
            self.refs = Some(self.file.create_group(REFS_GROUP));
        }
        self.refs.as_mut().unwrap()
    }

    fn resolve_target(&mut self, raw_name: &str) -> Result<TargetForName, MatError> {
        if let Some(t) = self.next_target.take() {
            return Ok(TargetForName::Ref(t.ref_name));
        }
        if let Some(top) = self.open_structs.last_mut() {
            let name = Self::normalize_name(
                raw_name,
                &mut top.used_names,
                self.options.invalid_name_policy,
            )?;
            top.fields.push(name.clone());
            return Ok(TargetForName::Struct {
                name,
                index: self.open_structs.len() - 1,
            });
        }
        let name = Self::normalize_name(
            raw_name,
            &mut self.root_used_names,
            self.options.invalid_name_policy,
        )?;
        Ok(TargetForName::Root(name))
    }

    fn dataset_at_target<'a>(&'a mut self, target: &'a TargetForName) -> &'a mut DatasetBuilder {
        match target {
            TargetForName::Root(name) => self.file.create_dataset(name),
            TargetForName::Struct { name, index } => {
                self.open_structs[*index].group.create_dataset(name)
            }
            TargetForName::Ref(ref_name) => {
                let ds = self.refs_mut().create_dataset(ref_name);
                ds.set_attr("H5PATH", refs_h5path(ref_name));
                ds
            }
        }
    }

    fn write_scalar_inner<F>(
        &mut self,
        name: &str,
        class: MatClass,
        apply: F,
    ) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut DatasetBuilder),
    {
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        apply(ds);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(class.as_str().into()),
        );
        Ok(self)
    }

    fn write_array_inner<F>(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
        data_len: usize,
        apply: F,
    ) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut DatasetBuilder, &[u64]),
    {
        if data_len == 0 {
            return self.write_empty(name, class, matlab_dims);
        }
        let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let storage = dims::storage_dims_u64_into(matlab_dims, &mut storage_buf);
        let compression = self.options.compression;
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        apply(ds, storage);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(class.as_str().into()),
        );
        apply_deflate(ds, compression);
        Ok(self)
    }

    fn write_complex_of<T: ComplexComponent>(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
        data: &[(T, T)],
    ) -> Result<&mut Self, MatError> {
        let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let storage = dims::storage_dims_u64_into(matlab_dims, &mut storage_buf);
        let compression = self.options.compression;
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        let (datatype, raw) = encode_complex_pairs(data);
        ds.with_compound_data(datatype, raw, data.len() as u64)
            .with_shape(storage);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(class.as_str().into()),
        );
        if !data.is_empty() {
            apply_deflate(ds, compression);
        }
        Ok(self)
    }

    fn close_struct(&mut self) -> Result<(), MatError> {
        let mut s = self
            .open_structs
            .pop()
            .ok_or_else(|| MatError::Custom("close_struct called with no open struct".into()))?;
        s.group.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(MatClass::Struct.as_str().into()),
        );
        s.group
            .set_attr("MATLAB_fields", AttrValue::VarLenAsciiCharArray(s.fields));
        let finished = s.group.finish();
        match s.parent {
            ParentKind::Root => self.file.add_group(finished),
            ParentKind::StructAt(idx) => self.open_structs[idx].group.add_group(finished),
            ParentKind::Refs => self.refs_mut().add_group(finished),
        }
        Ok(())
    }

    fn finalize(&mut self, entry_point: &str) -> Result<(), MatError> {
        if self.options.compression != Compression::None && self.options.libver < LibVer::V110 {
            return Err(MatError::CompressionNeedsNewerFormat);
        }
        if !self.open_structs.is_empty() {
            return Err(MatError::Custom(format!(
                "MatBuilder::{entry_point} called with {} open structs",
                self.open_structs.len()
            )));
        }
        if self.next_target.is_some() {
            return Err(MatError::Custom(format!(
                "MatBuilder::{entry_point} called with a pending cell-element target"
            )));
        }

        if !self.string_object_payload_paths.is_empty() {
            self.emit_subsystem()?;
        }

        if let Some(refs) = self.refs.take() {
            self.file.add_group(refs.finish());
        }

        self.file
            .with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
        Ok(())
    }

    fn emit_subsystem(&mut self) -> Result<(), MatError> {
        let metadata = string_object::build_string_filewrapper_metadata(
            self.string_object_payload_paths.len(),
        );
        let metadata_ref = self.alloc_ref_name();
        let metadata_path = format!("{REFS_GROUP}/{metadata_ref}");
        let metadata_shape: [u64; 2] = [1, metadata.len() as u64];
        {
            let refs = self.refs_mut();
            let ds = refs.create_dataset(&metadata_ref);
            ds.set_attr("H5PATH", refs_h5path(&metadata_ref));
            ds.with_u8_data(&metadata).with_shape(&metadata_shape);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(MatClass::UInt8.as_str().into()),
            );
        }

        let canonical_ref = self.alloc_ref_name();
        let canonical_path = format!("{REFS_GROUP}/{canonical_ref}");
        self.write_subsystem_empty_marker(
            &canonical_ref,
            &[0, 0],
            "canonical empty",
            None,
            RefsH5Path::Omit,
        );

        let empty_a1 = self.alloc_ref_name();
        let empty_a1_path = format!("{REFS_GROUP}/{empty_a1}");
        self.write_subsystem_empty_marker(&empty_a1, &[1, 0], "struct", None, RefsH5Path::Own);

        let empty_a2 = self.alloc_ref_name();
        let empty_a2_path = format!("{REFS_GROUP}/{empty_a2}");
        self.write_subsystem_empty_marker(&empty_a2, &[1, 0], "struct", None, RefsH5Path::Own);

        let template_a = self.alloc_ref_name();
        let template_a_path = format!("{REFS_GROUP}/{template_a}");
        self.write_subsystem_reference_array(
            &template_a,
            &[2, 1],
            &[empty_a1_path.as_str(), empty_a2_path.as_str()],
            "cell",
        );

        let alias_ref = self.alloc_ref_name();
        let alias_path = format!("{REFS_GROUP}/{alias_ref}");
        {
            let refs = self.refs_mut();
            let ds = refs.create_dataset(&alias_ref);
            ds.set_attr("H5PATH", refs_h5path(&alias_ref));
            ds.with_i32_data(&[0i32, 0]).with_shape(&[1u64, 2]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(MatClass::Int32.as_str().into()),
            );
        }

        let empty_b1 = self.alloc_ref_name();
        let empty_b1_path = format!("{REFS_GROUP}/{empty_b1}");
        self.write_subsystem_empty_marker(&empty_b1, &[1, 0], "struct", None, RefsH5Path::Own);

        let empty_b2 = self.alloc_ref_name();
        let empty_b2_path = format!("{REFS_GROUP}/{empty_b2}");
        self.write_subsystem_empty_marker(&empty_b2, &[1, 0], "struct", None, RefsH5Path::Own);

        let template_b = self.alloc_ref_name();
        let template_b_path = format!("{REFS_GROUP}/{template_b}");
        self.write_subsystem_reference_array(
            &template_b,
            &[2, 1],
            &[empty_b1_path.as_str(), empty_b2_path.as_str()],
            "cell",
        );

        let mut paths: Vec<String> = Vec::with_capacity(5 + self.string_object_payload_paths.len());
        paths.push(metadata_path);
        paths.push(canonical_path);
        paths.extend(self.string_object_payload_paths.iter().cloned());
        paths.push(template_a_path);
        paths.push(alias_path);
        paths.push(template_b_path);

        let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let mut subsystem_group = self.file.create_group(SUBSYSTEM_GROUP);
        let ds = subsystem_group.create_dataset("MCOS");
        ds.with_path_references(&path_refs)
            .with_shape(&[1u64, paths.len() as u64]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(string_object::MATLAB_CLASS_FILEWRAPPER.into()),
        );
        ds.set_attr(
            "MATLAB_object_decode",
            AttrValue::I32(string_object::MATLAB_OBJECT_DECODE_OPAQUE),
        );
        self.file.add_group(subsystem_group.finish());
        Ok(())
    }

    fn write_subsystem_empty_marker(
        &mut self,
        ref_name: &str,
        matlab_dims: &[usize],
        class: &str,
        int_decode: Option<i32>,
        h5path: RefsH5Path,
    ) {
        let mut dim_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let n = matlab_dims.len();
        let refs = self.refs_mut();
        let ds = refs.create_dataset(ref_name);
        if h5path == RefsH5Path::Own {
            ds.set_attr("H5PATH", refs_h5path(ref_name));
        }
        if n > STORAGE_DIMS_BUF_LEN {
            let dim_data: Vec<u64> = matlab_dims.iter().map(|&d| d as u64).collect();
            ds.with_u64_data(&dim_data).with_shape(&[n as u64]);
        } else {
            for (slot, &d) in dim_buf[..n].iter_mut().zip(matlab_dims) {
                *slot = d as u64;
            }
            ds.with_u64_data(&dim_buf[..n]).with_shape(&[n as u64]);
        }
        ds.set_attr("MATLAB_class", AttrValue::AsciiString(class.into()));
        ds.set_attr("MATLAB_empty", AttrValue::U32(1));
        if let Some(d) = int_decode {
            ds.set_attr("MATLAB_int_decode", AttrValue::I32(d));
        }
    }

    fn write_subsystem_reference_array(
        &mut self,
        ref_name: &str,
        matlab_dims: &[usize],
        paths: &[&str],
        class: &str,
    ) {
        let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let storage = dims::storage_dims_u64_into(matlab_dims, &mut storage_buf);
        let refs = self.refs_mut();
        let ds = refs.create_dataset(ref_name);
        ds.set_attr("H5PATH", refs_h5path(ref_name));
        ds.with_path_references(paths).with_shape(storage);
        ds.set_attr("MATLAB_class", AttrValue::AsciiString(class.into()));
    }

    fn normalize_name(
        raw: &str,
        used: &mut HashSet<String>,
        policy: InvalidNamePolicy,
    ) -> Result<String, MatError> {
        let candidate = match policy {
            InvalidNamePolicy::Error => {
                if !identifier::is_valid_name(raw) {
                    return Err(MatError::Custom(format!("invalid MATLAB name: {raw}")));
                }
                raw.to_owned()
            }
            InvalidNamePolicy::Sanitize => identifier::sanitize_name(raw),
        };
        let unique = identifier::dedupe_name(candidate, used);
        used.insert(unique.clone());
        Ok(unique)
    }

    fn attribute_failure(stash: &Arc<Mutex<Option<MatError>>>, fallback: Hdf5Error) -> MatError {
        match stash.lock() {
            Ok(mut slot) => slot.take().unwrap_or(MatError::Hdf5(fallback)),
            Err(_) => MatError::Hdf5(fallback),
        }
    }
}

/// Writes fields into an open MATLAB `struct` created by [`MatBuilder::struct_`].
///
/// Field names are normalized and made unique according to
/// [`Options::invalid_name_policy`] and recorded in the struct's `MATLAB_fields`
/// attribute.
pub struct StructWriter<'a> {
    mb: &'a mut MatBuilder,
}

impl StructWriter<'_> {
    /// Returns the underlying [`MatBuilder`] for advanced writes such as
    /// [`MatBuilder::write_blocks`].
    ///
    /// Variables written through the returned builder are placed inside this
    /// struct until the [`MatBuilder::struct_`] closure returns.
    #[inline]
    pub fn builder(&mut self) -> &mut MatBuilder {
        self.mb
    }

    /// Writes a scalar MATLAB `logical` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_logical(&mut self, name: &str, value: bool) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_logical(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `double` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_f64(&mut self, name: &str, value: f64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_f64(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `single` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_f32(&mut self, name: &str, value: f32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_f32(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `int8` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_i8(&mut self, name: &str, value: i8) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i8(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `int16` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_i16(&mut self, name: &str, value: i16) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i16(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `int32` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_i32(&mut self, name: &str, value: i32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i32(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `int64` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_i64(&mut self, name: &str, value: i64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i64(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `uint8` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_u8(&mut self, name: &str, value: u8) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u8(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `uint16` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_u16(&mut self, name: &str, value: u16) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u16(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `uint32` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_u32(&mut self, name: &str, value: u32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u32(name, value)?;
        Ok(self)
    }

    /// Writes a scalar MATLAB `uint64` (`1x1`) field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_scalar_u64(&mut self, name: &str, value: u64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u64(name, value)?;
        Ok(self)
    }

    /// Writes a MATLAB `double` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_f64(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[f64],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_f64(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `single` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_f32(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[f32],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_f32(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `int8` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_i8(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[i8],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_i8(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `int16` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_i16(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[i16],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_i16(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `int32` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_i32(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[i32],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_i32(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `int64` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_i64(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[i64],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_i64(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `uint8` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_u8(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_u8(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `uint16` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_u16(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[u16],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_u16(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `uint32` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_u32(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[u32],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_u32(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `uint64` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_u64(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[u64],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_u64(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `logical` array field named `name` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_logical(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_logical(name, dims, data)?;
        Ok(self)
    }

    /// Writes a MATLAB `char` array field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_char(&mut self, name: &str, value: &str) -> Result<&mut Self, MatError> {
        self.mb.write_char(name, value)?;
        Ok(self)
    }

    /// Writes a MATLAB `string` object array field named `name` with MATLAB
    /// shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`MatBuilder::write_string_object`].
    #[inline]
    pub fn write_string_object(
        &mut self,
        name: &str,
        values: &[String],
        dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_string_object(name, values, dims)?;
        Ok(self)
    }

    /// Writes an empty MATLAB array marker field of `class` with MATLAB shape
    /// `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_empty(
        &mut self,
        name: &str,
        class: MatClass,
        dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        self.mb.write_empty(name, class, dims)?;
        Ok(self)
    }

    /// Writes an empty `0x0` MATLAB `struct` array field named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`].
    #[inline]
    pub fn write_empty_struct_array(&mut self, name: &str) -> Result<&mut Self, MatError> {
        self.mb.write_empty_struct_array(name)?;
        Ok(self)
    }

    /// Writes a nested MATLAB `struct` field named `name`, populated by `fill`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or any error returned by `fill`.
    pub fn struct_<F>(&mut self, name: &str, fill: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    {
        self.mb.struct_(name, fill)?;
        Ok(self)
    }

    /// Writes a MATLAB `cell` array field named `name` with MATLAB shape `dims`,
    /// populated by `fill`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or any error returned by `fill`.
    pub fn cell<F>(&mut self, name: &str, dims: &[usize], fill: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    {
        self.mb.cell(name, dims, fill)?;
        Ok(self)
    }

    /// Returns the MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        self.mb.vector_dims(len)
    }

    /// Returns the MATLAB shape for `extents` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        self.mb.matrix_dims(extents)
    }

    /// Returns the writer [`Options`] for the enclosing builder.
    #[inline]
    pub fn options(&self) -> &Options {
        self.mb.options()
    }

    /// Returns the configured [`StringClass`] from [`Options::string_class`].
    #[inline]
    pub fn string_class(&self) -> StringClass {
        self.options().string_class
    }
}

/// Appends elements into an open MATLAB `cell` array created by [`MatBuilder::cell`].
///
/// Each pushed element is stored under `#refs#` and referenced in order by the
/// parent cell array.
pub struct CellWriter<'a> {
    mb: &'a mut MatBuilder,
    paths: &'a mut Vec<String>,
}

impl CellWriter<'_> {
    /// Appends a scalar MATLAB `logical` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_logical(&mut self, value: bool) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_logical(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `double` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_f64(&mut self, value: f64) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_f64(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `single` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_f32(&mut self, value: f32) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_f32(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `uint8` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_u8(&mut self, value: u8) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_u8(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `uint16` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_u16(&mut self, value: u16) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_u16(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `uint32` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_u32(&mut self, value: u32) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_u32(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `uint64` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_u64(&mut self, value: u64) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_u64(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `int8` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_i8(&mut self, value: i8) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_i8(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `int16` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_i16(&mut self, value: i16) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_i16(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `int32` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_i32(&mut self, value: i32) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_i32(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar MATLAB `int64` (`1x1`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_scalar_i64(&mut self, value: i64) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_scalar_i64(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a scalar (`1x1`) MATLAB `string` object element.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Hdf5`] wrapping
    /// [`FormatError::ValueTooLargeForPlatform`] if the number of string
    /// objects exceeds `u32::MAX`.
    pub fn push_string(&mut self, value: &str) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb
            .write_string_object(&r, &[value.to_owned()], &[1, 1])?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `char` array element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_char(&mut self, value: &str) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_char(&r, value)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `double` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_f64(&mut self, dims: &[usize], data: &[f64]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_f64(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `single` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_f32(&mut self, dims: &[usize], data: &[f32]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_f32(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `int8` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_i8(&mut self, dims: &[usize], data: &[i8]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_i8(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `int16` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_i16(&mut self, dims: &[usize], data: &[i16]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_i16(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `int32` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_i32(&mut self, dims: &[usize], data: &[i32]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_i32(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `int64` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_i64(&mut self, dims: &[usize], data: &[i64]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_i64(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `uint8` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_u8(&mut self, dims: &[usize], data: &[u8]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_u8(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `uint16` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_u16(&mut self, dims: &[usize], data: &[u16]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_u16(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `uint32` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_u32(&mut self, dims: &[usize], data: &[u32]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_u32(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `uint64` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_u64(&mut self, dims: &[usize], data: &[u64]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_u64(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `logical` array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_logical(&mut self, dims: &[usize], data: &[u8]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_logical(&r, dims, data)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a MATLAB `string` object array element with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`MatBuilder::write_string_object`].
    pub fn push_string_object(
        &mut self,
        values: &[String],
        dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_string_object(&r, values, dims)?;
        self.record(r);
        Ok(self)
    }

    /// Appends an empty MATLAB array marker of `class` with MATLAB shape `dims`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_empty(&mut self, class: MatClass, dims: &[usize]) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_empty(&r, class, dims)?;
        self.record(r);
        Ok(self)
    }

    /// Appends an empty `0x0` MATLAB `struct` array (`struct([])`) element.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
    pub fn push_empty_struct_array(&mut self) -> Result<&mut Self, MatError> {
        let r = self.arm();
        self.mb.write_empty_struct_array(&r)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a nested MATLAB `struct` element populated by `fill`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] produced by `fill`.
    pub fn push_struct<F>(&mut self, fill: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    {
        let r = self.arm();
        self.mb.struct_(&r, fill)?;
        self.record(r);
        Ok(self)
    }

    /// Appends a nested MATLAB `cell` array element with MATLAB shape `dims`,
    /// populated by `fill`.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] produced by `fill`.
    pub fn push_cell<F>(&mut self, dims: &[usize], fill: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    {
        let r = self.arm();
        self.mb.cell(&r, dims, fill)?;
        self.record(r);
        Ok(self)
    }

    /// Appends an existing HDF5 object `path` to the cell array's reference list.
    pub fn push_path(&mut self, path: String) -> &mut Self {
        self.paths.push(path);
        self
    }

    /// Allocates a `#refs#` target and invokes `build` with the [`MatBuilder`]
    /// to populate it.
    ///
    /// The first variable written inside `build` is placed at the allocated
    /// `#refs#` path and recorded in the cell array.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] produced by `build`.
    pub fn push_with<F>(&mut self, build: F) -> Result<&mut Self, MatError>
    where
        F: FnOnce(&mut MatBuilder) -> Result<(), MatError>,
    {
        let r = self.arm();
        let res = build(self.mb);
        self.record(r);
        res?;
        Ok(self)
    }

    /// Returns the writer [`Options`] for the enclosing builder.
    #[inline]
    pub fn options(&self) -> &Options {
        self.mb.options()
    }

    /// Returns the MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        self.mb.vector_dims(len)
    }

    /// Returns the MATLAB shape for `extents` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        self.mb.matrix_dims(extents)
    }

    fn arm(&mut self) -> String {
        let ref_name = self.mb.alloc_ref_name();
        self.mb.next_target = Some(NextTarget {
            ref_name: ref_name.clone(),
        });
        ref_name
    }

    fn record(&mut self, ref_name: String) {
        self.mb.next_target = None;
        self.paths.push(format!("{REFS_GROUP}/{ref_name}"));
    }
}

macro_rules! complex_writers {
    ($($write:ident / $push:ident => $ty:ty, $class:ident),* $(,)?) => {
        impl MatBuilder {
            $(
                #[doc = concat!("Writes a complex array of `", stringify!($ty), "` `(real, imag)` pairs named `name` with MATLAB shape `matlab_dims`.")]
                ///
                /// Stores each pair as a compound HDF5 element with `"real"` and
                /// `"imag"` fields in MATLAB column-major order. Applies
                /// [`Options::compression`] to non-empty arrays.
                ///
                /// # Errors
                ///
                /// Returns [`MatError::Custom`] if `name` is invalid under
                /// [`InvalidNamePolicy::Error`].
                pub fn $write(
                    &mut self,
                    name: &str,
                    matlab_dims: &[usize],
                    data: &[($ty, $ty)],
                ) -> Result<&mut Self, MatError> {
                    self.write_complex_of(name, MatClass::$class, matlab_dims, data)
                }
            )*
        }

        impl StructWriter<'_> {
            $(
                #[doc = concat!("Writes a complex `", stringify!($ty), "` array field named `name` with MATLAB shape `dims`.")]
                ///
                /// # Errors
                ///
                /// Returns [`MatError::Custom`] if `name` is invalid under
                /// [`InvalidNamePolicy::Error`].
                #[inline]
                pub fn $write(
                    &mut self,
                    name: &str,
                    dims: &[usize],
                    data: &[($ty, $ty)],
                ) -> Result<&mut Self, MatError> {
                    self.mb.$write(name, dims, data)?;
                    Ok(self)
                }
            )*
        }

        impl CellWriter<'_> {
            $(
                #[doc = concat!("Appends a complex `", stringify!($ty), "` array element with MATLAB shape `dims`.")]
                ///
                /// # Errors
                ///
                /// Returns any [`MatError`] reported by the underlying [`MatBuilder`] write.
                pub fn $push(
                    &mut self,
                    dims: &[usize],
                    data: &[($ty, $ty)],
                ) -> Result<&mut Self, MatError> {
                    let r = self.arm();
                    self.mb.$write(&r, dims, data)?;
                    self.record(r);
                    Ok(self)
                }
            )*
        }
    };
}

complex_writers! {
    write_complex_f64 / push_complex_f64 => f64, Double,
    write_complex_f32 / push_complex_f32 => f32, Single,
    write_complex_i64 / push_complex_i64 => i64, Int64,
    write_complex_i32 / push_complex_i32 => i32, Int32,
    write_complex_i16 / push_complex_i16 => i16, Int16,
    write_complex_i8 / push_complex_i8 => i8, Int8,
    write_complex_u64 / push_complex_u64 => u64, UInt64,
    write_complex_u32 / push_complex_u32 => u32, UInt32,
    write_complex_u16 / push_complex_u16 => u16, UInt16,
    write_complex_u8 / push_complex_u8 => u8, UInt8,
}

struct OpenStruct {
    group: GroupBuilder,
    used_names: HashSet<String>,
    fields: Vec<String>,
    parent: ParentKind,
}

enum ParentKind {
    Root,
    StructAt(usize),
    Refs,
}

struct NextTarget {
    ref_name: String,
}

enum TargetForName {
    Root(String),
    Struct { name: String, index: usize },
    Ref(String),
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum RefsH5Path {
    Own,
    Omit,
}

pub(crate) trait ComplexComponent: Copy {
    fn datatype() -> Datatype;
    fn append_le_bytes(self, output: &mut Vec<u8>);
    #[cfg(feature = "serde")]
    fn decode_le(bytes: &[u8]) -> Result<Self, FormatError>;
}

macro_rules! complex_components {
    ($($ty:ty => $make:path),* $(,)?) => {
        $(
            impl ComplexComponent for $ty {
                fn datatype() -> Datatype {
                    $make()
                }

                fn append_le_bytes(self, output: &mut Vec<u8>) {
                    output.extend_from_slice(&self.to_le_bytes());
                }

                #[cfg(feature = "serde")]
                fn decode_le(bytes: &[u8]) -> Result<Self, FormatError> {
                    let array = bytes.try_into().map_err(|_error| FormatError::DataSizeMismatch {
                        expected: mem::size_of::<Self>(),
                        actual: bytes.len(),
                    })?;
                    Ok(Self::from_le_bytes(array))
                }
            }
        )*
    };
}

complex_components! {
    f64 => hdf5_pure::make_f64_type,
    f32 => hdf5_pure::make_f32_type,
    i8  => hdf5_pure::make_i8_type,
    i16 => hdf5_pure::make_i16_type,
    i32 => hdf5_pure::make_i32_type,
    i64 => hdf5_pure::make_i64_type,
    u8  => hdf5_pure::make_u8_type,
    u16 => hdf5_pure::make_u16_type,
    u32 => hdf5_pure::make_u32_type,
    u64 => hdf5_pure::make_u64_type,
}

pub(crate) fn encode_complex_pairs<T: ComplexComponent>(data: &[(T, T)]) -> (Datatype, Vec<u8>) {
    let component = T::datatype();
    let datatype = CompoundTypeBuilder::new()
        .field("real", component.clone())
        .field("imag", component)
        .build()
        .expect("two fields of a nonzero-width component");
    let mut raw = Vec::with_capacity(mem::size_of_val(data));
    for &(re, im) in data {
        re.append_le_bytes(&mut raw);
        im.append_le_bytes(&mut raw);
    }
    (datatype, raw)
}

pub(crate) fn refs_h5path(ref_name: &str) -> AttrValue {
    AttrValue::AsciiString(format!("/{REFS_GROUP}/{ref_name}"))
}

fn apply_deflate(ds: &mut DatasetBuilder, compression: Compression) {
    if let Compression::Deflate { level, shuffle } = compression {
        if shuffle {
            ds.with_shuffle();
        }
        ds.with_deflate(level);
    }
}

pub(crate) fn emit_empty_storage(
    ds: &mut DatasetBuilder,
    encoding: EmptyMarkerEncoding,
    class: MatClass,
    matlab_dims: &[usize],
) {
    match encoding {
        EmptyMarkerEncoding::ZeroElement => {
            let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
            let shape = dims::storage_dims_u64_into(matlab_dims, &mut storage_buf);
            emit_zero_element(ds, class, shape);
        }
        EmptyMarkerEncoding::DataAsDims => {
            if matlab_dims.len() > STORAGE_DIMS_BUF_LEN {
                let dim_data: Vec<u64> = matlab_dims.iter().map(|&d| d as u64).collect();
                ds.with_u64_data(&dim_data)
                    .with_shape(&[dim_data.len() as u64]);
            } else {
                let mut dim_buf = [0u64; STORAGE_DIMS_BUF_LEN];
                let n = matlab_dims.len();
                for (slot, &d) in dim_buf[..n].iter_mut().zip(matlab_dims) {
                    *slot = d as u64;
                }
                ds.with_u64_data(&dim_buf[..n]).with_shape(&[n as u64]);
            }
        }
    }
}

fn emit_zero_element(ds: &mut DatasetBuilder, class: MatClass, shape: &[u64]) {
    match class {
        MatClass::Double => {
            ds.with_f64_data(&[]).with_shape(shape);
        }
        MatClass::Single => {
            ds.with_f32_data(&[]).with_shape(shape);
        }
        MatClass::Int8 => {
            ds.with_i8_data(&[]).with_shape(shape);
        }
        MatClass::Int16 => {
            ds.with_i16_data(&[]).with_shape(shape);
        }
        MatClass::Int32 => {
            ds.with_i32_data(&[]).with_shape(shape);
        }
        MatClass::Int64 => {
            ds.with_i64_data(&[]).with_shape(shape);
        }
        MatClass::UInt8 | MatClass::Logical => {
            ds.with_u8_data(&[]).with_shape(shape);
        }
        MatClass::UInt16 | MatClass::Char => {
            ds.with_u16_data(&[]).with_shape(shape);
        }
        MatClass::UInt32 => {
            ds.with_u32_data(&[]).with_shape(shape);
        }
        MatClass::UInt64 | MatClass::Cell | MatClass::Struct => {
            ds.with_u64_data(&[]).with_shape(shape);
        }
    }
}

pub(crate) const REFS_GROUP: &str = "#refs#";
const SUBSYSTEM_GROUP: &str = "#subsystem#";

// `H5Screate_simple` uses `H5S_MAX_RANK` for this bound (`H5S.c`, HDF5 1.14.6).
const MAX_DATASET_RANK: u8 = 32;

// `H5Screate_simple` rejects this value in current dimensions (`H5S.c`, HDF5 1.14.6).
const UNLIMITED_DIMENSION: u64 = u64::MAX;

#[cfg(test)]
mod tests {
    use core::fmt;
    use std::error::Error as StdError;

    use hdf5_pure::{AttrValue as ReaderAttr, File};

    use super::*;

    fn read_class(file: &File, ds_path: &str) -> String {
        let ds = file.dataset(ds_path).unwrap();
        let attrs = ds.attrs().unwrap();
        match &attrs["MATLAB_class"] {
            ReaderAttr::AsciiString(s) | ReaderAttr::String(s) => s.clone(),
            other => panic!("unexpected class: {other:?}"),
        }
    }

    #[test]
    fn scalar_f64_at_root() {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_scalar_f64("x", 1.5).unwrap();
        let bytes = mb.finish().unwrap();

        let file = File::from_bytes(bytes).unwrap();
        let ds = file.dataset("x").unwrap();
        assert_eq!(ds.read_f64().unwrap(), vec![1.5]);
        assert_eq!(read_class(&file, "x"), "double");
    }

    #[test]
    fn nested_struct_writes_fields() {
        let mut mb = MatBuilder::new(Options::default());
        mb.struct_("payload", |s| {
            s.write_scalar_u32("answer", 7)?;
            s.write_char("label", "hello")?;
            Ok(())
        })
        .unwrap();
        let bytes = mb.finish().unwrap();

        let file = File::from_bytes(bytes).unwrap();
        let group = file.group("payload").unwrap();
        let attrs = group.attrs().unwrap();
        let class = match &attrs["MATLAB_class"] {
            ReaderAttr::AsciiString(s) | ReaderAttr::String(s) => s.clone(),
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(class, "struct");
        assert_eq!(read_class(&file, "payload/answer"), "uint32");
    }

    #[test]
    fn cell_with_two_refs() {
        let mut mb = MatBuilder::new(Options::default());
        mb.cell("c", &[2, 1], |cw| {
            cw.push_scalar_u8(1)?;
            cw.push_scalar_u8(2)?;
            Ok(())
        })
        .unwrap();
        let bytes = mb.finish().unwrap();

        let file = File::from_bytes(bytes).unwrap();
        assert_eq!(read_class(&file, "c"), "cell");
        assert_eq!(read_class(&file, "#refs#/ref_0000000000000000"), "uint8");
        assert_eq!(read_class(&file, "#refs#/ref_0000000000000001"), "uint8");
    }

    #[derive(Debug, PartialEq)]
    struct EmbedderError(u32);

    impl fmt::Display for EmbedderError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "embedder failed with code {}", self.0)
        }
    }

    impl StdError for EmbedderError {}

    #[test]
    fn caller_error_crosses_closure_boundary_whole() {
        let mut mb = MatBuilder::new(Options::default());
        let err = mb
            .cell("c", &[1, 1], |cw| {
                cw.push_with(|_| Err(MatError::from_source(EmbedderError(7))))?;
                Ok(())
            })
            .err()
            .expect("the closure failed");

        assert_eq!(err.to_string(), "embedder failed with code 7");
        assert_eq!(
            err.source().unwrap().downcast_ref::<EmbedderError>(),
            Some(&EmbedderError(7))
        );
    }
}

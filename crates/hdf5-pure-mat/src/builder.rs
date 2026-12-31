//! Builders for creating MATLAB v7.3 (`.mat`) files, structs, and cell arrays.
//!
//! [`MatBuilder`] writes variables at the root group, nested structs through [`StructWriter`], and
//! heterogeneous cell arrays through [`CellWriter`]. Array writers take MATLAB dimensions in
//! column-major order and store reversed HDF5 dimensions in row-major order.

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;
#[cfg(feature = "std")]
use std::io::Write;
#[cfg(feature = "fs")]
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::__private::FileBuilderExt as _;
use hdf5_pure_engine::__private::type_builders::GroupBuilderExt as _;
use hdf5_pure_engine::DatasetBuilder;
use hdf5_pure_engine::Error as Hdf5Error;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::GroupBuilder;
use hdf5_pure_engine::LibVer;

use crate::class::MatClass;
use crate::dims::{self, STORAGE_DIMS_BUF_LEN};
use crate::error::MatError;
use crate::identifier;
use crate::options::{Compression, EmptyMarkerEncoding, InvalidNamePolicy, Options, StringClass};
use crate::producer::{self, BlockElement, DataProducer, ProducerChunks, ProducerErrorSlot};
use crate::string_object;
use crate::userblock;
use crate::utf16;

/// Builder for creating a MATLAB v7.3 (`.mat`) file.
///
/// Writes numeric, logical, character, MATLAB `string`, complex, empty, struct, cell, and
/// producer-backed datasets using MAT v7.3 HDF5 conventions. Array writers take dimensions in
/// MATLAB's column-major order and store reversed dimensions in HDF5 row-major order. Finalizing
/// the builder emits `#refs#` and `#subsystem#/MCOS` when needed and writes the 512-byte MAT v7.3
/// userblock header.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::{MatBuilder, Options, userblock};
///
/// let mut builder = MatBuilder::new(Options::default());
/// builder.write_scalar_f64("gain", 2.5)?;
/// builder.write_i32("matrix", &[2, 3], &[1, 2, 3, 4, 5, 6])?;
/// builder.struct_("meta", |s| {
///     s.write_char("label", "run1")?;
///     Ok(())
/// })?;
///
/// let bytes = builder.finish()?;
/// userblock::verify_header(&bytes)?;
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("gain")?.read::<f64>()?, vec![2.5]);
/// assert_eq!(file.dataset("matrix")?.shape()?, vec![3, 2]);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
pub struct MatBuilder {
    file: FileBuilder,
    options: Options,
    refs: Option<GroupBuilder>,
    next_ref_id: u64,
    string_object_payload_paths: Vec<String>,
    root_used_names: BTreeSet<String>,
    open_structs: Vec<OpenStruct>,
    next_target: Option<NextTarget>,
    producer_error: Arc<ProducerErrorSlot>,
}

impl MatBuilder {
    /// Creates a MAT v7.3 file builder configured with `options`.
    ///
    /// Reserves a 512-byte userblock and sets both HDF5 library-version bounds to
    /// [`Options::libver`].
    pub fn new(options: Options) -> Self {
        let mut file = FileBuilder::new();
        file.with_userblock(UserblockSize::MIN);
        file.with_libver_bounds(options.libver(), options.libver());
        Self {
            file,
            options,
            refs: None,
            next_ref_id: 0,
            string_object_payload_paths: Vec::new(),
            root_used_names: BTreeSet::new(),
            open_structs: Vec::new(),
            next_target: None,
            producer_error: Arc::new(ProducerErrorSlot::new()),
        }
    }

    /// Allocates the next unique entry name (`ref_{:016x}`) for objects under `#refs#`.
    pub fn alloc_ref_name(&mut self) -> String {
        let name = format!("ref_{:016x}", self.next_ref_id);
        self.next_ref_id += 1;
        name
    }

    /// Writes a `1x1` MATLAB `logical` scalar under `name`.
    ///
    /// Stores `value` as a `uint8` (`0` or `1`) with `MATLAB_class = "logical"` and
    /// `MATLAB_int_decode = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_logical(&mut self, name: &str, value: bool) -> Result<&mut Self, MatError> {
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_data(&[u8::from(value)]).with_shape(&[1, 1]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(MatClass::Logical.as_str())),
        );
        ds.set_attr("MATLAB_int_decode", AttrValue::I32(1));
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `double` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_f64(&mut self, name: &str, value: f64) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Double, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `single` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_f32(&mut self, name: &str, value: f32) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Single, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `int8` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_i8(&mut self, name: &str, value: i8) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Int8, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `int16` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_i16(&mut self, name: &str, value: i16) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Int16, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `int32` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_i32(&mut self, name: &str, value: i32) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Int32, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `int64` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_i64(&mut self, name: &str, value: i64) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::Int64, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `uint8` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_u8(&mut self, name: &str, value: u8) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::UInt8, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `uint16` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_u16(&mut self, name: &str, value: u16) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::UInt16, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `uint32` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_u32(&mut self, name: &str, value: u32) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::UInt32, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a `1x1` MATLAB `uint64` scalar under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_scalar_u64(&mut self, name: &str, value: u64) -> Result<&mut Self, MatError> {
        self.write_scalar_dataset(name, MatClass::UInt64, |ds| {
            ds.with_data(&[value]).with_shape(&[1, 1]);
        })
    }

    /// Writes a MATLAB `double` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_f64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[f64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Double,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `single` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_f32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[f32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Single,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int8` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_i8(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i8],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Int8,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int16` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_i16(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i16],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Int16,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int32` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_i32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Int32,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `int64` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_i64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[i64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::Int64,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint8` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_u8(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::UInt8,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint16` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_u16(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u16],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::UInt16,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint32` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_u32(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u32],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::UInt32,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `uint64` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` in MATLAB's column-major linear order and reverses `matlab_dims` for HDF5
    /// row-major storage. Delegates to [`write_empty`](Self::write_empty) when `data` is empty,
    /// and applies [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_u64(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u64],
    ) -> Result<&mut Self, MatError> {
        self.write_array_dataset(
            name,
            MatClass::UInt64,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
            },
        )
    }

    /// Writes a MATLAB `logical` array under `name` with MATLAB dimensions `matlab_dims`.
    ///
    /// Writes `data` bytes in MATLAB's column-major linear order with `MATLAB_int_decode = 1`,
    /// reversing `matlab_dims` for HDF5 row-major storage. Delegates to
    /// [`write_empty`](Self::write_empty) when `data` is empty, and applies
    /// [`Options::compression`] to non-empty arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_logical(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        data: &[u8],
    ) -> Result<&mut Self, MatError> {
        if data.is_empty() {
            return self.write_empty(name, MatClass::Logical, matlab_dims);
        }
        self.write_array_dataset(
            name,
            MatClass::Logical,
            matlab_dims,
            data.len(),
            |ds, shape| {
                ds.with_data(data).with_shape(shape);
                ds.set_attr("MATLAB_int_decode", AttrValue::I32(1));
            },
        )
    }

    /// Writes a MATLAB UTF-16 `char` dataset under `name`.
    ///
    /// Encodes `value` into UTF-16 code units stored with HDF5 shape `[units.len(), 1]`,
    /// `MATLAB_class = "char"`, and `MATLAB_int_decode = 2`. Writes a `[0, 0]` empty `char` marker
    /// via [`write_empty`](Self::write_empty) when `value` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_char(&mut self, name: &str, value: &str) -> Result<&mut Self, MatError> {
        let units = utf16::encode_utf16(value);
        if units.is_empty() {
            return self.write_empty(name, MatClass::Char, &[0, 0]);
        }
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_data(&units).with_shape(&[units.len() as u64, 1]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(MatClass::Char.as_str())),
        );
        ds.set_attr("MATLAB_int_decode", AttrValue::I32(2));
        Ok(self)
    }

    /// Stages an uncompressed contiguous dataset under `name` whose element bytes are generated on
    /// demand by `producer`.
    ///
    /// Computes the block partition with [`Blocking::plan`](crate::Blocking::plan) and invokes
    /// `producer` once per block in ascending index order during finalization. When `matlab_dims`
    /// has zero elements, writes an empty array marker via [`write_empty`](Self::write_empty)
    /// without invoking `producer`.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionUnsupportedForBlocks`] if [`Options::compression`] is not
    ///   [`Compression::None`].
    /// - Returns [`MatError::Hdf5`] containing [`FormatError::ValueTooLargeForPlatform`] if the
    ///   dataset or block byte length exceeds [`usize::MAX`].
    /// - Returns [`MatError::Format`] if `matlab_dims` exceeds 32 dimensions, has a dimension
    ///   equal to [`u64::MAX`], or overflows the dataset byte length.
    /// - Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    ///   collision resolution exceeds its attempt limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// use hdf5_pure_mat::{Block, DataProducer, MatBuilder, MatError, Options};
    ///
    /// struct ConstantProducer(i32);
    ///
    /// impl DataProducer for ConstantProducer {
    ///     fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
    ///         for _ in 0..block.elements {
    ///             out.extend_from_slice(&self.0.to_le_bytes());
    ///         }
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut builder = MatBuilder::new(Options::default());
    /// builder.write_blocks::<i32>("filled", &[2, 2], Box::new(ConstantProducer(7)))?;
    /// let bytes = builder.finish()?;
    ///
    /// let file = File::from_bytes(bytes)?;
    /// assert_eq!(file.dataset("filled")?.read::<i32>()?, vec![7, 7, 7, 7]);
    /// # Ok::<(), MatError>(())
    /// ```
    pub fn write_blocks<T: BlockElement>(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        producer: Box<dyn DataProducer>,
    ) -> Result<&mut Self, MatError> {
        if self.options.compression() != Compression::None {
            return Err(MatError::CompressionUnsupportedForBlocks);
        }

        let blocking =
            producer::plan_blocking(producer::total_elements(matlab_dims), T::ELEMENT_SIZE)?;
        let Some(block_elements) = NonZeroU64::new(blocking.block_elements) else {
            return self.write_empty(name, T::CLASS, matlab_dims);
        };

        let storage = dims::storage_dims_u64(matlab_dims);
        require_supported_produced_shape(&storage, T::ELEMENT_SIZE)?;
        let error = Arc::clone(&self.producer_error);
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.with_data_producer(
            T::datatype(),
            &storage,
            block_elements,
            Box::new(ProducerChunks { producer, error }),
        );
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(T::CLASS.as_str())),
        );
        if let Some(decode) = T::INT_DECODE {
            ds.set_attr("MATLAB_int_decode", AttrValue::I32(decode));
        }
        Ok(self)
    }

    /// Writes a MATLAB `string` object array under `name` using MCOS metadata.
    ///
    /// Stores the `saveobj` payload under `#refs#`, writes the `uint32` metadata header with
    /// `MATLAB_class = "string"` and `MATLAB_object_decode = 3`, and registers the payload so
    /// finalization emits `#subsystem#/MCOS`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if the object count exceeds [`u32::MAX`], the product of
    /// `matlab_dims` overflows `usize` or does not equal `values.len()`, `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or collision resolution exceeds its attempt limit.
    pub fn write_string_object(
        &mut self,
        name: &str,
        values: &[String],
        matlab_dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        let object_id = self
            .string_object_payload_paths
            .len()
            .checked_add(1)
            .and_then(|count| u32::try_from(count).ok())
            .ok_or_else(|| {
                MatError::Custom(String::from(
                    "string object count exceeds the u32 MCOS object-id limit",
                ))
            })?;
        let payload = string_object::encode_string_saveobj_payload(values, matlab_dims)?;
        let target = self.resolve_target(name)?;

        let payload_ref = self.alloc_ref_name();
        let payload_path = format!("{REFS_GROUP}/{payload_ref}");
        let payload_shape = [1u64, payload.len() as u64];
        {
            let refs = self.refs_mut();
            let ds = refs.create_dataset(&payload_ref);
            ds.set_attr("H5PATH", refs_h5path(&payload_ref));
            ds.with_data(&payload).with_shape(&payload_shape);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from(MatClass::UInt64.as_str())),
            );
        }

        self.string_object_payload_paths.push(payload_path);

        let metadata = string_object::create_string_object_metadata(object_id);
        let ds = self.dataset_at_target(&target);
        ds.with_data(&metadata)
            .with_shape(&[1, metadata.len() as u64]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(string_object::MATLAB_CLASS_STRING)),
        );
        ds.set_attr(
            "MATLAB_object_decode",
            AttrValue::I32(string_object::MATLAB_OBJECT_DECODE_OPAQUE),
        );
        Ok(self)
    }

    /// Writes an empty MATLAB array marker (`MATLAB_empty = 1`) for `class` and `matlab_dims`
    /// under `name`.
    ///
    /// Uses [`Options::empty_marker_encoding`] to store either a `uint64` dimension vector
    /// ([`EmptyMarkerEncoding::DataAsDims`]) or a zero-element typed dataset
    /// ([`EmptyMarkerEncoding::ZeroElement`]).
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_empty(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        let target = self.resolve_target(name)?;
        let encoding = self.options.empty_marker_encoding();
        let ds = self.dataset_at_target(&target);
        emit_empty_storage(ds, encoding, class, matlab_dims);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(class.as_str())),
        );
        ds.set_attr("MATLAB_empty", AttrValue::U32(1));
        Ok(self)
    }

    /// Writes an empty `0x0` MATLAB struct array (`struct([])`) under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    pub fn write_empty_struct_array(&mut self, name: &str) -> Result<&mut Self, MatError> {
        self.write_empty(name, MatClass::Struct, &[0, 0])
    }

    /// Writes a MATLAB `struct` group under `name`, populated by `fill`.
    ///
    /// Records every field written inside `fill` in the group's `MATLAB_fields` attribute and sets
    /// `MATLAB_class = "struct"`. Closes the struct group before returning even if `fill` returns
    /// an error.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit, or returns any error from `fill`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// use hdf5_pure_mat::{MatBuilder, Options};
    ///
    /// let mut builder = MatBuilder::new(Options::default());
    /// builder.struct_("config", |s| {
    ///     s.write_scalar_u32("version", 2)?;
    ///     s.write_char("name", "sensor")?;
    ///     Ok(())
    /// })?;
    ///
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("config/version")?.read::<u32>()?, vec![2]);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    pub fn struct_(
        &mut self,
        name: &str,
        fill: impl FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        let (group_name, parent) = match self.next_target.take() {
            Some(target) => (target.ref_name, ParentKind::Refs),
            None => {
                if let Some(top) = self.open_structs.last_mut() {
                    let resolved = Self::normalize_name(
                        name,
                        &mut top.used_names,
                        self.options.invalid_name_policy(),
                    )?;
                    top.fields.push(resolved.clone());
                    (resolved, ParentKind::StructAt(self.open_structs.len() - 1))
                } else {
                    let resolved = Self::normalize_name(
                        name,
                        &mut self.root_used_names,
                        self.options.invalid_name_policy(),
                    )?;
                    (resolved, ParentKind::Root)
                }
            }
        };

        let mut group = GroupBuilder::new(&group_name);
        if matches!(parent, ParentKind::Refs) {
            group.set_attr("H5PATH", refs_h5path(&group_name));
        }
        self.open_structs.push(OpenStruct {
            group,
            used_names: BTreeSet::new(),
            fields: Vec::new(),
            parent,
        });

        let fill_result = {
            let mut writer = StructWriter { mb: self };
            fill(&mut writer)
        };

        let close_result = self.close_struct();
        fill_result?;
        close_result?;
        Ok(self)
    }

    /// Writes a MATLAB `cell` array under `name` with MATLAB dimensions `matlab_dims`, populated
    /// by `fill`.
    ///
    /// Stores each element pushed onto the [`CellWriter`] under `#refs#` and references it from
    /// the cell dataset in MATLAB's column-major order. When `fill` pushes no elements, writes an
    /// empty `cell` marker (`MATLAB_empty = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit, or returns any error from `fill`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// use hdf5_pure_mat::{MatBuilder, Options};
    ///
    /// let mut builder = MatBuilder::new(Options::default());
    /// builder.cell("items", &[2, 1], |c| {
    ///     c.push_scalar_f64(1.0)?;
    ///     c.push_char("two")?;
    ///     Ok(())
    /// })?;
    ///
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("items")?.shape()?, vec![1, 2]);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    pub fn cell(
        &mut self,
        name: &str,
        matlab_dims: &[usize],
        fill: impl FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        let parent_target = self.resolve_target(name)?;

        let mut paths = Vec::new();
        let fill_result = {
            let mut writer = CellWriter {
                mb: self,
                paths: &mut paths,
            };
            fill(&mut writer)
        };
        fill_result?;

        if paths.is_empty() {
            let encoding = self.options.empty_marker_encoding();
            let ds = self.dataset_at_target(&parent_target);
            emit_empty_storage(ds, encoding, MatClass::Cell, matlab_dims);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from(MatClass::Cell.as_str())),
            );
            ds.set_attr("MATLAB_empty", AttrValue::U32(1));
            return Ok(self);
        }

        let path_strs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let ds = self.dataset_at_target(&parent_target);
        with_storage_dims(matlab_dims, |storage| {
            ds.with_path_references(&path_strs).with_shape(storage);
        });
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(MatClass::Cell.as_str())),
        );
        Ok(self)
    }

    /// Finalizes the MAT v7.3 file and returns its bytes.
    ///
    /// Emits `#subsystem#/MCOS` when string objects were written, attaches `#refs#` when
    /// referenced objects exist, and writes the 512-byte MAT v7.3 userblock header.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionNeedsNewerFormat`] if [`Options::compression`] is enabled
    ///   while [`Options::libver`] is older than [`LibVer::V110`].
    /// - Returns the first [`MatError`] returned by a [`DataProducer`], or
    ///   [`MatError::BlockSizeMismatch`] if a producer writes an unexpected byte count.
    /// - Returns [`MatError::Hdf5`] if HDF5 serialization fails, or [`MatError::Custom`] if a
    ///   struct or pending cell target remains open.
    pub fn finish(mut self) -> Result<Vec<u8>, MatError> {
        self.finalize()?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .finish()
            .map_err(|error| Self::attribute_failure(&stash, error))
    }

    /// Finalizes the MAT v7.3 file and streams its bytes to `writer`.
    ///
    /// Produces bytes identical to [`finish`](Self::finish) without buffering the complete file in
    /// memory.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionNeedsNewerFormat`] if [`Options::compression`] is enabled
    ///   while [`Options::libver`] is older than [`LibVer::V110`].
    /// - Returns the first [`MatError`] returned by a [`DataProducer`], or
    ///   [`MatError::BlockSizeMismatch`] if a producer writes an unexpected byte count.
    /// - Returns [`MatError::Hdf5`] if HDF5 serialization or writing to `writer` fails, or
    ///   [`MatError::Custom`] if a struct or pending cell target remains open.
    #[cfg(feature = "std")]
    pub fn finish_to<W: Write>(mut self, writer: W) -> Result<(), MatError> {
        self.finalize()?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .finish_to(writer)
            .map_err(|error| Self::attribute_failure(&stash, error))
    }

    /// Finalizes the MAT v7.3 file and writes it to `path`, replacing any file there.
    ///
    /// Produces a file identical to [`finish`](Self::finish). The call takes an exclusive lock on
    /// `path` before it truncates it, so a lock that another handle holds leaves an existing file
    /// untouched. A failure after the truncation leaves a partial file and loses the previous
    /// contents.
    ///
    /// # Errors
    ///
    /// - Returns [`MatError::CompressionNeedsNewerFormat`] if [`Options::compression`] is enabled
    ///   while [`Options::libver`] is older than [`LibVer::V110`].
    /// - Returns the first [`MatError`] returned by a [`DataProducer`], or
    ///   [`MatError::BlockSizeMismatch`] if a producer writes an unexpected byte count.
    /// - Returns [`MatError::Hdf5`] containing
    ///   [`Error::FileLocked`](hdf5_pure_engine::Error::FileLocked) if another handle holds a
    ///   conflicting lock on `path`, such as the shared lock of
    ///   [`File::open`](hdf5_pure_engine::File::open).
    /// - Returns [`MatError::Hdf5`] if HDF5 serialization or filesystem I/O fails, or
    ///   [`MatError::Custom`] if a struct or pending cell target remains open.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// use hdf5_pure_mat::{MatBuilder, Options};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("example.mat");
    /// let mut builder = MatBuilder::new(Options::default());
    /// builder.write_scalar_f64("x", 1.5)?;
    /// builder.write(&path)?;
    ///
    /// let file = File::open(&path)?;
    /// assert_eq!(file.dataset("x")?.read::<f64>()?, vec![1.5]);
    /// drop(file);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    #[cfg(feature = "fs")]
    pub fn write<P: AsRef<Path>>(mut self, path: P) -> Result<(), MatError> {
        self.finalize()?;
        let stash = Arc::clone(&self.producer_error);
        self.file
            .write(path)
            .map_err(|error| Self::attribute_failure(&stash, error))
    }

    /// Returns the [`Options`] configured on this builder.
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Returns the two-dimensional MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    ///
    /// Returns `[0, 0]` when `len` is `0`.
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        dims::vector_dims(len, self.options.one_dimensional_mode())
    }

    /// Normalizes Rust `extents` into MATLAB dimensions of rank at least 2 under
    /// [`Options::one_dimensional_mode`].
    ///
    /// Maps `&[]` to `[1, 1]`, `[len]` via [`vector_dims`](Self::vector_dims), and returns
    /// higher-rank extents unchanged.
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        dims::matrix_dims(extents, self.options.one_dimensional_mode())
    }

    fn refs_mut(&mut self) -> &mut GroupBuilder {
        self.refs
            .get_or_insert_with(|| GroupBuilder::new(REFS_GROUP))
    }

    fn normalize_name(
        raw: &str,
        used: &mut BTreeSet<String>,
        policy: InvalidNamePolicy,
    ) -> Result<String, MatError> {
        let candidate = match policy {
            InvalidNamePolicy::Error => {
                if !identifier::is_valid_name(raw) {
                    return Err(MatError::Custom(format!("invalid MATLAB name: {raw:?}")));
                }
                String::from(raw)
            }
            InvalidNamePolicy::Sanitize => identifier::sanitize_name(raw),
        };
        let unique = identifier::dedupe_name(candidate, used)?;
        used.insert(unique.clone());
        Ok(unique)
    }

    fn resolve_target(&mut self, raw_name: &str) -> Result<TargetForName, MatError> {
        if let Some(target) = self.next_target.take() {
            return Ok(TargetForName::Ref(target.ref_name));
        }
        if let Some(top) = self.open_structs.last_mut() {
            let name = Self::normalize_name(
                raw_name,
                &mut top.used_names,
                self.options.invalid_name_policy(),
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
            self.options.invalid_name_policy(),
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

    fn write_scalar_dataset(
        &mut self,
        name: &str,
        class: MatClass,
        configure: impl FnOnce(&mut DatasetBuilder),
    ) -> Result<&mut Self, MatError> {
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        configure(ds);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(class.as_str())),
        );
        Ok(self)
    }

    fn write_array_dataset(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
        data_len: usize,
        configure: impl FnOnce(&mut DatasetBuilder, &[u64]),
    ) -> Result<&mut Self, MatError> {
        if data_len == 0 {
            return self.write_empty(name, class, matlab_dims);
        }
        let compression = self.options.compression();
        let target = self.resolve_target(name)?;
        let ds = self.dataset_at_target(&target);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(class.as_str())),
        );
        with_storage_dims(matlab_dims, |storage| configure(ds, storage));
        configure_deflate(ds, compression);
        Ok(self)
    }

    fn write_complex_dataset<T>(
        &mut self,
        name: &str,
        class: MatClass,
        matlab_dims: &[usize],
        data: &[(T, T)],
    ) -> Result<&mut Self, MatError>
    where
        T: ComplexScalar,
        (T, T): BlockElement,
    {
        let compression = self.options.compression();
        let target = self.resolve_target(name)?;
        let mut raw = Vec::with_capacity(size_of_val(data));
        for &(real, imag) in data {
            real.append_le_bytes(&mut raw);
            imag.append_le_bytes(&mut raw);
        }
        let ds = self.dataset_at_target(&target);
        with_storage_dims(matlab_dims, |storage| {
            ds.with_compound_data(<(T, T) as BlockElement>::datatype(), raw, data.len() as u64)
                .with_shape(storage);
        });
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(class.as_str())),
        );
        if !data.is_empty() {
            configure_deflate(ds, compression);
        }
        Ok(self)
    }

    fn close_struct(&mut self) -> Result<(), MatError> {
        let mut open = self
            .open_structs
            .pop()
            .ok_or_else(|| MatError::Custom(String::from("no struct is open to close")))?;
        open.group.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(MatClass::Struct.as_str())),
        );
        open.group.set_attr(
            "MATLAB_fields",
            AttrValue::VarLenAsciiCharArray(open.fields),
        );
        match open.parent {
            ParentKind::Root => self.file.add_group(open.group),
            ParentKind::StructAt(index) => self.open_structs[index].group.add_group(open.group),
            ParentKind::Refs => self.refs_mut().add_group(open.group),
        }
        Ok(())
    }

    fn finalize(&mut self) -> Result<(), MatError> {
        if self.options.compression() != Compression::None && self.options.libver() < LibVer::V110 {
            return Err(MatError::CompressionNeedsNewerFormat);
        }
        if !self.open_structs.is_empty() {
            return Err(MatError::Custom(format!(
                "cannot finish the MAT file with {} open structs",
                self.open_structs.len()
            )));
        }
        if self.next_target.is_some() {
            return Err(MatError::Custom(String::from(
                "cannot finish the MAT file with a pending cell element",
            )));
        }

        if !self.string_object_payload_paths.is_empty() {
            self.emit_subsystem();
        }

        if let Some(refs) = self.refs.take() {
            self.file.add_group(refs);
        }

        self.file
            .with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
        Ok(())
    }

    fn attribute_failure(stash: &ProducerErrorSlot, fallback: Hdf5Error) -> MatError {
        stash.take().unwrap_or(MatError::Hdf5(fallback))
    }

    fn emit_subsystem(&mut self) {
        let metadata = string_object::build_string_filewrapper_metadata(
            self.string_object_payload_paths.len(),
        );
        let metadata_ref = self.alloc_ref_name();
        let metadata_path = format!("{REFS_GROUP}/{metadata_ref}");
        let metadata_shape = [1u64, metadata.len() as u64];
        {
            let refs = self.refs_mut();
            let ds = refs.create_dataset(&metadata_ref);
            ds.set_attr("H5PATH", refs_h5path(&metadata_ref));
            ds.with_data(&metadata).with_shape(&metadata_shape);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from(MatClass::UInt8.as_str())),
            );
        }

        let canonical_ref = self.alloc_ref_name();
        let canonical_path = format!("{REFS_GROUP}/{canonical_ref}");
        self.write_subsystem_empty_marker(
            &canonical_ref,
            &[0, 0],
            "canonical empty",
            RefsH5Path::Omit,
        );

        let empty_a1 = self.alloc_ref_name();
        let empty_a1_path = format!("{REFS_GROUP}/{empty_a1}");
        self.write_subsystem_empty_marker(&empty_a1, &[1, 0], "struct", RefsH5Path::Own);

        let empty_a2 = self.alloc_ref_name();
        let empty_a2_path = format!("{REFS_GROUP}/{empty_a2}");
        self.write_subsystem_empty_marker(&empty_a2, &[1, 0], "struct", RefsH5Path::Own);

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
            ds.with_data(&[0i32, 0]).with_shape(&[1u64, 2]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from(MatClass::Int32.as_str())),
            );
        }

        let empty_b1 = self.alloc_ref_name();
        let empty_b1_path = format!("{REFS_GROUP}/{empty_b1}");
        self.write_subsystem_empty_marker(&empty_b1, &[1, 0], "struct", RefsH5Path::Own);

        let empty_b2 = self.alloc_ref_name();
        let empty_b2_path = format!("{REFS_GROUP}/{empty_b2}");
        self.write_subsystem_empty_marker(&empty_b2, &[1, 0], "struct", RefsH5Path::Own);

        let template_b = self.alloc_ref_name();
        let template_b_path = format!("{REFS_GROUP}/{template_b}");
        self.write_subsystem_reference_array(
            &template_b,
            &[2, 1],
            &[empty_b1_path.as_str(), empty_b2_path.as_str()],
            "cell",
        );

        let mut paths = Vec::with_capacity(5 + self.string_object_payload_paths.len());
        paths.push(metadata_path);
        paths.push(canonical_path);
        paths.extend(self.string_object_payload_paths.iter().cloned());
        paths.push(template_a_path);
        paths.push(alias_path);
        paths.push(template_b_path);

        let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let subsystem_group = self.file.create_group(SUBSYSTEM_GROUP);
        let ds = subsystem_group.create_dataset("MCOS");
        ds.with_path_references(&path_refs)
            .with_shape(&[1u64, paths.len() as u64]);
        ds.set_attr(
            "MATLAB_class",
            AttrValue::AsciiString(String::from(string_object::MATLAB_CLASS_FILEWRAPPER)),
        );
        ds.set_attr(
            "MATLAB_object_decode",
            AttrValue::I32(string_object::MATLAB_OBJECT_DECODE_OPAQUE),
        );
    }

    fn write_subsystem_empty_marker(
        &mut self,
        ref_name: &str,
        matlab_dims: &[usize],
        class: &str,
        h5path: RefsH5Path,
    ) {
        let refs = self.refs_mut();
        let ds = refs.create_dataset(ref_name);
        if h5path == RefsH5Path::Own {
            ds.set_attr("H5PATH", refs_h5path(ref_name));
        }
        emit_data_as_dims(ds, matlab_dims);
        ds.set_attr("MATLAB_class", AttrValue::AsciiString(String::from(class)));
        ds.set_attr("MATLAB_empty", AttrValue::U32(1));
    }

    fn write_subsystem_reference_array(
        &mut self,
        ref_name: &str,
        matlab_dims: &[usize],
        paths: &[&str],
        class: &str,
    ) {
        let refs = self.refs_mut();
        let ds = refs.create_dataset(ref_name);
        ds.set_attr("H5PATH", refs_h5path(ref_name));
        with_storage_dims(matlab_dims, |storage| {
            ds.with_path_references(paths).with_shape(storage);
        });
        ds.set_attr("MATLAB_class", AttrValue::AsciiString(String::from(class)));
    }
}

impl fmt::Debug for MatBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatBuilder")
            .field("file", &self.file)
            .field("options", &self.options)
            .field("open_structs", &self.open_structs.len())
            .finish_non_exhaustive()
    }
}

/// Writer for adding fields to an open MATLAB `struct` group.
///
/// Passed to the closure of [`MatBuilder::struct_`] and [`CellWriter::push_struct`]. Every field
/// written through this writer or its [`builder`](Self::builder) is added to the struct group and
/// recorded in its `MATLAB_fields` attribute when the closure returns.
#[derive(Debug)]
pub struct StructWriter<'a> {
    mb: &'a mut MatBuilder,
}

impl StructWriter<'_> {
    /// Returns the underlying [`MatBuilder`] targeting this open struct.
    ///
    /// Use this to call builder methods that are not forwarded directly on `StructWriter`, such as
    /// [`MatBuilder::write_blocks`].
    #[inline]
    pub fn builder(&mut self) -> &mut MatBuilder {
        self.mb
    }

    /// Writes a `1x1` MATLAB `logical` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_logical(&mut self, name: &str, value: bool) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_logical(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `double` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_f64(&mut self, name: &str, value: f64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_f64(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `single` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_f32(&mut self, name: &str, value: f32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_f32(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `int8` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_i8(&mut self, name: &str, value: i8) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i8(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `int16` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_i16(&mut self, name: &str, value: i16) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i16(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `int32` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_i32(&mut self, name: &str, value: i32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i32(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `int64` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_i64(&mut self, name: &str, value: i64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_i64(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `uint8` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_u8(&mut self, name: &str, value: u8) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u8(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `uint16` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_u16(&mut self, name: &str, value: u16) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u16(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `uint32` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_u32(&mut self, name: &str, value: u32) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u32(name, value)?;
        Ok(self)
    }

    /// Writes a `1x1` MATLAB `uint64` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_scalar_u64(&mut self, name: &str, value: u64) -> Result<&mut Self, MatError> {
        self.mb.write_scalar_u64(name, value)?;
        Ok(self)
    }

    /// Writes a MATLAB `double` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `single` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `int8` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `int16` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `int32` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `int64` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `uint8` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `uint16` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `uint32` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `uint64` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB `logical` array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes a MATLAB UTF-16 `char` field under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_char(&mut self, name: &str, value: &str) -> Result<&mut Self, MatError> {
        self.mb.write_char(name, value)?;
        Ok(self)
    }

    /// Writes a MATLAB `string` object array field under `name` with MATLAB dimensions `dims`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if the object count exceeds [`u32::MAX`], the product of `dims`
    /// overflows `usize` or does not equal `values.len()`, `name` is invalid under
    /// [`InvalidNamePolicy::Error`], or collision resolution exceeds its attempt limit.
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

    /// Writes an empty MATLAB array marker field (`MATLAB_empty = 1`) for `class` and `dims` under
    /// `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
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

    /// Writes an empty `0x0` MATLAB struct array field (`struct([])`) under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit.
    #[inline]
    pub fn write_empty_struct_array(&mut self, name: &str) -> Result<&mut Self, MatError> {
        self.mb.write_empty_struct_array(name)?;
        Ok(self)
    }

    /// Writes a nested MATLAB `struct` field under `name`, populated by `fill`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit, or returns any error from `fill`.
    pub fn struct_(
        &mut self,
        name: &str,
        fill: impl FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        self.mb.struct_(name, fill)?;
        Ok(self)
    }

    /// Writes a MATLAB `cell` array field under `name` with MATLAB dimensions `dims`, populated by
    /// `fill`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or
    /// collision resolution exceeds its attempt limit, or returns any error from `fill`.
    pub fn cell(
        &mut self,
        name: &str,
        dims: &[usize],
        fill: impl FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        self.mb.cell(name, dims, fill)?;
        Ok(self)
    }

    /// Returns the two-dimensional MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        self.mb.vector_dims(len)
    }

    /// Normalizes Rust `extents` into MATLAB dimensions of rank at least 2 under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        self.mb.matrix_dims(extents)
    }

    /// Returns the [`Options`] configured on the parent [`MatBuilder`].
    #[inline]
    pub fn options(&self) -> &Options {
        self.mb.options()
    }

    /// Returns the configured [`StringClass`] from [`Options::string_class`].
    #[inline]
    pub fn string_class(&self) -> StringClass {
        self.options().string_class()
    }
}

/// Writer for appending elements to a MATLAB `cell` array.
///
/// Passed to the closure of [`MatBuilder::cell`] and [`CellWriter::push_cell`]. Each pushed
/// element is stored under `#refs#` with an `H5PATH` attribute and appended to the cell dataset's
/// object-reference array in MATLAB's column-major order.
pub struct CellWriter<'a> {
    mb: &'a mut MatBuilder,
    paths: &'a mut Vec<String>,
}

impl CellWriter<'_> {
    /// Appends a `1x1` MATLAB `logical` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_logical(&mut self, value: bool) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_logical(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `double` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_f64(&mut self, value: f64) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_f64(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `single` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_f32(&mut self, value: f32) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_f32(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `uint8` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_u8(&mut self, value: u8) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_u8(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `uint16` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_u16(&mut self, value: u16) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_u16(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `uint32` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_u32(&mut self, value: u32) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_u32(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `uint64` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_u64(&mut self, value: u64) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_u64(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `int8` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_i8(&mut self, value: i8) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_i8(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `int16` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_i16(&mut self, value: i16) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_i16(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `int32` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_i32(&mut self, value: i32) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_i32(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `int64` scalar to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_scalar_i64(&mut self, value: i64) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_scalar_i64(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a `1x1` MATLAB `string` object to this cell array.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if the MCOS string object count exceeds [`u32::MAX`].
    pub fn push_string(&mut self, value: &str) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_string_object(ref_name, &[String::from(value)], &[1, 1])?;
            Ok(())
        })
    }

    /// Appends a MATLAB UTF-16 `char` dataset to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_char(&mut self, value: &str) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_char(ref_name, value)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `double` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_f64(&mut self, dims: &[usize], data: &[f64]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_f64(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `single` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_f32(&mut self, dims: &[usize], data: &[f32]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_f32(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `int8` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_i8(&mut self, dims: &[usize], data: &[i8]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_i8(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `int16` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_i16(&mut self, dims: &[usize], data: &[i16]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_i16(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `int32` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_i32(&mut self, dims: &[usize], data: &[i32]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_i32(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `int64` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_i64(&mut self, dims: &[usize], data: &[i64]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_i64(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `uint8` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_u8(&mut self, dims: &[usize], data: &[u8]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_u8(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `uint16` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_u16(&mut self, dims: &[usize], data: &[u16]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_u16(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `uint32` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_u32(&mut self, dims: &[usize], data: &[u32]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_u32(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `uint64` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_u64(&mut self, dims: &[usize], data: &[u64]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_u64(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `logical` array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_logical(&mut self, dims: &[usize], data: &[u8]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_logical(ref_name, dims, data)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `string` object array with MATLAB dimensions `dims` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if the MCOS string object count exceeds [`u32::MAX`] or the
    /// product of `dims` overflows `usize` or does not equal `values.len()`.
    pub fn push_string_object(
        &mut self,
        values: &[String],
        dims: &[usize],
    ) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_string_object(ref_name, values, dims)?;
            Ok(())
        })
    }

    /// Appends an empty MATLAB array marker (`MATLAB_empty = 1`) for `class` and `dims` to this
    /// cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_empty(&mut self, class: MatClass, dims: &[usize]) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_empty(ref_name, class, dims)?;
            Ok(())
        })
    }

    /// Appends an empty `0x0` MATLAB struct array (`struct([])`) to this cell array.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the underlying [`MatBuilder`] write fails.
    pub fn push_empty_struct_array(&mut self) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.write_empty_struct_array(ref_name)?;
            Ok(())
        })
    }

    /// Appends a MATLAB `struct` element populated by `fill` to this cell array.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] returned by `fill`.
    pub fn push_struct(
        &mut self,
        fill: impl FnOnce(&mut StructWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.struct_(ref_name, fill)?;
            Ok(())
        })
    }

    /// Appends a nested MATLAB `cell` array with MATLAB dimensions `dims`, populated by `fill`, to
    /// this cell array.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] returned by `fill`.
    pub fn push_cell(
        &mut self,
        dims: &[usize],
        fill: impl FnOnce(&mut CellWriter<'_>) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, ref_name| {
            mb.cell(ref_name, dims, fill)?;
            Ok(())
        })
    }

    /// Appends an existing HDF5 object `path` to this cell array's reference list without creating
    /// a new `#refs#` entry.
    pub fn push_path(&mut self, path: String) -> &mut Self {
        self.paths.push(path);
        self
    }

    /// Allocates a `#refs#` target and invokes `build` with the parent [`MatBuilder`] so the next
    /// write populates this cell element.
    ///
    /// Clears the pending `#refs#` target before returning even if `build` returns an error.
    ///
    /// # Errors
    ///
    /// Returns any [`MatError`] returned by `build`.
    pub fn push_with(
        &mut self,
        build: impl FnOnce(&mut MatBuilder) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        self.push_entry(|mb, _ref_name| build(mb))
    }

    /// Returns the [`Options`] configured on the parent [`MatBuilder`].
    #[inline]
    pub fn options(&self) -> &Options {
        self.mb.options()
    }

    /// Returns the two-dimensional MATLAB shape for a 1-D vector of length `len` under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn vector_dims(&self, len: usize) -> [usize; 2] {
        self.mb.vector_dims(len)
    }

    /// Normalizes Rust `extents` into MATLAB dimensions of rank at least 2 under
    /// [`Options::one_dimensional_mode`].
    #[inline]
    pub fn matrix_dims(&self, extents: &[usize]) -> Vec<usize> {
        self.mb.matrix_dims(extents)
    }

    fn push_entry(
        &mut self,
        write: impl FnOnce(&mut MatBuilder, &str) -> Result<(), MatError>,
    ) -> Result<&mut Self, MatError> {
        let ref_name = self.mb.alloc_ref_name();
        self.mb.next_target = Some(NextTarget {
            ref_name: ref_name.clone(),
        });
        let result = write(self.mb, &ref_name);
        self.mb.next_target = None;
        result?;
        self.paths.push(format!("{REFS_GROUP}/{ref_name}"));
        Ok(self)
    }
}

impl fmt::Debug for CellWriter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CellWriter")
            .field("mb", &self.mb)
            .field("elements", &self.paths.len())
            .finish()
    }
}

macro_rules! complex_writers {
    ($($write:ident / $push:ident => $ty:ty, $class:ident),* $(,)?) => {
        impl MatBuilder {
            $(
                #[doc = concat!("Writes a complex MATLAB [`MatClass::", stringify!($class), "`] array under `name` with MATLAB dimensions `matlab_dims`.")]
                #[doc = ""]
                #[doc = "Packs each `(real, imag)` pair in little-endian order into an HDF5 compound dataset with `real` and `imag` fields, reversing `matlab_dims` for HDF5 row-major storage. Applies [`Options::compression`] to non-empty arrays."]
                #[doc = ""]
                #[doc = "# Errors"]
                #[doc = ""]
                #[doc = "Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or collision resolution exceeds its attempt limit."]
                pub fn $write(
                    &mut self,
                    name: &str,
                    matlab_dims: &[usize],
                    data: &[($ty, $ty)],
                ) -> Result<&mut Self, MatError> {
                    self.write_complex_dataset(name, MatClass::$class, matlab_dims, data)
                }
            )*
        }

        impl StructWriter<'_> {
            $(
                #[doc = concat!("Writes a complex MATLAB [`MatClass::", stringify!($class), "`] array field under `name` with MATLAB dimensions `dims`.")]
                #[doc = ""]
                #[doc = "# Errors"]
                #[doc = ""]
                #[doc = "Returns [`MatError::Custom`] if `name` is invalid under [`InvalidNamePolicy::Error`] or collision resolution exceeds its attempt limit."]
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
                #[doc = concat!("Appends a complex MATLAB [`MatClass::", stringify!($class), "`] array with MATLAB dimensions `dims` to this cell array.")]
                #[doc = ""]
                #[doc = "# Errors"]
                #[doc = ""]
                #[doc = "Returns a [`MatError`] if the underlying [`MatBuilder`] write fails."]
                pub fn $push(
                    &mut self,
                    dims: &[usize],
                    data: &[($ty, $ty)],
                ) -> Result<&mut Self, MatError> {
                    self.push_entry(|mb, ref_name| {
                        mb.$write(ref_name, dims, data)?;
                        Ok(())
                    })
                }
            )*
        }

        $(
            impl ComplexScalar for $ty {
                fn append_le_bytes(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }
            }
        )*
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

trait ComplexScalar: Copy {
    fn append_le_bytes(self, out: &mut Vec<u8>);
}

struct OpenStruct {
    group: GroupBuilder,
    used_names: BTreeSet<String>,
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
    Omit,
    Own,
}

pub(crate) fn refs_h5path(ref_name: &str) -> AttrValue {
    AttrValue::AsciiString(format!("/{REFS_GROUP}/{ref_name}"))
}

fn require_supported_produced_shape(
    storage: &[u64],
    element_size: usize,
) -> Result<(), FormatError> {
    if storage.len() > usize::from(MAX_DATASET_RANK) {
        return Err(FormatError::DatasetRankUnsupported {
            rank: storage.len(),
            maximum: MAX_DATASET_RANK,
        });
    }
    if let Some(dimension) = storage
        .iter()
        .position(|&extent| extent == UNLIMITED_DIMENSION)
    {
        return Err(FormatError::DatasetDimensionUnlimited { dimension });
    }
    if !storage.contains(&0) {
        let mut total_bytes = element_size as u64;
        for &dimension in storage {
            total_bytes =
                total_bytes
                    .checked_mul(dimension)
                    .ok_or(FormatError::DatasetSizeOverflow {
                        size: total_bytes,
                        dimension,
                    })?;
        }
    }
    Ok(())
}

fn with_storage_dims<R>(matlab_dims: &[usize], use_shape: impl FnOnce(&[u64]) -> R) -> R {
    if matlab_dims.len() > STORAGE_DIMS_BUF_LEN {
        let storage = dims::storage_dims_u64(matlab_dims);
        use_shape(&storage)
    } else {
        let mut storage_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        use_shape(dims::storage_dims_u64_into(matlab_dims, &mut storage_buf))
    }
}

fn configure_deflate(ds: &mut DatasetBuilder, compression: Compression) {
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
            with_storage_dims(matlab_dims, |shape| emit_zero_element(ds, class, shape));
        }
        EmptyMarkerEncoding::DataAsDims => emit_data_as_dims(ds, matlab_dims),
    }
}

fn emit_data_as_dims(ds: &mut DatasetBuilder, matlab_dims: &[usize]) {
    if matlab_dims.len() > STORAGE_DIMS_BUF_LEN {
        let dim_data: Vec<u64> = matlab_dims.iter().map(|&dim| dim as u64).collect();
        ds.with_data(&dim_data).with_shape(&[dim_data.len() as u64]);
    } else {
        let mut dim_buf = [0u64; STORAGE_DIMS_BUF_LEN];
        let count = matlab_dims.len();
        for (slot, &dim) in dim_buf[..count].iter_mut().zip(matlab_dims) {
            *slot = dim as u64;
        }
        ds.with_data(&dim_buf[..count]).with_shape(&[count as u64]);
    }
}

fn emit_zero_element(ds: &mut DatasetBuilder, class: MatClass, shape: &[u64]) {
    match class {
        MatClass::Double => {
            ds.with_data::<f64>(&[]).with_shape(shape);
        }
        MatClass::Single => {
            ds.with_data::<f32>(&[]).with_shape(shape);
        }
        MatClass::Int8 => {
            ds.with_data::<i8>(&[]).with_shape(shape);
        }
        MatClass::Int16 => {
            ds.with_data::<i16>(&[]).with_shape(shape);
        }
        MatClass::Int32 => {
            ds.with_data::<i32>(&[]).with_shape(shape);
        }
        MatClass::Int64 => {
            ds.with_data::<i64>(&[]).with_shape(shape);
        }
        MatClass::UInt8 | MatClass::Logical => {
            ds.with_data::<u8>(&[]).with_shape(shape);
        }
        MatClass::UInt16 | MatClass::Char => {
            ds.with_data::<u16>(&[]).with_shape(shape);
        }
        MatClass::UInt32 => {
            ds.with_data::<u32>(&[]).with_shape(shape);
        }
        MatClass::UInt64 | MatClass::Cell | MatClass::Struct => {
            ds.with_data::<u64>(&[]).with_shape(shape);
        }
    }
}

const REFS_GROUP: &str = "#refs#";
const SUBSYSTEM_GROUP: &str = "#subsystem#";
// `H5S_MAX_RANK` in `H5Spublic.h`, HDF5 1.14.6.
const MAX_DATASET_RANK: u8 = 32;
// `H5S_UNLIMITED` in `H5Spublic.h`, HDF5 1.14.6.
const UNLIMITED_DIMENSION: u64 = u64::MAX;

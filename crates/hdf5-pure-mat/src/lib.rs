//! MATLAB v7.3 (`.mat`) file conventions, layout helpers, and writers.
//!
//! This crate builds HDF5-backed MATLAB v7.3 files on top of [`hdf5_pure`]
//! through [`MatBuilder`] and streaming [`DataProducer`] blocks, and defines
//! the shared types and helpers for MATLAB class names, dimension conversion
//! between MATLAB column-major and HDF5 row-major shapes, identifier
//! validation and sanitization, UTF-16 character encoding, MCOS string-object
//! layouts, the 512-byte userblock header, writer [`Options`], and
//! [`MatError`].
//!
//! Enabling the `serde` feature adds the serde serializer (`ser`, `to_bytes`,
//! `to_writer`, `to_path`, `to_file`, and their `_with_options` counterparts)
//! and deserializer (`de`, `from_bytes`, `from_reader`, `from_path`, and
//! `from_file`), along with serialization and deserialization types for
//! complex numbers, explicit 2-D matrices, MATLAB `table` and `timetable`
//! views, and decoded MCOS opaque classes (`datetime`, `duration`,
//! `categorical`, and enumerations). Enabling `num-complex` also implements
//! `ComplexElement` for `num_complex::Complex` scalars.

pub mod builder;
pub mod class;
#[cfg(feature = "serde")]
pub mod complex;
#[cfg(feature = "serde")]
pub mod de;
pub mod dims;
pub mod error;
pub mod identifier;
#[cfg(feature = "serde")]
pub mod matrix;
#[cfg(feature = "serde")]
pub mod opaque;
pub mod options;
pub mod producer;
#[cfg(feature = "serde")]
pub mod ser;
pub mod string_object;
#[cfg(feature = "serde")]
pub mod table;
#[cfg(feature = "serde")]
mod transpose;
pub mod userblock;
pub mod utf16;
#[cfg(feature = "serde")]
mod value;

pub use builder::{CellWriter, MatBuilder, StructWriter};
pub use class::MatClass;
#[cfg(feature = "serde")]
pub use complex::{
    Complex32, Complex64, ComplexElement, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8,
    ComplexU16, ComplexU32, ComplexU64,
};
#[cfg(feature = "serde")]
pub use de::{from_bytes, from_file, from_path, from_reader};
pub use error::MatError;
#[cfg(feature = "serde")]
pub use matrix::{MatElement, Matrix};
#[cfg(feature = "serde")]
pub use opaque::{MatCategorical, MatDatetime, MatDuration, MatEnum};
pub use options::{
    Compression, EmptyMarkerEncoding, EmptySequencePolicy, InvalidNamePolicy, NullPolicy,
    OneDimensionalMode, Options, RowMajorPolicy, StringClass, UnitVariantEncoding,
    UnsupportedPolicy,
};
pub use producer::{Block, BlockElement, Blocking, DataProducer};
#[cfg(feature = "serde")]
pub use ser::{
    to_bytes, to_bytes_with_options, to_file, to_file_with_options, to_path, to_path_with_options,
    to_writer, to_writer_with_options,
};
#[cfg(feature = "serde")]
pub use table::{MatColumn, MatTable, MatTimetable};

//! MATLAB v7.3 (`.mat`) file conventions, layout helpers, and writers.
//!
//! This crate builds HDF5-backed MATLAB v7.3 files on top of [`hdf5_pure`]
//! through [`MatBuilder`] and streaming [`DataProducer`] blocks, and defines
//! the shared types and helpers for MATLAB class names, dimension conversion
//! between MATLAB column-major and HDF5 row-major shapes, identifier
//! validation and sanitization, UTF-16 character encoding, MCOS string-object
//! layouts, the 512-byte userblock header, writer [`Options`], and
//! [`MatError`].

pub mod builder;
pub mod class;
pub mod dims;
pub mod error;
pub mod identifier;
pub mod options;
pub mod producer;
pub mod string_object;
pub mod userblock;
pub mod utf16;

pub use builder::{CellWriter, MatBuilder, StructWriter};
pub use class::MatClass;
pub use error::MatError;
pub use options::{
    Compression, EmptyMarkerEncoding, EmptySequencePolicy, InvalidNamePolicy, NullPolicy,
    OneDimensionalMode, Options, RowMajorPolicy, StringClass, UnitVariantEncoding,
    UnsupportedPolicy,
};
pub use producer::{Block, BlockElement, Blocking, DataProducer};

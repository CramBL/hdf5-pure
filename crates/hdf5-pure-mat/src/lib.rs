//! MATLAB v7.3 (`.mat`) file conventions, layout helpers, and writer options.
//!
//! This crate defines the shared types and helpers used to read and write
//! HDF5-backed MATLAB v7.3 files on top of [`hdf5_pure`]: MATLAB class names,
//! dimension conversion between MATLAB column-major and HDF5 row-major shapes,
//! identifier validation and sanitization, UTF-16 character encoding, MCOS
//! string-object layouts, the 512-byte userblock header, writer [`Options`],
//! and [`MatError`].

pub mod class;
pub mod dims;
pub mod error;
pub mod identifier;
pub mod options;
pub mod string_object;
pub mod userblock;
pub mod utf16;

pub use class::MatClass;
pub use error::MatError;
pub use options::{
    Compression, EmptyMarkerEncoding, EmptySequencePolicy, InvalidNamePolicy, NullPolicy,
    OneDimensionalMode, Options, RowMajorPolicy, StringClass, UnitVariantEncoding,
    UnsupportedPolicy,
};

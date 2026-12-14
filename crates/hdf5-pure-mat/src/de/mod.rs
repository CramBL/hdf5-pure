//! `serde` deserializer that reads MATLAB v7.3 (`.mat`) files into Rust values.
//!
//! Root variables in a MAT v7.3 file deserialize as fields of a struct or entries of a
//! string-keyed map through [`from_bytes`] and, when the `fs` feature is enabled, `from_file`.

mod mcos_reader;
mod reader;
mod value_de;

pub use self::reader::from_bytes;
#[cfg(feature = "fs")]
pub use self::reader::from_file;

//! Serde deserializer for MATLAB v7.3 (`.mat`) files.
//!
//! Reads top-level MATLAB variables from a `.mat` file as fields of a struct
//! or entries of a string-keyed map.
//!
//! Use [`from_bytes`], [`from_reader`], [`from_path`], or [`from_file`] to
//! deserialize a MATLAB v7.3 file into any [`serde::de::DeserializeOwned`]
//! type.

mod mcos_reader;
mod reader;
mod root;
mod value_de;

pub use root::{from_bytes, from_file, from_path, from_reader};

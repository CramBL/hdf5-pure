#![cfg(test)]

extern crate alloc;

mod builder;
#[cfg(feature = "serde")]
mod complex_bulk_array;
#[cfg(feature = "serde")]
mod complex_integer;
#[cfg(feature = "serde")]
mod de;
#[cfg(feature = "serde")]
mod fixed_sequences;
mod mat_builder;
#[cfg(feature = "serde")]
mod mat_cell_read;
#[cfg(feature = "serde")]
mod mat_containers_map_read;
mod mat_empty_marker_conformance;
#[cfg(feature = "serde")]
mod mat_enum_read;
#[cfg(feature = "serde")]
mod mat_integer_read;
#[cfg(feature = "serde")]
mod mat_nested_mcos_read;
#[cfg(feature = "serde")]
mod mat_opaque_read;
#[cfg(feature = "serde")]
mod mat_opaque_real_read;
mod mat_refs_h5path;
mod mat_streaming;
#[cfg(feature = "serde")]
mod mat_string_read;
#[cfg(feature = "serde")]
mod mat_struct_array_read;
#[cfg(feature = "serde")]
mod mat_table_read;
#[cfg(feature = "serde")]
mod matrix_rows;
#[cfg(feature = "fs")]
mod overwrite;
mod producer;
mod seals;
#[cfg(feature = "serde")]
mod serde;
#[cfg(feature = "serde")]
mod serde_roundtrip;
#[cfg(feature = "serde")]
mod serde_with_options;
mod support;

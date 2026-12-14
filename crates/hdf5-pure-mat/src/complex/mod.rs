//! Bulk `serde` serialization helpers for contiguous slices of complex numbers.
//!
//! Each `*_array` function works with `#[serde(serialize_with = "...")]` on a slice or `Vec<T>`
//! whose element type implements [`ComplexElement`](crate::ComplexElement) with the matching
//! component type. The MAT v7.3 serializer decodes the slice's native-endian bytes directly into a
//! compound `{real, imag}` dataset without per-element `serde` struct dispatch.
//!
//! Individual complex scalar types ([`Complex64`](crate::Complex64),
//! [`Complex32`](crate::Complex32), and the integer variants) are re-exported at the crate root.
//!
//! # Examples
//!
//! ```
//! use hdf5_pure_engine::File;
//! use hdf5_pure_mat::{ComplexI16, to_bytes};
//! use serde::Serialize;
//!
//! #[derive(Serialize)]
//! struct Capture {
//!     #[serde(serialize_with = "hdf5_pure_mat::complex::i16_array")]
//!     samples: Vec<ComplexI16>,
//! }
//!
//! let bytes = to_bytes(&Capture {
//!     samples: vec![ComplexI16::new(1, -2), ComplexI16::new(3, -4)],
//! })?;
//!
//! let file = File::from_bytes(bytes)?;
//! assert_eq!(file.dataset("samples")?.shape()?, vec![1, 2]);
//! # Ok::<(), hdf5_pure_mat::MatError>(())
//! ```

pub(crate) mod numbers;

pub(crate) use self::numbers::complex_tag_for_array_sentinel;
pub(crate) use self::numbers::complex_tag_for_sentinel;
pub use self::numbers::f32_array;
pub use self::numbers::f64_array;
pub use self::numbers::i8_array;
pub use self::numbers::i16_array;
pub use self::numbers::i32_array;
pub use self::numbers::i64_array;
pub use self::numbers::u8_array;
pub use self::numbers::u16_array;
pub use self::numbers::u32_array;
pub use self::numbers::u64_array;

//! Stored-value processing interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use hdf5_pure_core::__private::FixedAsciiWidth;

pub use crate::decode::NumericDecoder;
pub use crate::decode::NumericScalar;
pub use crate::decode::read_as_f32;
pub use crate::decode::read_as_f64;
pub use crate::decode::read_as_i8;
pub use crate::decode::read_as_i16;
pub use crate::decode::read_as_i32;
pub use crate::decode::read_as_i64;
pub use crate::decode::read_as_u8;
pub use crate::decode::read_as_u16;
pub use crate::decode::read_as_u32;
pub use crate::decode::read_as_u64;
pub use crate::element::AsciiDecoder;
pub use crate::element::ByteArrayDecoder;
pub use crate::element::ElementDecoder;
pub use crate::element::StoredElement;
pub use crate::fixed_string::declared_string_width;
pub use crate::fixed_string::derived_string_width;
pub use crate::fixed_string::read_as_strings;
pub use crate::numeric::effective_numeric;
pub use crate::primitive::NumericReadTarget;
pub use crate::primitive_bytes::PrimitiveBytes;

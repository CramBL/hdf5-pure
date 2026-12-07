//! Stored-value processing interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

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
pub use crate::fixed_string::declared_string_width;
pub use crate::fixed_string::derived_string_width;
pub use crate::fixed_string::read_as_strings;
pub use crate::numeric::NumericDecodePlan;
pub use crate::numeric::datatype_class_name;
pub use crate::numeric::effective_numeric;
pub use crate::primitive::NumericReadTarget;
pub use crate::primitive_bytes::PrimitiveBytes;

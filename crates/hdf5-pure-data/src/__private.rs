//! Stored-value processing interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::fixed_string::declared_string_width;
pub use crate::fixed_string::derived_string_width;
pub use crate::fixed_string::read_as_strings;
pub use crate::numeric::FixedPointDecode;
pub use crate::numeric::NumericDecodePlan;
pub use crate::numeric::NumericEncoding;
pub use crate::numeric::datatype_class_name;
pub use crate::numeric::effective_numeric;
pub use crate::primitive_bytes::PrimitiveBytes;

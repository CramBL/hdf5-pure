//! Stored-value processing interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use hdf5_pure_core::__private::FixedAsciiWidth;

pub use crate::compound::ComplexComponent;
pub use crate::compound::decode_compound_slice;
pub use crate::compound::encode_complex_pairs;
pub use crate::compound::encode_compound_slice;
pub use crate::compound::require_compound_size;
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
pub use crate::vl_data::CheckedVlDescriptors;
pub use crate::vl_data::EmbeddedVlData;
pub use crate::vl_data::EmbeddedVlDescriptors;
pub use crate::vl_data::EmbeddedVlSlotDescriptors;
pub use crate::vl_data::EmbeddedVlenSlots;
pub use crate::vl_data::VlByteObject;
pub use crate::vl_data::check_vlen_element_limit;
pub use crate::vl_data::decode_vl_string_bytes;
pub use crate::vl_data::decode_vl_string_owned;
pub use crate::vl_data::embedded_vlen_slots;
pub use crate::vl_data::extract_embedded_vl_descriptors;
pub use crate::vl_data::is_vlen_string_datatype;
pub use crate::vl_data::vl_byte_object;
pub use crate::vl_data::vlen_string_payload_size;

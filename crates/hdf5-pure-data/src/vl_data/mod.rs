//! Variable-length descriptor parsing, allocation limits, and value interpretation.
//!
//! Descriptors and embedded variable-length slots are parsed from raw element bytes and checked
//! against [`hdf5_pure_core::VlenStringReadOptions`] before callers read global heap payloads.

mod descriptors;
mod values;

pub use self::descriptors::CheckedVlDescriptors;
pub use self::descriptors::EmbeddedVlDescriptors;
pub use self::descriptors::EmbeddedVlSlotDescriptors;
pub use self::descriptors::EmbeddedVlenSlots;
pub use self::descriptors::check_vlen_element_limit;
pub use self::descriptors::embedded_vlen_slots;
pub use self::descriptors::extract_embedded_vl_descriptors;
pub use self::descriptors::vl_string_reference_bytes;
pub use self::descriptors::vlen_string_payload_size;
pub use self::values::EmbeddedVlData;
pub use self::values::VlByteObject;
pub use self::values::decode_vl_string_bytes;
pub use self::values::decode_vl_string_owned;
pub use self::values::is_vlen_string_datatype;
pub use self::values::vl_byte_object;

#[cfg(test)]
mod tests;

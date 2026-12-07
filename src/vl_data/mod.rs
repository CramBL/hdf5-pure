//! Variable-length descriptor parsing, allocation limits, and value interpretation.
//!
//! Descriptors and embedded variable-length slots are parsed from raw element bytes and checked
//! against [`VlenStringReadOptions`] before callers read global heap payloads through
//! [`crate::global_heap`].

#![cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "most vl_data callers in reader and repack require the std feature"
    )
)]

mod descriptors;
mod options;
mod values;

pub(crate) use self::descriptors::CheckedVlDescriptors;
pub(crate) use self::descriptors::EmbeddedVlenSlots;
pub(crate) use self::descriptors::check_vlen_element_limit;
pub(crate) use self::descriptors::embedded_vlen_slots;
pub(crate) use self::descriptors::extract_embedded_vl_descriptors;
pub(crate) use self::descriptors::vlen_string_payload_size;
pub use self::options::VlenStringReadOptions;
pub(crate) use self::values::EmbeddedVlData;
pub(crate) use self::values::VlByteObject;
pub(crate) use self::values::decode_vl_string_bytes;
pub(crate) use self::values::decode_vl_string_owned;
pub(crate) use self::values::is_vlen_string_datatype;
pub(crate) use self::values::vl_byte_object;

#[cfg(test)]
mod tests;

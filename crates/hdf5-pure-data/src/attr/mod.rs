//! Portable attribute value encoding and decoding.

mod decode;
mod encode;
#[cfg(test)]
mod tests;

pub use self::decode::AttrValueDecodeError;
pub use self::decode::DecodedAttrValue;
pub use self::decode::decode_stored_attr_value;
pub use self::encode::EncodedAttrValue;
pub use self::encode::encode_attr_value;
pub use self::encode::encode_fixed_string_scalar;
pub use self::encode::encode_fixed_string_values;

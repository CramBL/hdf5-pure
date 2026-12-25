//! UTF-16 encoding and decoding helpers for MATLAB `char` datasets.

#[cfg(any(test, feature = "serde"))]
use alloc::string::String;
#[cfg(any(test, feature = "serde"))]
use alloc::string::ToString as _;
use alloc::vec::Vec;

#[cfg(any(test, feature = "serde"))]
use crate::error::MatError;

/// Encodes `value` into UTF-16 code units.
pub(crate) fn encode_utf16(value: &str) -> Vec<u16> {
    let mut units = Vec::with_capacity(value.len());
    units.extend(value.encode_utf16());
    units
}

/// Decodes UTF-16 code `units` into a [`String`].
///
/// # Errors
///
/// Returns [`MatError::Utf16Decode`] if `units` contains an unpaired surrogate.
#[cfg(any(test, feature = "serde"))]
pub(crate) fn decode_utf16(units: &[u16]) -> Result<String, MatError> {
    String::from_utf16(units).map_err(|error| MatError::Utf16Decode(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_and_empty_strings_roundtrip() {
        assert_eq!(decode_utf16(&encode_utf16("")).unwrap(), "");
        assert_eq!(decode_utf16(&encode_utf16("matlab")).unwrap(), "matlab");
    }

    #[test]
    fn non_bmp_characters_roundtrip_via_surrogate_pair() {
        let text = "tip: 💡";
        let units = encode_utf16(text);
        assert!(units.len() > text.chars().count());
        assert_eq!(decode_utf16(&units).unwrap(), text);
    }

    #[test]
    fn decode_utf16_rejects_unpaired_surrogate() {
        let bad = [0xD83Du16];
        let err = decode_utf16(&bad).unwrap_err();
        assert!(matches!(err, MatError::Utf16Decode(_)), "{err:?}");
    }
}

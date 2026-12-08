//! UTF-16LE encoding and decoding for MATLAB `char` datasets.
//!
//! MATLAB stores `char` values as HDF5 `uint16` datasets (shape `[1, N]` for a
//! row of `N` code units) with `MATLAB_class = "char"`.

use super::error::MatError;

/// Encodes `s` into UTF-16 code units.
pub fn encode_utf16(s: &str) -> Vec<u16> {
    // UTF-8 byte length is an upper bound on the UTF-16 unit count (exact for
    // ASCII), so a single reservation prevents `extend` from reallocating.
    let mut units = Vec::with_capacity(s.len());
    units.extend(s.encode_utf16());
    units
}

/// Decodes UTF-16 code units into a [`String`].
///
/// # Errors
///
/// Returns [`MatError::Utf16Decode`] if `units` contains an unpaired surrogate.
pub fn decode_utf16(units: &[u16]) -> Result<String, MatError> {
    String::from_utf16(units).map_err(|e| MatError::Utf16Decode(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_bmp_roundtrip() {
        // U+1F4A1 (💡) requires a UTF-16 surrogate pair.
        let s = "tip: 💡";
        let units = encode_utf16(s);
        assert!(units.len() > s.chars().count());
        assert_eq!(decode_utf16(&units).unwrap(), s);
    }

    #[test]
    fn bad_utf16_is_error() {
        // Lone high surrogate is invalid UTF-16.
        let bad = [0xD83Du16];
        assert!(matches!(decode_utf16(&bad), Err(MatError::Utf16Decode(_))));
    }
}

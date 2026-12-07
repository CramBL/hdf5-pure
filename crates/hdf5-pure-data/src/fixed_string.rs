//! Fixed-length string decoding and element-width helpers.

use alloc::string::String;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::{Datatype, FormatError, StringPadding};

use crate::numeric;

/// Decodes fixed-length strings from raw bytes.
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::String`],
/// [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds [`usize::MAX`],
/// or [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
pub fn read_as_strings(src: &[u8], datatype: &Datatype) -> Result<Vec<String>, FormatError> {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "Only fixed-length string datatypes decode as fixed-width strings"
    )]
    match datatype {
        Datatype::String { size, padding, .. } => {
            let Ok(size_usize) = usize::try_from(*size) else {
                return Err(FormatError::ValueTooLargeForPlatform {
                    value: u64::from(*size),
                    target: "usize",
                });
            };
            let Some(elem_size) = NonZeroUsize::new(size_usize) else {
                return Ok(Vec::new());
            };
            if !src.len().is_multiple_of(elem_size.get()) {
                return Err(FormatError::DataSizeMismatch {
                    expected: 0,
                    actual: src.len(),
                });
            }
            let mut result = Vec::with_capacity(src.len() / elem_size);
            for chunk in src.chunks_exact(elem_size.get()) {
                result.push(decode_fixed_string(chunk, padding));
            }
            Ok(result)
        }
        _ => Err(FormatError::TypeMismatch {
            expected: "String",
            actual: numeric::datatype_class_name(datatype),
        }),
    }
}

fn decode_fixed_string(bytes: &[u8], padding: &StringPadding) -> String {
    let end = match padding {
        StringPadding::NullTerminate => bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len()),
        StringPadding::NullPad => bytes.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1),
        StringPadding::SpacePad => bytes.iter().rposition(|&b| b != b' ').map_or(0, |p| p + 1),
    };
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Returns `stored` when it is nonzero and wider than [`derived_string_width`] for `values`.
pub(crate) fn declared_string_width<S: AsRef<str>>(
    values: &[S],
    stored: u32,
) -> Option<NonZeroU32> {
    let stored = NonZeroU32::new(stored)?;
    (stored > derived_string_width(values)).then_some(stored)
}

/// Returns the byte width derived from `values`, at least 1 byte.
pub fn derived_string_width<S: AsRef<str>>(values: &[S]) -> NonZeroU32 {
    fixed_string_size(values.iter().map(|s| s.as_ref().len()).max().unwrap_or(0))
}

/// Converts a byte length to a nonzero `u32`, clamping zero to 1 and overflow to [`u32::MAX`].
fn fixed_string_size(len: usize) -> NonZeroU32 {
    NonZeroU32::new(u32::try_from(len).unwrap_or(u32::MAX)).unwrap_or(NonZeroU32::MIN)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::num::NonZeroU32;

    use hdf5_pure_core::{
        CharacterSet, Datatype, DatatypeByteOrder, FixedPointType, FormatError, StringPadding,
    };
    use rstest::rstest;

    fn fixed_string_datatype(size: u32, padding: StringPadding) -> Datatype {
        Datatype::String {
            size,
            padding,
            charset: CharacterSet::Utf8,
        }
    }

    #[rstest]
    #[case::null_terminate(
        StringPadding::NullTerminate,
        b"ab\0z\0\0\0\0abcd",
        &["ab", "", "abcd"],
    )]
    #[case::null_pad(
        StringPadding::NullPad,
        b"a\0b\0\0\0\0\0abcd",
        &["a\0b", "", "abcd"],
    )]
    #[case::space_pad(
        StringPadding::SpacePad,
        b" a  \x20\x20\x20\x20abcd",
        &[" a", "", "abcd"],
    )]
    fn decodes_fixed_width_strings_for_each_padding_mode(
        #[case] padding: StringPadding,
        #[case] raw: &[u8],
        #[case] expected: &[&str],
    ) {
        let datatype = fixed_string_datatype(4, padding);
        assert_eq!(super::read_as_strings(raw, &datatype).unwrap(), expected);
    }

    #[test]
    fn decodes_invalid_utf8_bytes_lossily() {
        let datatype = fixed_string_datatype(4, StringPadding::NullPad);
        assert_eq!(
            super::read_as_strings(&[b'a', 0xFF, 0, 0], &datatype).unwrap(),
            vec!["a\u{FFFD}"]
        );
    }

    #[test]
    fn zero_element_width_returns_empty_vector() {
        let datatype = fixed_string_datatype(0, StringPadding::NullPad);
        assert!(
            super::read_as_strings(b"ignored", &datatype)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_incomplete_fixed_string_element() {
        let datatype = fixed_string_datatype(4, StringPadding::NullPad);
        assert_eq!(
            super::read_as_strings(b"abcde", &datatype).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 0,
                actual: 5,
            }
        );
    }

    #[test]
    fn rejects_non_string_datatype() {
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        );
        assert_eq!(
            super::read_as_strings(&[0; 4], &datatype).unwrap_err(),
            FormatError::TypeMismatch {
                expected: "String",
                actual: "FixedPoint",
            }
        );
    }

    #[rstest]
    #[case::empty_slice(&[], 1)]
    #[case::empty_string(&[""], 1)]
    #[case::single_ascii(&["abc"], 3)]
    #[case::max_across_elements(&["a", "éé", "xy"], 4)]
    fn derives_minimum_nonzero_string_width(#[case] values: &[&str], #[case] expected: u32) {
        assert_eq!(super::derived_string_width(values).get(), expected);
    }

    #[rstest]
    #[case::zero_stored(&["ab"], 0, None)]
    #[case::narrower_than_derived(&["abcd"], 2, None)]
    #[case::equal_to_derived(&["abcd"], 4, None)]
    #[case::wider_than_derived(&["ab"], 5, NonZeroU32::new(5))]
    #[case::empty_slice_equal_to_min(&[], 1, None)]
    #[case::empty_slice_wider_than_min(&[], 3, NonZeroU32::new(3))]
    fn selects_declared_string_width_only_when_wider_than_derived(
        #[case] values: &[&str],
        #[case] stored: u32,
        #[case] expected: Option<NonZeroU32>,
    ) {
        assert_eq!(super::declared_string_width(values, stored), expected);
    }
}

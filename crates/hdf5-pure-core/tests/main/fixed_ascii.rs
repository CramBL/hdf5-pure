use hdf5_pure_core::__private::FixedAsciiWidth;
use hdf5_pure_core::{FixedAscii, FormatError};
use rstest::rstest;

#[rstest]
#[case::empty(b"", [0, 0, 0], "")]
#[case::short(b"ab", [b'a', b'b', 0], "ab")]
#[case::full(b"abc", *b"abc", "abc")]
#[case::embedded_null(b"a\0b", *b"a\0b", "a\0b")]
#[case::ascii_boundary(b"\x7f", [127, 0, 0], "\x7f")]
fn fixed_ascii_preserves_bytes_and_trims_trailing_nulls(
    #[case] input: &[u8],
    #[case] stored: [u8; 3],
    #[case] text: &str,
) {
    let value = FixedAscii::<3>::new(input).unwrap();
    assert_eq!(value.as_bytes(), &stored);
    assert_eq!(value.as_str(), text);
}

#[rstest]
#[case::non_ascii(b"a\xff", FormatError::InvalidAscii { index: 1, byte: 255 })]
#[case::utf8("é".as_bytes(), FormatError::InvalidAscii { index: 0, byte: 195 })]
#[case::too_long(b"abcd", FormatError::FixedStringTooLong { index: 0, len: 4, width: 3 })]
fn fixed_ascii_rejects_invalid_input(#[case] bytes: &[u8], #[case] expected: FormatError) {
    assert_eq!(FixedAscii::<3>::new(bytes).unwrap_err(), expected);
}

#[test]
fn fixed_ascii_rejects_zero_width() {
    assert_eq!(
        FixedAscii::<0>::new("").unwrap_err(),
        FormatError::ZeroFixedStringWidth
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn fixed_ascii_width_rejects_width_exceeding_u32_max() {
    const OVERFLOW: usize = u32::MAX as usize + 1;
    assert_eq!(
        FixedAsciiWidth::<OVERFLOW>::parse().unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: OVERFLOW as u64,
            target: "u32",
        }
    );
}

#[test]
fn fixed_ascii_width_append_decoded_appends_elements_and_preserves_output_on_error() {
    let width = FixedAsciiWidth::<3>::parse().unwrap();
    assert_eq!(width.get().get(), 3);

    let mut output = vec![FixedAscii::<3>::new("a").unwrap()];
    width.append_decoded(b"", &mut output).unwrap();
    assert_eq!(output, [FixedAscii::<3>::new("a").unwrap()]);

    width.append_decoded(b"bc\0def", &mut output).unwrap();
    let expected = vec![
        FixedAscii::<3>::new("a").unwrap(),
        FixedAscii::<3>::new("bc").unwrap(),
        FixedAscii::<3>::new("def").unwrap(),
    ];
    assert_eq!(output, expected);

    assert_eq!(
        width.append_decoded(b"abcd", &mut output).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 3,
            actual: 4,
        }
    );
    assert_eq!(output, expected);

    assert_eq!(
        width
            .append_decoded(b"ab\0x\xffz", &mut output)
            .unwrap_err(),
        FormatError::InvalidAscii {
            index: 4,
            byte: 0xff,
        }
    );
    assert_eq!(output, expected);
}

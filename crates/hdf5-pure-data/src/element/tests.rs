use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::{
    CharacterSet, Datatype, DatatypeByteOrder, FixedAscii, FixedPointType, FloatingPointType,
    FormatError, StringPadding,
};
use rstest::rstest;

use super::fixed_bytes::ByteArrayDecoder;
use super::stored::{AsciiDecoder, ElementDecoder, StoredElement};

macro_rules! numeric_stored_element_test {
    ($name:ident, $ty:ty, $expected_dt:expr, $samples:expr) => {
        #[test]
        fn $name() {
            let values: &[$ty] = &$samples;
            let expected_datatype = $expected_dt;
            let datatype = <$ty as StoredElement>::stored_datatype().unwrap();
            assert_eq!(datatype, expected_datatype);
            assert!(<$ty as StoredElement>::borrowed_encoding(values).is_none());

            let expected_bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            assert_eq!(<$ty as StoredElement>::encode_slice(values), expected_bytes);

            let mut prefixed = vec![0xA5];
            <$ty as StoredElement>::append_encoded(values, &mut prefixed);
            assert_eq!(prefixed[0], 0xA5);
            assert_eq!(&prefixed[1..], expected_bytes.as_slice());

            assert_eq!(
                <$ty as StoredElement>::encode_fill(values[0]),
                values[0].to_le_bytes()
            );

            assert_eq!(
                <<$ty as StoredElement>::Decoder as ElementDecoder<$ty>>::decoded_width(&datatype),
                datatype.fixed_size().unwrap().get()
            );

            let decoder =
                <<$ty as StoredElement>::Decoder as ElementDecoder<$ty>>::parse_decoder(&datatype)
                    .unwrap();
            assert_eq!(
                decoder.decode_scalar(&values[0].to_le_bytes()).unwrap(),
                values[0]
            );
            assert_eq!(
                <$ty as StoredElement>::decode_scalar(&values[1].to_le_bytes(), &datatype).unwrap(),
                values[1]
            );
            assert_eq!(decoder.decode_values(&expected_bytes).unwrap(), values);
            assert_eq!(
                <$ty as StoredElement>::decode_slice(&expected_bytes, &datatype).unwrap(),
                values
            );

            let mut output = vec![values[0]];
            decoder.append_values(&expected_bytes, &mut output).unwrap();
            assert_eq!(output[0], values[0]);
            assert_eq!(&output[1..], values);
        }
    };
}

numeric_stored_element_test!(
    numeric_stored_f32_round_trips,
    f32,
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    )),
    [-1.5, 0.25, 42.0]
);
numeric_stored_element_test!(
    numeric_stored_f64_round_trips,
    f64,
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    )),
    [-1.5, 0.25, 42.0]
);
numeric_stored_element_test!(
    numeric_stored_i8_round_trips,
    i8,
    Datatype::FixedPoint(FixedPointType::i8()),
    [i8::MIN, 0, i8::MAX]
);
numeric_stored_element_test!(
    numeric_stored_i16_round_trips,
    i16,
    Datatype::FixedPoint(FixedPointType::i16()),
    [i16::MIN, 0, i16::MAX]
);
numeric_stored_element_test!(
    numeric_stored_i32_round_trips,
    i32,
    Datatype::FixedPoint(FixedPointType::i32()),
    [i32::MIN, 0, i32::MAX]
);
numeric_stored_element_test!(
    numeric_stored_i64_round_trips,
    i64,
    Datatype::FixedPoint(FixedPointType::i64()),
    [i64::MIN, 0, i64::MAX]
);
numeric_stored_element_test!(
    numeric_stored_u8_round_trips,
    u8,
    Datatype::FixedPoint(FixedPointType::u8()),
    [0, 7, u8::MAX]
);
numeric_stored_element_test!(
    numeric_stored_u16_round_trips,
    u16,
    Datatype::FixedPoint(FixedPointType::u16()),
    [0, 7, u16::MAX]
);
numeric_stored_element_test!(
    numeric_stored_u32_round_trips,
    u32,
    Datatype::FixedPoint(FixedPointType::u32()),
    [0, 7, u32::MAX]
);
numeric_stored_element_test!(
    numeric_stored_u64_round_trips,
    u64,
    Datatype::FixedPoint(FixedPointType::u64()),
    [0, 7, u64::MAX]
);

#[test]
fn numeric_decoder_converts_big_endian_u16_to_u8() {
    let datatype = Datatype::FixedPoint(
        FixedPointType::new(2, DatatypeByteOrder::BigEndian, false, 0, 16).unwrap(),
    );
    let decoder =
        <<u8 as StoredElement>::Decoder as ElementDecoder<u8>>::parse_decoder(&datatype).unwrap();
    assert_eq!(decoder.decode_scalar(&[0, 42]).unwrap(), 42);
    assert_eq!(decoder.decode_values(&[0, 1, 0, 200]).unwrap(), [1, 200]);
}

#[test]
fn numeric_decoder_rejects_incompatible_datatype() {
    let datatype = ascii_datatype(4);
    let error = <<i32 as StoredElement>::Decoder as ElementDecoder<i32>>::parse_decoder(&datatype)
        .err()
        .expect("expected TypeMismatch");
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "numeric",
            actual: "string",
        }
    );
}

#[test]
fn numeric_decoder_rejects_incomplete_bytes_without_modifying_output() {
    let datatype = Datatype::FixedPoint(FixedPointType::u32());
    let decoder =
        <<u32 as StoredElement>::Decoder as ElementDecoder<u32>>::parse_decoder(&datatype).unwrap();

    let scalar_error = decoder.decode_scalar(&[1, 2, 3]).unwrap_err();
    assert_eq!(
        scalar_error,
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );

    let mut output = vec![99];
    let slice_error = decoder
        .append_values(&[1, 2, 3, 4, 5], &mut output)
        .unwrap_err();
    assert_eq!(
        slice_error,
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 5,
        }
    );
    assert_eq!(output, [99]);
}

#[test]
fn byte_array_stored_element_encodes_and_decodes() {
    let values = [[0u8, 255, 128], [1, 2, 3]];
    let datatype = <[u8; 3] as StoredElement>::stored_datatype().unwrap();
    assert_eq!(
        datatype,
        byte_array_datatype(3, DatatypeByteOrder::LittleEndian)
    );

    let expected_bytes = [0u8, 255, 128, 1, 2, 3];
    assert_eq!(
        <[u8; 3] as StoredElement>::encode_slice(&values),
        expected_bytes
    );
    assert_eq!(
        <[u8; 3] as StoredElement>::encode_fill(values[0]),
        [0, 255, 128]
    );

    let mut prefixed = vec![0x5A];
    <[u8; 3] as StoredElement>::append_encoded(&values, &mut prefixed);
    assert_eq!(prefixed[0], 0x5A);
    assert_eq!(&prefixed[1..], expected_bytes);

    let (borrowed, borrowed_datatype) = <[u8; 3] as StoredElement>::borrowed_encoding(&values)
        .expect("byte arrays borrow encoded bytes")
        .unwrap();
    assert_eq!(borrowed, expected_bytes);
    assert_eq!(borrowed_datatype, datatype);

    let big_endian = byte_array_datatype(3, DatatypeByteOrder::BigEndian);
    assert_eq!(ByteArrayDecoder::<3>::decoded_width(&big_endian), 3);
    let decoder = ByteArrayDecoder::<3>::parse_decoder(&big_endian).unwrap();
    assert_eq!(decoder.decode_scalar(&[9, 8, 7]).unwrap(), [9, 8, 7]);
    assert_eq!(decoder.decode_values(&expected_bytes).unwrap(), values);

    let mut output = vec![[4, 5, 6]];
    decoder.append_values(&expected_bytes, &mut output).unwrap();
    assert_eq!(output, [[4, 5, 6], [0, 255, 128], [1, 2, 3]]);
}

#[rstest]
#[case::wrong_width(byte_array_datatype(2, DatatypeByteOrder::LittleEndian), "array")]
#[case::two_dimensions(
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(FixedPointType::u8()),
            vec![1, 3],
        )
        .unwrap(),
    ),
    "array"
)]
#[case::signed_base(
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(FixedPointType::i8()),
            vec![3],
        )
        .unwrap(),
    ),
    "array"
)]
#[case::two_byte_base(
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(FixedPointType::u16()),
            vec![3],
        )
        .unwrap(),
    ),
    "array"
)]
#[case::narrow_precision(
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(
                FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 7).unwrap(),
            ),
            vec![3],
        )
        .unwrap(),
    ),
    "array"
)]
#[case::nonzero_bit_offset(
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(
                FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 1, 7).unwrap(),
            ),
            vec![3],
        )
        .unwrap(),
    ),
    "array"
)]
#[case::non_array(Datatype::FixedPoint(FixedPointType::u8()), "fixed-point")]
fn byte_array_decoder_rejects_incompatible_datatype(
    #[case] datatype: Datatype,
    #[case] actual: &'static str,
) {
    let error = ByteArrayDecoder::<3>::parse_decoder(&datatype)
        .err()
        .expect("expected TypeMismatch");
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "one-dimensional array of full-width unsigned bytes with matching width",
            actual,
        }
    );
}

#[test]
fn byte_array_rejects_zero_width_and_incomplete_bytes() {
    assert_eq!(
        <[u8; 0] as StoredElement>::stored_datatype().unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );
    assert_eq!(
        <[u8; 0] as StoredElement>::borrowed_encoding(&[])
            .expect("zero-width byte array reports datatype error")
            .unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );
    assert_eq!(
        ByteArrayDecoder::<0>::parse_decoder(&byte_array_datatype(
            1,
            DatatypeByteOrder::LittleEndian
        ))
        .err()
        .expect("expected ZeroSizedDatatype"),
        FormatError::ZeroSizedDatatype { class: 10 }
    );

    let decoder = ByteArrayDecoder::<3>::parse_decoder(&byte_array_datatype(
        3,
        DatatypeByteOrder::LittleEndian,
    ))
    .unwrap();
    assert_eq!(
        decoder.decode_scalar(&[1, 2]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 3,
            actual: 2,
        }
    );
    let mut output = vec![[1, 2, 3]];
    assert_eq!(
        decoder
            .append_values(&[1, 2, 3, 4], &mut output)
            .unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 3,
            actual: 4,
        }
    );
    assert_eq!(output, [[1, 2, 3]]);
}

#[test]
fn fixed_ascii_stored_element_encodes_and_decodes() {
    let values = [
        FixedAscii::<4>::new("ab").unwrap(),
        FixedAscii::<4>::new(b"x\0z").unwrap(),
    ];
    let datatype = <FixedAscii<4> as StoredElement>::stored_datatype().unwrap();
    assert_eq!(datatype, ascii_datatype(4));
    assert!(<FixedAscii<4> as StoredElement>::borrowed_encoding(&values).is_none());

    let expected_bytes = b"ab\0\0x\0z\0";
    assert_eq!(
        <FixedAscii<4> as StoredElement>::encode_slice(&values),
        expected_bytes
    );
    assert_eq!(
        <FixedAscii<4> as StoredElement>::encode_fill(values[0]),
        b"ab\0\0"
    );

    let mut prefixed = vec![0x2A];
    <FixedAscii<4> as StoredElement>::append_encoded(&values, &mut prefixed);
    assert_eq!(prefixed[0], 0x2A);
    assert_eq!(&prefixed[1..], expected_bytes);

    assert_eq!(AsciiDecoder::<4>::decoded_width(&datatype), 4);
    let decoder = AsciiDecoder::<4>::parse_decoder(&datatype).unwrap();
    assert_eq!(decoder.decode_scalar(b"x\0z\0").unwrap(), values[1]);
    assert_eq!(decoder.decode_values(expected_bytes).unwrap(), values);

    let mut output = vec![values[0]];
    decoder.append_values(expected_bytes, &mut output).unwrap();
    assert_eq!(output, [values[0], values[0], values[1]]);
}

#[rstest]
#[case::wrong_width(ascii_datatype(3), "string")]
#[case::utf8(
    Datatype::String(hdf5_pure_core::StringType::new(
        const { core::num::NonZeroU32::new(4).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Utf8,
    )),
    "string"
)]
#[case::space_padded(
    Datatype::String(hdf5_pure_core::StringType::new(
        const { core::num::NonZeroU32::new(4).unwrap() },
        StringPadding::SpacePad,
        CharacterSet::Ascii,
    )),
    "string"
)]
#[case::null_terminated(
    Datatype::String(hdf5_pure_core::StringType::new(
        const { core::num::NonZeroU32::new(4).unwrap() },
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    )),
    "string"
)]
#[case::non_string(Datatype::FixedPoint(FixedPointType::u32()), "fixed-point")]
fn fixed_ascii_decoder_rejects_incompatible_datatype(
    #[case] datatype: Datatype,
    #[case] actual: &'static str,
) {
    let error = AsciiDecoder::<4>::parse_decoder(&datatype)
        .err()
        .expect("expected TypeMismatch");
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "null-padded ASCII string with matching width",
            actual,
        }
    );
}

#[test]
fn fixed_ascii_rejects_zero_width_incomplete_and_non_ascii_bytes() {
    assert_eq!(
        <FixedAscii<0> as StoredElement>::stored_datatype().unwrap_err(),
        FormatError::ZeroFixedStringWidth
    );
    assert_eq!(
        AsciiDecoder::<0>::parse_decoder(&ascii_datatype(1))
            .err()
            .expect("expected ZeroFixedStringWidth"),
        FormatError::ZeroFixedStringWidth
    );

    let decoder = AsciiDecoder::<3>::parse_decoder(&ascii_datatype(3)).unwrap();
    assert_eq!(
        decoder.decode_scalar(b"ab").unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 3,
            actual: 2,
        }
    );
    assert_eq!(
        decoder.decode_scalar(b"a\x80c").unwrap_err(),
        FormatError::InvalidAscii {
            index: 1,
            byte: 0x80,
        }
    );

    let mut output = vec![FixedAscii::<3>::new("ok").unwrap()];
    assert_eq!(
        decoder.append_values(b"abcd", &mut output).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 3,
            actual: 4,
        }
    );
    assert_eq!(output, [FixedAscii::<3>::new("ok").unwrap()]);

    assert_eq!(
        decoder
            .append_values(b"abcde\xFF", &mut output)
            .unwrap_err(),
        FormatError::InvalidAscii {
            index: 5,
            byte: 0xFF,
        }
    );
    assert_eq!(output, [FixedAscii::<3>::new("ok").unwrap()]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn fixed_width_elements_reject_widths_exceeding_u32_max() {
    const OVERFLOW: usize = u32::MAX as usize + 1;
    let expected = FormatError::ValueTooLargeForRepresentation {
        value: OVERFLOW as u64,
        target: "32 bits",
    };

    assert_eq!(
        <[u8; OVERFLOW] as StoredElement>::stored_datatype().unwrap_err(),
        expected
    );
    assert_eq!(
        ByteArrayDecoder::<OVERFLOW>::parse_decoder(&byte_array_datatype(
            1,
            DatatypeByteOrder::LittleEndian,
        ))
        .err()
        .expect("expected ValueTooLargeForRepresentation"),
        expected
    );
    assert_eq!(
        <FixedAscii<OVERFLOW> as StoredElement>::stored_datatype().unwrap_err(),
        expected
    );
    assert_eq!(
        AsciiDecoder::<OVERFLOW>::parse_decoder(&ascii_datatype(1))
            .err()
            .expect("expected ValueTooLargeForRepresentation"),
        expected
    );
}

fn byte_array_datatype(width: u32, order: DatatypeByteOrder) -> Datatype {
    Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::FixedPoint(FixedPointType::new(1, order, false, 0, 8).unwrap()),
            vec![width],
        )
        .unwrap(),
    )
}

fn ascii_datatype(width: u32) -> Datatype {
    Datatype::String(hdf5_pure_core::StringType::new(
        core::num::NonZeroU32::new(width).unwrap(),
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ))
}

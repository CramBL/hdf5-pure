use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::{
    AttrValue, CharacterSet, Datatype, FormatError, OffsetWidth, StringPadding, StringType,
};
use hdf5_pure_format::__private::VariableLengthDescriptor;
use rstest::rstest;

use crate::attr::decode::{self, AttrValueDecodeError, DecodedAttrValue};
use crate::attr::encode;
use crate::fixed_string;

#[rstest]
#[case::i8_scalar(AttrValue::I8(-7), DataspaceType::Scalar, 1)]
#[case::i16_scalar(AttrValue::I16(-300), DataspaceType::Scalar, 2)]
#[case::i32_scalar(AttrValue::I32(-70_000), DataspaceType::Scalar, 4)]
#[case::i64_scalar(AttrValue::I64(i64::MIN), DataspaceType::Scalar, 8)]
#[case::u8_scalar(AttrValue::U8(250), DataspaceType::Scalar, 1)]
#[case::u16_scalar(AttrValue::U16(60_000), DataspaceType::Scalar, 2)]
#[case::u32_scalar(AttrValue::U32(4_000_000_000), DataspaceType::Scalar, 4)]
#[case::u64_scalar(AttrValue::U64(u64::MAX), DataspaceType::Scalar, 8)]
#[case::f32_scalar(AttrValue::F32(1.5), DataspaceType::Scalar, 4)]
#[case::f64_scalar(AttrValue::F64(-2.25), DataspaceType::Scalar, 8)]
#[case::i8_array(AttrValue::I8Array(vec![-1, 2]), DataspaceType::Simple, 2)]
#[case::i16_array(AttrValue::I16Array(vec![-1, 2]), DataspaceType::Simple, 4)]
#[case::i32_array(AttrValue::I32Array(vec![-1, 2]), DataspaceType::Simple, 8)]
#[case::i64_array(AttrValue::I64Array(vec![-1, 2]), DataspaceType::Simple, 16)]
#[case::u8_array(AttrValue::U8Array(vec![1, 2]), DataspaceType::Simple, 2)]
#[case::u16_array(AttrValue::U16Array(vec![1, 2]), DataspaceType::Simple, 4)]
#[case::u32_array(AttrValue::U32Array(vec![1, 2]), DataspaceType::Simple, 8)]
#[case::u64_array(AttrValue::U64Array(vec![1, u64::MAX]), DataspaceType::Simple, 16)]
#[case::f32_array(AttrValue::F32Array(vec![1.5]), DataspaceType::Simple, 4)]
#[case::f64_array(AttrValue::F64Array(vec![1.5, -2.5]), DataspaceType::Simple, 16)]
#[case::empty_i32_array(AttrValue::I32Array(vec![]), DataspaceType::Simple, 0)]
fn numeric_values_round_trip_through_portable_encode_and_decode(
    #[case] value: AttrValue,
    #[case] expected_space: DataspaceType,
    #[case] expected_len: usize,
) {
    let encoded = encode::encode_attr_value(&value).unwrap();
    assert_eq!(encoded.dataspace.space_type(), expected_space);
    assert_eq!(encoded.raw_data.len(), expected_len);

    let decoded = decode::decode_stored_attr_value::<()>(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |_, _| panic!("numeric decode must not resolve variable-length payloads"),
    )
    .unwrap();
    assert_eq!(decoded, DecodedAttrValue::Value(value));
}

#[rstest]
#[case::utf8_scalar(AttrValue::String("mètre".into()), CharacterSet::Utf8, 6, DataspaceType::Scalar, AttrValue::String("mètre".into()))]
#[case::utf8_empty_scalar(
    AttrValue::String(String::new()),
    CharacterSet::Utf8,
    1,
    DataspaceType::Scalar,
    AttrValue::String(String::new())
)]
#[case::ascii_scalar(AttrValue::AsciiString("ok".into()), CharacterSet::Ascii, 2, DataspaceType::Scalar, AttrValue::AsciiString("ok".into()))]
#[case::utf8_sized(AttrValue::string_sized("mètre", 10).unwrap(), CharacterSet::Utf8, 10, DataspaceType::Scalar, AttrValue::string_sized("mètre", 10).unwrap())]
#[case::ascii_sized_implied_width(AttrValue::ascii_string_sized("ok", 2).unwrap(), CharacterSet::Ascii, 2, DataspaceType::Scalar, AttrValue::AsciiString("ok".into()))]
#[case::utf8_array(AttrValue::StringArray(vec!["a".into(), "bc".into()]), CharacterSet::Utf8, 2, DataspaceType::Simple, AttrValue::StringArray(vec!["a".into(), "bc".into()]))]
#[case::ascii_array_sized(AttrValue::ascii_string_array_sized(vec!["a".into(), "bc".into()], 5).unwrap(), CharacterSet::Ascii, 5, DataspaceType::Simple, AttrValue::ascii_string_array_sized(vec!["a".into(), "bc".into()], 5).unwrap())]
fn fixed_strings_round_trip_through_portable_encode_and_decode(
    #[case] value: AttrValue,
    #[case] expected_charset: CharacterSet,
    #[case] expected_width: u32,
    #[case] expected_space: DataspaceType,
    #[case] expected_decoded: AttrValue,
) {
    let encoded = encode::encode_attr_value(&value).unwrap();
    assert_eq!(
        encoded.datatype,
        Datatype::String(StringType::new(
            NonZeroU32::new(expected_width).unwrap(),
            StringPadding::NullPad,
            expected_charset,
        ))
    );
    assert_eq!(encoded.dataspace.space_type(), expected_space);

    let decoded = decode::decode_stored_attr_value::<()>(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |_, _| panic!("fixed string decode must not resolve variable-length payloads"),
    )
    .unwrap();
    assert_eq!(decoded, DecodedAttrValue::Value(expected_decoded));
}

#[rstest]
#[case::utf8_scalar(AttrValue::VarLenString("mètre".into()), vec![Some(b"m\xC3\xA8tre".to_vec())])]
#[case::ascii_scalar(AttrValue::VarLenAsciiString("double".into()), vec![Some(b"double".to_vec())])]
#[case::utf8_array(AttrValue::VarLenStringArray(vec!["one".into(), "two".into()]), vec![Some(b"one".to_vec()), Some(b"two".to_vec())])]
#[case::ascii_array(AttrValue::VarLenAsciiStringArray(vec!["a".into(), "bb".into()]), vec![Some(b"a".to_vec()), Some(b"bb".to_vec())])]
#[case::ascii_char_array(AttrValue::VarLenAsciiCharArray(vec!["x".into(), "yz".into()]), vec![Some(b"x".to_vec()), Some(b"yz".to_vec())])]
fn variable_length_strings_decode_from_supplied_payloads(
    #[case] value: AttrValue,
    #[case] payloads: Vec<Option<Vec<u8>>>,
) {
    let encoded = encode::encode_attr_value(&value).unwrap();
    let expected_lengths: Vec<u32> = payloads
        .iter()
        .map(|payload| {
            payload
                .as_ref()
                .map_or(0, |bytes| u32::try_from(bytes.len()).unwrap())
        })
        .collect();

    let decoded = decode::decode_stored_attr_value::<()>(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |descriptors, visit| {
            let observed: Vec<u32> = descriptors
                .iter()
                .map(VariableLengthDescriptor::element_count)
                .collect();
            assert_eq!(observed, expected_lengths);
            for payload in payloads {
                visit(payload);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(decoded, DecodedAttrValue::Value(value));
}

#[test]
fn variable_length_null_and_lossy_payloads_decode_through_supplied_callback() {
    let encoded = encode::encode_attr_value(&AttrValue::VarLenStringArray(vec![
        String::new(),
        "x".into(),
    ]))
    .unwrap();

    let decoded = decode::decode_stored_attr_value::<()>(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |descriptors, visit| {
            assert_eq!(descriptors.len(), 2);
            visit(None);
            visit(Some(vec![0xFF, b'a']));
            Ok(())
        },
    )
    .unwrap();

    assert_eq!(
        decoded,
        DecodedAttrValue::Value(AttrValue::VarLenStringArray(vec![
            String::new(),
            "\u{FFFD}a".into(),
        ]))
    );
}

#[test]
fn variable_length_payload_resolver_error_propagates_distinct_from_format_error() {
    #[derive(Debug, Eq, PartialEq)]
    enum CallerError {
        Stale,
    }

    let encoded = encode::encode_attr_value(&AttrValue::VarLenString("abc".into())).unwrap();

    let error = decode::decode_stored_attr_value(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |_, _| Err(CallerError::Stale),
    )
    .unwrap_err();

    assert_eq!(error, AttrValueDecodeError::Resolve(CallerError::Stale));

    let format_error = decode::decode_stored_attr_value(
        &encoded.datatype,
        &encoded.dataspace,
        &encoded.raw_data,
        OffsetWidth::Eight,
        |_, _| {
            Err(FormatError::UnexpectedEof {
                expected: 32,
                available: 8,
            })
        },
    )
    .unwrap_err();

    assert_eq!(
        format_error,
        AttrValueDecodeError::Resolve(FormatError::UnexpectedEof {
            expected: 32,
            available: 8,
        })
    );
}

#[rstest]
#[case::ascii_derived(CharacterSet::Ascii, &["north", "s", ""], None, 5, b"norths\0\0\0\0\0\0\0\0\0".as_slice())]
#[case::utf8_explicit(CharacterSet::Utf8, &["é", "a"], Some(4), 4, b"\xc3\xa9\0\0a\0\0\0".as_slice())]
#[case::empty_slice(CharacterSet::Ascii, &[], Some(3), 3, b"".as_slice())]
fn encode_fixed_string_values_builds_datatype_and_padded_bytes(
    #[case] charset: CharacterSet,
    #[case] values: &[&str],
    #[case] explicit_width: Option<u32>,
    #[case] expected_width: u32,
    #[case] expected_bytes: &[u8],
) {
    let width = match explicit_width {
        Some(width) => core_private::checked_fixed_width(values, width).unwrap(),
        None => fixed_string::derived_string_width(values),
    };
    let (datatype, raw) = encode::encode_fixed_string_values(values, width, charset).unwrap();
    assert_eq!(
        datatype,
        Datatype::String(StringType::new(
            NonZeroU32::new(expected_width).unwrap(),
            StringPadding::NullPad,
            charset,
        ))
    );
    assert_eq!(raw, expected_bytes);
}

#[test]
fn encode_fixed_string_values_rejects_overlong_element() {
    let width = NonZeroU32::new(3).unwrap();
    assert_eq!(
        encode::encode_fixed_string_values(&["ok", "long"], width, CharacterSet::Ascii)
            .unwrap_err(),
        FormatError::FixedStringTooLong {
            index: 1,
            len: 4,
            width: 3,
        }
    );
}

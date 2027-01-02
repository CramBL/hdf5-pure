use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::{
    AttrValue, CharacterSet, Datatype, DatatypeByteOrder, DatatypeMemberName, EnumMember,
    EnumerationType, FixedPointType, FloatingPointLayout, FloatingPointType, FormatError,
    MantissaNormalization, OffsetWidth, OpaqueType, StringPadding, StringType,
    VariableLengthStringType, VariableLengthType,
};
use rstest::rstest;

use crate::attr::decode::{self, AttrValueDecodeError, DecodedAttrValue, VlenStringShape};

#[rstest]
#[case::signed_scalar(Datatype::FixedPoint(FixedPointType::i16()), vec![], 2, 0)]
#[case::unsigned_scalar(Datatype::FixedPoint(FixedPointType::u16()), vec![], 2, 0)]
#[case::binary32_scalar(make_f32_type(), vec![], 4, 0)]
#[case::binary64_scalar(make_f64_type(), vec![], 8, 0)]
#[case::signed_element(Datatype::FixedPoint(FixedPointType::i16()), vec![0], 0, 1)]
#[case::unsigned_element(Datatype::FixedPoint(FixedPointType::u16()), vec![0], 0, 1)]
#[case::binary32_element(make_f32_type(), vec![0], 0, 1)]
#[case::binary64_element(make_f64_type(), vec![0], 0, 1)]
#[case::fixed_string(Datatype::String(StringType::new(NonZeroU32::new(2).unwrap(), StringPadding::NullPad, CharacterSet::Utf8)), vec![0], 0, 1)]
fn supported_decoding_errors_keep_their_original_fields(
    #[case] datatype: Datatype,
    #[case] raw: Vec<u8>,
    #[case] expected: usize,
    #[case] actual: usize,
) {
    let error = decode::decode_stored_attr_value::<()>(
        &datatype,
        &Dataspace::scalar(),
        &raw,
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        AttrValueDecodeError::Format(FormatError::DataSizeMismatch { expected, actual })
    );
}

#[test]
fn a_truncated_variable_length_descriptor_reports_its_required_extent() {
    let datatype = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
    ));
    let error = decode::decode_stored_attr_value::<()>(
        &datatype,
        &Dataspace::scalar(),
        &[0; 15],
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        AttrValueDecodeError::Format(FormatError::UnexpectedEof {
            expected: 16,
            available: 15,
        })
    );
}

#[rstest]
#[case::signed(Datatype::FixedPoint(FixedPointType::i16()), AttrValue::I16Array(vec![]))]
#[case::unsigned(Datatype::FixedPoint(FixedPointType::u16()), AttrValue::U16Array(vec![]))]
#[case::binary32(make_f32_type(), AttrValue::F32Array(vec![]))]
#[case::binary64(make_f64_type(), AttrValue::F64Array(vec![]))]
#[case::variable_length_utf8(make_vlen_string_type(CharacterSet::Utf8), AttrValue::VarLenStringArray(vec![]))]
#[case::variable_length_ascii(make_vlen_string_type(CharacterSet::Ascii), AttrValue::VarLenAsciiStringArray(vec![]))]
#[case::fixed_string(Datatype::String(StringType::new(NonZeroU32::new(2).unwrap(), StringPadding::NullPad, CharacterSet::Utf8)), AttrValue::string_array_sized(vec![], 2).unwrap())]
fn empty_arrays_remain_decoded_values(
    #[case] datatype: Datatype,
    #[case] value: AttrValue,
    #[values(DataspaceType::Simple, DataspaceType::Null)] space: DataspaceType,
) {
    let dims = if space == DataspaceType::Simple {
        vec![0]
    } else {
        vec![]
    };
    let dataspace = Dataspace::new(space, dims, None).unwrap();
    assert_eq!(
        decode::decode_stored_attr_value::<()>(
            &datatype,
            &dataspace,
            &[],
            OffsetWidth::Eight,
            |_, _| panic!("empty array must not resolve variable-length payloads"),
        )
        .unwrap(),
        DecodedAttrValue::Value(value)
    );
}

#[rstest]
#[case::opaque(Datatype::Opaque(OpaqueType::untagged(NonZeroU32::MIN)))]
#[case::wide_integer(Datatype::FixedPoint(FixedPointType::new(16, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap()))]
#[case::wide_float(Datatype::FloatingPoint(FloatingPointType::from_layout(16, DatatypeByteOrder::LittleEndian, FloatingPointLayout::IEEE754_BINARY64).unwrap()))]
#[case::float16(make_custom_float(
    2,
    16,
    15,
    10,
    5,
    0,
    10,
    15,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::bfloat16(make_custom_float(
    2,
    16,
    15,
    7,
    8,
    0,
    7,
    127,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::float8_e4m3(make_custom_float(
    1,
    8,
    7,
    3,
    4,
    0,
    3,
    7,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::float8_e5m2(make_custom_float(
    1,
    8,
    7,
    2,
    5,
    0,
    2,
    15,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::float6_e2m3(make_custom_float(
    1,
    6,
    5,
    3,
    2,
    0,
    3,
    1,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::float4_e2m1(make_custom_float(
    1,
    4,
    3,
    1,
    2,
    0,
    1,
    1,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::non_ieee_f32(make_custom_float(
    4,
    32,
    31,
    23,
    8,
    0,
    23,
    128,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::non_ieee_f64(make_custom_float(
    8,
    64,
    63,
    52,
    11,
    0,
    52,
    1024,
    MantissaNormalization::ImpliedLeadingOne
))]
#[case::non_string_vlen_sequence(Datatype::VariableLength(VariableLengthType::sequence(
    Datatype::FixedPoint(FixedPointType::i32())
)))]
fn unsupported_representations_are_distinct_from_decoding_errors(#[case] datatype: Datatype) {
    assert_eq!(
        decode::decode_stored_attr_value::<()>(
            &datatype,
            &Dataspace::scalar(),
            &[0; 16],
            OffsetWidth::Eight,
            |_, _| panic!("unsupported datatype must not resolve variable-length payloads"),
        )
        .unwrap(),
        DecodedAttrValue::Unsupported
    );
}

#[rstest]
#[case::vax_binary32(
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(DatatypeByteOrder::Vax)),
    vec![0; 4]
)]
#[case::vax_binary64(
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(DatatypeByteOrder::Vax)),
    vec![0; 8]
)]
fn supported_ieee_float_layouts_with_vax_byte_order_return_decoding_errors(
    #[case] datatype: Datatype,
    #[case] raw: Vec<u8>,
) {
    let error = decode::decode_stored_attr_value::<()>(
        &datatype,
        &Dataspace::scalar(),
        &raw,
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        AttrValueDecodeError::Format(FormatError::UnsupportedVaxByteOrder)
    );
}

#[rstest]
#[case::signed_scalar(vec![128], true, AttrValue::I64(128))]
#[case::signed_array(vec![1, 128], false, AttrValue::I64Array(vec![1, 128]))]
fn signed_integer_narrowing_keeps_the_wider_fallback(
    #[case] values: Vec<i64>,
    #[case] scalar: bool,
    #[case] expected: AttrValue,
) {
    assert_eq!(
        decode::signed_attr_value(values, scalar, 1).unwrap(),
        expected
    );
}

#[rstest]
#[case::unsigned_scalar(vec![256], true, AttrValue::U64(256))]
#[case::unsigned_array(vec![1, 256], false, AttrValue::U64Array(vec![1, 256]))]
fn unsigned_integer_narrowing_keeps_the_wider_fallback(
    #[case] values: Vec<u64>,
    #[case] scalar: bool,
    #[case] expected: AttrValue,
) {
    assert_eq!(
        decode::unsigned_attr_value(values, scalar, 1).unwrap(),
        expected
    );
}

#[test]
fn a_slot_narrower_than_its_decoded_text_is_not_reported_as_padded() {
    let value = decode_raw(
        &Datatype::String(StringType::new(
            NonZeroU32::new(2).unwrap(),
            StringPadding::NullPad,
            CharacterSet::Ascii,
        )),
        &[0xB0, b'C'],
        vec![],
    )
    .expect("a fixed ASCII attribute decodes");

    assert_eq!(
        value,
        AttrValue::AsciiString("\u{FFFD}C".into()),
        "a slot its own text does not fit must not claim a width"
    );
    assert!(
        value.as_str().is_some_and(|s| s.len() > 2),
        "the case only bites because the decoded text outgrew the slot"
    );
}

#[test]
fn an_enum_attribute_decodes_as_its_base_type() {
    let h5py_bool = Datatype::Enumeration(
        EnumerationType::new(
            FixedPointType::i8(),
            vec![
                EnumMember::new(DatatypeMemberName::from(c"FALSE"), vec![0]),
                EnumMember::new(DatatypeMemberName::from(c"TRUE"), vec![1]),
            ],
        )
        .unwrap(),
    );

    assert_eq!(decode_raw(&h5py_bool, &[1], vec![]), Some(AttrValue::I8(1)));
    assert_eq!(
        decode_raw(&h5py_bool, &[1, 0, 1], vec![3]),
        Some(AttrValue::I8Array(vec![1, 0, 1]))
    );
}

#[test]
fn an_unsigned_enum_attribute_keeps_its_base_signedness_and_width() {
    let mode = Datatype::Enumeration(
        EnumerationType::new(
            FixedPointType::u16(),
            vec![
                EnumMember::new(DatatypeMemberName::from(c"low"), 1_u16.to_le_bytes().into()),
                EnumMember::new(
                    DatatypeMemberName::from(c"high"),
                    40_000_u16.to_le_bytes().into(),
                ),
            ],
        )
        .unwrap(),
    );

    assert_eq!(
        decode_raw(&mode, &40_000_u16.to_le_bytes(), vec![]),
        Some(AttrValue::U16(40_000))
    );
}

#[test]
fn only_a_sequence_of_ascii_chars_claims_the_matlab_shape() {
    let char_base = Datatype::String(StringType::new(
        NonZeroU32::MIN,
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ));
    let int_base = Datatype::FixedPoint(
        FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
    );

    assert_eq!(
        decode::vlen_string_shape(&VariableLengthType::sequence(char_base.clone())),
        VlenStringShape::AsciiCharSequence
    );
    assert_eq!(
        decode::vlen_string_shape(&VariableLengthType::String(
            VariableLengthStringType::with_base_type(
                StringPadding::NullTerminate,
                CharacterSet::Ascii,
                char_base.clone()
            )
            .unwrap()
        )),
        VlenStringShape::Ascii
    );
    assert_eq!(
        decode::vlen_string_shape(&VariableLengthType::String(
            VariableLengthStringType::with_base_type(
                StringPadding::NullTerminate,
                CharacterSet::Utf8,
                char_base
            )
            .unwrap()
        )),
        VlenStringShape::Utf8
    );
    assert_eq!(
        decode::vlen_string_shape(&VariableLengthType::String(
            VariableLengthStringType::with_base_type(
                StringPadding::NullTerminate,
                CharacterSet::Ascii,
                int_base.clone()
            )
            .unwrap()
        )),
        VlenStringShape::Ascii
    );
    assert_eq!(
        decode::vlen_string_shape(&VariableLengthType::String(
            VariableLengthStringType::with_base_type(
                StringPadding::NullTerminate,
                CharacterSet::Utf8,
                int_base
            )
            .unwrap()
        )),
        VlenStringShape::Utf8
    );
}

#[test]
fn a_width_with_no_rust_integer_widens() {
    let three_byte = Datatype::FixedPoint(
        FixedPointType::new(3, DatatypeByteOrder::LittleEndian, false, 0, 24).unwrap(),
    );
    assert_eq!(
        decode_raw(&three_byte, &[0xFF, 0xFF, 0xFF], vec![]),
        Some(AttrValue::U64(0x00FF_FFFF))
    );
    assert_eq!(
        decode_raw(&three_byte, &[1, 0, 0, 2, 0, 0], vec![2]),
        Some(AttrValue::U64Array(vec![1, 2]))
    );
}

fn make_f32_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    ))
}

fn make_f64_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    ))
}

fn make_custom_float(
    size: u32,
    bit_precision: u16,
    sign_location: u8,
    exponent_location: u8,
    exponent_size: u8,
    mantissa_location: u8,
    mantissa_size: u8,
    exponent_bias: u32,
    mantissa_normalization: MantissaNormalization,
) -> Datatype {
    Datatype::FloatingPoint(
        FloatingPointType::builder()
            .size(size)
            .byte_order(DatatypeByteOrder::LittleEndian)
            .mantissa_normalization(mantissa_normalization)
            .sign_location(sign_location)
            .bit_offset(0)
            .bit_precision(bit_precision)
            .exponent_location(exponent_location)
            .exponent_size(exponent_size)
            .mantissa_location(mantissa_location)
            .mantissa_size(mantissa_size)
            .exponent_bias(exponent_bias)
            .build()
            .unwrap(),
    )
}

fn make_vlen_string_type(charset: CharacterSet) -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        charset,
    ))
}

fn decode_raw(datatype: &Datatype, raw_data: &[u8], dimensions: Vec<u64>) -> Option<AttrValue> {
    let dataspace = if dimensions.is_empty() {
        Dataspace::scalar()
    } else {
        Dataspace::simple(dimensions, None).unwrap()
    };
    match decode::decode_stored_attr_value::<()>(
        datatype,
        &dataspace,
        raw_data,
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap()
    {
        DecodedAttrValue::Value(value) => Some(value),
        DecodedAttrValue::Unsupported => None,
    }
}

use alloc::vec;
use alloc::vec::Vec;

use rstest::rstest;

use crate::AttrValue;
use crate::dataspace::{Dataspace, DataspaceType};
use crate::datatype::{CharacterSet, Datatype, StringPadding};
use crate::error::FormatError;
use crate::type_builders::{self, EnumTypeBuilder};
use crate::types::attr_decode::{self, DecodedAttrValue, VlenStringShape};
use crate::width::OffsetWidth;
use crate::{
    DatatypeByteOrder, FixedPointType, FloatingPointLayout, FloatingPointType,
    VariableLengthStringType, VariableLengthType,
};

#[rstest]
#[case::signed_scalar(type_builders::make_i16_type(), vec![], 2, 0)]
#[case::unsigned_scalar(type_builders::make_u16_type(), vec![], 2, 0)]
#[case::binary32_scalar(type_builders::make_f32_type(), vec![], 4, 0)]
#[case::binary64_scalar(type_builders::make_f64_type(), vec![], 8, 0)]
#[case::signed_element(type_builders::make_i16_type(), vec![0], 0, 1)]
#[case::unsigned_element(type_builders::make_u16_type(), vec![0], 0, 1)]
#[case::binary32_element(type_builders::make_f32_type(), vec![0], 0, 1)]
#[case::binary64_element(type_builders::make_f64_type(), vec![0], 0, 1)]
#[case::fixed_string(Datatype::String { size: 2, padding: StringPadding::NullPad, charset: CharacterSet::Utf8 }, vec![0], 0, 1)]
fn supported_decoding_errors_keep_their_original_fields(
    #[case] datatype: Datatype,
    #[case] raw: Vec<u8>,
    #[case] expected: usize,
    #[case] actual: usize,
) {
    let error = attr_decode::decode_stored_attr_value(
        &datatype,
        &Dataspace::scalar(),
        &raw,
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap_err();
    assert_eq!(error, FormatError::DataSizeMismatch { expected, actual });
}

#[test]
fn a_truncated_variable_length_descriptor_reports_its_required_extent() {
    let datatype = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
    ));
    let error = attr_decode::decode_stored_attr_value(
        &datatype,
        &Dataspace::scalar(),
        &[0; 15],
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::UnexpectedEof {
            expected: 16,
            available: 15,
        }
    );
}

#[rstest]
#[case::signed(type_builders::make_i16_type(), AttrValue::I16Array(vec![]))]
#[case::unsigned(type_builders::make_u16_type(), AttrValue::U16Array(vec![]))]
#[case::binary32(type_builders::make_f32_type(), AttrValue::F32Array(vec![]))]
#[case::binary64(type_builders::make_f64_type(), AttrValue::F64Array(vec![]))]
#[case::variable_length_utf8(type_builders::make_vlen_string_type(CharacterSet::Utf8), AttrValue::VarLenStringArray(vec![]))]
#[case::variable_length_ascii(type_builders::make_vlen_string_type(CharacterSet::Ascii), AttrValue::VarLenAsciiStringArray(vec![]))]
#[case::fixed_string(Datatype::String { size: 2, padding: StringPadding::NullPad, charset: CharacterSet::Utf8 }, AttrValue::string_array_sized(vec![], 2).unwrap())]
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
        attr_decode::decode_stored_attr_value(
            &datatype,
            &dataspace,
            &[],
            OffsetWidth::Eight,
            |_, _| { panic!("empty array must not resolve variable-length payloads") }
        )
        .unwrap(),
        DecodedAttrValue::Value(value)
    );
}

#[rstest]
#[case::opaque(Datatype::Opaque { size: 1, tag: vec![] })]
#[case::wide_integer(Datatype::FixedPoint(FixedPointType::new(16, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap()))]
#[case::wide_float(Datatype::FloatingPoint(FloatingPointType::from_layout(16, DatatypeByteOrder::LittleEndian, FloatingPointLayout::IEEE754_BINARY64).unwrap()))]
#[case::non_string_vlen_sequence(Datatype::VariableLength(VariableLengthType::sequence(
    type_builders::make_i32_type()
)))]
fn unsupported_representations_are_distinct_from_decoding_errors(#[case] datatype: Datatype) {
    assert_eq!(
        attr_decode::decode_stored_attr_value(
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
#[case::signed_scalar(vec![128], true, AttrValue::I64(128))]
#[case::signed_array(vec![1, 128], false, AttrValue::I64Array(vec![1, 128]))]
fn signed_integer_narrowing_keeps_the_wider_fallback(
    #[case] values: Vec<i64>,
    #[case] scalar: bool,
    #[case] expected: AttrValue,
) {
    assert_eq!(
        attr_decode::signed_attr_value(values, scalar, 1).unwrap(),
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
        attr_decode::unsigned_attr_value(values, scalar, 1).unwrap(),
        expected
    );
}

#[test]
fn a_slot_narrower_than_its_decoded_text_is_not_reported_as_padded() {
    let value = decode_raw(
        Datatype::String {
            size: 2,
            padding: StringPadding::NullPad,
            charset: CharacterSet::Ascii,
        },
        vec![0xB0, b'C'],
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
    let h5py_bool = EnumTypeBuilder::with_base(type_builders::make_i8_type())
        .value("FALSE", 0)
        .value("TRUE", 1)
        .build()
        .unwrap();

    assert_eq!(
        decode_raw(h5py_bool.clone(), vec![1], vec![]),
        Some(AttrValue::I8(1))
    );
    assert_eq!(
        decode_raw(h5py_bool, vec![1, 0, 1], vec![3]),
        Some(AttrValue::I8Array(vec![1, 0, 1]))
    );
}

#[test]
fn an_unsigned_enum_attribute_keeps_its_base_signedness_and_width() {
    let mode = EnumTypeBuilder::with_base(type_builders::make_u16_type())
        .value("low", 1)
        .value("high", 40_000)
        .build()
        .unwrap();

    assert_eq!(
        decode_raw(mode, 40_000_u16.to_le_bytes().to_vec(), vec![]),
        Some(AttrValue::U16(40_000))
    );
}

#[test]
fn only_a_sequence_of_ascii_chars_claims_the_matlab_shape() {
    let char_base = Datatype::String {
        size: 1,
        padding: StringPadding::NullTerminate,
        charset: CharacterSet::Ascii,
    };
    let int_base = Datatype::FixedPoint(
        FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
    );

    assert_eq!(
        attr_decode::vlen_string_shape(&VariableLengthType::sequence(char_base.clone())),
        VlenStringShape::AsciiCharSequence
    );
    assert_eq!(
        attr_decode::vlen_string_shape(&VariableLengthType::String(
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
        attr_decode::vlen_string_shape(&VariableLengthType::String(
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
        attr_decode::vlen_string_shape(&VariableLengthType::String(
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
        attr_decode::vlen_string_shape(&VariableLengthType::String(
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
        decode_raw(three_byte.clone(), vec![0xFF, 0xFF, 0xFF], vec![]),
        Some(AttrValue::U64(0x00FF_FFFF))
    );
    assert_eq!(
        decode_raw(three_byte, vec![1, 0, 0, 2, 0, 0], vec![2]),
        Some(AttrValue::U64Array(vec![1, 2]))
    );
}

fn decode_raw(datatype: Datatype, raw_data: Vec<u8>, dimensions: Vec<u64>) -> Option<AttrValue> {
    let dataspace = if dimensions.is_empty() {
        Dataspace::scalar()
    } else {
        Dataspace::simple(dimensions, None).unwrap()
    };
    match attr_decode::decode_stored_attr_value(
        &datatype,
        &dataspace,
        &raw_data,
        OffsetWidth::Eight,
        |_, _| panic!("unexpected variable-length payload resolution"),
    )
    .unwrap()
    {
        DecodedAttrValue::Value(value) => Some(value),
        DecodedAttrValue::Unsupported => None,
    }
}

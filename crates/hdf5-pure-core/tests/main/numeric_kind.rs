use core::hash::{Hash as _, Hasher as _};
use core::num::NonZeroU32;
use std::collections::HashSet;
use std::hash::DefaultHasher;

use hdf5_pure_core::{
    ArrayType, BitFieldType, CharacterSet, ComplexType, CompoundMember, CompoundType, Datatype,
    DatatypeByteOrder, DatatypeMemberName, EnumerationType, FixedPointType, FloatingPointLayout,
    FloatingPointType, MantissaNormalization, NumericKind, OpaqueType, ReferenceKind,
    ReferenceType, StringPadding, StringType, TimeType, VariableLengthType,
};
use rstest::rstest;

#[rstest]
#[case::i8(1, true, 8, NumericKind::I8)]
#[case::i16(2, true, 16, NumericKind::I16)]
#[case::i32(4, true, 32, NumericKind::I32)]
#[case::i64(8, true, 64, NumericKind::I64)]
#[case::u8(1, false, 8, NumericKind::U8)]
#[case::u16(2, false, 16, NumericKind::U16)]
#[case::u32(4, false, 32, NumericKind::U32)]
#[case::u64(8, false, 64, NumericKind::U64)]
fn numeric_kind_matches_standard_fixed_point_types(
    #[case] size: u32,
    #[case] signed: bool,
    #[case] precision: u16,
    #[case] expected: NumericKind,
    #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
    order: DatatypeByteOrder,
) {
    let plain =
        Datatype::FixedPoint(FixedPointType::new(size, order, signed, 0, precision).unwrap());
    let padded = Datatype::FixedPoint(
        FixedPointType::new(size, order, signed, 0, precision)
            .unwrap()
            .with_padding(true, true),
    );
    assert_eq!(plain.numeric_kind(), Some(expected));
    assert_eq!(padded.numeric_kind(), Some(expected));
}

#[rstest]
#[case::f32(4, FloatingPointLayout::IEEE754_BINARY32, NumericKind::F32)]
#[case::f64(8, FloatingPointLayout::IEEE754_BINARY64, NumericKind::F64)]
fn numeric_kind_matches_standard_ieee_floating_point_types(
    #[case] size: u32,
    #[case] layout: FloatingPointLayout,
    #[case] expected: NumericKind,
    #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
    order: DatatypeByteOrder,
) {
    let plain =
        Datatype::FloatingPoint(FloatingPointType::from_layout(size, order, layout).unwrap());
    let padded = Datatype::FloatingPoint(
        FloatingPointType::from_layout(size, order, layout)
            .unwrap()
            .with_padding(true, true, true),
    );
    assert_eq!(plain.numeric_kind(), Some(expected));
    assert_eq!(padded.numeric_kind(), Some(expected));
}

#[test]
fn datatype_scalar_constructors_evaluate_in_const_and_match_payload_types() {
    const F32: Datatype = Datatype::f32();
    const F64: Datatype = Datatype::f64();
    const I8: Datatype = Datatype::i8();
    const I16: Datatype = Datatype::i16();
    const I32: Datatype = Datatype::i32();
    const I64: Datatype = Datatype::i64();
    const U8: Datatype = Datatype::u8();
    const U16: Datatype = Datatype::u16();
    const U32: Datatype = Datatype::u32();
    const U64: Datatype = Datatype::u64();

    assert_eq!(F32, Datatype::FloatingPoint(FloatingPointType::f32()));
    assert_eq!(F64, Datatype::FloatingPoint(FloatingPointType::f64()));
    assert_eq!(I8, Datatype::FixedPoint(FixedPointType::i8()));
    assert_eq!(I16, Datatype::FixedPoint(FixedPointType::i16()));
    assert_eq!(I32, Datatype::FixedPoint(FixedPointType::i32()));
    assert_eq!(I64, Datatype::FixedPoint(FixedPointType::i64()));
    assert_eq!(U8, Datatype::FixedPoint(FixedPointType::u8()));
    assert_eq!(U16, Datatype::FixedPoint(FixedPointType::u16()));
    assert_eq!(U32, Datatype::FixedPoint(FixedPointType::u32()));
    assert_eq!(U64, Datatype::FixedPoint(FixedPointType::u64()));

    assert_eq!(F32.numeric_kind(), Some(NumericKind::F32));
    assert_eq!(F64.numeric_kind(), Some(NumericKind::F64));
    assert_eq!(I8.numeric_kind(), Some(NumericKind::I8));
    assert_eq!(I16.numeric_kind(), Some(NumericKind::I16));
    assert_eq!(I32.numeric_kind(), Some(NumericKind::I32));
    assert_eq!(I64.numeric_kind(), Some(NumericKind::I64));
    assert_eq!(U8.numeric_kind(), Some(NumericKind::U8));
    assert_eq!(U16.numeric_kind(), Some(NumericKind::U16));
    assert_eq!(U32.numeric_kind(), Some(NumericKind::U32));
    assert_eq!(U64.numeric_kind(), Some(NumericKind::U64));
}

#[test]
fn numeric_kind_evaluates_in_const_context() {
    const F32_KIND: Option<NumericKind> =
        Datatype::FloatingPoint(FloatingPointType::f32()).numeric_kind();
    const I32_KIND: Option<NumericKind> =
        Datatype::FixedPoint(FixedPointType::i32()).numeric_kind();
    const COMPLEX_KIND: Option<NumericKind> = Datatype::Complex(ComplexType::f64()).numeric_kind();
    assert_eq!(F32_KIND, Some(NumericKind::F32));
    assert_eq!(I32_KIND, Some(NumericKind::I32));
    assert_eq!(COMPLEX_KIND, None);
}

#[rstest]
#[case::vax_binary32(Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
    DatatypeByteOrder::Vax,
)))]
#[case::vax_binary64(Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
    DatatypeByteOrder::Vax,
)))]
#[case::binary16_le(Datatype::FloatingPoint(FloatingPointType::ieee754_binary16(
    DatatypeByteOrder::LittleEndian,
)))]
#[case::binary16_be(Datatype::FloatingPoint(FloatingPointType::ieee754_binary16(
    DatatypeByteOrder::BigEndian,
)))]
#[case::wide_float_with_binary32_layout(Datatype::FloatingPoint(
    FloatingPointType::from_layout(
        8,
        DatatypeByteOrder::LittleEndian,
        FloatingPointLayout::IEEE754_BINARY32,
    )
    .unwrap(),
))]
#[case::non_ieee_bias(Datatype::FloatingPoint(
    FloatingPointType::builder()
        .size(4)
        .byte_order(DatatypeByteOrder::LittleEndian)
        .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
        .sign_location(31)
        .bit_offset(0)
        .bit_precision(32)
        .exponent_location(23)
        .exponent_size(8)
        .mantissa_location(0)
        .mantissa_size(23)
        .exponent_bias(128)
        .build()
        .unwrap(),
))]
#[case::non_ieee_normalization(Datatype::FloatingPoint(
    FloatingPointType::builder()
        .size(4)
        .byte_order(DatatypeByteOrder::LittleEndian)
        .mantissa_normalization(MantissaNormalization::Unnormalized)
        .sign_location(31)
        .bit_offset(0)
        .bit_precision(32)
        .exponent_location(23)
        .exponent_size(8)
        .mantissa_location(0)
        .mantissa_size(23)
        .exponent_bias(127)
        .build()
        .unwrap(),
))]
#[case::shifted_float(Datatype::FloatingPoint(
    FloatingPointType::builder()
        .size(8)
        .byte_order(DatatypeByteOrder::LittleEndian)
        .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
        .sign_location(39)
        .bit_offset(8)
        .bit_precision(32)
        .exponent_location(31)
        .exponent_size(8)
        .mantissa_location(8)
        .mantissa_size(23)
        .exponent_bias(127)
        .build()
        .unwrap(),
))]
#[case::partial_precision_int(Datatype::FixedPoint(
    FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 24).unwrap(),
))]
#[case::shifted_int(Datatype::FixedPoint(
    FixedPointType::new(4, DatatypeByteOrder::LittleEndian, false, 8, 16).unwrap(),
))]
#[case::three_byte_int(Datatype::FixedPoint(
    FixedPointType::new(3, DatatypeByteOrder::LittleEndian, true, 0, 24).unwrap(),
))]
#[case::sixteen_byte_int(Datatype::FixedPoint(
    FixedPointType::new(16, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap(),
))]
fn numeric_kind_returns_none_for_nonstandard_numeric_types(#[case] datatype: Datatype) {
    assert_eq!(datatype.numeric_kind(), None);
}

#[rstest]
#[case::time(Datatype::Time(
    TimeType::new(8, DatatypeByteOrder::LittleEndian, 64).unwrap(),
))]
#[case::string(Datatype::String(StringType::new(
    const { NonZeroU32::new(8).unwrap() },
    StringPadding::NullPad,
    CharacterSet::Utf8,
)))]
#[case::bit_field(Datatype::BitField(
    BitFieldType::new(4, DatatypeByteOrder::LittleEndian, 0, 32).unwrap(),
))]
#[case::opaque(Datatype::Opaque(OpaqueType::untagged(
    const { NonZeroU32::new(4).unwrap() },
)))]
#[case::compound(Datatype::Compound(
    CompoundType::new(
        const { NonZeroU32::new(4).unwrap() },
        vec![CompoundMember::new(
            DatatypeMemberName::from(c"x"),
            0,
            Datatype::FixedPoint(FixedPointType::i32()),
        )],
    )
    .unwrap(),
))]
#[case::reference(Datatype::Reference(ReferenceType::new(
    const { NonZeroU32::new(8).unwrap() },
    ReferenceKind::Object,
)))]
#[case::enumeration(Datatype::Enumeration(
    EnumerationType::new(FixedPointType::i32(), Vec::new()).unwrap(),
))]
#[case::variable_length(Datatype::VariableLength(VariableLengthType::string(
    StringPadding::NullTerminate,
    CharacterSet::Utf8,
)))]
#[case::array(Datatype::Array(
    ArrayType::new(Datatype::FixedPoint(FixedPointType::i32()), vec![4]).unwrap(),
))]
#[case::complex(Datatype::Complex(ComplexType::f64()))]
fn numeric_kind_returns_none_for_nonnumeric_classes(#[case] datatype: Datatype) {
    assert_eq!(datatype.numeric_kind(), None);
}

#[test]
fn numeric_kind_implements_copy_eq_and_hash_consistently() {
    let kinds = [
        NumericKind::F32,
        NumericKind::F64,
        NumericKind::I8,
        NumericKind::I16,
        NumericKind::I32,
        NumericKind::I64,
        NumericKind::U8,
        NumericKind::U16,
        NumericKind::U32,
        NumericKind::U64,
    ];
    let mut set = HashSet::new();
    for kind in kinds {
        let copied = kind;
        assert_eq!(kind, copied);
        let mut left = DefaultHasher::new();
        kind.hash(&mut left);
        let mut right = DefaultHasher::new();
        copied.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
        assert!(set.insert(kind));
    }
    assert_eq!(set.len(), kinds.len());
}

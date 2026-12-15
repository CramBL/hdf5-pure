use core::num::NonZeroU32;

use hdf5_pure_core::{
    ArrayType, BitFieldType, CharacterSet, ComplexType, CompoundMember, CompoundType, Datatype,
    DatatypeByteOrder, DatatypeMemberName, EnumerationType, FixedPointType, FloatingPointType,
    FormatError, OffsetWidth, OpaqueType, ReferenceKind, ReferenceType, StringPadding, StringType,
    TimeType, VariableLengthType,
};
use rstest::rstest;

fn variable_length_sequence() -> Datatype {
    Datatype::VariableLength(VariableLengthType::sequence(Datatype::FixedPoint(
        FixedPointType::u8(),
    )))
}

fn variable_length_string() -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ))
}

#[rstest]
#[case::two(OffsetWidth::Two, 10)]
#[case::four(OffsetWidth::Four, 12)]
#[case::eight(OffsetWidth::Eight, 16)]
fn variable_length_stored_size_matches_descriptor_width(
    #[case] offset_width: OffsetWidth,
    #[case] expected: u32,
) {
    for datatype in [variable_length_sequence(), variable_length_string()] {
        assert_eq!(datatype.fixed_size(), None);
        assert_eq!(datatype.stored_size(offset_width).unwrap().get(), expected);
    }
}

#[rstest]
#[case::two(OffsetWidth::Two, 10)]
#[case::four(OffsetWidth::Four, 12)]
#[case::eight(OffsetWidth::Eight, 16)]
fn variable_length_array_stored_size_scales_with_offset_width(
    #[case] offset_width: OffsetWidth,
    #[case] descriptor_size: u32,
) {
    let flat = Datatype::Array(ArrayType::new(variable_length_sequence(), vec![2, 3]).unwrap());
    assert_eq!(flat.fixed_size(), None);
    assert_eq!(
        flat.stored_size(offset_width).unwrap().get(),
        descriptor_size * 6
    );

    let inner = Datatype::Array(ArrayType::new(variable_length_string(), vec![3]).unwrap());
    let nested = Datatype::Array(ArrayType::new(inner, vec![4]).unwrap());
    assert_eq!(nested.fixed_size(), None);
    assert_eq!(
        nested.stored_size(offset_width).unwrap().get(),
        descriptor_size * 12
    );
}

#[test]
fn variable_length_array_stored_size_rejects_u32_overflow() {
    let count_two_only = u32::MAX / 10;
    let array =
        Datatype::Array(ArrayType::new(variable_length_sequence(), vec![count_two_only]).unwrap());
    assert_eq!(array.fixed_size(), None);
    assert_eq!(
        array.stored_size(OffsetWidth::Two).unwrap().get(),
        count_two_only * 10
    );
    assert_eq!(
        array.stored_size(OffsetWidth::Four).unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(count_two_only) * 12,
            length_size: 4,
        }
    );
    assert_eq!(
        array.stored_size(OffsetWidth::Eight).unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(count_two_only) * 16,
            length_size: 4,
        }
    );

    let count_up_to_four = u32::MAX / 12;
    let array =
        Datatype::Array(ArrayType::new(variable_length_string(), vec![count_up_to_four]).unwrap());
    assert_eq!(array.fixed_size(), None);
    assert_eq!(
        array.stored_size(OffsetWidth::Two).unwrap().get(),
        count_up_to_four * 10
    );
    assert_eq!(
        array.stored_size(OffsetWidth::Four).unwrap().get(),
        count_up_to_four * 12
    );
    assert_eq!(
        array.stored_size(OffsetWidth::Eight).unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(count_up_to_four) * 16,
            length_size: 4,
        }
    );
}

#[rstest]
#[case::fixed_point(Datatype::FixedPoint(FixedPointType::i32()), 4)]
#[case::floating_point(Datatype::FloatingPoint(FloatingPointType::f64()), 8)]
#[case::time(
    Datatype::Time(TimeType::new(
        8,
        DatatypeByteOrder::LittleEndian,
        64,
    ).unwrap()),
    8
)]
#[case::string(
    Datatype::String(StringType::new(
        const { NonZeroU32::new(12).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Utf8,
    )),
    12
)]
#[case::bit_field(
    Datatype::BitField(BitFieldType::new(
        2,
        DatatypeByteOrder::LittleEndian,
        0,
        16,
    ).unwrap()),
    2
)]
#[case::opaque(
    Datatype::Opaque(OpaqueType::untagged(const { NonZeroU32::new(7).unwrap() })),
    7
)]
#[case::compound(
    Datatype::Compound(CompoundType::new(
        const { NonZeroU32::new(16).unwrap() },
        vec![CompoundMember::new(
            DatatypeMemberName::from(c"value"),
            0,
            variable_length_string(),
        )],
    ).unwrap()),
    16
)]
#[case::object_reference(
    Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    )),
    8
)]
#[case::region_reference(
    Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(12).unwrap() },
        ReferenceKind::DatasetRegion,
    )),
    12
)]
#[case::enumeration(
    Datatype::Enumeration(EnumerationType::new(FixedPointType::i32(), Vec::new()).unwrap()),
    4
)]
#[case::complex(Datatype::Complex(ComplexType::f64()), 16)]
#[case::array(
    Datatype::Array(ArrayType::new(Datatype::FixedPoint(FixedPointType::i32()), vec![2, 3]).unwrap()),
    24
)]
#[case::nested_array(
    Datatype::Array(
        ArrayType::new(
            Datatype::Array(ArrayType::new(Datatype::FixedPoint(FixedPointType::i16()), vec![3]).unwrap()),
            vec![2],
        )
        .unwrap()
    ),
    12
)]
fn fixed_size_matches_stored_size_across_offset_widths(
    #[case] datatype: Datatype,
    #[case] expected: u32,
) {
    let expected = NonZeroU32::new(expected).unwrap();
    assert_eq!(datatype.fixed_size(), Some(expected));
    for offset_width in [OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight] {
        assert_eq!(datatype.stored_size(offset_width).unwrap(), expected);
    }
}

use core::hash::{Hash as _, Hasher as _};
use core::num::NonZeroU32;

use hdf5_pure_core::{
    ArrayType, BitFieldType, CharacterSet, ComplexType, CompoundMember, CompoundType, Datatype,
    DatatypeByteOrder, DatatypeMemberName, EnumerationType, FixedPointType, FloatingPointType,
    FormatError, OpaqueType, ReferenceKind, ReferenceType, StringPadding, StringType, TimeType,
    VariableLengthSequenceType, VariableLengthStringType, VariableLengthType,
};
use rstest::rstest;

#[test]
fn string_type_exposes_validated_fields_and_converts_to_datatype() {
    let string = StringType::new(
        const { NonZeroU32::new(16).unwrap() },
        StringPadding::SpacePad,
        CharacterSet::Utf8,
    );
    let copied = string;
    assert_eq!(copied, string);
    assert_eq!(string.size().get(), 16);
    assert_eq!(string.padding(), StringPadding::SpacePad);
    assert_eq!(string.charset(), CharacterSet::Utf8);
    assert_eq!(Datatype::from(string), Datatype::String(string));
}

#[test]
fn opaque_type_validates_tags_and_preserves_decoded_248_byte_tags() {
    let untagged = OpaqueType::untagged(const { NonZeroU32::new(4).unwrap() });
    assert_eq!(untagged.size().get(), 4);
    assert_eq!(untagged.tag(), b"");
    assert_eq!(Datatype::from(untagged.clone()), Datatype::Opaque(untagged));

    let max_public =
        OpaqueType::new(const { NonZeroU32::new(8).unwrap() }, vec![b'a'; 247]).unwrap();
    assert_eq!(max_public.size().get(), 8);
    assert_eq!(max_public.tag().len(), 247);

    assert_eq!(
        OpaqueType::new(const { NonZeroU32::new(4).unwrap() }, b"a\0b".to_vec()).unwrap_err(),
        FormatError::InvalidOpaqueTagByte { offset: 1, byte: 0 }
    );
    assert_eq!(
        OpaqueType::new(const { NonZeroU32::new(4).unwrap() }, vec![b'x'; 248]).unwrap_err(),
        FormatError::OpaqueTagTooLong { length: 248 }
    );

    let decoded_248 = hdf5_pure_core::__private::opaque_from_decoded(
        const { NonZeroU32::new(4).unwrap() },
        vec![b'x'; 248],
    )
    .unwrap();
    assert_eq!(decoded_248.tag().len(), 248);

    assert_eq!(
        hdf5_pure_core::__private::opaque_from_decoded(
            const { NonZeroU32::new(4).unwrap() },
            b"a\0b".to_vec(),
        )
        .unwrap_err(),
        FormatError::InvalidOpaqueTagByte { offset: 1, byte: 0 }
    );
    assert_eq!(
        hdf5_pure_core::__private::opaque_from_decoded(
            const { NonZeroU32::new(4).unwrap() },
            vec![b'x'; 249],
        )
        .unwrap_err(),
        FormatError::OpaqueTagTooLong { length: 249 }
    );
}

#[test]
fn compound_type_accepts_valid_layouts_including_narrow_vlen_members() {
    let empty = CompoundType::new(const { NonZeroU32::new(4).unwrap() }, Vec::new()).unwrap();
    assert_eq!(empty.size().get(), 4);
    assert!(empty.members().is_empty());

    let members = vec![
        CompoundMember::new(
            DatatypeMemberName::from(c"text"),
            0,
            Datatype::VariableLength(VariableLengthType::string(
                StringPadding::NullTerminate,
                CharacterSet::Utf8,
            )),
        ),
        CompoundMember::new(
            DatatypeMemberName::from(c"tag"),
            10,
            Datatype::FixedPoint(FixedPointType::u8()),
        ),
    ];
    let compound =
        CompoundType::new(const { NonZeroU32::new(11).unwrap() }, members.clone()).unwrap();
    assert_eq!(compound.size().get(), 11);
    assert_eq!(compound.members(), members.as_slice());
    assert_eq!(
        Datatype::from(compound.clone()),
        Datatype::Compound(compound)
    );
}

#[rstest]
#[case::duplicate_name(
    8,
    vec![
        CompoundMember::new(DatatypeMemberName::from(c"dup"), 0, Datatype::FixedPoint(FixedPointType::i32())),
        CompoundMember::new(DatatypeMemberName::from(c"dup"), 4, Datatype::FixedPoint(FixedPointType::i32())),
    ],
    FormatError::DuplicateCompoundField(DatatypeMemberName::from(c"dup"))
)]
#[case::out_of_bounds(
    6,
    vec![
        CompoundMember::new(DatatypeMemberName::from(c"wide"), 4, Datatype::FixedPoint(FixedPointType::i32())),
    ],
    FormatError::CompoundFieldOutOfBounds {
        name: DatatypeMemberName::from(c"wide"),
        offset: 4,
        field_size: 4,
        compound_size: 6,
    }
)]
#[case::overlap(
    8,
    vec![
        CompoundMember::new(DatatypeMemberName::from(c"first"), 0, Datatype::FixedPoint(FixedPointType::i32())),
        CompoundMember::new(DatatypeMemberName::from(c"second"), 2, Datatype::FixedPoint(FixedPointType::i32())),
    ],
    FormatError::CompoundFieldOverlap {
        first: DatatypeMemberName::from(c"first"),
        second: DatatypeMemberName::from(c"second"),
    }
)]
#[case::vlen_overlap_at_minimum_offset_width(
    11,
    vec![
        CompoundMember::new(
            DatatypeMemberName::from(c"text"),
            0,
            Datatype::VariableLength(VariableLengthType::string(
                StringPadding::NullTerminate,
                CharacterSet::Ascii,
            )),
        ),
        CompoundMember::new(DatatypeMemberName::from(c"tag"), 9, Datatype::FixedPoint(FixedPointType::u8())),
    ],
    FormatError::CompoundFieldOverlap {
        first: DatatypeMemberName::from(c"text"),
        second: DatatypeMemberName::from(c"tag"),
    }
)]
fn compound_type_rejects_invalid_member_layouts(
    #[case] size: u32,
    #[case] members: Vec<CompoundMember>,
    #[case] expected: FormatError,
) {
    assert_eq!(
        CompoundType::new(NonZeroU32::new(size).unwrap(), members).unwrap_err(),
        expected
    );
}

#[test]
fn reference_type_and_kind_expose_validated_fields_and_traits() {
    let reference =
        ReferenceType::new(const { NonZeroU32::new(8).unwrap() }, ReferenceKind::Object);
    let copied = reference;
    assert_eq!(copied, reference);
    assert_eq!(reference.size().get(), 8);
    assert_eq!(reference.kind(), ReferenceKind::Object);
    assert_eq!(Datatype::from(reference), Datatype::Reference(reference));
    assert_eq!(ReferenceKind::Object.to_string(), "object_ref");
    assert_eq!(ReferenceKind::DatasetRegion.to_string(), "region_ref");

    let mut left = std::collections::hash_map::DefaultHasher::new();
    let mut right = std::collections::hash_map::DefaultHasher::new();
    ReferenceKind::Object.hash(&mut left);
    ReferenceKind::Object.hash(&mut right);
    assert_eq!(left.finish(), right.finish());
}

#[test]
fn array_type_validates_rank_extents_and_fixed_size_overflow() {
    let base = Datatype::FixedPoint(FixedPointType::i32());
    let array = ArrayType::new(base.clone(), vec![2, 3]).unwrap();
    assert_eq!(array.base_type(), &base);
    assert_eq!(array.dimensions(), &[2, 3]);
    assert_eq!(Datatype::from(array.clone()), Datatype::Array(array));

    assert_eq!(
        ArrayType::new(base.clone(), Vec::new()).unwrap_err(),
        FormatError::InvalidArrayRank { rank: 0 }
    );
    assert_eq!(
        ArrayType::new(base.clone(), vec![1; 256]).unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: 256,
            target: "u8",
        }
    );
    assert_eq!(
        ArrayType::new(base.clone(), vec![2, 0, 3]).unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );
    assert_eq!(
        ArrayType::new(base, vec![65_536, 65_536]).unwrap_err(),
        FormatError::LengthTooLarge {
            length: 17_179_869_184,
            length_size: 4,
        }
    );
}

#[test]
fn variable_length_sequence_type_wraps_element_type() {
    let element = Datatype::FixedPoint(FixedPointType::u16());
    let sequence = VariableLengthSequenceType::new(element.clone());
    assert_eq!(sequence.element_type(), &element);
    let vlen = VariableLengthType::Sequence(sequence);
    assert_eq!(vlen, VariableLengthType::sequence(element));
    assert_eq!(Datatype::from(vlen.clone()), Datatype::VariableLength(vlen));
}

#[test]
fn all_twelve_payload_types_convert_into_datatype_and_implement_eq() {
    fn assert_eq_trait<T: Eq>() {}

    assert_eq_trait::<Datatype>();
    assert_eq_trait::<StringType>();
    assert_eq_trait::<OpaqueType>();
    assert_eq_trait::<CompoundType>();
    assert_eq_trait::<CompoundMember>();
    assert_eq_trait::<ReferenceKind>();
    assert_eq_trait::<ReferenceType>();
    assert_eq_trait::<ArrayType>();
    assert_eq_trait::<VariableLengthType>();
    assert_eq_trait::<VariableLengthStringType>();
    assert_eq_trait::<VariableLengthSequenceType>();

    let fixed = FixedPointType::i32();
    let float = FloatingPointType::ieee754_binary64(DatatypeByteOrder::LittleEndian);
    let time = TimeType::new(8, DatatypeByteOrder::LittleEndian, 64).unwrap();
    let string = StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    );
    let bitfield = BitFieldType::new(2, DatatypeByteOrder::LittleEndian, 0, 16).unwrap();
    let opaque = OpaqueType::untagged(const { NonZeroU32::new(4).unwrap() });
    let compound = CompoundType::new(const { NonZeroU32::new(4).unwrap() }, Vec::new()).unwrap();
    let reference =
        ReferenceType::new(const { NonZeroU32::new(8).unwrap() }, ReferenceKind::Object);
    let enumeration = EnumerationType::new(FixedPointType::u8(), Vec::new()).unwrap();
    let vlen = VariableLengthType::sequence(Datatype::from(fixed));
    let array = ArrayType::new(Datatype::from(fixed), vec![2]).unwrap();
    let complex = ComplexType::new(float).unwrap();

    assert_eq!(Datatype::from(fixed), Datatype::FixedPoint(fixed));
    assert_eq!(Datatype::from(float), Datatype::FloatingPoint(float));
    assert_eq!(Datatype::from(time), Datatype::Time(time));
    assert_eq!(Datatype::from(string), Datatype::String(string));
    assert_eq!(Datatype::from(bitfield), Datatype::BitField(bitfield));
    assert_eq!(Datatype::from(opaque.clone()), Datatype::Opaque(opaque));
    assert_eq!(
        Datatype::from(compound.clone()),
        Datatype::Compound(compound)
    );
    assert_eq!(Datatype::from(reference), Datatype::Reference(reference));
    assert_eq!(
        Datatype::from(enumeration.clone()),
        Datatype::Enumeration(enumeration)
    );
    assert_eq!(Datatype::from(vlen.clone()), Datatype::VariableLength(vlen));
    assert_eq!(Datatype::from(array.clone()), Datatype::Array(array));
    assert_eq!(Datatype::from(complex), Datatype::Complex(complex));
}

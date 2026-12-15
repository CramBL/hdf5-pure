use core::num::NonZeroU32;

use hdf5_pure_core::__private;
use hdf5_pure_core::{
    Datatype, DatatypeByteOrder, DatatypeMemberName, EnumMember, EnumTypeBuilder, EnumerationType,
    FixedPointType, FormatError, OffsetWidth, VariableLengthType,
};
use rstest::rstest;

#[rstest]
#[case::text(b"bad\0name", 3)]
#[case::initial(b"\0abc", 0)]
#[case::non_utf8(b"\xff\0\xfe\0", 1)]
fn datatype_member_names_reject_nul_bytes(#[case] bytes: &[u8], #[case] index: usize) {
    let expected = FormatError::DatatypeMemberNameContainsNul { index };
    assert_eq!(DatatypeMemberName::new(bytes).unwrap_err(), expected);
    assert_eq!(
        DatatypeMemberName::try_from(bytes.to_vec()).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::invalid_byte(b"a\xff", Some(1))]
#[case::incomplete_sequence(b"a\xe2\x82", None)]
fn datatype_member_name_text_access_reports_the_utf8_error(
    #[case] bytes: &[u8],
    #[case] error_len: Option<usize>,
) {
    let name = DatatypeMemberName::new(bytes).unwrap();
    let error = name.as_str().unwrap_err();
    assert_eq!(name.as_bytes(), bytes);
    assert_eq!(error.valid_up_to(), 1);
    assert_eq!(error.error_len(), error_len);
}

#[rstest]
#[case::first(&[1], &[2, 0, 0], "first", 1)]
#[case::later(&[1, 0], &[2, 0, 0], "second", 3)]
fn enumeration_rejects_the_first_value_with_the_wrong_width(
    #[case] first: &[u8],
    #[case] second: &[u8],
    #[case] name: &str,
    #[case] actual: usize,
) {
    let members = vec![
        EnumMember::new(DatatypeMemberName::new("first").unwrap(), first.to_vec()),
        EnumMember::new(DatatypeMemberName::new("second").unwrap(), second.to_vec()),
    ];
    assert_eq!(
        EnumerationType::new(FixedPointType::u16(), members).unwrap_err(),
        FormatError::EnumMemberValueSize(DatatypeMemberName::new(name).unwrap(), 2, actual)
    );
}

#[rstest]
#[case::little_endian(DatatypeByteOrder::LittleEndian)]
#[case::big_endian(DatatypeByteOrder::BigEndian)]
fn enumeration_preserves_wide_base_and_member_bytes(#[case] byte_order: DatatypeByteOrder) {
    let base_type = FixedPointType::new(16, byte_order, true, 1, 125).unwrap();
    let members = vec![
        EnumMember::new(
            DatatypeMemberName::new("first").unwrap(),
            vec![
                1, 2, 3, 4, 5, 6, 7, 8, 240, 241, 242, 243, 244, 245, 246, 247,
            ],
        ),
        EnumMember::new(
            DatatypeMemberName::new("second").unwrap(),
            vec![
                255, 254, 253, 252, 251, 250, 249, 248, 9, 10, 11, 12, 13, 14, 15, 16,
            ],
        ),
    ];
    let expected = members.clone();
    let member_storage = members.as_ptr();
    let enumeration = EnumerationType::new(base_type, members).unwrap();
    assert_eq!(enumeration.base_type(), &Datatype::FixedPoint(base_type));
    assert_eq!(enumeration.size().get(), 16);
    assert_eq!(enumeration.members(), expected);
    assert_eq!(enumeration.members().as_ptr(), member_storage);
}

#[test]
fn empty_enumeration_keeps_its_base_and_width() {
    let base_type = FixedPointType::u32();
    let enumeration = EnumerationType::new(base_type, Vec::new()).unwrap();
    assert_eq!(enumeration.base_type(), &Datatype::FixedPoint(base_type));
    assert_eq!(enumeration.size().get(), 4);
    assert_eq!(enumeration.members(), &[]);
}

#[test]
fn decoded_enumeration_uses_the_supplied_base_offset_width() {
    let base = Datatype::VariableLength(VariableLengthType::sequence(Datatype::FixedPoint(
        FixedPointType::u8(),
    )));
    assert_eq!(
        __private::enumeration_from_stored_parts(
            base,
            NonZeroU32::new(12).unwrap(),
            __private::DatatypeOffsets::descriptor(
                OffsetWidth::Two,
                __private::DatatypeOffsets::default(),
            ),
            vec![EnumMember::new(
                DatatypeMemberName::new("value").unwrap(),
                vec![0; 12]
            )],
        )
        .unwrap_err(),
        FormatError::EnumBaseSizeMismatch {
            size: 12,
            base_size: 10
        },
    );
}

#[test]
fn enumeration_equality_ignores_private_base_offsets() {
    fn require_eq<T: Eq>(_: &T) {}

    let base = FixedPointType::u16();
    let members = vec![EnumMember::from_bytes(
        DatatypeMemberName::from(c"flag"),
        &1u16.to_le_bytes(),
    )];
    let constructed = EnumerationType::new(base, members.clone()).unwrap();
    let decoded_offsets = __private::DatatypeOffsets::descriptor(
        OffsetWidth::Four,
        __private::DatatypeOffsets::default(),
    )
    .in_enumeration();
    let decoded = __private::enumeration_from_stored_parts(
        Datatype::FixedPoint(base),
        base.size(),
        decoded_offsets,
        members,
    )
    .unwrap();

    require_eq(&constructed);
    assert_ne!(
        __private::enumeration_base_offsets(&constructed),
        __private::enumeration_base_offsets(&decoded)
    );
    assert_eq!(constructed, decoded);
}

#[test]
fn enum_builder_encodes_three_byte_big_endian_offset_member() {
    let base = FixedPointType::new(3, DatatypeByteOrder::BigEndian, false, 2, 20).unwrap();
    let enumeration = EnumerationType::builder(base)
        .u32_value("one", 1)
        .u32_value("max", (1 << 20) - 1)
        .build()
        .unwrap();
    assert_eq!(enumeration.members()[0].value(), [0, 0, 4]);
    assert_eq!(enumeration.members()[1].value(), [0x3F, 0xFF, 0xFC]);
}

#[test]
fn enum_builder_checks_sub_byte_bit_precision_bounds() {
    let base = FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 4, 4).unwrap();
    let mut builder = EnumTypeBuilder::new(base);
    for value in 0u8..=15 {
        builder = builder.u8_value(format!("v{value}"), value);
    }
    let enumeration = builder.build().unwrap();
    for (index, member) in enumeration.members().iter().enumerate() {
        let expected = u8::try_from(index).unwrap() << 4;
        assert_eq!(member.value(), [expected]);
    }

    let err = EnumTypeBuilder::new(base)
        .u8_value("overflow", 16)
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::EnumMemberValueRange(DatatypeMemberName::from(c"overflow"), Box::new(16), 1)
    );
}

#[test]
fn enum_builder_encodes_signed_sub_byte_offset_members_and_checks_bounds() {
    let base = FixedPointType::new(1, DatatypeByteOrder::LittleEndian, true, 2, 4).unwrap();
    let enumeration = EnumTypeBuilder::new(base)
        .i8_value("min", -8)
        .i8_value("minus_one", -1)
        .i8_value("zero", 0)
        .i8_value("max", 7)
        .build()
        .unwrap();
    assert_eq!(enumeration.members()[0].value(), [0b0010_0000]);
    assert_eq!(enumeration.members()[1].value(), [0b0011_1100]);
    assert_eq!(enumeration.members()[2].value(), [0b0000_0000]);
    assert_eq!(enumeration.members()[3].value(), [0b0001_1100]);

    let underflow = EnumTypeBuilder::new(base)
        .i8_value("underflow", -9)
        .build()
        .unwrap_err();
    assert_eq!(
        underflow,
        FormatError::EnumMemberValueRange(DatatypeMemberName::from(c"underflow"), Box::new(-9), 1)
    );

    let overflow = EnumTypeBuilder::new(base)
        .i8_value("overflow", 8)
        .build()
        .unwrap_err();
    assert_eq!(
        overflow,
        FormatError::EnumMemberValueRange(DatatypeMemberName::from(c"overflow"), Box::new(8), 1)
    );
}

#[rstest]
#[case::little_endian_signed(DatatypeByteOrder::LittleEndian, true)]
#[case::big_endian_signed(DatatypeByteOrder::BigEndian, true)]
#[case::little_endian_unsigned(DatatypeByteOrder::LittleEndian, false)]
#[case::big_endian_unsigned(DatatypeByteOrder::BigEndian, false)]
fn enum_builder_encodes_sixteen_byte_integer_bases(
    #[case] byte_order: DatatypeByteOrder,
    #[case] signed: bool,
) {
    let base = FixedPointType::new(16, byte_order, signed, 0, 128).unwrap();
    let mut builder = EnumTypeBuilder::new(base).i64_value("one", 1);
    if signed {
        builder = builder.i64_value("minus_two", -2);
    }
    let enumeration = builder.build().unwrap();

    let expected_one = if byte_order == DatatypeByteOrder::BigEndian {
        1i128.to_be_bytes()
    } else {
        1i128.to_le_bytes()
    };
    assert_eq!(enumeration.members()[0].value(), expected_one);

    if signed {
        let expected_neg = if byte_order == DatatypeByteOrder::BigEndian {
            (-2i128).to_be_bytes()
        } else {
            (-2i128).to_le_bytes()
        };
        assert_eq!(enumeration.members()[1].value(), expected_neg);
    }
}

#[test]
fn enum_builder_u64_value_supports_u64_max_on_unsigned_and_rejects_on_signed() {
    let unsigned = EnumerationType::builder(FixedPointType::u64())
        .u64_value("max", u64::MAX)
        .build()
        .unwrap();
    assert_eq!(unsigned.members()[0].value(), u64::MAX.to_le_bytes());

    let err = EnumerationType::builder(FixedPointType::i64())
        .u64_value("max", u64::MAX)
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::EnumMemberValueRange(
            DatatypeMemberName::from(c"max"),
            Box::new(i128::from(u64::MAX)),
            8,
        )
    );
}

#[rstest]
#[case::no_padding(false, false, 0b0001_0100)]
#[case::low_padding(true, false, 0b0001_0111)]
#[case::high_padding(false, true, 0b1101_0100)]
#[case::both_padding(true, true, 0b1101_0111)]
fn enum_builder_applies_low_and_high_padding_bits(
    #[case] low_padding: bool,
    #[case] high_padding: bool,
    #[case] expected: u8,
) {
    let base = FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 2, 4)
        .unwrap()
        .with_padding(low_padding, high_padding);
    let enumeration = EnumTypeBuilder::new(base)
        .u8_value("five", 0b0101)
        .build()
        .unwrap();
    assert_eq!(enumeration.members()[0].value(), [expected]);
}

#[rstest]
#[case::little_endian(DatatypeByteOrder::LittleEndian, [0x01, 0x02, 0x03])]
#[case::big_endian(DatatypeByteOrder::BigEndian, [0x03, 0x02, 0x01])]
fn enum_builder_raw_value_preserves_bytes_and_checks_length(
    #[case] byte_order: DatatypeByteOrder,
    #[case] raw: [u8; 3],
) {
    let base = FixedPointType::new(3, byte_order, false, 0, 24).unwrap();
    let enumeration = EnumTypeBuilder::new(base)
        .raw_value("exact", &raw)
        .build()
        .unwrap();
    assert_eq!(enumeration.members()[0].value(), raw);

    let err = EnumTypeBuilder::new(base)
        .raw_value("short", &[0x01, 0x02])
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::EnumMemberValueSize(DatatypeMemberName::from(c"short"), 3, 2)
    );
}

#[test]
fn enum_builder_typed_setters_clone_and_debug_work() {
    let base = FixedPointType::i64();
    let builder = EnumTypeBuilder::new(base)
        .i8_value("i8", -1)
        .i16_value("i16", -2)
        .i32_value("i32", -3)
        .i64_value("i64", i64::MIN)
        .u8_value("u8", 1)
        .u16_value("u16", 2)
        .u32_value("u32", 3)
        .u64_value("u64", i64::MAX as u64);
    assert!(!format!("{builder:?}").is_empty());

    let cloned = builder.clone().build().unwrap();
    let original = builder.build().unwrap();
    assert_eq!(cloned, original);
    assert_eq!(original.members()[0].value(), (-1i64).to_le_bytes());
    assert_eq!(original.members()[1].value(), (-2i64).to_le_bytes());
    assert_eq!(original.members()[2].value(), (-3i64).to_le_bytes());
    assert_eq!(original.members()[3].value(), i64::MIN.to_le_bytes());
    assert_eq!(original.members()[4].value(), 1i64.to_le_bytes());
    assert_eq!(original.members()[5].value(), 2i64.to_le_bytes());
    assert_eq!(original.members()[6].value(), 3i64.to_le_bytes());
    assert_eq!(original.members()[7].value(), i64::MAX.to_le_bytes());
}

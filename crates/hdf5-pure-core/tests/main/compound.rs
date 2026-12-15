use core::num::NonZeroU32;

use hdf5_pure_core::{
    CompoundMember, CompoundType, CompoundTypeBuilder, Datatype, DatatypeByteOrder,
    DatatypeMemberName, FixedPointType, FloatingPointType, FormatError, H5Compound,
    H5CompoundField, OffsetWidth, OpaqueType, VariableLengthType, VlenStringReadOptions,
};

#[test]
fn compound_tuple_encodes_and_decodes_little_and_big_endian_fields() {
    let value: (i16, u32, f64) = (-12, 0x0102_0304, 3.5);
    let datatype = <(i16, u32, f64) as H5Compound>::datatype().unwrap();
    let mut encoded = Vec::new();
    value.encode(&mut encoded);
    assert_eq!(encoded.len(), 14);
    assert_eq!(
        <(i16, u32, f64)>::decode(&datatype, &encoded).unwrap(),
        value
    );

    let big_endian_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(14).unwrap(),
            vec![
                CompoundMember::new(
                    DatatypeMemberName::from(c"0"),
                    0,
                    Datatype::FixedPoint(
                        FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 0, 16).unwrap(),
                    ),
                ),
                CompoundMember::new(
                    DatatypeMemberName::from(c"1"),
                    2,
                    Datatype::FixedPoint(
                        FixedPointType::new(4, DatatypeByteOrder::BigEndian, false, 0, 32).unwrap(),
                    ),
                ),
                CompoundMember::new(
                    DatatypeMemberName::from(c"2"),
                    6,
                    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
                        DatatypeByteOrder::BigEndian,
                    )),
                ),
            ],
        )
        .unwrap(),
    );
    let mut be_bytes = Vec::new();
    be_bytes.extend_from_slice(&value.0.to_be_bytes());
    be_bytes.extend_from_slice(&value.1.to_be_bytes());
    be_bytes.extend_from_slice(&value.2.to_be_bytes());
    assert_eq!(
        <(i16, u32, f64)>::decode(&big_endian_dt, &be_bytes).unwrap(),
        value
    );
}

#[test]
fn compound_tuple_decode_rejects_missing_and_mismatched_fields() {
    let missing_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(4).unwrap(),
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"0"),
                0,
                Datatype::FixedPoint(FixedPointType::i32()),
            )],
        )
        .unwrap(),
    );
    assert_eq!(
        <(i32, i32)>::decode(&missing_dt, &[0; 4]).unwrap_err(),
        FormatError::CompoundFieldMissing(String::from("1"))
    );

    let wrong_type_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(4).unwrap(),
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"0"),
                0,
                Datatype::FixedPoint(FixedPointType::u32()),
            )],
        )
        .unwrap(),
    );
    assert_eq!(
        <(i32,)>::decode(&wrong_type_dt, &[0; 4]).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::from("0"))
    );

    assert_eq!(
        i32::decode_field(&Datatype::FixedPoint(FixedPointType::i32()), &[0; 3]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );
}

#[test]
fn vlen_string_read_options_defaults_and_limits_round_trip() {
    let default_options = VlenStringReadOptions::default();
    assert_eq!(default_options, VlenStringReadOptions::new());
    assert_eq!(default_options.max_elements(), None);
    assert_eq!(default_options.max_payload_bytes(), None);

    let bounded = VlenStringReadOptions::new()
        .with_max_elements(16)
        .with_max_payload_bytes(1024);
    assert_eq!(bounded.max_elements(), Some(16));
    assert_eq!(bounded.max_payload_bytes(), Some(1024));
}

#[test]
fn compound_type_builder_rejects_duplicate_field_names() {
    let err = CompoundType::builder()
        .i32_field("x")
        .f64_field("x")
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::DuplicateCompoundField(DatatypeMemberName::from(c"x"))
    );
}

#[test]
fn compound_type_builder_rejects_offset_overflow_past_u32() {
    let max_field = OpaqueType::untagged(const { NonZeroU32::new(u32::MAX).unwrap() });
    let err = CompoundType::builder()
        .field("first", max_field)
        .u8_field("overflow")
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::ValueTooLargeForRepresentation {
            value: u64::from(u32::MAX) + 1,
            target: "u32",
        }
    );
}

#[test]
fn compound_type_builder_packs_vlen_fields_for_selected_offset_width() {
    let vlen = VariableLengthType::sequence(Datatype::u8());
    let builder = CompoundTypeBuilder::default()
        .field("id", FixedPointType::i32())
        .field("items", vlen)
        .field("tail", FloatingPointType::f64());

    let four_byte = builder
        .clone()
        .build_for_offset_width(OffsetWidth::Four)
        .unwrap();
    assert_eq!(four_byte.size().get(), 4 + 12 + 8);
    assert_eq!(
        four_byte
            .members()
            .iter()
            .map(CompoundMember::byte_offset)
            .collect::<Vec<_>>(),
        vec![0, 4, 16]
    );

    let eight_byte = builder.build().unwrap();
    assert_eq!(eight_byte.size().get(), 4 + 16 + 8);
    assert_eq!(
        eight_byte
            .members()
            .iter()
            .map(CompoundMember::byte_offset)
            .collect::<Vec<_>>(),
        vec![0, 4, 20]
    );
}

#[test]
fn explicit_compound_builder_checks_vlen_bounds_for_selected_offset_width() {
    let vlen = VariableLengthType::sequence(Datatype::u8());
    let builder = CompoundType::with_size(const { NonZeroU32::new(16).unwrap() })
        .field("id", 0, FixedPointType::i32())
        .field("items", 4, vlen);

    let four_byte = builder
        .clone()
        .build_for_offset_width(OffsetWidth::Four)
        .unwrap();
    assert_eq!(four_byte.size().get(), 16);
    assert_eq!(four_byte.members()[1].byte_offset(), 4);

    let err = builder.build().unwrap_err();
    assert_eq!(
        err,
        FormatError::CompoundFieldOutOfBounds {
            name: DatatypeMemberName::from(c"items"),
            offset: 4,
            field_size: 16,
            compound_size: 16,
        }
    );
}

#[test]
fn explicit_compound_builder_reports_errors_in_declaration_order() {
    let nul_first = CompoundType::with_size(const { NonZeroU32::new(8).unwrap() })
        .field(b"bad\0name", 0, FixedPointType::u32())
        .field("out_of_bounds", 6, FixedPointType::u32())
        .build()
        .unwrap_err();
    assert_eq!(
        nul_first,
        FormatError::DatatypeMemberNameContainsNul { index: 3 }
    );

    let bounds_first = CompoundType::with_size(const { NonZeroU32::new(8).unwrap() })
        .field("out_of_bounds", 6, FixedPointType::u32())
        .field(b"bad\0name", 0, FixedPointType::u32())
        .build()
        .unwrap_err();
    assert_eq!(
        bounds_first,
        FormatError::CompoundFieldOutOfBounds {
            name: DatatypeMemberName::from(c"out_of_bounds"),
            offset: 6,
            field_size: 4,
            compound_size: 8,
        }
    );

    let nul_between_valid_fields = CompoundType::with_size(const { NonZeroU32::new(12).unwrap() })
        .u32_field("first", 0)
        .u32_field(b"mid\0", 4)
        .u32_field("last", 8)
        .build()
        .unwrap_err();
    assert_eq!(
        nul_between_valid_fields,
        FormatError::DatatypeMemberNameContainsNul { index: 3 }
    );
}

#[test]
fn compound_builders_accept_nested_compound_and_implement_debug() {
    let inner = CompoundType::builder()
        .field("a", FixedPointType::u16())
        .field("b", FixedPointType::u16())
        .build()
        .unwrap();
    let packed_builder = CompoundType::builder().field("inner", inner.clone());
    assert!(!format!("{packed_builder:?}").is_empty());
    let packed = packed_builder.build().unwrap();
    assert_eq!(packed.size().get(), 4);

    let explicit_builder =
        CompoundType::with_size(const { NonZeroU32::new(8).unwrap() }).field("inner", 4, inner);
    assert!(!format!("{explicit_builder:?}").is_empty());
    let explicit = explicit_builder.build().unwrap();
    assert_eq!(explicit.size().get(), 8);
    assert_eq!(explicit.members()[0].byte_offset(), 4);
}

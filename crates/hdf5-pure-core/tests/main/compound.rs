use core::num::NonZeroU32;

use hdf5_pure_core::__private::CheckedCompoundBuilder;
use hdf5_pure_core::{
    ArrayType, CharacterSet, CompoundMember, CompoundType, CompoundTypeBuilder, Datatype,
    DatatypeByteOrder, DatatypeMemberName, FixedAscii, FixedPointType, FloatingPointType,
    FormatError, H5Compound, H5CompoundField, OffsetWidth, OpaqueType, StringPadding, StringType,
    VariableLengthType, VlenStringReadOptions,
};

#[test]
fn compound_tuple_encodes_and_decodes_little_and_big_endian_fields() {
    let value: (i16, u32, f64) = (-12, 0x0102_0304, 3.5);
    let datatype = <(i16, u32, f64) as H5Compound>::datatype().unwrap();
    let mut encoded = vec![0u8; datatype.size().get() as usize];
    value.encode(&mut encoded).unwrap();
    assert_eq!(encoded.len(), 14);
    let decoder = <(i16, u32, f64) as H5Compound>::decoder(&datatype).unwrap();
    assert_eq!(
        <(i16, u32, f64) as H5Compound>::decode(&decoder, &encoded).unwrap(),
        value
    );

    let big_endian_dt = CompoundType::new(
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
    .unwrap();
    let mut be_bytes = Vec::new();
    be_bytes.extend_from_slice(&value.0.to_be_bytes());
    be_bytes.extend_from_slice(&value.1.to_be_bytes());
    be_bytes.extend_from_slice(&value.2.to_be_bytes());
    let be_decoder = <(i16, u32, f64) as H5Compound>::decoder(&big_endian_dt).unwrap();
    assert_eq!(
        <(i16, u32, f64) as H5Compound>::decode(&be_decoder, &be_bytes).unwrap(),
        value
    );
}

#[test]
fn compound_tuple_decoder_and_codec_reject_invalid_layouts_and_buffer_lengths() {
    let missing_dt = CompoundType::new(
        NonZeroU32::new(4).unwrap(),
        vec![CompoundMember::new(
            DatatypeMemberName::from(c"0"),
            0,
            Datatype::FixedPoint(FixedPointType::i32()),
        )],
    )
    .unwrap();
    assert_eq!(
        <(i32, i32) as H5Compound>::decoder(&missing_dt).unwrap_err(),
        FormatError::CompoundFieldMissing(String::from("1"))
    );

    let wrong_type_dt = CompoundType::new(
        NonZeroU32::new(4).unwrap(),
        vec![CompoundMember::new(
            DatatypeMemberName::from(c"0"),
            0,
            Datatype::FixedPoint(FixedPointType::u32()),
        )],
    )
    .unwrap();
    assert_eq!(
        <(i32,) as H5Compound>::decoder(&wrong_type_dt).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::from("0"))
    );

    let vax_dt =
        Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(DatatypeByteOrder::Vax));
    assert_eq!(
        f32::field_decoder(&vax_dt).unwrap_err(),
        FormatError::InvalidByteOrder(2)
    );

    let i32_decoder = i32::field_decoder(&Datatype::FixedPoint(FixedPointType::i32())).unwrap();
    assert_eq!(
        i32::decode_field(&i32_decoder, &[0; 3]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );
    assert_eq!(
        42i32.encode_field(&mut [0u8; 3]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );

    let tuple_dt = <(i16, u32) as H5Compound>::datatype().unwrap();
    let tuple_decoder = <(i16, u32) as H5Compound>::decoder(&tuple_dt).unwrap();
    assert_eq!(
        (1i16, 2u32).encode(&mut [0u8; 5]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 6,
            actual: 5,
        }
    );
    assert_eq!(
        (1i16, 2u32).encode(&mut [0u8; 7]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 6,
            actual: 7,
        }
    );
    assert_eq!(
        <(i16, u32) as H5Compound>::decode(&tuple_decoder, &[0u8; 5]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 6,
            actual: 5,
        }
    );

    let non_compound_nested = CompoundType::new(
        NonZeroU32::new(8).unwrap(),
        vec![
            CompoundMember::new(
                DatatypeMemberName::from(c"0"),
                0,
                Datatype::FixedPoint(FixedPointType::i32()),
            ),
            CompoundMember::new(
                DatatypeMemberName::from(c"1"),
                4,
                Datatype::FloatingPoint(FloatingPointType::f32()),
            ),
        ],
    )
    .unwrap();
    assert_eq!(
        <((i8, u16), f32) as H5Compound>::decoder(&non_compound_nested).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::from("0"))
    );
}

#[test]
fn custom_compound_struct_decodes_reordered_padded_layout_and_encodes_packed() {
    #[derive(Debug, PartialEq)]
    struct SensorSample {
        id: u32,
        reading: f64,
        flags: i8,
    }

    struct SensorSampleDecoder {
        size: usize,
        id_offset: usize,
        id: <u32 as H5CompoundField>::Decoder,
        reading_offset: usize,
        reading: <f64 as H5CompoundField>::Decoder,
        flags_offset: usize,
        flags: <i8 as H5CompoundField>::Decoder,
    }

    impl H5Compound for SensorSample {
        type Decoder = SensorSampleDecoder;

        fn datatype() -> Result<CompoundType, FormatError> {
            CompoundType::builder()
                .u32_field("id")
                .f64_field("reading")
                .i8_field("flags")
                .build()
        }

        fn decoder(datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
            let find = |name: &str| {
                datatype
                    .members()
                    .iter()
                    .find(|member| member.name().as_bytes() == name.as_bytes())
                    .ok_or_else(|| FormatError::CompoundFieldMissing(String::from(name)))
            };
            let id_member = find("id")?;
            let reading_member = find("reading")?;
            let flags_member = find("flags")?;
            Ok(SensorSampleDecoder {
                size: datatype.size().get() as usize,
                id_offset: id_member.byte_offset() as usize,
                id: u32::field_decoder(id_member.datatype())?,
                reading_offset: reading_member.byte_offset() as usize,
                reading: f64::field_decoder(reading_member.datatype())?,
                flags_offset: flags_member.byte_offset() as usize,
                flags: i8::field_decoder(flags_member.datatype())?,
            })
        }

        fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
            if output.len() != 13 {
                return Err(FormatError::DataSizeMismatch {
                    expected: 13,
                    actual: output.len(),
                });
            }
            self.id.encode_field(&mut output[0..4])?;
            self.reading.encode_field(&mut output[4..12])?;
            self.flags.encode_field(&mut output[12..13])?;
            Ok(())
        }

        fn decode(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
            if bytes.len() != decoder.size {
                return Err(FormatError::DataSizeMismatch {
                    expected: decoder.size,
                    actual: bytes.len(),
                });
            }
            Ok(Self {
                id: u32::decode_field(
                    &decoder.id,
                    &bytes[decoder.id_offset..decoder.id_offset + 4],
                )?,
                reading: f64::decode_field(
                    &decoder.reading,
                    &bytes[decoder.reading_offset..decoder.reading_offset + 8],
                )?,
                flags: i8::decode_field(
                    &decoder.flags,
                    &bytes[decoder.flags_offset..decoder.flags_offset + 1],
                )?,
            })
        }
    }

    let sample = SensorSample {
        id: 77,
        reading: -12.5,
        flags: -3,
    };
    let packed_dt = SensorSample::datatype().unwrap();
    assert_eq!(packed_dt.size().get(), 13);
    let mut encoded = vec![0u8; 13];
    sample.encode(&mut encoded).unwrap();
    let packed_decoder = SensorSample::decoder(&packed_dt).unwrap();
    assert_eq!(
        SensorSample::decode(&packed_decoder, &encoded).unwrap(),
        sample
    );

    let reordered_padded_dt = CompoundType::with_size(const { NonZeroU32::new(24).unwrap() })
        .field("flags", 0, Datatype::FixedPoint(FixedPointType::i8()))
        .field(
            "reading",
            8,
            Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
                DatatypeByteOrder::BigEndian,
            )),
        )
        .field(
            "id",
            16,
            Datatype::FixedPoint(
                FixedPointType::new(4, DatatypeByteOrder::BigEndian, false, 0, 32).unwrap(),
            ),
        )
        .build()
        .unwrap();
    let mut padded_bytes = [0xAAu8; 24];
    padded_bytes[0] = (-3i8).to_le_bytes()[0];
    padded_bytes[8..16].copy_from_slice(&(-12.5f64).to_be_bytes());
    padded_bytes[16..20].copy_from_slice(&77u32.to_be_bytes());
    let reordered_decoder = SensorSample::decoder(&reordered_padded_dt).unwrap();
    assert_eq!(
        SensorSample::decode(&reordered_decoder, &padded_bytes).unwrap(),
        sample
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

#[test]
fn fixed_ascii_compound_field_round_trips_in_tuple_and_decodes_all_padding_modes() {
    let value: (FixedAscii<6>, i32) = (FixedAscii::new("alpha").unwrap(), -42);
    let datatype = <(FixedAscii<6>, i32) as H5Compound>::datatype().unwrap();
    assert_eq!(datatype.size().get(), 10);
    assert_eq!(
        datatype.members()[0].datatype(),
        &Datatype::String(StringType::new(
            const { NonZeroU32::new(6).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ))
    );
    let mut encoded = vec![0u8; 10];
    value.encode(&mut encoded).unwrap();
    assert_eq!(&encoded[..6], b"alpha\0");
    let decoder = <(FixedAscii<6>, i32) as H5Compound>::decoder(&datatype).unwrap();
    assert_eq!(
        <(FixedAscii<6>, i32) as H5Compound>::decode(&decoder, &encoded).unwrap(),
        value
    );

    let null_term_dt = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ));
    let null_term_decoder = FixedAscii::<4>::field_decoder(&null_term_dt).unwrap();
    let decoded = FixedAscii::<4>::decode_field(&null_term_decoder, b"ab\0\xff").unwrap();
    assert_eq!(decoded.as_str(), "ab");
    assert_eq!(decoded.as_bytes(), b"ab\0\0");
    assert_eq!(
        FixedAscii::<4>::decode_field(&null_term_decoder, b"abcd")
            .unwrap()
            .as_str(),
        "abcd"
    );
    assert_eq!(
        FixedAscii::<4>::decode_field(&null_term_decoder, b"\0xyz")
            .unwrap()
            .as_str(),
        ""
    );

    let null_pad_dt = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ));
    let null_pad_decoder = FixedAscii::<4>::field_decoder(&null_pad_dt).unwrap();
    let embedded_null = FixedAscii::<4>::decode_field(&null_pad_decoder, b"a\0b\0").unwrap();
    assert_eq!(embedded_null.as_bytes(), b"a\0b\0");
    assert_eq!(embedded_null.as_str(), "a\0b");

    let space_pad_dt = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::SpacePad,
        CharacterSet::Ascii,
    ));
    let space_pad_decoder = FixedAscii::<4>::field_decoder(&space_pad_dt).unwrap();
    let space_padded = FixedAscii::<4>::decode_field(&space_pad_decoder, b" a  ").unwrap();
    assert_eq!(space_padded.as_str(), " a");
    assert_eq!(space_padded.as_bytes(), b" a\0\0");
    assert_eq!(
        FixedAscii::<4>::decode_field(&space_pad_decoder, b"    ")
            .unwrap()
            .as_str(),
        ""
    );
}

#[test]
fn fixed_ascii_compound_field_rejects_invalid_width_datatype_and_bytes() {
    assert_eq!(
        FixedAscii::<0>::datatype().unwrap_err(),
        FormatError::ZeroFixedStringWidth
    );
    let ascii4 = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ));
    assert_eq!(
        FixedAscii::<0>::field_decoder(&ascii4).unwrap_err(),
        FormatError::ZeroFixedStringWidth
    );

    let ascii5 = Datatype::String(StringType::new(
        const { NonZeroU32::new(5).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ));
    assert_eq!(
        FixedAscii::<4>::field_decoder(&ascii5).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );

    let utf8_4 = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Utf8,
    ));
    assert_eq!(
        FixedAscii::<4>::field_decoder(&utf8_4).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );
    assert_eq!(
        FixedAscii::<4>::field_decoder(&Datatype::FixedPoint(FixedPointType::u32())).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );

    let utf8_compound = CompoundType::builder().field("0", utf8_4).build().unwrap();
    assert_eq!(
        <(FixedAscii<4>,) as H5Compound>::decoder(&utf8_compound).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::from("0"))
    );

    let null_pad_decoder = FixedAscii::<4>::field_decoder(&ascii4).unwrap();
    assert_eq!(
        FixedAscii::<4>::decode_field(&null_pad_decoder, b"a\x80\0\0").unwrap_err(),
        FormatError::InvalidAscii {
            index: 1,
            byte: 0x80,
        }
    );
    assert_eq!(
        FixedAscii::<4>::decode_field(&null_pad_decoder, b"abc").unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );
    assert_eq!(
        FixedAscii::<4>::new("ab")
            .unwrap()
            .encode_field(&mut [0u8; 3])
            .unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );

    let null_term_dt = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ));
    let null_term_decoder = FixedAscii::<4>::field_decoder(&null_term_dt).unwrap();
    assert_eq!(
        FixedAscii::<4>::decode_field(&null_term_decoder, b"a\xff\0\0").unwrap_err(),
        FormatError::InvalidAscii {
            index: 1,
            byte: 0xff,
        }
    );

    let space_pad_dt = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        StringPadding::SpacePad,
        CharacterSet::Ascii,
    ));
    let space_pad_decoder = FixedAscii::<4>::field_decoder(&space_pad_dt).unwrap();
    assert_eq!(
        FixedAscii::<4>::decode_field(&space_pad_decoder, b"a\xfe  ").unwrap_err(),
        FormatError::InvalidAscii {
            index: 1,
            byte: 0xfe,
        }
    );
}

#[test]
fn array_compound_field_round_trips_primitives_nested_arrays_and_fixed_ascii() {
    let primitive_dt = <[i32; 3] as H5CompoundField>::datatype().unwrap();
    assert_eq!(
        primitive_dt,
        Datatype::Array(
            ArrayType::new(Datatype::FixedPoint(FixedPointType::i32()), vec![3]).unwrap()
        )
    );
    let mut encoded = [0u8; 12];
    [-1i32, 0, 42].encode_field(&mut encoded).unwrap();
    let decoder = <[i32; 3] as H5CompoundField>::field_decoder(&primitive_dt).unwrap();
    assert_eq!(
        <[i32; 3] as H5CompoundField>::decode_field(&decoder, &encoded).unwrap(),
        [-1, 0, 42]
    );

    let be_array_dt = Datatype::Array(
        ArrayType::new(
            Datatype::FixedPoint(
                FixedPointType::new(4, DatatypeByteOrder::BigEndian, true, 0, 32).unwrap(),
            ),
            vec![3],
        )
        .unwrap(),
    );
    let be_decoder = <[i32; 3] as H5CompoundField>::field_decoder(&be_array_dt).unwrap();
    let mut be_bytes = Vec::new();
    for value in [-10i32, 20, -30] {
        be_bytes.extend_from_slice(&value.to_be_bytes());
    }
    assert_eq!(
        <[i32; 3] as H5CompoundField>::decode_field(&be_decoder, &be_bytes).unwrap(),
        [-10, 20, -30]
    );

    let nested_value: [[f32; 2]; 3] = [[1.0, -2.5], [3.25, 0.0], [-4.5, 6.75]];
    let nested_dt = <[[f32; 2]; 3] as H5CompoundField>::datatype().unwrap();
    let mut nested_bytes = [0u8; 24];
    nested_value.encode_field(&mut nested_bytes).unwrap();
    let nested_decoder = <[[f32; 2]; 3] as H5CompoundField>::field_decoder(&nested_dt).unwrap();
    assert_eq!(
        <[[f32; 2]; 3] as H5CompoundField>::decode_field(&nested_decoder, &nested_bytes).unwrap(),
        nested_value
    );

    let ascii_array = [
        FixedAscii::<4>::new("ab").unwrap(),
        FixedAscii::<4>::new("wxyz").unwrap(),
    ];
    let ascii_dt = <[FixedAscii<4>; 2] as H5CompoundField>::datatype().unwrap();
    let mut ascii_bytes = [0u8; 8];
    ascii_array.encode_field(&mut ascii_bytes).unwrap();
    assert_eq!(&ascii_bytes, b"ab\0\0wxyz");
    let ascii_decoder = <[FixedAscii<4>; 2] as H5CompoundField>::field_decoder(&ascii_dt).unwrap();
    assert_eq!(
        <[FixedAscii<4>; 2] as H5CompoundField>::decode_field(&ascii_decoder, &ascii_bytes)
            .unwrap(),
        ascii_array
    );
}

#[test]
fn array_compound_field_rejects_zero_length_invalid_datatypes_and_wrong_buffer_lengths() {
    assert_eq!(
        <[i32; 0] as H5CompoundField>::datatype().unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );
    let array_3 = Datatype::Array(
        ArrayType::new(Datatype::FixedPoint(FixedPointType::i32()), vec![3]).unwrap(),
    );
    assert_eq!(
        <[i32; 0] as H5CompoundField>::field_decoder(&array_3).unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );
    assert_eq!(
        [0i32; 0].encode_field(&mut []).unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );

    let rank_2 = Datatype::Array(
        ArrayType::new(
            Datatype::FloatingPoint(FloatingPointType::f32()),
            vec![2, 3],
        )
        .unwrap(),
    );
    assert_eq!(
        <[f32; 6] as H5CompoundField>::field_decoder(&rank_2).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );
    assert_eq!(
        <[[f32; 3]; 2] as H5CompoundField>::field_decoder(&rank_2).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );

    assert_eq!(
        <[i32; 2] as H5CompoundField>::field_decoder(&array_3).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );
    assert_eq!(
        <[u32; 3] as H5CompoundField>::field_decoder(&array_3).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );
    assert_eq!(
        <[i32; 3] as H5CompoundField>::field_decoder(&Datatype::FixedPoint(FixedPointType::i32()))
            .unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new())
    );

    let decoder = <[i32; 3] as H5CompoundField>::field_decoder(&array_3).unwrap();
    assert_eq!(
        <[i32; 3] as H5CompoundField>::decode_field(&decoder, &[0u8; 11]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 12,
            actual: 11,
        }
    );
    assert_eq!(
        [1i32, 2, 3].encode_field(&mut [0u8; 11]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 12,
            actual: 11,
        }
    );
    assert_eq!(
        [1i32, 2, 3].encode_field(&mut []).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 12,
            actual: 0,
        }
    );
    assert_eq!(
        [1i32, 2, 3].encode_field(&mut [0u8; 9]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 12,
            actual: 9,
        }
    );
}

#[test]
fn checked_compound_builder_builds_members_and_rejects_bounds_overlap_and_duplicates() {
    let mut builder = CheckedCompoundBuilder::new(const { NonZeroU32::new(16).unwrap() }, 2);
    builder
        .push_checked(c"first", 0, const { NonZeroU32::new(4).unwrap() }, || {
            Ok(Datatype::u32())
        })
        .unwrap();
    builder
        .push_checked(c"second", 8, const { NonZeroU32::new(8).unwrap() }, || {
            Ok(Datatype::f64())
        })
        .unwrap();

    let mut invoked = false;
    let out_of_bounds = builder
        .push_checked(
            c"past_end",
            14,
            const { NonZeroU32::new(4).unwrap() },
            || {
                invoked = true;
                Ok(Datatype::u32())
            },
        )
        .unwrap_err();
    assert_eq!(
        out_of_bounds,
        FormatError::CompoundFieldOutOfBounds {
            name: DatatypeMemberName::from(c"past_end"),
            offset: 14,
            field_size: 4,
            compound_size: 16,
        }
    );
    assert!(!invoked);

    let overlap = builder
        .push_checked(c"overlap", 2, const { NonZeroU32::new(4).unwrap() }, || {
            invoked = true;
            Ok(Datatype::u32())
        })
        .unwrap_err();
    assert_eq!(
        overlap,
        FormatError::CompoundFieldOverlap {
            first: DatatypeMemberName::from(c"first"),
            second: DatatypeMemberName::from(c"overlap"),
        }
    );
    assert!(!invoked);

    let compound = builder.finish().unwrap();
    assert_eq!(compound.size().get(), 16);
    assert_eq!(compound.members().len(), 2);
    assert_eq!(
        compound.members()[0].name(),
        &DatatypeMemberName::from(c"first")
    );
    assert_eq!(compound.members()[0].byte_offset(), 0);
    assert_eq!(compound.members()[0].datatype(), &Datatype::u32());
    assert_eq!(
        compound.members()[1].name(),
        &DatatypeMemberName::from(c"second")
    );
    assert_eq!(compound.members()[1].byte_offset(), 8);
    assert_eq!(compound.members()[1].datatype(), &Datatype::f64());

    let mut duplicate = CheckedCompoundBuilder::new(const { NonZeroU32::new(8).unwrap() }, 2);
    duplicate
        .push_checked(c"same", 0, const { NonZeroU32::new(4).unwrap() }, || {
            Ok(Datatype::u32())
        })
        .unwrap();
    duplicate
        .push_checked(c"same", 4, const { NonZeroU32::new(4).unwrap() }, || {
            Ok(Datatype::u32())
        })
        .unwrap();
    assert_eq!(
        duplicate.finish().unwrap_err(),
        FormatError::DuplicateCompoundField(DatatypeMemberName::from(c"same"))
    );
}

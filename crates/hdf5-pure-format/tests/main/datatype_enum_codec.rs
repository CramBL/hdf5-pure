use hdf5_pure_core::{
    Datatype, DatatypeByteOrder, DatatypeMemberName, EnumMember, FloatingPointType, FormatError,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::{
    DatatypeMessage, DatatypeProperties, DatatypeVersion, OffsetWidth, write,
};
use rstest::rstest;
use test_util::datatype::containers::{self, CompoundField, EnumValue, MemberOffset};
use test_util::datatype::leaf::{Leaf, Order, Version};
use test_util::datatype::{self, VariableLengthSequence};

#[rstest]
#[case::one_one(DatatypeVersion::One, Version::One)]
#[case::two_one(DatatypeVersion::Two, Version::One)]
#[case::two_two(DatatypeVersion::Two, Version::Two)]
#[case::three_one(DatatypeVersion::Three, Version::One)]
#[case::three_two(DatatypeVersion::Three, Version::Two)]
#[case::three_three(DatatypeVersion::Three, Version::Three)]
#[case::four_one(DatatypeVersion::Four, Version::One)]
#[case::four_two(DatatypeVersion::Four, Version::Two)]
#[case::four_three(DatatypeVersion::Four, Version::Three)]
#[case::four_four(DatatypeVersion::Four, Version::Four)]
#[case::five_one(DatatypeVersion::Five, Version::One)]
#[case::five_two(DatatypeVersion::Five, Version::Two)]
#[case::five_three(DatatypeVersion::Five, Version::Three)]
#[case::five_four(DatatypeVersion::Five, Version::Four)]
#[case::five_five(DatatypeVersion::Five, Version::Five)]
fn datatype_enum_codecs_preserve_versions_and_integer_properties(
    #[case] version: DatatypeVersion,
    #[case] child_version: Version,
    #[values(Leaf::Integer, Leaf::LittleInteger)] leaf: Leaf,
) {
    let child = leaf.bytes(child_version);
    let members = [
        EnumValue {
            name: b"first",
            value: &[0xf8, 0xff, 0xff, 0xff],
        },
        EnumValue {
            name: "第二".as_bytes(),
            value: &[0x38, 0, 0, 0],
        },
    ];
    let bytes = containers::enumeration(version.get(), [2, 0, 0], 4, &child, &members);
    let expected = checked(version, &child, &members).unwrap();
    assert_encoding(&bytes, expected);
}

#[test]
fn datatype_enum_codecs_preserve_wide_values() {
    let mut child = datatype::header(datatype::Class::FIXED_POINT, 1, [8, 0, 0], 16);
    child.extend([0, 0, 128, 0]);
    let members = [EnumValue {
        name: b"wide",
        value: &[0xa5; 16],
    }];
    let bytes = containers::enumeration(5, [1, 0, 0], 16, &child, &members);
    assert_encoding(
        &bytes,
        checked(DatatypeVersion::Five, &child, &members).unwrap(),
    );
}

#[rstest]
#[case::high_byte(257)]
#[case::maximum(u16::MAX)]
fn datatype_enum_codecs_preserve_member_counts(#[case] count: u16) {
    let child = Leaf::LittleInteger.bytes(Version::One);
    let names = (0..count)
        .map(|index| format!("member{index}"))
        .collect::<Vec<_>>();
    let values = (0..count)
        .map(|index| (u32::from(index) << 3).to_le_bytes())
        .collect::<Vec<_>>();
    let members = names
        .iter()
        .zip(&values)
        .map(|(name, value)| EnumValue {
            name: name.as_bytes(),
            value,
        })
        .collect::<Vec<_>>();
    let [low, high] = count.to_le_bytes();
    let bytes = containers::enumeration(3, [low, high, 0], 4, &child, &members);
    assert_encoding(
        &bytes,
        checked(DatatypeVersion::Three, &child, &members).unwrap(),
    );
}

#[rstest]
#[case::legacy_one(DatatypeVersion::One, Version::One)]
#[case::legacy_two(DatatypeVersion::Two, Version::Two)]
#[case::unpadded(DatatypeVersion::Three, Version::Two)]
fn datatype_enum_codecs_preserve_nested_mixtures(
    #[case] enum_version: DatatypeVersion,
    #[case] integer_version: Version,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let child = Leaf::Integer.bytes(integer_version);
    let fields = [EnumValue {
        name: b"member\xffx",
        value: &[1, 2, 3, 4],
    }];
    let enumeration = containers::enumeration(enum_version.get(), [1, 0, 0], 4, &child, &fields);
    let array = datatype::array(4, [0; 3], 8, 1, &[2], &enumeration);
    let descriptor = 8 + u32::from(width.get());
    let sequence = datatype::variable_length(4, [0; 3], descriptor, &array);
    let compound = containers::compound(
        5,
        [1, 0, 0],
        descriptor,
        MemberOffset::One,
        &[CompoundField {
            name: b"values",
            offset: 0,
            datatype: &sequence,
        }],
    );
    let bytes = datatype::array(5, [0; 3], descriptor * 2, 1, &[2], &compound);
    let (message, consumed) = DatatypeMessage::parse_prefix(&bytes).unwrap();
    assert_eq!(consumed, bytes.len());
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&bytes).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (message.to_datatype().unwrap(), consumed)
    );
    assert_eq!(message.serialize(width).unwrap(), bytes);
    assert_bounded_encoding(&message, width, &bytes);
    let DatatypeProperties::Array {
        base_type,
        dimensions,
    } = message.properties()
    else {
        panic!("{message:?}")
    };
    assert_eq!(dimensions, &[2]);
    assert_eq!(base_type.version(), DatatypeVersion::Five);
    let DatatypeProperties::Compound { size, members } = base_type.properties() else {
        panic!("{base_type:?}")
    };
    assert_eq!(*size, descriptor);
    let sequence = members[0].datatype();
    assert_eq!(sequence.version(), DatatypeVersion::Four);
    let DatatypeProperties::VariableLengthSequence { base_type } = sequence.properties() else {
        panic!("{sequence:?}")
    };
    assert_eq!(base_type.version(), DatatypeVersion::Four);
    let DatatypeProperties::Array {
        base_type,
        dimensions,
    } = base_type.properties()
    else {
        panic!("{base_type:?}")
    };
    assert_eq!(dimensions, &[2]);
    assert_eq!(**base_type, checked(enum_version, &child, &fields).unwrap());
}

#[rstest]
#[case::empty(vec![], FormatError::InvalidEnumerationMemberCount { count: 0 })]
#[case::empty_name(vec![(b"".as_slice(), vec![0; 4])], FormatError::EmptyEnumMemberName { index: 0 })]
#[case::duplicate_name(vec![(b"\xff".as_slice(), vec![0; 4]), (b"\xff".as_slice(), vec![1; 4])], FormatError::DuplicateEnumMemberName(DatatypeMemberName::new(b"\xff").unwrap()))]
#[case::duplicate_value(vec![(b"\xff".as_slice(), vec![0; 4]), (b"\xfe".as_slice(), vec![0; 4])], FormatError::DuplicateEnumMemberValue { first: DatatypeMemberName::new(b"\xff").unwrap(), second: DatatypeMemberName::new(b"\xfe").unwrap() })]
fn datatype_enum_codecs_reject_invalid_members(
    #[case] members: Vec<(&[u8], Vec<u8>)>,
    #[case] expected: FormatError,
    #[values(DatatypeVersion::One, DatatypeVersion::Three)] version: DatatypeVersion,
) {
    let child = Leaf::Integer.bytes(Version::One);
    let fields = members
        .iter()
        .map(|(name, value)| EnumValue { name, value })
        .collect::<Vec<_>>();
    assert_eq!(checked(version, &child, &fields).unwrap_err(), expected);
    let [low, high] = u16::try_from(fields.len()).unwrap().to_le_bytes();
    let bytes = containers::enumeration(version.get(), [low, high, 0], 4, &child, &fields);
    assert_eq!(DatatypeMessage::parse(&bytes).unwrap_err(), expected);
}

#[rstest]
#[case::low([1, 0, 1], 0x01_0001)]
#[case::high([0, 0, 0x80], 0x80_0000)]
fn datatype_enum_parser_rejects_reserved_flags(
    #[case] flags: [u8; 3],
    #[case] bits: u32,
    #[values(Version::One, Version::Two, Version::Three)] version: Version,
) {
    assert_eq!(
        DatatypeMessage::parse(&datatype::header(
            datatype::Class::ENUMERATED,
            version.get(),
            flags,
            4
        ))
        .unwrap_err(),
        FormatError::InvalidDatatypeFlags {
            class: 8,
            version: version.get(),
            flags: bits
        }
    );
}

#[rstest]
fn datatype_enum_parser_rejects_newer_bases(
    #[values(DatatypeVersion::One, DatatypeVersion::Two, DatatypeVersion::Three)]
    version: DatatypeVersion,
) {
    let child = Leaf::Integer.bytes(Version::Five);
    let members = [EnumValue {
        name: b"x",
        value: &[0; 4],
    }];
    let expected = FormatError::DatatypeChildVersion {
        class: 8,
        version: version.get(),
        child_version: 5,
    };
    assert_eq!(checked(version, &child, &members).unwrap_err(), expected);
    assert_eq!(
        DatatypeMessage::parse(&containers::enumeration(
            version.get(),
            [1, 0, 0],
            4,
            &child,
            &members
        ))
        .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::smaller(2)]
#[case::larger(8)]
#[case::zero(0)]
fn datatype_enum_parsers_reject_size_mismatch(#[case] size: u32) {
    let child = Leaf::Integer.bytes(Version::One);
    let values = [EnumValue {
        name: b"one",
        value: &1_u32.to_be_bytes(),
    }];
    let bytes = containers::enumeration(Version::Three.get(), [1, 0, 0], size, &child, &values);
    let expected = FormatError::EnumBaseSizeMismatch { size, base_size: 4 };
    assert_eq!(DatatypeMessage::parse(&bytes).unwrap_err(), expected);
    assert_eq!(read::Datatype::parse_prefix(&bytes).unwrap_err(), expected);
    let array = datatype::array(Version::Three.get(), [0; 3], 8, 1, &[2], &bytes);
    assert_eq!(DatatypeMessage::parse(&array).unwrap_err(), expected);
    assert_eq!(read::Datatype::parse_prefix(&array).unwrap_err(), expected);
}

#[test]
fn datatype_enum_codecs_preserve_the_decoded_floating_point_base() {
    let bytes = datatype::float_enum_body(4);
    let mut data = bytes.clone();
    data.extend_from_slice(&[0xaa, 0xbb]);

    let (decoded, consumed) = read::Datatype::parse_prefix(&data).unwrap();
    let semantic = decoded.into_datatype();
    let (retained, retained_consumed) = DatatypeMessage::parse_prefix(&data).unwrap();
    assert_eq!(consumed, bytes.len());
    assert_eq!(retained_consumed, consumed);
    assert_eq!(retained.to_datatype().unwrap(), semantic);
    let Datatype::Enumeration(enumeration) = &semantic else {
        panic!("expected an enumeration, got {semantic:?}");
    };
    assert_eq!(
        enumeration.base_type(),
        &Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
            DatatypeByteOrder::LittleEndian,
        ))
    );
    assert_eq!(enumeration.size().get(), 4);
    assert_eq!(
        enumeration.members(),
        &[EnumMember::new(
            DatatypeMemberName::new("one").unwrap(),
            1.0f32.to_le_bytes().to_vec()
        )]
    );
    assert_eq!(retained.serialize(OffsetWidth::Eight).unwrap(), bytes);
    assert_eq!(format::serialize_datatype(&semantic).unwrap(), bytes);
}

#[rstest]
#[case::float(Leaf::Float(Order::Little))]
#[case::bitfield(Leaf::Bitfield)]
#[case::string(Leaf::string())]
fn datatype_enum_construction_rejects_noninteger_bases(#[case] leaf: Leaf) {
    let child = leaf.bytes(Version::One);
    assert_eq!(
        checked(DatatypeVersion::Three, &child, &[]).unwrap_err(),
        FormatError::EnumBaseNotInteger
    );
}

#[rstest]
#[case::reserved(0x40, Version::Five, FormatError::InvalidByteOrder(0x40))]
#[case::old_vax(0x41, Version::Two, FormatError::InvalidDatatypeVersion { class: 1, version: 2 })]
fn datatype_enum_parser_preserves_float_base_errors(
    #[case] order: u8,
    #[case] version: Version,
    #[case] expected: FormatError,
) {
    let mut child = Leaf::Float(Order::Little).bytes(version);
    child[1] |= order;
    assert_eq!(
        DatatypeMessage::parse(&containers::enumeration(5, [0; 3], 8, &child, &[])).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::one(DatatypeVersion::One)]
#[case::two(DatatypeVersion::Two)]
#[case::three(DatatypeVersion::Three)]
#[case::four(DatatypeVersion::Four)]
#[case::five(DatatypeVersion::Five)]
fn datatype_enum_codecs_preserve_name_bytes(#[case] version: DatatypeVersion) {
    let child = Leaf::Integer.bytes(Version::One);
    let all_nonzero = (1..=u8::MAX).collect::<Vec<_>>();
    let members = [
        EnumValue {
            name: b"ascii",
            value: &[1; 4],
        },
        EnumValue {
            name: "第二".as_bytes(),
            value: &[2; 4],
        },
        EnumValue {
            name: b"\xff",
            value: &[3; 4],
        },
        EnumValue {
            name: b"\xfe",
            value: &[4; 4],
        },
        EnumValue {
            name: "�".as_bytes(),
            value: &[5; 4],
        },
        EnumValue {
            name: &all_nonzero,
            value: &[6; 4],
        },
        EnumValue {
            name: b"seven\xffx",
            value: &[7; 4],
        },
        EnumValue {
            name: b"eight\xffxy",
            value: &[8; 4],
        },
        EnumValue {
            name: b"nine\xffxyzw",
            value: &[9; 4],
        },
    ];
    let bytes = containers::enumeration(version.get(), [9, 0, 0], 4, &child, &members);
    let expected = checked(version, &child, &members).unwrap();
    assert_bounded_encoding(&expected, OffsetWidth::Eight, &bytes);
    assert_encoding(&bytes, expected);
    let semantic = read::Datatype::from_record(&bytes).unwrap().into_datatype();
    let canonical = containers::enumeration(3, [9, 0, 0], 4, &child, &members);
    assert_eq!(format::serialize_datatype(&semantic).unwrap(), canonical);
}

#[test]
fn datatype_enum_codecs_exclude_legacy_padding_from_names() {
    let bytes = containers::legacy_enumeration();
    let mut input = bytes.clone();
    input[26..28].copy_from_slice(&[0xfe, 0xff]);
    input[35] = 0xfd;

    let (message, consumed) = DatatypeMessage::parse_prefix(&input).unwrap();
    assert_eq!(consumed, input.len());
    assert_eq!(message, DatatypeMessage::parse(&bytes).unwrap());
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&input).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (message.to_datatype().unwrap(), consumed)
    );
    assert_eq!(message.serialize(OffsetWidth::Eight).unwrap(), bytes);
}

#[rstest]
#[case::unterminated_name(34, 35, 29)]
#[case::padding(35, 36, 36)]
#[case::values(43, 44, 44)]
fn datatype_enum_parsers_report_incomplete_nested_legacy_fields(
    #[case] available: usize,
    #[case] retained_expected: usize,
    #[case] semantic_expected: usize,
) {
    let child = containers::legacy_enumeration();
    let body = VariableLengthSequence::new(Version::Five, 8, &child[..available]).build();
    let prefix = body.len() - available;
    assert_eq!(
        DatatypeMessage::parse(&body).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: prefix + retained_expected,
            available: body.len(),
        }
    );
    assert_eq!(
        read::Datatype::parse_prefix(&body).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: prefix + semantic_expected,
            available: body.len(),
        }
    );
}

#[rstest]
#[case::parent(8, 16)]
#[case::name(20, 21)]
#[case::unterminated_name(21, 22)]
#[case::value(25, 26)]
fn datatype_enum_parser_reports_incomplete_fields(
    #[case] available: usize,
    #[case] expected: usize,
) {
    let child = Leaf::Integer.bytes(Version::One);
    let bytes = containers::enumeration(
        3,
        [1, 0, 0],
        4,
        &child,
        &[EnumValue {
            name: b"x",
            value: &[0; 4],
        }],
    );
    assert_eq!(
        DatatypeMessage::parse(&bytes[..available]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available
        }
    );
}

#[test]
fn datatype_enum_parser_checks_wide_value_bounds_before_copying() {
    let mut child = Leaf::Integer.bytes(Version::One);
    child[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let bytes = containers::enumeration(
        3,
        [1, 0, 0],
        u32::MAX,
        &child,
        &[EnumValue {
            name: b"x",
            value: &[],
        }],
    );
    let end = u64::from(u32::MAX) + 22;
    let expected = if let Ok(expected) = usize::try_from(end) {
        FormatError::UnexpectedEof {
            expected,
            available: bytes.len(),
        }
    } else {
        FormatError::ValueTooLargeForPlatform {
            value: end,
            target: "the address space",
        }
    };
    assert_eq!(DatatypeMessage::parse(&bytes).unwrap_err(), expected);
}

fn checked(
    version: DatatypeVersion,
    child: &[u8],
    members: &[EnumValue<'_>],
) -> Result<DatatypeMessage, FormatError> {
    let members: Vec<EnumMember> = members
        .iter()
        .map(|member| {
            let EnumValue { name, value } = member;
            EnumMember::new(DatatypeMemberName::new(name).unwrap(), value.to_vec())
        })
        .collect();
    DatatypeMessage::new(
        version,
        DatatypeProperties::Enumeration {
            base_type: Box::new(DatatypeMessage::parse(child).unwrap()),
            members,
        },
    )
}

fn assert_encoding(bytes: &[u8], expected: DatatypeMessage) {
    let mut input = bytes.to_vec();
    input.push(0xff);
    let (message, consumed) = DatatypeMessage::parse_prefix(&input).unwrap();
    assert_eq!(consumed, bytes.len());
    assert_eq!(message, expected);
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&input).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (expected.to_datatype().unwrap(), bytes.len())
    );
    assert_eq!(message.serialize(OffsetWidth::Eight).unwrap(), bytes);
}

fn assert_bounded_encoding(message: &DatatypeMessage, width: OffsetWidth, bytes: &[u8]) {
    let datatype = write::Datatype::from_message(message, width).unwrap();
    assert_eq!(datatype.encoded_size(), bytes.len());
    let mut output = vec![0xff; bytes.len() + 1];
    let available = bytes.len() - 1;
    assert_eq!(
        datatype.write_into(&mut output[..available]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: bytes.len(),
            available,
        }
    );
    assert_eq!(output, vec![0xff; bytes.len() + 1]);
    assert_eq!(datatype.write_into(&mut output).unwrap(), bytes.len());
    assert_eq!(output[..bytes.len()], *bytes);
    assert_eq!(output[bytes.len()..], [0xff]);
}

#[test]
fn datatype_enum_construction_rejects_unencodable_member_counts() {
    let child = DatatypeMessage::parse(&Leaf::Integer.bytes(Version::One)).unwrap();
    let count = usize::from(u16::MAX) + 1;
    assert_eq!(
        DatatypeMessage::new(
            DatatypeVersion::Three,
            DatatypeProperties::Enumeration {
                base_type: Box::new(child),
                members: vec![
                    EnumMember::new(DatatypeMemberName::new("x").unwrap(), vec![0; 4]);
                    count
                ],
            }
        )
        .unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: u64::try_from(count).unwrap(),
            target: "16 bits"
        }
    );
}

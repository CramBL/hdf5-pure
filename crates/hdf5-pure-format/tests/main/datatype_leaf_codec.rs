use hdf5_pure_core::{
    BitFieldType, CharacterSet, Datatype, DatatypeByteOrder, FixedPointType, FloatingPointType,
    FormatError, MantissaNormalization, ReferenceKind, ReferenceType, StringPadding, TimeType,
};
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::{
    DatatypeMessage, DatatypeProperties, DatatypeVersion, OffsetWidth,
};
use rstest::rstest;
use test_util::datatype::float_context::Context;
use test_util::datatype::leaf::{
    self, Charset, FullOpaqueProperty, Leaf, OpaqueTag, Order, Padding, VaxVersion, Version,
};
use test_util::datatype::{Class, LegacyReference};

#[rstest]
#[case::integer_v1(Leaf::Integer, Version::One, OffsetWidth::Two)]
#[case::little_unsigned_integer_v2(Leaf::LittleInteger, Version::Two, OffsetWidth::Four)]
#[case::integer_v3(Leaf::Integer, Version::Three, OffsetWidth::Eight)]
#[case::little_unsigned_integer_v4(Leaf::LittleInteger, Version::Four, OffsetWidth::Two)]
#[case::integer_v5(Leaf::Integer, Version::Five, OffsetWidth::Four)]
#[case::little_float(Leaf::Float(Order::Little), Version::One, OffsetWidth::Eight)]
#[case::big_float(Leaf::Float(Order::Big), Version::Two, OffsetWidth::Two)]
#[case::unnormalized_float(
    Leaf::UnnormalizedFloat(Order::Little),
    Version::Three,
    OffsetWidth::Four
)]
#[case::implied_float(Leaf::ImpliedFloat(Order::Big), Version::Four, OffsetWidth::Eight)]
#[case::low_padded_float(Leaf::LowPaddedFloat(Order::Little), Version::Five, OffsetWidth::Two)]
#[case::high_padded_float(Leaf::HighPaddedFloat(Order::Little), Version::One, OffsetWidth::Four)]
#[case::internally_padded_float(
    Leaf::InternallyPaddedFloat(Order::Little),
    Version::Five,
    OffsetWidth::Eight
)]
#[case::time_v1(Leaf::Time, Version::One, OffsetWidth::Two)]
#[case::little_time_v2(Leaf::LittleTime, Version::Two, OffsetWidth::Four)]
#[case::time_v3(Leaf::Time, Version::Three, OffsetWidth::Eight)]
#[case::little_time_v4(Leaf::LittleTime, Version::Four, OffsetWidth::Two)]
#[case::time_v5(Leaf::Time, Version::Five, OffsetWidth::Four)]
#[case::string(Leaf::string(), Version::One, OffsetWidth::Eight)]
#[case::ascii_null_terminate(
    Leaf::String { padding: Padding::NullTerminate, charset: Charset::Ascii },
    Version::Two,
    OffsetWidth::Two
)]
#[case::ascii_null_pad(
    Leaf::String { padding: Padding::NullPad, charset: Charset::Ascii },
    Version::Three,
    OffsetWidth::Four
)]
#[case::ascii_space_pad(
    Leaf::String { padding: Padding::SpacePad, charset: Charset::Ascii },
    Version::Four,
    OffsetWidth::Eight
)]
#[case::utf8_null_terminate(
    Leaf::String { padding: Padding::NullTerminate, charset: Charset::Utf8 },
    Version::Five,
    OffsetWidth::Two
)]
#[case::utf8_null_pad(
    Leaf::String { padding: Padding::NullPad, charset: Charset::Utf8 },
    Version::Three,
    OffsetWidth::Four
)]
#[case::bitfield_v1(Leaf::Bitfield, Version::One, OffsetWidth::Eight)]
#[case::little_bitfield_v2(Leaf::LittleBitfield, Version::Two, OffsetWidth::Two)]
#[case::bitfield_v3(Leaf::Bitfield, Version::Three, OffsetWidth::Four)]
#[case::little_bitfield_v4(Leaf::LittleBitfield, Version::Four, OffsetWidth::Eight)]
#[case::bitfield_v5(Leaf::Bitfield, Version::Five, OffsetWidth::Two)]
#[case::opaque_empty(Leaf::Opaque(OpaqueTag::Empty), Version::One, OffsetWidth::Four)]
#[case::opaque_raw(Leaf::Opaque(OpaqueTag::NonAscii), Version::Two, OffsetWidth::Eight)]
#[case::opaque_aligned(Leaf::Opaque(OpaqueTag::Aligned), Version::Three, OffsetWidth::Two)]
#[case::opaque_maximum(Leaf::Opaque(OpaqueTag::Maximum), Version::Four, OffsetWidth::Four)]
#[case::opaque_aligned_v5(Leaf::Opaque(OpaqueTag::Aligned), Version::Five, OffsetWidth::Eight)]
fn datatype_leaf_codecs_preserve_versions_and_properties(
    #[case] leaf: Leaf,
    #[case] version: Version,
    #[case] offsets: OffsetWidth,
) {
    assert_leaf(&leaf, version, offsets);
}

#[rstest]
#[case::v3_two(VaxVersion::Three, OffsetWidth::Two)]
#[case::v4_four(VaxVersion::Four, OffsetWidth::Four)]
#[case::v5_eight(VaxVersion::Five, OffsetWidth::Eight)]
fn datatype_leaf_codecs_preserve_vax_metadata(
    #[case] version: VaxVersion,
    #[case] offsets: OffsetWidth,
) {
    assert_leaf_bytes(
        &leaf::vax_bytes(version),
        &floating_properties(
            DatatypeByteOrder::Vax,
            MantissaNormalization::LeadingOne,
            [true; 3],
        ),
        offsets,
    );
}

#[rstest]
#[case::zero(0)]
#[case::six(6)]
#[case::fifteen(15)]
fn datatype_leaf_parser_rejects_unsupported_versions(#[case] version: u8) {
    let mut bytes = Leaf::Integer.bytes(Version::One);
    bytes[0] = version << 4;
    let expected = FormatError::InvalidDatatypeMessageVersion(version);
    assert_eq!(DatatypeMessage::parse(&bytes).unwrap_err(), expected);
    assert_eq!(read::Datatype::parse_prefix(&bytes).unwrap_err(), expected);
}

#[rstest]
fn datatype_leaf_parser_rejects_reserved_float_order(
    #[values(
        Version::One,
        Version::Two,
        Version::Three,
        Version::Four,
        Version::Five
    )]
    version: Version,
) {
    let mut bytes = Leaf::Float(Order::Little).bytes(version);
    bytes[1] |= 0x40;
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidByteOrder(0x40)
    );
}

#[rstest]
fn datatype_leaf_parser_rejects_vax_before_version_three(
    #[values(Version::One, Version::Two)] version: Version,
) {
    let mut bytes = leaf::vax_bytes(VaxVersion::Three);
    bytes[0] = (version.get() << 4) | Class::FLOATING_POINT.0;
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeVersion {
            class: 1,
            version: version.get()
        }
    );
}

#[rstest]
#[case::fixed(Leaf::Integer, [0x10, 0, 0], 0)]
#[case::float(Leaf::Float(Order::Little), [0x80, 0, 0], 1)]
#[case::float_third_byte(Leaf::Float(Order::Little), [0, 0, 1], 1)]
#[case::time(Leaf::Time, [2, 0, 0], 2)]
#[case::string(Leaf::string(), [0, 1, 0], 3)]
#[case::bitfield(Leaf::Bitfield, [8, 0, 0], 4)]
fn datatype_leaf_parser_rejects_reserved_flags(
    #[case] leaf: Leaf,
    #[case] flags: [u8; 3],
    #[case] class: u8,
) {
    let mut bytes = leaf.bytes(Version::Five);
    bytes[1..4].copy_from_slice(&flags);
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeFlags {
            class,
            version: 5,
            flags: u32::from_le_bytes([flags[0], flags[1], flags[2], 0]),
        }
    );
}

#[rstest]
#[case::normalization(Leaf::Float(Order::Little), [0x30, 63, 0], FormatError::InvalidMantissaNormalization(3))]
#[case::padding(Leaf::string(), [3, 0, 0], FormatError::InvalidStringPadding(3))]
#[case::charset(Leaf::string(), [0x20, 0, 0], FormatError::InvalidCharacterSet(2))]
#[case::opaque_flags(Leaf::Opaque(OpaqueTag::Empty), [0, 1, 0], FormatError::InvalidOpaqueReservedBits { bits: 1 })]
#[case::opaque_length(Leaf::Opaque(OpaqueTag::NonAscii), [1, 0, 0], FormatError::InvalidOpaqueTagLength { length: 1 })]
fn datatype_leaf_parser_preserves_property_errors(
    #[case] leaf: Leaf,
    #[case] flags: [u8; 3],
    #[case] expected: FormatError,
) {
    let mut bytes = leaf.bytes(Version::Five);
    bytes[1..4].copy_from_slice(&flags);
    assert_eq!(DatatypeMessage::parse(&bytes).unwrap_err(), expected);
}

#[rstest]
#[case::class(0, 8)]
#[case::flags(1, 8)]
#[case::flags_end(3, 8)]
#[case::size(4, 8)]
#[case::size_end(7, 8)]
#[case::offset(8, 20)]
#[case::offset_end(9, 20)]
#[case::precision(10, 20)]
#[case::precision_end(11, 20)]
#[case::exponent_location(12, 20)]
#[case::exponent_size(13, 20)]
#[case::mantissa_location(14, 20)]
#[case::mantissa_size(15, 20)]
#[case::bias(16, 20)]
#[case::bias_end(19, 20)]
fn datatype_leaf_parser_reports_truncated_fields(
    #[case] available: usize,
    #[case] expected: usize,
) {
    let bytes = Leaf::Float(Order::Little).bytes(Version::Three);
    assert_leaf_errors(
        &bytes[..available],
        &FormatError::UnexpectedEof {
            expected,
            available,
        },
    );
}

#[rstest]
#[case::fixed_point(Leaf::Integer)]
#[case::floating_point(Leaf::Float(Order::Little))]
#[case::time(Leaf::Time)]
#[case::bitfield(Leaf::Bitfield)]
fn incomplete_atomic_property_blocks_report_eof_with_reserved_bits_set(#[case] leaf: Leaf) {
    let mut bytes = leaf.bytes(Version::One);
    bytes[3] = 0x01;
    assert_leaf_errors(
        &bytes[..bytes.len() - 1],
        &FormatError::UnexpectedEof {
            expected: bytes.len(),
            available: bytes.len() - 1,
        },
    );
}

#[rstest]
#[case::fixed_point(Leaf::Integer, Class::FIXED_POINT)]
#[case::time(Leaf::Time, Class::TIME)]
#[case::string(Leaf::string(), Class::STRING)]
#[case::bitfield(Leaf::Bitfield, Class::BIT_FIELD)]
fn retained_parser_rejects_reserved_bits_accepted_by_semantic_parser(
    #[case] leaf: Leaf,
    #[case] class: Class,
) {
    let version = Version::One;
    let mut bytes = leaf.bytes(version);
    let (expected, expected_len) = read::Datatype::parse_prefix(&bytes).unwrap();
    bytes[3] = 0x01;
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&bytes).unwrap();
    assert_eq!(
        (decoded.datatype(), bytes_read),
        (expected.datatype(), expected_len)
    );
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeFlags {
            class: class.0,
            version: version.get(),
            flags: u32::from_le_bytes([bytes[1], bytes[2], bytes[3], 0]),
        },
    );
}

#[rstest]
#[case::integer(Leaf::Integer, 0)]
#[case::float(Leaf::Float(Order::Little), 1)]
#[case::time(Leaf::Time, 2)]
#[case::string(Leaf::string(), 3)]
#[case::bitfield(Leaf::Bitfield, 4)]
#[case::opaque(Leaf::Opaque(OpaqueTag::Empty), 5)]
fn datatype_leaf_parser_rejects_zero_element_sizes(#[case] leaf: Leaf, #[case] class: u8) {
    let mut bytes = leaf.bytes(Version::Three);
    bytes[4..8].fill(0);
    assert_leaf_errors(&bytes, &FormatError::ZeroSizedDatatype { class });
}

#[test]
fn datatype_leaf_parser_preserves_numeric_layout_errors() {
    let mut bytes = Leaf::Float(Order::Little).bytes(Version::Three);
    bytes[10..12].fill(0);
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidFloatingPointRange {
            size: 8,
            bit_offset: 3,
            bit_precision: 0
        }
    );
}

#[test]
fn datatype_leaf_parser_rejects_nonzero_opaque_padding() {
    let mut bytes = Leaf::Opaque(OpaqueTag::NonAscii).bytes(Version::One);
    bytes[11] = 1;
    assert_leaf_errors(
        &bytes,
        &FormatError::InvalidOpaqueTagPadding { offset: 3, byte: 1 },
    );
}

#[test]
fn incomplete_opaque_property_precedes_invalid_padding() {
    let mut bytes = Leaf::Opaque(OpaqueTag::NonAscii).bytes(Version::One);
    bytes[11] = 1;
    let available = bytes.len() - 1;
    assert_leaf_errors(
        &bytes[..available],
        &FormatError::UnexpectedEof {
            expected: bytes.len(),
            available,
        },
    );
}

#[test]
fn invalid_opaque_length_precedes_property_acquisition() {
    let mut bytes = Leaf::Opaque(OpaqueTag::Empty).bytes(Version::One);
    bytes[1] = 9;
    assert_leaf_errors(&bytes, &FormatError::InvalidOpaqueTagLength { length: 9 });
}

#[test]
fn incomplete_complex_parent_properties_precede_invalid_flags() {
    let mut parent = Leaf::Float(Order::Little).bytes(Version::One);
    parent[3] = 1;
    let parent_size = parent.len();
    let bytes = Context::Complex.bytes(&parent[..parent_size - 1]);
    assert_leaf_errors(
        &bytes,
        &FormatError::UnexpectedEof {
            expected: bytes.len() + 1,
            available: bytes.len(),
        },
    );
}

#[rstest]
#[case::object(LegacyReference::Object, ReferenceKind::Object)]
#[case::dataset_region(LegacyReference::DatasetRegion, ReferenceKind::DatasetRegion)]
fn semantic_parser_accepts_and_retained_parser_rejects_legacy_references(
    #[case] fixture: LegacyReference,
    #[case] ref_kind: ReferenceKind,
    #[values(
        Version::One,
        Version::Two,
        Version::Three,
        Version::Four,
        Version::Five
    )]
    version: Version,
) {
    let mut bytes = fixture.bytes(version);
    let consumed = bytes.len();
    bytes.push(0xa5);
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeClass(Class::REFERENCE.0),
    );
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&bytes).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (
            Datatype::Reference(ReferenceType::new(
                core::num::NonZeroU32::new(fixture.size()).unwrap(),
                ref_kind,
            )),
            consumed,
        )
    );
}

#[rstest]
#[case::revised_object(REVISED_OBJECT_REFERENCE_FLAGS, REVISED_OBJECT_REFERENCE_KIND)]
#[case::unknown_kind(0x0f, 15)]
fn semantic_reference_kind_error_precedes_zero_size(#[case] flags: u8, #[case] kind: u8) {
    let mut bytes = LegacyReference::Object.bytes(Version::Four);
    bytes[1] = flags;
    bytes[4..8].fill(0);
    assert_eq!(
        read::Datatype::parse_prefix(&bytes).unwrap_err(),
        FormatError::InvalidReferenceType(kind)
    );
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeClass(Class::REFERENCE.0)
    );
}

#[test]
fn incomplete_reference_header_reports_eof_in_both_parsers() {
    let mut bytes = LegacyReference::Object.bytes(Version::One);
    let expected = bytes.len();
    bytes.truncate(expected - 1);
    assert_leaf_errors(
        &bytes,
        &FormatError::UnexpectedEof {
            expected,
            available: bytes.len(),
        },
    );
}

#[test]
fn zero_size_reference_reports_semantic_size_and_retained_class_errors() {
    let mut bytes = LegacyReference::Object.bytes(Version::One);
    bytes[4..8].fill(0);
    assert_eq!(
        read::Datatype::parse_prefix(&bytes).unwrap_err(),
        FormatError::ZeroSizedDatatype {
            class: Class::REFERENCE.0
        },
    );
    assert_eq!(
        DatatypeMessage::parse(&bytes).unwrap_err(),
        FormatError::InvalidDatatypeClass(Class::REFERENCE.0),
    );
}

// "The Datatype Message" in format specification version 4.0 defines the revised object
// reference kind and its encoding version for datatype message version 4.
const REVISED_OBJECT_REFERENCE_KIND: u8 = 2;
const REVISED_REFERENCE_ENCODING_VERSION: u8 = 1;
const REFERENCE_ENCODING_VERSION_SHIFT: u8 = 4;
const REVISED_OBJECT_REFERENCE_FLAGS: u8 = (REVISED_REFERENCE_ENCODING_VERSION
    << REFERENCE_ENCODING_VERSION_SHIFT)
    | REVISED_OBJECT_REFERENCE_KIND;

fn assert_leaf_errors(bytes: &[u8], expected: &FormatError) {
    assert_eq!(read::Datatype::parse_prefix(bytes).unwrap_err(), *expected);
    assert_eq!(DatatypeMessage::parse(bytes).unwrap_err(), *expected);
}

#[rstest]
#[case::aligned(FullOpaqueProperty::Eight)]
#[case::maximum(FullOpaqueProperty::Maximum)]
fn datatype_leaf_parser_retains_versions_in_full_opaque_properties(
    #[case] property: FullOpaqueProperty,
    #[values(
        Version::One,
        Version::Two,
        Version::Three,
        Version::Four,
        Version::Five
    )]
    version: Version,
) {
    let bytes = property.bytes(version);
    let (message, consumed) = DatatypeMessage::parse_prefix(&bytes).unwrap();
    assert_eq!(consumed, bytes.len());
    assert_eq!(message.version().get(), version.get());
    assert_eq!(
        message.properties(),
        &DatatypeProperties::Opaque {
            size: 3,
            tag: vec![b't'; usize::from(property.length())]
        }
    );
    match property {
        FullOpaqueProperty::Eight => {
            assert_eq!(
                message.serialize(OffsetWidth::Eight).unwrap(),
                Leaf::Opaque(OpaqueTag::Aligned).bytes(version)
            );
        }
        FullOpaqueProperty::Maximum => {
            assert_eq!(
                message.serialize(OffsetWidth::Eight).unwrap_err(),
                FormatError::OpaqueTagTooLong { length: 248 }
            );
        }
    }
}

fn assert_leaf(leaf: &Leaf, version: Version, offsets: OffsetWidth) {
    assert_leaf_bytes(&leaf.bytes(version), &properties(leaf), offsets);
}

fn assert_leaf_bytes(expected: &[u8], properties: &DatatypeProperties, offsets: OffsetWidth) {
    let message = DatatypeMessage::new(
        DatatypeVersion::try_from(expected[0] >> 4).unwrap(),
        properties.clone(),
    )
    .unwrap();
    assert_eq!(message.serialize(offsets).unwrap(), expected);
    let mut input = expected.to_owned();
    input.extend_from_slice(b"next");
    let (parsed, consumed) = DatatypeMessage::parse_prefix(&input).unwrap();
    assert_eq!(consumed, expected.len());
    assert_eq!(parsed, message);
    assert_eq!(parsed.properties(), properties);
    assert_eq!(parsed.serialize(offsets).unwrap(), expected);
    let (decoded, bytes_read) = read::Datatype::parse_prefix(&input).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (message.to_datatype().unwrap(), expected.len())
    );
}

fn properties(leaf: &Leaf) -> DatatypeProperties {
    match leaf {
        Leaf::Integer => DatatypeProperties::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::BigEndian, true, 3, 25)
                .unwrap()
                .with_padding(true, true),
        ),
        Leaf::LittleInteger => DatatypeProperties::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, false, 3, 25)
                .unwrap()
                .with_padding(true, true),
        ),
        Leaf::Float(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::LeadingOne,
            [true; 3],
        ),
        Leaf::UnnormalizedFloat(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::Unnormalized,
            [false; 3],
        ),
        Leaf::ImpliedFloat(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::ImpliedLeadingOne,
            [false; 3],
        ),
        Leaf::LowPaddedFloat(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::LeadingOne,
            [true, false, false],
        ),
        Leaf::HighPaddedFloat(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::LeadingOne,
            [false, true, false],
        ),
        Leaf::InternallyPaddedFloat(order) => floating_properties(
            byte_order(*order),
            MantissaNormalization::LeadingOne,
            [false, false, true],
        ),
        Leaf::Time => {
            DatatypeProperties::Time(TimeType::new(4, DatatypeByteOrder::BigEndian, 24).unwrap())
        }
        Leaf::LittleTime => {
            DatatypeProperties::Time(TimeType::new(4, DatatypeByteOrder::LittleEndian, 24).unwrap())
        }
        Leaf::String { padding, charset } => DatatypeProperties::String {
            size: 7,
            padding: match padding {
                Padding::NullTerminate => StringPadding::NullTerminate,
                Padding::NullPad => StringPadding::NullPad,
                Padding::SpacePad => StringPadding::SpacePad,
            },
            charset: match charset {
                Charset::Ascii => CharacterSet::Ascii,
                Charset::Utf8 => CharacterSet::Utf8,
            },
        },
        Leaf::Bitfield => DatatypeProperties::BitField(
            BitFieldType::new(4, DatatypeByteOrder::BigEndian, 3, 17)
                .unwrap()
                .with_padding(true, true),
        ),
        Leaf::LittleBitfield => DatatypeProperties::BitField(
            BitFieldType::new(4, DatatypeByteOrder::LittleEndian, 3, 17)
                .unwrap()
                .with_padding(true, true),
        ),
        Leaf::Opaque(tag) => DatatypeProperties::Opaque {
            size: 3,
            tag: tag.bytes(),
        },
    }
}

fn floating_properties(
    order: DatatypeByteOrder,
    normalization: MantissaNormalization,
    padding: [bool; 3],
) -> DatatypeProperties {
    DatatypeProperties::FloatingPoint(
        FloatingPointType::builder()
            .size(8)
            .byte_order(order)
            .mantissa_normalization(normalization)
            .sign_location(63)
            .bit_offset(3)
            .bit_precision(61)
            .exponent_location(52)
            .exponent_size(11)
            .mantissa_location(3)
            .mantissa_size(49)
            .exponent_bias(1023)
            .low_padding(padding[0])
            .high_padding(padding[1])
            .internal_padding(padding[2])
            .build()
            .unwrap(),
    )
}

fn byte_order(order: Order) -> DatatypeByteOrder {
    match order {
        Order::Little => DatatypeByteOrder::LittleEndian,
        Order::Big => DatatypeByteOrder::BigEndian,
    }
}

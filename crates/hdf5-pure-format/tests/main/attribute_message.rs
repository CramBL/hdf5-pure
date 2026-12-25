use hdf5_pure_core::CompoundMember;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::{
    CharacterSet, DatatypeByteOrder, FloatingPointType, FormatError, LengthWidth, MaxExtent,
    OffsetWidth, RelativeAddress, StringPadding, VariableLengthType,
};
use hdf5_pure_format::__private::write::HeaderMessage;
use hdf5_pure_format::__private::{
    AttributeContext, AttributeMessage, DatatypeLocation, DecodePrefix as _, Encode as _,
    FormatWidths, MessageFlags, MessageRecordLayout, OwnedBody, SharedMessageRef, SharedResolver,
    read, write,
};
use hdf5_pure_format::{Datatype, MessageType};
use rstest::rstest;
use test_util::attribute::{self, Attribute, UnpaddedAttribute, UnpaddedVersion};
use test_util::datatype::containers::MemberOffset;
use test_util::datatype::leaf::Version;
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::object_header::{Message, MessageFlags as FixtureFlags, MessageType as FixtureType};
use test_util::shared_message::Reference;
use test_util::widths::Widths;
use test_util::{dataspace, datatype};

#[rstest]
#[case::ascii_v2("array", attribute_body, UnpaddedVersion::Two)]
#[case::ascii_v3("array", attribute_body_v3, UnpaddedVersion::Three)]
#[case::utf8_v3("échelle", attribute_body, UnpaddedVersion::Three)]
fn inline_attribute_matches_independent_bytes(
    #[case] name: &str,
    #[case] build: for<'a> fn(
        &'a AttributeMessage,
        FormatWidths,
    ) -> Result<write::AttributeBody<'a>, FormatError>,
    #[case] version: UnpaddedVersion,
    #[values((OffsetWidth::Two, LengthWidth::Four), (OffsetWidth::Four, LengthWidth::Eight), (OffsetWidth::Eight, LengthWidth::Two))]
    width_pair: (OffsetWidth, LengthWidth),
) {
    let (offsets, lengths) = width_pair;
    let widths = FormatWidths { offsets, lengths };
    let wire_widths = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let parent = datatype::fixed_string(1);
    let sequence = datatype::VariableLengthSequence::new(Version::One, wire_widths.offset, &parent);
    let data = vec![0; usize::try_from(sequence.descriptor_size()).unwrap() * 2];
    let message = AttributeMessage {
        name: name.into(),
        datatype: Datatype::VariableLength(VariableLengthType::sequence(one_byte_string())),
        dataspace: Dataspace::simple(vec![2], Some(vec![MaxExtent::fixed(0x1234).unwrap()]))
            .unwrap(),
        raw_data: data,
        datatype_location: DatatypeLocation::Inline,
    };
    let datatype = sequence.build();
    let dataspace = dataspace::VersionTwo::simple(wire_widths, &[2], Some(&[0x1234])).build();
    let expected =
        UnpaddedAttribute::inline(version, name, &datatype, &dataspace, &message.raw_data).build();

    let body = build(&message, widths).unwrap();
    assert_bounded_encoding(&body, &expected);
    assert_eq!(
        read::Attribute::decode_prefix(&expected, AttributeContext::without_resolver(widths))
            .unwrap()
            .into_value()
            .into_message(),
        message
    );
}

#[rstest]
#[case::zero(OffsetWidth::Two, 0)]
#[case::two_bytes(OffsetWidth::Two, 0xfffe)]
#[case::four_bytes(OffsetWidth::Four, 0xffff_fffe)]
#[case::eight_bytes(OffsetWidth::Eight, u64::MAX - 1)]
fn committed_attribute_matches_independent_bytes(
    #[case] offsets: OffsetWidth,
    #[case] address: u64,
) {
    let message = committed_attribute(address);
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let expected = UnpaddedAttribute::committed(
        UnpaddedVersion::Three,
        &message.name,
        address,
        Widths::new(usize::from(offsets.get()), 4),
        &dataspace::VersionTwo::scalar().build(),
        &message.raw_data,
    )
    .build();
    assert_bounded_encoding(
        &write::AttributeBody::v3(&message, widths).unwrap(),
        &expected,
    );
}

#[rstest]
#[case::without_flags(HeaderFlags::default())]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER)]
fn attribute_composes_as_an_inline_record(#[case] header_flags: HeaderFlags) {
    let address = 0x1234;
    let message = committed_attribute(address);
    let widths = FormatWidths {
        offsets: OffsetWidth::Two,
        lengths: LengthWidth::Eight,
    };
    let expected_body = UnpaddedAttribute::committed(
        UnpaddedVersion::Two,
        &message.name,
        address,
        Widths::new(2, 8),
        &dataspace::VersionTwo::scalar().build(),
        &message.raw_data,
    )
    .build();
    let creation_index = 0x3456;
    let expected = v2::message_record(
        &Message::new(FixtureType::ATTRIBUTE, &expected_body)
            .with_flags(FixtureFlags::CONSTANT)
            .with_creation_order(creation_index),
        header_flags,
    );
    let record = HeaderMessage::new(
        MessageRecordLayout::from_header_flags(header_flags.0),
        MessageFlags::CONSTANT,
        creation_index,
        write::AttributeBody::new(&message, widths).unwrap(),
    )
    .unwrap();
    let mut output = vec![0xa5; expected.len() + 1];
    assert_eq!(record.encoded_size(), expected.len());
    assert_eq!(record.write_into(&mut output).unwrap(), expected.len());
    assert_eq!(&output[..expected.len()], expected);
    assert_eq!(output[expected.len()], 0xa5);
}

#[rstest]
#[case::two_byte_overflow(OffsetWidth::Two, 0x1_0000, FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 })]
#[case::four_byte_overflow(OffsetWidth::Four, 0x1_0000_0000, FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 })]
#[case::two_byte_sentinel(OffsetWidth::Two, 0xffff, FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 })]
#[case::four_byte_sentinel(OffsetWidth::Four, 0xffff_ffff, FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 })]
#[case::eight_byte_sentinel(OffsetWidth::Eight, u64::MAX, FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 })]
fn attribute_writer_rejects_invalid_committed_addresses(
    #[case] offsets: OffsetWidth,
    #[case] address: u64,
    #[case] expected: FormatError,
) {
    let message = committed_attribute(address);
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Eight,
    };
    assert_eq!(
        write::AttributeBody::new(&message, widths).unwrap_err(),
        expected
    );
}

#[test]
fn attribute_dataspace_error_precedes_an_overlong_name() {
    let mut message = inline_attribute();
    message.name = "x".repeat(usize::from(u16::MAX));
    message.dataspace = Dataspace::simple(vec![0x1_0000], None).unwrap();
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Two,
    };
    assert_eq!(
        write::AttributeBody::new(&message, widths).unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2
        },
    );
}

#[test]
fn attribute_name_size_error_precedes_the_datatype_size_error() {
    let mut message = inline_attribute();
    let long_name = "x".repeat(usize::from(u16::MAX));
    message.datatype = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(1).unwrap() },
            vec![CompoundMember::new(
                DatatypeMemberName::new(&long_name).unwrap(),
                0,
                one_byte_string(),
            )],
        )
        .unwrap(),
    );
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let FormatError::AttributeFieldTooLong {
        name,
        field,
        size,
        limit,
    } = write::AttributeBody::new(&message, widths).unwrap_err()
    else {
        panic!("expected AttributeFieldTooLong")
    };
    assert_eq!(name, message.name);
    assert_eq!(field, "datatype");
    assert_eq!(
        size,
        DATATYPE_HEADER_SIZE
            + long_name.len()
            + size_of::<u8>()
            + MemberOffset::One.get()
            + datatype::fixed_string(1).len(),
    );
    assert_eq!(limit, usize::from(u16::MAX));

    message.name = long_name;
    assert_eq!(
        write::AttributeBody::new(&message, widths).unwrap_err(),
        FormatError::AttributeFieldTooLong {
            name: message.name.clone(),
            field: "name",
            size: message.name.len() + 1,
            limit: usize::from(u16::MAX),
        }
    );
}

#[test]
fn attribute_body_length_is_independent_of_the_compact_record_limit() {
    let count = usize::from(u16::MAX) + 1;
    let mut message = inline_attribute();
    let dimensions = [u64::try_from(count).unwrap()];
    message.dataspace = Dataspace::simple(dimensions.to_vec(), None).unwrap();
    message.raw_data = vec![7; count];
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let body = write::AttributeBody::new(&message, widths).unwrap();
    let dataspace = dataspace::VersionTwo::simple(Widths::EIGHT, &dimensions, None).build();
    let expected_len = UnpaddedAttribute::inline(
        UnpaddedVersion::Two,
        &message.name,
        &datatype::fixed_string(1),
        &dataspace,
        &message.raw_data,
    )
    .build()
    .len();
    assert_eq!(body.encoded_size(), expected_len);
    let Err(error) = HeaderMessage::new(
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        MessageFlags::NONE,
        0,
        body,
    ) else {
        panic!("expected the body to exceed the record size limit");
    };
    assert_eq!(
        error,
        FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::ATTRIBUTE.to_u16(),
            size: expected_len,
        },
    );
}

#[rstest]
fn version_1_attribute_pads_its_fields_with_zeros(
    #[values((OffsetWidth::Two, LengthWidth::Four), (OffsetWidth::Eight, LengthWidth::Two))]
    width_pair: (OffsetWidth, LengthWidth),
) {
    let (offsets, lengths) = width_pair;
    let widths = FormatWidths { offsets, lengths };
    let message = f64_attribute();
    let dataspace = dataspace::VersionTwo::simple(
        Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
        &[2],
        Some(&[5]),
    )
    .build();
    let expected = Attribute::new(
        &message.name,
        &datatype::f64_le(),
        &dataspace,
        &message.raw_data,
    )
    .build();
    assert_bounded_encoding(
        &write::AttributeBody::v1(&message, widths).unwrap(),
        &expected,
    );
}

#[rstest]
#[case::without_flags(HeaderFlags::default())]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER)]
fn attribute_record_reports_the_range_of_its_values(#[case] header_flags: HeaderFlags) {
    let message = f64_committed_attribute();
    let record = HeaderMessage::new(
        MessageRecordLayout::from_header_flags(header_flags.0),
        MessageFlags::NONE,
        7,
        write::AttributeBody::new(&message, WIDTHS).unwrap(),
    )
    .unwrap();
    let bytes = record.to_bytes().unwrap();
    assert_eq!(
        record.value_range(),
        bytes.len() - message.raw_data.len()..bytes.len()
    );
    assert_eq!(bytes[record.value_range()], message.raw_data);
}

#[rstest]
#[case::version_1(attribute_body_v1, f64_attribute())]
#[case::version_2(attribute_body, f64_attribute())]
#[case::version_3(attribute_body_v3, f64_attribute())]
#[case::committed_datatype(attribute_body, f64_committed_attribute())]
#[case::shared_dataspace(build_with_heap_dataspace, f64_attribute())]
#[case::both_shared(build_with_heap_dataspace, f64_committed_attribute())]
fn attribute_field_ranges_are_the_decoded_field_ranges(
    #[case] build: for<'a> fn(
        &'a AttributeMessage,
        FormatWidths,
    ) -> Result<write::AttributeBody<'a>, FormatError>,
    #[case] message: AttributeMessage,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let body = build(&message, widths).unwrap();
    let decoded = read::Attribute::decode_prefix(
        &body.to_bytes().unwrap(),
        AttributeContext::new(widths, &F64Targets),
    )
    .unwrap()
    .into_value();
    assert_eq!(&body.fields(), decoded.fields());
}

#[rstest]
#[case::version_1(attribute_body_v1, f64_attribute())]
#[case::version_2(attribute_body, f64_attribute())]
#[case::version_3(attribute_body_v3, f64_attribute())]
#[case::committed_datatype(attribute_body, f64_committed_attribute())]
#[case::shared_dataspace(build_with_heap_dataspace, f64_attribute())]
#[case::both_shared(build_with_heap_dataspace, f64_committed_attribute())]
fn encoded_attribute_decodes_to_itself_within_its_encoded_length(
    #[case] build: for<'a> fn(
        &'a AttributeMessage,
        FormatWidths,
    ) -> Result<write::AttributeBody<'a>, FormatError>,
    #[case] message: AttributeMessage,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let body = build(&message, widths).unwrap();
    let mut input = body.to_bytes().unwrap();
    input.extend_from_slice(&[0xa5; 3]);
    let (decoded, consumed) =
        read::Attribute::decode_prefix(&input, AttributeContext::new(widths, &F64Targets))
            .unwrap()
            .into_parts();
    assert_eq!(consumed, body.encoded_size());
    assert_eq!(decoded.into_message(), message);
}

#[rstest]
#[case::version_2(attribute_body, attribute::Flags::SHARED_DATASPACE, None)]
#[case::version_3(
    attribute_body_v3,
    attribute::Flags::SHARED_DATASPACE,
    Some(ASCII_NAME_CHARACTER_SET)
)]
fn shared_dataspace_attribute_sets_its_flag_and_holds_the_reference(
    #[case] build: for<'a> fn(
        &'a AttributeMessage,
        FormatWidths,
    ) -> Result<write::AttributeBody<'a>, FormatError>,
    #[case] flags: attribute::Flags,
    #[case] character_set: Option<u8>,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let message = f64_attribute();
    let body = build(&message, widths)
        .unwrap()
        .with_shared_dataspace(write::SharedReference::heap(HEAP_ID))
        .unwrap();
    let reference = Reference::Heap {
        version: 3,
        ref_type: 1,
        heap_id: HEAP_ID,
    }
    .build(Widths::EIGHT);
    let datatype = datatype::f64_le();
    let expected =
        Attribute::new(&message.name, &datatype, &reference, &message.raw_data).flags(flags);
    let expected = match character_set {
        Some(character_set) => expected.character_set(character_set),
        None => expected,
    };
    assert_bounded_encoding(&body, &expected.build());
}

#[rstest]
#[case::utf8_name(
    AttributeMessage { name: "échelle".into(), ..f64_attribute() },
    3
)]
#[case::committed_datatype(f64_committed_attribute(), 2)]
fn version_1_attribute_rejects_what_version_1_cannot_store(
    #[case] message: AttributeMessage,
    #[case] required: u8,
) {
    assert_eq!(
        write::AttributeBody::v1(&message, WIDTHS).unwrap_err(),
        FormatError::AttributeVersionTooOld {
            name: message.name.clone(),
            version: 1,
            required,
        }
    );
}

#[test]
fn a_version_1_body_rejects_a_shared_dataspace() {
    let message = f64_attribute();
    let Err(error) = write::AttributeBody::v1(&message, WIDTHS)
        .unwrap()
        .with_shared_dataspace(write::SharedReference::heap(HEAP_ID))
    else {
        panic!("expected version 1 to reject a shared dataspace");
    };
    assert_eq!(
        error,
        FormatError::AttributeVersionTooOld {
            name: message.name,
            version: 1,
            required: 2,
        }
    );
}

#[rstest]
#[case::short_v1(attribute_body_v1, 15)]
#[case::long_v2(attribute_body, 17)]
#[case::empty_v3(attribute_body_v3, 0)]
fn attribute_writer_rejects_values_other_than_one_element_per_dataspace_element(
    #[case] build: for<'a> fn(
        &'a AttributeMessage,
        FormatWidths,
    ) -> Result<write::AttributeBody<'a>, FormatError>,
    #[case] len: usize,
) {
    let message = AttributeMessage {
        raw_data: vec![0; len],
        ..f64_attribute()
    };
    assert_eq!(
        build(&message, WIDTHS).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 16,
            actual: len,
        }
    );
}

#[test]
fn attribute_writer_rejects_a_name_with_a_null_byte() {
    let message = AttributeMessage {
        name: "a\0b".into(),
        ..f64_attribute()
    };
    assert_eq!(
        write::AttributeBody::new(&message, WIDTHS).unwrap_err(),
        FormatError::InvalidAttributeName {
            name: message.name.clone()
        }
    );
}

fn attribute_body<'a>(
    message: &'a AttributeMessage,
    widths: FormatWidths,
) -> Result<write::AttributeBody<'a>, FormatError> {
    write::AttributeBody::new(message, widths)
}

fn attribute_body_v1<'a>(
    message: &'a AttributeMessage,
    widths: FormatWidths,
) -> Result<write::AttributeBody<'a>, FormatError> {
    write::AttributeBody::v1(message, widths)
}

fn attribute_body_v3<'a>(
    message: &'a AttributeMessage,
    widths: FormatWidths,
) -> Result<write::AttributeBody<'a>, FormatError> {
    write::AttributeBody::v3(message, widths)
}

fn build_with_heap_dataspace(
    message: &AttributeMessage,
    widths: FormatWidths,
) -> Result<write::AttributeBody<'_>, FormatError> {
    write::AttributeBody::v3(message, widths)?
        .with_shared_dataspace(write::SharedReference::heap(HEAP_ID))
}

struct F64Targets;

impl SharedResolver for F64Targets {
    fn resolve(
        &self,
        _reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        match target {
            MessageType::DATATYPE => Ok(OwnedBody::exact_object(datatype::f64_le())),
            MessageType::DATASPACE => Ok(OwnedBody::exact_object(
                dataspace::VersionTwo::simple(Widths::new(4, 2), &[2], Some(&[5])).build(),
            )),
            _ => Err(FormatError::UnresolvedSharedMessage(target.to_u16())),
        }
    }
}

fn f64_attribute() -> AttributeMessage {
    AttributeMessage {
        name: "temp".into(),
        datatype: Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
            DatatypeByteOrder::LittleEndian,
        )),
        dataspace: Dataspace::simple(vec![2], Some(vec![MaxExtent::fixed(5).unwrap()])).unwrap(),
        raw_data: [21.5f64, -3.25].map(f64::to_le_bytes).concat(),
        datatype_location: DatatypeLocation::Inline,
    }
}

fn f64_committed_attribute() -> AttributeMessage {
    AttributeMessage {
        datatype_location: DatatypeLocation::Committed(RelativeAddress::new(0x1234)),
        ..f64_attribute()
    }
}

fn assert_bounded_encoding(body: &write::AttributeBody<'_>, expected: &[u8]) {
    #[repr(C, align(8))]
    struct Aligned([u8; 128]);

    let len = expected.len();
    assert_eq!(body.encoded_size(), len);
    assert_eq!(body.to_bytes().unwrap(), expected);
    let mut storage = Aligned([0xa5; 128]);
    let output = &mut storage.0[..len + 3];
    for available in [0, len - 1] {
        assert_eq!(
            body.write_into(&mut output[1..1 + available]),
            Err(FormatError::UnexpectedEof {
                expected: len,
                available
            }),
        );
        assert_eq!(output, &[0xa5; 128][..len + 3]);
    }
    assert_eq!(body.write_into(&mut output[1..]).unwrap(), len);
    assert_eq!(output[0], 0xa5);
    assert_eq!(&output[1..1 + len], expected);
    assert_eq!(output[1 + len..], [0xa5; 2]);
}

fn inline_attribute() -> AttributeMessage {
    AttributeMessage {
        name: "a".into(),
        datatype: one_byte_string(),
        dataspace: Dataspace::scalar(),
        raw_data: vec![7],
        datatype_location: DatatypeLocation::Inline,
    }
}

fn committed_attribute(address: u64) -> AttributeMessage {
    AttributeMessage {
        datatype_location: DatatypeLocation::Committed(RelativeAddress::new(address)),
        ..inline_attribute()
    }
}

fn one_byte_string() -> Datatype {
    Datatype::String(hdf5_pure_core::StringType::new(
        const { core::num::NonZeroU32::new(1).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ))
}

const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

const HEAP_ID: [u8; 8] = [0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44];

// "The Attribute Message" in version 4.0 defines the version 3 Name Character Set Encoding values.
const ASCII_NAME_CHARACTER_SET: u8 = 0;

// "The Datatype Message" in version 4.0 defines the header before the class-specific properties.
const DATATYPE_HEADER_SIZE: usize = size_of::<[u8; 4]>() + size_of::<u32>();

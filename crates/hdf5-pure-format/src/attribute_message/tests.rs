use core::cell::Cell;

use hdf5_pure_core::{Dataspace, FixedPointType, StringPadding};
use rstest::rstest;
use test_util::attribute;
use test_util::dataspace;
use test_util::datatype;
use test_util::shared_message::{COMMITTED, HEAP};
use test_util::sohm;

use super::message::*;
use super::read;
use crate::address::RelativeAddress;
use crate::codec::{DecodePrefix as _, Encode as _};
use crate::datatype::byte_order::DatatypeByteOrder;
use crate::datatype::{CharacterSet, Datatype};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::OwnedBody;
use crate::shared_message::{
    self, DatatypeLocation, SharedLocation, SharedMessageRef, SharedResolver, Unresolvable,
};
use crate::width::LengthWidth;
use crate::width::{FormatWidths, OffsetWidth};

#[rstest]
#[case::version_one(AttributeVersion::One, attribute::Flags::NONE, false)]
#[case::inline_v2(AttributeVersion::Two, attribute::Flags::NONE, false)]
#[case::inline_v3(AttributeVersion::Three, attribute::Flags::NONE, false)]
#[case::datatype_v2(AttributeVersion::Two, attribute::Flags::SHARED_DATATYPE, true)]
#[case::datatype_v3(AttributeVersion::Three, attribute::Flags::SHARED_DATATYPE, true)]
#[case::dataspace_only(AttributeVersion::Two, attribute::Flags::SHARED_DATASPACE, false)]
#[case::both_fields(
    AttributeVersion::Three,
    attribute::Flags::SHARED_DATATYPE | attribute::Flags::SHARED_DATASPACE,
    true
)]
fn shared_datatype_reference_decodes_the_flagged_field(
    #[case] version: AttributeVersion,
    #[case] flags: attribute::Flags,
    #[case] shared: bool,
) {
    let reference = datatype::committed_reference(0x320);
    let dataspace = dataspace::scalar();
    let fixture = attribute::Attribute::new("type", &reference, &dataspace, &[]);
    let fixture = match version {
        AttributeVersion::One => fixture,
        AttributeVersion::Two => fixture.flags(flags),
        AttributeVersion::Three => fixture.flags(flags).character_set(ASCII_NAME_CHARACTER_SET),
    };
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&fixture.build(), WIDTHS).unwrap(),
        shared.then(|| committed_reference(0x320))
    );
}

#[rstest]
#[case::v2_prefix(VERSION_TWO, 7, 8)]
#[case::v3_prefix(VERSION_THREE, 8, 9)]
#[case::v2_name(VERSION_TWO, 9, 10)]
#[case::v3_name(VERSION_THREE, 10, 11)]
#[case::v2_datatype(VERSION_TWO, 12, 13)]
#[case::v3_datatype(VERSION_THREE, 13, 14)]
#[case::v2_dataspace(VERSION_TWO, 14, 15)]
#[case::v3_dataspace(VERSION_THREE, 15, 16)]
fn borrowed_and_owned_attribute_fields_report_the_same_truncation(
    #[case] version: u8,
    #[case] available: usize,
    #[case] expected: usize,
) {
    let fixture = attribute::Attribute::new("a", &[0xa5; 3], &[0xc3; 2], &[])
        .flags(attribute::Flags::SHARED_DATATYPE);
    let mut bytes = if version == VERSION_THREE {
        fixture.character_set(ASCII_NAME_CHARACTER_SET).build()
    } else {
        fixture.build()
    };
    bytes.truncate(available);
    let error = FormatError::UnexpectedEof {
        expected,
        available,
    };
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap_err(),
        error
    );
    assert_eq!(parse(&bytes).unwrap_err(), error);
}

#[rstest]
#[case::empty(Vec::new(), FormatError::UnexpectedEof { expected: 2, available: 0 })]
#[case::version_only(vec![VERSION_ONE], FormatError::UnexpectedEof { expected: 2, available: 1 })]
#[case::short_v1(vec![VERSION_ONE, 0], FormatError::UnexpectedEof { expected: 8, available: 2 })]
#[case::unknown_version(vec![5, 0], FormatError::InvalidAttributeVersion(5))]
#[case::unknown_flags(
    attribute::Attribute::new("a", &[], &[], &[]).flags(attribute::Flags(0x80)).build(),
    FormatError::InvalidAttributeFlags(0x80)
)]
fn borrowed_and_owned_attributes_report_the_same_prefix_error(
    #[case] bytes: Vec<u8>,
    #[case] error: FormatError,
) {
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap_err(),
        error
    );
    assert_eq!(parse(&bytes).unwrap_err(), error);
}

#[test]
fn shared_datatype_reference_ignores_v1_reserved_flags() {
    let mut bytes = attribute::Attribute::new("a", &[], &[], &[]).build();
    bytes[1] = u8::MAX;
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
        None
    );
}

#[test]
fn shared_datatype_reference_decodes_a_heap_reference() {
    let reference =
        shared_message::write::SharedReference::heap([0xa5; shared_message::FHEAP_ID_LEN])
            .to_bytes()
            .unwrap();
    let bytes = attribute::Attribute::new("a", &reference, &[], &[])
        .flags(attribute::Flags::SHARED_DATATYPE)
        .build();
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
        Some(SharedMessageRef {
            version: 3,
            ref_type: HEAP,
            location: SharedLocation::SohmHeap([0xa5; shared_message::FHEAP_ID_LEN]),
        })
    );
}

#[test]
fn shared_datatype_reference_decodes_fields_with_absent_and_large_values() {
    let mut bytes = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
    bytes.truncate(bytes.len() - 8);
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
        Some(committed_reference(0x320))
    );
    let resolver = StubResolver(crate::datatype::serialize_datatype(&i32_datatype()).unwrap());
    assert_eq!(
        decode(&bytes, &resolver).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: bytes.len() + 4,
            available: bytes.len()
        }
    );
    let prefix = bytes.len();
    bytes.resize(prefix + 4_000_000, 0xa5);
    assert_eq!(
        AttributeMessage::shared_datatype_reference(&bytes, WIDTHS).unwrap(),
        Some(committed_reference(0x320))
    );
}

#[rstest]
#[case::ascii_v2("scale", false, VERSION_TWO, ASCII_NAME_CHARACTER_SET)]
#[case::ascii_forced_v3("scale", true, VERSION_THREE, ASCII_NAME_CHARACTER_SET)]
#[case::utf8_auto_v3("échelle", false, VERSION_THREE, UTF8_NAME_CHARACTER_SET)]
#[case::utf8_forced_v3("échelle", true, VERSION_THREE, UTF8_NAME_CHARACTER_SET)]
fn serialized_name_declares_its_character_set(
    #[case] name: &str,
    #[case] version_three: bool,
    #[case] version: u8,
    #[case] character_set: u8,
) {
    let message = AttributeMessage {
        name: name.into(),
        datatype: i32_datatype(),
        dataspace: Dataspace::scalar(),
        raw_data: 7i32.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Inline,
    };
    let bytes = if version_three {
        super::write::AttributeBody::v3(&message, WIDTHS)
            .unwrap()
            .to_bytes()
            .unwrap()
    } else {
        super::write::AttributeBody::new(&message, WIDTHS)
            .unwrap()
            .to_bytes()
            .unwrap()
    };
    let datatype = crate::datatype::serialize_datatype(&i32_datatype()).unwrap();
    let dataspace = dataspace::scalar();
    let value = 7i32.to_le_bytes();
    let expected = attribute::Attribute::new(name, &datatype, &dataspace, &value);
    let expected = if version == VERSION_THREE {
        expected.character_set(character_set).build()
    } else {
        expected.flags(attribute::Flags::NONE).build()
    };
    assert_eq!(bytes, expected);
    assert_eq!(parse(&bytes).unwrap(), message);
}

#[rstest]
#[case::version_1(
    attribute::Attribute::new(
        "temp",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &98.6f64.to_le_bytes(),
    )
    .build(),
    "temp",
    98.6f64.to_le_bytes().to_vec()
)]
#[case::version_1_short_name(
    attribute::Attribute::new(
        "x",
        &datatype::f64_le(),
        &dataspace::scalar(),
        &42.0f64.to_le_bytes(),
    )
    .build(),
    "x",
    42.0f64.to_le_bytes().to_vec()
)]
#[case::version_2_fixed_string(
    attribute::Attribute::new("label", &datatype::fixed_string(5), &dataspace::scalar(), b"hello")
        .flags(attribute::Flags::NONE)
        .build(),
    "label",
    b"hello".to_vec()
)]
#[case::version_2_short_fields(
    attribute::Attribute::new("ab", &datatype::fixed_string(2), &dataspace::scalar(), b"hi")
        .flags(attribute::Flags::NONE)
        .build(),
    "ab",
    b"hi".to_vec()
)]
#[case::version_2_array(
    attribute::Attribute::new(
        "vals",
        &datatype::f64_le(),
        &dataspace::v1(1, dataspace::Flags::NONE, &[3], None),
        &[1.0f64, 2.0, 3.0].map(f64::to_le_bytes).concat(),
    )
    .flags(attribute::Flags::NONE)
    .build(),
    "vals",
    [1.0f64, 2.0, 3.0].map(f64::to_le_bytes).concat()
)]
#[case::version_3_utf8_name(
    attribute::Attribute::new("note", &datatype::fixed_string(3), &dataspace::scalar(), b"abc")
        .character_set(1)
        .build(),
    "note",
    b"abc".to_vec()
)]
fn a_message_parses_to_its_name_and_value(
    #[case] message: Vec<u8>,
    #[case] attr_name: &str,
    #[case] raw_data: Vec<u8>,
) {
    let attr = parse(&message).unwrap();
    assert_eq!(
        (attr.name.as_str(), attr.raw_data, attr.datatype_location),
        (attr_name, raw_data, DatatypeLocation::Inline)
    );
}

#[test]
fn a_one_byte_message_is_unexpected_eof() {
    let data = [1u8];
    let err = parse(&data).unwrap_err();
    assert_eq!(
        err,
        FormatError::UnexpectedEof {
            expected: 2,
            available: 1
        }
    );
}

#[test]
fn version_5_is_an_invalid_attribute_version() {
    let data = [5u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let err = parse(&data).unwrap_err();
    assert_eq!(err, FormatError::InvalidAttributeVersion(5));
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AttributeVersion {
    One,
    Two,
    Three,
}

/// Returns a version 2 attribute message with the flags byte `flags`, whose datatype field is
/// a 10-byte reference to the committed type at address `0x320`, laid out as libhdf5 1.14.6
/// wrote one.
fn attr_with_committed_reference(flags: u8) -> Vec<u8> {
    attribute::Attribute::new(
        "shared_attr",
        &datatype::committed_reference(0x320),
        &dataspace::v1(1, dataspace::Flags::NONE, &[1], None),
        &7.0f64.to_le_bytes(),
    )
    .flags(attribute::Flags(flags))
    .build()
}

/// A resolver that returns one fixed message body, standing in for the
/// object header a committed datatype lives in.
struct StubResolver(Vec<u8>);

impl SharedResolver for StubResolver {
    fn resolve(
        &self,
        _reference: &SharedMessageRef,
        _target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        Ok(OwnedBody::exact_object(self.0.clone()))
    }
}

#[test]
fn a_shared_datatype_field_is_resolved_not_decoded() {
    let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
    let attr = decode(&data, &StubResolver(datatype::f64_le())).unwrap();

    assert_eq!(attr.name, "shared_attr");
    assert!(matches!(
        attr.datatype,
        Datatype::FloatingPoint(numeric) if numeric.size().get() == 8
    ));
    assert_eq!(
        attr.datatype_location,
        DatatypeLocation::Committed(RelativeAddress::new(0x320)),
        "the attribute must record which committed object it named, not just that it named one"
    );
}

#[test]
fn an_unflagged_reference_reports_datatype_version_zero() {
    let data = attr_with_committed_reference(0);
    let err = parse(&data).unwrap_err();

    assert_eq!(err, FormatError::InvalidDatatypeMessageVersion(0));
}

#[test]
fn a_datatype_field_without_the_flag_is_recorded_as_inline() {
    let name = b"inline_attr\0";
    let dt_bytes = datatype::f64_le();
    let ds_bytes = dataspace::v1(1, dataspace::Flags::NONE, &[1], None);

    let mut data = vec![2u8, 0];
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(&1.5f64.to_le_bytes());

    let attr = parse(&data).unwrap();

    assert_eq!(attr.name, "inline_attr");
    assert!(matches!(
        attr.datatype,
        Datatype::FloatingPoint(numeric) if numeric.size().get() == 8
    ));
    assert_eq!(attr.datatype_location, DatatypeLocation::Inline);
}

#[test]
fn a_shared_datatype_field_is_rejected_without_a_resolver() {
    let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
    let err = parse(&data).unwrap_err();
    assert_eq!(
        err,
        FormatError::UnresolvedSharedMessage(MessageType::DATATYPE.to_u16())
    );
}

#[test]
fn an_undefined_attribute_flag_bit_is_rejected() {
    let data = attr_with_committed_reference(0x04);
    let err = parse(&data).unwrap_err();
    assert_eq!(err, FormatError::InvalidAttributeFlags(0x04));
}

#[test]
fn a_name_reads_out_of_a_message_whose_datatype_is_a_reference() {
    let data = attr_with_committed_reference(FLAG_SHARED_DATATYPE);
    assert_eq!(
        AttributeMessage::parse_name(&data).unwrap().into_value(),
        "shared_attr"
    );
    assert_eq!(AttributeMessage::name_bytes(&data).unwrap(), b"shared_attr");
    assert_eq!(
        parse(&data),
        Err(FormatError::UnresolvedSharedMessage(
            MessageType::DATATYPE.to_u16()
        ))
    );
}

#[rstest]
#[case::version_1(AttributeVersion::One)]
#[case::version_2(AttributeVersion::Two)]
#[case::version_3(AttributeVersion::Three)]
fn name_bytes_returns_raw_bytes_without_decoding_later_fields(#[case] version: AttributeVersion) {
    let mut message = match version {
        AttributeVersion::One => attribute::Attribute::new("xy", &[0xFF; 4], &[], &[]).build(),
        AttributeVersion::Two => attribute::Attribute::new("xy", &[0xFF; 4], &[], &[])
            .flags(attribute::Flags::NONE)
            .build(),
        AttributeVersion::Three => attribute::Attribute::new("xy", &[0xFF; 4], &[], &[])
            .character_set(UTF8_NAME_CHARACTER_SET)
            .build(),
    };
    let name_start = if version == AttributeVersion::Three {
        V3_PREFIX_SIZE
    } else {
        V1_V2_PREFIX_SIZE
    };
    message[name_start..name_start + 2].copy_from_slice(&[0xFF, b'z']);
    assert_eq!(
        AttributeMessage::name_bytes(&message).unwrap(),
        &[0xFF, b'z']
    );
    assert_eq!(
        AttributeMessage::parse_name(&message).unwrap().into_value(),
        "\u{FFFD}z"
    );
    assert_eq!(
        AttributeMessage::name_bytes(&message[..name_start + 2]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: name_start + 3,
            available: name_start + 2,
        }
    );
}

#[rstest]
#[case::shared_datatype(attr_with_committed_reference(FLAG_SHARED_DATATYPE), true)]
#[case::shared_dataspace(attr_with_committed_reference(FLAG_SHARED_DATASPACE), true)]
#[case::no_shared_field(attr_with_committed_reference(0), false)]
#[case::version_1_second_byte_unused(vec![1, 0xFF, 0, 0], false)]
#[case::truncated(vec![2], true)]
#[case::empty(Vec::new(), true)]
#[case::unknown_version(vec![9, 0], true)]
fn shares_a_field_reads_the_flags_byte(#[case] message: Vec<u8>, #[case] shares_a_field: bool) {
    assert_eq!(AttributeMessage::shares_a_field(&message), shares_a_field);
}

#[test]
fn a_null_dataspace_attribute_ignores_record_padding() {
    // Five trailing zero bytes provide the record's 8-byte alignment padding.
    let name = b"empty\0";
    let dt_bytes = datatype::f64_le();
    let ds_bytes = vec![2u8, 0, 0, 2];

    let name_size = u16::try_from(name.len()).unwrap();
    let dt_size = u16::try_from(dt_bytes.len()).unwrap();
    let ds_size = u16::try_from(ds_bytes.len()).unwrap();

    let mut data = Vec::new();
    data.push(3);
    data.push(0);
    data.extend_from_slice(&name_size.to_le_bytes());
    data.extend_from_slice(&dt_size.to_le_bytes());
    data.extend_from_slice(&ds_size.to_le_bytes());
    data.push(1);
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(&[0u8; 5]);

    let attr = parse(&data).unwrap();
    assert_eq!(attr.raw_data, Vec::<u8>::new());
}

#[test]
fn a_truncated_attribute_payload_is_rejected() {
    let name = b"truncated\0";
    let dt_bytes = datatype::f64_le();
    let ds_bytes = dataspace::scalar();

    let name_size = u16::try_from(name.len()).unwrap();
    let dt_size = u16::try_from(dt_bytes.len()).unwrap();
    let ds_size = u16::try_from(ds_bytes.len()).unwrap();

    let mut data = Vec::new();
    data.push(3);
    data.push(0);
    data.extend_from_slice(&name_size.to_le_bytes());
    data.extend_from_slice(&dt_size.to_le_bytes());
    data.extend_from_slice(&ds_size.to_le_bytes());
    data.push(1);
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(&[0u8; 4]);

    let err = parse(&data).unwrap_err();
    let FormatError::UnexpectedEof {
        expected,
        available,
    } = err
    else {
        panic!("expected UnexpectedEof, got {err:?}");
    };
    assert_eq!(available, data.len());
    assert_eq!(expected, data.len() + 4);
}

#[rstest]
#[case::inline(
    DatatypeLocation::Inline,
    crate::datatype::serialize_datatype(&i32_datatype()).unwrap(),
    attribute::Flags::NONE
)]
#[case::committed(
    DatatypeLocation::Committed(RelativeAddress::new(800)),
    datatype::committed_reference(800),
    attribute::Flags::SHARED_DATATYPE
)]
fn a_version_3_message_round_trips_with_an_inline_or_committed_datatype(
    #[case] datatype_location: DatatypeLocation,
    #[case] datatype_field: Vec<u8>,
    #[case] flags: attribute::Flags,
) {
    let attribute = AttributeMessage {
        name: "scale".into(),
        datatype: i32_datatype(),
        dataspace: Dataspace::scalar(),
        raw_data: 7i32.to_le_bytes().to_vec(),
        datatype_location,
    };
    let bytes = super::write::AttributeBody::v3(&attribute, WIDTHS)
        .unwrap()
        .to_bytes()
        .unwrap();

    assert_eq!(
        bytes,
        attribute::Attribute::new(
            "scale",
            &datatype_field,
            &dataspace::scalar(),
            &7i32.to_le_bytes(),
        )
        .flags(flags)
        .character_set(0)
        .build()
    );
    assert_eq!(
        AttributeMessage::parse_name(&bytes).map(AttributeInspection::into_value),
        Ok("scale".into())
    );
    assert_eq!(
        AttributeMessage::shares_a_field(&bytes),
        flags != attribute::Flags::NONE
    );
    let (decoded, consumed) =
        read::Attribute::decode_prefix(&bytes, AttributeContext::new(WIDTHS, &CommittedI32))
            .unwrap()
            .into_parts();
    assert_eq!(consumed, bytes.len());
    assert_eq!(decoded.fields().values(), bytes.len() - 4..bytes.len());
    assert_eq!(decoded.into_message(), attribute);
}

/// A resolver that returns the `i32` datatype for every reference, as if it were committed at
/// the address the reference holds.
struct CommittedI32;

impl SharedResolver for CommittedI32 {
    fn resolve(
        &self,
        _reference: &SharedMessageRef,
        _target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        crate::datatype::serialize_datatype(&i32_datatype()).map(OwnedBody::exact_object)
    }
}

#[rstest]
#[case::version_one(VERSION_ONE)]
#[case::version_two(VERSION_TWO)]
#[case::version_three(VERSION_THREE)]
fn datatype_metadata_reads_types_from_messages_with_truncated_values(#[case] version: u8) {
    let datatype = datatype::fixed_string(4);
    let dataspace = dataspace::scalar();
    let message = attribute::Attribute::new("label", &datatype, &dataspace, &[]);
    let message = match version {
        VERSION_TWO => message.flags(attribute::Flags::NONE),
        VERSION_THREE => message.character_set(0),
        _ => message,
    };
    let bytes = message.build();
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable)
            .unwrap()
            .into_value(),
        Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ))
    );
    assert_eq!(
        parse(&bytes).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: bytes.len() + 4,
            available: bytes.len(),
        }
    );
}

#[test]
fn datatype_metadata_reads_inline_types_with_a_shared_dataspace() {
    let reference =
        shared_message::write::SharedReference::heap([0xa5; shared_message::FHEAP_ID_LEN])
            .to_bytes()
            .unwrap();
    let bytes = attribute::Attribute::new("label", &datatype::fixed_string(4), &reference, &[])
        .flags(attribute::Flags(FLAG_SHARED_DATASPACE))
        .build();
    let datatype = AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable)
        .unwrap()
        .into_value();
    assert_eq!(
        datatype,
        Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ))
    );
    assert_eq!(
        parse(&bytes).unwrap_err(),
        FormatError::UnresolvedSharedMessage(MessageType::DATASPACE.to_u16())
    );
}

#[rstest]
#[case::accepted(false)]
#[case::rejected(true)]
fn datatype_inspection_resolves_shared_fields_once(#[case] reject: bool) {
    let bytes = attribute::Attribute::new(
        "label",
        &datatype::committed_reference(0x320),
        &datatype::committed_reference(0x640),
        b"abcd",
    )
    .flags(attribute::Flags(
        FLAG_SHARED_DATATYPE | FLAG_SHARED_DATASPACE,
    ))
    .build();
    let resolver = InspectionResolver {
        datatypes: Cell::new(0),
        dataspaces: Cell::new(0),
    };
    let inspected = Cell::new(0);
    let mut inspect = |datatype: &Datatype| {
        inspected.set(inspected.get() + 1);
        assert_eq!(datatype.fixed_size().unwrap().get(), 4);
        if reject {
            Err(FormatError::ResourceLimit {
                limit: 0,
                required: 1,
            })
        } else {
            Ok(())
        }
    };
    let result = read::Attribute::decode_prefix(
        &bytes,
        AttributeContext::new(WIDTHS, &resolver).screening_datatype(&mut inspect),
    )
    .map(|parsed| parsed.into_value().into_message());
    assert_eq!(inspected.get(), 1);
    assert_eq!(resolver.datatypes.get(), 1);
    assert_eq!(resolver.dataspaces.get(), usize::from(!reject));
    if reject {
        assert_eq!(
            result.unwrap_err(),
            FormatError::ResourceLimit {
                limit: 0,
                required: 1
            }
        );
    } else {
        let parsed = result.unwrap();
        assert_eq!(parsed.name, "label");
        assert_eq!(parsed.raw_data, b"abcd");
        assert_eq!(
            parsed.datatype_location,
            DatatypeLocation::Committed(RelativeAddress::new(0x320))
        );
        assert_eq!(parsed.dataspace, Dataspace::scalar());
    }
}

struct InspectionResolver {
    datatypes: Cell<usize>,
    dataspaces: Cell<usize>,
}

impl SharedResolver for InspectionResolver {
    fn resolve(
        &self,
        _reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        match target {
            MessageType::DATATYPE => {
                self.datatypes.set(self.datatypes.get() + 1);
                Ok(OwnedBody::exact_object(datatype::fixed_string(4)))
            }
            MessageType::DATASPACE => {
                self.dataspaces.set(self.dataspaces.get() + 1);
                Ok(OwnedBody::exact_object(dataspace::scalar()))
            }
            _ => Err(FormatError::UnresolvedSharedMessage(target.to_u16())),
        }
    }
}

#[test]
fn datatype_metadata_resolves_shared_types_from_prefix_fields() {
    let bytes = attribute::Attribute::new("label", &datatype::committed_reference(0x320), &[], &[])
        .flags(attribute::Flags(FLAG_SHARED_DATATYPE))
        .build();
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(
            &bytes,
            WIDTHS,
            &StubResolver(datatype::fixed_string(4))
        )
        .unwrap()
        .into_value(),
        Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ))
    );
}

#[rstest]
#[case::version(vec![5, 0], FormatError::InvalidAttributeVersion(5))]
#[case::short(vec![VERSION_ONE], FormatError::UnexpectedEof { expected: 2, available: 1 })]
#[case::prefix(vec![VERSION_THREE, 0], FormatError::UnexpectedEof { expected: V3_PREFIX_SIZE, available: 2 })]
fn datatype_metadata_rejects_malformed_prefixes(
    #[case] bytes: Vec<u8>,
    #[case] expected: FormatError,
) {
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(&bytes, WIDTHS, &Unresolvable).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::version_one(
    attribute::Attribute::new("plain", &datatype::fixed_string(4), &dataspace::scalar(), b"abcd")
        .build()
)]
#[case::inline_v2(
    attribute::Attribute::new("plain", &datatype::fixed_string(4), &dataspace::scalar(), b"abcd")
        .flags(attribute::Flags::NONE)
        .build()
)]
#[case::committed_datatype_only(
    attribute::Attribute::new("committed", &datatype::committed_reference(0x320), &dataspace::scalar(), b"abcd")
        .flags(attribute::Flags::SHARED_DATATYPE)
        .build()
)]
fn inline_shared_heap_fields_leaves_unshared_and_committed_attributes_unchanged(
    #[case] bytes: Vec<u8>,
) {
    assert_eq!(
        AttributeMessage::inline_shared_heap_fields(&bytes, WIDTHS, &Unresolvable).unwrap(),
        InlineAttributeFields::Unchanged
    );
}

#[rstest]
#[case::heap_datatype_v2(false, true, false)]
#[case::heap_dataspace_v2(false, false, true)]
#[case::both_heap_fields_v2(false, true, true)]
#[case::both_heap_fields_v3_utf8(true, true, true)]
#[case::committed_datatype_and_heap_dataspace(true, false, true)]
fn inline_shared_heap_fields_rewrites_heap_fields_and_preserves_other_fields(
    #[case] version_three: bool,
    #[case] heap_datatype: bool,
    #[case] heap_dataspace: bool,
) {
    let committed_addr = 0x320_u64;
    let keep_committed = !heap_datatype && version_three;
    let datatype_field = if heap_datatype {
        sohm::heap_reference([1; sohm::HEAP_ID_LEN])
    } else if keep_committed {
        datatype::committed_reference(committed_addr)
    } else {
        datatype::fixed_string(4)
    };
    let dataspace_field = if heap_dataspace {
        sohm::heap_reference([2; sohm::HEAP_ID_LEN])
    } else {
        dataspace::scalar()
    };
    let mut flags = attribute::Flags::NONE;
    if heap_datatype || keep_committed {
        flags = flags | attribute::Flags::SHARED_DATATYPE;
    }
    if heap_dataspace {
        flags = flags | attribute::Flags::SHARED_DATASPACE;
    }
    let name = if version_three { "café" } else { "label" };
    let fixture =
        attribute::Attribute::new(name, &datatype_field, &dataspace_field, b"abcd").flags(flags);
    let input = if version_three {
        fixture.character_set(UTF8_NAME_CHARACTER_SET).build()
    } else {
        fixture.build()
    };

    let resolver = InspectionResolver {
        datatypes: Cell::new(0),
        dataspaces: Cell::new(0),
    };
    let InlineAttributeFields::Rewritten(rewritten) =
        AttributeMessage::inline_shared_heap_fields(&input, WIDTHS, &resolver).unwrap()
    else {
        panic!("expected shared-heap fields to be rewritten");
    };
    assert_eq!(resolver.datatypes.get(), usize::from(heap_datatype));
    assert_eq!(resolver.dataspaces.get(), usize::from(heap_dataspace));
    assert_eq!(
        rewritten[0],
        if version_three {
            VERSION_THREE
        } else {
            VERSION_TWO
        }
    );
    let expected_flags = if keep_committed {
        FLAG_SHARED_DATATYPE
    } else {
        0
    };
    assert_eq!(rewritten[1], expected_flags);
    if version_three {
        assert_eq!(rewritten[8], UTF8_NAME_CHARACTER_SET);
    }

    let decoded = if keep_committed {
        decode(&rewritten, &StubResolver(datatype::fixed_string(4))).unwrap()
    } else {
        parse(&rewritten).unwrap()
    };
    assert_eq!(decoded.name, name);
    assert_eq!(decoded.dataspace, Dataspace::scalar());
    assert_eq!(decoded.raw_data, b"abcd");
    assert_eq!(
        decoded.datatype_location,
        if keep_committed {
            DatatypeLocation::Committed(RelativeAddress::new(committed_addr))
        } else {
            DatatypeLocation::Inline
        }
    );
}

#[test]
fn inline_shared_heap_fields_reports_committed_dataspace_as_unsupported() {
    let bytes = attribute::Attribute::new(
        "label",
        &datatype::fixed_string(4),
        &datatype::committed_reference(0x320),
        b"abcd",
    )
    .flags(attribute::Flags::SHARED_DATASPACE)
    .build();
    assert_eq!(
        AttributeMessage::inline_shared_heap_fields(&bytes, WIDTHS, &Unresolvable).unwrap(),
        InlineAttributeFields::UnsupportedCommittedDataspace
    );
}

#[test]
fn inline_shared_heap_fields_rejects_oversized_resolved_field() {
    let bytes = attribute::Attribute::new(
        "label",
        &sohm::heap_reference([1; sohm::HEAP_ID_LEN]),
        &dataspace::scalar(),
        b"abcd",
    )
    .flags(attribute::Flags::SHARED_DATATYPE)
    .build();
    let oversized = vec![0_u8; usize::from(u16::MAX) + 1];
    assert_eq!(
        AttributeMessage::inline_shared_heap_fields(&bytes, WIDTHS, &StubResolver(oversized))
            .unwrap_err(),
        FormatError::AttributeFieldTooLong {
            name: "label".into(),
            field: "datatype",
            size: usize::from(u16::MAX) + 1,
            limit: usize::from(u16::MAX),
        }
    );
}

fn parse(bytes: &[u8]) -> Result<AttributeMessage, FormatError> {
    read::Attribute::decode_prefix(bytes, AttributeContext::without_resolver(WIDTHS))
        .map(|parsed| parsed.into_value().into_message())
}

fn decode(bytes: &[u8], resolver: &dyn SharedResolver) -> Result<AttributeMessage, FormatError> {
    read::Attribute::decode_prefix(bytes, AttributeContext::new(WIDTHS, resolver))
        .map(|parsed| parsed.into_value().into_message())
}

fn committed_reference(address: u64) -> SharedMessageRef {
    SharedMessageRef {
        version: 2,
        ref_type: COMMITTED,
        location: SharedLocation::ObjectHeader(RelativeAddress::new(address)),
    }
}

fn i32_datatype() -> Datatype {
    Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    )
}

const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

// "The Attribute Message" in format specification, version 4.0, defines the
// version 3 Name Character Set Encoding values.
const ASCII_NAME_CHARACTER_SET: u8 = 0;
const UTF8_NAME_CHARACTER_SET: u8 = 1;

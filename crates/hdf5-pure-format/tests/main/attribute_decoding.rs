use core::cell::{Cell, RefCell};
use core::ops::Range;

use hdf5_pure_core::{Dataspace, FormatError, LengthWidth, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    AttributeContext, AttributeMessage, BorrowedBody, DatatypeLocation, DecodeFrame as _,
    DecodePrefix as _, FormatWidths, OwnedBody, Parsed, SharedLocation, SharedMessageRef,
    SharedResolver, read,
};
use hdf5_pure_format::{Datatype, MessageType};
use rstest::rstest;
use test_util::attribute::{Attribute, Flags};
use test_util::datatype::VariableLengthSequence;
use test_util::datatype::leaf::Version as DatatypeVersion;
use test_util::object_header::{Message, MessageType as FixtureType, v1, v2};
use test_util::shared_message::{COMMITTED, HEAP, Reference};
use test_util::sohm::HEAP_ID_LEN;
use test_util::widths::Widths;
use test_util::{dataspace, datatype};

#[rstest]
#[case::v1_values(AttributeVersion::One, Values::Scalar, [8..12, 16..36, 40..44, 48..56])]
#[case::v1_empty(AttributeVersion::One, Values::Empty, [8..12, 16..36, 40..44, 48..48])]
#[case::v2_values(AttributeVersion::Two, Values::Scalar, [8..12, 12..32, 32..36, 36..44])]
#[case::v2_empty(AttributeVersion::Two, Values::Empty, [8..12, 12..32, 32..36, 36..36])]
#[case::v3_values(AttributeVersion::Three, Values::Scalar, [9..13, 13..33, 33..37, 37..45])]
#[case::v3_empty(AttributeVersion::Three, Values::Empty, [9..13, 13..33, 33..37, 37..37])]
fn consumption_ends_at_the_values_and_reports_field_ranges_separately(
    #[case] version: AttributeVersion,
    #[case] values: Values,
    #[case] expected: [Range<usize>; 4],
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let mut input = version.build(values);
    input.extend_from_slice(&TRAILING);
    let (decoded, consumed) = acquisition
        .decode(&input, WIDTHS, &Bodies::none())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, input.len() - TRAILING.len());
    let (message, fields) = decoded.into_parts();
    assert_eq!(consumed, fields.values().end);
    assert_eq!(
        [
            fields.name(),
            fields.datatype(),
            fields.dataspace(),
            fields.values()
        ],
        expected
    );
    assert_eq!(message.name, "abc");
    assert_eq!(message.raw_data, values.bytes());
}

#[rstest]
#[case::name_padding(12)]
#[case::datatype_padding(36)]
#[case::dataspace_padding(44)]
fn version_one_rejects_nonzero_field_padding(
    #[case] offset: usize,
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let mut input = AttributeVersion::One.build(Values::Empty);
    input[offset] = 0x5a;
    assert_eq!(
        acquisition
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::InvalidAttributePadding { offset, byte: 0x5a }
    );
}

#[rstest]
fn version_one_acquires_the_dataspace_padding_without_values(
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let input = AttributeVersion::One.build(Values::Empty);
    let available = input.len() - 1;
    assert_eq!(
        acquisition
            .decode(&input[..available], WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: input.len(),
            available,
        }
    );
}

#[rstest]
#[case::padded_in_version_2(AttributeVersion::One, ObjectHeaderEncoding::Two)]
#[case::unpadded_in_version_1(AttributeVersion::Two, ObjectHeaderEncoding::One)]
fn the_attribute_version_selects_the_field_padding(
    #[case] version: AttributeVersion,
    #[case] header: ObjectHeaderEncoding,
) {
    let attribute = version.build(Values::Scalar);
    let image = match header {
        ObjectHeaderEncoding::One => {
            let mut record_body = attribute.clone();
            record_body.resize(attribute.len().next_multiple_of(v1::MESSAGE_ALIGNMENT), 0);
            v1::Header::new()
                .message(Message::new(FixtureType::ATTRIBUTE, &record_body))
                .build()
        }
        ObjectHeaderEncoding::Two => v2::Header::new()
            .message(Message::new(FixtureType::ATTRIBUTE, &attribute))
            .build(),
    };
    let parsed = crate::object_header_support::decode_single_chunk(&image);
    let [record] = parsed.messages.as_slice() else {
        panic!("expected one message, got {:?}", parsed.messages);
    };
    let (decoded, consumed) = Acquisition::Complete
        .decode(&record.data, WIDTHS, &Bodies::none())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, attribute.len());
    assert_eq!(
        decoded.fields().values(),
        attribute.len() - SCALAR_VALUE.len()..attribute.len()
    );
    assert_eq!(decoded.into_message().raw_data, SCALAR_VALUE);
}

#[rstest]
#[case::null_v2(
    dataspace::VersionTwo::null().build(),
    Dataspace::null(),
    Vec::new(),
    40..48
)]
#[case::scalar_v2(
    dataspace::scalar(),
    Dataspace::scalar(),
    SCALAR_VALUE.to_vec(),
    40..48
)]
#[case::simple_1d_v2(
    dataspace::VersionTwo::simple(Widths::EIGHT, &[2], None).build(),
    Dataspace::simple(vec![2], None).unwrap(),
    [1.5f64, 2.5].map(f64::to_le_bytes).concat(),
    40..56
)]
fn version_one_accepts_eight_byte_aligned_zero_padding_inside_inline_dataspace(
    #[case] mut dataspace_bytes: Vec<u8>,
    #[case] expected_dataspace: Dataspace,
    #[case] values: Vec<u8>,
    #[case] expected_range: Range<usize>,
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let aligned_len = dataspace_bytes.len().next_multiple_of(8);
    assert!(aligned_len > dataspace_bytes.len());
    dataspace_bytes.resize(aligned_len, 0);
    let input = Attribute::new("abc", &datatype::f64_le(), &dataspace_bytes, &values).build();
    let (decoded, consumed) = acquisition
        .decode(&input, WIDTHS, &Bodies::none())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, input.len());
    assert_eq!(decoded.fields().dataspace(), expected_range);
    let message = decoded.into_message();
    assert_eq!(message.name, "abc");
    assert_eq!(message.dataspace, expected_dataspace);
    assert_eq!(message.raw_data, values);
}

#[rstest]
fn version_one_rejects_nonzero_padding_inside_inline_dataspace(
    #[values(4, 5, 6, 7)] pad_index: usize,
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let mut dataspace_bytes = dataspace::VersionTwo::null().build();
    dataspace_bytes.resize(8, 0);
    dataspace_bytes[pad_index] = 0x5a;
    let input = Attribute::new("abc", &datatype::f64_le(), &dataspace_bytes, &[]).build();
    assert_eq!(
        acquisition
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::InvalidAttributePadding {
            offset: 40 + pad_index,
            byte: 0x5a,
        }
    );
}

#[rstest]
#[case::v1_unaligned_null(AttributeVersion::One, dataspace::VersionTwo::null().build(), 5, &[][..])]
#[case::v1_overpadded_null(AttributeVersion::One, dataspace::VersionTwo::null().build(), 16, &[][..])]
#[case::v1_padded_v1_scalar(AttributeVersion::One, dataspace::v1(0, dataspace::Flags::NONE, &[], None), 16, &SCALAR_VALUE[..])]
#[case::v2_aligned_null(AttributeVersion::Two, dataspace::VersionTwo::null().build(), 8, &[][..])]
#[case::v3_aligned_null(AttributeVersion::Three, dataspace::VersionTwo::null().build(), 8, &[][..])]
fn rejects_non_alignment_or_unpadded_version_trailing_bytes_in_inline_dataspace(
    #[case] version: AttributeVersion,
    #[case] mut dataspace_bytes: Vec<u8>,
    #[case] padded_len: usize,
    #[case] values: &[u8],
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let consumed = dataspace_bytes.len();
    dataspace_bytes.resize(padded_len, 0);
    let datatype = datatype::f64_le();
    let builder = Attribute::new("abc", &datatype, &dataspace_bytes, values);
    let input = match version {
        AttributeVersion::One => builder.build(),
        AttributeVersion::Two => builder.flags(Flags::NONE).build(),
        AttributeVersion::Three => builder.character_set(ASCII_NAME).build(),
    };
    assert_eq!(
        acquisition
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed,
            frame_len: padded_len,
        }
    );
}

#[rstest]
#[case::inline_datatype(DeclaredField::InlineDatatype)]
#[case::inline_dataspace(DeclaredField::InlineDataspace)]
#[case::shared_datatype(DeclaredField::SharedDatatype)]
#[case::shared_dataspace(DeclaredField::SharedDataspace)]
fn rejects_bytes_after_a_child_in_its_declared_field(
    #[case] field: DeclaredField,
    #[values(0, 0xff)] suffix: u8,
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let mut child = field.child();
    let consumed = child.len();
    child.push(suffix);
    let resolver = Bodies::scalar_f64();
    let input = field.build(&child);
    assert_eq!(
        acquisition.decode(&input, WIDTHS, &resolver).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed,
            frame_len: child.len(),
        }
    );
    assert_eq!(resolver.received.take(), []);
}

#[rstest]
#[case::committed_two_four(
    Reference::ObjectHeader { version: 2, ref_type: COMMITTED, address: 0x1234 },
    Widths::new(2, 4),
    DatatypeLocation::Committed(RelativeAddress::new(0x1234))
)]
#[case::committed_four_eight(
    Reference::ObjectHeader { version: 3, ref_type: COMMITTED, address: 0x1234_5678 },
    Widths::new(4, 8),
    DatatypeLocation::Committed(RelativeAddress::new(0x1234_5678))
)]
#[case::symbol_table_entry_eight_two(
    Reference::SymbolTableEntry { type_byte: 0, local_heap_address: 0x99, address: 0x4321 },
    Widths::new(8, 2),
    DatatypeLocation::Committed(RelativeAddress::new(0x4321))
)]
#[case::heap_two_two(
    Reference::Heap { version: 3, ref_type: HEAP, heap_id: [0x5a; HEAP_ID_LEN] },
    Widths::new(2, 2),
    DatatypeLocation::Inline
)]
fn a_shared_datatype_reference_fills_its_field_at_the_file_widths(
    #[case] reference: Reference,
    #[case] wire_widths: Widths,
    #[case] location: DatatypeLocation,
) {
    let reference = reference.build(wire_widths);
    let input = Attribute::new("abc", &reference, &dataspace::scalar(), &SCALAR_VALUE)
        .flags(Flags::SHARED_DATATYPE)
        .build();
    let widths = FormatWidths::from_sizes(
        u8::try_from(wire_widths.offset).unwrap(),
        u8::try_from(wire_widths.length).unwrap(),
    )
    .unwrap();
    let resolver = Bodies::scalar_f64();
    let (decoded, consumed) = Acquisition::Complete
        .decode(&input, widths, &resolver)
        .unwrap()
        .into_parts();
    assert_eq!(consumed, input.len());
    assert_eq!(decoded.fields().datatype(), 12..12 + reference.len());
    let message = decoded.into_message();
    assert_eq!(message.datatype_location, location);
    assert_eq!(message.raw_data, SCALAR_VALUE);
    assert_eq!(
        resolver.received.take(),
        [(
            SharedMessageRef::decode_frame(&reference, widths).unwrap(),
            MessageType::DATATYPE
        )]
    );
}

#[rstest]
fn the_resolver_receives_each_shared_field_decoded_once(
    #[values(Acquisition::Complete, Acquisition::ScreeningDatatype)] acquisition: Acquisition,
) {
    let datatype = Reference::ObjectHeader {
        version: 2,
        ref_type: COMMITTED,
        address: 0x320,
    };
    let dataspace = Reference::Heap {
        version: 3,
        ref_type: HEAP,
        heap_id: [0x5a; HEAP_ID_LEN],
    };
    let input = Attribute::new(
        "abc",
        &datatype.build(Widths::EIGHT),
        &dataspace.build(Widths::EIGHT),
        &SCALAR_VALUE,
    )
    .flags(Flags::SHARED_DATATYPE | Flags::SHARED_DATASPACE)
    .build();
    let resolver = Bodies::scalar_f64();
    let message = acquisition
        .decode(&input, WIDTHS, &resolver)
        .unwrap()
        .into_value()
        .into_message();
    assert_eq!(
        message.datatype_location,
        DatatypeLocation::Committed(RelativeAddress::new(0x320))
    );
    assert_eq!(
        resolver.received.take(),
        [
            (
                SharedMessageRef {
                    version: 2,
                    ref_type: COMMITTED,
                    location: SharedLocation::ObjectHeader(RelativeAddress::new(0x320)),
                },
                MessageType::DATATYPE
            ),
            (
                SharedMessageRef {
                    version: 3,
                    ref_type: HEAP,
                    location: SharedLocation::SohmHeap([0x5a; HEAP_ID_LEN]),
                },
                MessageType::DATASPACE
            ),
        ]
    );
}

#[rstest]
#[case::two(2)]
#[case::four(4)]
#[case::eight(8)]
fn values_extend_by_the_stored_element_size_and_the_element_count(#[case] offset_width: usize) {
    let parent = datatype::fixed_string(1);
    let sequence = VariableLengthSequence::new(DatatypeVersion::One, offset_width, &parent);
    let element_size = usize::try_from(sequence.descriptor_size()).unwrap();
    let datatype = sequence.build();
    let dataspace = dataspace::VersionTwo::simple(Widths::EIGHT, &[3], None).build();
    let values = vec![0; 3 * element_size];
    let mut input = Attribute::new("abc", &datatype, &dataspace, &values)
        .flags(Flags::NONE)
        .build();
    let end = input.len();
    input.extend_from_slice(&TRAILING);
    let widths = FormatWidths {
        offsets: OffsetWidth::try_from(u8::try_from(offset_width).unwrap()).unwrap(),
        lengths: LengthWidth::Eight,
    };
    let (decoded, consumed) = Acquisition::Complete
        .decode(&input, widths, &Bodies::none())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, end);
    assert_eq!(decoded.fields().values(), end - values.len()..end);
    assert_eq!(
        Acquisition::Complete
            .decode(&input[..end - 1], widths, &Bodies::none())
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: end,
            available: end - 1,
        }
    );
}

#[rstest]
#[case::undecodable_datatype(Flags::NONE)]
#[case::undefined_flags(Flags(0x80))]
fn acquisition_precedes_field_interpretation(#[case] flags: Flags) {
    let mut input = Attribute::new("abc", &[0xff; 4], &[2, 0, 0, 0, 0], &[])
        .flags(flags)
        .build();
    let end = input.len();
    input.truncate(end - 1);
    assert_eq!(
        Acquisition::Complete
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: end,
            available: end - 1,
        }
    );
}

#[test]
fn acquisition_precedes_the_version_one_padding_check() {
    let mut input = Attribute::new("abc", &[0xff; 4], &[2, 0, 0, 0, 0], &[]).build();
    input[12] = 0x5a;
    let end = input.len();
    input.truncate(end - 1);
    assert_eq!(
        Acquisition::Complete
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: end,
            available: end - 1,
        }
    );
}

#[test]
fn version_one_padding_precedes_datatype_interpretation() {
    let mut input = Attribute::new("abc", &[0xff; 4], &dataspace::scalar(), &[]).build();
    input[12] = 0x5a;
    assert_eq!(
        Acquisition::Complete
            .decode(&input, WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::InvalidAttributePadding {
            offset: 12,
            byte: 0x5a,
        }
    );
}

#[rstest]
#[case::semantic_error(
    dataspace::VersionTwo::simple(Widths::EIGHT, &[2], Some(&[1])).build(),
    FormatError::DataspaceMaximumTooSmall { dimension: 0, current: 2, maximum: 1 }
)]
#[case::complete(
    dataspace::scalar(),
    FormatError::TrailingMetadataBytes { consumed: 44, frame_len: 45 }
)]
fn semantic_conversion_completes_before_the_extent_is_checked(
    #[case] dataspace: Vec<u8>,
    #[case] expected: FormatError,
) {
    let mut input = Attribute::new("abc", &datatype::f64_le(), &dataspace, &SCALAR_VALUE)
        .flags(Flags::NONE)
        .build();
    input.push(0);
    assert_eq!(
        BorrowedBody::exact_object(&input)
            .decode::<read::Attribute>(AttributeContext::new(WIDTHS, &Bodies::none()))
            .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::accepted(Ok(()), FormatError::UnexpectedEof { expected: 44, available: 43 })]
#[case::rejected(
    Err(FormatError::ResourceLimit { limit: 0, required: 1 }),
    FormatError::ResourceLimit { limit: 0, required: 1 }
)]
fn datatype_screening_precedes_dataspace_acquisition(
    #[case] verdict: Result<(), FormatError>,
    #[case] expected: FormatError,
) {
    let input = AttributeVersion::One.build(Values::Empty);
    let screened = Cell::new(0);
    let mut screen = |datatype: &Datatype| {
        screened.set(screened.get() + 1);
        assert_eq!(datatype.fixed_size().unwrap().get(), 8);
        verdict.clone()
    };
    let resolver = Bodies::none();
    let context = AttributeContext::new(WIDTHS, &resolver).screening_datatype(&mut screen);
    assert_eq!(
        read::Attribute::decode_prefix(&input[..43], context).unwrap_err(),
        expected
    );
    assert_eq!(screened.get(), 1);
}

#[rstest]
#[case::v1(AttributeVersion::One, 12)]
#[case::v2(AttributeVersion::Two, 12)]
#[case::v3(AttributeVersion::Three, 13)]
fn name_inspection_stops_after_the_name(#[case] version: AttributeVersion, #[case] end: usize) {
    let input = version.build(Values::Scalar);
    let inspection = AttributeMessage::parse_name(&input[..end]).unwrap();
    assert_eq!(inspection.inspected_len(), end);
    assert_eq!(inspection.into_value(), "abc");
    assert_eq!(
        AttributeMessage::parse_name(&input[..end - 1]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: end,
            available: end - 1,
        }
    );
}

#[rstest]
#[case::v1(AttributeVersion::One, 36)]
#[case::v2(AttributeVersion::Two, 32)]
#[case::v3(AttributeVersion::Three, 33)]
fn datatype_inspection_stops_after_the_datatype_field(
    #[case] version: AttributeVersion,
    #[case] end: usize,
) {
    let input = version.build(Values::Scalar);
    let inspection =
        AttributeMessage::parse_datatype_resolving(&input[..end], WIDTHS, &Bodies::none()).unwrap();
    assert_eq!(inspection.inspected_len(), end);
    assert_eq!(inspection.into_value().fixed_size().unwrap().get(), 8);
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(&input[..end - 1], WIDTHS, &Bodies::none())
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: end,
            available: end - 1,
        }
    );
}

#[test]
fn datatype_inspection_rejects_nonzero_name_padding() {
    let mut input = AttributeVersion::One.build(Values::Scalar);
    input[15] = 0x5a;
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(&input, WIDTHS, &Bodies::none()).unwrap_err(),
        FormatError::InvalidAttributePadding {
            offset: 15,
            byte: 0x5a,
        }
    );
}

#[test]
fn datatype_inspection_rejects_bytes_after_a_shared_reference() {
    let mut reference = Reference::ObjectHeader {
        version: 2,
        ref_type: COMMITTED,
        address: 0x320,
    }
    .build(Widths::EIGHT);
    reference.push(0);
    let input = Shared::Datatype.build(&reference);
    let resolver = Bodies::scalar_f64();
    assert_eq!(
        AttributeMessage::parse_datatype_resolving(&input, WIDTHS, &resolver).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: 10,
            frame_len: 11,
        }
    );
    assert_eq!(resolver.received.take(), []);
}

#[derive(Clone, Copy, Debug)]
enum Acquisition {
    Complete,
    ScreeningDatatype,
}

impl Acquisition {
    fn decode(
        self,
        input: &[u8],
        widths: FormatWidths,
        resolver: &dyn SharedResolver,
    ) -> Result<Parsed<read::Attribute>, FormatError> {
        let context = AttributeContext::new(widths, resolver);
        match self {
            Self::Complete => read::Attribute::decode_prefix(input, context),
            Self::ScreeningDatatype => read::Attribute::decode_prefix(
                input,
                context.screening_datatype(&mut |_: &Datatype| Ok(())),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum AttributeVersion {
    One,
    Two,
    Three,
}

impl AttributeVersion {
    fn build(self, values: Values) -> Vec<u8> {
        let datatype = datatype::f64_le();
        let dataspace = values.dataspace();
        let attribute = Attribute::new("abc", &datatype, &dataspace, values.bytes());
        match self {
            Self::One => attribute.build(),
            Self::Two => attribute.flags(Flags::NONE).build(),
            Self::Three => attribute.character_set(ASCII_NAME).build(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Values {
    Empty,
    Scalar,
}

impl Values {
    fn dataspace(self) -> Vec<u8> {
        match self {
            Self::Empty => dataspace::VersionTwo::null().build(),
            Self::Scalar => dataspace::scalar(),
        }
    }

    fn bytes(self) -> &'static [u8] {
        match self {
            Self::Empty => &[],
            Self::Scalar => &SCALAR_VALUE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ObjectHeaderEncoding {
    One,
    Two,
}

#[derive(Clone, Copy, Debug)]
enum DeclaredField {
    InlineDatatype,
    InlineDataspace,
    SharedDatatype,
    SharedDataspace,
}

impl DeclaredField {
    fn child(self) -> Vec<u8> {
        match self {
            Self::InlineDatatype => datatype::f64_le(),
            Self::InlineDataspace => dataspace::scalar(),
            Self::SharedDatatype | Self::SharedDataspace => Reference::Heap {
                version: 3,
                ref_type: HEAP,
                heap_id: [0xa5; HEAP_ID_LEN],
            }
            .build(Widths::EIGHT),
        }
    }

    fn build(self, field: &[u8]) -> Vec<u8> {
        let datatype = datatype::f64_le();
        let dataspace = dataspace::scalar();
        match self {
            Self::InlineDatatype => Attribute::new("abc", field, &dataspace, &SCALAR_VALUE)
                .flags(Flags::NONE)
                .build(),
            Self::InlineDataspace => Attribute::new("abc", &datatype, field, &SCALAR_VALUE)
                .flags(Flags::NONE)
                .build(),
            Self::SharedDatatype => Shared::Datatype.build(field),
            Self::SharedDataspace => Shared::Dataspace.build(field),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Shared {
    Datatype,
    Dataspace,
}

impl Shared {
    fn build(self, reference: &[u8]) -> Vec<u8> {
        let datatype = datatype::f64_le();
        let dataspace = dataspace::scalar();
        let (datatype, dataspace, flags) = match self {
            Self::Datatype => (reference, dataspace.as_slice(), Flags::SHARED_DATATYPE),
            Self::Dataspace => (datatype.as_slice(), reference, Flags::SHARED_DATASPACE),
        };
        Attribute::new("abc", datatype, dataspace, &SCALAR_VALUE)
            .flags(flags)
            .build()
    }
}

struct Bodies {
    datatype: Option<fn() -> Vec<u8>>,
    dataspace: Option<fn() -> Vec<u8>>,
    received: RefCell<Vec<(SharedMessageRef, MessageType)>>,
}

impl Bodies {
    fn none() -> Self {
        Self {
            datatype: None,
            dataspace: None,
            received: RefCell::new(Vec::new()),
        }
    }

    fn scalar_f64() -> Self {
        Self {
            datatype: Some(datatype::f64_le),
            dataspace: Some(dataspace::scalar),
            received: RefCell::new(Vec::new()),
        }
    }
}

impl SharedResolver for Bodies {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        let body = match target {
            MessageType::DATATYPE => self.datatype,
            MessageType::DATASPACE => self.dataspace,
            _ => None,
        }
        .ok_or(FormatError::UnresolvedSharedMessage(target.to_u16()))?;
        self.received.borrow_mut().push((reference.clone(), target));
        Ok(OwnedBody::exact_object(body()))
    }
}

// "The Attribute Message" of the format specification, version 4.0, assigns character set 0 to an
// ASCII name.
const ASCII_NAME: u8 = 0;
const SCALAR_VALUE: [u8; 8] = 1.5f64.to_le_bytes();
const TRAILING: [u8; 3] = [0xa5; 3];
const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

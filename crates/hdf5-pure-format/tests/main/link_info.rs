use core::cell::Cell;

use hdf5_pure_core::{FormatError, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::write;
use hdf5_pure_format::__private::{
    AttributeInfoMessage, BodyOrigin, BorrowedBody, DecodeFrame as _, DecodePrefix as _,
    Encode as _, GroupEstimates, GroupInfo, GroupPhaseChange, LinkCreationOrderIndex,
    LinkInfoMessage, MessageFlags, MessageRecordLayout, ObjectHeaderPrefix, ObjectHeaderVersion,
    ObjectHeaderWriter,
};
use hdf5_pure_format::CharacterSet;
use hdf5_pure_format::MessageType;
use rstest::rstest;
use test_util::attribute_info::{AttributeInfo, CreationOrderIndex, Width as AttributeWidth};
use test_util::conformance::FrameSpec;
use test_util::group_info::{Estimates, GroupInfo as GroupInfoBytes, PhaseChange};
use test_util::link_info::{Body, CreationIndex, Width};
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags as FixtureFlags;
use test_util::object_header::MessageType as FixtureMessageType;
use test_util::object_header::v1;
use test_util::object_header::v2::{Header, HeaderFlags};
use test_util::widths::Widths;

use crate::conformance;

#[rstest]
#[case::compact(&[0, 0x80, 0xff, 0xff, 0xff, 0xff], 0x80)]
#[case::tracked_without_body(&[0, 0x81], 0x81)]
#[case::indexed_without_body(&[0, 0x06], 0x06)]
fn reserved_link_info_flags_are_rejected(#[case] bytes: &[u8], #[case] flags: u8) {
    assert_eq!(
        LinkInfoMessage::decode_prefix(bytes, OffsetWidth::Two).unwrap_err(),
        FormatError::InvalidLinkInfoFlags(flags),
    );
}

#[rstest]
#[case::two(Width::Two, 0xe102, 0x3210)]
#[case::four(Width::Four, 0x8765_3210, 0x0123_acef)]
#[case::eight(Width::Eight, 0x8765_4321_0123_4567, 0x9abc_cdef_0fed_8810)]
fn link_info_fields_agree_with_independent_bytes(
    #[case] width: Width,
    #[case] name_index_address: u64,
    #[case] creation_index_address: u64,
    #[values(None, Some(0), Some(u64::MAX))] maximum: Option<u64>,
    #[values(
        CreationIndex::Absent,
        CreationIndex::Undefined,
        CreationIndex::Defined(creation_index_address)
    )]
    creation: CreationIndex,
    #[values(None, Some(0), Some(0x1045))] heap: Option<u64>,
) {
    let expected = Body::new(width, maximum, heap, Some(name_index_address), creation)
        .unwrap()
        .build();
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let creation_order_index = match creation {
        CreationIndex::Absent => LinkCreationOrderIndex::Absent,
        CreationIndex::Undefined => LinkCreationOrderIndex::Undefined,
        CreationIndex::Defined(value) => {
            assert_eq!(value, creation_index_address);
            LinkCreationOrderIndex::Defined(RelativeAddress::new(value))
        }
    };
    let message = LinkInfoMessage::new(
        offset_width,
        maximum,
        heap.map(RelativeAddress::new),
        Some(RelativeAddress::new(name_index_address)),
        creation_order_index,
    )
    .unwrap();
    let decoded = LinkInfoMessage::decode_frame(&expected, offset_width).unwrap();
    assert_eq!(decoded, message);
    assert_eq!(decoded.offset_width(), offset_width);
    assert_eq!(decoded.max_creation_order(), maximum);
    assert_eq!(
        decoded.fractal_heap_address(),
        heap.map(RelativeAddress::new)
    );
    assert_eq!(
        decoded.btree_name_index_address(),
        Some(RelativeAddress::new(name_index_address))
    );
    assert_eq!(decoded.creation_order_index(), creation_order_index);
    assert_eq!(message.to_bytes().unwrap(), expected);
}

#[rstest]
#[case::two(Width::Two, OffsetWidth::Two)]
#[case::four(Width::Four, OffsetWidth::Four)]
#[case::eight(Width::Eight, OffsetWidth::Eight)]
fn compact_link_info_agrees_with_independent_bytes(
    #[case] width: Width,
    #[case] offset_width: OffsetWidth,
) {
    let expected = Body::new(width, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build();
    let message = LinkInfoMessage::compact(offset_width, None, false);
    let decoded = LinkInfoMessage::decode_frame(&expected, offset_width).unwrap();

    assert_eq!(decoded, message);
    assert_eq!(decoded.offset_width(), offset_width);
    assert_eq!(decoded.max_creation_order(), None);
    assert_eq!(decoded.fractal_heap_address(), None);
    assert_eq!(decoded.btree_name_index_address(), None);
    assert_eq!(
        decoded.creation_order_index(),
        LinkCreationOrderIndex::Absent
    );
    assert_eq!(message.to_bytes().unwrap(), expected);
}

#[rstest]
#[case::empty(&[], 2, 0)]
#[case::version_without_flags(&[1], 2, 1)]
fn truncated_link_info_prefix_precedes_version(
    #[case] bytes: &[u8],
    #[case] expected: usize,
    #[case] available: usize,
) {
    assert_eq!(
        LinkInfoMessage::decode_prefix(bytes, OffsetWidth::Two).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available
        },
    );
}

#[test]
fn invalid_link_info_version_precedes_flags_and_body() {
    assert_eq!(
        LinkInfoMessage::decode_prefix(&[1, 0xff], OffsetWidth::Two).unwrap_err(),
        FormatError::InvalidLinkInfoVersion(1),
    );
    let valid = Body::new(
        Width::Four,
        Some(7),
        Some(0),
        Some(512),
        CreationIndex::Defined(1024),
    )
    .unwrap()
    .build();
    FrameSpec::new(&valid).check_bad_versions(0, [1, 2, 255], |version, mutated| {
        assert_eq!(
            LinkInfoMessage::decode_prefix(mutated, OffsetWidth::Four).unwrap_err(),
            FormatError::InvalidLinkInfoVersion(version),
        );
        assert_eq!(
            LinkInfoMessage::decode_frame(mutated, OffsetWidth::Four).unwrap_err(),
            FormatError::InvalidLinkInfoVersion(version),
        );
    });
}

#[test]
fn truncated_link_info_body_reports_the_complete_extent() {
    let expected = Body::new(
        Width::Four,
        Some(7),
        Some(0),
        Some(512),
        CreationIndex::Defined(1024),
    )
    .unwrap()
    .build();
    assert_eq!(expected.len(), 22);
    let frame = FrameSpec::new(&expected);
    let expected_error = |available: usize| FormatError::UnexpectedEof {
        expected: if available < 2 { 2 } else { 22 },
        available,
    };
    conformance::assert_decode_prefix_truncated::<LinkInfoMessage, _, _>(
        &frame,
        OffsetWidth::Four,
        |available, err| assert_eq!(err, expected_error(available)),
    );
    conformance::assert_decode_frame_truncated::<LinkInfoMessage, _, _>(
        &frame,
        OffsetWidth::Four,
        |available, err| assert_eq!(err, expected_error(available)),
    );
}

#[test]
fn link_info_decoding_leaves_trailing_bytes_outside_the_body() {
    let expected = Body::new(Width::Two, Some(42), None, None, CreationIndex::Undefined)
        .unwrap()
        .build();
    let mut padded = expected.clone();
    padded.extend_from_slice(&[0x80, 0xff, 0x55]);
    let info = LinkInfoMessage::decode_prefix(&padded, OffsetWidth::Two)
        .unwrap()
        .into_value();
    assert_eq!(info.encoded_size(), expected.len());
    assert_eq!(info.to_bytes().unwrap(), expected);
}

#[rstest]
#[case::two(Width::Two, OffsetWidth::Two)]
#[case::four(Width::Four, OffsetWidth::Four)]
#[case::eight(Width::Eight, OffsetWidth::Eight)]
fn link_info_bounded_output_preserves_guards_and_supports_reuse(
    #[case] width: Width,
    #[case] offset_width: OffsetWidth,
) {
    let expected = Body::new(width, Some(42), None, None, CreationIndex::Undefined)
        .unwrap()
        .build();
    let info = LinkInfoMessage::compact(offset_width, Some(42), true);
    let required = expected.len();
    assert_eq!(info.encoded_size(), required);
    let mut output = vec![0xa5; required + 3];
    for available in [0, required - 1] {
        assert_eq!(
            info.write_into(&mut output[1..1 + available]).unwrap_err(),
            FormatError::UnexpectedEof {
                expected: required,
                available
            },
        );
        assert_eq!(output, vec![0xa5; required + 3]);
    }
    assert_eq!(info.write_into(&mut output[1..]).unwrap(), required);
    let mut guarded = vec![0xa5; output.len()];
    guarded[1..1 + required].copy_from_slice(&expected);
    assert_eq!(output, guarded);
}

#[rstest]
#[case::one_byte_chunk_size(HeaderFlags::default(), 16)]
#[case::two_byte_chunk_size(HeaderFlags(1) | HeaderFlags::TRACKS_CREATION_ORDER, 225)]
fn group_header_records_match_independent_bytes_in_wire_order(
    #[case] flags: HeaderFlags,
    #[case] padding: usize,
) {
    let link_info_bytes = Body::new(Width::Four, Some(42), None, None, CreationIndex::Undefined)
        .unwrap()
        .build();
    let phase_change = PhaseChange::new(12, 8).unwrap();
    let (max_compact, min_dense) = phase_change.thresholds();
    let estimates = Estimates {
        entries: 21,
        name_length: 34,
    };
    let group_info_bytes = GroupInfoBytes {
        phase_change: Some(phase_change),
        estimates: Some(estimates),
    }
    .build();
    let link_bytes = HardLink::new("child", 0x4321)
        .creation_order(13)
        .build(Widths::new(4, 8));
    let attr_maximum = flags.tracks_creation_order().then_some(5);
    let attribute_info_bytes = AttributeInfo::new(
        AttributeWidth::Four,
        attr_maximum,
        None,
        None,
        CreationOrderIndex::Absent,
    )
    .build();
    let padding = vec![0; padding];
    let expected = Header::new()
        .flags(flags)
        .message(Message::new(
            FixtureMessageType::LINK_INFO,
            &link_info_bytes,
        ))
        .message(Message::new(
            FixtureMessageType::GROUP_INFO,
            &group_info_bytes,
        ))
        .message(Message::new(FixtureMessageType::LINK, &link_bytes))
        .message(
            Message::new(FixtureMessageType::ATTRIBUTE_INFO, &attribute_info_bytes)
                .with_flags(FixtureFlags::CONSTANT)
                .with_creation_order(23),
        )
        .message(Message::new(FixtureMessageType::NIL, &padding).with_creation_order(17))
        .build();
    let link_info = LinkInfoMessage::compact(OffsetWidth::Four, Some(42), true);
    let group_info = GroupInfo::new(
        Some(GroupPhaseChange::new(max_compact, min_dense).unwrap()),
        Some(GroupEstimates {
            entries: estimates.entries,
            name_length: estimates.name_length,
        }),
    );
    let mut writer = ObjectHeaderWriter::for_group(
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        &link_info,
        &group_info,
        core::iter::once(write::Link::hard(
            OffsetWidth::Four,
            "child",
            RelativeAddress::new(0x4321),
            Some(13),
            CharacterSet::Ascii,
        )),
    )
    .unwrap();
    writer
        .append_message(
            AttributeInfoMessage::compact(OffsetWidth::Four, attr_maximum, false),
            MessageFlags::CONSTANT,
            23,
        )
        .unwrap();
    writer
        .append_raw_record(MessageType::NIL, &padding, MessageFlags::NONE, 17)
        .unwrap();

    assert_eq!(writer.serialize().unwrap(), expected);
}

#[test]
fn a_group_header_rejects_a_hard_link_at_a_different_offset_width() {
    let info = LinkInfoMessage::compact(OffsetWidth::Four, None, false);
    let link = hard_link(OffsetWidth::Two);

    assert_eq!(
        ObjectHeaderWriter::for_group(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            &info,
            &GroupInfo::DEFAULT,
            core::iter::once(Ok(link))
        )
        .unwrap_err(),
        FormatError::LinkOffsetWidthMismatch {
            group_width: 4,
            link_width: 2,
        }
    );
}

#[test]
fn a_group_header_rejects_inline_links_with_dense_storage() {
    let info = LinkInfoMessage::new(
        OffsetWidth::Four,
        None,
        Some(RelativeAddress::new(0x1234)),
        Some(RelativeAddress::new(0x5678)),
        LinkCreationOrderIndex::Absent,
    )
    .unwrap();
    let link = hard_link(OffsetWidth::Four);

    assert_eq!(
        ObjectHeaderWriter::for_group(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            &info,
            &GroupInfo::DEFAULT,
            core::iter::once(Ok(link))
        )
        .unwrap_err(),
        FormatError::InlineLinksWithDenseStorage {
            heap_address: 0x1234,
        }
    );
}

#[rstest]
#[case::record(
    Ok(hard_link(OffsetWidth::Two)),
    FormatError::LinkOffsetWidthMismatch {
        group_width: 4,
        link_width: 2,
    },
)]
#[case::iterator(
    Err(FormatError::InvalidLinkName("broken".into())),
    FormatError::InvalidLinkName("broken".into()),
)]
fn group_writer_stops_consuming_links_at_the_first_error(
    #[case] bad_link: Result<write::Link<'static>, FormatError>,
    #[case] expected: FormatError,
) {
    let info = LinkInfoMessage::compact(OffsetWidth::Four, None, false);
    let read = Cell::new(0);
    let links = [
        Ok(hard_link(OffsetWidth::Four)),
        bad_link,
        Ok(hard_link(OffsetWidth::Four)),
    ]
    .into_iter()
    .inspect(|_| read.set(read.get() + 1));

    let error = ObjectHeaderWriter::for_group(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        &info,
        &GroupInfo::DEFAULT,
        links,
    )
    .unwrap_err();
    assert_eq!(error, expected);
    assert_eq!(read.get(), 2);
}

#[test]
fn group_writer_rejects_supplemental_typed_group_info() {
    let mut writer = ObjectHeaderWriter::for_group(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        &LinkInfoMessage::compact(OffsetWidth::Four, None, false),
        &GroupInfo::DEFAULT,
        core::iter::empty(),
    )
    .unwrap();
    assert_eq!(
        writer.append_message(GroupInfo::DEFAULT, MessageFlags::NONE, 0),
        Err(FormatError::QueuedGroupLinkMessage(
            FixtureMessageType::GROUP_INFO.0
        ))
    );
}

#[rstest]
#[case::link(
    MessageType::LINK,
    FixtureMessageType::LINK,
    HardLink::new("child", 0x1234).build(Widths::new(2, 8)),
)]
#[case::link_info(
    MessageType::LINK_INFO,
    FixtureMessageType::LINK_INFO,
    Body::new(Width::Four, None, None, None, CreationIndex::Absent).unwrap().build(),
)]
#[case::group_info(MessageType::GROUP_INFO, FixtureMessageType::GROUP_INFO, vec![0, 0])]
#[case::symbol_table(
    MessageType::SYMBOL_TABLE,
    FixtureMessageType::SYMBOL_TABLE,
    vec![0x12, 0, 0, 0, 0x34, 0, 0, 0],
)]
fn ordinary_writer_accepts_raw_records_rejected_as_group_supplemental_records(
    #[case] message_type: MessageType,
    #[case] fixture_type: FixtureMessageType,
    #[case] body: Vec<u8>,
) {
    let expected = Header::new()
        .message(Message::new(fixture_type, &body))
        .build();
    let info = LinkInfoMessage::compact(OffsetWidth::Four, None, false);
    let mut group = ObjectHeaderWriter::for_group(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        &info,
        &GroupInfo::DEFAULT,
        core::iter::empty(),
    )
    .unwrap();
    assert_eq!(
        group.append_raw_message(message_type, &body),
        Err(FormatError::QueuedGroupLinkMessage(fixture_type.0)),
    );

    let mut ordinary = ObjectHeaderWriter::new();
    ordinary.append_raw_message(message_type, &body).unwrap();
    assert_eq!(ordinary.serialize().unwrap(), expected);
}

fn hard_link(offset_width: OffsetWidth) -> write::Link<'static> {
    write::Link::hard(
        offset_width,
        "child",
        RelativeAddress::new(0x4321),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
}

#[rstest]
#[case::heap(0)]
#[case::name_index(1)]
#[case::creation_index(2)]
fn link_info_construction_rejects_the_undefined_marker_as_a_defined_address(
    #[case] field: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let sentinel = RelativeAddress::undefined(width);
    assert_eq!(
        construction_at(width, field, sentinel).unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: sentinel.get(),
            offset_size: width.get()
        },
    );
}

#[rstest]
#[case::heap(0)]
#[case::name_index(1)]
#[case::creation_index(2)]
fn link_info_construction_rejects_an_address_outside_its_width(
    #[case] field: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four)] width: OffsetWidth,
) {
    let address = RelativeAddress::new(RelativeAddress::undefined(width).get() + 1);
    assert_eq!(
        construction_at(width, field, address).unwrap_err(),
        FormatError::AddressTooLarge {
            address: address.get(),
            offset_size: width.get()
        },
    );
}

#[rstest]
#[case::heap(Some(0xffff), Some(0x1_0000), 0xffff, FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 })]
#[case::name_index(None, Some(0x1_0000), 0xffff, FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 })]
fn link_info_construction_checks_addresses_in_wire_order(
    #[case] heap: Option<u64>,
    #[case] name_index_address: Option<u64>,
    #[case] creation_index_address: u64,
    #[case] expected: FormatError,
) {
    assert_eq!(
        LinkInfoMessage::new(
            OffsetWidth::Two,
            None,
            heap.map(RelativeAddress::new),
            name_index_address.map(RelativeAddress::new),
            LinkCreationOrderIndex::Defined(RelativeAddress::new(creation_index_address))
        )
        .unwrap_err(),
        expected,
    );
}

#[test]
fn removing_a_link_info_maximum_preserves_index_field_presence() {
    let mut info = LinkInfoMessage::compact(OffsetWidth::Two, Some(42), true);
    info.set_max_creation_order(None);
    let expected = Body::new(Width::Two, None, None, None, CreationIndex::Undefined)
        .unwrap()
        .build();
    assert_eq!(info.to_bytes().unwrap(), expected);
    assert_eq!(
        info,
        LinkInfoMessage::decode_frame(&expected, OffsetWidth::Two).unwrap()
    );
}

#[rstest]
#[case::untracked(None, CreationIndex::Absent)]
#[case::tracked(Some(42), CreationIndex::Absent)]
#[case::indexed_undefined(None, CreationIndex::Undefined)]
#[case::indexed_defined(None, CreationIndex::Defined(0x1234))]
#[case::tracked_and_indexed(Some(u64::MAX), CreationIndex::Defined(0x1234))]
fn decode_prefix_reports_exact_consumed_count_and_leaves_trailing_bytes(
    #[case] maximum: Option<u64>,
    #[case] creation: CreationIndex,
    #[values(Width::Two, Width::Four, Width::Eight)] width: Width,
) {
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let (expected, encoded) = link_info_fixture(width, maximum, creation);
    conformance::assert_decode_prefix_roundtrip(&encoded, offset_width, &[0xaa, 0xbb], &expected);
}

#[rstest]
#[case::untracked(None, CreationIndex::Absent)]
#[case::tracked(Some(42), CreationIndex::Absent)]
#[case::indexed_undefined(None, CreationIndex::Undefined)]
#[case::indexed_defined(None, CreationIndex::Defined(0x1234))]
#[case::tracked_and_indexed(Some(u64::MAX), CreationIndex::Defined(0x1234))]
fn decode_frame_round_trips_with_encode_and_rejects_trailing_bytes(
    #[case] maximum: Option<u64>,
    #[case] creation: CreationIndex,
    #[values(Width::Two, Width::Four, Width::Eight)] width: Width,
) {
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let (expected, independent) = link_info_fixture(width, maximum, creation);

    let encoded = conformance::assert_encode_contract(&expected);
    assert_eq!(encoded, independent);
    for tail in [&[0u8][..], &[0xaa, 0xbb][..]] {
        conformance::assert_decode_frame_roundtrip(&encoded, offset_width, tail, &expected);
    }
}

#[rstest]
#[case::v1_untracked_two(
    ObjectHeaderVersion::One,
    Width::Two,
    None,
    CreationIndex::Absent,
    &[0x00, 0x00],
)]
#[case::v1_tracked_four(
    ObjectHeaderVersion::One,
    Width::Four,
    Some(42),
    CreationIndex::Absent,
    &[0x00; 6],
)]
#[case::v1_tracked_and_indexed_eight(
    ObjectHeaderVersion::One,
    Width::Eight,
    Some(u64::MAX),
    CreationIndex::Defined(0x1234),
    &[0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff],
)]
#[case::v2_indexed_two(
    ObjectHeaderVersion::Two,
    Width::Two,
    None,
    CreationIndex::Undefined,
    &[0xee, 0xff],
)]
#[case::v2_tracked_and_indexed_four(
    ObjectHeaderVersion::Two,
    Width::Four,
    Some(7),
    CreationIndex::Defined(0x5678),
    &[0xa5],
)]
fn borrowed_body_decode_retains_tail_for_object_header_record(
    #[case] version: ObjectHeaderVersion,
    #[case] width: Width,
    #[case] maximum: Option<u64>,
    #[case] creation: CreationIndex,
    #[case] tail: &[u8],
) {
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let (expected, encoded) = link_info_fixture(width, maximum, creation);
    let allocated = [encoded.as_slice(), tail].concat();
    let header_bytes = match version {
        ObjectHeaderVersion::One => v1::Header::new()
            .message(Message::new(FixtureMessageType::LINK_INFO, &allocated))
            .build(),
        ObjectHeaderVersion::Two => Header::new()
            .message(Message::new(FixtureMessageType::LINK_INFO, &allocated))
            .build(),
    };
    let header = crate::object_header_support::decode_single_chunk(&header_bytes);
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::LINK_INFO)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let decoded = body.decode::<LinkInfoMessage>(offset_width).unwrap();
    assert_eq!(*decoded.value(), expected);
    assert_eq!(decoded.consumed(), encoded.len());
    assert_eq!(decoded.tail(), tail);
    assert_eq!(decoded.tail_range(), encoded.len()..allocated.len());
}

#[rstest]
#[case::untracked(None, CreationIndex::Absent)]
#[case::tracked(Some(42), CreationIndex::Absent)]
#[case::indexed_undefined(None, CreationIndex::Undefined)]
#[case::tracked_and_indexed(Some(u64::MAX), CreationIndex::Defined(0x1234))]
fn borrowed_body_decode_enforces_exact_framing_for_exact_object(
    #[case] maximum: Option<u64>,
    #[case] creation: CreationIndex,
    #[values(Width::Two, Width::Four, Width::Eight)] width: Width,
) {
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let (expected, encoded) = link_info_fixture(width, maximum, creation);
    let exact = BorrowedBody::exact_object(&encoded)
        .decode::<LinkInfoMessage>(offset_width)
        .unwrap();
    assert_eq!(*exact.value(), expected);
    assert_eq!(exact.consumed(), encoded.len());
    assert_eq!(exact.tail(), &[]);

    for tail in [&[0u8][..], &[0xa5][..]] {
        let with_tail = [encoded.as_slice(), tail].concat();
        assert_eq!(
            BorrowedBody::exact_object(&with_tail).decode::<LinkInfoMessage>(offset_width),
            Err(FormatError::TrailingMetadataBytes {
                consumed: encoded.len(),
                frame_len: with_tail.len(),
            }),
        );
    }
}

fn link_info_fixture(
    width: Width,
    maximum: Option<u64>,
    creation: CreationIndex,
) -> (LinkInfoMessage, Vec<u8>) {
    let offset_width = OffsetWidth::try_from(width.bytes()).unwrap();
    let [heap, name_index] = match width {
        Width::Two => [0x1045, 0xe102],
        Width::Four => [0x1045, 0x8765_3210],
        Width::Eight => [0x1045, 0x8765_4321_0123_4567],
    };
    let encoded = Body::new(width, maximum, Some(heap), Some(name_index), creation)
        .unwrap()
        .build();
    let creation_order_index = match creation {
        CreationIndex::Absent => LinkCreationOrderIndex::Absent,
        CreationIndex::Undefined => LinkCreationOrderIndex::Undefined,
        CreationIndex::Defined(address) => {
            LinkCreationOrderIndex::Defined(RelativeAddress::new(address))
        }
    };
    let message = LinkInfoMessage::new(
        offset_width,
        maximum,
        Some(RelativeAddress::new(heap)),
        Some(RelativeAddress::new(name_index)),
        creation_order_index,
    )
    .unwrap();
    (message, encoded)
}

fn construction_at(
    width: OffsetWidth,
    field: usize,
    address: RelativeAddress,
) -> Result<LinkInfoMessage, FormatError> {
    LinkInfoMessage::new(
        width,
        None,
        (field == 0).then_some(address),
        (field == 1).then_some(address),
        if field == 2 {
            LinkCreationOrderIndex::Defined(address)
        } else {
            LinkCreationOrderIndex::Absent
        },
    )
}

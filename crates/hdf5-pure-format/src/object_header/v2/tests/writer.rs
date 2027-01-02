use rstest::rstest;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags as FixtureFlags;
use test_util::object_header::MessageType as FixtureType;
use test_util::object_header::v2 as v2_bytes;

use super::*;
use crate::codec::DecodePrefix as _;
use crate::error::OBJECT_HEADER_MESSAGE_MAX;
use crate::object_header::AttributePhaseChange;
use crate::object_header::HeaderMessage as DecodedHeaderMessage;
use crate::object_header::MessageRecordLayout;
use crate::object_header::ObjectHeader;
use crate::object_header::ObjectHeaderRootChunk;
use crate::object_header::ObjectHeaderVersion;
use crate::object_header::ObjectTimes;

fn decode_single_chunk(bytes: &[u8]) -> ObjectHeader {
    let root = ObjectHeaderRootChunk::decode_prefix(bytes, ())
        .unwrap()
        .into_value();
    let mut messages = Vec::new();
    for entry in root.frame().records() {
        let Some(record) = entry.unwrap().record() else {
            continue;
        };
        if record.msg_type() == MessageType::NIL {
            continue;
        }
        messages.push(DecodedHeaderMessage {
            msg_type: record.msg_type(),
            size: record.body().len(),
            flags: record.flags(),
            creation_order: record.creation_index(),
            data: record.body().to_vec(),
        });
    }
    root.prefix().object_header(messages)
}

#[rstest]
fn supplied_prefix_and_record_metadata_match_independent_bytes(
    #[values(
        v2_bytes::HeaderFlags::default(),
        v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER,
        v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER | v2_bytes::HeaderFlags::INDEXES_CREATION_ORDER
    )]
    flags: v2_bytes::HeaderFlags,
    #[values(false, true)] times: bool,
    #[values(false, true)] phase_change: bool,
) {
    let prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(flags.0),
        times: times.then_some(
            ObjectTimes::at(1)
                .with_modification(2)
                .with_change(3)
                .with_birth(4),
        ),
        attribute_phase_change: phase_change.then_some(AttributePhaseChange {
            max_compact: 32,
            min_dense: 24,
        }),
    };
    let mut expected = v2_bytes::Header::new().flags(flags);
    if times {
        expected = expected.timestamps(v2_bytes::Timestamps {
            access: 1,
            modification: 2,
            change: 3,
            birth: 4,
        });
    }
    if phase_change {
        expected = expected.phase_change(32, 24);
    }
    let expected = expected
        .message(
            Message::new(FixtureType::ATTRIBUTE, &[7, 11])
                .with_flags(FixtureFlags::CONSTANT)
                .with_creation_order(17),
        )
        .message(Message::new(FixtureType::ATTRIBUTE, &[19]).with_creation_order(31))
        .build();
    let first = HeaderMessage::raw(
        prefix.layout,
        MessageFlags::CONSTANT,
        17,
        MessageType::ATTRIBUTE,
        &[7, 11],
    )
    .unwrap();
    let second = HeaderMessage::raw(
        prefix.layout,
        MessageFlags::NONE,
        31,
        MessageType::ATTRIBUTE,
        &[19],
    )
    .unwrap();
    let writer = ObjectHeaderWriter::with_records(
        prefix,
        &[Some(first.as_record()), None, Some(second.as_record())],
    )
    .unwrap();
    let bytes = writer.serialize().unwrap();
    assert_eq!(bytes, expected);
    let parsed = decode_single_chunk(&bytes);
    assert_eq!(parsed.prefix, Some(prefix));
    assert_eq!(parsed.messages.len(), 2);
    assert_eq!(
        parsed.messages[0].creation_order,
        flags.tracks_creation_order().then_some(17)
    );
    assert_eq!(
        parsed.messages[1].creation_order,
        flags.tracks_creation_order().then_some(31)
    );
}

#[test]
fn record_batch_rejects_different_creation_index_presence() {
    let tracked = ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(
            v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER.0,
        ),
        ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
    };
    let record = HeaderMessage::raw(
        tracked.layout,
        MessageFlags::NONE,
        1,
        MessageType::ATTRIBUTE,
        &[7],
    )
    .unwrap();
    let error = ObjectHeaderWriter::with_records(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        &[Some(record.as_record())],
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::Internal(
            "prepared record and header disagree on creation index presence".into()
        )
    );
}

#[test]
fn empty_header_roundtrip() {
    let writer = ObjectHeaderWriter::new();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(hdr.version, ObjectHeaderVersion::Two);
    assert_eq!(hdr.messages.len(), 0);
}

#[test]
fn two_messages_roundtrip() {
    let mut writer = ObjectHeaderWriter::new();
    writer
        .append_raw_message(MessageType::DATASPACE, &[1, 2, 3, 4])
        .unwrap();
    writer
        .append_raw_message(MessageType::DATATYPE, &[5, 6])
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(hdr.messages.len(), 2);
    assert_eq!(hdr.messages[0].msg_type, MessageType::DATASPACE);
    assert_eq!(hdr.messages[0].data, vec![1, 2, 3, 4]);
    assert_eq!(hdr.messages[1].msg_type, MessageType::DATATYPE);
    assert_eq!(hdr.messages[1].data, vec![5, 6]);
}

#[test]
fn a_serialized_record_stores_the_flags_the_message_was_added_with() {
    let mut writer = ObjectHeaderWriter::new();
    writer
        .append_raw_message_with_flags(
            MessageType::DATATYPE,
            &[5, 6],
            MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING,
        )
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(
        hdr.messages[0].flags,
        MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING
    );
}

#[test]
fn a_message_added_without_flags_sets_no_flag_in_its_record() {
    let mut writer = ObjectHeaderWriter::new();
    writer
        .append_raw_message(MessageType::DATATYPE, &[5, 6])
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(hdr.messages[0].flags, MessageFlags::NONE);
}

#[test]
fn large_header_uses_2byte_chunk_size() {
    let mut writer = ObjectHeaderWriter::new();
    // Add a message with >255 bytes of payload
    writer
        .append_raw_message(MessageType::DATATYPE, &[0xAA; 300])
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(hdr.messages.len(), 1);
    assert_eq!(hdr.messages[0].data.len(), 300);
}

#[rstest]
fn message_at_the_size_field_limit_serializes(
    #[values(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER.0))
    )]
    prefix: ObjectHeaderPrefix,
) {
    let mut writer = ObjectHeaderWriter::with_prefix(prefix);
    writer
        .append_raw_message(
            MessageType::ATTRIBUTE,
            &vec![0xAA; OBJECT_HEADER_MESSAGE_MAX],
        )
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let hdr = decode_single_chunk(&bytes);
    assert_eq!(hdr.messages.len(), 1);
    assert_eq!(hdr.messages[0].data.len(), OBJECT_HEADER_MESSAGE_MAX);
}

#[rstest]
#[case::oversized_body(MessageType::ATTRIBUTE, FormatError::ObjectHeaderMessageTooLarge {
    message_type: MessageType::ATTRIBUTE.to_u16(),
    size: OBJECT_HEADER_MESSAGE_MAX + 1,
})]
#[case::wide_type(
    MessageType::from_u16(u16::MAX),
    FormatError::ObjectHeaderMessageTypeTooLarge(u16::MAX)
)]
fn writer_preserves_existing_records_after_a_failed_append(
    #[case] message_type: MessageType,
    #[case] error: FormatError,
) {
    let pad = [0xa5];
    let mut writer = ObjectHeaderWriter::new();
    writer.append_raw_message(MessageType::NIL, &pad).unwrap();
    assert_eq!(
        writer.append_raw_message(message_type, &vec![0xaa; OBJECT_HEADER_MESSAGE_MAX + 1]),
        Err(error)
    );
    writer.append_raw_message(MessageType::NIL, &pad).unwrap();
    let expected = v2_bytes::Header::new()
        .message(Message::new(FixtureType::NIL, &pad))
        .message(Message::new(FixtureType::NIL, &pad))
        .build();
    assert_eq!(writer.serialize().unwrap(), expected);
}

#[rstest]
#[case::empty(&[])]
#[case::one_byte_chunk_size(&[12])]
#[case::two_byte_chunk_size_growth(&[12, 300])]
fn finalized_writer_encode_matches_serialize_and_checks_output_bounds(
    #[case] payload_lens: &[usize],
    #[values(false, true)] with_optional_fields: bool,
) {
    let prefix = if with_optional_fields {
        ObjectHeaderPrefix {
            layout: MessageRecordLayout::from_header_flags(
                v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER.0,
            ),
            times: Some(
                ObjectTimes::at(10)
                    .with_modification(20)
                    .with_change(30)
                    .with_birth(40),
            ),
            attribute_phase_change: Some(AttributePhaseChange {
                max_compact: 16,
                min_dense: 8,
            }),
        }
    } else {
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
    };
    let build = || {
        let mut writer = ObjectHeaderWriter::with_prefix(prefix);
        for (index, &payload_len) in payload_lens.iter().enumerate() {
            writer
                .append_raw_record(
                    MessageType::DATATYPE,
                    &vec![0x3c; payload_len],
                    MessageFlags::CONSTANT,
                    u16::try_from(index + 7).unwrap(),
                )
                .unwrap();
        }
        writer
    };

    let expected = build().serialize().unwrap();
    let encoding = build().finish();
    let len = encoding.encoded_len();
    assert_eq!(len, expected.len());

    for short_len in [0, len - 1] {
        let mut short = vec![0xa5; short_len];
        let err = FormatError::from(encoding.encode_into(&mut short).unwrap_err());
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: len,
                available: short_len,
            }
        );
        assert!(short.iter().all(|&byte| byte == 0xa5));
    }

    let mut oversized = vec![0xa5; len + 5];
    assert_eq!(encoding.encode_into(&mut oversized).unwrap(), len);
    assert_eq!(&oversized[..len], expected.as_slice());
    assert!(oversized[len..].iter().all(|&byte| byte == 0xa5));

    assert_eq!(encoding.into_bytes().unwrap(), expected);
}

#[rstest]
#[case::untracked_zero(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 0)]
#[case::untracked_min_nil(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 4)]
#[case::untracked_padded_nil(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 16)]
#[case::tracked_min_nil(
    ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(0x04),
        times: None,
        attribute_phase_change: None,
    },
    6
)]
#[case::tracked_padded_nil(
    ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(0x0c),
        times: None,
        attribute_phase_change: None,
    },
    20
)]
fn append_nil_record_writes_valid_zero_body_before_trailing_record(
    #[case] prefix: ObjectHeaderPrefix,
    #[case] nil_len: usize,
) {
    let mut writer = ObjectHeaderWriter::with_prefix(prefix);
    writer
        .append_raw_message(MessageType::DATATYPE, &[1, 2, 3, 4])
        .unwrap();
    writer.append_nil_record(nil_len).unwrap();
    writer
        .append_raw_message(MessageType::DATASPACE, &[2, 1, 1, 1, 4, 0, 8, 0])
        .unwrap();
    let bytes = writer.serialize().unwrap();
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&bytes).unwrap();
    let records: Vec<_> = root
        .frame()
        .records()
        .map(|entry| entry.unwrap().record())
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect();
    if nil_len == 0 {
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
        assert_eq!(records[1].msg_type(), MessageType::DATASPACE);
    } else {
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].msg_type(), MessageType::DATATYPE);
        assert_eq!(records[1].msg_type(), MessageType::NIL);
        assert_eq!(
            records[1].body(),
            vec![0u8; nil_len - prefix.layout.prefix_len()].as_slice()
        );
        assert_eq!(records[2].msg_type(), MessageType::DATASPACE);
    }
}

#[test]
fn append_nil_record_rejects_length_shorter_than_record_prefix() {
    let mut writer = ObjectHeaderWriter::new();
    let err = writer.append_nil_record(3).unwrap_err();
    assert!(matches!(err, FormatError::Internal(_)), "{err:?}");
}

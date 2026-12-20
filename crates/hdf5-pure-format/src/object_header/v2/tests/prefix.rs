use rstest::rstest;
use test_util::object_header::Message;
use test_util::object_header::MessageType as RecordType;
use test_util::object_header::v2 as v2_bytes;

use super::*;
use crate::codec::DecodePrefix;
use crate::object_header::ObjectHeaderRootChunk;

#[test]
fn a_prefix_parses_to_the_fields_its_flags_select() {
    let flags = v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER
        | v2_bytes::HeaderFlags::INDEXES_CREATION_ORDER
        | v2_bytes::HeaderFlags::STORES_ATTRIBUTE_PHASE_CHANGE;
    let header = v2_bytes::Header::new()
        .flags(flags)
        .timestamps(v2_bytes::Timestamps {
            access: 1,
            modification: 2,
            change: 3,
            birth: 4,
        })
        .message(Message::new(RecordType::DATASPACE, &[9]))
        .build();

    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&header).unwrap();

    assert_eq!(
        parsed.prefix(),
        ObjectHeaderPrefix {
            layout: TRACKED,
            times: Some(TIMES),
            attribute_phase_change: Some(AttributePhaseChange {
                max_compact: 8,
                min_dense: 6,
            }),
        }
    );
    assert_eq!(
        parsed.flags(),
        (flags | v2_bytes::HeaderFlags::STORES_TIMES).0
    );
    assert_eq!(parsed.chunk0_size(), 7);
    assert_eq!(parsed.consumed(), 27);
}

#[rstest]
fn an_encoded_header_parses_back_to_its_prefix_and_messages(
    #[values(
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        MessageRecordLayout::from_header_flags(0x0C)
    )]
    layout: MessageRecordLayout,
    #[values(None, Some(TIMES))] times: Option<ObjectTimes>,
    #[values(None, Some(PHASE))] attribute_phase_change: Option<AttributePhaseChange>,
) {
    let prefix = ObjectHeaderPrefix {
        layout,
        times,
        attribute_phase_change,
    };
    let flags = if layout.tracks_creation_order() {
        v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER
    } else {
        v2_bytes::HeaderFlags::default()
    };
    let records = v2_bytes::message_record(&Message::new(RecordType::DATASPACE, &[1, 2, 3]), flags);
    let header = prefix.encode_header(&records);

    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&header).unwrap();
    assert_eq!(parsed.prefix(), prefix);
    assert_eq!(parsed.chunk0_size(), records.len().to_u64());
    let root = ObjectHeaderRootChunk::decode_prefix(&header, ())
        .unwrap()
        .into_value();
    assert_eq!(root.prefix().prefix(), prefix);
    let decoded: Vec<_> = root
        .frame()
        .records()
        .filter_map(|entry| entry.unwrap().record())
        .collect();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].body(), [1, 2, 3]);
}

#[test]
fn an_encoded_header_matches_the_bytes_of_an_independent_builder() {
    let message = Message::new(RecordType::DATATYPE, &[5, 6])
        .with_flags(test_util::object_header::MessageFlags::CONSTANT)
        .with_creation_order(17);
    let expected = v2_bytes::Header::new()
        .timestamps(v2_bytes::Timestamps {
            access: 1,
            modification: 2,
            change: 3,
            birth: 4,
        })
        .message(message.clone())
        .build();
    let prefix = ObjectHeaderPrefix {
        times: Some(TIMES),
        ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
    };
    let records = v2_bytes::message_records(&[message], v2_bytes::HeaderFlags::default());

    assert_eq!(prefix.encode_header(&records), expected);
}

#[rstest]
#[case::another_signature(0, b'X', FormatError::InvalidObjectHeaderSignature)]
#[case::version_1(4, 1, FormatError::InvalidObjectHeaderVersion(1))]
fn a_prefix_that_is_not_version_2_is_rejected(
    #[case] at: usize,
    #[case] byte: u8,
    #[case] expected: FormatError,
) {
    let mut header = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.encode_header(&[]);
    header[at] = byte;
    assert_eq!(
        ParsedObjectHeaderPrefix::parse_prefix(&header),
        Err(expected)
    );
}

#[rstest]
#[case::neither_block(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 0, 11)]
#[case::the_times(
    ObjectHeaderPrefix { times: Some(TIMES), ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS },
    v2_bytes::HeaderFlags::STORES_TIMES.0,
    11 + 16
)]
#[case::the_phase_change(
    ObjectHeaderPrefix { attribute_phase_change: Some(PHASE), ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS },
    v2_bytes::HeaderFlags::STORES_ATTRIBUTE_PHASE_CHANGE.0,
    11 + 4
)]
fn an_optional_block_sets_its_own_flag_bit(
    #[case] prefix: ObjectHeaderPrefix,
    #[case] flags: u8,
    #[case] header_len: usize,
) {
    let header = prefix.encode_header(&[]);
    assert_eq!((header[5], header.len()), (flags, header_len));
}

#[test]
fn root_chunk_with_prefix_validates_chunk_length_and_signature() {
    let records = v2_bytes::message_record(
        &Message::new(RecordType::DATASPACE, &[1, 2, 3]),
        v2_bytes::HeaderFlags::default(),
    );
    let header = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.encode_header(&records);
    let prefix = ParsedObjectHeaderPrefix::parse_prefix(&header).unwrap();

    let root = ObjectHeaderRootChunk::with_prefix(prefix, &header).unwrap();
    assert_eq!(root.frame().records_region(), records.as_slice());

    assert_eq!(
        ObjectHeaderRootChunk::with_prefix(prefix, &header[..header.len() - 1]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: header.len(),
            available: header.len() - 1,
        }
    );

    let mut extended = header.clone();
    extended.push(0);
    assert_eq!(
        ObjectHeaderRootChunk::with_prefix(prefix, &extended).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: header.len(),
            frame_len: extended.len(),
        }
    );

    let mut bad_sig = header;
    bad_sig[0] = b'X';
    assert_eq!(
        ObjectHeaderRootChunk::with_prefix(prefix, &bad_sig).unwrap_err(),
        FormatError::InvalidObjectHeaderSignature
    );
}

#[test]
fn root_chunk_encode_with_times_updates_timestamps_and_checksum_while_preserving_chunk_bytes() {
    let mut records = v2_bytes::message_record(
        &Message::new(RecordType::DATASPACE, &[1, 2, 3, 4]),
        v2_bytes::HeaderFlags::default(),
    );
    records.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
    let prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        times: Some(TIMES),
        attribute_phase_change: Some(PHASE),
    };
    let len = prefix.prefix_len(UintWidth::Two) + records.len() + CHECKSUM_LEN;
    let encoding = ObjectHeaderChunkEncoding::root_slice(prefix, UintWidth::Two, &records, len);
    let mut original = vec![0; encoding.encoded_len()];
    encoding.write_into_exact(&mut original);

    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&original).unwrap();
    let updated_times = TIMES.touched(999);
    let rewritten = root.encode_with_times(updated_times).unwrap();

    assert_eq!(rewritten.len(), original.len());
    assert_eq!(&rewritten[..FIXED_LEN], &original[..FIXED_LEN]);
    assert_eq!(
        &rewritten[FIXED_LEN + ObjectTimes::LEN..rewritten.len() - CHECKSUM_LEN],
        &original[FIXED_LEN + ObjectTimes::LEN..original.len() - CHECKSUM_LEN]
    );

    let (reparsed, consumed) = ObjectHeaderRootChunk::parse_prefix(&rewritten).unwrap();
    assert_eq!(consumed, rewritten.len());
    assert_eq!(reparsed.prefix().size_width(), UintWidth::Two);
    assert_eq!(
        reparsed.prefix().prefix(),
        ObjectHeaderPrefix {
            times: Some(updated_times),
            ..prefix
        }
    );
    assert_eq!(reparsed.frame().records_region(), records.as_slice());
}

#[test]
fn root_chunk_encode_with_times_rejects_prefix_without_timestamps() {
    let header = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.encode_header(&[]);
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&header).unwrap();

    let err = root.encode_with_times(TIMES).unwrap_err();
    let FormatError::Internal(reason) = err else {
        panic!("expected FormatError::Internal, got {err:?}");
    };
    assert_eq!(reason, "object header prefix does not store timestamps");
}

const TRACKED: MessageRecordLayout = MessageRecordLayout::from_header_flags(
    v2_bytes::HeaderFlags::TRACKS_CREATION_ORDER.0
        | v2_bytes::HeaderFlags::INDEXES_CREATION_ORDER.0,
);

const TIMES: ObjectTimes = ObjectTimes {
    access: 1,
    modification: 2,
    change: 3,
    birth: 4,
};

const PHASE: AttributePhaseChange = AttributePhaseChange {
    max_compact: 32,
    min_dense: 24,
};

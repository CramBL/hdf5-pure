use rstest::rstest;
use test_util::object_header::v1 as v1_bytes;
use test_util::object_header::{Message, MessageType};

use super::*;

#[rstest]
#[case::without_records(&[])]
#[case::with_records(&[Message::new(MessageType::DATATYPE, &[0x42; 8]), Message::nil(16)])]
fn a_version_1_prefix_ends_where_its_first_record_starts(#[case] messages: &[Message]) {
    let records = v1_bytes::message_records(messages);
    let header = v1_bytes::Header::new()
        .reference_count(3)
        .messages(messages.to_vec())
        .build();

    let (prefix, consumed) = ObjectHeaderV1Prefix::decode_prefix(&header, ())
        .unwrap()
        .into_parts();

    assert_eq!(consumed, header.len() - records.len());
    assert_eq!(consumed, v1_bytes::PREFIX);
    assert_eq!(usize::from(prefix.message_count()), messages.len());
    assert_eq!(prefix.reference_count(), 3);
}

#[test]
fn a_length_probe_consumes_the_fields_before_the_alignment_padding() {
    let records = v1_bytes::message_records(&[Message::new(MessageType::DATATYPE, &[0x42; 8])]);
    let header = v1_bytes::Header::new()
        .message(Message::new(MessageType::DATATYPE, &[0x42; 8]))
        .build();

    let (probe, consumed) = ObjectHeaderV1LengthProbe::decode_prefix(&header, ())
        .unwrap()
        .into_parts();

    assert_eq!(consumed, OBJECT_HEADER_V1_PROBE_LEN);
    assert_eq!(probe.chunk_len(), header.len().to_u64());
    assert_eq!(header.len() - records.len(), PREFIX_LEN);
    let exact =
        ObjectHeaderV1LengthProbe::decode_frame(&header[..OBJECT_HEADER_V1_PROBE_LEN], ()).unwrap();
    assert_eq!(exact.chunk_len(), header.len().to_u64());
}

#[rstest]
#[case::without_padding(12)]
#[case::inside_the_padding(15)]
fn a_length_probe_succeeds_where_the_complete_prefix_is_truncated(#[case] available: usize) {
    let header = v1_bytes::Header::new().build();

    assert_eq!(
        ObjectHeaderV1LengthProbe::decode_prefix(&header[..available], ())
            .unwrap()
            .consumed(),
        OBJECT_HEADER_V1_PROBE_LEN
    );
    assert_eq!(
        ObjectHeaderV1Prefix::decode_prefix(&header[..available], ()).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: PREFIX_LEN,
            available,
        }
    );
}

#[rstest]
#[case::empty(0)]
#[case::before_the_reserved_byte(1)]
#[case::before_the_message_count(2)]
#[case::before_the_reference_count(4)]
#[case::before_the_header_size(8)]
#[case::inside_the_header_size(11)]
fn a_version_1_prefix_truncated_before_its_padding_is_unexpected_eof(#[case] available: usize) {
    let header = v1_bytes::Header::new().build();
    let expected = FormatError::UnexpectedEof {
        expected: OBJECT_HEADER_V1_PROBE_LEN,
        available,
    };

    assert_eq!(
        ObjectHeaderV1LengthProbe::decode_prefix(&header[..available], ()).unwrap_err(),
        expected
    );
    assert_eq!(
        ObjectHeaderV1Prefix::decode_prefix(&header[..available], ()).unwrap_err(),
        expected
    );
}

#[test]
fn a_version_1_prefix_rejects_another_version_before_its_padding() {
    let mut header = v1_bytes::Header::new().build();
    header[0] = 2;

    assert_eq!(
        ObjectHeaderV1Prefix::decode_prefix(&header[..OBJECT_HEADER_V1_PROBE_LEN], ()).unwrap_err(),
        FormatError::InvalidObjectHeaderVersion(2)
    );
}

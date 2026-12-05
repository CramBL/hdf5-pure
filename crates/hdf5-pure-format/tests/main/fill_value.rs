use hdf5_pure_format::__private::write::{self, HeaderMessage};
use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, BorrowedBody, DecodeFrame, DecodePrefix, Encode, FillValueView,
    FormatWidths, MessageFlags, MessageRecordLayout, ObjectHeader, ObjectHeaderVersion,
};
use hdf5_pure_format::{FillTime, FormatError, MessageType};
use rstest::rstest;
use test_util::object_header::{Message, MessageType as RecordType, v1, v2};

#[rstest]
#[case::legacy_empty(
    MessageType::FILL_VALUE_OLD,
    &[0u8, 0, 0, 0],
    4,
    FillTime::IfSet,
    None
)]
#[case::legacy_non_empty(
    MessageType::FILL_VALUE_OLD,
    &[4u8, 0, 0, 0, 10, 20, 30, 40],
    8,
    FillTime::IfSet,
    Some(&[10u8, 20, 30, 40][..])
)]
#[case::v1_undefined_with_payload(
    MessageType::FILL_VALUE,
    &[1u8, 2, 2, 0, 4, 0, 0, 0, 1, 2, 3, 4],
    12,
    FillTime::IfSet,
    None
)]
#[case::v1_defined_empty(
    MessageType::FILL_VALUE,
    &[1u8, 2, 2, 1, 0, 0, 0, 0],
    8,
    FillTime::IfSet,
    None
)]
#[case::v1_defined_non_empty(
    MessageType::FILL_VALUE,
    &[1u8, 2, 1, 1, 2, 0, 0, 0, 0xed, 0xfe],
    10,
    FillTime::Never,
    Some(&[0xed, 0xfe][..])
)]
#[case::v2_undefined(
    MessageType::FILL_VALUE,
    &[2u8, 2, 2, 0],
    4,
    FillTime::IfSet,
    None
)]
#[case::v2_defined_empty(
    MessageType::FILL_VALUE,
    &[2u8, 2, 2, 1, 0, 0, 0, 0],
    8,
    FillTime::IfSet,
    None
)]
#[case::v2_defined_non_empty(
    MessageType::FILL_VALUE,
    &[2u8, 2, 0, 1, 4, 0, 0, 0, 0xf9, 0xff, 0xff, 0xff],
    12,
    FillTime::Alloc,
    Some(&[0xf9, 0xff, 0xff, 0xff][..])
)]
#[case::v3_default_undefined(
    MessageType::FILL_VALUE,
    &[3u8, 0x0a],
    2,
    FillTime::IfSet,
    None
)]
#[case::v3_explicit_undefined(
    MessageType::FILL_VALUE,
    &[3u8, 0x1a],
    2,
    FillTime::IfSet,
    None
)]
#[case::v3_defined_empty(
    MessageType::FILL_VALUE,
    &[3u8, 0x2a, 0, 0, 0, 0],
    6,
    FillTime::IfSet,
    None
)]
#[case::v3_defined_non_empty(
    MessageType::FILL_VALUE,
    &[3u8, 0x26, 4, 0, 0, 0, 5, 6, 7, 8],
    10,
    FillTime::Never,
    Some(&[5, 6, 7, 8][..])
)]
fn decode_prefix_reports_exact_consumed_length_before_trailing_bytes(
    #[case] msg_type: MessageType,
    #[case] encoded: &[u8],
    #[case] expected_consumed: usize,
    #[case] expected_fill_time: FillTime,
    #[case] expected_value: Option<&[u8]>,
) {
    assert_eq!(encoded.len(), expected_consumed);
    let with_tail = [encoded, &[0xde, 0xad, 0xbe, 0xef]].concat();

    let (view, consumed) = FillValueView::decode_prefix(&with_tail, msg_type)
        .unwrap()
        .into_parts();
    assert_eq!(consumed, expected_consumed);
    assert_eq!(view.fill_time(), expected_fill_time);
    assert_eq!(view.value(), expected_value);

    let frame = FillValueView::decode_frame(encoded, msg_type).unwrap();
    assert_eq!(frame, view);
}

#[rstest]
#[case::legacy_nonzero_tail(MessageType::FILL_VALUE_OLD, &[4u8, 0, 0, 0, 1, 2, 3, 4], &[0xa5])]
#[case::legacy_zero_tail(MessageType::FILL_VALUE_OLD, &[0u8, 0, 0, 0], &[0, 0])]
#[case::v1_undefined_zero_tail(
    MessageType::FILL_VALUE,
    &[1u8, 2, 2, 0, 4, 0, 0, 0, 1, 2, 3, 4],
    &[0]
)]
#[case::v2_undefined_zero_tail(MessageType::FILL_VALUE, &[2u8, 2, 2, 0], &[0, 0, 0, 0])]
#[case::v2_defined_nonzero_tail(
    MessageType::FILL_VALUE,
    &[2u8, 2, 2, 1, 2, 0, 0, 0, 0xaa, 0xbb],
    &[0xcc]
)]
#[case::v3_undefined_zero_tail(MessageType::FILL_VALUE, &[3u8, 0x0a], &[0])]
#[case::v3_defined_nonzero_tail(
    MessageType::FILL_VALUE,
    &[3u8, 0x2a, 2, 0, 0, 0, 0xaa, 0xbb],
    &[0x00, 0xff]
)]
fn decode_frame_rejects_trailing_bytes(
    #[case] msg_type: MessageType,
    #[case] encoded: &[u8],
    #[case] tail: &[u8],
) {
    let with_tail = [encoded, tail].concat();
    assert_eq!(
        FillValueView::decode_frame(&with_tail, msg_type),
        Err(FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        })
    );
}

#[rstest]
#[case::v1_header_with_v2_undefined(
    ObjectHeaderVersion::One,
    MessageType::FILL_VALUE,
    &[2u8, 2, 2, 0],
    &[0, 0, 0, 0]
)]
#[case::v1_header_with_v3_defined(
    ObjectHeaderVersion::One,
    MessageType::FILL_VALUE,
    &[3u8, 0x2a, 2, 0, 0, 0, 0x11, 0x22],
    &[0xa5, 0xb6, 0xc7, 0xd8, 0, 0, 0, 0]
)]
#[case::v2_header_with_v1_undefined_payload(
    ObjectHeaderVersion::Two,
    MessageType::FILL_VALUE,
    &[1u8, 2, 2, 0, 4, 0, 0, 0, 9, 8, 7, 6],
    &[0xee, 0xff]
)]
#[case::v2_header_with_legacy(
    ObjectHeaderVersion::Two,
    MessageType::FILL_VALUE_OLD,
    &[4u8, 0, 0, 0, 1, 2, 3, 4],
    &[0, 0, 0]
)]
fn borrowed_body_decode_retains_tail_for_object_header_record(
    #[case] version: ObjectHeaderVersion,
    #[case] msg_type: MessageType,
    #[case] encoded: &[u8],
    #[case] tail: &[u8],
) {
    let allocated = [encoded, tail].concat();
    let record_type = match msg_type {
        MessageType::FILL_VALUE_OLD => RecordType::FILL_VALUE_OLD,
        MessageType::FILL_VALUE => RecordType::FILL_VALUE,
        other => panic!("unexpected fill value message type {other:?}"),
    };
    let header_bytes = match version {
        ObjectHeaderVersion::One => v1::Header::new()
            .message(Message::new(record_type, &allocated))
            .build(),
        ObjectHeaderVersion::Two => v2::Header::new()
            .message(Message::new(record_type, &allocated))
            .build(),
    };
    let header =
        ObjectHeader::parse(&header_bytes, AccessMode::ReadOnly, 0, FormatWidths::EIGHT).unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == msg_type)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let decoded = body.decode::<FillValueView<'_>>(msg_type).unwrap();
    assert_eq!(
        *decoded.value(),
        FillValueView::decode_frame(encoded, msg_type).unwrap()
    );
    assert_eq!(decoded.consumed(), encoded.len());
    assert_eq!(decoded.tail(), tail);
    assert_eq!(decoded.tail_range(), encoded.len()..allocated.len());
}

#[test]
fn borrowed_body_decode_enforces_exact_framing_for_exact_object() {
    let encoded = [3u8, 0x2a, 4, 0, 0, 0, 1, 2, 3, 4];
    let exact = BorrowedBody::exact_object(&encoded)
        .decode::<FillValueView<'_>>(MessageType::FILL_VALUE)
        .unwrap();
    assert_eq!(exact.consumed(), encoded.len());
    assert_eq!(exact.tail(), &[]);
    assert_eq!(exact.value().fill_time(), FillTime::IfSet);
    assert_eq!(exact.value().value(), Some(&[1, 2, 3, 4][..]));

    let with_tail = [encoded.as_slice(), &[0]].concat();
    assert_eq!(
        BorrowedBody::exact_object(&with_tail).decode::<FillValueView<'_>>(MessageType::FILL_VALUE),
        Err(FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        })
    );
}

#[rstest]
#[case::alloc_absent(FillTime::Alloc, None, &[3u8, 0x02], None)]
#[case::alloc_empty(FillTime::Alloc, Some(&[][..]), &[3u8, 0x22, 0, 0, 0, 0], None)]
#[case::alloc_defined(
    FillTime::Alloc,
    Some(&[1u8, 2, 3, 4][..]),
    &[3u8, 0x22, 4, 0, 0, 0, 1, 2, 3, 4],
    Some(&[1u8, 2, 3, 4][..])
)]
#[case::never_absent(FillTime::Never, None, &[3u8, 0x06], None)]
#[case::never_defined(
    FillTime::Never,
    Some(&[0xf9u8, 0xff, 0xff, 0xff][..]),
    &[3u8, 0x26, 4, 0, 0, 0, 0xf9, 0xff, 0xff, 0xff],
    Some(&[0xf9u8, 0xff, 0xff, 0xff][..])
)]
#[case::if_set_absent(FillTime::IfSet, None, &[3u8, 0x0a], None)]
#[case::if_set_defined(
    FillTime::IfSet,
    Some(&[0xaa, 0xbb][..]),
    &[3u8, 0x2a, 2, 0, 0, 0, 0xaa, 0xbb],
    Some(&[0xaa, 0xbb][..])
)]
fn write_fill_value_encodes_v3_bytes_and_round_trips_through_decode_frame(
    #[case] fill_time: FillTime,
    #[case] value: Option<&[u8]>,
    #[case] expected: &[u8],
    #[case] decoded_value: Option<&[u8]>,
) {
    let encoder = write::FillValue::new(fill_time, value).unwrap();
    assert_eq!(encoder.encoded_len(), expected.len());
    assert_eq!(encoder.to_bytes().unwrap(), expected);

    let mut output = vec![0xa5; expected.len() + 2];
    assert_eq!(encoder.encode_into(&mut output), Ok(expected.len()));
    assert_eq!(&output[..expected.len()], expected);
    assert_eq!(&output[expected.len()..], &[0xa5, 0xa5]);

    let decoded =
        FillValueView::decode_frame(&output[..expected.len()], MessageType::FILL_VALUE).unwrap();
    assert_eq!(decoded.fill_time(), fill_time);
    assert_eq!(decoded.value(), decoded_value);
}

#[rstest]
#[case::absent(FillTime::IfSet, None)]
#[case::defined(FillTime::Alloc, Some(&[1u8, 2, 3, 4][..]))]
fn write_fill_value_leaves_short_output_unchanged_on_unexpected_eof(
    #[case] fill_time: FillTime,
    #[case] value: Option<&[u8]>,
) {
    let encoder = write::FillValue::new(fill_time, value).unwrap();
    let expected = encoder.encoded_len();
    let mut output = vec![0x5a; expected - 1];

    let err = encoder.encode_into(&mut output).unwrap_err();
    assert_eq!(
        FormatError::from(err),
        FormatError::UnexpectedEof {
            expected,
            available: expected - 1,
        }
    );
    assert_eq!(output, vec![0x5a; expected - 1]);
}

#[rstest]
#[case::absent(FillTime::IfSet, None)]
#[case::defined(FillTime::Never, Some(&[0x11u8, 0x22, 0x33, 0x44][..]))]
fn header_message_composes_write_fill_value_as_fill_value_message_type(
    #[case] fill_time: FillTime,
    #[case] value: Option<&[u8]>,
) {
    let body = write::FillValue::new(fill_time, value).unwrap();
    let record_layout = MessageRecordLayout::PLAIN;
    let by_ref = HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, &body).unwrap();
    let by_val = HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, body).unwrap();
    let expected_len = record_layout.prefix_len() + body.encoded_len();
    assert_eq!(by_ref.encoded_size(), expected_len);
    assert_eq!(by_val.encoded_size(), expected_len);

    let mut short = vec![0xa5; expected_len - 1];
    assert_eq!(
        by_ref.write_into(&mut short),
        Err(FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        })
    );
    assert_eq!(short, vec![0xa5; expected_len - 1]);

    let mut output = vec![0x5a; expected_len + 1];
    assert_eq!(by_ref.write_into(&mut output), Ok(expected_len));
    assert_eq!(output[expected_len], 0x5a);
    assert_eq!(by_val.to_bytes().unwrap(), output[..expected_len]);

    let parsed = record_layout
        .next_message(&output[..expected_len], 0)
        .unwrap()
        .unwrap();
    assert_eq!(parsed.msg_type(), MessageType::FILL_VALUE);
    assert_eq!(parsed.flags(), MessageFlags::CONSTANT);
    assert_eq!(parsed.body(), body.to_bytes().unwrap());
    assert_eq!(
        FillValueView::decode_frame(parsed.body(), MessageType::FILL_VALUE).unwrap(),
        FillValueView::new(fill_time, value)
    );
}

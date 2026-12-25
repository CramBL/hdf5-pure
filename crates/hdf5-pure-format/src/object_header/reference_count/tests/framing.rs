use rstest::rstest;
use test_util::object_header::Message;

use crate::bytes::UnexpectedEof;
use crate::codec::{self, Encode as _, ExactError};
use crate::object_header::{ObjectReferenceCountIssue, ObjectReferenceCountMessage};

#[rstest]
#[case::zero(0, [0, 0, 0, 0, 0])]
#[case::one(1, [0, 1, 0, 0, 0])]
#[case::ordinary(0x1234_5678, [0, 0x78, 0x56, 0x34, 0x12])]
#[case::maximum(u32::MAX, [0, 0xFF, 0xFF, 0xFF, 0xFF])]
fn count_message_framing_matches_known_bytes(#[case] count: u32, #[case] bytes: [u8; 5]) {
    let message = ObjectReferenceCountMessage::new(count);
    let mut encoded = [0xA5; 6];
    assert_eq!(message.encoded_len(), bytes.len());
    assert_eq!(message.encode_into(&mut encoded).unwrap(), bytes.len());
    assert_eq!(&encoded[..5], &bytes);
    assert_eq!(encoded[5], 0xA5);
    assert_eq!(Message::reference_count(count).data, bytes);
    assert_eq!(
        codec::decode_exact::<ObjectReferenceCountMessage>(&bytes, ())
            .unwrap()
            .count(),
        count
    );
}

#[rstest]
#[case::empty(0)]
#[case::short(4)]
fn count_message_encode_rejects_short_buffer(#[case] len: usize) {
    let mut output = vec![0xA5; len];
    assert_eq!(
        ObjectReferenceCountMessage::new(7).encode_into(&mut output),
        Err(UnexpectedEof::new(5, len))
    );
    assert_eq!(output, vec![0xA5; len]);
}

#[rstest]
#[case::exact(&[])]
#[case::one_byte_of_padding(&[0xA7])]
#[case::three_bytes_of_padding(&[0xA7, 0x59, 0x31])]
fn a_count_message_prefix_consumes_its_version_and_count(#[case] tail: &[u8]) {
    let mut body = Message::reference_count(7).data;
    body.extend_from_slice(tail);

    let (message, consumed) = ObjectReferenceCountMessage::parse_prefix(&body).unwrap();

    assert_eq!(message, ObjectReferenceCountMessage::new(7));
    assert_eq!(consumed, 5);
}

#[rstest]
#[case::empty(&[], ObjectReferenceCountIssue::BodyLength(0))]
#[case::version_only(&[0], ObjectReferenceCountIssue::BodyLength(1))]
#[case::short(&[0, 7, 0, 0], ObjectReferenceCountIssue::BodyLength(4))]
#[case::version(&[1, 7, 0, 0, 0], ObjectReferenceCountIssue::MessageVersion(1))]
#[case::version_before_length(&[1], ObjectReferenceCountIssue::MessageVersion(1))]
fn count_message_framing_reports_unsupported_bodies(
    #[case] bytes: &[u8],
    #[case] expected: ObjectReferenceCountIssue,
) {
    assert_eq!(
        ObjectReferenceCountMessage::parse_prefix(bytes).unwrap_err(),
        expected
    );
    assert_eq!(
        codec::decode_exact::<ObjectReferenceCountMessage>(bytes, ()).unwrap_err(),
        ExactError::Decode(expected)
    );
}

#[test]
fn an_exact_count_message_rejects_trailing_bytes() {
    let mut body = Message::reference_count(7).data;
    body.extend_from_slice(&[0, 0, 0]);

    assert_eq!(
        codec::decode_exact::<ObjectReferenceCountMessage>(&body, ()).unwrap_err(),
        ExactError::TrailingBytes {
            consumed: 5,
            frame_len: 8
        }
    );
}

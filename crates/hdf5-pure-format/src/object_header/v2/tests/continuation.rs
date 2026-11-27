use rstest::rstest;
use test_util::object_header::Message;
use test_util::widths::Widths;

use super::*;
use crate::codec::{self, ExactError};

#[rstest]
#[case::empty(0)]
#[case::inside_the_address(3)]
#[case::before_the_length(4)]
#[case::inside_the_length(11)]
fn an_exact_continuation_rejects_a_truncated_body(#[case] available: usize) {
    let body = Message::continuation(0x800, 0x40, Widths::new(4, 8)).data;

    assert_eq!(
        codec::decode_exact::<ObjectHeaderContinuation>(
            &body[..available],
            FormatWidths::from_sizes(4, 8).unwrap()
        )
        .unwrap_err(),
        ExactError::Decode(FormatError::UnexpectedEof {
            expected: 12,
            available,
        })
    );
}

#[test]
fn an_exact_continuation_rejects_trailing_bytes() {
    let mut body = Message::continuation(0x800, 0x40, Widths::FOUR).data;
    body.extend_from_slice(&[0; 8]);

    let error = codec::decode_exact::<ObjectHeaderContinuation>(
        &body,
        FormatWidths::from_sizes(4, 4).unwrap(),
    )
    .unwrap_err();

    assert_eq!(
        error,
        ExactError::TrailingBytes {
            consumed: 8,
            frame_len: 16
        }
    );
    assert_eq!(
        FormatError::from(error),
        FormatError::TrailingMetadataBytes {
            consumed: 8,
            frame_len: 16
        }
    );
}

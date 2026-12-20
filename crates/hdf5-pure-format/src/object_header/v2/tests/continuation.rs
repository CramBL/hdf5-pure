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

#[rstest]
#[case::two_two(2, 2, 0x1234, 0x00ff)]
#[case::four_four(4, 4, 0x1234_5678, 0x0001_0000)]
#[case::four_eight(4, 8, 0x1234_5678, 0x0001_0000_0000)]
#[case::eight_eight(8, 8, 0x0012_3456_789a_bcde, 0x0002_0000_0000)]
fn continuation_new_round_trips_through_encode_and_decode(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] address: u64,
    #[case] length: u64,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let continuation =
        ObjectHeaderContinuation::new(RelativeAddress::new(address), length, widths).unwrap();
    let mut bytes = vec![0; ObjectHeaderContinuation::body_len(widths)];
    continuation.encode_body_into(widths, &mut bytes);
    let decoded = codec::decode_exact::<ObjectHeaderContinuation>(&bytes, widths).unwrap();
    assert_eq!(decoded, continuation);
}

#[test]
fn continuation_new_rejects_undefined_and_out_of_range_fields() {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    assert_eq!(
        ObjectHeaderContinuation::new(RelativeAddress::new(0xffff), 16, widths).unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: 0xffff,
            offset_size: 2,
        }
    );
    assert_eq!(
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1_0000), 16, widths).unwrap_err(),
        FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        }
    );
    assert_eq!(
        ObjectHeaderContinuation::new(RelativeAddress::new(0x100), 0x1_0000, widths).unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        }
    );
}

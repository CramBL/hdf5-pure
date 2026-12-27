use hdf5_pure_format::__private::write::HeaderMessage;
use hdf5_pure_format::__private::{
    BorrowedBody, Encode as _, FormatWidths, MessageFlags, MessageRecordLayout,
    ObjectHeaderContinuation,
};
use hdf5_pure_format::{FormatError, MessageType};
use rstest::rstest;
use test_util::bytes;
use test_util::object_header::Message;
use test_util::widths::Widths;

#[test]
fn parser_reports_continuation_truncation_before_checking_the_address() {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let message = Message::undefined_continuation(0x3456, Widths::TWO);
    bytes::assert_truncated_prefixes(
        &message.data,
        |prefix| {
            ObjectHeaderContinuation::decode(BorrowedBody::exact_object(prefix), widths)
                .map(|body| *body.value())
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: 4,
                    available,
                },
                "prefix length {available}"
            );
        },
    );
}

#[test]
fn a_complete_continuation_with_an_undefined_address_is_rejected() {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let message = Message::undefined_continuation(0x3456, Widths::TWO);
    assert_eq!(
        ObjectHeaderContinuation::decode(BorrowedBody::exact_object(&message.data), widths),
        Err(FormatError::UndefinedContinuationAddress)
    );
}

#[rstest]
#[case::two_byte_address(2, 0x1234)]
#[case::four_byte_address(4, 0x1234_5678)]
#[case::eight_byte_address(8, 0x1234_5678_9abc_def0)]
fn parser_reads_continuation_address_and_length_at_their_selected_widths(
    #[case] offset_size: u8,
    #[case] address: u64,
    #[values((2, 0x2345), (4, 0x2345_6789), (8, 0x2345_6789_abcd_ef01))] length: (u8, u64),
) {
    let (length_size, length) = length;
    let widths = Widths::new(usize::from(offset_size), usize::from(length_size));
    let message = Message::continuation(address, length, widths);
    let continuation = ObjectHeaderContinuation::decode(
        BorrowedBody::exact_object(&message.data),
        FormatWidths::from_sizes(offset_size, length_size).unwrap(),
    )
    .unwrap();

    assert_eq!(continuation.value().address().get(), address);
    assert_eq!(continuation.value().length(), length);
    assert_eq!(continuation.consumed(), message.data.len());
}

#[test]
fn a_record_retains_the_bytes_after_a_continuation_as_its_tail() {
    let mut message = Message::continuation(0, 0x489a_bcde, Widths::new(2, 4));
    message.data.extend_from_slice(&[0xa5, 0x5a, 0x37]);
    let layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    let record = HeaderMessage::raw(
        layout,
        MessageFlags::NONE,
        0,
        MessageType::OBJECT_HEADER_CONTINUATION,
        &message.data,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let record = layout.next_message(&record, 0).unwrap().unwrap();

    let continuation = ObjectHeaderContinuation::decode(
        record.body_with_origin(),
        FormatWidths::from_sizes(2, 4).unwrap(),
    )
    .unwrap();

    assert_eq!(continuation.value().address().get(), 0);
    assert_eq!(continuation.value().length(), 0x489a_bcde);
    assert_eq!(continuation.consumed(), 6);
    assert_eq!(continuation.tail(), [0xa5, 0x5a, 0x37]);
}

#[test]
fn an_exact_continuation_rejects_the_bytes_after_it() {
    let mut message = Message::continuation(0, 0x489a_bcde, Widths::new(2, 4));
    message.data.extend_from_slice(&[0xa5, 0x5a, 0x37]);

    assert_eq!(
        ObjectHeaderContinuation::decode(
            BorrowedBody::exact_object(&message.data),
            FormatWidths::from_sizes(2, 4).unwrap(),
        ),
        Err(FormatError::TrailingMetadataBytes {
            consumed: 6,
            frame_len: 9,
        })
    );
}

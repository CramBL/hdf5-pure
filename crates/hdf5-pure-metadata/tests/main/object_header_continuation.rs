use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_format::__private::{AccessMode, FormatWidths};
use hdf5_pure_format::FormatError;
use hdf5_pure_metadata::__private::object_header;
use rstest::rstest;
use test_util::object_header::Message;
use test_util::object_header::v2::Header;
use test_util::widths::Widths;

#[rstest]
#[case::empty(0)]
#[case::undefined_address_without_length(2)]
#[case::partial_length(3)]
fn parser_reports_continuation_truncation_before_checking_the_address(#[case] available: usize) {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let mut message = Message::undefined_continuation(0x3456, Widths::new(2, 2));
    message.data.truncate(available);
    let expected = FormatError::UnexpectedEof {
        expected: 4,
        available,
    };

    assert_header_error(message, widths, expected);
}

#[test]
fn a_complete_continuation_with_an_undefined_address_is_rejected() {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let message = Message::undefined_continuation(0x3456, Widths::new(2, 2));
    assert_header_error(message, widths, FormatError::UndefinedContinuationAddress);
}

fn assert_header_error(message: Message, widths: FormatWidths, expected: FormatError) {
    let header = Header::new().message(message).build();
    assert_eq!(
        object_header::parse(&header, AccessMode::ReadOnly, 0, widths).unwrap_err(),
        expected
    );
    assert_eq!(
        object_header::parse_from_source(
            header.as_slice(),
            AccessMode::ReadOnly,
            0,
            widths,
            BaseAddress::ZERO,
        )
        .unwrap_err(),
        expected
    );
}

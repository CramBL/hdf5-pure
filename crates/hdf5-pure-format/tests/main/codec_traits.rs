use hdf5_pure_core::{FormatError, OffsetWidth};
use hdf5_pure_format::__private::{
    DecodeFrame as _, DecodePrefix as _, Encode as _, LinkInfoMessage, LinkMessageView,
    LinkWireError, Parsed,
};
use test_util::link_info::{Body, CreationIndex, Width};
use test_util::link_message::HardLink;
use test_util::widths::Widths;

#[test]
fn a_link_prefix_reports_the_bytes_it_consumes_before_trailing_input() {
    let link = hard_link();
    let input = [link.as_slice(), b"tail"].concat();
    let (view, consumed) = LinkMessageView::decode_prefix(&input, OffsetWidth::Two)
        .unwrap()
        .into_parts();
    assert_eq!(consumed, link.len());
    assert_eq!(
        view,
        LinkMessageView::decode_frame(&link, OffsetWidth::Two).unwrap()
    );
}

#[test]
fn projecting_a_parsed_link_preserves_its_consumed_extent() {
    let link = hard_link();
    let input = [link.as_slice(), b"tail"].concat();
    let parsed: Parsed<LinkMessageView<'_>> =
        LinkMessageView::decode_prefix(&input, OffsetWidth::Two).unwrap();
    let name = parsed
        .map(|view| view.name_bytes())
        .try_map(core::str::from_utf8)
        .unwrap();
    assert_eq!(name.value(), &"x");
    assert_eq!(name.consumed(), link.len());
    assert_eq!(name.into_value(), "x");
}

#[test]
fn a_link_frame_rejects_bytes_after_the_message() {
    let input = [hard_link().as_slice(), b"tail"].concat();
    assert_eq!(
        LinkMessageView::decode_frame(&input, OffsetWidth::Two).unwrap_err(),
        LinkWireError::TrailingBytes
    );
}

#[test]
fn encoding_link_info_returns_its_length_and_keeps_the_output_suffix() {
    let expected = compact_link_info();
    let message = LinkInfoMessage::compact(OffsetWidth::Two, None, false);
    let mut output = vec![0xa5; expected.len() + 1];
    assert_eq!(message.encoded_len(), expected.len());
    assert_eq!(message.encode_into(&mut output), Ok(expected.len()));
    assert_eq!(output, [expected.as_slice(), &[0xa5]].concat());
}

#[test]
fn encoding_link_info_into_a_short_output_leaves_it_unchanged() {
    let expected = compact_link_info();
    let message = LinkInfoMessage::compact(OffsetWidth::Two, None, false);
    let mut output = vec![0xa5; expected.len() - 1];
    let err = message.encode_into(&mut output).unwrap_err();
    assert_eq!(
        FormatError::from(err),
        FormatError::UnexpectedEof {
            expected: expected.len(),
            available: expected.len() - 1
        }
    );
    assert_eq!(output, vec![0xa5; expected.len() - 1]);
}

fn hard_link() -> Vec<u8> {
    HardLink::new("x", 0x1234).build(Widths::new(2, 8))
}

fn compact_link_info() -> Vec<u8> {
    Body::new(Width::Two, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build()
}

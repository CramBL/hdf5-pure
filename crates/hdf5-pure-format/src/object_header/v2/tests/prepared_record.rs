use alloc::vec;
use core::cell::Cell;

use super::*;
use crate::address::{StoredAddress, StoredAddressExt};
use crate::codec::DecodeFrame;
use crate::data_layout::{
    ChunkIndexV4, ChunkedLayoutFlags, DecodedDataLayout, FilteredSingleChunk, LayoutVersion,
    PreparedDataLayout,
};
use crate::width::FormatWidths;

#[test]
fn a_short_destination_keeps_the_encoder_from_writing() {
    let seen_len = Cell::new(None);
    let record = failing_record(&seen_len);
    let mut output = [0x5a; 7];
    assert_eq!(
        record.write_into(&mut output),
        Err(FormatError::UnexpectedEof {
            expected: 8,
            available: 7
        })
    );
    assert_eq!(seen_len.get(), None);
    assert_eq!(output, [0x5a; 7]);
}

#[test]
fn a_body_error_leaves_the_complete_destination_unchanged() {
    let seen_len = Cell::new(None);
    let record = failing_record(&seen_len);
    let mut output = [0x5a; 13];
    assert_eq!(record.write_into(&mut output[1..]), Err(INJECTED_ERROR));
    assert_eq!(seen_len.get(), Some(2));
    assert_eq!(output, [0x5a; 13]);
}

#[test]
fn a_body_error_restores_the_original_append_length_and_bytes() {
    let seen_len = Cell::new(None);
    let record = failing_record(&seen_len);
    let mut output = vec![0x5a, 0x4b, 0x3c];
    assert_eq!(record.append_to(&mut output), Err(INJECTED_ERROR));
    assert_eq!(seen_len.get(), Some(2));
    assert_eq!(output, [0x5a, 0x4b, 0x3c]);
}

#[test]
fn prepare_record_writes_prepared_data_layout_into_bounded_slice() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let layouts = [
        PreparedDataLayout::compact(LayoutVersion::Four, &[0x11, 0x22, 0x33]).unwrap(),
        PreparedDataLayout::contiguous(
            LayoutVersion::Three,
            Some(StoredAddress::new(0x1000)),
            256,
            widths,
        )
        .unwrap(),
        PreparedDataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[8, 16],
            4,
            ChunkIndexV4::SingleChunk {
                filtered: Some(FilteredSingleChunk {
                    filtered_size: 128,
                    filter_mask: 1,
                }),
                address: Some(StoredAddress::new(0x2000)),
            },
            widths,
        )
        .unwrap(),
    ];
    let record_layout = MessageRecordLayout::PLAIN;
    for layout in layouts {
        let by_ref = record_layout
            .prepare_record(MessageFlags::CONSTANT, 0, &layout)
            .unwrap();
        let expected_len = by_ref.encoded_size();
        assert_eq!(
            expected_len,
            record_layout.prefix_len() + layout.encoded_len()
        );

        let mut short = vec![0xa5; expected_len - 1];
        assert_eq!(
            by_ref.write_into(&mut short),
            Err(FormatError::UnexpectedEof {
                expected: expected_len,
                available: expected_len - 1,
            })
        );
        assert!(short.iter().all(|&byte| byte == 0xa5));

        let mut output = vec![0x5a; expected_len + 1];
        assert_eq!(by_ref.write_into(&mut output), Ok(expected_len));
        assert_eq!(output[expected_len], 0x5a);

        let parsed = record_layout
            .next_message(&output[..expected_len], 0)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.msg_type(), MessageType::DATA_LAYOUT);
        assert_eq!(parsed.flags(), MessageFlags::CONSTANT);
        assert_eq!(parsed.body(), layout.to_bytes().as_slice());
        assert_eq!(
            DecodedDataLayout::decode_frame(parsed.body(), widths).unwrap(),
            DecodedDataLayout::decode_frame(&layout.to_bytes(), widths).unwrap()
        );

        let by_value = record_layout
            .prepare_record(MessageFlags::CONSTANT, 0, layout)
            .unwrap();
        assert_eq!(by_value.to_bytes().unwrap(), &output[..expected_len]);
    }
}

fn failing_record(seen_len: &Cell<Option<usize>>) -> PreparedMessageRecord<FailingBody<'_>> {
    let layout = MessageRecordLayout::from_header_flags(TRACKED);
    layout
        .prepare_record(MessageFlags::CONSTANT, 0x1234, FailingBody(seen_len))
        .unwrap()
}

struct FailingBody<'a>(&'a Cell<Option<usize>>);

impl MessageBody for FailingBody<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::GROUP_INFO;
}

impl Encode for FailingBody<'_> {
    type Error = FormatError;

    fn encoded_len(&self) -> usize {
        2
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.0.set(Some(output.len()));
        Err(INJECTED_ERROR)
    }
}

impl Sealed for FailingBody<'_> {}

const TRACKED: u8 = test_util::object_header::v2::HeaderFlags::TRACKS_CREATION_ORDER.0;
const INJECTED_ERROR: FormatError = FormatError::InvalidGroupInfoVersion(u8::MAX);

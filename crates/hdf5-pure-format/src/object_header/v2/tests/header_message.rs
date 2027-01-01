use alloc::vec;
use core::cell::Cell;

use super::*;
use crate::Dataspace;
use crate::Datatype;
use crate::address::RelativeAddress;
use crate::attribute_message::AttributeMessage;
use crate::attribute_message::write::AttributeBody;
use crate::codec::DecodeFrame as _;
use crate::data_layout::{
    ChunkIndexV4, ChunkedLayoutFlags, FilteredSingleChunk, LayoutVersion, read, write,
};
use crate::shared_message::DatatypeLocation;
use crate::shared_message::write::SharedReference;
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
fn message_writes_data_layout_into_bounded_slice() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let layouts = [
        write::DataLayout::compact(LayoutVersion::Four, &[0x11, 0x22, 0x33]).unwrap(),
        write::DataLayout::contiguous(
            LayoutVersion::Three,
            Some(RelativeAddress::new(0x1000)),
            256,
            widths,
        )
        .unwrap(),
        write::DataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[8, 16],
            4,
            ChunkIndexV4::SingleChunk {
                filtered: Some(FilteredSingleChunk {
                    filtered_size: 128,
                    filter_mask: 1,
                }),
                address: Some(RelativeAddress::new(0x2000)),
            },
            widths,
        )
        .unwrap(),
    ];
    let record_layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    for layout in layouts {
        let by_ref = HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, &layout).unwrap();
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
        assert_eq!(parsed.body(), layout.to_bytes().unwrap().as_slice());
        assert_eq!(
            read::DataLayout::decode_frame(parsed.body(), widths).unwrap(),
            read::DataLayout::decode_frame(&layout.to_bytes().unwrap(), widths).unwrap()
        );

        let by_value =
            HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, layout).unwrap();
        assert_eq!(by_value.to_bytes().unwrap(), &output[..expected_len]);
    }
}

#[test]
fn attribute_message_datatype_and_value_ranges_locate_encoded_fields() {
    for (record_layout, creation_index) in [
        (MessageRecordLayout::CREATION_ORDER_UNTRACKED, 0),
        (MessageRecordLayout::from_header_flags(TRACKED), 7),
    ] {
        let widths = FormatWidths::from_sizes(4, 4).unwrap();
        let committed_addr = RelativeAddress::new(0x1234_5678);
        let attr = AttributeMessage {
            name: "shared".into(),
            datatype: Datatype::u32(),
            dataspace: Dataspace::scalar(),
            raw_data: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
            datatype_location: DatatypeLocation::Committed(committed_addr),
        };
        let body = AttributeBody::new(&attr, widths).unwrap();
        let message =
            HeaderMessage::new(record_layout, MessageFlags::NONE, creation_index, body).unwrap();
        let bytes = message.to_bytes().unwrap();
        let expected_ref = SharedReference::object_header(widths.offsets, committed_addr)
            .unwrap()
            .to_bytes()
            .unwrap();
        let dt_range = message.datatype_range();
        let val_range = message.value_range();
        assert!(dt_range.end <= val_range.start);
        assert_eq!(&bytes[dt_range], expected_ref);
        assert_eq!(&bytes[val_range], &0xDEAD_BEEFu32.to_le_bytes());
    }
}

fn failing_record(seen_len: &Cell<Option<usize>>) -> HeaderMessage<FailingBody<'_>> {
    let layout = MessageRecordLayout::from_header_flags(TRACKED);
    HeaderMessage::new(
        layout,
        MessageFlags::CONSTANT,
        0x1234,
        FailingBody(seen_len),
    )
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

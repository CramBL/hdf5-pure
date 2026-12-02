use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, BorrowedBody, DecodeFrame, DecodePrefix, ObjectHeader,
    ObjectHeaderVersion, SymbolTableMessage,
};
use rstest::rstest;
use test_util::bytes;
use test_util::object_header::{Message, MessageType as FixtureMessageType, v1, v2};

#[rstest]
#[case::two_defined(OffsetWidth::Two, 0x1234, 0x5678)]
#[case::four_defined(OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef)]
#[case::eight_defined(OffsetWidth::Eight, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210)]
#[case::two_zero(OffsetWidth::Two, 0, 0)]
#[case::four_zero(OffsetWidth::Four, 0, 0)]
#[case::eight_zero(OffsetWidth::Eight, 0, 0)]
#[case::two_undefined(OffsetWidth::Two, 0xffff, 0xffff)]
#[case::four_undefined(OffsetWidth::Four, 0xffff_ffff, 0xffff_ffff)]
#[case::eight_undefined(OffsetWidth::Eight, u64::MAX, u64::MAX)]
fn symbol_table_messages_preserve_fields_and_unaligned_buffer_suffixes(
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
) {
    let message = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let mut expected = Vec::new();
    bytes::push_uint(&mut expected, btree, usize::from(width.get()));
    bytes::push_uint(&mut expected, heap, usize::from(width.get()));
    let mut input = Aligned([0xcd; 32]);
    input.0[1..1 + expected.len()].copy_from_slice(&expected);
    assert_eq!(input.0[1..].as_ptr().addr() % 8, 1);
    assert_eq!(
        SymbolTableMessage::parse_with_offset_width(&input.0[1..], width).unwrap(),
        message,
    );
    let mut output = Aligned([0xab; 32]);
    assert_eq!(output.0[1..].as_ptr().addr() % 8, 1);
    assert_eq!(
        message.write_into(&mut output.0[1..], width).unwrap(),
        expected.len(),
    );
    assert_eq!(&output.0[1..1 + expected.len()], expected);
    assert_eq!(output.0[0], 0xab);
    assert_eq!(
        &output.0[1 + expected.len()..],
        &vec![0xab; 31 - expected.len()],
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn symbol_table_messages_require_complete_input_and_output(#[case] width: OffsetWidth) {
    let message = SymbolTableMessage {
        btree_address: StoredAddress::new(0x1234),
        local_heap_address: StoredAddress::new(0x5678),
    };
    let expected = 2 * usize::from(width.get());
    for available in 0..expected {
        let error = FormatError::UnexpectedEof {
            expected,
            available,
        };
        assert_eq!(
            SymbolTableMessage::parse_with_offset_width(&[0; 16][..available], width).unwrap_err(),
            error,
        );
        let mut output = [0xab; 18];
        assert_eq!(
            message
                .write_into(&mut output[1..1 + available], width)
                .unwrap_err(),
            error,
        );
        assert_eq!(output, [0xab; 18]);
    }
}

#[test]
fn raw_symbol_table_width_uses_the_typed_parser() {
    let body = [0x34, 0x12, 0x78, 0x56, 0xaa];
    assert_eq!(
        SymbolTableMessage::parse(&body, 2).unwrap(),
        SymbolTableMessage {
            btree_address: StoredAddress::new(0x1234),
            local_heap_address: StoredAddress::new(0x5678),
        }
    );
}

#[rstest]
#[case::two_btree(OffsetWidth::Two, 0x1_0000, 0, 0x1_0000)]
#[case::two_heap(OffsetWidth::Two, 0, 0x1_0000, 0x1_0000)]
#[case::two_both(OffsetWidth::Two, 0x1_0000, 0x1_0001, 0x1_0000)]
#[case::four_btree(OffsetWidth::Four, 0x1_0000_0000, 0, 0x1_0000_0000)]
#[case::four_heap(OffsetWidth::Four, 0, 0x1_0000_0000, 0x1_0000_0000)]
#[case::four_both(OffsetWidth::Four, 0x1_0000_0000, 0x1_0000_0001, 0x1_0000_0000)]
#[case::two_wide_undefined_btree(OffsetWidth::Two, u64::MAX, 0, u64::MAX)]
#[case::two_wide_undefined_heap(OffsetWidth::Two, 0, u64::MAX, u64::MAX)]
#[case::four_wide_undefined_btree(OffsetWidth::Four, u64::MAX, 0, u64::MAX)]
#[case::four_wide_undefined_heap(OffsetWidth::Four, 0, u64::MAX, u64::MAX)]
fn symbol_table_address_errors_precede_capacity_errors_and_preserve_output(
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
    #[case] address: u64,
    #[values(0, 16)] available: usize,
) {
    let message = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let mut output = [0xab; 18];
    assert_eq!(
        message
            .write_into(&mut output[1..1 + available], width)
            .unwrap_err(),
        FormatError::AddressTooLarge {
            address,
            offset_size: width.get(),
        },
    );
    assert_eq!(output, [0xab; 18]);
}

#[rstest]
#[case::zero(0)]
#[case::one(1)]
#[case::three(3)]
#[case::sixteen(16)]
#[case::maximum(u8::MAX)]
fn invalid_symbol_table_address_widths_precede_input_errors(#[case] width: u8) {
    assert_eq!(
        SymbolTableMessage::parse(&[], width).unwrap_err(),
        FormatError::InvalidOffsetSize(width),
    );
}

#[rstest]
#[case::two(OffsetWidth::Two, 0x1234, 0x5678)]
#[case::four(OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef)]
#[case::eight(OffsetWidth::Eight, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210)]
fn decode_prefix_reports_exact_consumed_length_with_trailing_bytes(
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
) {
    let expected = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let encoded = encoded_message(&expected, width);
    let input = [encoded.as_slice(), &[0xaa, 0xbb]].concat();
    let (decoded, consumed) = SymbolTableMessage::decode_prefix(&input, width)
        .unwrap()
        .into_parts();
    assert_eq!(decoded, expected);
    assert_eq!(consumed, encoded.len());
}

#[rstest]
#[case::two(OffsetWidth::Two, 0x1234, 0x5678)]
#[case::four(OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef)]
#[case::eight(OffsetWidth::Eight, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210)]
fn decode_frame_round_trips_and_rejects_trailing_bytes(
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
) {
    let expected = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let encoded = encoded_message(&expected, width);
    assert_eq!(
        SymbolTableMessage::decode_frame(&encoded, width).unwrap(),
        expected,
    );

    let with_tail = [encoded.as_slice(), &[0xaa, 0xbb]].concat();
    assert_eq!(
        SymbolTableMessage::decode_frame(&with_tail, width).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        },
    );
}

#[rstest]
#[case::v1_two(ObjectHeaderVersion::One, OffsetWidth::Two, 0x1234, 0x5678, &[0x00, 0x00, 0x00, 0x00])]
#[case::v1_four(ObjectHeaderVersion::One, OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef, &[0xee; 8])]
#[case::v2_four(ObjectHeaderVersion::Two, OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef, &[0xee, 0xff])]
#[case::v2_eight(ObjectHeaderVersion::Two, OffsetWidth::Eight, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210, &[0xa5])]
fn borrowed_body_decode_retains_tail_for_object_header_record(
    #[case] version: ObjectHeaderVersion,
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
    #[case] tail: &[u8],
) {
    let expected = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let encoded = encoded_message(&expected, width);
    let allocated = [encoded.as_slice(), tail].concat();
    let header_bytes = match version {
        ObjectHeaderVersion::One => v1::Header::new()
            .message(Message::new(FixtureMessageType::SYMBOL_TABLE, &allocated))
            .build(),
        ObjectHeaderVersion::Two => v2::Header::new()
            .message(Message::new(FixtureMessageType::SYMBOL_TABLE, &allocated))
            .build(),
    };
    let header =
        ObjectHeader::parse(&header_bytes, AccessMode::ReadOnly, 0, width.get(), 8).unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::SYMBOL_TABLE)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let decoded = body.decode::<SymbolTableMessage>(width).unwrap();
    assert_eq!(*decoded.value(), expected);
    assert_eq!(decoded.consumed(), encoded.len());
    assert_eq!(decoded.tail(), tail);
    assert_eq!(decoded.tail_range(), encoded.len()..allocated.len());
}

#[rstest]
#[case::two(OffsetWidth::Two, 0x1234, 0x5678)]
#[case::four(OffsetWidth::Four, 0x1234_5678, 0x90ab_cdef)]
#[case::eight(OffsetWidth::Eight, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210)]
fn borrowed_body_decode_enforces_exact_framing_for_exact_object(
    #[case] width: OffsetWidth,
    #[case] btree: u64,
    #[case] heap: u64,
) {
    let expected = SymbolTableMessage {
        btree_address: StoredAddress::new(btree),
        local_heap_address: StoredAddress::new(heap),
    };
    let encoded = encoded_message(&expected, width);
    let exact = BorrowedBody::exact_object(&encoded)
        .decode::<SymbolTableMessage>(width)
        .unwrap();
    assert_eq!(*exact.value(), expected);
    assert_eq!(exact.consumed(), encoded.len());
    assert_eq!(exact.tail(), &[]);

    let with_tail = [encoded.as_slice(), &[0xa5]].concat();
    assert_eq!(
        BorrowedBody::exact_object(&with_tail).decode::<SymbolTableMessage>(width),
        Err(FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        }),
    );
}

fn encoded_message(message: &SymbolTableMessage, width: OffsetWidth) -> Vec<u8> {
    let mut output = vec![0; 2 * usize::from(width.get())];
    let written = message.write_into(&mut output, width).unwrap();
    output.truncate(written);
    output
}

#[repr(align(8))]
struct Aligned([u8; 32]);

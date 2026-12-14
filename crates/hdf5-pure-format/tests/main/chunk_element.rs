use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{FormatError, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    ChunkElement, ChunkElementContext, ChunkElementEncoding, ChunkRecord, DecodeFrame,
    DecodePrefix, Encode, write,
};
use rstest::rstest;

fn sample_address(offsets: OffsetWidth) -> u64 {
    match offsets {
        OffsetWidth::Two => 0x1234,
        OffsetWidth::Four => 0x1234_5678,
        OffsetWidth::Eight => 0x0123_4567_89ab_cdef,
    }
}

fn max_value_for_bytes(width: u8) -> u64 {
    if width == 8 {
        u64::MAX
    } else {
        (1u64 << (u32::from(width) * 8)) - 1
    }
}

#[rstest]
#[case::two_byte_addresses(OffsetWidth::Two)]
#[case::four_byte_addresses(OffsetWidth::Four)]
#[case::eight_byte_addresses(OffsetWidth::Eight)]
fn unfiltered_elements_round_trip_through_encode_prefix_and_frame(#[case] offsets: OffsetWidth) {
    let encoding = ChunkElementEncoding::unfiltered(offsets);
    assert_eq!(encoding.offsets(), offsets);
    assert_eq!(encoding.client_id(), 0);
    assert_eq!(encoding.chunk_size_len(), 0);
    assert!(!encoding.is_filtered());
    assert_eq!(encoding.element_size(), usize::from(offsets.get()));

    let chunk_byte_size = 4_096;
    let context = ChunkElementContext::new(encoding, chunk_byte_size);
    let record = ChunkRecord {
        address: RelativeAddress::new(sample_address(offsets)),
        stored_size: chunk_byte_size,
        filter_mask: 0,
    };

    for element in [ChunkElement::Occupied(record), ChunkElement::Unallocated] {
        let encoded = write::ChunkElement::new(encoding, element).unwrap();
        assert_eq!(encoded.encoded_len(), encoding.element_size());
        assert_eq!(encoded.as_bytes().len(), encoding.element_size());

        let mut output = vec![0xa5; encoding.element_size() + 3];
        assert_eq!(
            encoded.encode_into(&mut output),
            Ok(encoding.element_size())
        );
        assert_eq!(&output[encoding.element_size()..], &[0xa5; 3]);

        let expected_address = match element {
            ChunkElement::Occupied(record) => record.address.get(),
            ChunkElement::Unallocated => RelativeAddress::undefined(offsets).get(),
        };
        assert_eq!(
            &output[..encoding.element_size()],
            &expected_address.to_le_bytes()[..encoding.element_size()]
        );

        let (decoded_prefix, consumed) = ChunkElement::decode_prefix(&output, context)
            .unwrap()
            .into_parts();
        assert_eq!(consumed, encoding.element_size());
        assert_eq!(decoded_prefix, element);

        let decoded_frame =
            ChunkElement::decode_frame(&output[..encoding.element_size()], context).unwrap();
        assert_eq!(decoded_frame, element);

        assert_eq!(
            ChunkElement::decode_frame(&output, context).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: encoding.element_size(),
                frame_len: output.len(),
            }
        );
    }
}

#[rstest]
fn filtered_elements_round_trip_across_all_offset_and_size_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(1, 2, 3, 4, 5, 6, 7, 8)] chunk_size_len: u8,
) {
    let encoding = ChunkElementEncoding::filtered(offsets, chunk_size_len).unwrap();
    let expected_stride = usize::from(offsets.get()) + usize::from(chunk_size_len) + 4;
    assert_eq!(encoding.offsets(), offsets);
    assert_eq!(encoding.client_id(), 1);
    assert_eq!(encoding.chunk_size_len(), chunk_size_len);
    assert!(encoding.is_filtered());
    assert_eq!(encoding.element_size(), expected_stride);

    let context = encoding.decode_context(99_999);
    let stored_size = max_value_for_bytes(chunk_size_len);
    let record = ChunkRecord {
        address: RelativeAddress::new(sample_address(offsets)),
        stored_size,
        filter_mask: 0x05a0_0003,
    };

    for element in [ChunkElement::Occupied(record), ChunkElement::Unallocated] {
        let encoded = write::ChunkElement::new(encoding, element).unwrap();
        assert_eq!(encoded.encoded_len(), expected_stride);

        let mut output = vec![0x5c; expected_stride + 2];
        assert_eq!(encoded.encode_into(&mut output), Ok(expected_stride));
        assert_eq!(&output[expected_stride..], &[0x5c; 2]);

        let mut expected_bytes = Vec::with_capacity(expected_stride);
        match element {
            ChunkElement::Occupied(record) => {
                expected_bytes.extend_from_slice(
                    &record.address.get().to_le_bytes()[..usize::from(offsets.get())],
                );
                expected_bytes.extend_from_slice(
                    &record.stored_size.to_le_bytes()[..usize::from(chunk_size_len)],
                );
                expected_bytes.extend_from_slice(&record.filter_mask.to_le_bytes());
            }
            ChunkElement::Unallocated => {
                expected_bytes.resize(usize::from(offsets.get()), 0xff);
                expected_bytes.resize(expected_stride, 0x00);
            }
        }
        assert_eq!(&output[..expected_stride], expected_bytes.as_slice());

        let (decoded_prefix, consumed) = ChunkElement::decode_prefix(&output, context)
            .unwrap()
            .into_parts();
        assert_eq!(consumed, expected_stride);
        assert_eq!(decoded_prefix, element);

        let decoded_frame =
            ChunkElement::decode_frame(&output[..expected_stride], context).unwrap();
        assert_eq!(decoded_frame, element);

        assert_eq!(
            ChunkElement::decode_frame(&output, context).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: expected_stride,
                frame_len: output.len(),
            }
        );
    }
}

#[rstest]
#[case::two_byte_addresses(OffsetWidth::Two, 2)]
#[case::four_byte_addresses(OffsetWidth::Four, 3)]
#[case::eight_byte_addresses(OffsetWidth::Eight, 8)]
fn unallocated_filtered_slot_acquires_full_stride_and_ignores_remaining_fields(
    #[case] offsets: OffsetWidth,
    #[case] chunk_size_len: u8,
) {
    let encoding = ChunkElementEncoding::filtered(offsets, chunk_size_len).unwrap();
    let stride = encoding.element_size();
    let context = encoding.decode_context(1_024);

    let mut bytes = vec![0xaa; stride + 5];
    bytes[..usize::from(offsets.get())].fill(0xff);

    let (decoded, consumed) = ChunkElement::decode_prefix(&bytes, context)
        .unwrap()
        .into_parts();
    assert_eq!(decoded, ChunkElement::Unallocated);
    assert_eq!(consumed, stride);

    assert_eq!(
        ChunkElement::decode_frame(&bytes[..stride], context).unwrap(),
        ChunkElement::Unallocated
    );

    let only_address = &bytes[..usize::from(offsets.get())];
    assert_eq!(
        ChunkElement::decode_prefix(only_address, context).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: stride,
            available: only_address.len(),
        }
    );

    let one_byte_short = &bytes[..stride - 1];
    assert_eq!(
        ChunkElement::decode_prefix(one_byte_short, context).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: stride,
            available: stride - 1,
        }
    );
}

#[rstest]
#[case::zero_width(0)]
#[case::nine_byte_width(9)]
fn filtered_encoding_rejects_out_of_range_chunk_size_widths(#[case] chunk_size_len: u8) {
    let err = ChunkElementEncoding::filtered(OffsetWidth::Eight, chunk_size_len).unwrap_err();
    let FormatError::InvalidChunkGeometry(reason) = err else {
        panic!("expected InvalidChunkGeometry, got {err:?}");
    };
    assert_eq!(
        reason,
        "filtered chunk size field width must be in 1..=8 bytes"
    );
}

#[rstest]
#[case::one_byte_chunk(1, 2)]
#[case::max_one_byte_chunk(255, 2)]
#[case::min_two_byte_chunk(256, 3)]
#[case::max_two_byte_chunk(65_535, 3)]
#[case::min_three_byte_chunk(65_536, 4)]
#[case::four_gib_chunk(1 << 32, 6)]
#[case::max_u64_chunk(u64::MAX, 8)]
fn for_chunks_selects_expected_filtered_size_width(
    #[case] chunk_bytes: u64,
    #[case] expected_chunk_size_len: u8,
) {
    let encoding = ChunkElementEncoding::for_chunks(chunk_bytes, OffsetWidth::Eight, true);
    assert_eq!(encoding.chunk_size_len(), expected_chunk_size_len);
    assert_eq!(
        encoding.element_size(),
        8 + usize::from(expected_chunk_size_len) + 4
    );
}

#[rstest]
#[case::two_byte_overflow(
    OffsetWidth::Two,
    0x1_0000,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::four_byte_overflow(
    OffsetWidth::Four,
    1 << 32,
    FormatError::AddressTooLarge { address: 1 << 32, offset_size: 4 }
)]
#[case::two_byte_undefined_marker(
    OffsetWidth::Two,
    0xffff,
    FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 }
)]
#[case::four_byte_undefined_marker(
    OffsetWidth::Four,
    0xffff_ffff,
    FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 }
)]
#[case::eight_byte_undefined_marker(
    OffsetWidth::Eight,
    u64::MAX,
    FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 }
)]
fn checked_chunk_element_rejects_invalid_addresses(
    #[case] offsets: OffsetWidth,
    #[case] address: u64,
    #[case] expected: FormatError,
) {
    let record = ChunkRecord {
        address: RelativeAddress::new(address),
        stored_size: 16,
        filter_mask: 0,
    };
    for encoding in [
        ChunkElementEncoding::unfiltered(offsets),
        ChunkElementEncoding::filtered(offsets, 2).unwrap(),
    ] {
        assert_eq!(
            write::ChunkElement::new(encoding, ChunkElement::Occupied(record)).unwrap_err(),
            expected
        );
    }
}

#[rstest]
#[case::one_byte_overflow(1, 1 << 8)]
#[case::two_byte_overflow(2, 1 << 16)]
#[case::three_byte_overflow(3, 1 << 24)]
#[case::four_byte_overflow(4, 1 << 32)]
#[case::five_byte_overflow(5, 1 << 40)]
#[case::six_byte_overflow(6, 1 << 48)]
#[case::seven_byte_overflow(7, 1 << 56)]
fn checked_chunk_element_rejects_filtered_stored_size_overflow(
    #[case] chunk_size_len: u8,
    #[case] stored_size: u64,
) {
    let encoding = ChunkElementEncoding::filtered(OffsetWidth::Eight, chunk_size_len).unwrap();
    let record = ChunkRecord {
        address: RelativeAddress::new(0x1000),
        stored_size,
        filter_mask: 0,
    };
    assert_eq!(
        write::ChunkElement::new(encoding, ChunkElement::Occupied(record)).unwrap_err(),
        FormatError::LengthTooLarge {
            length: stored_size,
            length_size: chunk_size_len,
        }
    );
}

#[rstest]
#[case::unfiltered(ChunkElementEncoding::unfiltered(OffsetWidth::Four))]
#[case::filtered(ChunkElementEncoding::filtered(OffsetWidth::Four, 3).unwrap())]
fn encoding_into_a_short_buffer_leaves_output_unchanged(#[case] encoding: ChunkElementEncoding) {
    let record = ChunkRecord {
        address: RelativeAddress::new(0x1234),
        stored_size: 0x5678,
        filter_mask: 7,
    };
    for element in [ChunkElement::Occupied(record), ChunkElement::Unallocated] {
        let encoded = write::ChunkElement::new(encoding, element).unwrap();
        let mut output = vec![0xa5; encoded.encoded_len() - 1];
        let err = encoded.encode_into(&mut output).unwrap_err();
        assert_eq!(
            FormatError::from(err),
            FormatError::UnexpectedEof {
                expected: encoded.encoded_len(),
                available: encoded.encoded_len() - 1,
            }
        );
        assert_eq!(output, vec![0xa5; encoded.encoded_len() - 1]);
    }
}

#[rstest]
#[case::unfiltered(ChunkElementEncoding::unfiltered(OffsetWidth::Four))]
#[case::filtered(ChunkElementEncoding::filtered(OffsetWidth::Four, 2).unwrap())]
fn element_sequence_accounts_for_occupied_and_unallocated_slots(
    #[case] encoding: ChunkElementEncoding,
) {
    let chunk_byte_size = 512;
    let first = ChunkRecord {
        address: RelativeAddress::new(0x1000),
        stored_size: if encoding.is_filtered() {
            128
        } else {
            chunk_byte_size
        },
        filter_mask: if encoding.is_filtered() { 1 } else { 0 },
    };
    let third = ChunkRecord {
        address: RelativeAddress::new(0x2000),
        stored_size: if encoding.is_filtered() {
            256
        } else {
            chunk_byte_size
        },
        filter_mask: if encoding.is_filtered() { 3 } else { 0 },
    };

    let expected_elements = [
        (10, ChunkElement::Occupied(first)),
        (11, ChunkElement::Unallocated),
        (12, ChunkElement::Occupied(third)),
    ];
    let mut bytes = Vec::new();
    for &(_, element) in &expected_elements {
        bytes.extend_from_slice(
            write::ChunkElement::new(encoding, element)
                .unwrap()
                .as_bytes(),
        );
    }

    let decoded_elements: Vec<_> = encoding
        .elements(&bytes, 10, chunk_byte_size)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(decoded_elements, expected_elements);

    let decoded_records: Vec<_> = encoding
        .records(&bytes, 10, chunk_byte_size)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(decoded_records, vec![(10, first), (12, third)]);
}

#[rstest]
#[case::unfiltered_trailing_after_elements(
    ChunkElementEncoding::unfiltered(OffsetWidth::Four),
    2,
    1
)]
#[case::unfiltered_only_partial_element(ChunkElementEncoding::unfiltered(OffsetWidth::Eight), 0, 3)]
#[case::filtered_trailing_after_elements(
    ChunkElementEncoding::filtered(OffsetWidth::Four, 2).unwrap(),
    1,
    5
)]
#[case::filtered_only_partial_element(
    ChunkElementEncoding::filtered(OffsetWidth::Two, 3).unwrap(),
    0,
    4
)]
fn element_sequence_rejects_trailing_partial_element_bytes(
    #[case] encoding: ChunkElementEncoding,
    #[case] complete_elements: usize,
    #[case] trailing_bytes: usize,
) {
    let mut bytes = Vec::new();
    for slot in 0..complete_elements {
        let element = if slot % 2 == 0 {
            ChunkElement::Occupied(ChunkRecord {
                address: RelativeAddress::new(0x100 + slot as u64 * 16),
                stored_size: 32,
                filter_mask: 0,
            })
        } else {
            ChunkElement::Unallocated
        };
        bytes.extend_from_slice(
            write::ChunkElement::new(encoding, element)
                .unwrap()
                .as_bytes(),
        );
    }
    bytes.extend(core::iter::repeat_n(0xee, trailing_bytes));

    let expected_error = FormatError::TrailingMetadataBytes {
        consumed: complete_elements * encoding.element_size(),
        frame_len: bytes.len(),
    };

    assert_eq!(
        encoding
            .elements(&bytes, 0, 64)
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err(),
        expected_error
    );
    assert_eq!(
        encoding
            .records(&bytes, 0, 64)
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err(),
        expected_error
    );
}

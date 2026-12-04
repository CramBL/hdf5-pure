use hdf5_pure_core::__private::{FileRange, FileRegion, StoredAddressExt};
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, PhysicalAddress, StoredAddress};
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, Encode, FilterDescription, FilterPipeline, FormatWidths,
    FractalHeapFiltering, FractalHeapHeader, FractalHeapHeaderEncoding, FractalHeapHeaderFrame,
    FractalHeapHeaderLocator,
};
use rstest::rstest;
#[cfg(feature = "checksum")]
use test_util::checksum;
use test_util::fractal_heap;
use test_util::widths::Widths;

#[rstest]
#[case::two_two(Widths::new(2, 2), OffsetWidth::Two, LengthWidth::Two)]
#[case::two_eight(Widths::new(2, 8), OffsetWidth::Two, LengthWidth::Eight)]
#[case::eight_two(Widths::new(8, 2), OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_eight(Widths::EIGHT, OffsetWidth::Eight, LengthWidth::Eight)]
fn header_decode_prefix_and_frame_accept_unfiltered_and_filtered_headers(
    #[case] raw_widths: Widths,
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let pipeline = deflate_pipeline(2);
    let mut builder = fractal_heap::Header::new(0x100).managed_object_count(5);
    if filtered {
        builder = builder.filtering(91, 1, pipeline.to_bytes());
    }
    let bytes = builder.build(raw_widths);

    let frame = FractalHeapHeaderFrame::parse(&bytes, offsets, lengths).unwrap();
    assert_eq!(frame.encoded_len(), bytes.len());

    let decoded_frame = FractalHeapHeader::decode_frame(&bytes, widths).unwrap();
    assert_eq!(decoded_frame.managed_objects_count, 5);
    assert_eq!(
        decoded_frame.filtering,
        if filtered {
            FractalHeapFiltering::Filtered {
                root_direct_block_size: 91,
                root_filter_mask: 1,
                pipeline,
            }
        } else {
            FractalHeapFiltering::Unfiltered
        }
    );

    let with_tail = [bytes.as_slice(), &[0xde, 0xad, 0xbe, 0xef]].concat();
    let (decoded_prefix, consumed) = FractalHeapHeader::decode_prefix(&with_tail, widths)
        .unwrap()
        .into_parts();
    assert_eq!(consumed, bytes.len());
    assert_eq!(decoded_prefix, decoded_frame);

    assert_eq!(
        FractalHeapHeader::decode_frame(&with_tail, widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: bytes.len(),
            frame_len: with_tail.len(),
        }
    );

    let mut embedded = vec![0xaa; 11];
    embedded.extend_from_slice(&with_tail);
    assert_eq!(
        FractalHeapHeader::parse_at(&embedded, 11, widths).unwrap(),
        decoded_frame
    );
}

#[rstest]
#[case::truncated_prefix(5, FormatError::UnexpectedEof { expected: 9, available: 5 })]
#[case::truncated_body(100, FormatError::UnexpectedEof { expected: 146, available: 100 })]
#[case::truncated_checksum(145, FormatError::UnexpectedEof { expected: 146, available: 145 })]
fn header_codecs_reject_truncated_inputs(#[case] len: usize, #[case] expected: FormatError) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    let truncated = &bytes[..len];

    assert_eq!(
        FractalHeapHeader::decode_prefix(truncated, widths).unwrap_err(),
        expected
    );
    assert_eq!(
        FractalHeapHeader::decode_frame(truncated, widths).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::bad_signature(*b"NOPE", 0, FormatError::InvalidFractalHeapSignature)]
#[case::bad_version(*b"FRHP", 1, FormatError::InvalidFractalHeapVersion(1))]
fn header_codecs_reject_invalid_signature_and_version(
    #[case] signature: [u8; 4],
    #[case] version: u8,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let mut bytes = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    bytes[..4].copy_from_slice(&signature);
    bytes[4] = version;

    assert_eq!(
        FractalHeapHeader::decode_prefix(&bytes, widths).unwrap_err(),
        expected
    );
    assert_eq!(
        FractalHeapHeader::decode_frame(&bytes, widths).unwrap_err(),
        expected
    );
}

#[cfg(feature = "checksum")]
#[rstest]
#[case::unfiltered(false)]
#[case::filtered(true)]
fn header_codecs_reject_corrupt_checksum(#[case] filtered: bool) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let mut builder = fractal_heap::Header::new(0x100);
    if filtered {
        builder = builder.filtering(91, 1, deflate_pipeline(2).to_bytes());
    }
    let mut bytes = builder.build(Widths::EIGHT);
    let checksum_pos = bytes.len() - checksum::CHECKSUM;
    let computed = checksum::lookup3(&bytes[..checksum_pos]);
    let expected = computed ^ 1;
    bytes[checksum_pos..].copy_from_slice(&expected.to_le_bytes());

    let error = FormatError::ChecksumMismatch { expected, computed };
    assert_eq!(
        FractalHeapHeader::decode_prefix(&bytes, widths).unwrap_err(),
        error
    );
    assert_eq!(
        FractalHeapHeader::decode_frame(&bytes, widths).unwrap_err(),
        error
    );
}

#[rstest]
#[case::malformed_version(vec![0xff, 0], FormatError::InvalidFilterPipelineVersion(0xff))]
#[case::trailing_bytes_in_filter_span(
    [deflate_pipeline(2).to_bytes().as_slice(), &[0x00, 0x01]].concat(),
    FormatError::TrailingMetadataBytes {
        consumed: deflate_pipeline(2).to_bytes().len(),
        frame_len: deflate_pipeline(2).to_bytes().len() + 2,
    }
)]
fn filtered_header_enforces_strict_filter_pipeline_frame(
    #[case] pipeline_bytes: Vec<u8>,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100)
        .filtering(91, 1, pipeline_bytes)
        .build(Widths::EIGHT);

    assert_eq!(
        FractalHeapHeader::decode_prefix(&bytes, widths).unwrap_err(),
        expected
    );
    assert_eq!(
        FractalHeapHeader::decode_frame(&bytes, widths).unwrap_err(),
        expected
    );
}

#[test]
fn parse_at_rejects_offset_past_buffer_end() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    assert_eq!(
        FractalHeapHeader::parse_at(&bytes, bytes.len() + 1, widths).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: bytes.len() + 1,
            available: bytes.len(),
        }
    );
}

#[rstest]
#[case::two_two(Widths::new(2, 2), OffsetWidth::Two, LengthWidth::Two)]
#[case::two_eight(Widths::new(2, 8), OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_four(Widths::FOUR, OffsetWidth::Four, LengthWidth::Four)]
#[case::eight_two(Widths::new(8, 2), OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_eight(Widths::EIGHT, OffsetWidth::Eight, LengthWidth::Eight)]
fn unfiltered_header_encoding_matches_wire_bytes_and_preserves_suffix(
    #[case] raw_widths: Widths,
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let expected = fractal_heap::Header::new(0x100)
        .managed_object_count(7)
        .build(raw_widths);
    let header = FractalHeapHeader::decode_frame(&expected, widths).unwrap();
    let encoding = FractalHeapHeaderEncoding::new(&header, widths).unwrap();

    assert_eq!(encoding.encoded_len(), expected.len());
    assert_eq!(
        encoding.encoded_len(),
        FractalHeapHeader::serialized_size(offsets, lengths)
    );

    let mut output = vec![0xa5; expected.len() + 3];
    assert_eq!(encoding.encode_into(&mut output), Ok(expected.len()));
    assert_eq!(&output[..expected.len()], expected.as_slice());
    assert_eq!(&output[expected.len()..], &[0xa5; 3]);
    assert_eq!(header.serialize(offsets, lengths).unwrap(), expected);
}

#[test]
fn unfiltered_header_encoding_rejects_short_buffer_without_mutating_it() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    let header = FractalHeapHeader::decode_frame(&bytes, widths).unwrap();
    let encoding = FractalHeapHeaderEncoding::new(&header, widths).unwrap();

    let mut short = vec![0x5c; encoding.encoded_len() - 1];
    let error = encoding.encode_into(&mut short).unwrap_err();
    assert_eq!(
        FormatError::from(error),
        FormatError::UnexpectedEof {
            expected: encoding.encoded_len(),
            available: encoding.encoded_len() - 1,
        }
    );
    assert_eq!(short, vec![0x5c; encoding.encoded_len() - 1]);
}

#[test]
fn unfiltered_header_encoding_rejects_filtered_header() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100)
        .filtering(91, 1, deflate_pipeline(2).to_bytes())
        .build(Widths::EIGHT);
    let header = FractalHeapHeader::decode_frame(&bytes, widths).unwrap();

    assert_eq!(
        FractalHeapHeaderEncoding::new(&header, widths).unwrap_err(),
        FormatError::UnsupportedFilteredHeapObject
    );
}

#[rstest]
#[case::root_address(
    |h: &mut FractalHeapHeader| h.root_block_address = StoredAddress::new(0x1_0000),
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::btree_address(
    |h: &mut FractalHeapHeader| h.btree_huge_objects_address = StoredAddress::new(0x2_0000),
    FormatError::AddressTooLarge { address: 0x2_0000, offset_size: 2 }
)]
#[case::free_space_address(
    |h: &mut FractalHeapHeader| h.managed_block_free_space_manager_address = StoredAddress::new(0x3_0000),
    FormatError::AddressTooLarge { address: 0x3_0000, offset_size: 2 }
)]
#[case::managed_space_length(
    |h: &mut FractalHeapHeader| h.managed_space = 0x1_0000,
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
)]
#[case::starting_block_length(
    |h: &mut FractalHeapHeader| h.starting_block_size = 0x1_0000,
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
)]
fn unfiltered_header_encoding_rejects_width_overflow(
    #[case] mutate: fn(&mut FractalHeapHeader),
    #[case] expected: FormatError,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Two,
        lengths: LengthWidth::Two,
    };
    let bytes = fractal_heap::Header::new(0x100).build(Widths::new(2, 2));
    let mut header = FractalHeapHeader::decode_frame(&bytes, widths).unwrap();
    mutate(&mut header);

    assert_eq!(
        FractalHeapHeaderEncoding::new(&header, widths).unwrap_err(),
        expected
    );
}

#[test]
fn staged_locator_and_header_ref_roundtrip_encoded_header() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x200)
        .managed_object_count(4)
        .build(Widths::EIGHT);
    let header = FractalHeapHeader::decode_frame(&bytes, widths).unwrap();
    let encoding = FractalHeapHeaderEncoding::new(&header, widths).unwrap();
    let mut encoded = vec![0; encoding.encoded_len()];
    assert_eq!(encoding.encode_into(&mut encoded), Ok(bytes.len()));

    let address = PhysicalAddress::new(512);
    let region = FileRegion::new(
        FileRange::new(address, encoded.len() as u64).unwrap(),
        &encoded,
    )
    .unwrap();
    let locator = FractalHeapHeaderLocator::new(address, widths.offsets, widths.lengths);
    let header_ref = locator.parse(region).unwrap();
    assert_eq!(header_ref.parse(region).unwrap(), header);
}

fn deflate_pipeline(version: u8) -> FilterPipeline {
    FilterPipeline::new(
        version,
        vec![FilterDescription {
            filter_id: 1,
            name: if version == 1 {
                Some("deflate".into())
            } else {
                None
            },
            flags: 0,
            client_data: vec![6],
        }],
    )
    .unwrap()
}

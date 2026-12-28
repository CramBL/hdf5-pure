use hdf5_pure_core::__private::{FileRange, FileRegion};
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    DecodeFrame as _, DecodePrefix as _, Encode as _, FilterDescription, FilterPipeline,
    FormatWidths, FractalHeapFiltering, FractalHeapHeader, FractalHeapHeaderEncoding,
    FractalHeapHeaderFrame, FractalHeapHeaderLocator,
};
use rstest::rstest;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame};
use test_util::fractal_heap;
use test_util::widths::Widths;

use crate::conformance;

#[rstest]
fn header_decode_prefix_and_frame_accept_unfiltered_and_filtered_headers(
    #[values(false, true)] filtered: bool,
) {
    for raw_widths in Widths::ALL {
        let offsets = OffsetWidth::try_from(u8::try_from(raw_widths.offset).unwrap()).unwrap();
        let lengths = LengthWidth::try_from(u8::try_from(raw_widths.length).unwrap()).unwrap();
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

        let trailing = [0xde, 0xad, 0xbe, 0xef];
        conformance::assert_decode_prefix_roundtrip(&bytes, widths, &trailing, &decoded_frame);
        conformance::assert_decode_frame_roundtrip(&bytes, widths, &trailing, &decoded_frame);

        let mut embedded = vec![0xaa; 11];
        embedded.extend_from_slice(&bytes);
        embedded.extend_from_slice(&trailing);
        assert_eq!(
            FractalHeapHeader::parse_at(&embedded, 11, widths).unwrap(),
            decoded_frame
        );
    }
}

#[test]
fn header_codecs_reject_truncated_inputs() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let valid = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    let frame = ChecksummedFrame::new(&valid);
    let expected_for = |available: usize| FormatError::UnexpectedEof {
        expected: if available < 9 { 9 } else { valid.len() },
        available,
    };

    conformance::assert_decode_prefix_truncated::<FractalHeapHeader, _, _>(
        frame.frame(),
        widths,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
    conformance::assert_decode_frame_truncated::<FractalHeapHeader, _, _>(
        frame.frame(),
        widths,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
}

#[test]
fn header_codecs_reject_invalid_signature_and_version() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let bytes = fractal_heap::Header::new(0x100).build(Widths::EIGHT);
    let frame = ChecksummedFrame::new(&bytes);

    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"NOPE", update, |mutated| {
            assert_eq!(
                FractalHeapHeader::decode_prefix(mutated, widths).unwrap_err(),
                FormatError::InvalidFractalHeapSignature
            );
            assert_eq!(
                FractalHeapHeader::decode_frame(mutated, widths).unwrap_err(),
                FormatError::InvalidFractalHeapSignature
            );
        });
        frame.check_bad_versions(4, [1, 2, 255], update, |version, mutated| {
            assert_eq!(
                FractalHeapHeader::decode_prefix(mutated, widths).unwrap_err(),
                FormatError::InvalidFractalHeapVersion(version)
            );
            assert_eq!(
                FractalHeapHeader::decode_frame(mutated, widths).unwrap_err(),
                FormatError::InvalidFractalHeapVersion(version)
            );
        });
    }
}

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
    let bytes = builder.build(Widths::EIGHT);
    ChecksummedFrame::new(&bytes).check_bad_checksum(|mutated, corrupted| {
        let error = FormatError::ChecksumMismatch {
            expected: corrupted.stored,
            computed: corrupted.computed,
        };
        assert_eq!(
            FractalHeapHeader::decode_prefix(mutated, widths).unwrap_err(),
            error
        );
        assert_eq!(
            FractalHeapHeader::decode_frame(mutated, widths).unwrap_err(),
            error
        );
    });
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

#[test]
fn unfiltered_header_encoding_matches_wire_bytes_and_preserves_suffix() {
    for raw_widths in Widths::ALL {
        let offsets = OffsetWidth::try_from(u8::try_from(raw_widths.offset).unwrap()).unwrap();
        let lengths = LengthWidth::try_from(u8::try_from(raw_widths.length).unwrap()).unwrap();
        let widths = FormatWidths { offsets, lengths };
        let expected = fractal_heap::Header::new(0x100)
            .managed_object_count(7)
            .build(raw_widths);
        let header = FractalHeapHeader::decode_frame(&expected, widths).unwrap();
        let encoding = FractalHeapHeaderEncoding::new(&header, widths).unwrap();

        assert_eq!(
            encoding.encoded_len(),
            FractalHeapHeader::serialized_size(offsets, lengths)
        );
        assert_eq!(conformance::assert_encode_contract(&encoding), expected);
        assert_eq!(header.serialize(offsets, lengths).unwrap(), expected);
    }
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

    conformance::assert_encode_contract(&encoding);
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
    |h: &mut FractalHeapHeader| h.root_block_address = RelativeAddress::new(0x1_0000),
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::btree_address(
    |h: &mut FractalHeapHeader| h.btree_huge_objects_address = RelativeAddress::new(0x2_0000),
    FormatError::AddressTooLarge { address: 0x2_0000, offset_size: 2 }
)]
#[case::free_space_address(
    |h: &mut FractalHeapHeader| h.managed_block_free_space_manager_address = RelativeAddress::new(0x3_0000),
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
    let bytes = fractal_heap::Header::new(0x100).build(Widths::TWO);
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
    let encoded = conformance::assert_encode_contract(&encoding);
    assert_eq!(encoded.len(), bytes.len());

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

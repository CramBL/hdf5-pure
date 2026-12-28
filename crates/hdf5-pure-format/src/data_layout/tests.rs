use alloc::vec;
use alloc::vec::Vec;

use rstest::rstest;
use test_util::conformance::FrameSpec;
use test_util::data_layout;

use super::layout::{
    CHUNK_INDEX_BTREE_V2, CHUNK_INDEX_EXTENSIBLE_ARRAY, CHUNK_INDEX_FIXED_ARRAY,
    CHUNK_INDEX_IMPLICIT, CHUNK_INDEX_SINGLE_CHUNK, EXTENSIBLE_ARRAY_INFO_LEN, FILTER_MASK_LEN,
    FIXED_ARRAY_INFO_LEN, LAYOUT_CLASS_CHUNKED, LAYOUT_CLASS_VIRTUAL, LAYOUT_VERSION_3,
    LAYOUT_VERSION_4,
};
use super::*;
use crate::address::RelativeAddress;
use crate::bytes::UnexpectedEof;
use crate::chunk_record::ChunkRecord;
use crate::codec::{DecodeFrame as _, DecodePrefix as _, Encode as _};
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::extensible_array::ExtensibleArrayCreationParameters;
use crate::fixed_array::FIXED_ARRAY_PAGE_BITS;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::BorrowedBody;
use crate::object_header::MessageRecordLayout;
use crate::object_header::v2::HeaderMessage;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

const WIDTHS_8_8: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

#[test]
fn v3_compact() {
    let mut buf = vec![3u8, 0]; // version=3, class=0 (compact)
    buf.extend_from_slice(&5u16.to_le_bytes()); // data_size=5
    buf.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]); // data
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Compact {
            data: vec![0xAA, 0xBB, 0xCC, 0xDD, 0xEE]
        }
    );
}

#[test]
fn v3_contiguous() {
    let mut buf = vec![3u8, 1]; // version=3, class=1 (contiguous)
    buf.extend_from_slice(&0x1000u64.to_le_bytes()); // address
    buf.extend_from_slice(&256u64.to_le_bytes()); // size
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x1000)),
            size: 256,
        }
    );
}

#[test]
fn v3_contiguous_undefined_address() {
    let mut buf = vec![3u8, 1];
    buf.extend_from_slice(&[0xFF; 8]); // undefined address
    buf.extend_from_slice(&0u64.to_le_bytes()); // size
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Contiguous {
            address: None,
            size: 0,
        }
    );
}

#[test]
fn v3_chunked() {
    let mut buf = vec![3u8, 2]; // version=3, class=2 (chunked)
    buf.push(3); // dimensionality=3 (rank+1)
    buf.extend_from_slice(&0x2000u64.to_le_bytes()); // btree address
    // 3 chunk dim sizes × 4 bytes
    buf.extend_from_slice(&100u32.to_le_bytes());
    buf.extend_from_slice(&200u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes()); // last = element size
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![100, 200, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0x2000))
            },
        }
    );
}

#[test]
fn v4_compact() {
    let mut buf = vec![4u8, 0]; // version=4, class=0
    buf.extend_from_slice(&3u16.to_le_bytes());
    buf.extend_from_slice(&[1, 2, 3]);
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Compact {
            data: vec![1, 2, 3]
        }
    );
}

#[test]
fn v4_contiguous() {
    let mut buf = vec![4u8, 1];
    buf.extend_from_slice(&0x5000u64.to_le_bytes());
    buf.extend_from_slice(&512u64.to_le_bytes());
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x5000)),
            size: 512,
        }
    );
}

#[rstest]
#[case::filtered_allocated_two_two(OffsetWidth::Two, LengthWidth::Two, true, true)]
#[case::filtered_allocated_two_four(OffsetWidth::Two, LengthWidth::Four, true, true)]
#[case::filtered_allocated_two_eight(OffsetWidth::Two, LengthWidth::Eight, true, true)]
#[case::filtered_allocated_four_two(OffsetWidth::Four, LengthWidth::Two, true, true)]
#[case::filtered_allocated_four_four(OffsetWidth::Four, LengthWidth::Four, true, true)]
#[case::filtered_allocated_four_eight(OffsetWidth::Four, LengthWidth::Eight, true, true)]
#[case::filtered_allocated_eight_two(OffsetWidth::Eight, LengthWidth::Two, true, true)]
#[case::filtered_allocated_eight_four(OffsetWidth::Eight, LengthWidth::Four, true, true)]
#[case::filtered_allocated_eight_eight(OffsetWidth::Eight, LengthWidth::Eight, true, true)]
#[case::filtered_unallocated_two_eight(OffsetWidth::Two, LengthWidth::Eight, true, false)]
#[case::filtered_unallocated_four_two(OffsetWidth::Four, LengthWidth::Two, true, false)]
#[case::filtered_unallocated_eight_four(OffsetWidth::Eight, LengthWidth::Four, true, false)]
#[case::unfiltered_allocated_two_eight(OffsetWidth::Two, LengthWidth::Eight, false, true)]
#[case::unfiltered_allocated_four_two(OffsetWidth::Four, LengthWidth::Two, false, true)]
#[case::unfiltered_allocated_eight_four(OffsetWidth::Eight, LengthWidth::Four, false, true)]
#[case::unfiltered_unallocated_two_two(OffsetWidth::Two, LengthWidth::Two, false, false)]
#[case::unfiltered_unallocated_four_four(OffsetWidth::Four, LengthWidth::Four, false, false)]
#[case::unfiltered_unallocated_eight_eight(OffsetWidth::Eight, LengthWidth::Eight, false, false)]
fn single_chunk_fields_preserve_independent_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] filtered: bool,
    #[case] allocated: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let fixture_widths =
        test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let original = data_layout::single_chunk(
        fixture_widths,
        filtered.then_some(data_layout::FilteredChunk {
            size: 0x1234,
            mask: 0x5566_7788,
        }),
        Some(0x3456),
    );
    let (_, Some(ChunkIndexFields::SingleChunk(field))) =
        DataLayout::decode_frame(&original, widths)
            .unwrap()
            .into_parts()
    else {
        panic!("expected Single Chunk fields");
    };
    let start = data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET;
    assert_eq!(
        field.range(),
        start
            ..start
                + usize::from(offsets.get())
                + if filtered {
                    usize::from(lengths.get()) + FILTER_MASK_LEN
                } else {
                    0
                }
    );
    let record = allocated.then_some(ChunkRecord {
        address: RelativeAddress::new(0x4567),
        stored_size: 0x2345,
        filter_mask: 0x3344_aabb,
    });
    let encoded = field.encode(record).unwrap();
    let expected = data_layout::single_chunk(
        fixture_widths,
        filtered.then_some(data_layout::FilteredChunk {
            size: if allocated { 0x2345 } else { 0 },
            mask: if allocated { 0x3344_aabb } else { 0 },
        }),
        allocated.then_some(0x4567),
    );
    assert_eq!(encoded.as_bytes(), &expected[start..]);
    let mut output = original.clone();
    output[field.range()].copy_from_slice(encoded.as_bytes());
    assert_eq!(output, expected);
    assert_eq!(&output[..start], &original[..start]);
}

#[rstest]
#[case::fixed(data_layout::ArrayIndex::Fixed { page_bits: 9 }, FIXED_ARRAY_INFO_LEN)]
#[case::extensible(data_layout::ArrayIndex::Extensible { parameters: [32, 4, 4, 16, 10] }, EXTENSIBLE_ARRAY_INFO_LEN)]
fn array_address_fields_preserve_selected_offset_width(
    #[case] index: data_layout::ArrayIndex,
    #[case] info_length: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(false, true)] allocated: bool,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Two,
    };
    let fixture_widths = test_util::widths::Widths::new(usize::from(offsets.get()), 2);
    let original = data_layout::array_chunk(fixture_widths, index, None);
    let (_, fields) = DataLayout::decode_frame(&original, widths)
        .unwrap()
        .into_parts();
    let field = match fields.unwrap() {
        ChunkIndexFields::FixedArray { page_bits, address } => {
            assert_eq!(page_bits, 9);
            address
        }
        ChunkIndexFields::ExtensibleArray(address) => address,
        fields => panic!("expected array fields, got {fields:?}"),
    };
    let start = data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET + info_length;
    assert_eq!(field.range(), start..start + usize::from(offsets.get()));
    let encoded = field
        .encode(allocated.then_some(RelativeAddress::new(0x3456)))
        .unwrap();
    let expected = data_layout::array_chunk(fixture_widths, index, allocated.then_some(0x3456));
    let mut output = original;
    output[field.range()].copy_from_slice(encoded.as_bytes());
    assert_eq!(output, expected);
}

#[rstest]
#[case::two(OffsetWidth::Two, LengthWidth::Two, u64::from(u16::MAX) - 1, u64::from(u16::MAX))]
#[case::four(OffsetWidth::Four, LengthWidth::Four, u64::from(u32::MAX) - 1, u64::from(u32::MAX))]
#[case::eight(OffsetWidth::Eight, LengthWidth::Eight, u64::MAX - 1, u64::MAX)]
fn single_chunk_fields_encode_exact_width_limits(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] address: u64,
    #[case] size: u64,
) {
    let fixture_widths =
        test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let fixture = data_layout::single_chunk(
        fixture_widths,
        Some(data_layout::FilteredChunk { size: 0, mask: 0 }),
        None,
    );
    let (_, Some(ChunkIndexFields::SingleChunk(field))) =
        DataLayout::decode_frame(&fixture, FormatWidths { offsets, lengths })
            .unwrap()
            .into_parts()
    else {
        panic!("expected Single Chunk fields");
    };
    let encoded = field
        .encode(Some(ChunkRecord {
            address: RelativeAddress::new(address),
            stored_size: size,
            filter_mask: u32::MAX,
        }))
        .unwrap();
    let expected = data_layout::single_chunk(
        fixture_widths,
        Some(data_layout::FilteredChunk {
            size,
            mask: u32::MAX,
        }),
        Some(address),
    );
    assert_eq!(
        encoded.as_bytes(),
        &expected[data_layout::ONE_DIMENSION_INDEX_INFO_OFFSET..]
    );
}

#[rstest]
#[case::address_sentinel(OffsetWidth::Two, LengthWidth::Eight, 65_535, 1, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::address_overflow(OffsetWidth::Two, LengthWidth::Eight, 65_536, 1, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::length_overflow(OffsetWidth::Eight, LengthWidth::Two, 32, 65_536, FormatError::LengthTooLarge { length: 65_536, length_size: 2 })]
#[case::four_length_overflow(OffsetWidth::Two, LengthWidth::Four, 32, 4_294_967_296, FormatError::LengthTooLarge { length: 4_294_967_296, length_size: 4 })]
fn single_chunk_fields_reject_unrepresentable_records(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] address: u64,
    #[case] stored_size: u64,
    #[case] expected: FormatError,
) {
    let fixture = data_layout::single_chunk(
        test_util::widths::Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
        Some(data_layout::FilteredChunk { size: 1, mask: 0 }),
        None,
    );
    let (_, Some(ChunkIndexFields::SingleChunk(field))) =
        DataLayout::decode_frame(&fixture, FormatWidths { offsets, lengths })
            .unwrap()
            .into_parts()
    else {
        panic!("expected Single Chunk fields");
    };
    let Err(error) = field.encode(Some(ChunkRecord {
        address: RelativeAddress::new(address),
        stored_size,
        filter_mask: 0,
    })) else {
        panic!("expected an unrepresentable record");
    };
    assert_eq!(error, expected);
}

fn v4_chunked(flags: u8, index_type: u8, info: &[u8]) -> Vec<u8> {
    v4_chunked_with_dims(flags, index_type, 4, &[64], info)
}

fn v4_chunked_with_dims(
    flags: u8,
    index_type: u8,
    dim_size_encoded_length: u8,
    dims: &[u64],
    info: &[u8],
) -> Vec<u8> {
    let mut buf = vec![4u8, 2]; // version=4, class=2 (chunked)
    buf.push(flags);
    buf.push(u8::try_from(dims.len()).unwrap());
    buf.push(dim_size_encoded_length);
    for dim in dims {
        let bytes = dim.to_le_bytes();
        buf.extend_from_slice(&bytes[..usize::from(dim_size_encoded_length)]);
    }
    buf.push(index_type);
    buf.extend_from_slice(info);
    buf.extend_from_slice(&0x3000u64.to_le_bytes()); // address
    buf
}

#[rstest]
#[case::one(1, 0x7f)]
#[case::two(2, 0x7fff)]
#[case::three(3, 0x7f_ffff)]
#[case::four(4, 0x7fff_ffff)]
#[case::legacy_four_byte_encoding(4, 65_536)]
#[case::five(5, 0x7f_ffff_ffff)]
#[case::six(6, 0x7fff_ffff_ffff)]
#[case::seven(7, 0x7f_ffff_ffff_ffff)]
#[case::eight(8, 0x7fff_ffff_ffff_ffff)]
fn v4_chunked_dimension_width_is_preserved(#[case] dim_size_encoded_length: u8, #[case] dim: u64) {
    let layout = DataLayout::decode_frame(
        &v4_chunked_with_dims(0, 2, dim_size_encoded_length, &[dim], &[]),
        WIDTHS_8_8,
    )
    .unwrap()
    .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![dim],
            index: ChunkIndexLayout::Implicit {
                address: Some(RelativeAddress::new(0x3000))
            },
        }
    );
}

#[rstest]
#[case::plain_layout(0, false)]
#[case::skip_partial_filtering(DONT_FILTER_PARTIAL_BOUND_CHUNKS, true)]
#[case::filtered_single_index(SINGLE_INDEX_WITH_FILTER, false)]
#[case::both_flags(DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER, true)]
fn v4_chunked_flags_reach_the_parsed_layout(#[case] raw: u8, #[case] stored_unfiltered: bool) {
    let layout = DataLayout::decode_frame(&v4_chunked(raw, CHUNK_INDEX_IMPLICIT, &[]), WIDTHS_8_8)
        .unwrap()
        .into_layout();
    let DataLayout::Chunked { flags, .. } = layout else {
        panic!("expected a chunked layout, got {layout:?}");
    };
    assert_eq!(flags, ChunkedLayoutFlags::new(raw));
    assert_eq!(
        flags.partial_edge_chunks_stored_unfiltered(),
        stored_unfiltered
    );
}

#[test]
fn v4_chunked_single_chunk_no_filters() {
    let layout = DataLayout::decode_frame(&v4_chunked(0, 1, &[]), WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::SingleChunk {
                filtered: None,
                address: Some(RelativeAddress::new(0x3000)),
            },
        }
    );
}

#[test]
fn v4_chunked_single_chunk_with_filters() {
    let mut info = 1024u64.to_le_bytes().to_vec();
    info.extend_from_slice(&0x0000_0003u32.to_le_bytes());
    let layout = DataLayout::decode_frame(
        &v4_chunked(SINGLE_INDEX_WITH_FILTER, CHUNK_INDEX_SINGLE_CHUNK, &info),
        WIDTHS_8_8,
    )
    .unwrap()
    .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::SingleChunk {
                filtered: Some(FilteredSingleChunk {
                    filtered_size: 1024,
                    filter_mask: 3,
                }),
                address: Some(RelativeAddress::new(0x3000)),
            },
        }
    );
}

#[test]
fn v4_chunked_implicit_index_ignores_the_filter_flag() {
    let layout = DataLayout::decode_frame(
        &v4_chunked(SINGLE_INDEX_WITH_FILTER, CHUNK_INDEX_IMPLICIT, &[]),
        WIDTHS_8_8,
    )
    .unwrap()
    .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::Implicit {
                address: Some(RelativeAddress::new(0x3000))
            },
        }
    );
}

#[test]
fn v4_chunked_fixed_array_skips_page_bits() {
    let layout = DataLayout::decode_frame(&v4_chunked(0, 3, &[10]), WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::FixedArray {
                address: Some(RelativeAddress::new(0x3000))
            },
        }
    );
}

#[test]
fn v4_chunked_extensible_array_retains_creation_parameters() {
    let layout = DataLayout::decode_frame(&v4_chunked(0, 4, &[32, 4, 4, 16, 10]), WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::ExtensibleArray {
                creation: ExtensibleArrayCreationParameters::canonical(),
                address: Some(RelativeAddress::new(0x3000))
            },
        }
    );
}

#[rstest]
#[case::dimension_one_address_two(1, 2)]
#[case::dimension_one_address_eight(1, 8)]
#[case::dimension_two_address_four(2, 4)]
#[case::dimension_three_address_eight(3, 8)]
#[case::dimension_four_address_two(4, 2)]
#[case::dimension_five_address_four(5, 4)]
#[case::dimension_six_address_eight(6, 8)]
#[case::dimension_seven_address_two(7, 2)]
#[case::dimension_eight_address_four(8, 4)]
#[case::dimension_eight_address_eight(8, 8)]
fn extensible_array_address_framing_tracks_dimension_width(
    #[case] dimension_width: u8,
    #[case] address_width: u8,
) {
    let mut bytes = vec![4, 2, 0, 2, dimension_width];
    bytes.extend_from_slice(&4_u64.to_le_bytes()[..usize::from(dimension_width)]);
    bytes.extend_from_slice(&4_u64.to_le_bytes()[..usize::from(dimension_width)]);
    bytes.extend_from_slice(&[4, 32, 4, 4, 16, 10]);
    let start = bytes.len();
    bytes.extend_from_slice(&0x1234_u64.to_le_bytes()[..usize::from(address_width)]);
    let widths = FormatWidths::from_sizes(address_width, 8).unwrap();
    let (layout, fields) = DataLayout::decode_frame(&bytes, widths)
        .unwrap()
        .into_parts();
    let Some(ChunkIndexFields::ExtensibleArray(field)) = fields else {
        panic!("expected Extensible Array field");
    };
    assert_eq!(field.range(), start..bytes.len());
    let DataLayout::Chunked {
        chunk_dimensions,
        index: ChunkIndexLayout::ExtensibleArray { address, .. },
        ..
    } = layout
    else {
        panic!("expected Extensible Array layout");
    };
    assert_eq!(chunk_dimensions, [4, 4]);
    assert_eq!(address, Some(RelativeAddress::new(0x1234)));
    let error = DataLayout::decode_frame(&bytes[..bytes.len() - 1], widths).unwrap_err();
    assert_eq!(
        error,
        FormatError::UnexpectedEof {
            expected: bytes.len(),
            available: bytes.len() - 1,
        }
    );
}

#[test]
fn v4_chunked_btree_v2_skips_node_parameters() {
    let mut info = 2048u32.to_le_bytes().to_vec();
    info.extend_from_slice(&[100, 40]);
    let layout = DataLayout::decode_frame(&v4_chunked(0, 5, &info), WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0x3000))
            },
        }
    );
}

#[test]
fn v4_chunked_undefined_index_address_parses_as_none() {
    let mut buf = v4_chunked(0, 4, &[32, 4, 4, 16, 10]);
    let addr_at = buf.len() - 8;
    buf[addr_at..].copy_from_slice(&[0xFF; 8]);
    let layout = DataLayout::decode_frame(&buf, WIDTHS_8_8)
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![64],
            index: ChunkIndexLayout::ExtensibleArray {
                creation: ExtensibleArrayCreationParameters::canonical(),
                address: None
            },
        }
    );
}

#[test]
fn v4_chunked_unknown_index_type_is_rejected() {
    let err = DataLayout::decode_frame(&v4_chunked(0, 6, &[]), WIDTHS_8_8).unwrap_err();
    assert_eq!(err, FormatError::InvalidChunkIndexType(6));
}

#[test]
fn v4_chunked_truncated_prefixes_report_eof() {
    let bytes = v4_chunked(0, CHUNK_INDEX_IMPLICIT, &[]);
    assert_eq!(bytes.len(), 18);
    FrameSpec::new(&bytes).check_truncated_prefixes(
        |prefix| DataLayout::decode_frame(prefix, WIDTHS_8_8),
        |available, err| {
            let expected = match available {
                0..2 => 2,
                2..5 => 5,
                5..9 => 9,
                9 => 10,
                10..18 => 18,
                _ => panic!("prefix length {available} outside 0..18"),
            };
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected,
                    available,
                }
            );
        },
    );
}

#[test]
fn invalid_version() {
    let buf = [LAYOUT_VERSION_4, 0, 0, 0];
    FrameSpec::new(&buf).check_bad_versions(0, [0, 1, 2, 5, 255], |version, mutated| {
        assert_eq!(
            DataLayout::decode_frame(mutated, WIDTHS_8_8).unwrap_err(),
            FormatError::InvalidLayoutVersion(version)
        );
    });
}

#[test]
fn invalid_class_v3() {
    let buf = vec![3u8, 5];
    let err = DataLayout::decode_frame(&buf, WIDTHS_8_8).unwrap_err();
    assert_eq!(err, FormatError::InvalidLayoutClass(5));
}

#[test]
fn invalid_class_v4() {
    let buf = vec![4u8, 7];
    let err = DataLayout::decode_frame(&buf, WIDTHS_8_8).unwrap_err();
    assert_eq!(err, FormatError::InvalidLayoutClass(7));
}

#[test]
fn v3_contiguous_4byte_offsets() {
    let mut buf = vec![3u8, 1];
    buf.extend_from_slice(&0x800u32.to_le_bytes());
    buf.extend_from_slice(&24u32.to_le_bytes());
    let layout = DataLayout::decode_frame(&buf, FormatWidths::from_sizes(4, 4).unwrap())
        .unwrap()
        .into_layout();
    assert_eq!(
        layout,
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x800)),
            size: 24,
        }
    );
}

#[test]
fn v4_virtual() {
    let buf = vec![4u8, 3];
    let DataLayoutInspection::VirtualHeader(header) =
        DataLayout::inspect_prefix(&buf, WIDTHS_8_8).unwrap()
    else {
        panic!("expected VirtualHeader");
    };
    assert_eq!(header.inspected_len(), LAYOUT_PROPERTIES_OFFSET);
}

#[rstest]
#[case::one_byte_max(0xff, 4, 1, &[0xff, 4])]
#[case::two_byte_min(0x100, 4, 2, &[0, 1, 4, 0])]
#[case::two_byte_max(0xffff, 8, 2, &[0xff, 0xff, 8, 0])]
#[case::three_byte_min(0x1_0000, 4, 3, &[0, 0, 1, 4, 0, 0])]
#[case::three_byte_max(0xff_ffff, 8, 3, &[0xff, 0xff, 0xff, 8, 0, 0])]
#[case::four_byte_min(0x100_0000, 4, 4, &[0, 0, 0, 1, 4, 0, 0, 0])]
#[case::four_byte_max(u32::MAX, 8, 4, &[0xff, 0xff, 0xff, 0xff, 8, 0, 0, 0])]
#[case::element_size(2, 0x1_0000, 3, &[2, 0, 0, 0, 0, 1])]
fn a_chunked_layout_uses_the_minimum_width_of_its_largest_dimension(
    #[case] dimension: u32,
    #[case] element_size: u32,
    #[case] width: u8,
    #[case] encoded: &[u8],
) {
    let message = write::DataLayout::chunked(
        ChunkedLayoutFlags::NONE,
        &[dimension],
        element_size,
        ChunkIndexV4::SingleChunk {
            filtered: None,
            address: Some(RelativeAddress::new(0x1000)),
        },
        WIDTHS_8_8,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let mut expected = vec![
        data_layout::VERSION_FOUR,
        data_layout::CHUNKED_CLASS,
        data_layout::NO_CHUNKED_FLAGS,
        2,
        width,
    ];
    expected.extend_from_slice(encoded);
    expected.push(data_layout::SINGLE_CHUNK_INDEX);
    expected.extend_from_slice(&0x1000u64.to_le_bytes());
    assert_eq!(message, expected);
}

#[rstest]
#[case::zero(0)]
#[case::nine(9)]
#[case::maximum(u8::MAX)]
fn a_chunked_layout_rejects_an_unrepresentable_dimension_width(#[case] width: u8) {
    let err = DataLayout::decode_frame(
        &[
            data_layout::VERSION_FOUR,
            data_layout::CHUNKED_CLASS,
            data_layout::NO_CHUNKED_FLAGS,
            2,
            width,
        ],
        WIDTHS_8_8,
    )
    .unwrap_err();
    let FormatError::InvalidChunkGeometry(reason) = err else {
        panic!("expected InvalidChunkGeometry, got {err:?}");
    };
    assert_eq!(
        reason,
        "chunk dimension encoding length must be between 1 and 8 bytes"
    );
}

#[rstest]
#[case::three(3)]
#[case::five(5)]
#[case::six(6)]
#[case::seven(7)]
fn a_chunked_layout_reports_truncated_dimensions(#[case] width: u8) {
    let err = DataLayout::decode_frame(
        &[
            data_layout::VERSION_FOUR,
            data_layout::CHUNKED_CLASS,
            data_layout::NO_CHUNKED_FLAGS,
            2,
            width,
            1,
        ],
        WIDTHS_8_8,
    )
    .unwrap_err();
    let FormatError::UnexpectedEof {
        expected,
        available,
    } = err
    else {
        panic!("expected UnexpectedEof, got {err:?}");
    };
    assert_eq!(expected, 5 + 2 * usize::from(width));
    assert_eq!(available, 6);
}

#[rstest]
#[case::single_chunk(
    ChunkIndexV4::SingleChunk { filtered: None, address: Some(RelativeAddress::new(0x1000)) },
    ChunkedLayoutFlags::NONE,
    ChunkIndexLayout::SingleChunk { filtered: None, address: Some(RelativeAddress::new(0x1000)) }
)]
#[case::filtered_single_chunk(
    ChunkIndexV4::SingleChunk { filtered: Some(FILTERED), address: Some(RelativeAddress::new(0x1000)) },
    ChunkedLayoutFlags::new(SINGLE_INDEX_WITH_FILTER),
    ChunkIndexLayout::SingleChunk { filtered: Some(FILTERED), address: Some(RelativeAddress::new(0x1000)) }
)]
#[case::fixed_array(
    ChunkIndexV4::FixedArray { page_bits: FIXED_ARRAY_PAGE_BITS, address: Some(RelativeAddress::new(0x1000)) },
    ChunkedLayoutFlags::NONE,
    ChunkIndexLayout::FixedArray { address: Some(RelativeAddress::new(0x1000)) }
)]
#[case::extensible_array(
    ChunkIndexV4::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x1000)) },
    ChunkedLayoutFlags::NONE,
    ChunkIndexLayout::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x1000)) }
)]
fn an_encoded_chunked_layout_parses_back_to_its_index(
    #[values(OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
    #[case] info: ChunkIndexV4,
    #[case] flags: ChunkedLayoutFlags,
    #[case] index: ChunkIndexLayout,
) {
    let widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Four,
    };
    let message = write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[20], 8, info, widths)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(
        DataLayout::decode_frame(&message, widths)
            .unwrap()
            .into_layout(),
        DataLayout::Chunked {
            flags,
            chunk_dimensions: vec![20, 8],
            index,
        }
    );
}

#[rstest]
#[case::extensible_array_with_unfiltered_partial_chunks(
    ChunkIndexV4::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x1000)) },
    DONT_FILTER_PARTIAL_BOUND_CHUNKS,
    DONT_FILTER_PARTIAL_BOUND_CHUNKS
)]
#[case::extensible_array_with_a_single_index_flag(
    ChunkIndexV4::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x1000)) },
    DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER,
    DONT_FILTER_PARTIAL_BOUND_CHUNKS
)]
#[case::unfiltered_single_chunk_with_a_single_index_flag(
    ChunkIndexV4::SingleChunk { filtered: None, address: Some(RelativeAddress::new(0x1000)) },
    SINGLE_INDEX_WITH_FILTER,
    0
)]
#[case::filtered_single_chunk_with_unfiltered_partial_chunks(
    ChunkIndexV4::SingleChunk { filtered: Some(FILTERED), address: Some(RelativeAddress::new(0x1000)) },
    DONT_FILTER_PARTIAL_BOUND_CHUNKS,
    DONT_FILTER_PARTIAL_BOUND_CHUNKS | SINGLE_INDEX_WITH_FILTER
)]
fn a_chunked_layout_stores_the_given_flags_and_the_single_index_flag_of_its_index(
    #[case] info: ChunkIndexV4,
    #[case] given: u8,
    #[case] stored: u8,
) {
    let message =
        write::DataLayout::chunked(ChunkedLayoutFlags::new(given), &[20], 8, info, WIDTHS_8_8)
            .unwrap()
            .to_bytes()
            .unwrap();
    assert_eq!(message[LAYOUT_PROPERTIES_OFFSET], stored);
    let DataLayout::Chunked { flags, .. } = DataLayout::decode_frame(&message, WIDTHS_8_8)
        .unwrap()
        .into_layout()
    else {
        panic!("expected a chunked layout");
    };
    assert_eq!(flags, ChunkedLayoutFlags::new(stored));
}

#[rstest]
#[case::fixed_array(
    ChunkIndexV4::FixedArray { page_bits: FIXED_ARRAY_PAGE_BITS, address: Some(RelativeAddress::new(0x4000)) },
    &[CHUNK_INDEX_FIXED_ARRAY, FIXED_ARRAY_PAGE_BITS]
)]
#[case::extensible_array(
    ChunkIndexV4::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x4000)) },
    &[CHUNK_INDEX_EXTENSIBLE_ARRAY, 32, 4, 4, 16, 10]
)]
fn an_array_layout_stores_the_parameters_the_array_header_does(
    #[case] info: ChunkIndexV4,
    #[case] indexing: &[u8],
) {
    let message = write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[10], 8, info, WIDTHS_8_8)
        .unwrap()
        .to_bytes()
        .unwrap();
    let mut expected = vec![4, LAYOUT_CLASS_CHUNKED, 0, 2, 1, 10, 8];
    expected.extend_from_slice(indexing);
    expected.extend_from_slice(&0x4000u64.to_le_bytes());
    assert_eq!(message, expected);
}

#[rstest]
#[case::one_byte(255, 1)]
#[case::two_bytes(256, 2)]
#[case::three_bytes(65_536, 3)]
#[case::four_bytes(16_777_216, 4)]
fn a_dimension_takes_the_narrowest_width_that_holds_the_largest(
    #[case] largest: u32,
    #[case] width: u8,
) {
    let message = write::DataLayout::chunked(
        ChunkedLayoutFlags::NONE,
        &[1, largest],
        1,
        ChunkIndexV4::FixedArray {
            page_bits: FIXED_ARRAY_PAGE_BITS,
            address: Some(RelativeAddress::new(0)),
        },
        WIDTHS_8_8,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    assert_eq!(message[4], width);
    let DataLayout::Chunked {
        chunk_dimensions, ..
    } = DataLayout::decode_frame(&message, WIDTHS_8_8)
        .unwrap()
        .into_layout()
    else {
        panic!("expected a chunked layout");
    };
    assert_eq!(chunk_dimensions, vec![1, u64::from(largest), 1]);
}

#[test]
fn a_chunked_layout_of_more_dimensions_than_its_field_holds_is_an_error() {
    let err = write::DataLayout::chunked(
        ChunkedLayoutFlags::NONE,
        &[1; 255],
        1,
        ChunkIndexV4::FixedArray {
            page_bits: FIXED_ARRAY_PAGE_BITS,
            address: Some(RelativeAddress::new(0)),
        },
        WIDTHS_8_8,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::InvalidChunkGeometry(
            "a chunked layout message stores at most 254 chunk dimensions"
        )
    );
}

#[rstest]
fn an_encoded_contiguous_layout_parses_back_to_its_address_and_size(
    #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
    #[values(OffsetWidth::Two, OffsetWidth::Eight)] offset_width: OffsetWidth,
    #[values(LengthWidth::Four, LengthWidth::Eight)] length_width: LengthWidth,
) {
    let widths = FormatWidths {
        offsets: offset_width,
        lengths: length_width,
    };
    let message =
        write::DataLayout::contiguous(version, Some(RelativeAddress::new(0x800)), 24, widths)
            .unwrap()
            .to_bytes()
            .unwrap();
    assert_eq!(message[0], version.get());
    assert_eq!(
        DataLayout::decode_frame(&message, widths)
            .unwrap()
            .into_layout(),
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x800)),
            size: 24,
        }
    );
}

#[test]
fn an_undefined_contiguous_address_parses_back_as_none() {
    let widths = FormatWidths::from_sizes(4, 8).unwrap();
    let message = write::DataLayout::contiguous(LayoutVersion::Four, None, 0, widths)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(
        DataLayout::decode_frame(&message, widths)
            .unwrap()
            .into_layout(),
        DataLayout::Contiguous {
            address: None,
            size: 0,
        }
    );
}

#[rstest]
fn an_encoded_compact_layout_parses_back_to_its_data(
    #[values(LayoutVersion::Three, LayoutVersion::Four)] version: LayoutVersion,
) {
    let message = write::DataLayout::compact(version, &[1, 2, 3])
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(message[0], version.get());
    assert_eq!(
        DataLayout::decode_frame(&message, WIDTHS_8_8)
            .unwrap()
            .into_layout(),
        DataLayout::Compact {
            data: vec![1, 2, 3]
        }
    );
}

#[rstest]
#[case::at_the_limit(
    OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET,
    Ok(OBJECT_HEADER_MESSAGE_MAX)
)]
#[case::past_the_limit(
    OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET + 1,
    Err(FormatError::ObjectHeaderMessageTooLarge {
        message_type: MessageType::DATA_LAYOUT.to_u16(),
        size: OBJECT_HEADER_MESSAGE_MAX + 1,
    })
)]
fn a_compact_layout_is_an_error_only_past_the_message_size_field(
    #[case] data_len: usize,
    #[case] expected: Result<usize, FormatError>,
) {
    assert_eq!(
        write::DataLayout::compact(LayoutVersion::Four, &vec![0; data_len])
            .map(|layout| layout.encoded_size()),
        expected
    );
}

const FILTERED: FilteredSingleChunk = FilteredSingleChunk {
    filtered_size: 500,
    filter_mask: 3,
};

#[rstest]
#[case::v3(LayoutVersion::Three)]
#[case::v4(LayoutVersion::Four)]
fn compact_decode_prefix_and_frame_track_exact_consumed_bytes(#[case] version: LayoutVersion) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let exact = write::DataLayout::compact(version, &[0xaa, 0xbb, 0xcc])
        .unwrap()
        .to_bytes()
        .unwrap();
    let framed = read::DataLayout::decode_frame(&exact, widths).unwrap();
    assert_eq!(framed.version(), version);
    assert_eq!(framed.compact_data_range(), Some(4..7));
    assert_eq!(framed.chunked(), None);
    assert_eq!(framed.index_fields(), None);
    assert_eq!(
        framed.to_layout(),
        DataLayout::Compact {
            data: vec![0xaa, 0xbb, 0xcc],
        }
    );

    FrameSpec::new(&exact).check_trailing_bytes(&[0xde, 0xad], |with_tail| {
        let parsed = read::DataLayout::decode_prefix(with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        assert_eq!(parsed.into_value(), framed);
        assert_eq!(
            read::DataLayout::decode_frame(with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    });
}

#[rstest]
#[case::v3_two_two(LayoutVersion::Three, OffsetWidth::Two, LengthWidth::Two)]
#[case::v4_two_four(LayoutVersion::Four, OffsetWidth::Two, LengthWidth::Four)]
#[case::v3_two_eight(LayoutVersion::Three, OffsetWidth::Two, LengthWidth::Eight)]
#[case::v4_four_two(LayoutVersion::Four, OffsetWidth::Four, LengthWidth::Two)]
#[case::v3_four_four(LayoutVersion::Three, OffsetWidth::Four, LengthWidth::Four)]
#[case::v4_four_eight(LayoutVersion::Four, OffsetWidth::Four, LengthWidth::Eight)]
#[case::v3_eight_two(LayoutVersion::Three, OffsetWidth::Eight, LengthWidth::Two)]
#[case::v4_eight_four(LayoutVersion::Four, OffsetWidth::Eight, LengthWidth::Four)]
#[case::v3_eight_eight(LayoutVersion::Three, OffsetWidth::Eight, LengthWidth::Eight)]
#[case::v4_eight_eight(LayoutVersion::Four, OffsetWidth::Eight, LengthWidth::Eight)]
fn contiguous_decode_prefix_and_frame_track_exact_consumed_bytes(
    #[case] version: LayoutVersion,
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let exact =
        write::DataLayout::contiguous(version, Some(RelativeAddress::new(0x1200)), 96, widths)
            .unwrap()
            .to_bytes()
            .unwrap();
    let framed = read::DataLayout::decode_frame(&exact, widths).unwrap();
    assert_eq!(framed.version(), version);
    assert_eq!(framed.compact_data_range(), None);
    assert_eq!(framed.chunked(), None);
    assert_eq!(
        framed.to_layout(),
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x1200)),
            size: 96,
        }
    );

    FrameSpec::new(&exact).check_trailing_bytes(&[0x5a], |with_tail| {
        let parsed = read::DataLayout::decode_prefix(with_tail, widths).unwrap();
        assert_eq!(parsed.consumed(), exact.len());
        assert_eq!(parsed.into_value(), framed);
        assert_eq!(
            read::DataLayout::decode_frame(with_tail, widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            }
        );
    });
}

#[rstest]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
fn v3_chunked_decode_prefix_and_frame_retain_wire_facts(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let mut exact = vec![LAYOUT_VERSION_3, LAYOUT_CLASS_CHUNKED, 3];
    exact.extend_from_slice(&0x2400_u64.to_le_bytes()[..usize::from(offsets.get())]);
    exact.extend_from_slice(&16_u32.to_le_bytes());
    exact.extend_from_slice(&32_u32.to_le_bytes());
    exact.extend_from_slice(&8_u32.to_le_bytes());
    let mut with_tail = exact.clone();
    with_tail.extend_from_slice(&[0xff, 0x00]);

    let parsed = read::DataLayout::decode_prefix(&with_tail, widths).unwrap();
    assert_eq!(parsed.consumed(), exact.len());
    let decoded = parsed.into_value();
    assert_eq!(decoded.version(), LayoutVersion::Three);
    let chunked = decoded.chunked().unwrap();
    assert_eq!(chunked.flags(), ChunkedLayoutFlags::NONE);
    assert_eq!(chunked.dimension_width(), ChunkDimensionWidth::FOUR);
    assert_eq!(chunked.chunk_dimensions(), &[16, 32, 8]);
    assert_eq!(
        chunked.index(),
        ChunkIndexLayout::BTreeV1 {
            address: Some(RelativeAddress::new(0x2400)),
        }
    );
    assert_eq!(
        chunked.index_parameters(),
        read::ChunkIndexParameters::BTreeV1
    );
    assert_eq!(chunked.index_fields(), None);

    assert_eq!(
        read::DataLayout::decode_frame(&exact, widths).unwrap(),
        decoded
    );
    assert_eq!(
        read::DataLayout::decode_frame(&with_tail, widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: exact.len(),
            frame_len: with_tail.len(),
        }
    );
}

#[rstest]
#[case::single_filtered_two_two(CHUNK_INDEX_SINGLE_CHUNK, true, 2, 2, 1)]
#[case::single_filtered_two_four(CHUNK_INDEX_SINGLE_CHUNK, true, 2, 4, 2)]
#[case::single_filtered_two_eight(CHUNK_INDEX_SINGLE_CHUNK, true, 2, 8, 3)]
#[case::single_filtered_four_two(CHUNK_INDEX_SINGLE_CHUNK, true, 4, 2, 4)]
#[case::single_filtered_four_four(CHUNK_INDEX_SINGLE_CHUNK, true, 4, 4, 5)]
#[case::single_filtered_four_eight(CHUNK_INDEX_SINGLE_CHUNK, true, 4, 8, 6)]
#[case::single_filtered_eight_two(CHUNK_INDEX_SINGLE_CHUNK, true, 8, 2, 7)]
#[case::single_filtered_eight_four(CHUNK_INDEX_SINGLE_CHUNK, true, 8, 4, 8)]
#[case::single_filtered_eight_eight(CHUNK_INDEX_SINGLE_CHUNK, true, 8, 8, 1)]
#[case::single_unfiltered_two(CHUNK_INDEX_SINGLE_CHUNK, false, 2, 8, 1)]
#[case::single_unfiltered_four(CHUNK_INDEX_SINGLE_CHUNK, false, 4, 2, 4)]
#[case::single_unfiltered_eight(CHUNK_INDEX_SINGLE_CHUNK, false, 8, 4, 8)]
#[case::implicit_two(CHUNK_INDEX_IMPLICIT, false, 2, 4, 2)]
#[case::implicit_four(CHUNK_INDEX_IMPLICIT, false, 4, 8, 5)]
#[case::implicit_eight(CHUNK_INDEX_IMPLICIT, false, 8, 2, 7)]
#[case::fixed_array_two(CHUNK_INDEX_FIXED_ARRAY, false, 2, 2, 3)]
#[case::fixed_array_four(CHUNK_INDEX_FIXED_ARRAY, false, 4, 4, 6)]
#[case::fixed_array_eight(CHUNK_INDEX_FIXED_ARRAY, false, 8, 8, 8)]
#[case::extensible_array_two(CHUNK_INDEX_EXTENSIBLE_ARRAY, false, 2, 8, 1)]
#[case::extensible_array_four(CHUNK_INDEX_EXTENSIBLE_ARRAY, false, 4, 2, 4)]
#[case::extensible_array_eight(CHUNK_INDEX_EXTENSIBLE_ARRAY, false, 8, 4, 7)]
#[case::btree_v2_two(CHUNK_INDEX_BTREE_V2, false, 2, 4, 2)]
#[case::btree_v2_four(CHUNK_INDEX_BTREE_V2, false, 4, 8, 5)]
#[case::btree_v2_eight(CHUNK_INDEX_BTREE_V2, false, 8, 2, 8)]
fn v4_chunked_decode_prefix_and_frame_cover_all_index_types_and_widths(
    #[case] index_type: u8,
    #[case] filtered: bool,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] dimension_width: u8,
) {
    let flags = if filtered {
        SINGLE_INDEX_WITH_FILTER
    } else {
        0
    };
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let offsets = widths.offsets;
    let lengths = widths.lengths;
    let dim_w = usize::from(dimension_width);
    let mut exact = vec![
        LAYOUT_VERSION_4,
        LAYOUT_CLASS_CHUNKED,
        flags,
        2,
        dimension_width,
    ];
    exact.extend_from_slice(&12_u64.to_le_bytes()[..dim_w]);
    exact.extend_from_slice(&8_u64.to_le_bytes()[..dim_w]);
    exact.push(index_type);
    let info_start = exact.len();
    match index_type {
        CHUNK_INDEX_SINGLE_CHUNK if filtered => {
            exact.extend_from_slice(&0x1234_u64.to_le_bytes()[..usize::from(lengths.get())]);
            exact.extend_from_slice(&0x0000_0005_u32.to_le_bytes());
        }
        CHUNK_INDEX_SINGLE_CHUNK | CHUNK_INDEX_IMPLICIT => {}
        CHUNK_INDEX_FIXED_ARRAY => exact.push(11),
        CHUNK_INDEX_EXTENSIBLE_ARRAY => exact.extend_from_slice(&[32, 4, 4, 16, 10]),
        CHUNK_INDEX_BTREE_V2 => {
            exact.extend_from_slice(&2048_u32.to_le_bytes());
            exact.extend_from_slice(&[100, 40]);
        }
        other => panic!("unexpected index type {other}"),
    }
    let address_start = exact.len();
    exact.extend_from_slice(&0x3400_u64.to_le_bytes()[..usize::from(offsets.get())]);
    let mut with_tail = exact.clone();
    with_tail.extend_from_slice(&[0xaa, 0xbb]);

    let parsed = read::DataLayout::decode_prefix(&with_tail, widths).unwrap();
    assert_eq!(parsed.consumed(), exact.len());
    let decoded = parsed.into_value();
    assert_eq!(decoded.version(), LayoutVersion::Four);
    let chunked = decoded.chunked().unwrap();
    assert_eq!(chunked.dimension_width().get(), dimension_width);
    assert_eq!(chunked.chunk_dimensions(), &[12, 8]);
    assert_eq!(
        chunked.index().address(),
        Some(RelativeAddress::new(0x3400))
    );

    match index_type {
        CHUNK_INDEX_SINGLE_CHUNK => {
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::SingleChunk
            );
            let Some(ChunkIndexFields::SingleChunk(field)) = chunked.index_fields() else {
                panic!("expected SingleChunk field");
            };
            assert_eq!(field.range(), info_start..exact.len());
        }
        CHUNK_INDEX_IMPLICIT => {
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::Implicit
            );
            assert_eq!(chunked.index_fields(), None);
        }
        CHUNK_INDEX_FIXED_ARRAY => {
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::FixedArray { page_bits: 11 }
            );
            let Some(ChunkIndexFields::FixedArray { page_bits, address }) = chunked.index_fields()
            else {
                panic!("expected FixedArray field");
            };
            assert_eq!(*page_bits, 11);
            assert_eq!(address.range(), address_start..exact.len());
        }
        CHUNK_INDEX_EXTENSIBLE_ARRAY => {
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::ExtensibleArray {
                    creation: ExtensibleArrayCreationParameters::canonical(),
                }
            );
            let Some(ChunkIndexFields::ExtensibleArray(address)) = chunked.index_fields() else {
                panic!("expected ExtensibleArray field");
            };
            assert_eq!(address.range(), address_start..exact.len());
        }
        CHUNK_INDEX_BTREE_V2 => {
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::BTreeV2(BTreeV2IndexParameters {
                    node_size: 2048,
                    split_percent: 100,
                    merge_percent: 40,
                })
            );
            assert_eq!(chunked.index_fields(), None);
        }
        other => panic!("unexpected index type {other}"),
    }

    assert_eq!(
        read::DataLayout::decode_frame(&exact, widths).unwrap(),
        decoded
    );
    assert_eq!(
        read::DataLayout::decode_frame(&with_tail, widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: exact.len(),
            frame_len: with_tail.len(),
        }
    );
}

#[test]
fn virtual_layout_is_rejected_by_complete_codecs_and_separated_by_inspection() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let header_only = [LAYOUT_VERSION_4, LAYOUT_CLASS_VIRTUAL];
    let with_vds_body = [
        LAYOUT_VERSION_4,
        LAYOUT_CLASS_VIRTUAL,
        0x00,
        0x10,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
    ];

    for bytes in [&header_only[..], &with_vds_body[..]] {
        assert_eq!(
            read::DataLayout::decode_prefix(bytes, widths).unwrap_err(),
            FormatError::UnsupportedVirtualLayout
        );
        assert_eq!(
            read::DataLayout::decode_frame(bytes, widths).unwrap_err(),
            FormatError::UnsupportedVirtualLayout
        );
        let DataLayoutInspection::VirtualHeader(header) =
            DataLayout::inspect_prefix(bytes, widths).unwrap()
        else {
            panic!("expected VirtualHeader inspection");
        };
        assert_eq!(header.inspected_len(), LAYOUT_PROPERTIES_OFFSET);
        let DataLayoutBody::VirtualHeader(body_header) =
            DataLayout::inspect_body(BorrowedBody::exact_object(bytes), widths).unwrap()
        else {
            panic!("expected VirtualHeader body inspection");
        };
        assert_eq!(body_header.inspected_len(), LAYOUT_PROPERTIES_OFFSET);
    }
}

#[test]
fn object_header_record_layout_body_retains_allocated_tail_while_exact_object_rejects_it() {
    let widths = FormatWidths::from_sizes(4, 4).unwrap();
    let exact = write::DataLayout::contiguous(
        LayoutVersion::Four,
        Some(RelativeAddress::new(0x400)),
        64,
        widths,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let mut allocated = exact.clone();
    allocated.extend_from_slice(&[0xaa, 0xbb, 0xcc]);

    let record_layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    let record_bytes = HeaderMessage::raw(
        record_layout,
        MessageFlags::NONE,
        0,
        MessageType::DATA_LAYOUT,
        &allocated,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let record = record_layout
        .next_message(&record_bytes, 0)
        .unwrap()
        .unwrap();

    let DataLayoutBody::Complete(typed) =
        DataLayout::inspect_body(record.body_with_origin(), widths).unwrap()
    else {
        panic!("expected Complete layout body");
    };
    assert_eq!(typed.consumed(), exact.len());
    assert_eq!(typed.tail(), &[0xaa, 0xbb, 0xcc]);
    assert_eq!(typed.tail_range(), exact.len()..allocated.len());
    assert_eq!(
        typed.value().to_layout(),
        DataLayout::Contiguous {
            address: Some(RelativeAddress::new(0x400)),
            size: 64,
        }
    );

    let exact_body = DataLayout::inspect_body(BorrowedBody::exact_object(&exact), widths).unwrap();
    let DataLayoutBody::Complete(exact_typed) = exact_body else {
        panic!("expected Complete exact layout body");
    };
    assert!(exact_typed.tail().is_empty());

    assert_eq!(
        DataLayout::inspect_body(BorrowedBody::exact_object(&allocated), widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: exact.len(),
            frame_len: allocated.len(),
        }
    );
}

#[rstest]
#[case::v3_empty(LayoutVersion::Three, &[])]
#[case::v3_nonempty(LayoutVersion::Three, &[0x11, 0x22, 0x33])]
#[case::v4_empty(LayoutVersion::Four, &[])]
#[case::v4_nonempty(LayoutVersion::Four, &[0xaa, 0xbb, 0xcc, 0xdd])]
fn compact_layout_encodes_into_bounded_slice_and_round_trips(
    #[case] version: LayoutVersion,
    #[case] payload: &[u8],
) {
    let layout = write::DataLayout::compact(version, payload).unwrap();
    let len = layout.encoded_len();
    assert_eq!(len, COMPACT_DATA_OFFSET + payload.len());
    assert_eq!(layout.encoded_size(), len);
    assert_eq!(layout.version(), version);
    assert_eq!(layout.compact_data_range(), Some(COMPACT_DATA_OFFSET..len));
    assert_eq!(layout.index_fields(), None);

    let mut short = vec![0xa5; len - 1];
    assert_eq!(
        layout.encode_into(&mut short),
        Err(UnexpectedEof::new(len, len - 1))
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));

    let mut output = vec![0x5a; len + 1];
    assert_eq!(layout.encode_into(&mut output), Ok(len));
    assert_eq!(output[len], 0x5a);
    assert_eq!(&output[..len], layout.to_bytes().unwrap().as_slice());

    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let decoded = read::DataLayout::decode_frame(&output[..len], widths).unwrap();
    assert_eq!(decoded.version(), version);
    assert_eq!(decoded.compact_data_range(), layout.compact_data_range());
    assert_eq!(
        decoded.into_layout(),
        DataLayout::Compact {
            data: payload.to_vec(),
        }
    );
}

#[rstest]
#[case::at_limit(
    OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET,
    Ok(OBJECT_HEADER_MESSAGE_MAX)
)]
#[case::past_limit(
    OBJECT_HEADER_MESSAGE_MAX - COMPACT_DATA_OFFSET + 1,
    Err(FormatError::ObjectHeaderMessageTooLarge {
        message_type: MessageType::DATA_LAYOUT.to_u16(),
        size: OBJECT_HEADER_MESSAGE_MAX + 1,
    })
)]
fn compact_layout_rejects_payloads_past_message_limit(
    #[case] data_len: usize,
    #[case] expected: Result<usize, FormatError>,
) {
    let payload = vec![0_u8; data_len];
    assert_eq!(
        write::DataLayout::compact(LayoutVersion::Four, &payload)
            .map(|layout| layout.encoded_len()),
        expected
    );
}

#[rstest]
#[case::v3_defined_two_two(LayoutVersion::Three, 2, 2, Some(CONTIGUOUS_ADDRESS))]
#[case::v4_defined_two_four(LayoutVersion::Four, 2, 4, Some(CONTIGUOUS_ADDRESS))]
#[case::v3_defined_two_eight(LayoutVersion::Three, 2, 8, Some(CONTIGUOUS_ADDRESS))]
#[case::v4_defined_four_two(LayoutVersion::Four, 4, 2, Some(CONTIGUOUS_ADDRESS))]
#[case::v3_defined_four_four(LayoutVersion::Three, 4, 4, Some(CONTIGUOUS_ADDRESS))]
#[case::v4_defined_four_eight(LayoutVersion::Four, 4, 8, Some(CONTIGUOUS_ADDRESS))]
#[case::v3_defined_eight_two(LayoutVersion::Three, 8, 2, Some(CONTIGUOUS_ADDRESS))]
#[case::v4_defined_eight_four(LayoutVersion::Four, 8, 4, Some(CONTIGUOUS_ADDRESS))]
#[case::v3_defined_eight_eight(LayoutVersion::Three, 8, 8, Some(CONTIGUOUS_ADDRESS))]
#[case::v4_undefined_two_eight(LayoutVersion::Four, 2, 8, None)]
#[case::v3_undefined_four_two(LayoutVersion::Three, 4, 2, None)]
#[case::v4_undefined_eight_four(LayoutVersion::Four, 8, 4, None)]
fn contiguous_layout_encodes_into_bounded_slice_and_round_trips(
    #[case] version: LayoutVersion,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] address: Option<RelativeAddress>,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let offsets = widths.offsets;
    let lengths = widths.lengths;
    let size = if address.is_some() { 0x0456 } else { 0 };
    let layout = write::DataLayout::contiguous(version, address, size, widths).unwrap();
    let len = layout.encoded_len();
    assert_eq!(
        len,
        LAYOUT_PROPERTIES_OFFSET + usize::from(offsets.get()) + usize::from(lengths.get())
    );
    assert_eq!(layout.version(), version);
    assert_eq!(layout.compact_data_range(), None);
    assert_eq!(layout.index_fields(), None);

    let mut short = vec![0xa5; len - 1];
    assert_eq!(
        layout.encode_into(&mut short),
        Err(UnexpectedEof::new(len, len - 1))
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));

    let mut output = vec![0x5a; len + 1];
    assert_eq!(layout.encode_into(&mut output), Ok(len));
    assert_eq!(output[len], 0x5a);
    assert_eq!(&output[..len], layout.to_bytes().unwrap().as_slice());

    let decoded = read::DataLayout::decode_frame(&output[..len], widths).unwrap();
    assert_eq!(decoded.version(), version);
    assert_eq!(
        decoded.into_layout(),
        DataLayout::Contiguous { address, size }
    );
}

#[rstest]
#[case::two_address_overflow(
    OffsetWidth::Two,
    LengthWidth::Eight,
    Some(RelativeAddress::new(0x1_0000)),
    1,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::four_address_overflow(
    OffsetWidth::Four,
    LengthWidth::Eight,
    Some(RelativeAddress::new(0x1_0000_0000)),
    1,
    FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 }
)]
#[case::two_defined_undefined(
    OffsetWidth::Two,
    LengthWidth::Eight,
    Some(RelativeAddress::new(0xffff)),
    1,
    FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 }
)]
#[case::four_defined_undefined(
    OffsetWidth::Four,
    LengthWidth::Eight,
    Some(RelativeAddress::new(0xffff_ffff)),
    1,
    FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 }
)]
#[case::eight_defined_undefined(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    Some(RelativeAddress::new(u64::MAX)),
    1,
    FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 }
)]
#[case::two_length_overflow(
    OffsetWidth::Eight,
    LengthWidth::Two,
    Some(RelativeAddress::new(0x100)),
    0x1_0000,
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
)]
#[case::four_length_overflow(
    OffsetWidth::Eight,
    LengthWidth::Four,
    Some(RelativeAddress::new(0x100)),
    0x1_0000_0000,
    FormatError::LengthTooLarge { length: 0x1_0000_0000, length_size: 4 }
)]
fn contiguous_layout_rejects_unrepresentable_addresses_and_lengths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] address: Option<RelativeAddress>,
    #[case] size: u64,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths { offsets, lengths };
    assert_eq!(
        write::DataLayout::contiguous(LayoutVersion::Four, address, size, widths).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::single_filtered_two_two(SINGLE_FILTERED_INDEX, 2, 2, 1)]
#[case::single_filtered_two_four(SINGLE_FILTERED_INDEX, 2, 4, 2)]
#[case::single_filtered_two_eight(SINGLE_FILTERED_INDEX, 2, 8, 3)]
#[case::single_filtered_four_two(SINGLE_FILTERED_INDEX, 4, 2, 4)]
#[case::single_filtered_four_four(SINGLE_FILTERED_INDEX, 4, 4, 5)]
#[case::single_filtered_four_eight(SINGLE_FILTERED_INDEX, 4, 8, 6)]
#[case::single_filtered_eight_two(SINGLE_FILTERED_INDEX, 8, 2, 7)]
#[case::single_filtered_eight_four(SINGLE_FILTERED_INDEX, 8, 4, 8)]
#[case::single_filtered_eight_eight(SINGLE_FILTERED_INDEX, 8, 8, 1)]
#[case::single_unallocated_two(SINGLE_UNALLOCATED_INDEX, 2, 8, 2)]
#[case::single_unallocated_four(SINGLE_UNALLOCATED_INDEX, 4, 2, 5)]
#[case::single_unallocated_eight(SINGLE_UNALLOCATED_INDEX, 8, 4, 8)]
#[case::single_unfiltered_two(SINGLE_UNFILTERED_INDEX, 2, 8, 1)]
#[case::single_unfiltered_four(SINGLE_UNFILTERED_INDEX, 4, 2, 4)]
#[case::single_unfiltered_eight(SINGLE_UNFILTERED_INDEX, 8, 4, 8)]
#[case::implicit_two(IMPLICIT_INDEX, 2, 4, 2)]
#[case::implicit_four(IMPLICIT_INDEX, 4, 8, 5)]
#[case::implicit_eight(IMPLICIT_INDEX, 8, 2, 7)]
#[case::fixed_array_two(FIXED_ARRAY_INDEX, 2, 2, 3)]
#[case::fixed_array_four(FIXED_ARRAY_INDEX, 4, 4, 6)]
#[case::fixed_array_eight(FIXED_ARRAY_INDEX, 8, 8, 8)]
#[case::extensible_array_two(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: Some(RelativeAddress::new(0x2400)),
    },
    2,
    8,
    1
)]
#[case::extensible_array_four(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: Some(RelativeAddress::new(0x2400)),
    },
    4,
    2,
    4
)]
#[case::extensible_array_eight(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: Some(RelativeAddress::new(0x2400)),
    },
    8,
    4,
    7
)]
#[case::btree_v2_two(BTREE_V2_INDEX, 2, 4, 2)]
#[case::btree_v2_four(BTREE_V2_INDEX, 4, 8, 5)]
#[case::btree_v2_eight(BTREE_V2_INDEX, 8, 2, 8)]
fn chunked_v4_layout_round_trips_across_index_types_and_widths(
    #[case] index: ChunkIndexV4,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] raw_dim_width: u8,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let dim_width = ChunkDimensionWidth::try_from(raw_dim_width).unwrap();
    let largest = 1_u64 << (8 * (usize::from(raw_dim_width) - 1));
    let dims = [largest, 8];
    let layout = write::DataLayout::chunked_v4(
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        &dims,
        Some(dim_width),
        index,
        widths,
    )
    .unwrap();
    let len = layout.encoded_len();

    let mut short = vec![0xa5; len - 1];
    assert_eq!(
        layout.encode_into(&mut short),
        Err(UnexpectedEof::new(len, len - 1))
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));

    let mut output = vec![0x5a; len + 1];
    assert_eq!(layout.encode_into(&mut output), Ok(len));
    assert_eq!(output[len], 0x5a);
    assert_eq!(&output[..len], layout.to_bytes().unwrap().as_slice());

    let decoded = read::DataLayout::decode_frame(&output[..len], widths).unwrap();
    assert_eq!(decoded.version(), LayoutVersion::Four);
    let chunked = decoded.chunked().unwrap();
    assert_eq!(chunked.dimension_width(), dim_width);
    assert_eq!(chunked.chunk_dimensions(), &dims);
    assert_eq!(layout.index_fields().as_ref(), chunked.index_fields());

    match index {
        ChunkIndexV4::SingleChunk { filtered, address } => {
            assert_eq!(
                chunked.index(),
                ChunkIndexLayout::SingleChunk { filtered, address }
            );
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::SingleChunk
            );
        }
        ChunkIndexV4::Implicit { address } => {
            assert_eq!(chunked.index(), ChunkIndexLayout::Implicit { address });
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::Implicit
            );
        }
        ChunkIndexV4::FixedArray { page_bits, address } => {
            assert_eq!(chunked.index(), ChunkIndexLayout::FixedArray { address });
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::FixedArray { page_bits }
            );
        }
        ChunkIndexV4::ExtensibleArray { creation, address } => {
            assert_eq!(
                chunked.index(),
                ChunkIndexLayout::ExtensibleArray { creation, address }
            );
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::ExtensibleArray { creation }
            );
        }
        ChunkIndexV4::BTreeV2 {
            parameters,
            address,
        } => {
            assert_eq!(chunked.index(), ChunkIndexLayout::BTreeV2 { address });
            assert_eq!(
                chunked.index_parameters(),
                read::ChunkIndexParameters::BTreeV2(parameters)
            );
        }
    }
}

#[test]
fn chunked_layout_rejects_invalid_dimensions_parameters_and_addresses() {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let implicit = ChunkIndexV4::Implicit { address: None };

    assert_eq!(
        write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[], 4, implicit, widths).unwrap_err(),
        FormatError::InvalidChunkGeometry("chunked layout requires at least one chunk dimension")
    );
    assert_eq!(
        write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[1; 255], 4, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry(
            "a chunked layout message stores at most 254 chunk dimensions"
        )
    );
    assert_eq!(
        write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[0], 4, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry("chunk dimensions must be nonzero")
    );
    assert_eq!(
        write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[4], 0, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry("chunk element size must be nonzero")
    );

    assert_eq!(
        write::DataLayout::chunked_v4(ChunkedLayoutFlags::NONE, &[4], None, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry(
            "chunked layout requires at least one chunk dimension and an element size"
        )
    );
    assert_eq!(
        write::DataLayout::chunked_v4(ChunkedLayoutFlags::NONE, &[1; 256], None, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry(
            "a chunked layout message stores at most 255 dimension entries"
        )
    );
    assert_eq!(
        write::DataLayout::chunked_v4(ChunkedLayoutFlags::NONE, &[4, 0], None, implicit, widths)
            .unwrap_err(),
        FormatError::InvalidChunkGeometry("chunk dimensions must be nonzero")
    );
    assert_eq!(
        write::DataLayout::chunked_v4(
            ChunkedLayoutFlags::NONE,
            &[0x100, 4],
            Some(ChunkDimensionWidth::try_from(1).unwrap()),
            implicit,
            widths
        )
        .unwrap_err(),
        FormatError::InvalidChunkGeometry(
            "chunk dimension exceeds the selected dimension encoding width"
        )
    );

    assert_eq!(
        write::DataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[4],
            4,
            ChunkIndexV4::FixedArray {
                page_bits: 64,
                address: None,
            },
            widths
        )
        .unwrap_err(),
        FormatError::InvalidFixedArrayGeometry
    );
    for parameters in [
        BTreeV2IndexParameters {
            node_size: 0,
            split_percent: 100,
            merge_percent: 40,
        },
        BTreeV2IndexParameters {
            node_size: 512,
            split_percent: 0,
            merge_percent: 40,
        },
        BTreeV2IndexParameters {
            node_size: 512,
            split_percent: 101,
            merge_percent: 40,
        },
        BTreeV2IndexParameters {
            node_size: 512,
            split_percent: 100,
            merge_percent: 0,
        },
        BTreeV2IndexParameters {
            node_size: 512,
            split_percent: 100,
            merge_percent: 101,
        },
    ] {
        assert_eq!(
            write::DataLayout::chunked(
                ChunkedLayoutFlags::NONE,
                &[4],
                4,
                ChunkIndexV4::BTreeV2 {
                    parameters,
                    address: None,
                },
                widths
            )
            .unwrap_err(),
            FormatError::InvalidChunkGeometry("invalid B-tree v2 chunk index parameters")
        );
    }

    assert_eq!(
        write::DataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[4],
            4,
            ChunkIndexV4::SingleChunk {
                filtered: Some(FilteredSingleChunk {
                    filtered_size: 0x1_0000,
                    filter_mask: 0,
                }),
                address: Some(RelativeAddress::new(0x100)),
            },
            widths
        )
        .unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        }
    );
    assert_eq!(
        write::DataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[4],
            4,
            ChunkIndexV4::Implicit {
                address: Some(RelativeAddress::new(0xffff)),
            },
            widths
        )
        .unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: 0xffff,
            offset_size: 2,
        }
    );
    assert_eq!(
        write::DataLayout::chunked(
            ChunkedLayoutFlags::NONE,
            &[4],
            4,
            ChunkIndexV4::Implicit {
                address: Some(RelativeAddress::new(0x1_0000)),
            },
            widths
        )
        .unwrap_err(),
        FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        }
    );
}

#[rstest]
#[case::single_filtered_two_two(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Two, LengthWidth::Two)]
#[case::single_filtered_two_four(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Two, LengthWidth::Four)]
#[case::single_filtered_two_eight(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Two, LengthWidth::Eight)]
#[case::single_filtered_four_two(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Four, LengthWidth::Two)]
#[case::single_filtered_four_four(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Four, LengthWidth::Four)]
#[case::single_filtered_four_eight(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Four, LengthWidth::Eight)]
#[case::single_filtered_eight_two(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Eight, LengthWidth::Two)]
#[case::single_filtered_eight_four(SINGLE_UNALLOCATED_INDEX, OffsetWidth::Eight, LengthWidth::Four)]
#[case::single_filtered_eight_eight(
    SINGLE_UNALLOCATED_INDEX,
    OffsetWidth::Eight,
    LengthWidth::Eight
)]
#[case::single_unfiltered_two(
    ChunkIndexV4::SingleChunk { filtered: None, address: None },
    OffsetWidth::Two,
    LengthWidth::Eight
)]
#[case::single_unfiltered_four(
    ChunkIndexV4::SingleChunk { filtered: None, address: None },
    OffsetWidth::Four,
    LengthWidth::Two
)]
#[case::single_unfiltered_eight(
    ChunkIndexV4::SingleChunk { filtered: None, address: None },
    OffsetWidth::Eight,
    LengthWidth::Four
)]
#[case::fixed_array_two(
    ChunkIndexV4::FixedArray { page_bits: 10, address: None },
    OffsetWidth::Two,
    LengthWidth::Four
)]
#[case::fixed_array_four(
    ChunkIndexV4::FixedArray { page_bits: 10, address: None },
    OffsetWidth::Four,
    LengthWidth::Eight
)]
#[case::fixed_array_eight(
    ChunkIndexV4::FixedArray { page_bits: 10, address: None },
    OffsetWidth::Eight,
    LengthWidth::Two
)]
#[case::extensible_array_two(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: None,
    },
    OffsetWidth::Two,
    LengthWidth::Eight
)]
#[case::extensible_array_four(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: None,
    },
    OffsetWidth::Four,
    LengthWidth::Two
)]
#[case::extensible_array_eight(
    ChunkIndexV4::ExtensibleArray {
        creation: ExtensibleArrayCreationParameters::canonical(),
        address: None,
    },
    OffsetWidth::Eight,
    LengthWidth::Four
)]
fn encoded_index_field_writes_bounded_bytes_and_leaves_short_buffer_unchanged(
    #[case] index: ChunkIndexV4,
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let layout =
        write::DataLayout::chunked(ChunkedLayoutFlags::NONE, &[8], 4, index, widths).unwrap();
    let mut body = layout.to_bytes().unwrap();
    let fields = layout.index_fields().unwrap();
    let new_address = RelativeAddress::new(0x2345);

    let (range, encoded) = match fields {
        ChunkIndexFields::SingleChunk(field) => (
            field.range(),
            field
                .encode(Some(ChunkRecord {
                    address: new_address,
                    stored_size: 0x0567,
                    filter_mask: 3,
                }))
                .unwrap(),
        ),
        ChunkIndexFields::FixedArray { address, .. }
        | ChunkIndexFields::ExtensibleArray(address) => {
            (address.range(), address.encode(Some(new_address)).unwrap())
        }
    };

    assert_eq!(encoded.encoded_len(), range.len());
    let mut short = vec![0xaa; range.len() - 1];
    assert_eq!(
        encoded.encode_into(&mut short),
        Err(UnexpectedEof::new(range.len(), range.len() - 1))
    );
    assert!(short.iter().all(|&byte| byte == 0xaa));

    assert_eq!(
        encoded.encode_into(&mut body[range.clone()]),
        Ok(range.len())
    );
    assert_eq!(&body[range], encoded.as_bytes());

    let decoded = read::DataLayout::decode_frame(&body, widths).unwrap();
    assert_eq!(
        decoded.chunked().unwrap().index().address(),
        Some(new_address)
    );
}

#[test]
fn data_layout_decode_entry_points_delegate_to_decoded_data_layout() {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let exact = write::DataLayout::contiguous(
        LayoutVersion::Four,
        Some(RelativeAddress::new(0x1000)),
        256,
        widths,
    )
    .unwrap()
    .to_bytes()
    .unwrap();

    assert_eq!(
        DataLayout::decode_frame(&exact, widths).unwrap(),
        read::DataLayout::decode_frame(&exact, widths).unwrap()
    );
    FrameSpec::new(&exact).check_trailing_bytes(&[0xaa, 0xbb], |with_tail| {
        assert_eq!(
            DataLayout::decode_prefix(with_tail, widths).unwrap(),
            read::DataLayout::decode_prefix(with_tail, widths).unwrap()
        );
        assert_eq!(
            DataLayout::decode_frame(with_tail, widths),
            Err(FormatError::TrailingMetadataBytes {
                consumed: exact.len(),
                frame_len: with_tail.len(),
            })
        );
    });
}

const CONTIGUOUS_ADDRESS: RelativeAddress = RelativeAddress::new(0x1234);

const SINGLE_UNFILTERED_INDEX: ChunkIndexV4 = ChunkIndexV4::SingleChunk {
    filtered: None,
    address: Some(RelativeAddress::new(0x2400)),
};

const SINGLE_FILTERED_INDEX: ChunkIndexV4 = ChunkIndexV4::SingleChunk {
    filtered: Some(FilteredSingleChunk {
        filtered_size: 0x1234,
        filter_mask: 5,
    }),
    address: Some(RelativeAddress::new(0x2400)),
};

const SINGLE_UNALLOCATED_INDEX: ChunkIndexV4 = ChunkIndexV4::SingleChunk {
    filtered: Some(FilteredSingleChunk {
        filtered_size: 0,
        filter_mask: 0,
    }),
    address: None,
};

const IMPLICIT_INDEX: ChunkIndexV4 = ChunkIndexV4::Implicit {
    address: Some(RelativeAddress::new(0x2400)),
};

const FIXED_ARRAY_INDEX: ChunkIndexV4 = ChunkIndexV4::FixedArray {
    page_bits: 11,
    address: Some(RelativeAddress::new(0x2400)),
};

const BTREE_V2_INDEX: ChunkIndexV4 = ChunkIndexV4::BTreeV2 {
    parameters: BTreeV2IndexParameters {
        node_size: 2048,
        split_percent: 100,
        merge_percent: 40,
    },
    address: Some(RelativeAddress::new(0x2400)),
};

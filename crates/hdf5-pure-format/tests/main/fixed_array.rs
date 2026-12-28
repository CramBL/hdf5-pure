use core::num::NonZeroUsize;

use hdf5_pure_core::__private::{BaseAddressExt as _, FileRange, FileRegion};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    ChunkRecord, DecodeFrame as _, FixedArrayDataBlock, FixedArrayHeader, FixedArrayHeaderLocator,
    FixedArrayPage, FixedArrayPlan, FormatWidths, IndexSlots,
};
use rstest::rstest;
use test_util::checksum;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame};

use crate::conformance;

#[rstest]
fn header_decode_prefix_and_frame_across_widths_and_clients(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
    #[values(0, 512)] base: u64,
) {
    let widths = FormatWidths { offsets, lengths };
    let records = sample_records(3, filtered);
    let slots = IndexSlots::new(&records, &[0, 2, 4], 5).unwrap();
    let (header_bytes, _data_block_bytes) = build_array(widths, 5, 2, filtered, &slots);

    let base = BaseAddress::new(base);
    let locator = FixedArrayHeaderLocator::new(widths, base, RelativeAddress::new(HEADER_ADDR));
    let expected_len = usize::try_from(locator.parse_range().unwrap().length()).unwrap();
    assert_eq!(header_bytes.len(), expected_len);

    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    assert_eq!(header.entries(), 5);
    assert_eq!(header.page_bits(), 2);
    assert_eq!(header.is_filtered(), filtered);
    assert_eq!(header.range(), locator.parse_range().unwrap());
    assert_eq!(
        header.data_block().unwrap().range().start(),
        base.resolve(RelativeAddress::new(DATA_BLOCK_ADDR)).unwrap(),
    );

    conformance::assert_decode_prefix_roundtrip(
        &header_bytes,
        locator,
        &[0xde, 0xad, 0xbe, 0xef],
        &header,
    );
    conformance::assert_decode_frame_roundtrip(
        &header_bytes,
        locator,
        &[0xde, 0xad, 0xbe, 0xef],
        &header,
    );
    assert_eq!(
        locator
            .parse(region(
                locator.parse_range().unwrap().start(),
                &header_bytes
            ))
            .unwrap(),
        header,
    );
}

#[rstest]
fn header_decode_prefix_and_frame_reject_truncated_input(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let (header_bytes, _) = build_array(widths, 3, 2, false, &slots);
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let frame = ChecksummedFrame::new(&header_bytes);

    conformance::assert_decode_prefix_truncated::<FixedArrayHeader, _, _>(
        frame.frame(),
        locator,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: header_bytes.len(),
                    available,
                },
            );
        },
    );
    conformance::assert_decode_frame_truncated::<FixedArrayHeader, _, _>(
        frame.frame(),
        locator,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: header_bytes.len(),
                    available,
                },
            );
        },
    );
}

#[test]
fn header_decode_frame_rejects_bad_signature_and_version() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let (header_bytes, _) = build_array(widths, 3, 2, false, &slots);
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let frame = ChecksummedFrame::new(&header_bytes);

    frame.check_bad_signature(0, b"X", ChecksumUpdate::Restamp, |mutated| {
        assert_eq!(
            FixedArrayHeader::decode_frame(mutated, locator).unwrap_err(),
            FormatError::InvalidFixedArraySignature,
        );
    });
    frame.check_bad_versions(
        4,
        [1, 2, 255],
        ChecksumUpdate::Restamp,
        |version, mutated| {
            assert_eq!(
                FixedArrayHeader::decode_frame(mutated, locator).unwrap_err(),
                FormatError::InvalidFixedArrayVersion(version),
            );
        },
    );
}

#[rstest]
#[case::client(5, 2, FormatError::InvalidFixedArrayClient(2))]
#[case::entry_size(6, 7, FormatError::InvalidFixedArrayGeometry)]
#[case::page_bits(7, 64, FormatError::InvalidFixedArrayGeometry)]
fn header_decode_frame_rejects_malformed_fields(
    #[case] field: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let (mut header_bytes, _) = build_array(widths, 3, 2, false, &slots);
    header_bytes[field] = value;
    let len = header_bytes.len();
    checksum::restamp(&mut header_bytes, 0, len);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    assert_eq!(
        FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap_err(),
        expected,
    );
}

#[test]
fn header_decode_frame_rejects_checksum_mismatch() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let (header_bytes, _) = build_array(widths, 3, 2, false, &slots);
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));

    ChecksummedFrame::new(&header_bytes).check_bad_checksum(|mutated, corrupted| {
        assert_eq!(
            FixedArrayHeader::decode_frame(mutated, locator).unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            },
        );
    });
}

#[test]
fn header_locator_parse_preserves_region_and_overflow_errors() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let (header_bytes, _) = build_array(widths, 3, 2, false, &slots);
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let range = locator.parse_range().unwrap();
    let short_region = region(range.start(), &header_bytes[..header_bytes.len() - 1]);
    assert_eq!(
        locator.parse(short_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: range.start().get(),
            required_length: range.length(),
            provided_start: range.start().get(),
            provided_length: range.length() - 1,
        },
    );

    let overflowing = FixedArrayHeaderLocator::new(
        widths,
        BaseAddress::new(u64::MAX - 4),
        RelativeAddress::new(16),
    );
    assert_eq!(
        overflowing.parse(short_region).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 16,
            length: u64::MAX - 4,
        },
    );
}

#[rstest]
#[case::empty(0, &[])]
#[case::single(1, &[0])]
#[case::sparse(5, &[0, 2, 4])]
fn unpaged_data_block_decode_frame_reads_elements_across_widths(
    #[case] entries: u64,
    #[case] slot_indices: &[u64],
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let records = sample_records(slot_indices.len(), filtered);
    let slots = IndexSlots::new(&records, slot_indices, entries).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, entries, 4, filtered, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let block = header.data_block().unwrap();
    assert_eq!(block.range(), block.parse_range().unwrap());
    assert_eq!(
        usize::try_from(block.parse_range().unwrap().length()).unwrap(),
        data_block_bytes.len(),
    );

    let decoded = FixedArrayDataBlock::decode_frame(&data_block_bytes, block).unwrap();
    let from_region = block
        .parse(region(block.range().start(), &data_block_bytes))
        .unwrap();
    assert_eq!(decoded, from_region);

    let FixedArrayDataBlock::Elements(elements) = decoded else {
        panic!("expected unpaged elements, got {decoded:?}");
    };
    let expected: Vec<(u64, ChunkRecord)> = slot_indices.iter().copied().zip(records).collect();
    assert_eq!(
        elements
            .records(CHUNK_BYTES)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        expected,
    );
}

#[rstest]
fn paged_data_block_decode_frame_reads_bitmap_and_distinguishes_range_from_parse_range(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let records = sample_records(3, filtered);
    let slots = IndexSlots::new(&records, &[0, 5, 9], 10).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, 10, 2, filtered, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let block = header.data_block().unwrap();
    let parse_range = block.parse_range().unwrap();
    let full_range = block.range();
    assert!(full_range.length() > parse_range.length());
    assert_eq!(
        usize::try_from(full_range.length()).unwrap(),
        data_block_bytes.len(),
    );

    let parse_len = usize::try_from(parse_range.length()).unwrap();
    let prefix_frame = &data_block_bytes[..parse_len];
    let decoded = FixedArrayDataBlock::decode_frame(prefix_frame, block).unwrap();
    let from_region = block
        .parse(region(parse_range.start(), prefix_frame))
        .unwrap();
    assert_eq!(decoded, from_region);

    let FixedArrayDataBlock::PageBitmap(bitmap) = decoded else {
        panic!("expected paged bitmap, got {decoded:?}");
    };
    let pages: Vec<_> = bitmap.pages().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[0].slots().unwrap(), 0..4);
    assert_eq!(pages[1].slots().unwrap(), 4..8);
    assert_eq!(pages[2].slots().unwrap(), 8..10);

    assert_eq!(
        FixedArrayDataBlock::decode_frame(&data_block_bytes, block).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: parse_len,
            frame_len: data_block_bytes.len(),
        },
    );
}

#[rstest]
#[case::unpaged(5, 4)]
#[case::paged(10, 2)]
fn data_block_decode_frame_rejects_truncated_and_overlong_frames(
    #[case] entries: u64,
    #[case] page_bits: u8,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Four,
    };
    let slots = IndexSlots::new(&[], &[], entries).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, entries, page_bits, false, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let block = header.data_block().unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let frame = ChecksummedFrame::new(&data_block_bytes[..parse_len]);

    conformance::assert_decode_frame_truncated::<FixedArrayDataBlock<'_>, _, _>(
        frame.frame(),
        block,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: parse_len,
                    available,
                },
            );
        },
    );

    frame.check_trailing_bytes(&[0x00], |overlong| {
        assert_eq!(
            FixedArrayDataBlock::decode_frame(overlong, block).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: parse_len,
                frame_len: parse_len + 1,
            },
        );
    });
}

#[rstest]
#[case::unpaged(5, 4)]
#[case::paged(10, 2)]
fn data_block_decode_frame_rejects_bad_signature_and_version(
    #[case] entries: u64,
    #[case] page_bits: u8,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], entries).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, entries, page_bits, false, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let frame = ChecksummedFrame::new(&data_block_bytes[..parse_len]);

    frame.check_bad_signature(0, b"X", ChecksumUpdate::Restamp, |mutated| {
        assert_eq!(
            FixedArrayDataBlock::decode_frame(mutated, block).unwrap_err(),
            FormatError::InvalidFixedArraySignature,
        );
    });
    frame.check_bad_versions(
        4,
        [1, 2, 255],
        ChecksumUpdate::Restamp,
        |version, mutated| {
            assert_eq!(
                FixedArrayDataBlock::decode_frame(mutated, block).unwrap_err(),
                FormatError::InvalidFixedArrayVersion(version),
            );
        },
    );
}

#[rstest]
#[case::client(5, 1, FormatError::InvalidFixedArrayBlockClient { expected: 0, actual: 1 })]
#[case::owner(6, 0x41, FormatError::InvalidFixedArrayBlockOwner { expected: HEADER_ADDR, actual: 0x41 })]
fn data_block_decode_frame_rejects_malformed_prefix(
    #[case] field: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
    #[values((5, 4), (10, 2))] shape: (u64, u8),
) {
    let (entries, page_bits) = shape;
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], entries).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, entries, page_bits, false, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let mut frame = data_block_bytes[..parse_len].to_vec();
    frame[field] = value;
    checksum::restamp(&mut frame, 0, parse_len);

    assert_eq!(
        FixedArrayDataBlock::decode_frame(&frame, block).unwrap_err(),
        expected,
    );
}

#[rstest]
#[case::unpaged(5, 4)]
#[case::paged(10, 2)]
fn data_block_decode_frame_verifies_checksum_and_ref_parse_preserves_insufficient_region(
    #[case] entries: u64,
    #[case] page_bits: u8,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], entries).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, entries, page_bits, false, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_range = block.parse_range().unwrap();
    let parse_len = usize::try_from(parse_range.length()).unwrap();

    ChecksummedFrame::new(&data_block_bytes[..parse_len]).check_bad_checksum(
        |mutated, corrupted| {
            assert_eq!(
                FixedArrayDataBlock::decode_frame(mutated, block).unwrap_err(),
                FormatError::ChecksumMismatch {
                    expected: corrupted.stored,
                    computed: corrupted.computed,
                },
            );
        },
    );

    let short_region = region(parse_range.start(), &data_block_bytes[..parse_len - 1]);
    assert_eq!(
        block.parse(short_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: parse_range.start().get(),
            required_length: parse_range.length(),
            provided_start: parse_range.start().get(),
            provided_length: parse_range.length() - 1,
        },
    );
}

#[rstest]
fn page_decode_frame_reads_full_and_partial_pages_across_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let records = sample_records(5, filtered);
    let slot_indices = [0_u64, 3, 4, 6, 9];
    let slots = IndexSlots::new(&records, &slot_indices, 10).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, 10, 2, filtered, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let FixedArrayDataBlock::PageBitmap(bitmap) =
        FixedArrayDataBlock::decode_frame(&data_block_bytes[..parse_len], block).unwrap()
    else {
        panic!("expected paged bitmap");
    };

    let expected_by_page = [
        vec![(0, records[0]), (3, records[1])],
        vec![(4, records[2]), (6, records[3])],
        vec![(9, records[4])],
    ];
    let pages: Vec<_> = bitmap.pages().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(pages.len(), 3);

    for (page_ref, expected) in pages.into_iter().zip(expected_by_page) {
        let range = page_ref.parse_range();
        let offset = usize::try_from(range.start().get() - block.range().start().get()).unwrap();
        let len = usize::try_from(range.length()).unwrap();
        let page_bytes = &data_block_bytes[offset..offset + len];

        let decoded = FixedArrayPage::decode_frame(page_bytes, page_ref).unwrap();
        let from_region = page_ref.parse(region(range.start(), page_bytes)).unwrap();
        assert_eq!(decoded.elements(), from_region);
        assert_eq!(
            decoded
                .records(CHUNK_BYTES)
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            expected,
        );
    }
}

#[rstest]
#[case::full_page(0)]
#[case::partial_last_page(2)]
fn page_decode_frame_rejects_truncated_and_overlong_frames(#[case] page_index: usize) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Four,
    };
    let records = sample_records(3, false);
    let slots = IndexSlots::new(&records, &[0, 5, 9], 10).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, 10, 2, false, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let FixedArrayDataBlock::PageBitmap(bitmap) =
        FixedArrayDataBlock::decode_frame(&data_block_bytes[..parse_len], block).unwrap()
    else {
        panic!("expected paged bitmap");
    };
    let page_ref = bitmap.pages().nth(page_index).unwrap().unwrap();
    let range = page_ref.parse_range();
    let offset = usize::try_from(range.start().get() - block.range().start().get()).unwrap();
    let len = usize::try_from(range.length()).unwrap();
    let page_bytes = &data_block_bytes[offset..offset + len];
    let frame = ChecksummedFrame::new(page_bytes);

    conformance::assert_decode_frame_truncated::<FixedArrayPage<'_>, _, _>(
        frame.frame(),
        page_ref,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: len,
                    available,
                },
            );
        },
    );

    frame.check_trailing_bytes(&[0x00], |overlong| {
        assert_eq!(
            FixedArrayPage::decode_frame(overlong, page_ref).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: len,
                frame_len: len + 1,
            },
        );
    });
}

#[rstest]
#[case::full_page(0)]
#[case::partial_last_page(2)]
fn page_decode_frame_verifies_checksum_and_ref_parse_preserves_insufficient_region(
    #[case] page_index: usize,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(3, true);
    let slots = IndexSlots::new(&records, &[0, 5, 9], 10).unwrap();
    let (header_bytes, data_block_bytes) = build_array(widths, 10, 2, true, &slots);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let parse_len = usize::try_from(block.parse_range().unwrap().length()).unwrap();
    let FixedArrayDataBlock::PageBitmap(bitmap) =
        FixedArrayDataBlock::decode_frame(&data_block_bytes[..parse_len], block).unwrap()
    else {
        panic!("expected paged bitmap");
    };
    let page_ref = bitmap.pages().nth(page_index).unwrap().unwrap();
    let range = page_ref.parse_range();
    let offset = usize::try_from(range.start().get() - block.range().start().get()).unwrap();
    let len = usize::try_from(range.length()).unwrap();
    let page_bytes = &data_block_bytes[offset..offset + len];

    ChecksummedFrame::new(page_bytes).check_bad_checksum(|mutated, corrupted| {
        assert_eq!(
            FixedArrayPage::decode_frame(mutated, page_ref).unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            },
        );
    });

    let short_region = region(range.start(), &page_bytes[..len - 1]);
    assert_eq!(
        page_ref.parse(short_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: range.start().get(),
            required_length: range.length(),
            provided_start: range.start().get(),
            provided_length: range.length() - 1,
        },
    );
}

#[test]
fn prefix_inspectors_and_entry_window_read_without_block_or_page_checksum() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Four,
    };
    let records = sample_records(3, false);
    let slots = IndexSlots::new(&records, &[0, 2, 4], 5).unwrap();
    let (header_bytes, mut unpaged_bytes) = build_array(widths, 5, 4, false, &slots);
    let unpaged_len = unpaged_bytes.len();
    unpaged_bytes[unpaged_len - 1] ^= 0x01;

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let unpaged_block = FixedArrayHeader::decode_frame(&header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let prefix_range = unpaged_block.unpaged_prefix_range().unwrap().unwrap();
    let prefix_len = usize::try_from(prefix_range.length()).unwrap();
    let prefix_region = region(prefix_range.start(), &unpaged_bytes[..prefix_len]);
    unpaged_block.parse_prefix(prefix_region).unwrap();

    let unpaged = unpaged_block.parse_unpaged_prefix(prefix_region).unwrap();
    let window = unpaged
        .window(2, NonZeroUsize::new(3).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(window.end_slot(), 5);
    let window_range = window.parse_range();
    let window_offset =
        usize::try_from(window_range.start().get() - unpaged_block.range().start().get()).unwrap();
    let window_len = usize::try_from(window_range.length()).unwrap();
    let window_region = region(
        window_range.start(),
        &unpaged_bytes[window_offset..window_offset + window_len],
    );
    assert_eq!(
        window
            .parse(window_region)
            .unwrap()
            .records(CHUNK_BYTES)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(2, records[1]), (4, records[2])],
    );

    let paged_slots = IndexSlots::new(&records, &[0, 5, 9], 10).unwrap();
    let (paged_header_bytes, mut paged_bytes) = build_array(widths, 10, 2, false, &paged_slots);
    let paged_block = FixedArrayHeader::decode_frame(&paged_header_bytes, locator)
        .unwrap()
        .data_block()
        .unwrap();
    let paged_prefix_range = paged_block.prefix_range().unwrap();
    let paged_prefix_len = usize::try_from(paged_prefix_range.length()).unwrap();
    let paged_prefix_region = region(paged_prefix_range.start(), &paged_bytes[..paged_prefix_len]);
    paged_block.parse_prefix(paged_prefix_region).unwrap();
    assert_eq!(
        paged_block
            .parse_unpaged_prefix(paged_prefix_region)
            .unwrap_err(),
        FormatError::InvalidFixedArrayGeometry,
    );

    let last_page = paged_block.page_for_slot(9).unwrap().unwrap();
    let last_page_range = last_page.parse_range();
    let last_page_end =
        usize::try_from(last_page_range.end().get() - paged_block.range().start().get()).unwrap();
    paged_bytes[last_page_end - 1] ^= 0x01;
    let page_window = last_page
        .window(8, NonZeroUsize::new(2).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(page_window.end_slot(), 10);
    let page_window_range = page_window.parse_range();
    let page_window_offset =
        usize::try_from(page_window_range.start().get() - paged_block.range().start().get())
            .unwrap();
    let page_window_len = usize::try_from(page_window_range.length()).unwrap();
    let page_window_region = region(
        page_window_range.start(),
        &paged_bytes[page_window_offset..page_window_offset + page_window_len],
    );
    assert_eq!(
        page_window
            .parse(page_window_region)
            .unwrap()
            .records(CHUNK_BYTES)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(9, records[2])],
    );
}

#[rstest]
fn header_encoding_roundtrips_and_preserves_trailing_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths { offsets, lengths };
    let placement = FixedArrayPlan::new(9, CHUNK_BYTES, widths, filtered)
        .unwrap()
        .with_page_bits(2)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();
    let encoding = placement.header_encoding();
    let expected = placement.serialize_header().unwrap();
    let encoded = conformance::assert_encode_contract(&encoding);
    assert_eq!(encoded, expected);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&encoded, locator).unwrap();
    assert_eq!(header.entries(), 9);
    assert_eq!(header.page_bits(), 2);
    assert_eq!(header.is_filtered(), filtered);
    assert_eq!(
        header.data_block().unwrap().range().start(),
        PhysicalAddress::new(DATA_BLOCK_ADDR),
    );
}

#[rstest]
fn data_block_encoding_roundtrips_unpaged_and_paged_and_preserves_trailing_bytes(
    #[values(0, 4, 5, 10, 33)] entries: u64,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let occupied: Vec<u64> = match entries {
        0 => Vec::new(),
        1..=4 => vec![0, entries - 1],
        5 => vec![0, 3, 4],
        _ => vec![0, 3, 4, entries - 1],
    };
    let records = sample_records(occupied.len(), filtered);
    let slots = IndexSlots::new(&records, &occupied, entries).unwrap();
    let placement = FixedArrayPlan::new(entries, CHUNK_BYTES, widths, filtered)
        .unwrap()
        .with_page_bits(2)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();

    let header_encoding = placement.header_encoding();
    let block_encoding = placement.data_block_encoding(&slots).unwrap();
    let [(_, expected_header), (_, expected_block)] = placement.serialize_blocks(&slots).unwrap();

    let header_buf = conformance::assert_encode_contract(&header_encoding);
    assert_eq!(header_buf, expected_header);

    let block_buf = conformance::assert_encode_contract(&block_encoding);
    assert_eq!(block_buf, expected_block);

    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_buf, locator).unwrap();
    let block_ref = header.data_block().unwrap();
    let parse_len = usize::try_from(block_ref.parse_range().unwrap().length()).unwrap();
    let mut actual = Vec::new();
    match FixedArrayDataBlock::decode_frame(&block_buf[..parse_len], block_ref).unwrap() {
        FixedArrayDataBlock::Elements(elements) => {
            actual.extend(
                elements
                    .records(CHUNK_BYTES)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap(),
            );
        }
        FixedArrayDataBlock::PageBitmap(bitmap) => {
            for page in bitmap.pages() {
                let page = page.unwrap();
                let range = page.parse_range();
                let start =
                    usize::try_from(range.start().get() - block_ref.range().start().get()).unwrap();
                let len = usize::try_from(range.length()).unwrap();
                let decoded_page =
                    FixedArrayPage::decode_frame(&block_buf[start..start + len], page).unwrap();
                actual.extend(
                    decoded_page
                        .records(CHUNK_BYTES)
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap(),
                );
            }
        }
    }
    let expected_records: Vec<_> = occupied
        .iter()
        .copied()
        .zip(records.iter().copied())
        .collect();
    assert_eq!(actual, expected_records);
}

#[test]
fn data_block_encoding_rejects_invalid_slot_count_and_records() {
    let widths = FormatWidths::from_sizes(2, 4).unwrap();
    let placement = FixedArrayPlan::new(2, CHUNK_BYTES, widths, true)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();

    let empty = IndexSlots::dense(&[]);
    assert_eq!(
        placement.data_block_encoding(&empty).err(),
        Some(FormatError::FixedArrayEntryCount {
            expected: 2,
            actual: 0,
        }),
    );

    let undefined_record = [ChunkRecord {
        address: RelativeAddress::new(0xffff),
        stored_size: 8,
        filter_mask: 0,
    }];
    let undefined_slots = IndexSlots::new(&undefined_record, &[0], 2).unwrap();
    assert_eq!(
        placement.data_block_encoding(&undefined_slots).err(),
        Some(FormatError::DefinedAddressIsUndefined {
            address: 0xffff,
            offset_size: 2,
        }),
    );

    let wide_record = [ChunkRecord {
        address: RelativeAddress::new(0x1_0000),
        stored_size: 8,
        filter_mask: 0,
    }];
    let wide_slots = IndexSlots::new(&wide_record, &[1], 2).unwrap();
    assert_eq!(
        placement.data_block_encoding(&wide_slots).err(),
        Some(FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        }),
    );

    let oversized_chunk = [ChunkRecord {
        address: RelativeAddress::new(0x1000),
        stored_size: 0x1_0000,
        filter_mask: 0,
    }];
    let oversized_slots = IndexSlots::new(&oversized_chunk, &[0], 2).unwrap();
    assert_eq!(
        placement.data_block_encoding(&oversized_slots).err(),
        Some(FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        }),
    );
}

#[rstest]
fn page_empty_and_records_encodings_roundtrip_and_preserve_trailing_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(false, true)] filtered: bool,
    #[values(0, 8)] slot: u64,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let placement = FixedArrayPlan::new(10, CHUNK_BYTES, widths, filtered)
        .unwrap()
        .with_page_bits(2)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();
    let header_bytes = placement.serialize_header().unwrap();
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let block = header.data_block().unwrap();
    let page = block.page_for_slot(slot).unwrap().unwrap();
    let page_len = usize::try_from(page.parse_range().length()).unwrap();

    let empty = page.empty_encoding().unwrap();
    let empty_buf = conformance::assert_encode_contract(&empty);
    assert_eq!(empty_buf.len(), page_len);
    let mut via_helper = vec![0; page_len];
    assert_eq!(page.encode_empty(&mut via_helper).unwrap(), page_len);
    assert_eq!(empty_buf, via_helper);
    let decoded_empty = FixedArrayPage::decode_frame(&empty_buf, page).unwrap();
    assert!(decoded_empty.records(CHUNK_BYTES).next().is_none());

    let sample = sample_records(2, filtered);
    let (records, expected): (Vec<Option<ChunkRecord>>, Vec<(u64, ChunkRecord)>) = if slot == 0 {
        (
            vec![Some(sample[0]), None, Some(sample[1]), None],
            vec![(0, sample[0]), (2, sample[1])],
        )
    } else {
        (vec![None, Some(sample[1])], vec![(9, sample[1])])
    };
    let populated = page.records_encoding(&records).unwrap();
    let page_buf = conformance::assert_encode_contract(&populated);
    assert_eq!(page_buf.len(), page_len);
    assert_eq!(
        &page_buf[page_len - 4..page_len],
        &checksum::lookup3(&page_buf[..page_len - 4]).to_le_bytes(),
    );
    let decoded = FixedArrayPage::decode_frame(&page_buf, page).unwrap();
    assert_eq!(
        decoded
            .records(CHUNK_BYTES)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        expected,
    );
}

#[test]
fn page_records_encoding_rejects_invalid_count_and_records() {
    let widths = FormatWidths::from_sizes(2, 4).unwrap();
    let placement = FixedArrayPlan::new(10, CHUNK_BYTES, widths, true)
        .unwrap()
        .with_page_bits(2)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();
    let header_bytes = placement.serialize_header().unwrap();
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let page = header
        .data_block()
        .unwrap()
        .page_for_slot(8)
        .unwrap()
        .unwrap();

    assert_eq!(
        page.records_encoding(&[None]).unwrap_err(),
        FormatError::FixedArrayEntryCount {
            expected: 2,
            actual: 1,
        },
    );
    assert_eq!(
        page.records_encoding(&[
            None,
            Some(ChunkRecord {
                address: RelativeAddress::new(0xffff),
                stored_size: 8,
                filter_mask: 0,
            }),
        ])
        .unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: 0xffff,
            offset_size: 2,
        },
    );
    assert_eq!(
        page.records_encoding(&[
            Some(ChunkRecord {
                address: RelativeAddress::new(0x1_0000),
                stored_size: 8,
                filter_mask: 0,
            }),
            None,
        ])
        .unwrap_err(),
        FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        },
    );
    assert_eq!(
        page.records_encoding(&[
            None,
            Some(ChunkRecord {
                address: RelativeAddress::new(0x1000),
                stored_size: 0x1_0000,
                filter_mask: 0,
            }),
        ])
        .unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        },
    );
}

#[rstest]
fn entry_window_encoding_roundtrips_without_checksum_and_preserves_trailing_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] paged: bool,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let entries = if paged { 10 } else { 4 };
    let empty_slots = IndexSlots::new(&[], &[], entries).unwrap();
    let (header_bytes, block_bytes) = build_array(widths, entries, 2, filtered, &empty_slots);
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let block = header.data_block().unwrap();

    let (window, first_slot) = if paged {
        let page = block.page_for_slot(8).unwrap().unwrap();
        (
            page.window(8, NonZeroUsize::new(2).unwrap())
                .unwrap()
                .unwrap(),
            8,
        )
    } else {
        let prefix_range = block.prefix_range().unwrap();
        let prefix_len = usize::try_from(prefix_range.length()).unwrap();
        let unpaged = block
            .parse_unpaged_prefix(region(prefix_range.start(), &block_bytes[..prefix_len]))
            .unwrap();
        (
            unpaged
                .window(1, NonZeroUsize::new(2).unwrap())
                .unwrap()
                .unwrap(),
            1,
        )
    };

    let sample = sample_records(1, filtered);
    let records = [Some(sample[0]), None];
    let encoding = window.records_encoding(&records).unwrap();
    let window_len = usize::try_from(window.parse_range().length()).unwrap();
    let buffer = conformance::assert_encode_contract(&encoding);
    assert_eq!(buffer.len(), window_len);

    let mut via_helper = vec![0; window_len];
    assert_eq!(
        window.encode_records(&mut via_helper, &records).unwrap(),
        window_len,
    );
    assert_eq!(buffer, via_helper);

    let parsed = window
        .parse(region(window.parse_range().start(), &buffer))
        .unwrap();
    assert_eq!(
        parsed
            .records(CHUNK_BYTES)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(first_slot, sample[0])],
    );
}

#[test]
fn entry_window_encoding_rejects_invalid_count_and_records() {
    let widths = FormatWidths::from_sizes(2, 4).unwrap();
    let placement = FixedArrayPlan::new(10, CHUNK_BYTES, widths, true)
        .unwrap()
        .with_page_bits(2)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();
    let header_bytes = placement.serialize_header().unwrap();
    let locator =
        FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, RelativeAddress::new(HEADER_ADDR));
    let header = FixedArrayHeader::decode_frame(&header_bytes, locator).unwrap();
    let window = header
        .data_block()
        .unwrap()
        .page_for_slot(8)
        .unwrap()
        .unwrap()
        .window(8, NonZeroUsize::new(2).unwrap())
        .unwrap()
        .unwrap();

    assert_eq!(
        window.records_encoding(&[None]).unwrap_err(),
        FormatError::FixedArrayEntryCount {
            expected: 2,
            actual: 1,
        },
    );
    assert_eq!(
        window
            .records_encoding(&[
                None,
                Some(ChunkRecord {
                    address: RelativeAddress::new(0xffff),
                    stored_size: 8,
                    filter_mask: 0,
                }),
            ])
            .unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: 0xffff,
            offset_size: 2,
        },
    );
    assert_eq!(
        window
            .records_encoding(&[
                Some(ChunkRecord {
                    address: RelativeAddress::new(0x1_0000),
                    stored_size: 8,
                    filter_mask: 0,
                }),
                None,
            ])
            .unwrap_err(),
        FormatError::AddressTooLarge {
            address: 0x1_0000,
            offset_size: 2,
        },
    );
    assert_eq!(
        window
            .records_encoding(&[
                None,
                Some(ChunkRecord {
                    address: RelativeAddress::new(0x1000),
                    stored_size: 0x1_0000,
                    filter_mask: 0,
                }),
            ])
            .unwrap_err(),
        FormatError::LengthTooLarge {
            length: 0x1_0000,
            length_size: 2,
        },
    );
}

fn sample_records(count: usize, filtered: bool) -> Vec<ChunkRecord> {
    (0..count)
        .map(|index| ChunkRecord {
            address: RelativeAddress::new(0x1000 + (index as u64) * 0x20),
            stored_size: if filtered {
                CHUNK_BYTES - (index as u64 % 5)
            } else {
                CHUNK_BYTES
            },
            filter_mask: if filtered { (index as u32) & 0x3 } else { 0 },
        })
        .collect()
}

fn build_array(
    widths: FormatWidths,
    entries: u64,
    page_bits: u8,
    filtered: bool,
    slots: &IndexSlots<'_>,
) -> (Vec<u8>, Vec<u8>) {
    let placement = FixedArrayPlan::new(entries, CHUNK_BYTES, widths, filtered)
        .unwrap()
        .with_page_bits(page_bits)
        .unwrap()
        .place(
            RelativeAddress::new(HEADER_ADDR),
            RelativeAddress::new(DATA_BLOCK_ADDR),
        )
        .unwrap();
    let [(_, header), (_, data_block)] = placement.serialize_blocks(slots).unwrap();
    (header, data_block)
}

fn region(start: PhysicalAddress, bytes: &[u8]) -> FileRegion<'_> {
    FileRegion::new(
        FileRange::new(start, u64::try_from(bytes.len()).unwrap()).unwrap(),
        bytes,
    )
    .unwrap()
}

const HEADER_ADDR: u64 = 0x40;
const DATA_BLOCK_ADDR: u64 = 0x100;
const CHUNK_BYTES: u64 = 16;

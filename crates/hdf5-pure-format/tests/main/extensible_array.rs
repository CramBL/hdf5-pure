use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion, StoredAddressExt};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, StoredAddress,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::{
    ChunkRecord, DecodeFrame, DecodePrefix, ExtensibleArrayCreationParameters,
    ExtensibleArrayDataBlock, ExtensibleArrayDataBlockRef, ExtensibleArrayHeader,
    ExtensibleArrayHeaderLocator, ExtensibleArrayIndexBlock, ExtensibleArrayPage,
    ExtensibleArrayPlan, ExtensibleArraySuperBlock, FormatWidths, IndexSlots, SlotOccupancy,
};
use rstest::rstest;
use test_util::checksum;

const ARRAY_ADDR: u64 = 0x100;
const CHUNK_BYTE_SIZE: u64 = 16;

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
    let image = build_array(widths, &slots, filtered);

    let base = BaseAddress::new(base);
    let locator = ExtensibleArrayHeaderLocator::new(widths, base, StoredAddress::new(ARRAY_ADDR));
    let expected_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    assert_eq!(locator.parse_range().unwrap().length(), expected_len as u64);

    let header_bytes = &image[..expected_len];
    let mut with_trailing = header_bytes.to_vec();
    with_trailing.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    let parsed = ExtensibleArrayHeader::decode_prefix(&with_trailing, widths).unwrap();
    assert_eq!(parsed.consumed(), expected_len);
    let header = parsed.into_value();
    assert_eq!(header.client_id(), u8::from(filtered));
    assert_eq!(header.stored_statistics().max_idx_set, 5);
    assert_eq!(header.stored_statistics().nelmts, 20);

    assert_eq!(
        ExtensibleArrayHeader::decode_frame(header_bytes, widths).unwrap(),
        header,
    );
    assert_eq!(
        ExtensibleArrayHeader::parse_with_widths(&with_trailing, 0, widths).unwrap(),
        header,
    );

    let located = locator
        .parse(region(locator.parse_range().unwrap().start(), header_bytes))
        .unwrap();
    assert_eq!(located.header(), &header);
    assert_eq!(located.range(), locator.parse_range().unwrap());
    assert_eq!(located.is_filtered(), filtered);
    assert_eq!(
        located.index_block().unwrap().parse_range().start(),
        base.resolve(header.index_block_address()).unwrap(),
    );

    assert_eq!(
        ExtensibleArrayHeader::decode_frame(&with_trailing, widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected_len,
            frame_len: expected_len + 4,
        },
    );
}

#[rstest]
fn header_decode_prefix_and_frame_reject_truncated_input(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let image = build_array(widths, &slots, false);
    let expected_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    let header_bytes = &image[..expected_len];

    for available in 0..expected_len {
        let expected = FormatError::UnexpectedEof {
            expected: expected_len,
            available,
        };
        assert_eq!(
            ExtensibleArrayHeader::decode_prefix(&header_bytes[..available], widths).unwrap_err(),
            expected,
        );
        assert_eq!(
            ExtensibleArrayHeader::decode_frame(&header_bytes[..available], widths).unwrap_err(),
            expected,
        );
    }

    let padded = [vec![0u8; 4], header_bytes[..expected_len - 1].to_vec()].concat();
    assert_eq!(
        ExtensibleArrayHeader::parse_with_widths(&padded, 4, widths).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 4 + expected_len,
            available: padded.len(),
        },
    );
}

#[rstest]
#[case::signature(0, b'X', FormatError::InvalidExtensibleArraySignature)]
#[case::version(4, 1, FormatError::InvalidExtensibleArrayVersion(1))]
#[case::client(5, 2, FormatError::InvalidExtensibleArrayClient(2))]
#[case::filtered_element_size(6, 11, FormatError::InvalidExtensibleArrayGeometry)]
#[case::max_index_bits(7, 0, FormatError::InvalidExtensibleArrayGeometry)]
#[case::page_bits(11, 64, FormatError::InvalidExtensibleArrayGeometry)]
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
    let image = build_array(widths, &slots, true);
    let expected_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    let mut header_bytes = image[..expected_len].to_vec();
    header_bytes[field] = value;
    checksum::restamp(&mut header_bytes, 0, expected_len);

    assert_eq!(
        ExtensibleArrayHeader::decode_frame(&header_bytes, widths).unwrap_err(),
        expected,
    );
}

#[test]
fn header_decode_prefix_and_frame_enforce_checksum_feature() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let image = build_array(widths, &slots, false);
    let expected_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    let mut header_bytes = image[..expected_len].to_vec();
    header_bytes[expected_len - 1] ^= 0x01;

    let prefix_result = ExtensibleArrayHeader::decode_prefix(&header_bytes, widths);
    let frame_result = ExtensibleArrayHeader::decode_frame(&header_bytes, widths);

    #[cfg(feature = "checksum")]
    {
        let stored = u32::from_le_bytes(
            header_bytes[expected_len - 4..expected_len]
                .try_into()
                .unwrap(),
        );
        let computed = format::jenkins_lookup3(&header_bytes[..expected_len - 4]);
        let expected = FormatError::ChecksumMismatch {
            expected: stored,
            computed,
        };
        assert_eq!(prefix_result.unwrap_err(), expected);
        assert_eq!(frame_result.unwrap_err(), expected);
    }

    #[cfg(not(feature = "checksum"))]
    {
        let parsed = prefix_result.unwrap();
        assert_eq!(parsed.consumed(), expected_len);
        assert_eq!(frame_result.unwrap(), parsed.into_value());
    }
}

#[test]
fn header_locator_parse_preserves_physical_range_errors() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let slots = IndexSlots::new(&[], &[], 3).unwrap();
    let image = build_array(widths, &slots, false);
    let expected_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    let header_bytes = &image[..expected_len];

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let range = locator.parse_range().unwrap();
    let short_region = region(range.start(), &header_bytes[..expected_len - 1]);
    assert_eq!(
        locator.parse(short_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: range.start().get(),
            required_length: range.length(),
            provided_start: range.start().get(),
            provided_length: range.length() - 1,
        },
    );

    let overflow_locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::new(u64::MAX - 8),
        StoredAddress::new(16),
    );
    let expected_header_overflow = FormatError::OffsetOverflow {
        offset: 16,
        length: u64::MAX - 8,
    };
    assert_eq!(
        overflow_locator.parse_range().unwrap_err(),
        expected_header_overflow,
    );
    assert_eq!(
        overflow_locator
            .parse(region(PhysicalAddress::new(0), header_bytes))
            .unwrap_err(),
        expected_header_overflow,
    );

    let mut overflow_index_header = header_bytes.to_vec();
    let address_offset = expected_len - 4 - 8;
    overflow_index_header[address_offset..address_offset + 8]
        .copy_from_slice(&(u64::MAX - 16).to_le_bytes());
    checksum::restamp(&mut overflow_index_header, 0, expected_len);
    let base_locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::new(32),
        StoredAddress::new(ARRAY_ADDR),
    );
    let base_range = base_locator.parse_range().unwrap();
    assert_eq!(
        base_locator
            .parse(region(base_range.start(), &overflow_index_header))
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 16,
            length: 32,
        },
    );
}

#[rstest]
fn index_block_decode_frame_reads_elements_and_children_and_checks_framing(
    #[values(false, true)] filtered: bool,
    #[values(0, 512)] base: u64,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(6, filtered);
    let occupied = [0, 3, 4, 6, 10, 18];
    let slots = IndexSlots::new(&records, &occupied, 26).unwrap();
    let image = build_compact_array(widths, &slots, 26, filtered);

    let base = BaseAddress::new(base);
    let locator = ExtensibleArrayHeaderLocator::new(widths, base, StoredAddress::new(ARRAY_ADDR));
    let header_range = locator.parse_range().unwrap();
    let array = locator
        .parse(region(
            header_range.start(),
            slice_at(&image, base, header_range),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let index_range = index_ref.parse_range();
    let index_bytes = slice_at(&image, base, index_range);

    let decoded = ExtensibleArrayIndexBlock::decode_frame(index_bytes, index_ref).unwrap();
    let via_ref = index_ref
        .parse(region(index_range.start(), index_bytes))
        .unwrap();
    assert_eq!(decoded, via_ref);

    let inline: Vec<_> = decoded
        .elements()
        .records(CHUNK_BYTE_SIZE)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(inline, vec![(0, records[0]), (3, records[1])]);
    assert_eq!(decoded.data_blocks().count(), 2);
    assert_eq!(decoded.super_blocks().count(), 2);

    assert_eq!(
        ExtensibleArrayIndexBlock::decode_frame(&index_bytes[..index_bytes.len() - 1], index_ref)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: index_bytes.len(),
            available: index_bytes.len() - 1,
        },
    );

    let mut with_trailing = index_bytes.to_vec();
    with_trailing.push(0xaa);
    assert_eq!(
        ExtensibleArrayIndexBlock::decode_frame(&with_trailing, index_ref).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: index_bytes.len(),
            frame_len: index_bytes.len() + 1,
        },
    );

    assert_eq!(
        index_ref
            .parse(region(
                index_range.start(),
                &index_bytes[..index_bytes.len() - 1],
            ))
            .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: index_range.start().get(),
            required_length: index_range.length(),
            provided_start: index_range.start().get(),
            provided_length: index_range.length() - 1,
        },
    );
}

#[rstest]
#[case::signature(0, b"X", FormatError::InvalidExtensibleArraySignature)]
#[case::version(4, &[1], FormatError::InvalidExtensibleArrayVersion(1))]
#[case::client(5, &[1], FormatError::InvalidExtensibleArrayBlockClient { expected: 0, actual: 1 })]
#[case::owner(6, &[0x01], FormatError::InvalidExtensibleArrayBlockOwner { expected: ARRAY_ADDR, actual: ARRAY_ADDR + 1 })]
fn index_block_decode_frame_rejects_malformed_prefix(
    #[case] field: usize,
    #[case] replacement: &[u8],
    #[case] expected: FormatError,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(1, false);
    let slots = IndexSlots::new(&records, &[0], 4).unwrap();
    let image = build_compact_array(widths, &slots, 4, false);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let mut index_bytes = slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()).to_vec();
    index_bytes[field..field + replacement.len()].copy_from_slice(replacement);
    let len = index_bytes.len();
    checksum::restamp(&mut index_bytes, 0, len);

    assert_eq!(
        ExtensibleArrayIndexBlock::decode_frame(&index_bytes, index_ref).unwrap_err(),
        expected,
    );
}

#[test]
fn index_block_decode_frame_enforces_checksum_feature() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(1, false);
    let slots = IndexSlots::new(&records, &[0], 4).unwrap();
    let image = build_compact_array(widths, &slots, 4, false);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let mut index_bytes = slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()).to_vec();
    let len = index_bytes.len();
    index_bytes[len - 1] ^= 0x01;

    let result = ExtensibleArrayIndexBlock::decode_frame(&index_bytes, index_ref);
    #[cfg(feature = "checksum")]
    {
        let stored = u32::from_le_bytes(index_bytes[len - 4..len].try_into().unwrap());
        let computed = format::jenkins_lookup3(&index_bytes[..len - 4]);
        assert_eq!(
            result.unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            },
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        let decoded = result.unwrap();
        let inline: Vec<_> = decoded
            .elements()
            .records(CHUNK_BYTE_SIZE)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(inline, vec![(0, records[0])]);
    }
}

#[rstest]
fn super_block_decode_frame_reads_data_blocks_and_checks_framing(
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(2, filtered);
    let slots = IndexSlots::new(&records, &[10, 18], 26).unwrap();
    let image = build_compact_array(widths, &slots, 26, filtered);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let index_block = ExtensibleArrayIndexBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()),
        index_ref,
    )
    .unwrap();
    let super_blocks: Vec<_> = index_block
        .super_blocks()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(super_blocks.len(), 2);

    let super_ref = super_blocks[1];
    let super_range = super_ref.parse_range();
    let super_bytes = slice_at(&image, BaseAddress::ZERO, super_range);

    let decoded = ExtensibleArraySuperBlock::decode_frame(super_bytes, super_ref).unwrap();
    let via_ref = super_ref
        .parse(region(super_range.start(), super_bytes))
        .unwrap();
    assert_eq!(decoded, via_ref);
    assert_eq!(decoded.data_blocks().count(), 1);

    assert_eq!(
        ExtensibleArraySuperBlock::decode_frame(&super_bytes[..super_bytes.len() - 1], super_ref)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: super_bytes.len(),
            available: super_bytes.len() - 1,
        },
    );

    let mut with_trailing = super_bytes.to_vec();
    with_trailing.push(0x55);
    assert_eq!(
        ExtensibleArraySuperBlock::decode_frame(&with_trailing, super_ref).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: super_bytes.len(),
            frame_len: super_bytes.len() + 1,
        },
    );

    assert_eq!(
        super_ref
            .parse(region(
                super_range.start(),
                &super_bytes[..super_bytes.len() - 1],
            ))
            .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: super_range.start().get(),
            required_length: super_range.length(),
            provided_start: super_range.start().get(),
            provided_length: super_range.length() - 1,
        },
    );

    let mut bad_offset = super_bytes.to_vec();
    let offset_at = 4 + 2 + 8;
    let stored_offset =
        u32::from_le_bytes(bad_offset[offset_at..offset_at + 4].try_into().unwrap());
    bad_offset[offset_at..offset_at + 4].copy_from_slice(&(stored_offset + 1).to_le_bytes());
    let len = bad_offset.len();
    checksum::restamp(&mut bad_offset, 0, len);
    assert_eq!(
        ExtensibleArraySuperBlock::decode_frame(&bad_offset, super_ref).unwrap_err(),
        FormatError::InvalidExtensibleArrayBlockOffset {
            expected: u64::from(stored_offset),
            actual: u64::from(stored_offset + 1),
        },
    );

    let mut bad_checksum = super_bytes.to_vec();
    bad_checksum[len - 1] ^= 0x01;
    let checksum_result = ExtensibleArraySuperBlock::decode_frame(&bad_checksum, super_ref);
    #[cfg(feature = "checksum")]
    {
        let stored = u32::from_le_bytes(bad_checksum[len - 4..len].try_into().unwrap());
        let computed = format::jenkins_lookup3(&bad_checksum[..len - 4]);
        assert_eq!(
            checksum_result.unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            },
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        assert_eq!(checksum_result.unwrap().data_blocks().count(), 1);
    }

    let framing = super_ref.framing();
    let prefix_len = usize::try_from(framing.prefix_range().unwrap().length()).unwrap();
    framing
        .parse_prefix(region(super_range.start(), &bad_checksum[..prefix_len]))
        .unwrap();
}

#[rstest]
fn direct_data_block_decode_frame_accepts_alternate_offset_and_checks_framing(
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(2, filtered);
    let slots = IndexSlots::new(&records, &[4, 6], 10).unwrap();
    let image = build_compact_array(widths, &slots, 10, filtered);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let index_block = ExtensibleArrayIndexBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()),
        index_ref,
    )
    .unwrap();
    let direct_blocks: Vec<_> = index_block.data_blocks().collect::<Result<_, _>>().unwrap();
    assert_eq!(direct_blocks.len(), 2);

    let block_ref = direct_blocks[1];
    let block_range = block_ref.parse_range();
    let block_bytes = slice_at(&image, BaseAddress::ZERO, block_range);

    let decoded = ExtensibleArrayDataBlock::decode_frame(block_bytes, block_ref).unwrap();
    let via_ref = block_ref
        .parse(region(block_range.start(), block_bytes))
        .unwrap();
    assert_eq!(decoded, via_ref);
    let ExtensibleArrayDataBlock::Elements(elements) = decoded else {
        panic!("expected unpaged data block elements, got {decoded:?}");
    };
    assert_eq!(
        elements
            .records(CHUNK_BYTE_SIZE)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(6, records[1])],
    );

    let mut alternate_offset_bytes = block_bytes.to_vec();
    let offset_at = 4 + 2 + 8;
    alternate_offset_bytes[offset_at..offset_at + 4].copy_from_slice(&6u32.to_le_bytes());
    let len = alternate_offset_bytes.len();
    checksum::restamp(&mut alternate_offset_bytes, 0, len);
    let alternate_decoded =
        ExtensibleArrayDataBlock::decode_frame(&alternate_offset_bytes, block_ref).unwrap();
    let ExtensibleArrayDataBlock::Elements(alternate_elements) = alternate_decoded else {
        panic!("expected unpaged data block elements, got {alternate_decoded:?}");
    };
    assert_eq!(
        alternate_elements
            .records(CHUNK_BYTE_SIZE)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(6, records[1])],
    );

    let mut invalid_offset_bytes = block_bytes.to_vec();
    invalid_offset_bytes[offset_at..offset_at + 4].copy_from_slice(&3u32.to_le_bytes());
    checksum::restamp(&mut invalid_offset_bytes, 0, len);
    assert_eq!(
        ExtensibleArrayDataBlock::decode_frame(&invalid_offset_bytes, block_ref).unwrap_err(),
        FormatError::InvalidExtensibleArrayBlockOffset {
            expected: 2,
            actual: 3,
        },
    );

    assert_eq!(
        ExtensibleArrayDataBlock::decode_frame(&block_bytes[..len - 1], block_ref).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: len,
            available: len - 1,
        },
    );
    let mut with_trailing = block_bytes.to_vec();
    with_trailing.push(0x77);
    assert_eq!(
        ExtensibleArrayDataBlock::decode_frame(&with_trailing, block_ref).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: len,
            frame_len: len + 1,
        },
    );
    assert_eq!(
        block_ref
            .parse(region(block_range.start(), &block_bytes[..len - 1]))
            .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: block_range.start().get(),
            required_length: block_range.length(),
            provided_start: block_range.start().get(),
            provided_length: block_range.length() - 1,
        },
    );
}

#[test]
fn paged_data_block_decode_frame_reborrows_parent_bitmap_and_frames_prefix_only() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(2, false);
    let slots = IndexSlots::new(&records, &[18, 23], 26).unwrap();
    let image = build_compact_array(widths, &slots, 26, false);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let index_block = ExtensibleArrayIndexBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()),
        index_ref,
    )
    .unwrap();
    let paged_super_ref = index_block
        .super_blocks()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()[0];
    let paged_super_bytes =
        slice_at(&image, BaseAddress::ZERO, paged_super_ref.parse_range()).to_vec();
    let paged_super =
        ExtensibleArraySuperBlock::decode_frame(&paged_super_bytes, paged_super_ref).unwrap();
    let paged_block_ref: ExtensibleArrayDataBlockRef<'_> = paged_super
        .data_blocks()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()[0];
    let prefix_range = paged_block_ref.parse_range();
    let full_range = paged_block_ref.range();
    assert!(full_range.length() > prefix_range.length());

    let page_ranges_from_short_lived_frame = {
        let short_lived_prefix = slice_at(&image, BaseAddress::ZERO, prefix_range).to_vec();
        let decoded =
            ExtensibleArrayDataBlock::decode_frame(&short_lived_prefix, paged_block_ref).unwrap();
        let ExtensibleArrayDataBlock::Pages(pages) = decoded else {
            panic!("expected paged data block, got {decoded:?}");
        };
        pages
            .pages()
            .map(|page| page.unwrap().parse_range())
            .collect::<Vec<_>>()
    };
    assert_eq!(page_ranges_from_short_lived_frame.len(), 2);

    let full_block_bytes = slice_at(&image, BaseAddress::ZERO, full_range);
    assert_eq!(
        ExtensibleArrayDataBlock::decode_frame(full_block_bytes, paged_block_ref).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: usize::try_from(prefix_range.length()).unwrap(),
            frame_len: full_block_bytes.len(),
        },
    );

    let prefix_bytes = slice_at(&image, BaseAddress::ZERO, prefix_range);
    assert_eq!(
        ExtensibleArrayDataBlock::decode_frame(
            &prefix_bytes[..prefix_bytes.len() - 1],
            paged_block_ref,
        )
        .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: prefix_bytes.len(),
            available: prefix_bytes.len() - 1,
        },
    );

    let mut bad_checksum = prefix_bytes.to_vec();
    let len = bad_checksum.len();
    bad_checksum[len - 1] ^= 0x01;
    let checksum_result = ExtensibleArrayDataBlock::decode_frame(&bad_checksum, paged_block_ref);
    #[cfg(feature = "checksum")]
    {
        let stored = u32::from_le_bytes(bad_checksum[len - 4..len].try_into().unwrap());
        let computed = format::jenkins_lookup3(&bad_checksum[..len - 4]);
        assert_eq!(
            checksum_result.unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            },
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        assert!(matches!(
            checksum_result.unwrap(),
            ExtensibleArrayDataBlock::Pages(_)
        ));
    }
}

#[rstest]
fn page_decode_frame_frames_all_physical_slots_and_trims_beyond_max_index_set(
    #[values(false, true)] filtered: bool,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let records = sample_records(3, filtered);
    let slots = IndexSlots::new(&records, &[18, 19, 21], 22).unwrap();
    let mut image = build_compact_array(widths, &slots, 22, filtered);

    let header_len = ExtensibleArrayHeader::serialized_size_with_widths(widths);
    let max_idx_set_at = 12 + 4 * 8;
    image[max_idx_set_at..max_idx_set_at + 8].copy_from_slice(&20u64.to_le_bytes());
    checksum::restamp(&mut image, 0, header_len);

    let locator = ExtensibleArrayHeaderLocator::new(
        widths,
        BaseAddress::ZERO,
        StoredAddress::new(ARRAY_ADDR),
    );
    let array = locator
        .parse(region(
            locator.parse_range().unwrap().start(),
            slice_at(&image, BaseAddress::ZERO, locator.parse_range().unwrap()),
        ))
        .unwrap();
    let index_ref = array.index_block().unwrap();
    let index_block = ExtensibleArrayIndexBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, index_ref.parse_range()),
        index_ref,
    )
    .unwrap();
    let super_ref = index_block
        .super_blocks()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()[0];
    let super_block = ExtensibleArraySuperBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, super_ref.parse_range()),
        super_ref,
    )
    .unwrap();
    let block_ref = super_block
        .data_blocks()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()[0];
    let ExtensibleArrayDataBlock::Pages(pages) = ExtensibleArrayDataBlock::decode_frame(
        slice_at(&image, BaseAddress::ZERO, block_ref.parse_range()),
        block_ref,
    )
    .unwrap() else {
        panic!("expected paged data block");
    };
    let page_refs: Vec<_> = pages.pages().collect::<Result<_, _>>().unwrap();
    assert_eq!(page_refs.len(), 1);
    let page_ref = page_refs[0];
    assert_eq!(page_ref.slots().unwrap(), 18..22);

    let page_range = page_ref.parse_range();
    let page_bytes = slice_at(&image, BaseAddress::ZERO, page_range);
    let decoded = ExtensibleArrayPage::decode_frame(page_bytes, page_ref).unwrap();
    let via_ref = page_ref
        .parse(region(page_range.start(), page_bytes))
        .unwrap();
    assert_eq!(decoded.elements(), via_ref);
    assert_eq!(
        decoded
            .records(CHUNK_BYTE_SIZE)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        vec![(18, records[0]), (19, records[1])],
    );

    let stride = usize::from(array.header().element_size());
    let active_plus_checksum = 2 * stride + 4;
    assert!(active_plus_checksum < page_bytes.len());
    assert_eq!(
        ExtensibleArrayPage::decode_frame(&page_bytes[..active_plus_checksum], page_ref)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: page_bytes.len(),
            available: active_plus_checksum,
        },
    );

    let mut with_trailing = page_bytes.to_vec();
    with_trailing.push(0x99);
    assert_eq!(
        ExtensibleArrayPage::decode_frame(&with_trailing, page_ref).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: page_bytes.len(),
            frame_len: page_bytes.len() + 1,
        },
    );

    assert_eq!(
        page_ref
            .parse(region(
                page_range.start(),
                &page_bytes[..page_bytes.len() - 1],
            ))
            .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: page_range.start().get(),
            required_length: page_range.length(),
            provided_start: page_range.start().get(),
            provided_length: page_range.length() - 1,
        },
    );

    let mut corrupted_trimmed_tail = page_bytes.to_vec();
    corrupted_trimmed_tail[3 * stride] ^= 0x01;
    let tail_result = ExtensibleArrayPage::decode_frame(&corrupted_trimmed_tail, page_ref);
    #[cfg(feature = "checksum")]
    {
        let len = corrupted_trimmed_tail.len();
        let stored = u32::from_le_bytes(corrupted_trimmed_tail[len - 4..len].try_into().unwrap());
        let computed = format::jenkins_lookup3(&corrupted_trimmed_tail[..len - 4]);
        assert_eq!(
            tail_result.unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            },
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        assert_eq!(
            tail_result
                .unwrap()
                .records(CHUNK_BYTE_SIZE)
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            vec![(18, records[0]), (19, records[1])],
        );
    }
}

fn build_compact_array(
    widths: FormatWidths,
    slots: &IndexSlots<'_>,
    total_slots: u64,
    filtered: bool,
) -> Vec<u8> {
    let creation = ExtensibleArrayCreationParameters::parse(&[32, 4, 2, 2, 2]).unwrap();
    let plan = ExtensibleArrayPlan::new(
        creation,
        SlotOccupancy::Sparse(slots),
        total_slots,
        CHUNK_BYTE_SIZE,
        widths,
        filtered,
    )
    .unwrap();
    let mut addresses = Vec::new();
    let mut cursor = ARRAY_ADDR;
    for length in plan.block_lengths() {
        addresses.push(StoredAddress::new(cursor));
        cursor += length;
    }
    let placement = plan.place(&addresses).unwrap();
    let encoding = placement.encoding(slots).unwrap();
    let mut output = vec![0u8; usize::try_from(plan.total_len()).unwrap()];
    let mut remainder = output.as_mut_slice();
    for block in encoding.blocks() {
        let written = block.write_into(remainder).unwrap();
        remainder = &mut remainder[written..];
    }
    assert!(remainder.is_empty());
    output
}

fn slice_at(image: &[u8], base: BaseAddress, range: FileRange) -> &[u8] {
    let start = usize::try_from(range.start().get() - base.get() - ARRAY_ADDR).unwrap();
    let len = usize::try_from(range.length()).unwrap();
    &image[start..start + len]
}

fn build_array(widths: FormatWidths, slots: &IndexSlots<'_>, filtered: bool) -> Vec<u8> {
    format::build_extensible_array_at(
        slots,
        CHUNK_BYTE_SIZE,
        widths.offsets,
        widths.lengths,
        filtered,
        StoredAddress::new(ARRAY_ADDR),
    )
    .unwrap()
}

fn sample_records(count: usize, filtered: bool) -> Vec<ChunkRecord> {
    (0..count)
        .map(|index| ChunkRecord {
            address: StoredAddress::new(0x1000 + (index as u64) * 0x20),
            stored_size: if filtered {
                CHUNK_BYTE_SIZE - 4 + (index as u64)
            } else {
                CHUNK_BYTE_SIZE
            },
            filter_mask: if filtered { index as u32 } else { 0 },
        })
        .collect()
}

fn region(start: PhysicalAddress, bytes: &[u8]) -> FileRegion<'_> {
    let range = FileRange::new(start, bytes.len() as u64).unwrap();
    FileRegion::new(range, bytes).unwrap()
}

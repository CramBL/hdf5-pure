use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion, StoredAddressExt};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, StoredAddress,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::{
    ChunkRecord, DecodeFrame, DecodePrefix, ExtensibleArrayHeader, ExtensibleArrayHeaderLocator,
    FormatWidths, IndexSlots,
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

use core::num::NonZeroU16;

use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion, RelativeAddressExt};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, FormatWidths, SymbolTableEntry, SymbolTableNode,
    SymbolTableNodeContext, SymbolTableNodeLocator, SymbolTableNodePrefix,
};
use rstest::rstest;
use test_util::symbol_table::{self, Entry};
use test_util::widths::Widths;

fn widths(offsets: OffsetWidth, lengths: LengthWidth) -> (Widths, FormatWidths) {
    (
        Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
        FormatWidths { offsets, lengths },
    )
}

fn prefix_bytes(symbol_count: u16, reserved: u8) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(symbol_table::SIGNATURE);
    bytes[4] = 1;
    bytes[5] = reserved;
    bytes[6..8].copy_from_slice(&symbol_count.to_le_bytes());
    bytes
}

fn fixture_entries(
    count: usize,
    offsets: OffsetWidth,
    lengths: LengthWidth,
) -> (Vec<Entry>, Vec<SymbolTableEntry>) {
    let mut raw = Vec::with_capacity(count);
    let mut expected = Vec::with_capacity(count);
    for index in 0..count {
        let index_u64 = index as u64;
        let link_name_offset = match lengths {
            LengthWidth::Two => 0x0100 + 8 * index_u64,
            LengthWidth::Four => 0x0012_3400 + 8 * index_u64,
            LengthWidth::Eight => 0x0102_0304_0506_0700 + 8 * index_u64,
        };
        let object_header_address = match offsets {
            OffsetWidth::Two => 0x0200 + 0x40 * index_u64,
            OffsetWidth::Four => 0x1020_3000 + 0x40 * index_u64,
            OffsetWidth::Eight => 0x0807_0605_0403_0200 + 0x40 * index_u64,
        };
        let cache_type = (index as u32) % 3;
        let scratch_pad = [0x10 + index as u8; 16];
        raw.push(Entry {
            link_name_offset,
            header_address: object_header_address,
            cache_type,
            scratch_pad,
        });
        expected.push(SymbolTableEntry {
            link_name_offset,
            object_header_address: RelativeAddress::new(object_header_address),
            cache_type,
            scratch_pad,
        });
    }
    (raw, expected)
}

#[test]
fn symbol_table_node_prefix_decodes_consumed_length_reserved_byte_and_trailing_bytes() {
    let bytes = prefix_bytes(5, 0xaa);
    let mut with_trailing = bytes.to_vec();
    with_trailing.extend_from_slice(&[0xde, 0xad, 0xbe]);
    let k = NonZeroU16::new(4);

    let parsed = SymbolTableNodePrefix::decode_prefix(&with_trailing, k).unwrap();
    assert_eq!(parsed.consumed(), 8);
    let prefix = parsed.into_value();
    assert_eq!(prefix.symbol_count(), 5);

    assert_eq!(
        SymbolTableNodePrefix::decode_frame(&bytes, k).unwrap(),
        prefix,
    );
    assert_eq!(
        SymbolTableNodePrefix::decode_frame(&with_trailing, k).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: 8,
            frame_len: 11,
        },
    );
}

#[test]
fn symbol_table_node_prefix_rejects_truncated_input() {
    let bytes = prefix_bytes(2, 0);
    for available in 0..8 {
        let expected = if available < 4 {
            4
        } else if available < 5 {
            5
        } else if available < 6 {
            6
        } else {
            8
        };
        let error = FormatError::UnexpectedEof {
            expected,
            available,
        };
        assert_eq!(
            SymbolTableNodePrefix::decode_prefix(&bytes[..available], None).unwrap_err(),
            error,
        );
        assert_eq!(
            SymbolTableNodePrefix::decode_frame(&bytes[..available], None).unwrap_err(),
            error,
        );
    }
}

#[rstest]
#[case::signature(0, b'X', FormatError::InvalidSymbolTableNodeSignature)]
#[case::version(4, 2, FormatError::InvalidSymbolTableNodeVersion(2))]
fn symbol_table_node_prefix_rejects_bad_signature_and_version(
    #[case] at: usize,
    #[case] byte: u8,
    #[case] expected: FormatError,
) {
    let mut bytes = prefix_bytes(1, 0);
    bytes[at] = byte;
    assert_eq!(
        SymbolTableNodePrefix::decode_prefix(&bytes, NonZeroU16::new(4)).unwrap_err(),
        expected,
    );
    assert_eq!(
        SymbolTableNodePrefix::decode_frame(&bytes, NonZeroU16::new(4)).unwrap_err(),
        expected,
    );
}

#[rstest]
#[case::at_capacity(NonZeroU16::new(2), 4, Ok(4))]
#[case::above_capacity(
    NonZeroU16::new(2),
    5,
    Err(FormatError::InvalidSymbolTableNodeSymbolCount { symbols: 5, capacity: 4 })
)]
#[case::capacity_past_u16_max(NonZeroU16::new(u16::MAX), u16::MAX, Ok(u16::MAX))]
#[case::unchecked_capacity(None, u16::MAX, Ok(u16::MAX))]
fn symbol_table_node_prefix_checks_symbol_count_against_twice_k(
    #[case] k: Option<NonZeroU16>,
    #[case] symbol_count: u16,
    #[case] expected: Result<u16, FormatError>,
) {
    let bytes = prefix_bytes(symbol_count, 0);
    assert_eq!(
        SymbolTableNodePrefix::decode_prefix(&bytes, k)
            .map(|parsed| parsed.into_value().symbol_count()),
        expected,
    );
    assert_eq!(
        SymbolTableNodePrefix::decode_frame(&bytes, k).map(|prefix| prefix.symbol_count()),
        expected,
    );
}

#[rstest]
fn symbol_table_entry_decodes_independent_widths_reserved_and_raw_scratch_pad(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let (wire_widths, format_widths) = widths(offsets, lengths);
    let link_name_offset: u64 = match lengths {
        LengthWidth::Two => 0x1234,
        LengthWidth::Four => 0x1234_5678,
        LengthWidth::Eight => 0x1234_5678_9abc_def0,
    };
    let object_header_address: u64 = match offsets {
        OffsetWidth::Two => 0xffff,
        OffsetWidth::Four => 0xffff_ffff,
        OffsetWidth::Eight => u64::MAX,
    };
    let scratch_pad = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let fixture = Entry {
        link_name_offset,
        header_address: object_header_address,
        cache_type: 0xfeed_face,
        scratch_pad,
    };
    let mut bytes = fixture.build(wire_widths);
    let reserved_at = Entry::cache_type_at(wire_widths) + 4;
    bytes[reserved_at..reserved_at + 4].copy_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd]);
    let expected_len = Entry::encoded_len(wire_widths);
    assert_eq!(bytes.len(), expected_len);

    let expected = SymbolTableEntry {
        link_name_offset,
        object_header_address: RelativeAddress::new(object_header_address),
        cache_type: 0xfeed_face,
        scratch_pad,
    };
    let mut with_trailing = bytes.clone();
    with_trailing.extend_from_slice(&[0x55, 0x66]);

    let parsed = SymbolTableEntry::decode_prefix(&with_trailing, format_widths).unwrap();
    assert_eq!(parsed.consumed(), expected_len);
    assert_eq!(parsed.into_value(), expected);

    assert_eq!(
        SymbolTableEntry::decode_frame(&bytes, format_widths).unwrap(),
        expected,
    );
    assert_eq!(
        SymbolTableEntry::decode_frame(&with_trailing, format_widths).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected_len,
            frame_len: expected_len + 2,
        },
    );
}

#[rstest]
fn symbol_table_entry_rejects_truncated_input(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let (wire_widths, format_widths) = widths(offsets, lengths);
    let bytes = Entry::new(0x10, 0x200).build(wire_widths);
    let len_width = usize::from(lengths.get());
    let offset_width = usize::from(offsets.get());
    let cache_end = len_width + offset_width + 4;
    let reserved_end = cache_end + 4;
    let total_len = reserved_end + 16;

    for available in 0..total_len {
        let expected = if available < len_width {
            len_width
        } else if available < len_width + offset_width {
            len_width + offset_width
        } else if available < cache_end {
            cache_end
        } else if available < reserved_end {
            reserved_end
        } else {
            total_len
        };
        let error = FormatError::UnexpectedEof {
            expected,
            available,
        };
        assert_eq!(
            SymbolTableEntry::decode_prefix(&bytes[..available], format_widths).unwrap_err(),
            error,
        );
        assert_eq!(
            SymbolTableEntry::decode_frame(&bytes[..available], format_widths).unwrap_err(),
            error,
        );
    }
}

#[rstest]
fn symbol_table_node_decodes_exact_counted_entries_across_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(0, 1, 3)] count: usize,
) {
    let (wire_widths, format_widths) = widths(offsets, lengths);
    let (raw_entries, expected_entries) = fixture_entries(count, offsets, lengths);
    let node_bytes = symbol_table::node(&raw_entries, wire_widths);
    let prefix = SymbolTableNodePrefix::decode_frame(&node_bytes[..8], NonZeroU16::new(4)).unwrap();
    let context = SymbolTableNodeContext::new(format_widths, prefix);
    assert_eq!(context.widths(), format_widths);
    assert_eq!(context.prefix(), prefix);

    let decoded = SymbolTableNode::decode_frame(&node_bytes[8..], context).unwrap();
    assert_eq!(
        decoded,
        SymbolTableNode {
            entries: expected_entries,
        },
    );
}

#[rstest]
#[case::short_by_one(2, 79)]
#[case::empty_for_nonzero_count(1, 0)]
#[case::large_count_short_frame(u16::MAX, 1)]
fn symbol_table_node_rejects_truncated_entry_region(
    #[case] symbol_count: u16,
    #[case] available: usize,
) {
    let (_, format_widths) = widths(OffsetWidth::Eight, LengthWidth::Eight);
    let prefix = SymbolTableNodePrefix::decode_frame(&prefix_bytes(symbol_count, 0), None).unwrap();
    let context = SymbolTableNodeContext::new(format_widths, prefix);
    let frame = vec![0u8; available];
    let expected = usize::from(symbol_count) * 40;
    assert_eq!(
        SymbolTableNode::decode_frame(&frame, context).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available,
        },
    );
}

#[rstest]
#[case::zero_entries_with_trailing_byte(0, 1)]
#[case::unused_slot_after_in_use_entries(2, 40)]
fn symbol_table_node_rejects_trailing_bytes_past_counted_entries(
    #[case] symbol_count: u16,
    #[case] extra: usize,
) {
    let (wire_widths, format_widths) = widths(OffsetWidth::Eight, LengthWidth::Eight);
    let (raw_entries, _) = fixture_entries(
        usize::from(symbol_count),
        OffsetWidth::Eight,
        LengthWidth::Eight,
    );
    let node_bytes = symbol_table::node(&raw_entries, wire_widths);
    let prefix = SymbolTableNodePrefix::decode_frame(&node_bytes[..8], NonZeroU16::new(4)).unwrap();
    let context = SymbolTableNodeContext::new(format_widths, prefix);
    let consumed = usize::from(symbol_count) * 40;
    let mut frame = node_bytes[8..].to_vec();
    frame.extend(vec![0xff; extra]);
    assert_eq!(
        SymbolTableNode::decode_frame(&frame, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed,
            frame_len: consumed + extra,
        },
    );
}

#[test]
fn symbol_table_node_locator_and_entries_ref_preserve_physical_range_errors() {
    let (wire_widths, format_widths) = widths(OffsetWidth::Eight, LengthWidth::Eight);
    let (raw_entries, _) = fixture_entries(2, OffsetWidth::Eight, LengthWidth::Eight);
    let node_bytes = symbol_table::node(&raw_entries, wire_widths);
    let locator = SymbolTableNodeLocator::new(
        format_widths,
        BaseAddress::new(512),
        RelativeAddress::new(0x40),
        NonZeroU16::new(4),
    );

    let short_prefix_range = FileRange::new(PhysicalAddress::new(512 + 0x40), 7).unwrap();
    let short_prefix_region = FileRegion::new(short_prefix_range, &node_bytes[..7]).unwrap();
    assert_eq!(
        locator.parse(short_prefix_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: 512 + 0x40,
            required_length: 8,
            provided_start: 512 + 0x40,
            provided_length: 7,
        },
    );

    let prefix_range = locator.parse_range().unwrap();
    let prefix_region = FileRegion::new(prefix_range, &node_bytes[..8]).unwrap();
    let entries_ref = locator.parse(prefix_region).unwrap();
    let short_entries_range = FileRange::new(entries_ref.parse_range().start(), 79).unwrap();
    let short_entries_region =
        FileRegion::new(short_entries_range, &node_bytes[8..8 + 79]).unwrap();
    assert_eq!(
        entries_ref.parse(short_entries_region).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: 512 + 0x48,
            required_length: 80,
            provided_start: 512 + 0x48,
            provided_length: 79,
        },
    );

    let overflow_locator = SymbolTableNodeLocator::new(
        format_widths,
        BaseAddress::new(0),
        RelativeAddress::new(u64::MAX - 8),
        NonZeroU16::new(4),
    );
    let overflow_prefix_range = overflow_locator.parse_range().unwrap();
    let overflow_prefix_region = FileRegion::new(overflow_prefix_range, &node_bytes[..8]).unwrap();
    assert_eq!(
        overflow_locator.parse(overflow_prefix_region).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 80,
        },
    );
}

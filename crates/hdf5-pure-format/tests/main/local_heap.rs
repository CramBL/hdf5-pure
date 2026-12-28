use hdf5_pure_core::__private::{FileRange, FileRegion};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    DecodeFrame as _, DecodePrefix as _, FormatWidths, LocalHeapHeader, LocalHeapLocator,
};
use rstest::rstest;
use test_util::conformance::FrameSpec;
use test_util::local_heap::{self, Segment};
use test_util::widths::Widths;

use crate::conformance;

fn widths(offsets: OffsetWidth, lengths: LengthWidth) -> (Widths, FormatWidths) {
    (
        Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
        FormatWidths { offsets, lengths },
    )
}

fn header_bytes(
    wire_widths: Widths,
    data_segment_size: usize,
    free_list_head: u64,
    data_segment_address: u64,
) -> Vec<u8> {
    let mut segment = Segment::of_names(data_segment_address, &[]);
    segment.bytes = vec![0; data_segment_size];
    segment.free_list_head = free_list_head;
    segment.header(wire_widths)
}

#[rstest]
fn local_heap_header_decodes_independent_widths_and_reserved_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let (wire_widths, format_widths) = widths(offsets, lengths);
    let data_segment_size: usize = match lengths {
        LengthWidth::Two => 0x1234,
        LengthWidth::Four | LengthWidth::Eight => 0x0012_3456,
    };
    let free_list_head: u64 = match lengths {
        LengthWidth::Two => 0x0567,
        LengthWidth::Four => 0x0056_789a,
        LengthWidth::Eight => 0x0123_4567_89ab_cdef,
    };
    let data_segment_address: u64 = match offsets {
        OffsetWidth::Two => 0x4321,
        OffsetWidth::Four => 0x1234_5678,
        OffsetWidth::Eight => 0x1020_3040_5060_7080,
    };

    let mut bytes = header_bytes(
        wire_widths,
        data_segment_size,
        free_list_head,
        data_segment_address,
    );
    bytes[5..8].copy_from_slice(&[0xaa, 0xbb, 0xcc]);
    let expected_len = local_heap::header_len(wire_widths);
    assert_eq!(bytes.len(), expected_len);

    let header = LocalHeapHeader::decode_frame(&bytes, format_widths).unwrap();
    assert_eq!(header.data_segment_size(), data_segment_size as u64);
    assert_eq!(header.free_list_head_offset(), free_list_head);
    assert_eq!(
        header.data_segment_address(),
        RelativeAddress::new(data_segment_address),
    );

    conformance::assert_decode_prefix_roundtrip(
        &bytes,
        format_widths,
        &[0xde, 0xad, 0xbe, 0xef],
        &header,
    );
    conformance::assert_decode_frame_roundtrip(
        &bytes,
        format_widths,
        &[0xde, 0xad, 0xbe, 0xef],
        &header,
    );
}

#[rstest]
fn local_heap_header_rejects_truncated_input(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let (wire_widths, format_widths) = widths(offsets, lengths);
    let bytes = header_bytes(wire_widths, 64, 1, 0x200);
    let len_width = usize::from(lengths.get());
    let offset_width = usize::from(offsets.get());

    let expected_for = |available: usize| {
        let expected = if available < 4 {
            4
        } else if available < 5 {
            5
        } else if available < 8 {
            8
        } else if available < 8 + len_width {
            8 + len_width
        } else if available < 8 + 2 * len_width {
            8 + 2 * len_width
        } else {
            8 + 2 * len_width + offset_width
        };
        FormatError::UnexpectedEof {
            expected,
            available,
        }
    };

    let frame = FrameSpec::new(&bytes);
    conformance::assert_decode_prefix_truncated::<LocalHeapHeader, _, _>(
        &frame,
        format_widths,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
    conformance::assert_decode_frame_truncated::<LocalHeapHeader, _, _>(
        &frame,
        format_widths,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
}

#[test]
fn local_heap_header_rejects_bad_signature_and_version() {
    let (wire_widths, format_widths) = widths(OffsetWidth::Eight, LengthWidth::Eight);
    let bytes = header_bytes(wire_widths, 32, 1, 0x100);
    let frame = FrameSpec::new(&bytes);

    frame.check_bad_signature(0, b"X", |mutated| {
        assert_eq!(
            LocalHeapHeader::decode_prefix(mutated, format_widths).unwrap_err(),
            FormatError::InvalidLocalHeapSignature,
        );
        assert_eq!(
            LocalHeapHeader::decode_frame(mutated, format_widths).unwrap_err(),
            FormatError::InvalidLocalHeapSignature,
        );
    });
    frame.check_bad_versions(4, [1, 2, 255], |version, mutated| {
        assert_eq!(
            LocalHeapHeader::decode_prefix(mutated, format_widths).unwrap_err(),
            FormatError::InvalidLocalHeapVersion(version),
        );
        assert_eq!(
            LocalHeapHeader::decode_frame(mutated, format_widths).unwrap_err(),
            FormatError::InvalidLocalHeapVersion(version),
        );
    });
}

#[rstest]
#[case::two(OffsetWidth::Two, 0xffff)]
#[case::four(OffsetWidth::Four, 0xffff_ffff)]
#[case::eight(OffsetWidth::Eight, u64::MAX)]
fn local_heap_header_rejects_undefined_data_segment_address(
    #[case] offsets: OffsetWidth,
    #[case] undefined: u64,
) {
    let (wire_widths, format_widths) = widths(offsets, LengthWidth::Eight);
    let bytes = header_bytes(wire_widths, 32, 1, undefined);
    assert_eq!(
        LocalHeapHeader::decode_prefix(&bytes, format_widths).unwrap_err(),
        FormatError::UndefinedLocalHeapDataSegment,
    );
    assert_eq!(
        LocalHeapHeader::decode_frame(&bytes, format_widths).unwrap_err(),
        FormatError::UndefinedLocalHeapDataSegment,
    );
}

#[rstest]
#[case::four_accepts_u16_max(OffsetWidth::Four, 0xffff)]
#[case::eight_accepts_u32_max(OffsetWidth::Eight, 0xffff_ffff)]
fn local_heap_header_accepts_narrower_undefined_sentinel_at_wider_offset_width(
    #[case] offsets: OffsetWidth,
    #[case] address: u64,
) {
    let (wire_widths, format_widths) = widths(offsets, LengthWidth::Four);
    let bytes = header_bytes(wire_widths, 32, 1, address);
    let header = LocalHeapHeader::decode_frame(&bytes, format_widths).unwrap();
    assert_eq!(header.data_segment_address(), RelativeAddress::new(address));
}

#[test]
fn local_heap_locator_preserves_physical_region_and_overflow_errors() {
    let (wire_widths, format_widths) = widths(OffsetWidth::Eight, LengthWidth::Eight);
    let bytes = header_bytes(wire_widths, 32, 1, 0x200);
    let short_range = FileRange::new(PhysicalAddress::new(512), 31).unwrap();
    let short_region = FileRegion::new(short_range, &bytes[..31]).unwrap();
    assert_eq!(
        LocalHeapLocator::new(
            format_widths,
            BaseAddress::new(512),
            RelativeAddress::new(0)
        )
        .parse(short_region)
        .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: 512,
            required_length: 32,
            provided_start: 512,
            provided_length: 31,
        },
    );

    let overflow_bytes = header_bytes(wire_widths, 32, 1, u64::MAX - 16);
    let header_range = FileRange::new(PhysicalAddress::new(0), 32).unwrap();
    let header_region = FileRegion::new(header_range, &overflow_bytes).unwrap();
    assert_eq!(
        LocalHeapLocator::new(format_widths, BaseAddress::new(0), RelativeAddress::new(0))
            .parse(header_region)
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 16,
            length: 32,
        },
    );
}

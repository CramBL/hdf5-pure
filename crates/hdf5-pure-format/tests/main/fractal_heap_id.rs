use core::ptr;

use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{FormatError, RelativeAddress};
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, Encode, FILTER_PIPELINE_VERSION_TWO, FilterDescription,
    FilterPipeline, FormatWidths, FractalHeapFiltering, FractalHeapHeader, FractalHeapIdKind,
    FractalHeapIdLayout, FractalHeapIdView, HugeHeapIdEncoding, HugeIndirectKeyEncoding,
    HugeObjectReference, LengthWidth, ManagedHeapIdEncoding, OffsetWidth,
};
use rstest::rstest;
use test_util::fractal_heap::{Header, TinyId};
use test_util::widths::Widths;

#[rstest]
#[case::managed(10, false, vec![0x00, 42, 0, 0, 0, 0, 13, 0, 0xaa, 0xbb])]
#[case::tiny_normal(10, false, padded_tiny_id(10, b"hi"))]
#[case::tiny_extended(22, false, padded_tiny_id(22, b"hello"))]
#[case::huge_indirect(10, false, vec![0x10, 5, 0, 0, 0, 0, 0, 0, 0, 0])]
#[case::huge_direct(20, false, unfiltered_direct_huge_id(20, 0x1234, 17))]
#[case::filtered_huge_indirect(10, true, vec![0x10, 5, 0, 0, 0, 0, 0, 0, 0, 0])]
#[case::filtered_huge_direct(32, true, filtered_direct_huge_id(32, 0x1234, 17, 0, 1024))]
fn decode_prefix_consumes_full_configured_slot_and_ignores_trailing_bytes(
    #[case] id_length: u16,
    #[case] filtered: bool,
    #[case] slot: Vec<u8>,
) {
    let layout = id_layout(id_length, filtered);
    let mut input = slot.clone();
    input.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    let parsed = FractalHeapIdView::decode_prefix(&input, layout).unwrap();
    let expected = FractalHeapIdView::decode_frame(&slot, layout).unwrap();

    assert_eq!(parsed.consumed(), usize::from(id_length));
    assert_eq!(parsed.value().kind(), expected.kind());
    assert_eq!(layout.parse(&slot).unwrap().kind(), expected.kind());
    if let FractalHeapIdKind::Tiny { bytes } = parsed.value().kind() {
        let start = if id_length <= 18 { 1 } else { 2 };
        assert!(ptr::eq(bytes, &input[start..start + bytes.len()]));
    }
}

#[rstest]
#[case::managed(10, false, vec![0x00, 42, 0, 0, 0, 0, 13, 0, 0, 0])]
#[case::tiny_normal(10, false, padded_tiny_id(10, b"hi"))]
#[case::tiny_extended(22, false, padded_tiny_id(22, b"hello"))]
#[case::huge_indirect(10, false, vec![0x10, 5, 0, 0, 0, 0, 0, 0, 0, 0])]
#[case::huge_direct(20, false, unfiltered_direct_huge_id(20, 0x1234, 17))]
fn decode_frame_rejects_short_and_long_slices(
    #[case] id_length: u16,
    #[case] filtered: bool,
    #[case] slot: Vec<u8>,
) {
    let layout = id_layout(id_length, filtered);
    let expected = usize::from(id_length);

    let short = &slot[..expected - 1];
    assert_eq!(
        FractalHeapIdView::decode_frame(short, layout).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available: expected - 1,
        }
    );
    assert_eq!(
        FractalHeapIdView::decode_prefix(short, layout).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available: expected - 1,
        }
    );

    let mut long = slot;
    long.push(0x99);
    assert_eq!(
        FractalHeapIdView::decode_frame(&long, layout).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected,
            frame_len: expected + 1,
        }
    );
}

#[test]
fn decode_prefix_rejects_tiny_payload_past_slot_even_with_trailing_bytes() {
    let layout = id_layout(4, false);
    let input = [0x2f, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    assert_eq!(
        FractalHeapIdView::decode_prefix(&input, layout).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 17,
            available: 4,
        }
    );
}

#[test]
fn decode_prefix_rejects_zero_width_id_slot() {
    let layout = id_layout(0, false);
    assert_eq!(
        FractalHeapIdView::decode_prefix(&[0x00, 0x01], layout).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 1,
            available: 0,
        }
    );
}

#[test]
fn decode_prefix_decodes_huge_variants_under_configured_layout() {
    let direct_layout = id_layout(20, false);
    let direct_slot = unfiltered_direct_huge_id(20, 0x1234, 17);
    let parsed = FractalHeapIdView::decode_prefix(&direct_slot, direct_layout).unwrap();
    assert_eq!(parsed.consumed(), 20);
    assert_eq!(
        parsed.value().kind(),
        FractalHeapIdKind::Huge(HugeObjectReference::Inline {
            addr: RelativeAddress::new(0x1234),
            len: 17,
        })
    );

    let indirect_layout = FractalHeapIdLayout::with_huge_key_encoding(
        &heap_header(8, false),
        OffsetWidth::Eight,
        LengthWidth::Eight,
        HugeIndirectKeyEncoding::Libhdf5,
    );
    let indirect_slot = [0x10, 5, 1, 0, 0, 0, 0, 0, 0xff];
    let parsed = FractalHeapIdView::decode_prefix(&indirect_slot, indirect_layout).unwrap();
    assert_eq!(parsed.consumed(), 8);
    let FractalHeapIdKind::Huge(HugeObjectReference::Indexed(key)) = parsed.value().kind() else {
        panic!("expected indirect huge ID, got {:?}", parsed.value().kind());
    };
    assert_eq!(key.value(), 261);
    assert_eq!(key.encoding(), HugeIndirectKeyEncoding::Libhdf5);
}

#[rstest]
#[case::attribute(40, 8, 100, 42, vec![0x00, 100, 0, 0, 0, 0, 42, 0])]
#[case::padded(8, 12, 0xab, 0xcdef, vec![0x00, 0xab, 0xef, 0xcd, 0, 0, 0, 0, 0, 0, 0, 0])]
#[case::wide_offset(64, 11, u64::MAX, 0xab, vec![0x00, 255, 255, 255, 255, 255, 255, 255, 255, 0xab, 0])]
fn managed_encoding_writes_exact_slot_and_preserves_surrounding_bytes(
    #[case] max_heap_size: u16,
    #[case] heap_id_length: u16,
    #[case] heap_offset: u64,
    #[case] object_length: u64,
    #[case] expected: Vec<u8>,
) {
    let mut header = heap_header(heap_id_length, false);
    header.max_heap_size = max_heap_size;
    let encoding = ManagedHeapIdEncoding::new(&header, heap_offset, object_length).unwrap();
    let required = usize::from(heap_id_length);
    assert_eq!(encoding.encoded_len(), required);

    let mut output = vec![GUARD; 1 + required + 2];
    for available in [0, required - 1] {
        assert_eq!(
            FormatError::from(
                encoding
                    .encode_into(&mut output[1..1 + available])
                    .unwrap_err()
            ),
            FormatError::UnexpectedEof {
                expected: required,
                available,
            },
        );
        assert_eq!(output, vec![GUARD; 1 + required + 2]);
    }

    assert_eq!(encoding.encode_into(&mut output[1..]).unwrap(), required);
    assert_eq!(output[0], GUARD);
    assert_eq!(&output[1..1 + required], expected.as_slice());
    assert_eq!(&output[1 + required..], &[GUARD, GUARD]);

    let layout = FractalHeapIdLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight);
    let decoded = FractalHeapIdView::decode_frame(&output[1..1 + required], layout).unwrap();
    assert_eq!(
        decoded.kind(),
        FractalHeapIdKind::Managed {
            heap_offset,
            object_length,
        }
    );
}

#[rstest]
#[case::zero_heap_bits(0, 8, 0, 1, FormatError::InvalidFractalHeapGeometry)]
#[case::heap_bits_over_64(65, 11, 0, 1, FormatError::InvalidFractalHeapGeometry)]
#[case::slot_too_short_for_fields(40, 7, 0, 1, FormatError::InvalidFractalHeapGeometry)]
#[case::offset_overflow(
    40,
    8,
    1 << 40,
    1,
    FormatError::Internal("heap offset 1099511627776 does not fit the heap's 40-bit offsets".into())
)]
#[case::length_overflow(
    40,
    8,
    0,
    1 << 16,
    FormatError::Internal("a managed object length does not fit a 8-byte heap ID".into())
)]
fn managed_encoding_rejects_invalid_geometry_or_values(
    #[case] max_heap_size: u16,
    #[case] heap_id_length: u16,
    #[case] heap_offset: u64,
    #[case] object_length: u64,
    #[case] expected: FormatError,
) {
    let mut header = heap_header(heap_id_length, false);
    header.max_heap_size = max_heap_size;
    assert_eq!(
        ManagedHeapIdEncoding::new(&header, heap_offset, object_length).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::eight_byte_slot(8, EIGHT_WIDTHS, 261, vec![0x10, 5, 1, 0, 0, 0, 0, 0])]
#[case::padded_ten_byte_slot(10, EIGHT_WIDTHS, 0x0102_0304_0506_0708, vec![0x10, 8, 7, 6, 5, 4, 3, 2, 1, 0])]
#[case::two_byte_length_width(
    5,
    FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Two },
    0x1234,
    vec![0x10, 0x34, 0x12, 0, 0]
)]
fn huge_indirect_encoding_writes_exact_slot_and_preserves_surrounding_bytes(
    #[case] heap_id_length: u16,
    #[case] widths: FormatWidths,
    #[case] huge_id: u64,
    #[case] expected: Vec<u8>,
) {
    let header = heap_header(heap_id_length, false);
    let encoding = HugeHeapIdEncoding::indirect(&header, widths, huge_id).unwrap();
    let required = usize::from(heap_id_length);
    assert_eq!(encoding.encoded_len(), required);

    let mut output = vec![GUARD; 1 + required + 2];
    for available in [0, required - 1] {
        assert_eq!(
            FormatError::from(
                encoding
                    .encode_into(&mut output[1..1 + available])
                    .unwrap_err()
            ),
            FormatError::UnexpectedEof {
                expected: required,
                available,
            },
        );
        assert_eq!(output, vec![GUARD; 1 + required + 2]);
    }

    assert_eq!(encoding.encode_into(&mut output[1..]).unwrap(), required);
    assert_eq!(output[0], GUARD);
    assert_eq!(&output[1..1 + required], expected.as_slice());
    assert_eq!(&output[1 + required..], &[GUARD, GUARD]);

    let layout = FractalHeapIdLayout::new(&header, widths.offsets, widths.lengths);
    let decoded = FractalHeapIdView::decode_frame(&output[1..1 + required], layout).unwrap();
    let FractalHeapIdKind::Huge(HugeObjectReference::Indexed(key)) = decoded.kind() else {
        panic!("expected indirect huge ID, got {:?}", decoded.kind());
    };
    assert_eq!(key.value(), huge_id);
}

#[rstest]
#[case::exact_eight_byte_widths(
    17,
    EIGHT_WIDTHS,
    0x1234,
    40,
    vec![0x10, 0x34, 0x12, 0, 0, 0, 0, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0]
)]
#[case::padded_narrow_widths(
    10,
    FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Two },
    0x1234,
    0x002a,
    vec![0x10, 0x34, 0x12, 0x2a, 0x00, 0, 0, 0, 0, 0]
)]
fn huge_direct_encoding_writes_exact_slot_and_preserves_surrounding_bytes(
    #[case] heap_id_length: u16,
    #[case] widths: FormatWidths,
    #[case] address: u64,
    #[case] length: u64,
    #[case] expected: Vec<u8>,
) {
    let header = heap_header(heap_id_length, false);
    let encoding =
        HugeHeapIdEncoding::direct(&header, widths, RelativeAddress::new(address), length).unwrap();
    let required = usize::from(heap_id_length);
    assert_eq!(encoding.encoded_len(), required);

    let mut output = vec![GUARD; 1 + required + 2];
    for available in [0, required - 1] {
        assert_eq!(
            FormatError::from(
                encoding
                    .encode_into(&mut output[1..1 + available])
                    .unwrap_err()
            ),
            FormatError::UnexpectedEof {
                expected: required,
                available,
            },
        );
        assert_eq!(output, vec![GUARD; 1 + required + 2]);
    }

    assert_eq!(encoding.encode_into(&mut output[1..]).unwrap(), required);
    assert_eq!(output[0], GUARD);
    assert_eq!(&output[1..1 + required], expected.as_slice());
    assert_eq!(&output[1 + required..], &[GUARD, GUARD]);

    let layout = FractalHeapIdLayout::new(&header, widths.offsets, widths.lengths);
    let decoded = FractalHeapIdView::decode_frame(&output[1..1 + required], layout).unwrap();
    assert_eq!(
        decoded.kind(),
        FractalHeapIdKind::Huge(HugeObjectReference::Inline {
            addr: RelativeAddress::new(address),
            len: length,
        })
    );
}

#[rstest]
#[case::filtered(8, true, EIGHT_WIDTHS, 1, FormatError::UnsupportedFilteredHeapObject)]
#[case::direct_layout(
    17,
    false,
    EIGHT_WIDTHS,
    1,
    FormatError::Internal("a key was encoded into a heap ID that holds its object's address".into())
)]
#[case::zero_slot(
    0,
    false,
    EIGHT_WIDTHS,
    0,
    FormatError::Internal("a heap ID was encoded for a heap whose IDs are empty".into())
)]
#[case::prefix_only_slot(1, false, EIGHT_WIDTHS, 0, FormatError::InvalidFractalHeapGeometry)]
#[case::key_exceeds_length_width(
    8,
    false,
    FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Two },
    65_536,
    FormatError::LengthTooLarge { length: 65_536, length_size: 2 }
)]
#[case::key_exceeds_id_payload(
    8,
    false,
    EIGHT_WIDTHS,
    1 << 56,
    FormatError::Internal("a huge object key does not fit a 8-byte heap ID".into())
)]
fn huge_indirect_encoding_rejects_invalid_layout_or_key(
    #[case] heap_id_length: u16,
    #[case] filtered: bool,
    #[case] widths: FormatWidths,
    #[case] huge_id: u64,
    #[case] expected: FormatError,
) {
    let header = heap_header(heap_id_length, filtered);
    assert_eq!(
        HugeHeapIdEncoding::indirect(&header, widths, huge_id).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::filtered(
    29,
    true,
    EIGHT_WIDTHS,
    0x100,
    17,
    FormatError::UnsupportedFilteredHeapObject
)]
#[case::indirect_layout(
    8,
    false,
    EIGHT_WIDTHS,
    0x100,
    17,
    FormatError::Internal("an address was encoded into a heap ID that holds a B-tree key".into())
)]
#[case::address_too_large(
    8,
    false,
    FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Two },
    0x1_0000,
    17,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::undefined_address(
    8,
    false,
    FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Two },
    u64::from(u16::MAX),
    17,
    FormatError::DefinedAddressIsUndefined {
        address: u64::from(u16::MAX),
        offset_size: 2,
    }
)]
#[case::length_too_large(
    8,
    false,
    FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Two },
    0x100,
    0x1_0000,
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
)]
#[case::zero_length(
    17,
    false,
    EIGHT_WIDTHS,
    0x100,
    0,
    FormatError::InvalidFractalHeapGeometry
)]
#[case::address_length_overflow(
    17,
    false,
    EIGHT_WIDTHS,
    u64::MAX - 16,
    17,
    FormatError::OffsetOverflow { offset: u64::MAX - 16, length: 17 }
)]
fn huge_direct_encoding_rejects_invalid_layout_or_location(
    #[case] heap_id_length: u16,
    #[case] filtered: bool,
    #[case] widths: FormatWidths,
    #[case] address: u64,
    #[case] length: u64,
    #[case] expected: FormatError,
) {
    let header = heap_header(heap_id_length, filtered);
    assert_eq!(
        HugeHeapIdEncoding::direct(&header, widths, RelativeAddress::new(address), length)
            .unwrap_err(),
        expected
    );
}

fn heap_header(heap_id_length: u16, filtered: bool) -> FractalHeapHeader {
    let bytes = Header::new(u64::MAX)
        .heap_id_length(heap_id_length)
        .build(Widths::EIGHT);
    let mut header = FractalHeapHeader::decode_frame(&bytes, EIGHT_WIDTHS).unwrap();
    header.max_heap_size = 40;
    header.max_direct_block_size = 65_536;
    header.max_managed_object_size = 65_535;
    header.btree_huge_objects_address = RelativeAddress::new(0x800);
    if filtered {
        header.filtering = FractalHeapFiltering::Filtered {
            root_direct_block_size: 0,
            root_filter_mask: 0,
            pipeline: FilterPipeline::new(
                FILTER_PIPELINE_VERSION_TWO,
                vec![FilterDescription {
                    filter_id: 32_001,
                    name: None,
                    flags: 0,
                    client_data: vec![],
                }],
            )
            .unwrap(),
        };
    }
    header
}

fn id_layout(heap_id_length: u16, filtered: bool) -> FractalHeapIdLayout {
    FractalHeapIdLayout::new(
        &heap_header(heap_id_length, filtered),
        OffsetWidth::Eight,
        LengthWidth::Eight,
    )
}

fn padded_tiny_id(width: u16, payload: &[u8]) -> Vec<u8> {
    let mut bytes = TinyId::new(width, payload).unwrap().build();
    let start = if width <= 18 { 1 } else { 2 };
    bytes[start + payload.len()..].fill(0x5a);
    bytes
}

fn unfiltered_direct_huge_id(width: u16, address: u64, length: u64) -> Vec<u8> {
    let mut bytes = vec![0x10];
    bytes.extend_from_slice(&address.to_le_bytes());
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.resize(usize::from(width), 0x77);
    bytes
}

fn filtered_direct_huge_id(
    width: u16,
    address: u64,
    encoded_size: u64,
    filter_mask: u32,
    decoded_size: u64,
) -> Vec<u8> {
    let mut bytes = vec![0x10];
    bytes.extend_from_slice(&address.to_le_bytes());
    bytes.extend_from_slice(&encoded_size.to_le_bytes());
    bytes.extend_from_slice(&filter_mask.to_le_bytes());
    bytes.extend_from_slice(&decoded_size.to_le_bytes());
    bytes.resize(usize::from(width), 0x77);
    bytes
}

const EIGHT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
const GUARD: u8 = 0xa5;

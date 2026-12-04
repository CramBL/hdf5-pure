use core::ptr;

use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{FormatError, StoredAddress};
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, FILTER_PIPELINE_VERSION_TWO, FilterDescription, FilterPipeline,
    FormatWidths, FractalHeapFiltering, FractalHeapHeader, FractalHeapIdKind, FractalHeapIdLayout,
    FractalHeapIdView, HugeIndirectKeyEncoding, HugeObjectReference, LengthWidth, OffsetWidth,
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
            addr: StoredAddress::new(0x1234),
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

fn heap_header(heap_id_length: u16, filtered: bool) -> FractalHeapHeader {
    let bytes = Header::new(u64::MAX)
        .heap_id_length(heap_id_length)
        .build(Widths::EIGHT);
    let mut header = FractalHeapHeader::decode_frame(&bytes, EIGHT_WIDTHS).unwrap();
    header.max_heap_size = 40;
    header.max_direct_block_size = 65_536;
    header.max_managed_object_size = 65_535;
    header.btree_huge_objects_address = StoredAddress::new(0x800);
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

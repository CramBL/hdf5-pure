use core::ptr;

use hdf5_pure_core::__private::{FileRange, FileRegion, StoredAddressExt};
use hdf5_pure_core::{FormatError, PhysicalAddress, StoredAddress};
use hdf5_pure_format::__private::{
    self, DecodeFrame, FILTER_PIPELINE_VERSION_TWO, FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED,
    FilterDescription, FilterPipeline, FormatWidths, FractalHeapBlock, FractalHeapBlockLayout,
    FractalHeapChecksumPolicy, FractalHeapDirectBlock, FractalHeapDirectBlockContext,
    FractalHeapDirectBlockView, FractalHeapFiltering, FractalHeapHeader, FractalHeapIndirectBlock,
    FractalHeapIndirectBlockView, LengthWidth, OffsetWidth,
};
use rstest::rstest;
use test_util::fractal_heap;
use test_util::widths::Widths;

#[rstest]
#[case::two_unchecksummed(OffsetWidth::Two, 2, 0, false)]
#[case::four_checksummed(OffsetWidth::Four, 3, 256, true)]
#[case::eight_checksummed(OffsetWidth::Eight, 8, 1024, true)]
fn direct_decode_frame_borrows_block_and_data_across_widths_and_checksum_flags(
    #[case] offset_width: OffsetWidth,
    #[case] block_offset_width: usize,
    #[case] heap_offset: u64,
    #[case] checksummed: bool,
) {
    let context = FractalHeapDirectBlockContext::new(
        StoredAddress::new(96),
        offset_width,
        block_offset_width,
        heap_offset,
        128,
        checksummed,
        FractalHeapChecksumPolicy::Required,
    )
    .unwrap();
    let frame = build_direct_frame(context, 0x5A);
    let view = FractalHeapDirectBlockView::decode_frame(&frame, context).unwrap();
    let data_at = context.data_offset();
    assert!(ptr::eq(view.bytes(), frame.as_slice()));
    assert!(ptr::eq(view.data(), &frame[data_at..]));
    assert_eq!(view.data(), vec![0x5A; 128 - data_at]);
}

#[rstest]
#[case::unchecksummed(false)]
#[case::checksummed(true)]
fn direct_decode_frame_rejects_truncated_and_oversized_frames(#[case] checksummed: bool) {
    let heap = build_heap(OffsetWidth::Eight, 0, checksummed, false);
    let context = direct_root(&heap).context(FractalHeapChecksumPolicy::Required);
    let frame = build_direct_frame(context, 0x33);

    assert_eq!(
        FractalHeapDirectBlockView::decode_frame(&frame[..frame.len() - 1], context).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 128,
            available: 127,
        }
    );

    let mut oversized = frame;
    oversized.push(0);
    assert_eq!(
        FractalHeapDirectBlockView::decode_frame(&oversized, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: 128,
            frame_len: 129,
        }
    );
}

#[rstest]
#[case::signature(0, 0x00, FormatError::InvalidFractalHeapSignature)]
#[case::version(4, 1, FormatError::InvalidFractalHeapVersion(1))]
#[case::owner(5, 97, FormatError::InvalidFractalHeapBlockOwner { expected: 96, actual: 97 })]
#[case::offset(13, 1, FormatError::InvalidFractalHeapBlockOffset { expected: 0, actual: 1 })]
fn direct_decode_frame_rejects_invalid_prefix_fields(
    #[case] position: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
) {
    let heap = build_heap(OffsetWidth::Eight, 0, true, false);
    let context = direct_root(&heap).context(FractalHeapChecksumPolicy::Required);
    let mut frame = build_direct_frame(context, 0x44);
    frame[position] = value;

    assert_eq!(
        FractalHeapDirectBlockView::decode_frame(&frame, context).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::corrupted_payload(127)]
#[case::corrupted_checksum_field(15)]
fn direct_decode_frame_applies_verification_policy_separately_from_checksum_presence(
    #[case] flip_at: usize,
) {
    let heap = build_heap(OffsetWidth::Eight, 0, true, false);
    let base_context = direct_root(&heap).context(FractalHeapChecksumPolicy::Required);
    let mut frame = build_direct_frame(base_context, 0x77);
    let checksum_at = base_context.prefix_len();
    frame[flip_at] ^= 1;
    let expected = u32::from_le_bytes(
        frame[checksum_at..checksum_at + CHECKSUM_LEN]
            .try_into()
            .unwrap(),
    );
    let computed = expected_zeroed_checksum(&frame, checksum_at);

    assert_eq!(
        FractalHeapDirectBlockView::decode_frame(&frame, base_context).unwrap_err(),
        FormatError::ChecksumMismatch { expected, computed }
    );

    let feature_context =
        base_context.with_checksum_policy(FractalHeapChecksumPolicy::FeatureControlled);
    let feature_result = FractalHeapDirectBlockView::decode_frame(&frame, feature_context);
    #[cfg(feature = "checksum")]
    assert_eq!(
        feature_result.unwrap_err(),
        FormatError::ChecksumMismatch { expected, computed }
    );
    #[cfg(not(feature = "checksum"))]
    {
        let view = feature_result.unwrap();
        assert_eq!(view.data().len(), 128 - base_context.data_offset());
    }

    let skip_context = base_context.with_checksum_policy(FractalHeapChecksumPolicy::Skip);
    let skipped = FractalHeapDirectBlockView::decode_frame(&frame, skip_context).unwrap();
    assert_eq!(skipped.bytes(), frame.as_slice());
    assert_eq!(skipped.data(), &frame[base_context.data_offset()..]);
}

#[test]
fn direct_decode_frame_treats_disabled_checksum_as_absent_under_required_policy() {
    let heap = build_heap(OffsetWidth::Eight, 0, false, false);
    let context = direct_root(&heap).context(FractalHeapChecksumPolicy::Required);
    assert!(!context.checksummed());
    assert_eq!(context.data_offset(), context.prefix_len());

    let mut frame = build_direct_frame(context, 0x11);
    *frame.last_mut().unwrap() ^= 0xFF;
    let view = FractalHeapDirectBlockView::decode_frame(&frame, context).unwrap();
    assert_eq!(view.data(), &frame[context.prefix_len()..]);
}

#[rstest]
#[case::undefined_owner(StoredAddress::new(0xFFFF), OffsetWidth::Two, 2, 0, 64, false)]
#[case::overflowing_owner(StoredAddress::new(0x1_0000), OffsetWidth::Two, 2, 0, 64, false)]
#[case::zero_block_offset_width(StoredAddress::new(96), OffsetWidth::Eight, 0, 0, 64, false)]
#[case::wide_block_offset_width(StoredAddress::new(96), OffsetWidth::Eight, 9, 0, 64, false)]
#[case::offset_exceeds_width(StoredAddress::new(96), OffsetWidth::Eight, 1, 256, 64, false)]
#[case::extent_overflow(StoredAddress::new(96), OffsetWidth::Eight, 8, u64::MAX - 31, 64, false)]
#[case::smaller_than_prefix(StoredAddress::new(96), OffsetWidth::Eight, 2, 0, 14, false)]
#[case::smaller_than_prefix_and_checksum(
    StoredAddress::new(96),
    OffsetWidth::Eight,
    2,
    0,
    18,
    true
)]
fn direct_context_rejects_invalid_geometry(
    #[case] owner: StoredAddress,
    #[case] offset_width: OffsetWidth,
    #[case] block_offset_width: usize,
    #[case] heap_offset: u64,
    #[case] decoded_size: u64,
    #[case] checksummed: bool,
) {
    assert_eq!(
        FractalHeapDirectBlockContext::new(
            owner,
            offset_width,
            block_offset_width,
            heap_offset,
            decoded_size,
            checksummed,
            FractalHeapChecksumPolicy::Required,
        )
        .unwrap_err(),
        FormatError::InvalidFractalHeapGeometry
    );
}

#[rstest]
#[case::two_unfiltered(OffsetWidth::Two, false)]
#[case::four_filtered(OffsetWidth::Four, true)]
#[case::eight_unfiltered(OffsetWidth::Eight, false)]
fn indirect_decode_frame_borrows_block_and_exposes_children_lazily(
    #[case] offsets: OffsetWidth,
    #[case] filtered: bool,
) {
    let heap = build_heap(offsets, 2, false, filtered);
    let block = indirect_root(&heap);
    let frame = build_indirect_frame(&heap, 2, 0, filtered, &[(0, 0, 512), (1, 2, 640)]);

    let view = FractalHeapIndirectBlockView::decode_frame(&frame, block).unwrap();
    assert!(ptr::eq(view.bytes(), frame.as_slice()));
    let children = view.children().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(children.len(), 2);
    let FractalHeapBlock::Direct(first) = children[0] else {
        panic!("expected direct child");
    };
    assert_eq!(first.address(), StoredAddress::new(512));
    assert_eq!(first.heap_offset(), 0);
}

#[test]
fn indirect_decode_frame_rejects_truncated_and_oversized_frames() {
    let heap = build_heap(OffsetWidth::Eight, 2, false, false);
    let block = indirect_root(&heap);
    let frame = build_indirect_frame(&heap, 2, 0, false, &[(0, 0, 512)]);
    let expected = frame.len();

    assert_eq!(
        FractalHeapIndirectBlockView::decode_frame(&frame[..expected - 1], block).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available: expected - 1,
        }
    );

    let mut oversized = frame;
    oversized.push(0);
    assert_eq!(
        FractalHeapIndirectBlockView::decode_frame(&oversized, block).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected,
            frame_len: expected + 1,
        }
    );
}

#[rstest]
#[case::signature(0, 0x00, FormatError::InvalidFractalHeapSignature)]
#[case::version(4, 1, FormatError::InvalidFractalHeapVersion(1))]
#[case::owner(5, 97, FormatError::InvalidFractalHeapBlockOwner { expected: 96, actual: 97 })]
#[case::offset(13, 1, FormatError::InvalidFractalHeapBlockOffset { expected: 0, actual: 1 })]
fn indirect_decode_frame_rejects_invalid_prefix_fields(
    #[case] position: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
) {
    let heap = build_heap(OffsetWidth::Eight, 2, false, false);
    let block = indirect_root(&heap);
    let mut frame = build_indirect_frame(&heap, 2, 0, false, &[]);
    frame[position] = value;

    assert_eq!(
        FractalHeapIndirectBlockView::decode_frame(&frame, block).unwrap_err(),
        expected
    );
}

#[test]
fn indirect_decode_frame_verifies_trailing_checksum_under_checksum_feature() {
    let heap = build_heap(OffsetWidth::Eight, 1, false, false);
    let block = indirect_root(&heap);
    let mut frame = build_indirect_frame(&heap, 1, 0, false, &[(0, 0, 512)]);
    let checksum_at = frame.len() - CHECKSUM_LEN;
    let stored = u32::from_le_bytes(frame[checksum_at..].try_into().unwrap());
    frame[checksum_at] ^= 1;

    let result = FractalHeapIndirectBlockView::decode_frame(&frame, block);
    #[cfg(feature = "checksum")]
    assert_eq!(
        result.unwrap_err(),
        FormatError::ChecksumMismatch {
            expected: stored ^ 1,
            computed: __private::jenkins_lookup3(&frame[..checksum_at]),
        }
    );
    #[cfg(not(feature = "checksum"))]
    {
        let view = result.unwrap();
        assert_eq!(view.bytes(), frame.as_slice());
        assert_eq!(stored, __private::jenkins_lookup3(&frame[..checksum_at]));
    }
}

#[test]
fn indirect_decode_frame_defers_child_validation_until_child_access() {
    let heap = build_heap(OffsetWidth::Eight, 1, false, true);
    let block = indirect_root(&heap);
    let mut frame = build_indirect_frame(&heap, 1, 0, true, &[(0, 0, 512), (0, 1, 640)]);
    let prefix_len = 5 + 8 + heap.layout().block_offset_size();
    frame[prefix_len..prefix_len + 8].fill(0xFF);
    let checksum_at = frame.len() - CHECKSUM_LEN;
    let checksum = __private::jenkins_lookup3(&frame[..checksum_at]);
    frame[checksum_at..].copy_from_slice(&checksum.to_le_bytes());

    let view = FractalHeapIndirectBlockView::decode_frame(&frame, block).unwrap();
    assert_eq!(
        view.child(0, 0).unwrap_err(),
        FormatError::InvalidFractalHeapGeometry
    );
    let Some(FractalHeapBlock::Direct(second)) = view.child(0, 1).unwrap() else {
        panic!("expected valid sibling direct child");
    };
    assert_eq!(second.address(), StoredAddress::new(640));
}

#[test]
fn prefix_and_object_parsing_remain_distinct_from_checked_direct_block_decoding() {
    let heap = build_heap(OffsetWidth::Eight, 0, true, false);
    let block = direct_root(&heap);
    let context = block.context(FractalHeapChecksumPolicy::Required);
    let mut frame = build_direct_frame(context, 0x5A);
    let checksum_at = context.prefix_len();
    let stored = u32::from_le_bytes(
        frame[checksum_at..checksum_at + CHECKSUM_LEN]
            .try_into()
            .unwrap(),
    );
    *frame.last_mut().unwrap() ^= 1;
    let computed = expected_zeroed_checksum(&frame, checksum_at);

    let reference = block.at(PhysicalAddress::new(512)).unwrap();
    let region = FileRegion::new(
        FileRange::new(PhysicalAddress::new(512), frame.len() as u64).unwrap(),
        &frame,
    )
    .unwrap();

    reference
        .parse_prefix(region.subregion(reference.prefix_range().unwrap()).unwrap())
        .unwrap();
    let data_at = context.data_offset() as u64;
    let object = reference
        .parse_object(
            region
                .subregion(reference.object_prefix_range().unwrap())
                .unwrap(),
            data_at,
            3,
        )
        .unwrap();
    assert_eq!(object.stored_checksum(), Some(stored));
    assert_eq!(
        object
            .parse(region.subregion(object.range()).unwrap())
            .unwrap(),
        &[0x5A; 3]
    );
    assert_eq!(
        reference.parse_checked(region).unwrap_err(),
        FormatError::ChecksumMismatch {
            expected: stored,
            computed,
        }
    );
    assert_eq!(
        FractalHeapDirectBlockView::decode_frame(&frame, context).unwrap_err(),
        FormatError::ChecksumMismatch {
            expected: stored,
            computed,
        }
    );
}

fn build_heap(
    offsets: OffsetWidth,
    rows: u16,
    checksummed: bool,
    filtered: bool,
) -> FractalHeapBlockLayout {
    let encoded = fractal_heap::Header::new(256).build(Widths::EIGHT);
    let mut header = FractalHeapHeader::decode_frame(
        &encoded,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    header.current_rows_in_root_indirect_block = rows;
    header.flags = if checksummed {
        FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED
    } else {
        0
    };
    if filtered {
        header.filtering = FractalHeapFiltering::Filtered {
            root_direct_block_size: 47,
            root_filter_mask: 1,
            pipeline: FilterPipeline::new(
                FILTER_PIPELINE_VERSION_TWO,
                vec![FilterDescription {
                    filter_id: FILTER_DEFLATE,
                    name: None,
                    flags: 1,
                    client_data: vec![6],
                }],
            )
            .unwrap(),
        };
    }
    FractalHeapBlockLayout::new(&header, offsets, LengthWidth::Eight, StoredAddress::new(96))
        .unwrap()
}

fn direct_root(heap: &FractalHeapBlockLayout) -> FractalHeapDirectBlock<'_> {
    let Some(FractalHeapBlock::Direct(block)) = heap.root().unwrap() else {
        panic!("expected direct root");
    };
    block
}

fn indirect_root(heap: &FractalHeapBlockLayout) -> FractalHeapIndirectBlock<'_> {
    let Some(FractalHeapBlock::Indirect(block)) = heap.root().unwrap() else {
        panic!("expected indirect root");
    };
    block
}

fn push_le(bytes: &mut Vec<u8>, value: u64, width: usize) {
    bytes.extend_from_slice(&value.to_le_bytes()[..width]);
}

fn build_direct_frame(context: FractalHeapDirectBlockContext, fill: u8) -> Vec<u8> {
    let mut bytes = DIRECT_SIGNATURE.to_vec();
    bytes.push(0);
    push_le(
        &mut bytes,
        context.owner().get(),
        usize::from(context.offset_width().get()),
    );
    push_le(
        &mut bytes,
        context.heap_offset(),
        context.block_offset_width(),
    );
    let checksum_at = bytes.len();
    bytes.resize(usize::try_from(context.decoded_size()).unwrap(), 0);
    let data_at = context.data_offset();
    bytes[data_at..].fill(fill);
    if context.checksummed() {
        let computed = __private::jenkins_lookup3(&bytes);
        bytes[checksum_at..checksum_at + CHECKSUM_LEN].copy_from_slice(&computed.to_le_bytes());
    }
    bytes
}

fn build_indirect_frame(
    heap: &FractalHeapBlockLayout,
    rows: u16,
    heap_offset: u64,
    filtered: bool,
    entries: &[(usize, usize, u64)],
) -> Vec<u8> {
    let layout = heap.layout();
    let width = layout.offset_width();
    let mut bytes = INDIRECT_SIGNATURE.to_vec();
    bytes.push(0);
    push_le(&mut bytes, 96, usize::from(width.get()));
    push_le(&mut bytes, heap_offset, layout.block_offset_size());
    let undefined = StoredAddress::undefined(width).get();
    for row in 0..usize::from(rows) {
        for column in 0..layout.table_width() {
            let address = entries
                .iter()
                .find(|&&(r, c, _)| r == row && c == column)
                .map_or(undefined, |&(_, _, addr)| addr);
            push_le(&mut bytes, address, usize::from(width.get()));
            if row < layout.direct_rows() && filtered {
                push_le(
                    &mut bytes,
                    if address == undefined { 0 } else { 47 },
                    usize::from(layout.length_width().get()),
                );
                bytes.extend_from_slice(&1u32.to_le_bytes());
            }
        }
    }
    let checksum = __private::jenkins_lookup3(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    bytes
}

fn expected_zeroed_checksum(frame: &[u8], checksum_at: usize) -> u32 {
    let mut zeroed = frame.to_vec();
    zeroed[checksum_at..checksum_at + CHECKSUM_LEN].fill(0);
    __private::jenkins_lookup3(&zeroed)
}

const CHECKSUM_LEN: usize = 4;
const FILTER_DEFLATE: u16 = 1;
const DIRECT_SIGNATURE: [u8; 4] = *b"FHDB";
const INDIRECT_SIGNATURE: [u8; 4] = *b"FHIB";

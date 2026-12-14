use hdf5_pure_core::__private::{FileRange, FileRegion, RelativeAddressExt};
use hdf5_pure_core::{FormatError, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    DecodeFrame, Encode, FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED, FormatWidths, FractalHeapBlock,
    FractalHeapBlockLayout, FractalHeapChecksumPolicy, FractalHeapDirectBlockView,
    FractalHeapGeometry, FractalHeapHeader, FractalHeapIndirectBlockView, LengthWidth,
    ManagedHeapBlockEncoding, ManagedHeapPlan, OffsetWidth, UnexpectedEof,
};
use rstest::rstest;
use test_util::checksum as independent_checksum;
use test_util::fractal_heap;
use test_util::widths::Widths;

#[rstest]
#[case::empty(vec![], 512, 65_536, 32)]
#[case::direct(vec![491], 512, 65_536, 32)]
#[case::indirect(vec![491; 12], 512, 65_536, 32)]
#[case::skipped_slots(vec![2000; 3], 512, 65_536, 33)]
#[case::nested_indirect(vec![100; 100], 64, 128, 16)]
fn independently_placed_blocks_preserve_objects_and_checksums(
    #[case] sizes: Vec<u64>,
    #[case] start: u64,
    #[case] maximum: u64,
    #[case] bits: u16,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let plan = ManagedHeapPlan::new(
        &sizes,
        width,
        FractalHeapGeometry::new(4, start, maximum, bits).unwrap(),
    )
    .unwrap();
    let objects: Vec<Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(index, &size)| vec![u8::try_from(index).unwrap(); usize::try_from(size).unwrap()])
        .collect();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    let base = if width == OffsetWidth::Eight {
        1u64 << 40
    } else {
        1024
    };
    let mut cursor = base;
    let mut addresses: Vec<_> = plan
        .block_lengths()
        .rev()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length + 37;
            address
        })
        .collect();
    addresses.reverse();
    let placement = plan.place(&addresses).unwrap();
    let geometry: Vec<_> = placement.blocks().collect();
    assert_eq!(
        geometry.iter().map(|entry| entry.1).sum::<u64>(),
        plan.region_size()
    );
    let owner = RelativeAddress::new(128);
    let mut header = FractalHeapHeader::decode_frame(
        &fractal_heap::Header::new(0).build(Widths::EIGHT),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    header.flags = FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED;
    header.table_width = 4;
    header.starting_block_size = start;
    header.max_direct_block_size = maximum;
    header.max_heap_size = bits;
    header.root_block_address = placement.root_address();
    header.current_rows_in_root_indirect_block = plan.root_rows();
    let layout = FractalHeapBlockLayout::new(&header, width, LengthWidth::Eight, owner).unwrap();
    let encoded: Vec<_> = placement
        .serialize_blocks(&borrowed, owner)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(encoded.len(), geometry.len());
    for ((address, data), expected) in encoded.iter().zip(&geometry) {
        assert_eq!((*address, data.len() as u64), *expected);
    }
    let mut pending = vec![layout.root().unwrap().unwrap()];
    let mut visited = Vec::new();
    let mut found = Vec::new();
    while let Some(block) = pending.pop() {
        let address = match block {
            FractalHeapBlock::Direct(block) => block.address(),
            FractalHeapBlock::Indirect(block) => block.address(),
        };
        let data = &encoded.iter().find(|entry| entry.0 == address).unwrap().1;
        let image = FileRegion::new(
            FileRange::new(PhysicalAddress::new(address.get()), data.len() as u64).unwrap(),
            data,
        )
        .unwrap();
        visited.push(address);
        match block {
            FractalHeapBlock::Direct(block) => {
                let reference = block.at(PhysicalAddress::new(address.get())).unwrap();
                reference.parse(image).unwrap();
                for (index, object) in objects.iter().enumerate() {
                    let offset = plan.heap_offset(index);
                    if offset < block.heap_offset()
                        || offset >= block.heap_offset() + block.decoded_size()
                    {
                        continue;
                    }
                    let object_ref = reference
                        .parse_object(image, offset, object.len() as u64)
                        .unwrap();
                    assert_eq!(object_ref.parse(image).unwrap(), object);
                    found.push(index);
                }
            }
            FractalHeapBlock::Indirect(block) => {
                let reference = block.at(PhysicalAddress::new(address.get())).unwrap();
                let view = reference.parse(image).unwrap();
                pending.extend(view.children().map(Result::unwrap));
            }
        }
    }
    visited.sort_unstable_by_key(|address| address.get());
    addresses.sort_unstable_by_key(|address| address.get());
    assert_eq!(visited, addresses);
    found.sort_unstable();
    assert_eq!(found, (0..sizes.len()).collect::<Vec<_>>());
}

#[rstest]
#[case::direct(vec![1])]
#[case::indirect(vec![491; 12])]
fn contiguous_placement_matches_region_serialization(#[case] sizes: Vec<u64>) {
    let plan = ManagedHeapPlan::group_links(&sizes, OffsetWidth::Eight).unwrap();
    let owner = RelativeAddress::new(128);
    let base = RelativeAddress::new(512);
    let mut cursor = base.get();
    let addresses: Vec<_> = plan
        .block_lengths()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length;
            address
        })
        .collect();
    let placement = plan.place(&addresses).unwrap();
    assert_eq!(placement.root_address(), plan.root_address(base).unwrap());
    let objects: Vec<Vec<u8>> = sizes
        .iter()
        .map(|&size| vec![7; usize::try_from(size).unwrap()])
        .collect();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    let emitted: Vec<u8> = placement
        .serialize_blocks(&borrowed, owner)
        .unwrap()
        .flat_map(|block| block.unwrap().1)
        .collect();
    assert_eq!(emitted, plan.serialize(&borrowed, base, owner).unwrap());
}

#[rstest]
#[case::missing(vec![], FormatError::FractalHeapBlockCount { expected: 1, actual: 0 })]
#[case::extra(vec![0, 1024], FormatError::FractalHeapBlockCount { expected: 1, actual: 2 })]
#[case::undefined(vec![65_535], FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::address_width(vec![65_536], FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::extent_width(vec![65_024], FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
fn placement_rejects_unrepresentable_blocks(
    #[case] addresses: Vec<u64>,
    #[case] expected: FormatError,
) {
    let plan = ManagedHeapPlan::group_links(&[1], OffsetWidth::Two).unwrap();
    let addresses: Vec<_> = addresses.into_iter().map(RelativeAddress::new).collect();
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::duplicate([0, 0, 1024], 0, 1)]
#[case::partial_overlap([0, 30, 1024], 0, 1)]
#[case::reverse_overlap([1024, 0, 1000], 2, 0)]
fn placement_rejects_overlapping_complete_blocks(
    #[case] addresses: [u64; 3],
    #[case] first: usize,
    #[case] second: usize,
) {
    let plan = ManagedHeapPlan::group_links(&[491, 1], OffsetWidth::Eight).unwrap();
    let addresses = addresses.map(RelativeAddress::new);
    assert_eq!(
        plan.place(&addresses).err().unwrap(),
        FormatError::FractalHeapBlockOverlap { first, second }
    );
}

#[test]
fn placement_rejects_overflowing_block_ends() {
    let plan = ManagedHeapPlan::group_links(&[1], OffsetWidth::Eight).unwrap();
    assert_eq!(
        plan.place(&[RelativeAddress::new(u64::MAX - 1)])
            .err()
            .unwrap(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 1,
            length: 512
        }
    );
}

#[rstest]
#[case::count(vec![], 128, FormatError::Internal("managed heap emission received another object count".into()))]
#[case::size(vec![vec![1, 2]], 128, FormatError::DataSizeMismatch { expected: 1, actual: 2 })]
#[case::owner_width(vec![vec![1]], 65_536, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::undefined_owner(vec![vec![1]], 65_535, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
fn block_serialization_rejects_invalid_inputs_before_emission(
    #[case] objects: Vec<Vec<u8>>,
    #[case] owner: u64,
    #[case] expected: FormatError,
) {
    let plan = ManagedHeapPlan::group_links(&[1], OffsetWidth::Two).unwrap();
    let placement = plan.place(&[RelativeAddress::new(0)]).unwrap();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    assert_eq!(
        placement
            .serialize_blocks(&borrowed, RelativeAddress::new(owner))
            .err()
            .unwrap(),
        expected
    );
}

#[test]
fn placement_accepts_an_exclusive_end_at_the_undefined_address() {
    let plan = ManagedHeapPlan::group_links(&[1], OffsetWidth::Two).unwrap();
    let placement = plan.place(&[RelativeAddress::new(65_023)]).unwrap();
    assert_eq!(
        placement.blocks().collect::<Vec<_>>(),
        [(RelativeAddress::new(65_023), 512)]
    );
    let data = placement
        .serialize_blocks(&[&[37]], RelativeAddress::new(128))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(data.0, RelativeAddress::new(65_023));
    assert_eq!(data.1.len(), 512);
}

#[rstest]
#[case::empty(vec![], 512, 65_536, 32)]
#[case::direct(vec![491], 512, 65_536, 32)]
#[case::indirect(vec![491; 12], 512, 65_536, 32)]
#[case::skipped_slots(vec![2000; 3], 512, 65_536, 33)]
#[case::nested_indirect(vec![100; 100], 64, 128, 16)]
fn bounded_block_encodings_match_decoders_checksums_and_buffer_bounds(
    #[case] sizes: Vec<u64>,
    #[case] start: u64,
    #[case] maximum: u64,
    #[case] bits: u16,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let plan = ManagedHeapPlan::new(
        &sizes,
        width,
        FractalHeapGeometry::new(4, start, maximum, bits).unwrap(),
    )
    .unwrap();
    let objects: Vec<Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(index, &size)| vec![u8::try_from(index).unwrap(); usize::try_from(size).unwrap()])
        .collect();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    let base = if width == OffsetWidth::Eight {
        1u64 << 40
    } else {
        1024
    };
    let mut cursor = base;
    let mut addresses: Vec<_> = plan
        .block_lengths()
        .rev()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length + 37;
            address
        })
        .collect();
    addresses.reverse();
    let placement = plan.place(&addresses).unwrap();
    let owner = RelativeAddress::new(128);
    let block_offset_bytes = usize::from(bits).div_ceil(8);
    let direct_checksum_offset = 4 + 1 + usize::from(width.get()) + block_offset_bytes;
    let direct_header_len = direct_checksum_offset + 4;
    let mut encoded = Vec::new();
    let mut metadata = Vec::new();
    for ((expected_address, expected_len), (address, encoding)) in placement
        .blocks()
        .zip(placement.block_encodings(&borrowed, owner).unwrap())
    {
        assert_eq!(address, expected_address);
        let len = encoding.encoded_len();
        assert_eq!(len as u64, expected_len);
        assert_too_small_leaves_output_unchanged(&encoding, len);
        let mut oversized = vec![0xA5; len + 13];
        let written = match encoding {
            ManagedHeapBlockEncoding::Direct(direct) => {
                assert_eq!(direct.encoded_len(), len);
                assert_eq!(direct.owner(), owner);
                assert_too_small_leaves_output_unchanged(&direct, len);
                let written = direct.encode_into(&mut oversized).unwrap();
                let block_bytes = &oversized[..written];
                let stored = u32::from_le_bytes(
                    block_bytes[direct_checksum_offset..direct_header_len]
                        .try_into()
                        .unwrap(),
                );
                let mut zeroed = block_bytes.to_vec();
                zeroed[direct_checksum_offset..direct_header_len].fill(0);
                assert_eq!(stored, independent_checksum::lookup3(&zeroed));
                metadata.push((address, Some(direct.heap_offset()), None));
                written
            }
            ManagedHeapBlockEncoding::Indirect(indirect) => {
                assert_eq!(indirect.encoded_len(), len);
                assert_eq!(indirect.owner(), owner);
                assert!(indirect.rows() >= 1);
                assert_too_small_leaves_output_unchanged(&indirect, len);
                let written = indirect.encode_into(&mut oversized).unwrap();
                let block_bytes = &oversized[..written];
                let (body, stored) = block_bytes.split_at(written - 4);
                assert_eq!(stored, independent_checksum::lookup3(body).to_le_bytes());
                metadata.push((address, Some(indirect.heap_offset()), Some(indirect.rows())));
                written
            }
        };
        assert_eq!(written, len);
        assert_eq!(&oversized[len..], &[0xA5; 13]);
        let mut via_enum = vec![0x5A; len];
        assert_eq!(encoding.encode_into(&mut via_enum).unwrap(), len);
        assert_eq!(via_enum, oversized[..len]);
        encoded.push((address, via_enum));
    }

    let mut header = FractalHeapHeader::decode_frame(
        &fractal_heap::Header::new(0).build(Widths::EIGHT),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    header.flags = FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED;
    header.table_width = 4;
    header.starting_block_size = start;
    header.max_direct_block_size = maximum;
    header.max_heap_size = bits;
    header.root_block_address = placement.root_address();
    header.current_rows_in_root_indirect_block = plan.root_rows();
    let layout = FractalHeapBlockLayout::new(&header, width, LengthWidth::Eight, owner).unwrap();
    let mut pending = vec![layout.root().unwrap().unwrap()];
    let mut visited = Vec::new();
    let mut found = Vec::new();
    while let Some(block) = pending.pop() {
        let address = match block {
            FractalHeapBlock::Direct(block) => block.address(),
            FractalHeapBlock::Indirect(block) => block.address(),
        };
        let bytes = &encoded.iter().find(|entry| entry.0 == address).unwrap().1;
        let (_, expected_offset, expected_rows) = metadata
            .iter()
            .copied()
            .find(|entry| entry.0 == address)
            .unwrap();
        visited.push(address);
        match block {
            FractalHeapBlock::Direct(block) => {
                assert_eq!(expected_offset, Some(block.heap_offset()));
                assert_eq!(expected_rows, None);
                let view = FractalHeapDirectBlockView::decode_frame(
                    bytes,
                    block.context(FractalHeapChecksumPolicy::Required),
                )
                .unwrap();
                let mut used_end = 0usize;
                for (index, object) in objects.iter().enumerate() {
                    let offset = plan.heap_offset(index);
                    if offset < block.heap_offset()
                        || offset >= block.heap_offset() + block.decoded_size()
                    {
                        continue;
                    }
                    let local =
                        usize::try_from(offset - block.heap_offset()).unwrap() - direct_header_len;
                    assert_eq!(&view.data()[local..local + object.len()], object.as_slice());
                    used_end = used_end.max(local + object.len());
                    found.push(index);
                }
                assert!(view.data()[used_end..].iter().all(|&byte| byte == 0));
            }
            FractalHeapBlock::Indirect(block) => {
                assert_eq!(expected_offset, Some(block.heap_offset()));
                assert_eq!(expected_rows, Some(block.rows()));
                let view = FractalHeapIndirectBlockView::decode_frame(bytes, block).unwrap();
                pending.extend(view.children().map(Result::unwrap));
            }
        }
    }
    visited.sort_unstable_by_key(|address| address.get());
    addresses.sort_unstable_by_key(|address| address.get());
    assert_eq!(visited, addresses);
    found.sort_unstable();
    assert_eq!(found, (0..sizes.len()).collect::<Vec<_>>());
}

fn assert_too_small_leaves_output_unchanged(
    encoding: &impl Encode<Error = UnexpectedEof>,
    len: usize,
) {
    let mut empty = [];
    let err = encoding.encode_into(&mut empty).unwrap_err();
    assert_eq!(
        FormatError::from(err),
        FormatError::UnexpectedEof {
            expected: len,
            available: 0,
        }
    );
    let mut short = vec![0xA5; len - 1];
    let err = encoding.encode_into(&mut short).unwrap_err();
    assert_eq!(
        FormatError::from(err),
        FormatError::UnexpectedEof {
            expected: len,
            available: len - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xA5));
}

#[rstest]
#[case::empty(vec![], 512, 65_536, 32)]
#[case::direct(vec![491], 512, 65_536, 32)]
#[case::indirect(vec![491; 12], 512, 65_536, 32)]
#[case::nested_indirect(vec![100; 100], 64, 128, 16)]
fn serialize_wrappers_match_bounded_block_encodings(
    #[case] sizes: Vec<u64>,
    #[case] start: u64,
    #[case] maximum: u64,
    #[case] bits: u16,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let plan = ManagedHeapPlan::new(
        &sizes,
        width,
        FractalHeapGeometry::new(4, start, maximum, bits).unwrap(),
    )
    .unwrap();
    let objects: Vec<Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(index, &size)| vec![u8::try_from(index).unwrap(); usize::try_from(size).unwrap()])
        .collect();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    let owner = RelativeAddress::new(128);
    let base = RelativeAddress::new(512);
    let mut cursor = base.get();
    let mut expected_addresses = Vec::new();
    let mut contiguous_from_encoders = Vec::new();
    for ((address, block), expected_len) in plan
        .block_encodings(&borrowed, base, owner)
        .unwrap()
        .zip(plan.block_lengths())
    {
        assert_eq!(address, RelativeAddress::new(cursor));
        assert_eq!(block.encoded_len() as u64, expected_len);
        let mut buf = vec![0; block.encoded_len()];
        assert_eq!(block.encode_into(&mut buf).unwrap(), buf.len());
        contiguous_from_encoders.extend_from_slice(&buf);
        expected_addresses.push(address);
        cursor += expected_len;
    }
    assert_eq!(
        contiguous_from_encoders,
        plan.serialize(&borrowed, base, owner).unwrap()
    );

    let placement = plan.place(&expected_addresses).unwrap();
    let from_placement_encoders: Vec<_> = placement
        .block_encodings(&borrowed, owner)
        .unwrap()
        .map(|(address, block)| {
            let mut buf = vec![0; block.encoded_len()];
            assert_eq!(block.encode_into(&mut buf).unwrap(), buf.len());
            (address, buf)
        })
        .collect();
    let from_serialize_blocks: Vec<_> = placement
        .serialize_blocks(&borrowed, owner)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(from_placement_encoders, from_serialize_blocks);
}

#[rstest]
#[case::count(OffsetWidth::Two, vec![], 512, 128, FormatError::Internal("managed heap emission received another object count".into()))]
#[case::size(OffsetWidth::Two, vec![vec![1, 2]], 512, 128, FormatError::DataSizeMismatch { expected: 1, actual: 2 })]
#[case::owner_width(OffsetWidth::Two, vec![vec![1]], 512, 65_536, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::undefined_owner(OffsetWidth::Two, vec![vec![1]], 512, 65_535, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::region_width(OffsetWidth::Two, vec![vec![1]], 65_536, 128, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::undefined_region(OffsetWidth::Two, vec![vec![1]], 65_535, 128, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::region_extent(OffsetWidth::Two, vec![vec![1]], 65_024, 128, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::region_overflow(OffsetWidth::Eight, vec![vec![1]], u64::MAX - 10, 128, FormatError::OffsetOverflow { offset: u64::MAX - 10, length: 512 })]
fn plan_block_encodings_rejects_invalid_objects_and_addresses(
    #[case] width: OffsetWidth,
    #[case] objects: Vec<Vec<u8>>,
    #[case] base: u64,
    #[case] owner: u64,
    #[case] expected: FormatError,
) {
    let plan = ManagedHeapPlan::group_links(&[1], width).unwrap();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    assert_eq!(
        plan.block_encodings(
            &borrowed,
            RelativeAddress::new(base),
            RelativeAddress::new(owner)
        )
        .err()
        .unwrap(),
        expected
    );
}

#[rstest]
#[case::count(vec![], 128, FormatError::Internal("managed heap emission received another object count".into()))]
#[case::size(vec![vec![1, 2]], 128, FormatError::DataSizeMismatch { expected: 1, actual: 2 })]
#[case::owner_width(vec![vec![1]], 65_536, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::undefined_owner(vec![vec![1]], 65_535, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
fn placement_block_encodings_rejects_invalid_objects_and_owners(
    #[case] objects: Vec<Vec<u8>>,
    #[case] owner: u64,
    #[case] expected: FormatError,
) {
    let plan = ManagedHeapPlan::group_links(&[1], OffsetWidth::Two).unwrap();
    let placement = plan.place(&[RelativeAddress::new(0)]).unwrap();
    let borrowed: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    assert_eq!(
        placement
            .block_encodings(&borrowed, RelativeAddress::new(owner))
            .err()
            .unwrap(),
        expected
    );
}

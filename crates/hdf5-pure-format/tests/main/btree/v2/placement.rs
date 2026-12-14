use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::BTREE_V2_LINK_NAME;
use hdf5_pure_format::__private::BTREE_V2_NODE_SIZE;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::BTreeV2Node;
use hdf5_pure_format::__private::BTreeV2Plan;
use hdf5_pure_format::__private::BTreeV2WriteDialect;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;

#[rstest]
#[case::empty(0)]
#[case::leaf(2)]
#[case::internal(120)]
#[case::depth_two(5000)]
fn independently_placed_nodes_preserve_records_and_checksums(
    #[case] count: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let plan = BTreeV2Plan::new_with_undefined_empty_root(
        BTreeV2WriteDialect::Libhdf5Global,
        BTREE_V2_LINK_NAME,
        count,
        11,
        BTREE_V2_NODE_SIZE,
        width,
    )
    .unwrap();
    let records: Vec<u8> = (0..count)
        .flat_map(|index| {
            let mut record = [0; 11];
            record[..8].copy_from_slice(&(index as u64).to_le_bytes());
            record
        })
        .collect();
    let base = if width == OffsetWidth::Eight {
        1u64 << 40
    } else {
        1024
    };
    let addresses: Vec<_> = (0..plan.block_lengths().len())
        .rev()
        .map(|index| RelativeAddress::new(base + index as u64 * 549))
        .collect();
    let placement = plan.place(&addresses).unwrap();
    assert_eq!(
        placement.blocks().map(|block| block.0).collect::<Vec<_>>(),
        addresses
    );
    assert_eq!(
        placement.blocks().map(|block| block.1).sum::<u64>(),
        plan.nodes_size()
    );
    let encoded: Vec<_> = placement
        .serialize_nodes(&records)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let header = placement.serialize_header(LengthWidth::Eight).unwrap();
    let header = BTreeV2Header::decode_frame(
        &header,
        FormatWidths {
            offsets: width,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(header.total_records, count as u64);
    assert_eq!(
        header.root_node_address,
        addresses
            .last()
            .copied()
            .unwrap_or_else(|| RelativeAddress::undefined(width))
    );
    let layout = BTreeV2Layout::new(&header, width).unwrap();
    let mut pending: Vec<_> = layout.root().into_iter().collect();
    let mut found = Vec::new();
    let mut visited = Vec::new();
    while let Some(node) = pending.pop() {
        let (_, bytes) = encoded
            .iter()
            .find(|block| block.0 == node.address())
            .unwrap();
        assert_eq!(bytes.len(), 512);
        let view = node.parse(bytes).unwrap();
        visited.push(node.address());
        for index in 0..view.record_count() {
            found.push(view.record(index).unwrap().to_vec());
        }
        for index in 0..=view.record_count() {
            pending.extend(view.child(index).unwrap());
        }
    }
    visited.sort_unstable_by_key(|address| address.get());
    let mut expected = addresses;
    expected.sort_unstable_by_key(|address| address.get());
    assert_eq!(visited, expected);
    found.sort_unstable_by_key(|record| u64::from_le_bytes(record[..8].try_into().unwrap()));
    assert_eq!(found.concat(), records);
}

#[rstest]
#[case::empty(0)]
#[case::leaf(2)]
#[case::internal(120)]
#[case::depth_two(5000)]
fn contiguous_placement_preserves_serialization(#[case] count: usize) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, count, 11, 512, OffsetWidth::Eight).unwrap();
    let addresses: Vec<_> = (0..plan.block_lengths().len())
        .map(|index| RelativeAddress::new(1024 + index as u64 * 512))
        .collect();
    let placement = plan.place(&addresses).unwrap();
    let records = vec![37; count * 11];
    let legacy = plan
        .serialize(
            &records,
            RelativeAddress::new(1024),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
    assert_eq!(
        placement.serialize_header(LengthWidth::Eight).unwrap(),
        legacy.header
    );
    let nodes: Vec<_> = placement
        .serialize_nodes(&records)
        .unwrap()
        .flat_map(|block| block.unwrap().1)
        .collect();
    assert_eq!(nodes, legacy.nodes);
}

#[rstest]
#[case::missing(vec![], FormatError::BTreeV2NodeCount { expected: 1, actual: 0 })]
#[case::extra(vec![0, 1024], FormatError::BTreeV2NodeCount { expected: 1, actual: 2 })]
#[case::undefined(vec![65_535], FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::address_width(vec![65_536], FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::extent_width(vec![65_024], FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
fn placement_rejects_invalid_node_addresses(
    #[case] addresses: Vec<u64>,
    #[case] expected: FormatError,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 2, 11, 512, OffsetWidth::Two).unwrap();
    let addresses: Vec<_> = addresses.into_iter().map(RelativeAddress::new).collect();
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::duplicate([0, 0, 1024], 0, 1)]
#[case::partial_overlap([0, 30, 1024], 0, 1)]
#[case::reverse_overlap([1024, 0, 1000], 2, 0)]
fn placement_rejects_overlapping_nodes(
    #[case] addresses: [u64; 3],
    #[case] first: usize,
    #[case] second: usize,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 50, 11, 512, OffsetWidth::Eight).unwrap();
    let addresses = addresses.map(RelativeAddress::new);
    assert_eq!(
        plan.place(&addresses).err().unwrap(),
        FormatError::BTreeV2NodeOverlap { first, second }
    );
}

#[test]
fn placement_rejects_overflowing_node_ends() {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 2, 11, 512, OffsetWidth::Eight).unwrap();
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
#[case::missing(vec![])]
#[case::extra(vec![0; 23])]
fn node_serialization_rejects_another_record_length(#[case] records: Vec<u8>) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 2, 11, 512, OffsetWidth::Eight).unwrap();
    let placement = plan.place(&[RelativeAddress::new(0)]).unwrap();
    assert_eq!(
        placement.serialize_nodes(&records).err().unwrap(),
        FormatError::Internal("record buffer length differs from the planned records".into())
    );
}

#[test]
fn header_serialization_rejects_an_unrepresentable_total() {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 65_536, 11, 512, OffsetWidth::Eight).unwrap();
    let addresses: Vec<_> = (0..plan.block_lengths().len())
        .map(|index| RelativeAddress::new(index as u64 * 512))
        .collect();
    let placement = plan.place(&addresses).unwrap();
    assert_eq!(
        placement.serialize_header(LengthWidth::Two).unwrap_err(),
        FormatError::LengthTooLarge {
            length: 65_536,
            length_size: 2
        }
    );
}

#[test]
fn placement_accepts_the_maximum_exclusive_end() {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 2, 11, 512, OffsetWidth::Two).unwrap();
    let placement = plan.place(&[RelativeAddress::new(65_023)]).unwrap();
    assert_eq!(
        placement.blocks().collect::<Vec<_>>(),
        [(RelativeAddress::new(65_023), 512)]
    );
    assert_eq!(
        placement
            .serialize_nodes(&[0; 22])
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .1
            .len(),
        512
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
fn contiguous_serialization_rejects_another_address_width(#[case] width: OffsetWidth) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 2, 11, 512, OffsetWidth::Eight).unwrap();
    let error = plan
        .serialize(
            &[0; 22],
            RelativeAddress::new(1024),
            width,
            LengthWidth::Eight,
        )
        .err()
        .unwrap();
    assert_eq!(
        error,
        FormatError::Internal("B-tree serialization address width differs from the plan".into())
    );
}

#[rstest]
#[case::zero_record_width(0, 512)]
#[case::zero_node_width(11, 0)]
#[case::truncated_prefix(11, 5)]
#[case::truncated_checksum(11, 9)]
#[case::no_record_space(11, 10)]
#[case::record_does_not_fit(11, 20)]
fn planning_rejects_invalid_geometry(
    #[case] record_size: u16,
    #[case] node_size: u32,
    #[values(0, 1)] count: usize,
    #[values(false, true)] undefined_empty_root: bool,
) {
    let plan = if undefined_empty_root {
        BTreeV2Plan::new_with_undefined_empty_root(
            BTreeV2WriteDialect::Libhdf5Global,
            BTREE_V2_LINK_NAME,
            count,
            record_size,
            node_size,
            OffsetWidth::Eight,
        )
    } else {
        BTreeV2Plan::new(
            BTREE_V2_LINK_NAME,
            count,
            record_size,
            node_size,
            OffsetWidth::Eight,
        )
    };
    assert!(plan.is_none());
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn minimum_node_geometry_preserves_a_complete_record(#[case] offsets: OffsetWidth) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 1, 11, 21, offsets).unwrap();
    let records = [37; 11];
    let image = plan
        .serialize(
            &records,
            RelativeAddress::new(1024),
            offsets,
            LengthWidth::Eight,
        )
        .unwrap();
    assert_eq!(image.nodes.len(), 21);
    let header = BTreeV2Header::decode_frame(
        &image.header,
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(header.total_records, 1);
    let layout = BTreeV2Layout::new(&header, offsets).unwrap();
    let node = layout.root().unwrap().parse(&image.nodes).unwrap();
    assert_eq!(node.record_count(), 1);
    assert_eq!(node.record(0).unwrap(), &records);
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn contiguous_nodes_at_the_address_limit_preserve_order_and_checksums(
    #[case] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 50, 11, 512, offsets).unwrap();
    assert_eq!(plan.block_lengths().collect::<Vec<_>>(), [512; 3]);
    let base = RelativeAddress::undefined(offsets).get() - plan.nodes_size();
    let records: Vec<u8> = (0u8..50).flat_map(|index| [index; 11]).collect();
    let image = plan
        .serialize(&records, RelativeAddress::new(base), offsets, lengths)
        .unwrap();
    let header =
        BTreeV2Header::decode_frame(&image.header, FormatWidths { offsets, lengths }).unwrap();
    assert_eq!(
        header.root_node_address.get(),
        RelativeAddress::undefined(offsets).get() - 512
    );
    assert_eq!(header.depth, 1);
    assert_eq!(header.total_records, 50);
    assert_eq!(image.nodes.len(), 3 * 512);
    let layout = BTreeV2Layout::new(&header, offsets).unwrap();
    assert_eq!(
        ordered_records(layout.root().unwrap(), base, &image.nodes),
        records
    );
}

#[rstest]
#[case::maximum_two_byte_count(65_535)]
#[case::above_two_byte_count(65_536)]
fn contiguous_serialization_checks_the_total_before_encoding(
    #[case] count: usize,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, count, 11, 512, OffsetWidth::Eight).unwrap();
    let records = vec![53; count * 11];
    let result = plan.serialize(
        &records,
        RelativeAddress::new(0),
        OffsetWidth::Eight,
        lengths,
    );
    if lengths == LengthWidth::Two && count == 65_536 {
        assert_eq!(
            result.err().unwrap(),
            FormatError::LengthTooLarge {
                length: 65_536,
                length_size: 2
            }
        );
    } else {
        let image = result.unwrap();
        let header = BTreeV2Header::decode_frame(
            &image.header,
            FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths,
            },
        )
        .unwrap();
        assert_eq!(header.total_records, count as u64);
        assert_eq!(image.nodes.len() as u64, plan.nodes_size());
    }
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn placement_rejects_each_undefined_node_address(#[case] offsets: OffsetWidth) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 1, 11, 512, offsets).unwrap();
    let undefined = RelativeAddress::undefined(offsets);
    assert_eq!(
        plan.place(&[undefined]).err().unwrap(),
        FormatError::DefinedAddressIsUndefined {
            address: undefined.get(),
            offset_size: offsets.get(),
        }
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
fn contiguous_serialization_rejects_unrepresentable_node_addresses(
    #[case] offsets: OffsetWidth,
    #[values(false, true)] undefined: bool,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 1, 11, 512, offsets).unwrap();
    let address = RelativeAddress::undefined(offsets).get() + u64::from(!undefined);
    let error = plan
        .serialize(
            &[0; 11],
            RelativeAddress::new(address),
            offsets,
            LengthWidth::Eight,
        )
        .err()
        .unwrap();
    let expected = if undefined {
        FormatError::DefinedAddressIsUndefined {
            address,
            offset_size: offsets.get(),
        }
    } else {
        FormatError::AddressTooLarge {
            address,
            offset_size: offsets.get(),
        }
    };
    assert_eq!(error, expected);
}

fn ordered_records(node: BTreeV2Node<'_>, base: u64, bytes: &[u8]) -> Vec<u8> {
    let offset = usize::try_from(node.address().get() - base).unwrap();
    let view = node.parse(&bytes[offset..]).unwrap();
    let mut records = Vec::new();
    for index in 0..=view.record_count() {
        if let Some(child) = view.child(index).unwrap() {
            records.extend(ordered_records(child, base, bytes));
        }
        if index < view.record_count() {
            records.extend_from_slice(view.record(index).unwrap());
        }
    }
    records
}

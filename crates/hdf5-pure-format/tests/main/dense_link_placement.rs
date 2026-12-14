use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::DenseLinkBlockEncoding;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::CharacterSet;
use rstest::rstest;

#[rstest]
#[case::empty(0)]
#[case::leaf(2)]
#[case::internal(200)]
fn contiguous_child_placement_preserves_the_complete_image(
    #[case] count: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
    #[values(false, true)] indexed: bool,
) {
    let plan = plan(count, width, indexed);
    let base = RelativeAddress::new(1024);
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
    assert_eq!(placement.link_info(), &plan.link_info(base).unwrap());
    let mut bytes = Vec::new();
    let mut actual = Vec::new();
    for ((address, length), encoded) in placement
        .blocks()
        .zip(placement.serialize_blocks().unwrap())
    {
        let (stored, block) = encoded.unwrap();
        assert_eq!(address, stored);
        assert_eq!(length, block.len() as u64);
        actual.push(stored);
        bytes.extend(block);
    }
    assert_eq!(actual, addresses);
    assert_eq!(bytes, plan.serialize(base).unwrap().bytes);
}

#[rstest]
#[case::missing(vec![], FormatError::DenseLinkBlockCount { expected: 6, actual: 0 })]
#[case::extra(vec![0; 7], FormatError::DenseLinkBlockCount { expected: 6, actual: 7 })]
#[case::heap_header_overlap(vec![0, 1, 1024, 2048, 3072, 4096], FormatError::DenseLinkBlockOverlap { first: 0, second: 1 })]
#[case::heap_name_overlap(vec![0, 1024, 1025, 2048, 3072, 4096], FormatError::DenseLinkBlockOverlap { first: 1, second: 2 })]
#[case::name_header_node_overlap(vec![0, 1024, 2048, 2049, 3072, 4096], FormatError::DenseLinkBlockOverlap { first: 2, second: 3 })]
#[case::name_creation_overlap(vec![0, 1024, 2048, 3072, 3073, 4096], FormatError::DenseLinkBlockOverlap { first: 3, second: 4 })]
#[case::creation_header_node_overlap(vec![0, 1024, 2048, 3072, 4096, 4097], FormatError::DenseLinkBlockOverlap { first: 4, second: 5 })]
#[case::distant_overlap(vec![4096, 1024, 2048, 3072, 0, 4097], FormatError::DenseLinkBlockOverlap { first: 0, second: 5 })]
fn placement_rejects_incomplete_or_overlapping_component_ranges(
    #[case] addresses: Vec<u64>,
    #[case] expected: FormatError,
) {
    let plan = plan(2, OffsetWidth::Eight, true);
    let addresses: Vec<_> = addresses.into_iter().map(RelativeAddress::new).collect();
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::undefined(65_535, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::address_width(65_536, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::extent_width(65_024, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
fn placement_rejects_invalid_complete_component_extents(
    #[case] invalid: u64,
    #[case] expected: FormatError,
    #[values(1, 3, 5)] block: usize,
) {
    let plan = plan(2, OffsetWidth::Two, true);
    let mut addresses = [0, 1024, 2048, 3072, 4096, 5120].map(RelativeAddress::new);
    addresses[block] = RelativeAddress::new(invalid);
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[test]
fn placement_accepts_the_maximum_exclusive_end() {
    let plan = plan(2, OffsetWidth::Two, true);
    let addresses = [0, 1024, 2048, 3072, 4096, 65_023].map(RelativeAddress::new);
    let placement = plan.place(&addresses).unwrap();
    let blocks: Vec<_> = placement
        .serialize_blocks()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(blocks.len(), addresses.len());
    assert_eq!(blocks.last().unwrap().0, RelativeAddress::new(65_023));
    assert_eq!(blocks.last().unwrap().1.len(), 512);
}

#[test]
fn placement_rejects_an_overflowing_component_end() {
    let plan = plan(2, OffsetWidth::Eight, false);
    let addresses = [0, u64::MAX - 1, 2048, 3072].map(RelativeAddress::new);
    assert_eq!(
        plan.place(&addresses).err().unwrap(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 1,
            length: 512,
        }
    );
}

#[rstest]
#[case::empty(0)]
#[case::leaf(2)]
#[case::internal(200)]
fn dense_link_block_encodings_match_serialize_blocks_and_respect_bounds(
    #[case] count: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
    #[values(false, true)] indexed: bool,
) {
    let plan = plan(count, width, indexed);
    let mut cursor = 1024u64;
    let addresses: Vec<_> = plan
        .block_lengths()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length + 64;
            address
        })
        .collect();
    let placement = plan.place(&addresses).unwrap();
    let encodings = placement.block_encodings().unwrap();
    let serialized = placement.serialize_blocks().unwrap();
    assert_eq!(encodings.len(), placement.blocks().len());
    assert_eq!(serialized.len(), placement.blocks().len());

    let mut saw_heap_header = false;
    let mut saw_heap_block = false;
    let mut saw_btree_header = false;
    let mut saw_btree_node = false;
    let mut oversized = Vec::new();
    let mut short = Vec::new();

    for (((expected_address, expected_len), (address, block)), serialized_item) in
        placement.blocks().zip(encodings).zip(serialized)
    {
        let (serialized_address, expected_bytes) = serialized_item.unwrap();
        assert_eq!(address, expected_address);
        assert_eq!(address, serialized_address);
        assert_eq!(block.encoded_len() as u64, expected_len);
        assert_eq!(block.encoded_len(), expected_bytes.len());

        match block {
            DenseLinkBlockEncoding::HeapHeader(_) => saw_heap_header = true,
            DenseLinkBlockEncoding::HeapBlock(_) => saw_heap_block = true,
            DenseLinkBlockEncoding::BTreeHeader(_) => saw_btree_header = true,
            DenseLinkBlockEncoding::BTreeNode(_) => saw_btree_node = true,
        }

        let len = block.encoded_len();
        oversized.clear();
        oversized.resize(len + 13, 0xA5);
        let written = block.encode_into(&mut oversized).unwrap();
        assert_eq!(written, len);
        assert_eq!(&oversized[..len], expected_bytes.as_slice());
        assert_eq!(&oversized[len..], &[0xA5; 13]);

        short.clear();
        short.resize(len - 1, 0x5A);
        let error = block.encode_into(&mut short).unwrap_err();
        assert_eq!(
            FormatError::from(error),
            FormatError::UnexpectedEof {
                expected: len,
                available: len - 1,
            }
        );
        assert!(short.iter().all(|&byte| byte == 0x5A));
    }

    assert!(saw_heap_header);
    assert!(saw_heap_block);
    assert!(saw_btree_header);
    assert_eq!(saw_btree_node, count > 0);
}

fn plan(count: usize, width: OffsetWidth, indexed: bool) -> DenseLinkPlan {
    let info = LinkInfoMessage::compact(width, indexed.then_some(count as u64 + 7), indexed);
    let links = (0..count)
        .map(|index| {
            OwnedLink::new(
                format!("link_{index}").into_bytes(),
                CharacterSet::Ascii,
                OwnedLinkTarget::soft(b"/payload".to_vec()),
                indexed.then_some(index as u64),
            )
            .unwrap()
        })
        .collect();
    DenseLinkPlan::new(
        GroupLinkStorage::new(&info, links).unwrap(),
        LengthWidth::Eight,
    )
    .unwrap()
}

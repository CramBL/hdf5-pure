use alloc::borrow::Cow;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DenseAttrBlockEncoding;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::HugeObjectRecordContext;
use hdf5_pure_format::__private::HugeObjectTrackerRecord;
use hdf5_pure_format::__private::{
    AttributeMessage, DatatypeLocation, DenseAttrBlockKind, DenseAttrCreationOrder, DenseAttrFixup,
    DenseAttrPlan, FormatWidths, write,
};
use hdf5_pure_format::{CharacterSet, Datatype, StringPadding};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::fractal_heap;

#[rstest]
#[case::empty(vec![])]
#[case::managed(vec![8; 80])]
#[case::huge(vec![70_000])]
#[case::huge_index(vec![70_000; 40])]
#[case::mixed(vec![8, 70_000, 16, 80_000])]
fn contiguous_dense_attribute_placement_preserves_bytes(
    #[case] sizes: Vec<u32>,
    #[values(None, Some(false), Some(true))] creation: Option<bool>,
) {
    let attrs = dense_attrs(&sizes, creation);
    let lengths: Vec<_> = attrs.block_lengths().collect();
    assert_eq!(lengths.iter().sum::<u64>(), attrs.blob_len());
    let base = RelativeAddress::new(0x8000);
    let mut cursor = base.get();
    let addresses: Vec<_> = lengths
        .iter()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length;
            address
        })
        .collect();
    let info = attrs.attribute_info(&addresses).unwrap();
    let plan = finalize(attrs);
    assert_eq!(plan.block_lengths().collect::<Vec<_>>(), lengths);
    let placed = plan.place(&addresses).unwrap();
    assert_eq!(placed.attribute_info(), &info);
    let mut bytes = Vec::new();
    let mut emitted = Vec::new();
    for ((address, length), block) in placed.blocks().zip(placed.serialize_blocks().unwrap()) {
        let block = block.unwrap();
        let (stored, data) = (block.address, block.bytes);
        assert_eq!((stored, data.len() as u64), (address, length));
        emitted.push(stored);
        bytes.extend_from_slice(&data);
    }
    assert_eq!(emitted, addresses);
    let contiguous = plan.build(base).unwrap();
    assert_eq!(bytes, contiguous.blob);
    assert_eq!(
        info.to_bytes().unwrap(),
        contiguous.attribute_info.to_bytes().unwrap()
    );
}

#[rstest]
#[case::empty(vec![], 0)]
#[case::managed(vec![512; 80], 0)]
#[case::huge(vec![70_000, 80_000], 2)]
#[case::mixed(vec![8, 70_000, 16, 80_000], 2)]
fn dense_attribute_geometry_classifies_and_borrows_huge_payloads(
    #[case] sizes: Vec<u32>,
    #[case] huge_count: usize,
) {
    let attrs = dense_attrs(&sizes, Some(true));
    let kinds: Vec<_> = attrs.block_kinds().collect();
    assert_eq!(kinds.len(), attrs.block_lengths().len());
    let plan = finalize(attrs);
    assert_eq!(plan.block_kinds().collect::<Vec<_>>(), kinds);
    let mut cursor = 512u64;
    let mut addresses = vec![RelativeAddress::ZERO; plan.block_lengths().len()];
    for (index, length) in plan
        .block_lengths()
        .enumerate()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        cursor = cursor.div_ceil(512) * 512;
        addresses[index] = RelativeAddress::new(cursor);
        cursor += length + 512;
    }
    let placed = plan.place(&addresses).unwrap();
    assert_eq!(
        placed.attribute_info().fractal_heap_address(),
        Some(addresses[0])
    );
    let blocks = placed
        .serialize_blocks()
        .unwrap()
        .map(|block| {
            let block = block.unwrap();
            (block.address, block.bytes)
        })
        .collect::<Vec<_>>();
    assert_eq!(blocks.len(), addresses.len());
    for (kind, (_, bytes)) in kinds.iter().zip(&blocks) {
        match kind {
            DenseAttrBlockKind::HugeObject => assert!(matches!(bytes, Cow::Borrowed(_))),
            DenseAttrBlockKind::Metadata => {
                assert!(matches!(bytes, Cow::Owned(_)));
                assert!(
                    [
                        fractal_heap::SIGNATURE,
                        fractal_heap::INDIRECT_BLOCK_SIGNATURE,
                        fractal_heap::DIRECT_BLOCK_SIGNATURE,
                        btree_v2::SIGNATURE,
                        btree_v2::LEAF_SIGNATURE,
                        btree_v2::INTERNAL_SIGNATURE,
                    ]
                    .contains(&bytes.first_chunk::<4>().unwrap())
                );
            }
        }
    }
    assert_eq!(
        blocks
            .iter()
            .map(|(_, bytes)| usize::from(matches!(bytes, Cow::Borrowed(_))))
            .sum::<usize>(),
        huge_count
    );
    assert_eq!(
        blocks.iter().map(|block| block.0).collect::<Vec<_>>(),
        addresses
    );
    assert_eq!(
        blocks
            .iter()
            .map(|(_, bytes)| bytes.len() as u64)
            .collect::<Vec<_>>(),
        plan.block_lengths().collect::<Vec<_>>()
    );
    let huge = blocks
        .iter()
        .filter_map(|(_, bytes)| match bytes {
            Cow::Borrowed(bytes) => Some(bytes.len()),
            Cow::Owned(_) => None,
        })
        .collect::<Vec<_>>();
    let expected = sizes
        .iter()
        .enumerate()
        .filter(|(_, size)| **size >= 70_000)
        .map(|(index, size)| {
            write::AttributeBody::v3(&attribute(index, *size), WIDTHS)
                .unwrap()
                .encoded_size()
        })
        .collect::<Vec<_>>();
    assert_eq!(huge, expected);
}

#[rstest]
#[case::missing(vec![], FormatError::DenseAttributeBlockCount { expected: 10, actual: 0 })]
#[case::extra(vec![0; 11], FormatError::DenseAttributeBlockCount { expected: 10, actual: 11 })]
#[case::heap_header(vec![0, 1, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 150_000], FormatError::DenseAttributeBlockOverlap { first: 0, second: 1 })]
#[case::name_header(vec![0, 10_000, 10_001, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 150_000], FormatError::DenseAttributeBlockOverlap { first: 1, second: 2 })]
#[case::creation_header(vec![0, 10_000, 20_000, 30_000, 30_001, 50_000, 60_000, 70_000, 80_000, 150_000], FormatError::DenseAttributeBlockOverlap { first: 3, second: 4 })]
#[case::huge_header(vec![0, 10_000, 20_000, 30_000, 40_000, 50_000, 50_001, 70_000, 80_000, 150_000], FormatError::DenseAttributeBlockOverlap { first: 5, second: 6 })]
#[case::huge_payload(vec![0, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 70_001, 150_000], FormatError::DenseAttributeBlockOverlap { first: 7, second: 8 })]
#[case::distant_payload(vec![200_001, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 200_000], FormatError::DenseAttributeBlockOverlap { first: 9, second: 0 })]
fn dense_attribute_placement_rejects_incomplete_or_overlapping_ranges(
    #[case] addresses: Vec<u64>,
    #[case] expected: FormatError,
) {
    let pending = dense_attrs(&[8, 70_000, 80_000], Some(true));
    let addresses: Vec<_> = addresses.into_iter().map(RelativeAddress::new).collect();
    assert_eq!(pending.attribute_info(&addresses).unwrap_err(), expected);
    let plan = finalize(pending);
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::undefined(true)]
#[case::end(false)]
fn dense_attribute_placement_rejects_invalid_extents(
    #[case] undefined: bool,
    #[values(OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)] component: usize,
) {
    assert_invalid_extent(
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
        &[8, 70_000, 80_000],
        component,
        undefined,
    );
}

#[rstest]
#[case::undefined(true)]
#[case::end(false)]
fn dense_attribute_two_byte_placement_rejects_invalid_extents(
    #[case] undefined: bool,
    #[values(0, 1, 2, 3, 4, 5, 6, 7, 8)] component: usize,
) {
    assert_invalid_extent(
        FormatWidths {
            offsets: OffsetWidth::Two,
            lengths: LengthWidth::Two,
        },
        &[8, 33_000],
        component,
        undefined,
    );
}

fn assert_invalid_extent(widths: FormatWidths, sizes: &[u32], component: usize, undefined: bool) {
    let pending = dense_attrs_with_widths(widths, sizes, Some(true));
    let plan = finalize(pending.clone());
    let mut cursor = 0;
    let mut addresses = plan
        .block_lengths()
        .map(|length| {
            let start = RelativeAddress::new(cursor);
            cursor += length;
            start
        })
        .collect::<Vec<_>>();
    let length = plan.block_lengths().nth(component).unwrap();
    let maximum = RelativeAddress::undefined(widths.offsets).get();
    let address = if undefined { maximum } else { maximum - 1 };
    addresses[component] = RelativeAddress::new(address);
    let expected = if undefined {
        FormatError::DefinedAddressIsUndefined {
            address,
            offset_size: widths.offsets.get(),
        }
    } else if widths.offsets == OffsetWidth::Eight {
        FormatError::OffsetOverflow {
            offset: address,
            length,
        }
    } else {
        FormatError::AddressTooLarge {
            address: address + length,
            offset_size: widths.offsets.get(),
        }
    };
    assert_eq!(pending.attribute_info(&addresses).unwrap_err(), expected);
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
fn dense_attribute_placement_rejects_unrepresentable_starts(
    #[case] offsets: OffsetWidth,
    #[values(0, 1, 2, 3, 4, 5, 6, 7, 8)] component: usize,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Two,
    };
    let pending = dense_attrs_with_widths(widths, &[8, 33_000], Some(true));
    let plan = finalize(pending.clone());
    let mut cursor = 0;
    let mut addresses = plan
        .block_lengths()
        .map(|length| {
            let start = RelativeAddress::new(cursor);
            cursor += length;
            start
        })
        .collect::<Vec<_>>();
    let address = RelativeAddress::undefined(offsets).get() + 1;
    addresses[component] = RelativeAddress::new(address);
    let expected = FormatError::AddressTooLarge {
        address,
        offset_size: offsets.get(),
    };
    assert_eq!(pending.attribute_info(&addresses).unwrap_err(), expected);
    assert_eq!(plan.place(&addresses).err().unwrap(), expected);
}

#[rstest]
#[case::heap_header(0)]
#[case::managed(1)]
#[case::name_header(2)]
#[case::name_node(3)]
#[case::creation_header(4)]
#[case::creation_node(5)]
#[case::huge_header(6)]
#[case::huge_node(7)]
#[case::huge_payload(8)]
fn dense_attribute_placement_accepts_the_maximum_exclusive_end(
    #[case] component: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let (lengths, huge) = if offsets == OffsetWidth::Two {
        (LengthWidth::Two, 33_000)
    } else {
        (LengthWidth::Eight, 70_000)
    };
    let plan = finalize(dense_attrs_with_widths(
        FormatWidths { offsets, lengths },
        &[8, huge],
        Some(true),
    ));
    let mut cursor = 0;
    let mut addresses = plan
        .block_lengths()
        .map(|length| {
            let start = RelativeAddress::new(cursor);
            cursor += length;
            start
        })
        .collect::<Vec<_>>();
    let length = plan.block_lengths().nth(component).unwrap();
    let maximum = RelativeAddress::undefined(offsets).get();
    addresses[component] = RelativeAddress::new(maximum - length);
    let placed = plan.place(&addresses).unwrap();
    let blocks = placed
        .serialize_blocks()
        .unwrap()
        .map(|block| {
            let block = block.unwrap();
            (block.address, block.bytes)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        blocks[component].0.get() + blocks[component].1.len() as u64,
        maximum
    );
}

#[rstest]
#[case::managed(8)]
#[case::huge(70_000)]
fn finalized_payloads_use_the_planned_placement(#[case] size: u32) {
    let attrs = write::DenseAttrs::new(
        &[attribute(0, size)],
        DenseAttrCreationOrder::Untracked,
        [DenseAttrFixup::Payload { attribute: 0 }],
    )
    .unwrap();
    let addresses = attrs
        .block_lengths()
        .enumerate()
        .map(|(index, _)| RelativeAddress::new(index as u64 * 100_000))
        .collect::<Vec<_>>();
    let metadata = attrs.attribute_info(&addresses).unwrap();
    let payload = vec![b'z'; size as usize];
    let plan = attrs
        .finalize(
            |reference| panic!("unexpected reference {reference:?}"),
            |_| Ok(&payload),
        )
        .unwrap();
    let placement = plan.place(&addresses).unwrap();
    assert_eq!(placement.attribute_info(), &metadata);
    let expected = write::AttributeBody::v3(
        &AttributeMessage {
            raw_data: payload,
            ..attribute(0, size)
        },
        WIDTHS,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let blocks = placement
        .serialize_blocks()
        .unwrap()
        .map(|block| {
            let block = block.unwrap();
            (block.address, block.bytes)
        })
        .collect::<Vec<_>>();
    assert!(blocks.iter().any(|(_, bytes)| {
        bytes
            .windows(expected.len())
            .any(|window| window == expected)
    }));
}

#[test]
fn direct_huge_tracker_records_follow_addresses_in_an_independent_placement() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let plan = finalize(dense_attrs_with_widths(
        widths,
        &[32_723, 32_723],
        Some(true),
    ));
    assert_eq!(
        plan.block_kinds()
            .filter(|kind| *kind == DenseAttrBlockKind::HugeObject)
            .count(),
        2
    );
    let lengths = plan.block_lengths().collect::<Vec<_>>();
    let mut cursor = 0;
    let mut addresses = lengths
        .iter()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length;
            address
        })
        .collect::<Vec<_>>();
    let last = addresses.len() - 1;
    assert_eq!(lengths[last], lengths[last - 1]);
    addresses.swap(last - 1, last);
    let placed = plan.place(&addresses).unwrap();
    let blocks = placed
        .serialize_blocks()
        .unwrap()
        .map(|block| {
            let block = block.unwrap();
            (block.address, block.bytes)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        blocks
            .iter()
            .filter(|(_, bytes)| matches!(bytes, Cow::Borrowed(_)))
            .count(),
        2
    );
    assert!(
        blocks
            .iter()
            .any(|(_, bytes)| matches!(bytes, Cow::Owned(_)))
    );
    let heap = FractalHeapHeader::decode_frame(&blocks[0].1, widths).unwrap();
    assert_eq!(heap.huge_objects_count, 2);
    assert!(heap.huge_ids_direct_with_widths(widths));
    let header = blocks
        .iter()
        .find(|(address, _)| *address == heap.btree_huge_objects_address)
        .unwrap();
    let tracker = BTreeV2Header::decode_frame(&header.1, widths).unwrap();
    let decoder = HugeObjectRecordContext::new(&heap, widths)
        .unwrap()
        .resolve(&tracker)
        .unwrap();
    let layout = BTreeV2Layout::new(&tracker, widths.offsets).unwrap();
    let root = layout.root().unwrap();
    let data = blocks
        .iter()
        .find(|(address, _)| *address == root.address())
        .unwrap();
    let node = root.parse(&data.1).unwrap();
    let records = (0..node.record_count())
        .map(|index| {
            let HugeObjectTrackerRecord::Direct(record) =
                decoder.parse(node.record(index).unwrap()).unwrap()
            else {
                panic!("expected a direct huge-object record");
            };
            (record.address, record.length)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        records,
        [
            (addresses[last], lengths[last]),
            (addresses[last - 1], lengths[last - 1])
        ]
    );
}

#[rstest]
#[case::empty(vec![], WIDTHS)]
#[case::managed(vec![8; 80], WIDTHS)]
#[case::huge_indirect(vec![70_000], WIDTHS)]
#[case::mixed(vec![8, 70_000, 16, 80_000], WIDTHS)]
#[case::huge_direct(
    vec![8, 33_000],
    FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Two }
)]
fn dense_attribute_block_encodings_match_serialize_blocks_and_respect_bounds(
    #[case] sizes: Vec<u32>,
    #[case] widths: FormatWidths,
    #[values(None, Some(false), Some(true))] creation: Option<bool>,
) {
    let plan = finalize(dense_attrs_with_widths(widths, &sizes, creation));
    let kinds: Vec<_> = plan.block_kinds().collect();
    let mut cursor = 512u64;
    let addresses: Vec<_> = plan
        .block_lengths()
        .map(|length| {
            let address = RelativeAddress::new(cursor);
            cursor += length + 64;
            address
        })
        .collect();
    let placed = plan.place(&addresses).unwrap();
    let encodings = placed.block_encodings().unwrap();
    let serialized = placed.serialize_blocks().unwrap();
    assert_eq!(encodings.len(), placed.blocks().len());
    assert_eq!(serialized.len(), placed.blocks().len());

    let mut saw_heap_header = false;
    let mut saw_heap_block = false;
    let mut saw_btree_header = false;
    let mut saw_btree_node = false;
    let mut saw_huge_object = false;
    let mut oversized = Vec::new();
    let mut short = Vec::new();

    for ((((expected_address, expected_len), kind), (address, block)), serialized_item) in
        placed.blocks().zip(&kinds).zip(encodings).zip(serialized)
    {
        let serialized_block = serialized_item.unwrap();
        assert_eq!(address, expected_address);
        assert_eq!(address, serialized_block.address);
        assert_eq!(block.encoded_len() as u64, expected_len);
        assert_eq!(block.encoded_len(), serialized_block.bytes.len());

        match (kind, block) {
            (DenseAttrBlockKind::HugeObject, DenseAttrBlockEncoding::HugeObject(bytes)) => {
                saw_huge_object = true;
                assert_eq!(
                    block.borrowed_bytes().map(<[u8]>::as_ptr),
                    Some(bytes.as_ptr())
                );
                let Cow::Borrowed(serialized_bytes) = serialized_block.bytes else {
                    panic!("expected borrowed huge-object bytes from serialize_blocks");
                };
                assert_eq!(bytes.as_ptr(), serialized_bytes.as_ptr());
            }
            (DenseAttrBlockKind::Metadata, DenseAttrBlockEncoding::HeapHeader(_)) => {
                saw_heap_header = true;
                assert!(block.borrowed_bytes().is_none());
            }
            (DenseAttrBlockKind::Metadata, DenseAttrBlockEncoding::HeapBlock(_)) => {
                saw_heap_block = true;
                assert!(block.borrowed_bytes().is_none());
            }
            (DenseAttrBlockKind::Metadata, DenseAttrBlockEncoding::BTreeHeader(_)) => {
                saw_btree_header = true;
                assert!(block.borrowed_bytes().is_none());
            }
            (DenseAttrBlockKind::Metadata, DenseAttrBlockEncoding::BTreeNode(_)) => {
                saw_btree_node = true;
                assert!(block.borrowed_bytes().is_none());
            }
            (kind, _) => panic!("unexpected block encoding variant for {kind:?}"),
        }

        let len = block.encoded_len();
        oversized.clear();
        oversized.resize(len + 13, 0xA5);
        let written = block.encode_into(&mut oversized).unwrap();
        assert_eq!(written, len);
        assert_eq!(&oversized[..len], serialized_block.bytes.as_ref());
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
    assert!(saw_btree_node);
    assert_eq!(
        saw_huge_object,
        kinds.contains(&DenseAttrBlockKind::HugeObject)
    );
}

fn dense_attrs(sizes: &[u32], creation: Option<bool>) -> write::DenseAttrs {
    dense_attrs_with_widths(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        sizes,
        creation,
    )
}

fn dense_attrs_with_widths(
    widths: FormatWidths,
    sizes: &[u32],
    creation: Option<bool>,
) -> write::DenseAttrs {
    write::DenseAttrs::with_widths(
        widths,
        &sizes
            .iter()
            .enumerate()
            .map(|(index, size)| attribute(index, *size))
            .collect::<Vec<_>>(),
        match creation {
            Some(indexed) => DenseAttrCreationOrder::Tracked {
                indices: (0..sizes.len()).map(|index| index as u16 * 2 + 1).collect(),
                max: sizes.len() as u16 * 2 + 7,
                indexed,
            },
            None => DenseAttrCreationOrder::Untracked,
        },
        [],
    )
    .unwrap()
}

fn finalize(attrs: write::DenseAttrs) -> DenseAttrPlan {
    attrs
        .finalize(
            |reference| panic!("unexpected reference {reference:?}"),
            |attribute| panic!("unexpected payload {attribute}"),
        )
        .unwrap()
}

fn attribute(index: usize, size: u32) -> AttributeMessage {
    AttributeMessage {
        name: format!("attribute_{index}"),
        datatype: Datatype::String(hdf5_pure_core::StringType::new(
            core::num::NonZeroU32::new(size).unwrap(),
            StringPadding::NullPad,
            CharacterSet::Ascii,
        )),
        dataspace: Dataspace::scalar(),
        raw_data: vec![b'y'; size as usize],
        datatype_location: DatatypeLocation::Inline,
    }
}

const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

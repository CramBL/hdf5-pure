use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::cmp::Ordering;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    BTREE_V2_LINK_NAME, BTREE_V2_NODE_SIZE, BTreeV2Header, BTreeV2Layout, BTreeV2Plan,
    BTreeV2Record, DecodeFrame as _, DecodePrefix as _, FormatWidths, Narrow as _,
};
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame, FrameSpec};
use test_util::image::Image;
use test_util::widths::Widths;
use test_util_io::{
    CorruptOnceReadAt, CountingReadAt, FailRule, FailingReadAt, NonResidentBytes, ObservedReadAt,
    OriginReadAt, UnreachableReadAt,
};

use super::*;
use crate::address::{AddressMap, ImageBounds, ImageFormat};
use crate::view::{PhysicalBytes, PhysicalView, StoredBytes, StoredView};

fn stored_view<R: ReadAt<PhysicalAddress>>(reader: R, addresses: AddressMap) -> StoredView<R> {
    PhysicalView::with_format(reader, ImageFormat::new(FORMAT_WIDTHS, addresses)).stored()
}

fn zero_base_source<R: ReadAt<PhysicalAddress>>(reader: R) -> StoredView<R> {
    stored_view(reader, AddressMap::from_effective_base(BaseAddress::ZERO))
}

fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

#[rstest::rstest]
#[case::root(7, Some(7), 1)]
#[case::internal(3, Some(3), 2)]
#[case::left_leaf(0, Some(0), 4)]
#[case::right_leaf(14, Some(14), 4)]
#[case::absent(15, None, 4)]
fn indexed_search_reads_only_the_selected_path(
    #[case] wanted: u8,
    #[case] expected: Option<u8>,
    #[case] reads: usize,
) {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&tree.file).with_owned_metadata());
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    assert_eq!(
        search_btree_v2(&stored_view(&source, addresses), &layout, |record| Ok(
            record[0].cmp(&wanted)
        ))
        .unwrap()
        .map(|record| record[0]),
        expected
    );
    assert_eq!(source.read_count(), reads);
    assert_eq!(
        search_btree_v2(
            &PhysicalBytes::new(tree.file.as_slice(), addresses)
                .stored()
                .unwrap(),
            &layout,
            |record| Ok(record[0].cmp(&wanted))
        )
        .unwrap()
        .map(|record| record[0]),
        expected
    );
}

#[test]
fn indexed_search_of_an_empty_tree_returns_none_with_zero_reads() {
    let bytes = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, u64::MAX, 0).build(WIDTHS);
    let header = BTreeV2Header::decode_frame(&bytes, FORMAT_WIDTHS).unwrap();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&bytes).with_owned_metadata());
    assert_eq!(
        search_btree_v2(
            &stored_view(&source, AddressMap::from_effective_base(BaseAddress::ZERO)),
            &layout,
            |_| { panic!("an empty tree has no record to compare") }
        )
        .unwrap(),
        None
    );
    assert_eq!(source.read_count(), 0);
}

#[rstest::rstest]
#[case::first(0)]
#[case::between_records(1)]
#[case::middle(40)]
#[case::later(400)]
#[case::absent(5001)]
fn indexed_search_binary_searches_nodes_with_multiple_records(
    #[case] wanted: u64,
    #[values(1, 45, 46, 2500)] count: usize,
) {
    let plan = BTreeV2Plan::new(
        BTREE_V2_LINK_NAME,
        count,
        11,
        BTREE_V2_NODE_SIZE,
        OffsetWidth::Eight,
    )
    .unwrap();
    let image = plan
        .serialize(
            &numbered_records(count, 11),
            RelativeAddress::new(64),
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
    let mut bytes = image.header;
    bytes.resize(64, 0);
    bytes.extend_from_slice(&image.nodes);
    let header = BTreeV2Header::decode_prefix(&bytes, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let mut comparisons = 0;
    let result = search_btree_v2(
        &PhysicalBytes::new(
            bytes.as_slice(),
            AddressMap::from_effective_base(BaseAddress::ZERO),
        )
        .stored()
        .unwrap(),
        &layout,
        |record| {
            comparisons += 1;
            Ok((u64::from_le_bytes(record[..8].try_into().unwrap()) * 2).cmp(&wanted))
        },
    )
    .unwrap()
    .map(|record| u64::from_le_bytes(record[..8].try_into().unwrap()));
    let expected = (wanted.is_multiple_of(2) && wanted / 2 < count as u64).then_some(wanted / 2);
    assert_eq!(result, expected);
    assert!(comparisons <= 6 * (usize::from(header.depth) + 1));
}

#[rstest::rstest]
#[case::links(BTREE_V2_LINK_NAME, btree_v2::LINK_NAME_RECORD_SIZE)]
#[case::attributes(
    hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_NAME,
    hdf5_pure_format::__private::AttributeRecord::name_record_size(8)
)]
#[case::chunks(hdf5_pure_format::__private::BTREE_V2_CHUNK, u16::try_from(WIDTHS.offset + 2 * size_of::<u64>()).unwrap())]
fn full_collections_read_each_node_and_preserve_records(
    #[case] tree_type: u8,
    #[case] record_size: u16,
    #[values(1, 40_000)] count: usize,
    #[values(0, 512)] base: usize,
) {
    let data = numbered_records(count, record_size);
    let plan = BTreeV2Plan::new(
        tree_type,
        count,
        record_size,
        BTREE_V2_NODE_SIZE,
        OFFSET_WIDTH,
    )
    .unwrap();
    let image = plan
        .serialize(
            &data,
            RelativeAddress::new(HEADER_LENGTH.to_u64()),
            OFFSET_WIDTH,
            LengthWidth::Eight,
        )
        .unwrap();
    let node_count = image.nodes.len() / usize::try_from(BTREE_V2_NODE_SIZE).unwrap();
    assert_eq!(
        image.nodes.len() % usize::try_from(BTREE_V2_NODE_SIZE).unwrap(),
        0
    );
    let mut bytes = vec![0; base];
    bytes.extend_from_slice(&image.header);
    bytes.extend_from_slice(&image.nodes);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base.to_u64()));
    let source = CountingReadAt::new(NonResidentBytes::new(&bytes).with_owned_metadata());
    let stored = stored_view(&source, addresses);
    let resident = PhysicalBytes::new(&bytes, addresses).stored().unwrap();
    let header = BTreeV2Header::decode_prefix(resident.metadata_frame().bytes(), FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    assert_eq!(header.depth == 0, count == 1);
    let expected: Vec<_> = data
        .chunks_exact(usize::from(record_size))
        .map(|data| BTreeV2Record {
            data: data.to_vec(),
        })
        .collect();
    let widths = FormatWidths::from_sizes(OFFSET_SIZE, LENGTH_SIZE).unwrap();
    let collect_records = || collect_btree_v2_records(resident, &header, OFFSET_WIDTH).unwrap();
    let collect_storage =
        || collect_btree_v2_storage_extents(&resident, RelativeAddress::ZERO, widths).unwrap();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (records, extents) = if count > 1 {
        use test_util::allocation;

        let region = format!("btree_full_{tree_type}_{record_size}_{count}_{base}");
        let (records, record_work) =
            allocation::measure(&format!("{region}_records"), collect_records);
        let (extents, storage_work) =
            allocation::measure(&format!("{region}_storage"), collect_storage);
        let payload = data.len() as u64;
        assert!(record_work.live_bytes >= payload, "{record_work}");
        assert!(
            record_work.blocks <= (count + 4 * node_count + 64) as u64,
            "{record_work}"
        );
        assert!(storage_work.bytes < payload / 2, "{storage_work}");
        (records, extents)
    } else {
        (collect_records(), collect_storage())
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (records, extents) = (collect_records(), collect_storage());

    assert_eq!(records, expected);
    let header_bytes = HEADER_LENGTH.to_u64();
    let node_bytes = u64::from(BTREE_V2_NODE_SIZE);
    let mut expected_extents = vec![
        NonEmptyRange::new(
            RelativeAddress::ZERO,
            NonZeroU64::new(header_bytes).unwrap(),
        )
        .unwrap(),
    ];
    expected_extents.extend((0..node_count).map(|index| {
        let start = header_bytes + index.to_u64() * node_bytes;
        NonEmptyRange::new(
            RelativeAddress::new(start),
            NonZeroU64::new(node_bytes).unwrap(),
        )
        .unwrap()
    }));
    assert_eq!(extents, expected_extents);
    assert_eq!(
        collect_btree_v2_records_from_source(&BTreeV2Source::new(&stored), &header, OFFSET_WIDTH)
            .unwrap(),
        expected
    );
    assert_eq!(source.read_count(), node_count);
    assert_eq!(source.bytes_read(), image.nodes.len());
    source.reset();
    assert_eq!(
        collect_btree_v2_storage_extents(&stored, RelativeAddress::ZERO, widths).unwrap(),
        expected_extents
    );
    assert_eq!(source.read_count(), node_count + 1);
    assert_eq!(source.bytes_read(), image.header.len() + image.nodes.len());
}

#[rstest::rstest]
#[case::one_level(1)]
#[case::sixty_four_levels(64)]
#[case::maximum_declared_depth(u16::MAX)]
fn full_walks_traverse_deep_zero_record_branches(#[case] depth: u16) {
    let tree = btree_v2::Chain::new(depth.try_into().unwrap());
    let header = BTreeV2Header::decode_prefix(&tree.bytes, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    assert_eq!(header.depth, depth);
    let expected = vec![BTreeV2Record {
        data: vec![42; usize::from(btree_v2::LINK_NAME_RECORD_SIZE)],
    }];
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(&tree.bytes), &header, OFFSET_WIDTH).unwrap(),
        expected
    );
    let source = CountingReadAt::new(NonResidentBytes::new(&tree.bytes).with_owned_metadata());
    let stored = zero_base_source(&source);
    assert_eq!(
        collect_btree_v2_records_from_source(&BTreeV2Source::new(&stored), &header, OFFSET_WIDTH)
            .unwrap(),
        expected
    );
    assert_eq!(source.read_count(), tree.nodes);
    source.reset();
    let extents =
        collect_btree_v2_storage_extents(&stored, RelativeAddress::ZERO, FORMAT_WIDTHS).unwrap();
    assert_eq!(source.read_count(), tree.nodes + 1);
    let mut expected_extents = vec![
        NonEmptyRange::new(
            RelativeAddress::ZERO,
            NonZeroU64::new(HEADER_LENGTH.to_u64()).unwrap(),
        )
        .unwrap(),
    ];
    expected_extents.extend((1..=tree.nodes).map(|index| {
        NonEmptyRange::new(
            RelativeAddress::new((index * 64).to_u64()),
            NonZeroU64::new(64).unwrap(),
        )
        .unwrap()
    }));
    assert_eq!(extents, expected_extents);
}

#[derive(Clone, Copy)]
enum WalkMode {
    Records,
    Storage,
}

#[rstest::rstest]
#[case::before_root(0, 0)]
#[case::before_first_edge(1, 1)]
#[case::before_second_edge(2, 1)]
#[case::before_first_child(3, 1)]
#[case::before_second_child(4, 2)]
#[case::complete_tree(5, 3)]
fn full_walks_charge_work_before_acquiring_nodes(
    #[case] limit: u64,
    #[case] expected_reads: usize,
    #[values(WalkMode::Records, WalkMode::Storage)] mode: WalkMode,
) {
    let tree = btree_v2::Chain::new(1.try_into().unwrap());
    let header = BTreeV2Header::decode_prefix(&tree.bytes, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::for_collection(&header, OFFSET_WIDTH).unwrap();
    let reads = Cell::new(0);
    let live = Cell::new(0);
    let peak = Cell::new(0);
    let mut acquire = |node: hdf5_pure_format::__private::BTreeV2Node<'_>| {
        reads.set(reads.get() + 1);
        live.set(live.get() + 1);
        peak.set(peak.get().max(live.get()));
        let start = node.address().get().to_usize().unwrap();
        Ok(TrackedNode {
            bytes: &tree.bytes[start..start + 64],
            live: &live,
        })
    };
    let result = match mode {
        WalkMode::Records => {
            let mut cursor =
                BTreeV2Cursor::with_work_limit(layout, BTreeV2ReadPolicy::ClampedNodeSize, limit);
            let mut records = Vec::new();
            let mut step_result = Ok(());
            loop {
                match cursor.peek_record_with(&mut acquire) {
                    Ok(Some(record)) => {
                        records.push(BTreeV2Record {
                            data: record.to_vec(),
                        });
                        cursor.advance();
                    }
                    Ok(None) => break,
                    Err(error) => {
                        step_result = Err(error);
                        break;
                    }
                }
            }
            step_result.map(|()| records)
        }
        WalkMode::Storage => BTreeV2Cursor::for_storage_walk_with_limit(layout, limit)
            .walk_storage(acquire)
            .map(|()| Vec::new()),
    };
    assert_eq!(reads.get(), expected_reads);
    assert_eq!(live.get(), 0);
    assert_eq!(peak.get(), usize::from(expected_reads > 0));
    if limit < 5 {
        assert_eq!(
            result.unwrap_err(),
            FormatError::ResourceLimit {
                limit,
                required: limit + 1
            }
        );
    } else {
        assert_eq!(
            result.unwrap(),
            match mode {
                WalkMode::Records => vec![BTreeV2Record {
                    data: vec![42; usize::from(btree_v2::LINK_NAME_RECORD_SIZE)]
                }],
                WalkMode::Storage => Vec::new(),
            }
        );
    }
}

struct TrackedNode<'a> {
    bytes: &'a [u8],
    live: &'a Cell<usize>,
}

impl AsRef<[u8]> for TrackedNode<'_> {
    fn as_ref(&self) -> &[u8] {
        self.bytes
    }
}

impl Drop for TrackedNode<'_> {
    fn drop(&mut self) {
        self.live.set(self.live.get() - 1);
    }
}

#[rstest::rstest]
#[case::zero_base_endpoint(0, u64::MAX - 4, FormatError::OffsetOverflow { offset: u64::MAX - 4, length: 21 }, 0)]
#[case::relocated_endpoint(512, u64::MAX - 516, FormatError::OffsetOverflow { offset: u64::MAX - 4, length: 21 }, 0)]
#[case::relocated_start(512, u64::MAX - 4, FormatError::OffsetOverflow { offset: u64::MAX - 4, length: 512 }, 0)]
#[case::backend_error(512, 0, FormatError::InvalidLinkType(99), 1)]
fn indexed_search_checks_resolved_bounds_before_reading_metadata(
    #[case] base: u64,
    #[case] root: u64,
    #[case] expected: FormatError,
    #[case] metadata_reads: usize,
) {
    let bytes = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, root, 1).build(WIDTHS);
    let header = BTreeV2Header::decode_frame(&bytes, FORMAT_WIDTHS).unwrap();
    let layout = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
    let source = CountingReadAt::new(
        FailingReadAt::new(
            UnreachableReadAt::new(u64::MAX, FormatError::InvalidLinkType(98)),
            FailRule::Always,
            FormatError::InvalidLinkType(99),
        )
        .metadata_only(),
    );
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    assert_eq!(
        search_btree_v2(&stored_view(&source, addresses), &layout, |_| panic!(
            "the metadata read fails before comparing records"
        ),)
        .unwrap_err(),
        expected,
    );
    assert_eq!(source.read_count(), metadata_reads);
}

#[rstest::rstest]
#[case::zero_base(0, 0)]
#[case::userblock(512, 512)]
#[case::forward_relocated(0, 512)]
#[case::backward_relocated(512, 0)]
fn stored_tree_operations_use_the_reconciled_context(
    #[case] encoded_base: u64,
    #[case] signature: u64,
    #[values(false, true)] resident: bool,
) {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let header_len = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 0, 0)
        .build(WIDTHS)
        .len();
    let addresses = ImageBounds::reconcile(
        BaseAddress::new(encoded_base),
        encoded_base + tree.file.len().to_u64(),
        signature,
    )
    .unwrap()
    .address_map();
    let mut bytes = vec![0; signature.to_usize().unwrap()];
    bytes.extend_from_slice(&tree.file);
    let source = OriginReadAt::new(
        NonResidentBytes::new(&bytes).with_owned_metadata(),
        Ok(PhysicalAddress::new(37)),
    );
    let source_view = stored_view(&source, addresses);
    let resident_view = PhysicalBytes::new(&bytes, addresses).stored().unwrap();
    let reader: &dyn ReadAt<RelativeAddress> = if resident {
        &resident_view
    } else {
        &source_view
    };
    assert_eq!(
        search_btree_v2(reader, &layout, |record| Ok(record[0].cmp(&14))).unwrap(),
        Some(rec(14)),
    );
    assert_eq!(
        collect_btree_v2_records_from_source(&BTreeV2Source::new(reader), &header, OFFSET_WIDTH)
            .unwrap(),
        (0..15)
            .map(|id| BTreeV2Record { data: rec(id) })
            .collect::<Vec<_>>(),
    );
    let mut expected = tree
        .nodes
        .iter()
        .map(|address| {
            NonEmptyRange::new(
                RelativeAddress::new(*address),
                NonZeroU64::new(u64::from(BTREE_V2_NODE_SIZE)).unwrap(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    expected.push(
        NonEmptyRange::new(
            RelativeAddress::ZERO,
            NonZeroU64::new(header_len.to_u64()).unwrap(),
        )
        .unwrap(),
    );
    expected.sort_unstable();
    assert_eq!(
        collect_btree_v2_storage_extents(reader, RelativeAddress::ZERO, FORMAT_WIDTHS).unwrap(),
        expected,
    );
    let origin = signature + if resident { 0 } else { 37 };
    assert_eq!(reader.metadata_origin().unwrap().get(), origin);
    let adapter = BTreeV2Source::new(reader);
    let metadata = adapter
        .read_metadata(RelativeAddress::ZERO, header_len)
        .unwrap();
    assert_eq!(metadata.offset(), origin);
    assert_eq!(metadata.as_ref(), &tree.file[..header_len]);
    let resident = BTreeV2Source::resident(resident_view);
    let metadata = resident
        .read_metadata(RelativeAddress::ZERO, header_len)
        .unwrap();
    assert_eq!(metadata.offset(), signature);
    assert_eq!(metadata.as_ref(), &tree.file[..header_len]);
    assert_eq!(
        metadata.as_ptr(),
        bytes[signature.to_usize().unwrap()..].as_ptr()
    );
}

#[test]
fn indexed_search_decodes_only_the_selected_pointer() {
    let mut tree = depth_3_tree();
    let root = tree.nodes[14] as usize;
    tree.file[root + 17..root + 25].fill(0xff);
    checksum::restamp(&mut tree.file, root, 17 + 2 * 11 + checksum::CHECKSUM);
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    assert_eq!(
        search_btree_v2(
            &PhysicalBytes::new(tree.file.as_slice(), addresses)
                .stored()
                .unwrap(),
            &layout,
            |record| Ok(record[0].cmp(&14))
        )
        .unwrap(),
        Some(rec(14))
    );
    assert_eq!(
        search_btree_v2(
            &PhysicalBytes::new(tree.file.as_slice(), addresses)
                .stored()
                .unwrap(),
            &layout,
            |record| Ok(record[0].cmp(&0))
        )
        .unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
}

#[test]
fn indexed_search_reports_a_truncated_visited_node() {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let start = tree.nodes[14].to_usize().unwrap();
    let end = start + layout.root().unwrap().encoded_len().unwrap();
    let expected = end.to_u64();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let frame = ChecksummedFrame::subframe(&tree.file, start..end);
    frame.check_truncated_prefixes(
        |prefix| {
            search_btree_v2(
                &PhysicalBytes::new(prefix, addresses).stored().unwrap(),
                &layout,
                |_| Ok(Ordering::Equal),
            )
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected,
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
    frame.check_truncated_prefixes(
        |prefix| {
            search_btree_v2(
                &stored_view(&NonResidentBytes::new(prefix), addresses),
                &layout,
                |_| Ok(Ordering::Equal),
            )
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected,
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
}

#[test]
fn indexed_search_rejects_a_cycle() {
    let mut tree = depth_3_tree();
    let root = tree.nodes[14] as usize;
    tree.file[root + 17..root + 25].copy_from_slice(&(root as u64).to_le_bytes());
    checksum::restamp(&mut tree.file, root, 17 + 2 * 11 + checksum::CHECKSUM);
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    assert_eq!(
        search_btree_v2(
            &PhysicalBytes::new(tree.file.as_slice(), addresses)
                .stored()
                .unwrap(),
            &layout,
            |record| Ok(record[0].cmp(&0))
        )
        .unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
}

fn build_leaf_node(tree_type: u8, records: &[&[u8]]) -> Vec<u8> {
    let records: Vec<_> = records.iter().map(|record| record.to_vec()).collect();
    btree_v2::leaf(tree_type, &records)
}

/// Returns an 11-byte record with its in-order id stored in byte 0.
fn rec(id: u8) -> Vec<u8> {
    let mut record = vec![0u8; 11];
    record[0] = id;
    record
}

/// Pads one encoded node to its full allocation size.
fn node_allocation(node: &[u8]) -> Vec<u8> {
    assert!(node.len() <= BTREE_V2_NODE_SIZE as usize);
    let mut allocation = vec![0u8; BTREE_V2_NODE_SIZE as usize];
    allocation[..node.len()].copy_from_slice(node);
    allocation
}

/// Appends one full leaf-node allocation and returns its address.
fn put_leaf(file: &mut Image, tree_type: u8, records: &[Vec<u8>]) -> u64 {
    file.append(&node_allocation(&btree_v2::leaf(tree_type, records)))
        .to_u64()
}

/// Appends one full internal-node allocation and returns its address.
///
/// `children` holds `(address, records in child, records in subtree)`. `max_nrec_size` and
/// `total_width` are the record-count widths for this level. A node directly above the leaves
/// has no subtree-total field, so its `total_width` is `None`.
fn put_internal(
    file: &mut Image,
    tree_type: u8,
    records: &[Vec<u8>],
    children: &[(u64, u16, u64)],
    max_nrec_size: usize,
    total_width: Option<usize>,
) -> u64 {
    let children: Vec<_> = children
        .iter()
        .map(|&(address, records, subtree_records)| btree_v2::Child {
            address,
            records,
            records_width: max_nrec_size,
            subtree: total_width.map(|width| btree_v2::Subtree {
                records: subtree_records,
                width,
            }),
        })
        .collect();
    file.append(&node_allocation(&btree_v2::internal(
        tree_type, records, &children, WIDTHS,
    )))
    .to_u64()
}

struct Depth3Tree {
    file: Vec<u8>,
    nodes: [u64; 15],
}

/// Builds the depth-3 dense-name-index geometry used by the record and storage walks.
fn depth_3_tree() -> Depth3Tree {
    // For 512-byte nodes with 11-byte records and 8-byte offsets, child record counts use 1
    // byte. Cumulative child counts use [0, 2, 2] bytes. Depth-1 child pointers have no subtree
    // total, while depth-2 and depth-3 pointers have a 2-byte one.
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);

    // Eight leaves, four depth-1 nodes, two depth-2 nodes, and one depth-3 root. In-order
    // traversal yields record ids 0..15.
    let leaf = |f: &mut Image, id: u8| put_leaf(f, 5, &[rec(id)]);
    let l0 = leaf(&mut image, 0);
    let l2 = leaf(&mut image, 2);
    let l4 = leaf(&mut image, 4);
    let l6 = leaf(&mut image, 6);
    let l8 = leaf(&mut image, 8);
    let l10 = leaf(&mut image, 10);
    let l12 = leaf(&mut image, 12);
    let l14 = leaf(&mut image, 14);

    let n1 = put_internal(&mut image, 5, &[rec(1)], &[(l0, 1, 1), (l2, 1, 1)], 1, None);
    let n2 = put_internal(&mut image, 5, &[rec(5)], &[(l4, 1, 1), (l6, 1, 1)], 1, None);
    let n3 = put_internal(
        &mut image,
        5,
        &[rec(9)],
        &[(l8, 1, 1), (l10, 1, 1)],
        1,
        None,
    );
    let n4 = put_internal(
        &mut image,
        5,
        &[rec(13)],
        &[(l12, 1, 1), (l14, 1, 1)],
        1,
        None,
    );

    let m1 = put_internal(
        &mut image,
        5,
        &[rec(3)],
        &[(n1, 1, 3), (n2, 1, 3)],
        1,
        Some(2),
    );
    let m2 = put_internal(
        &mut image,
        5,
        &[rec(11)],
        &[(n3, 1, 3), (n4, 1, 3)],
        1,
        Some(2),
    );
    let root = put_internal(
        &mut image,
        5,
        &[rec(7)],
        &[(m1, 1, 7), (m2, 1, 7)],
        1,
        Some(2),
    );

    let header = btree_v2::Header::new(5, 11, root, 1)
        .depth(3)
        .total_records(15)
        .build(WIDTHS);
    image.place(0, &header);

    Depth3Tree {
        file: image.build(),
        nodes: [
            l0, l2, l4, l6, l8, l10, l12, l14, n1, n2, n3, n4, m1, m2, root,
        ],
    }
}

/// A hand-built depth-3 B-tree uses the subtree-count widths the C library computes for a
/// dense group's name index and traverses in record order.
#[test]
fn reads_depth_3_btree() {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let expected: Vec<_> = (0..15).map(|id| BTreeV2Record { data: rec(id) }).collect();
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(&tree.file), &header, OffsetWidth::Eight).unwrap(),
        expected
    );

    {
        let source = NonResidentBytes::new(&tree.file);
        let header = BTreeV2Header::parse_from_source(
            &zero_base_source(&source),
            RelativeAddress::ZERO,
            FORMAT_WIDTHS,
        )
        .unwrap();
        assert_eq!(
            collect_btree_v2_records_from_source(
                &BTreeV2Source::new(&zero_base_source(&source)),
                &header,
                OffsetWidth::Eight
            )
            .unwrap(),
            expected
        );
    }
}

#[test]
fn record_walks_preserve_legacy_subtree_count_compatibility() {
    let tree = depth_3_tree();
    let mut header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    header.total_records = 1;
    let expected: Vec<_> = (0..15).map(|id| BTreeV2Record { data: rec(id) }).collect();
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(&tree.file), &header, OFFSET_WIDTH).unwrap(),
        expected
    );
    assert_eq!(
        collect_btree_v2_records_from_source(
            &BTreeV2Source::new(&zero_base_source(&NonResidentBytes::new(&tree.file))),
            &header,
            OFFSET_WIDTH
        )
        .unwrap(),
        expected
    );
}

#[test]
fn storage_walk_of_a_leaf_returns_header_and_full_node() {
    let (file, root) = single_leaf_tree(WIDTHS);
    let source = NonResidentBytes::new(&file);
    let extents = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap();
    let header_len =
        hdf5_pure_format::__private::btree_v2_header_size(OffsetWidth::Eight, LengthWidth::Eight)
            .to_u64();
    assert_eq!(
        extents,
        vec![
            NonEmptyRange::new(
                RelativeAddress::new(0),
                NonZeroU64::new(header_len).unwrap()
            )
            .unwrap(),
            NonEmptyRange::new(
                RelativeAddress::new(root),
                NonZeroU64::new(u64::from(BTREE_V2_NODE_SIZE)).unwrap(),
            )
            .unwrap(),
        ]
    );
}

#[test]
fn storage_walk_enumerates_every_depth_3_node_once() {
    let tree = depth_3_tree();
    let source = NonResidentBytes::new(&tree.file);
    let extents = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap();

    assert_eq!(extents.len(), tree.nodes.len() + 1);
    let mut expected_nodes = tree.nodes.to_vec();
    expected_nodes.sort_unstable();
    assert_eq!(
        extents[1..]
            .iter()
            .map(|extent| extent.start())
            .collect::<Vec<_>>(),
        expected_nodes
            .into_iter()
            .map(RelativeAddress::new)
            .collect::<Vec<_>>()
    );
    assert!(
        extents[1..]
            .iter()
            .all(|extent| extent.length().get() == u64::from(BTREE_V2_NODE_SIZE))
    );
    assert!(
        extents
            .windows(2)
            .all(|pair| pair[0].end() <= pair[1].start())
    );
}

#[test]
fn storage_walk_of_an_empty_tree_returns_only_the_header() {
    let root = RelativeAddress::undefined(OFFSET_WIDTH).get();
    let header = btree_v2::Header::new(5, 11, root, 0).build(WIDTHS);
    let source = NonResidentBytes::new(&header);
    let extents = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap();
    assert_eq!(
        extents,
        [NonEmptyRange::new(
            RelativeAddress::new(0),
            NonZeroU64::new(header.len().to_u64()).unwrap(),
        )
        .unwrap()]
    );
}

#[test]
fn storage_walk_rejects_an_empty_tree_with_a_defined_root() {
    let header = btree_v2::Header::new(5, 11, 0x100, 0).build(WIDTHS);
    let source = NonResidentBytes::new(header);

    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();

    assert_eq!(err, FormatError::InvalidBTreeV2Signature);
}

#[test]
fn storage_walk_rejects_an_empty_tree_with_root_records() {
    let root = RelativeAddress::undefined(OFFSET_WIDTH).get();
    let header = btree_v2::Header::new(5, 11, root, 1)
        .total_records(0)
        .build(WIDTHS);
    let source = NonResidentBytes::new(header);

    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();

    assert_eq!(err, FormatError::InvalidBTreeV2Signature);
}

#[test]
fn storage_walk_rejects_a_nonempty_tree_without_a_root() {
    let root = RelativeAddress::undefined(OFFSET_WIDTH).get();
    let header = btree_v2::Header::new(5, 11, root, 1).build(WIDTHS);
    let source = NonResidentBytes::new(header);

    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();

    assert_eq!(err, FormatError::InvalidBTreeV2Signature);
}

#[test]
fn storage_walk_reports_a_header_extent_above_four_gibibytes() {
    let source = NonResidentBytes::new([]);
    let address = 4_294_967_536;
    assert_eq!(
        collect_btree_v2_storage_extents(
            &zero_base_source(&source),
            RelativeAddress::new(address),
            FORMAT_WIDTHS
        )
        .unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: address
                + hdf5_pure_format::__private::btree_v2_header_size(
                    FORMAT_WIDTHS.offsets,
                    FORMAT_WIDTHS.lengths
                )
                .to_u64(),
            available: 0,
        }
    );
}

#[test]
fn storage_walk_rejects_a_truncated_header() {
    let header = btree_v2::Header::new(5, 11, 0, 0).build(WIDTHS);
    ChecksummedFrame::new(&header).check_truncated_prefixes(
        |prefix| {
            let source = NonResidentBytes::new(prefix);
            collect_btree_v2_storage_extents(
                &zero_base_source(&source),
                RelativeAddress::new(0),
                FORMAT_WIDTHS,
            )
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected: header.len().to_u64(),
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
}

#[test]
fn storage_walk_rejects_a_truncated_node() {
    let (file, root) = single_leaf_tree(WIDTHS);
    let start = root.to_usize().unwrap();
    let end = start + usize::try_from(BTREE_V2_NODE_SIZE).unwrap();
    FrameSpec::subframe(&file, start..end).check_truncated_prefixes(
        |prefix| {
            let source = NonResidentBytes::new(prefix);
            collect_btree_v2_storage_extents(
                &zero_base_source(&source),
                RelativeAddress::new(0),
                FORMAT_WIDTHS,
            )
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected: root + u64::from(BTREE_V2_NODE_SIZE),
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
}

#[test]
fn storage_walk_rejects_a_leaf_with_a_bad_checksum() {
    let (file, root) = single_leaf_tree(WIDTHS);
    let start = root.to_usize().unwrap();
    let end = start + 6 + 11 + checksum::CHECKSUM;
    ChecksummedFrame::subframe(&file, start..end).check_bad_checksum(|mutated, corrupted| {
        let source = NonResidentBytes::new(mutated);
        let err = collect_btree_v2_storage_extents(
            &zero_base_source(&source),
            RelativeAddress::new(0),
            FORMAT_WIDTHS,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    });
}

#[rstest::rstest]
fn storage_walk_rejects_a_node_with_the_wrong_version(
    #[values(ChecksumUpdate::Preserve, ChecksumUpdate::Restamp)] update: ChecksumUpdate,
) {
    let (file, root) = single_leaf_tree(WIDTHS);
    let start = root.to_usize().unwrap();
    let end = start + 6 + 11 + checksum::CHECKSUM;
    ChecksummedFrame::subframe(&file, start..end).check_bad_versions(
        4,
        [1, 2],
        update,
        |version, mutated| {
            let source = NonResidentBytes::new(mutated);
            let err = collect_btree_v2_storage_extents(
                &zero_base_source(&source),
                RelativeAddress::new(0),
                FORMAT_WIDTHS,
            )
            .unwrap_err();
            assert_eq!(err, FormatError::InvalidBTreeV2Version(version));
        },
    );
}

#[test]
fn storage_walk_rejects_a_node_with_a_different_tree_type() {
    let (mut file, root) = single_leaf_tree(WIDTHS);
    file[root.to_usize().unwrap() + 5] = 6;
    let source = NonResidentBytes::new(file);
    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(err, FormatError::InvalidBTreeNodeType(6));
}

#[test]
fn storage_walk_rejects_an_internal_node_with_a_bad_checksum() {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let left = put_leaf(&mut image, 5, &[rec(0)]);
    let right = put_leaf(&mut image, 5, &[rec(2)]);
    let root = put_internal(
        &mut image,
        5,
        &[rec(1)],
        &[(left, 1, 1), (right, 1, 1)],
        1,
        None,
    );
    let header = btree_v2::Header::new(5, 11, root, 1)
        .depth(1)
        .total_records(3)
        .build(WIDTHS);
    image.place(0, &header);
    let file = image.build();
    let start = root.to_usize().unwrap();
    let end = start + 6 + 11 + 2 * (8 + 1) + checksum::CHECKSUM;
    ChecksummedFrame::subframe(&file, start..end).check_bad_checksum(|mutated, corrupted| {
        let source = NonResidentBytes::new(mutated);
        let err = collect_btree_v2_storage_extents(
            &zero_base_source(&source),
            RelativeAddress::new(0),
            FORMAT_WIDTHS,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    });
}

#[rstest::rstest]
#[case::duplicate_leaf(MalformedChild::Repeated)]
#[case::ancestor_cycle(MalformedChild::Ancestor)]
#[case::undefined_address(MalformedChild::Undefined)]
fn full_walks_reject_repeated_or_undefined_nodes_before_loading(
    #[case] child_kind: MalformedChild,
) {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let leaf = put_leaf(&mut image, 5, &[rec(0)]);
    let root_at = leaf + u64::from(BTREE_V2_NODE_SIZE);
    let (child, nodes_read) = match child_kind {
        MalformedChild::Ancestor => (root_at, 1),
        MalformedChild::Repeated => (leaf, 2),
        MalformedChild::Undefined => (u64::MAX, 1),
    };
    let root = put_internal(
        &mut image,
        5,
        &[rec(1)],
        &[(child, 1, 1), (child, 1, 1)],
        1,
        None,
    );
    let header = btree_v2::Header::new(5, 11, root, 1)
        .depth(1)
        .total_records(3)
        .build(WIDTHS);
    image.place(0, &header);
    let file = image.build();
    let parsed = BTreeV2Header::decode_prefix(&file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(&file), &parsed, OFFSET_WIDTH).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    let source = CountingReadAt::new(NonResidentBytes::new(&file).with_owned_metadata());
    let stored = zero_base_source(&source);
    assert_eq!(
        collect_btree_v2_records_from_source(&BTreeV2Source::new(&stored), &parsed, OFFSET_WIDTH)
            .unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(source.read_count(), nodes_read);
    source.reset();

    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(err, FormatError::InvalidBTreeV2Signature);
    assert_eq!(source.read_count(), nodes_read + 1);
}

enum MalformedChild {
    Ancestor,
    Repeated,
    Undefined,
}

#[test]
fn storage_walk_rejects_overlapping_node_allocations() {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let first = 64u64;
    let second = 320u64;
    image.place(
        first.to_usize().unwrap(),
        &node_allocation(&btree_v2::leaf(5, &[rec(0)])),
    );
    image.place(
        second.to_usize().unwrap(),
        &node_allocation(&btree_v2::leaf(5, &[rec(2)])),
    );
    let root = put_internal(
        &mut image,
        5,
        &[rec(1)],
        &[(first, 1, 1), (second, 1, 1)],
        1,
        None,
    );
    let header = btree_v2::Header::new(5, 11, root, 1)
        .depth(1)
        .total_records(3)
        .build(WIDTHS);
    image.place(0, &header);
    let source = NonResidentBytes::new(image.build());

    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(err, FormatError::InvalidBTreeV2Signature);
}

#[test]
fn storage_walk_rejects_a_child_past_eof() {
    let (file, bad_address) = tree_with_one_invalid_child(4096);
    let source = NonResidentBytes::new(&file);
    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::UnexpectedSourceEof {
            expected: bad_address + u64::from(BTREE_V2_NODE_SIZE),
            available: file.len().to_u64(),
        }
    );
}

#[test]
fn storage_walk_rejects_a_child_range_that_overflows() {
    let bad_address = u64::MAX - 255;
    let (file, _) = tree_with_one_invalid_child(bad_address);
    let source = NonResidentBytes::new(file);
    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::OffsetOverflow {
            offset: bad_address,
            length: u64::from(BTREE_V2_NODE_SIZE),
        }
    );
}

#[test]
fn storage_walk_supports_four_and_eight_byte_widths() {
    for (widths, offset_width, length_width) in [
        (Widths::FOUR, OffsetWidth::Four, LengthWidth::Four),
        (Widths::EIGHT, OffsetWidth::Eight, LengthWidth::Eight),
    ] {
        let (file, root) = single_leaf_tree(widths);
        let source = NonResidentBytes::new(file);
        let extents = collect_btree_v2_storage_extents(
            &zero_base_source(&source),
            RelativeAddress::new(0),
            FormatWidths {
                offsets: offset_width,
                lengths: length_width,
            },
        )
        .unwrap();
        assert_eq!(
            extents,
            [
                NonEmptyRange::new(
                    RelativeAddress::new(0),
                    NonZeroU64::new(
                        hdf5_pure_format::__private::btree_v2_header_size(
                            offset_width,
                            length_width,
                        )
                        .to_u64(),
                    )
                    .unwrap(),
                )
                .unwrap(),
                NonEmptyRange::new(
                    RelativeAddress::new(root),
                    NonZeroU64::new(u64::from(BTREE_V2_NODE_SIZE)).unwrap(),
                )
                .unwrap(),
            ]
        );
    }
}

#[test]
fn storage_walk_rejects_zero_node_size() {
    let header = btree_v2::Header::new(5, 11, 0, 0)
        .node_size(0)
        .build(WIDTHS);
    let source = NonResidentBytes::new(header);
    let err = collect_btree_v2_storage_extents(
        &zero_base_source(&source),
        RelativeAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::UnexpectedEof {
            expected: 10,
            available: 0,
        }
    );
}

fn single_leaf_tree(widths: Widths) -> (Vec<u8>, u64) {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let root = put_leaf(&mut image, 5, &[rec(0)]);
    let header = btree_v2::Header::new(5, 11, root, 1).build(widths);
    image.place(0, &header);
    (image.build(), root)
}

fn tree_with_one_invalid_child(child_address: u64) -> (Vec<u8>, u64) {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let leaf = image
        .append(&node_allocation(&btree_v2::leaf(5, &[rec(0)])))
        .to_u64();
    let root = put_internal(
        &mut image,
        5,
        &[rec(1)],
        &[(child_address, 1, 1), (leaf, 1, 1)],
        1,
        None,
    );
    let header = btree_v2::Header::new(5, 11, root, 1)
        .depth(1)
        .total_records(3)
        .build(WIDTHS);
    image.place(0, &header);
    (image.build(), child_address)
}

#[test]
fn parse_leaf_with_2_records() {
    let rec1 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let rec2 = [11u8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    let leaf = build_leaf_node(5, &[&rec1, &rec2]);

    let leaf_offset = 256usize;
    let header = btree_v2::Header::new(5, 11, leaf_offset as u64, 2).build(WIDTHS);

    let mut file_data = vec![0u8; 512];
    file_data[..header.len()].copy_from_slice(&header);
    file_data[leaf_offset..leaf_offset + leaf.len()].copy_from_slice(&leaf);

    let hdr = BTreeV2Header::decode_prefix(&file_data, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let records =
        collect_btree_v2_records(zero_base_bytes(&file_data), &hdr, OffsetWidth::Eight).unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].data, rec1.to_vec());
    assert_eq!(records[1].data, rec2.to_vec());
}

#[rstest::rstest]
#[case::standard_empty(false, 0, 0, 0, true)]
#[case::legacy_empty(true, 0, 0, 0, true)]
#[case::missing_root_records(true, 0, 1, 0, false)]
#[case::missing_total_records(true, 1, 0, 0, false)]
#[case::undefined_nonempty(false, 1, 1, 0, false)]
#[case::undefined_internal_empty(false, 0, 0, 1, false)]
#[case::defined_internal_empty(true, 0, 0, 1, false)]
fn collection_root_fields_are_checked_before_node_reads(
    #[case] defined: bool,
    #[case] records: u16,
    #[case] total: u64,
    #[case] depth: u16,
    #[case] accepted: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
) {
    let header = BTreeV2Header {
        tree_type: BTREE_V2_LINK_NAME,
        node_size: BTREE_V2_NODE_SIZE,
        record_size: 11,
        depth,
        root_node_address: if defined {
            RelativeAddress::new(512)
        } else {
            RelativeAddress::undefined(width)
        },
        num_records_in_root: records,
        total_records: total,
    };
    let expected = if accepted {
        Ok(Vec::new())
    } else {
        Err(FormatError::InvalidBTreeV2Signature)
    };
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(&[]), &header, width),
        expected
    );
    let source = CountingReadAt::new(NonResidentBytes::new(&[]).with_owned_metadata());
    assert_eq!(
        collect_btree_v2_records_from_source(
            &BTreeV2Source::new(&stored_view(
                &source,
                AddressMap::from_effective_base(BaseAddress::new(512)),
            )),
            &header,
            width
        ),
        expected
    );
    assert_eq!(source.read_count(), 0);
}

#[test]
fn empty_tree() {
    let header = btree_v2::Header::new(5, 11, 0, 0).build(WIDTHS);
    let hdr = BTreeV2Header::decode_frame(&header, FORMAT_WIDTHS).unwrap();
    let records =
        collect_btree_v2_records(zero_base_bytes(&header), &hdr, OffsetWidth::Eight).unwrap();
    assert_eq!(records, []);
    assert_eq!(
        collect_btree_v2_records_from_source(
            &BTreeV2Source::new(&zero_base_source(&NonResidentBytes::new(&header))),
            &hdr,
            OffsetWidth::Eight
        )
        .unwrap(),
        []
    );
}

#[rstest::rstest]
#[case::signature(InvalidNodePrefix::Signature)]
#[case::version(InvalidNodePrefix::Version)]
#[case::owner_type(InvalidNodePrefix::OwnerType)]
fn record_walks_reject_invalid_node_prefixes(
    #[values(
        NodePosition::RootLeaf,
        NodePosition::RootInternal,
        NodePosition::ChildInternal,
        NodePosition::ChildLeaf
    )]
    position: NodePosition,
    #[values(ChecksumUpdate::Preserve, ChecksumUpdate::Restamp)] update: ChecksumUpdate,
    #[case] fault: InvalidNodePrefix,
) {
    let (mut image, start, encoded_len) = position.image();
    match fault {
        InvalidNodePrefix::Signature => {
            ChecksummedFrame::subframe(&image, start..start + encoded_len).check_bad_signature(
                0,
                b"X",
                update,
                |mutated| {
                    assert_all_btree_walks_reject(mutated, &FormatError::InvalidBTreeV2Signature);
                },
            );
        }
        InvalidNodePrefix::Version => {
            ChecksummedFrame::subframe(&image, start..start + encoded_len).check_bad_versions(
                4,
                [1, 2],
                update,
                |version, mutated| {
                    assert_all_btree_walks_reject(
                        mutated,
                        &FormatError::InvalidBTreeV2Version(version),
                    );
                },
            );
        }
        InvalidNodePrefix::OwnerType => {
            image[start + 5] = 11;
            if update == ChecksumUpdate::Restamp {
                checksum::restamp(&mut image, start, encoded_len);
            }
            assert_all_btree_walks_reject(&image, &FormatError::InvalidBTreeNodeType(11));
        }
    }
}

#[derive(Clone, Copy)]
enum InvalidNodePrefix {
    OwnerType,
    Signature,
    Version,
}

fn assert_all_btree_walks_reject(image: &[u8], expected: &FormatError) {
    let header = BTreeV2Header::decode_prefix(image, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    assert_eq!(
        collect_btree_v2_records(zero_base_bytes(image), &header, OFFSET_WIDTH).unwrap_err(),
        *expected
    );
    let source = NonResidentBytes::new(image);
    assert_eq!(
        collect_btree_v2_records_from_source(
            &BTreeV2Source::new(&zero_base_source(&source)),
            &header,
            OFFSET_WIDTH
        )
        .unwrap_err(),
        *expected
    );
    assert_eq!(
        collect_btree_v2_storage_extents(
            &zero_base_source(&source),
            RelativeAddress::new(0),
            FORMAT_WIDTHS
        )
        .unwrap_err(),
        *expected
    );
}

#[derive(Clone, Copy)]
enum NodePosition {
    ChildInternal,
    ChildLeaf,
    RootInternal,
    RootLeaf,
}

impl NodePosition {
    // `H5B2__hdr_init` in `H5B2hdr.c` (HDF5 2.2.0) computes one byte for direct counts and
    // two bytes for subtree counts in these internal nodes.
    fn image(self) -> (Vec<u8>, usize, usize) {
        let leaf_extent = btree_v2::leaf(BTREE_V2_LINK_NAME, &[rec(0)]).len();
        let (index, extent) = match self {
            Self::ChildInternal => (
                12,
                btree_v2::NODE_PREFIX
                    + rec(0).len()
                    + 2 * (WIDTHS.offset + 1 + 2)
                    + size_of::<u32>(),
            ),
            Self::ChildLeaf => (0, leaf_extent),
            Self::RootInternal => (
                14,
                btree_v2::NODE_PREFIX
                    + rec(0).len()
                    + 2 * (WIDTHS.offset + 1 + 2)
                    + size_of::<u32>(),
            ),
            Self::RootLeaf => {
                let (image, root) = single_leaf_tree(WIDTHS);
                return (image, root.to_usize().unwrap(), leaf_extent);
            }
        };
        let tree = depth_3_tree();
        (tree.file, tree.nodes[index].to_usize().unwrap(), extent)
    }
}

#[test]
fn record_walks_require_the_complete_checksum_field() {
    let (image, start, encoded_len) = NodePosition::RootLeaf.image();
    let header = BTreeV2Header::decode_prefix(&image, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let checksum_start = start + encoded_len - checksum::CHECKSUM;
    let frame = ChecksummedFrame::subframe(&image, start..start + encoded_len);
    let expected_for = |len: usize| FormatError::UnexpectedEof {
        expected: encoded_len,
        available: len - start,
    };

    frame.check_truncated_prefixes_in(
        checksum_start..start + encoded_len,
        |prefix| collect_btree_v2_records(zero_base_bytes(prefix), &header, OFFSET_WIDTH),
        |len, err| assert_eq!(err, expected_for(len), "prefix length {len}"),
    );
    frame.check_truncated_prefixes_in(
        checksum_start..start + encoded_len,
        |prefix| {
            collect_btree_v2_records_from_source(
                &BTreeV2Source::new(&zero_base_source(&NonResidentBytes::new(prefix))),
                &header,
                OFFSET_WIDTH,
            )
        },
        |len, err| assert_eq!(err, expected_for(len), "prefix length {len}"),
    );
}

/// Records that are just their own index, so a round trip proves both that
/// every record survived and that the in-order traversal preserved order.
fn numbered_records(count: usize, record_size: u16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(count * record_size as usize);
    for i in 0..count as u64 {
        let mut rec = vec![0u8; record_size as usize];
        rec[..8].copy_from_slice(&i.to_le_bytes());
        buf.extend_from_slice(&rec);
    }
    buf
}

/// Writes a tree of `count` records, reads it back with [`collect_btree_v2_records`], and
/// returns its depth and the record indices in the order the walk reads them.
fn round_trip(count: usize, record_size: u16) -> (u16, Vec<u64>) {
    let plan = BTreeV2Plan::new(
        8,
        count,
        record_size,
        BTREE_V2_NODE_SIZE,
        OffsetWidth::Eight,
    )
    .expect("plannable");
    let records = numbered_records(count, record_size);

    // Put the header at 0 and the nodes right after it, then parse the
    // whole thing back out of one buffer.
    let nodes_address = RelativeAddress::new(hdf5_pure_format::__private::btree_v2_header_size(
        OffsetWidth::Eight,
        LengthWidth::Eight,
    ) as u64);
    let image = plan
        .serialize(
            &records,
            nodes_address,
            OffsetWidth::Eight,
            LengthWidth::Eight,
        )
        .unwrap();
    let mut file = image.header.clone();
    file.extend_from_slice(&image.nodes);

    let header = BTreeV2Header::decode_prefix(&file, FORMAT_WIDTHS)
        .expect("header")
        .into_value();
    assert_eq!(header.node_size, BTREE_V2_NODE_SIZE);
    assert_eq!(header.total_records, count as u64);
    let read = collect_btree_v2_records(zero_base_bytes(&file), &header, OffsetWidth::Eight)
        .expect("read");
    let ids = read
        .iter()
        .map(|r| u64::from_le_bytes(r.data[..8].try_into().expect("8 bytes")))
        .collect();
    (header.depth, ids)
}

#[test]
fn every_record_survives_a_round_trip_in_order() {
    // 29 records fill one 512-byte leaf of 17-byte records, 569 fill a
    // depth-1 tree and 10,259 a depth-2 one, so this crosses both
    // boundaries and lands just inside and just outside each.
    for count in [0, 1, 29, 30, 568, 569, 570, 10_259, 10_260, 40_000] {
        let (_, ids) = round_trip(count, 17);
        assert_eq!(
            ids,
            (0..count as u64).collect::<Vec<_>>(),
            "round trip of {count} records"
        );
    }
}

#[test]
fn depth_grows_only_when_the_level_below_is_full() {
    assert_eq!(round_trip(29, 17).0, 0);
    assert_eq!(round_trip(30, 17).0, 1);
    assert_eq!(round_trip(569, 17).0, 1);
    assert_eq!(round_trip(570, 17).0, 2);
    assert_eq!(round_trip(10_259, 17).0, 2);
    assert_eq!(round_trip(10_260, 17).0, 3);
}

/// A node holds fewer 24-byte huge-object records than 17-byte name records.
#[test]
fn a_wider_record_reaches_depth_sooner() {
    let (depth, ids) = round_trip(1_000, 24);
    assert_eq!(ids, (0..1_000u64).collect::<Vec<_>>());
    assert_eq!(depth, 2, "20 records per leaf, 314 per depth-1 subtree");
}

#[rstest::rstest]
#[case::indexed_clamped(true, BTreeV2ReadPolicy::ClampedNodeSize)]
#[case::indexed_exact(true, BTreeV2ReadPolicy::ExactEncodedLen)]
#[case::collection_clamped(false, BTreeV2ReadPolicy::ClampedNodeSize)]
#[case::collection_exact(false, BTreeV2ReadPolicy::ExactEncodedLen)]
fn cursor_walks_multilevel_tree_in_key_order_and_tracks_buffered_len(
    #[case] indexed: bool,
    #[case] policy: BTreeV2ReadPolicy,
    #[values(false, true)] resident: bool,
) {
    fn assert_owned_send_sync<T: Send + Sync + 'static>() {}
    assert_owned_send_sync::<BTreeV2Cursor>();

    let count = 600usize;
    let plan = BTreeV2Plan::new(
        BTREE_V2_LINK_NAME,
        count,
        11,
        BTREE_V2_NODE_SIZE,
        OFFSET_WIDTH,
    )
    .unwrap();
    let data = numbered_records(count, 11);
    let image = plan
        .serialize(
            &data,
            RelativeAddress::new(HEADER_LENGTH.to_u64()),
            OFFSET_WIDTH,
            LengthWidth::Eight,
        )
        .unwrap();
    let mut file = image.header;
    file.extend_from_slice(&image.nodes);
    let header = BTreeV2Header::decode_prefix(&file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    assert!(header.depth >= 1);
    let layout = if indexed {
        BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap()
    } else {
        BTreeV2Layout::for_collection(&header, OFFSET_WIDTH).unwrap()
    };
    let mut cursor = BTreeV2Cursor::new(layout, policy);
    assert_eq!(cursor.buffered_len(), 0);
    cursor.advance();
    assert_eq!(cursor.buffered_len(), 0);

    let source = CountingReadAt::new(NonResidentBytes::new(&file).with_owned_metadata());
    let stored = zero_base_source(&source);
    let resident_bytes = zero_base_bytes(&file);

    let mut observed = Vec::with_capacity(count);
    let mut max_buffered = 0usize;
    loop {
        let record = if resident {
            cursor.peek_record_from_bytes(resident_bytes).unwrap()
        } else {
            cursor.peek_record(&stored).unwrap()
        };
        let Some(record) = record else {
            break;
        };
        let id = u64::from_le_bytes(record[..8].try_into().unwrap());
        let buffered = cursor.buffered_len();
        max_buffered = max_buffered.max(buffered);
        assert!(buffered < count);
        let reads_before = source.read_count();
        let repeated = if resident {
            cursor.peek_record_from_bytes(resident_bytes).unwrap()
        } else {
            cursor.peek_record(&stored).unwrap()
        }
        .unwrap();
        assert_eq!(u64::from_le_bytes(repeated[..8].try_into().unwrap()), id);
        assert_eq!(source.read_count(), reads_before);
        observed.push(id);
        cursor.advance();
        if buffered > 0 {
            assert_eq!(cursor.buffered_len(), buffered - 1);
        }
    }
    assert!(max_buffered > 1);
    assert_eq!(cursor.buffered_len(), 0);
    cursor.advance();
    assert_eq!(
        if resident {
            cursor.peek_record_from_bytes(resident_bytes).unwrap()
        } else {
            cursor.peek_record(&stored).unwrap()
        },
        None
    );
    assert_eq!(observed, (0..count as u64).collect::<Vec<_>>());
}

#[test]
fn cursor_stops_lazily_on_early_exit_with_minimal_node_reads() {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::for_collection(&header, OFFSET_WIDTH).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&tree.file).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut cursor = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ClampedNodeSize);

    let first = cursor.peek_record(&stored).unwrap().unwrap();
    assert_eq!(first, rec(0));
    assert_eq!(cursor.buffered_len(), 1);
    assert_eq!(source.read_count(), 4);

    let first_again = cursor.peek_record(&stored).unwrap().unwrap();
    assert_eq!(first_again, rec(0));
    assert_eq!(source.read_count(), 4);

    cursor.advance();
    assert_eq!(cursor.buffered_len(), 0);
    let second = cursor.peek_record(&stored).unwrap().unwrap();
    assert_eq!(second, rec(1));
    assert_eq!(cursor.buffered_len(), 0);
    assert_eq!(source.read_count(), 4);
}

#[test]
fn indexed_cursor_rejects_balanced_internal_total_records_corruption() {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);
    let l0 = put_leaf(&mut image, BTREE_V2_LINK_NAME, &[rec(0), rec(1)]);
    let l1 = put_leaf(&mut image, BTREE_V2_LINK_NAME, &[rec(3), rec(4)]);
    let l2 = put_leaf(&mut image, BTREE_V2_LINK_NAME, &[rec(6), rec(7)]);
    let l3 = put_leaf(&mut image, BTREE_V2_LINK_NAME, &[rec(9), rec(10)]);
    let n1 = put_internal(
        &mut image,
        BTREE_V2_LINK_NAME,
        &[rec(2)],
        &[(l0, 2, 2), (l1, 2, 2)],
        1,
        None,
    );
    let n2 = put_internal(
        &mut image,
        BTREE_V2_LINK_NAME,
        &[rec(8)],
        &[(l2, 2, 2), (l3, 2, 2)],
        1,
        None,
    );
    let root = put_internal(
        &mut image,
        BTREE_V2_LINK_NAME,
        &[rec(5)],
        &[(n1, 1, 6), (n2, 1, 4)],
        1,
        Some(2),
    );
    let header_bytes = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, root, 1)
        .depth(2)
        .total_records(11)
        .build(WIDTHS);
    image.place(0, &header_bytes);
    let file = image.build();

    let header = BTreeV2Header::decode_prefix(&file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let indexed = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&file).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut cursor = BTreeV2Cursor::new(indexed, BTreeV2ReadPolicy::ExactEncodedLen);
    assert_eq!(
        cursor.peek_record(&stored).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(source.read_count(), 2);

    let collection = BTreeV2Layout::for_collection(&header, OFFSET_WIDTH).unwrap();
    let mut collection_cursor = BTreeV2Cursor::new(collection, BTreeV2ReadPolicy::ClampedNodeSize);
    let mut ids = Vec::new();
    while let Some(record) = collection_cursor.peek_record(&stored).unwrap() {
        ids.push(record[0]);
        collection_cursor.advance();
    }
    assert_eq!(ids, (0..11u8).collect::<Vec<_>>());
}

#[test]
fn indexed_cursor_rejects_root_total_records_mismatch_on_root_expansion() {
    let tree = depth_3_tree();
    let mut header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    header.total_records = 16;
    let indexed = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&tree.file).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut cursor = BTreeV2Cursor::new(indexed, BTreeV2ReadPolicy::ExactEncodedLen);
    assert_eq!(
        cursor.peek_record(&stored).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(source.read_count(), 1);
}

#[test]
fn exact_read_policy_reads_only_encoded_length_and_checks_file_range() {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
    let expected_root_len = layout.root().unwrap().encoded_len().unwrap();
    assert!(expected_root_len < usize::try_from(BTREE_V2_NODE_SIZE).unwrap());

    let observed = ObservedReadAt::new(NonResidentBytes::new(&tree.file).with_owned_metadata());
    let stored = zero_base_source(&observed);
    let mut cursor = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ExactEncodedLen);
    assert_eq!(cursor.peek_record(&stored).unwrap().unwrap(), rec(0));
    let reads = observed.reads();
    assert_eq!(reads[0], (tree.nodes[14], expected_root_len));

    let root_start = tree.nodes[14].to_usize().unwrap();
    let truncated = &tree.file[..root_start + expected_root_len - 1];
    let layout = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
    let mut truncated_cursor = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ExactEncodedLen);
    assert_eq!(
        truncated_cursor
            .peek_record_from_bytes(zero_base_bytes(truncated))
            .unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: tree.nodes[14] + expected_root_len.to_u64(),
            available: truncated.len().to_u64(),
        }
    );

    let overflow_header = BTreeV2Header::decode_frame(
        &btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, u64::MAX - 4, 1).build(WIDTHS),
        FORMAT_WIDTHS,
    )
    .unwrap();
    let overflow_layout = BTreeV2Layout::new(&overflow_header, OFFSET_WIDTH).unwrap();
    let unreachable = CountingReadAt::new(UnreachableReadAt::new(
        u64::MAX,
        FormatError::InvalidLinkType(99),
    ));
    let mut overflow_cursor =
        BTreeV2Cursor::new(overflow_layout, BTreeV2ReadPolicy::ExactEncodedLen);
    assert_eq!(
        overflow_cursor
            .peek_record(&zero_base_source(&unreachable))
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 4,
            length: 21,
        }
    );
    assert_eq!(unreachable.read_count(), 0);
}

#[rstest::rstest]
#[case::two_byte(OffsetWidth::Two, Widths::new(2, 8))]
#[case::four_byte(OffsetWidth::Four, Widths::new(4, 8))]
#[case::eight_byte(OffsetWidth::Eight, Widths::EIGHT)]
fn cursor_rejects_undefined_children_for_every_offset_width(
    #[case] offset_width: OffsetWidth,
    #[case] widths: Widths,
) {
    let undefined = RelativeAddress::undefined(offset_width).get();
    let child = btree_v2::Child {
        address: undefined,
        records: 1,
        records_width: 1,
        subtree: None,
    };
    let root_bytes = btree_v2::internal(BTREE_V2_LINK_NAME, &[rec(1)], &[child, child], widths);
    let header_bytes = btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 64, 1)
        .depth(1)
        .total_records(3)
        .build(widths);
    let mut image = vec![0u8; 64 + usize::try_from(BTREE_V2_NODE_SIZE).unwrap()];
    image[..header_bytes.len()].copy_from_slice(&header_bytes);
    image[64..64 + root_bytes.len()].copy_from_slice(&root_bytes);

    let format_widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };
    let header = BTreeV2Header::decode_prefix(&image, format_widths)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::for_collection(&header, offset_width).unwrap();
    let source = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let stored = PhysicalView::with_format(
        &source,
        ImageFormat::new(
            format_widths,
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
    )
    .stored();
    let mut cursor = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ClampedNodeSize);
    assert_eq!(
        cursor.peek_record(&stored).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(source.read_count(), 1);
}

#[derive(Clone, Copy)]
enum CursorRetryTarget {
    InternalChild,
    Leaf,
    Root,
}

#[rstest::rstest]
#[case::root(CursorRetryTarget::Root, 0, 14)]
#[case::internal_child(CursorRetryTarget::InternalChild, 1, 12)]
#[case::first_leaf(CursorRetryTarget::Leaf, 3, 0)]
fn cursor_retries_cleanly_after_transient_read_and_checksum_failures(
    #[case] target: CursorRetryTarget,
    #[case] fail_attempt: usize,
    #[case] node_index: usize,
    #[values(BTreeV2ReadPolicy::ClampedNodeSize, BTreeV2ReadPolicy::ExactEncodedLen)]
    policy: BTreeV2ReadPolicy,
) {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let expected: Vec<u8> = (0..15).collect();
    let exact_work_limit = 29;

    {
        let layout = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
        let failing = FailingReadAt::with_source_error(
            NonResidentBytes::new(&tree.file).with_owned_metadata(),
            FailRule::Attempt(fail_attempt),
            "transient read error",
        );
        let stored = zero_base_source(&failing);
        let mut cursor = BTreeV2Cursor::with_work_limit(layout, policy, exact_work_limit);
        let error = cursor.peek_record(&stored).unwrap_err();
        assert_eq!(error, FormatError::Source("transient read error".into()));
        let mut observed = Vec::new();
        while let Some(record) = cursor.peek_record(&stored).unwrap() {
            observed.push(record[0]);
            cursor.advance();
        }
        assert_eq!(observed, expected);
    }

    {
        let layout = BTreeV2Layout::new(&header, OFFSET_WIDTH).unwrap();
        let encoded_len = match target {
            CursorRetryTarget::Root | CursorRetryTarget::InternalChild => {
                btree_v2::NODE_PREFIX + 11 + 2 * (WIDTHS.offset + 1 + 2) + checksum::CHECKSUM
            }
            CursorRetryTarget::Leaf => btree_v2::NODE_PREFIX + 11 + checksum::CHECKSUM,
        };
        let flip_offset = tree.nodes[node_index] + encoded_len.to_u64() - 1;
        let corrupt = CorruptOnceReadAt::new(
            NonResidentBytes::new(&tree.file).with_owned_metadata(),
            flip_offset,
        );
        let stored = zero_base_source(&corrupt);
        let mut cursor = BTreeV2Cursor::with_work_limit(layout, policy, exact_work_limit);
        let error = cursor.peek_record(&stored).unwrap_err();
        assert!(
            matches!(error, FormatError::ChecksumMismatch { .. }),
            "{error:?}"
        );
        assert!(corrupt.flipped());
        let mut observed = Vec::new();
        while let Some(record) = cursor.peek_record(&stored).unwrap() {
            observed.push(record[0]);
            cursor.advance();
        }
        assert_eq!(observed, expected);
    }
}

// "Version 2 B-trees" of the format specification, version 4.0, defines the header fields.
const HEADER_LENGTH: usize = btree_v2::SIGNATURE.len()
    + 4 * size_of::<u8>()
    + size_of::<u32>()
    + 3 * size_of::<u16>()
    + WIDTHS.offset
    + WIDTHS.length
    + checksum::CHECKSUM;
const WIDTHS: Widths = Widths::EIGHT;
const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
const OFFSET_SIZE: u8 = 8;
const OFFSET_WIDTH: OffsetWidth = OffsetWidth::Eight;
const LENGTH_SIZE: u8 = 8;

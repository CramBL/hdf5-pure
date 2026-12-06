use std::io::Cursor;

use hdf5_pure_format::__private::BTREE_V2_NODE_SIZE;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::DecodePrefix;
use test_util::btree::v2 as btree_v2;
use test_util::image::Image;
use test_util::widths::Widths;

use super::*;
use crate::address::{AddressMap, BaseAddress, BaseAddressExt, StoredAddress, StoredAddressExt};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::source::{
    BytesSource, MetadataCacheConfig, MetadataCachingSource, ReadSeekSource, Source, SourceReader,
};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

#[test]
fn indexed_comparison_can_read_through_the_same_metadata_cache() {
    let tree = depth_3_tree();
    let header = BTreeV2Header::decode_prefix(&tree.file, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let source =
        MetadataCachingSource::new(BytesSource::new(&tree.file), MetadataCacheConfig::default());
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    assert_eq!(
        search_btree_v2(
            &SourceReader::stored_view(&source, addresses),
            &layout,
            |record| {
                assert_eq!(
                    source.read_metadata_at(0, btree_v2::SIGNATURE.len())?,
                    btree_v2::SIGNATURE
                );
                Ok(record[0].cmp(&0))
            }
        )
        .unwrap(),
        Some(rec(0))
    );
    assert_eq!(
        search_btree_v2(
            &SourceReader::stored_view(&source, addresses),
            &layout,
            |_| Err(FormatError::InvalidLinkType(99))
        )
        .unwrap_err(),
        FormatError::InvalidLinkType(99)
    );
}

#[test]
fn storage_walk_matches_memory_and_seek_sources() {
    let tree = depth_3_tree();
    let memory = BytesSource::new(&tree.file);
    let seek = ReadSeekSource::new(Cursor::new(tree.file.clone())).unwrap();
    let memory_extents = collect_btree_v2_storage_extents(
        &crate::source::zero_base_source(&memory),
        StoredAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap();
    let seek_extents = collect_btree_v2_storage_extents(
        &crate::source::zero_base_source(&seek),
        StoredAddress::new(0),
        FORMAT_WIDTHS,
    )
    .unwrap();
    assert_eq!(memory_extents, seek_extents);
}

#[test]
fn streaming_btree_matches_buffered() {
    let rec1 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let rec2 = [11u8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    let leaf = btree_v2::leaf(5, &[rec1.to_vec(), rec2.to_vec()]);
    let leaf_offset = 256usize;
    let header = btree_v2::Header::new(5, 11, leaf_offset as u64, 2).build(WIDTHS);
    let mut file_data = vec![0u8; 512];
    file_data[..header.len()].copy_from_slice(&header);
    file_data[leaf_offset..leaf_offset + leaf.len()].copy_from_slice(&leaf);

    let hdr = BTreeV2Header::decode_prefix(&file_data, FORMAT_WIDTHS)
        .unwrap()
        .into_value();
    let buffered: Vec<_> = collect_btree_v2_records(
        crate::source::zero_base_bytes(&file_data),
        &hdr,
        OffsetWidth::Eight,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.data)
    .collect();

    let mem = BytesSource::new(&file_data);
    let hdr_mem = BTreeV2Header::parse_from_source(
        &crate::source::zero_base_source(&mem),
        StoredAddress::ZERO,
        FORMAT_WIDTHS,
    )
    .unwrap();
    assert_eq!(hdr_mem.root_node_address, hdr.root_node_address);
    let from_mem: Vec<_> = collect_btree_v2_records_from_source(
        &BTreeV2Source::new(&crate::source::zero_base_source(&mem)),
        &hdr_mem,
        OffsetWidth::Eight,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.data)
    .collect();

    let seek = ReadSeekSource::new(Cursor::new(file_data)).unwrap();
    let hdr_seek = BTreeV2Header::parse_from_source(
        &crate::source::zero_base_source(&seek),
        StoredAddress::ZERO,
        FORMAT_WIDTHS,
    )
    .unwrap();
    let from_seek: Vec<_> = collect_btree_v2_records_from_source(
        &BTreeV2Source::new(&crate::source::zero_base_source(&seek)),
        &hdr_seek,
        OffsetWidth::Eight,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.data)
    .collect();

    assert_eq!(buffered, from_mem);
    assert_eq!(buffered, from_seek);
    assert_eq!(from_seek.len(), 2);
}

fn rec(id: u8) -> Vec<u8> {
    let mut record = vec![0u8; 11];
    record[0] = id;
    record
}

fn node_allocation(node: Vec<u8>) -> Vec<u8> {
    assert!(node.len() <= BTREE_V2_NODE_SIZE as usize);
    let mut allocation = vec![0u8; BTREE_V2_NODE_SIZE as usize];
    allocation[..node.len()].copy_from_slice(&node);
    allocation
}

fn put_leaf(file: &mut Image, tree_type: u8, records: &[Vec<u8>]) -> u64 {
    file.append(&node_allocation(btree_v2::leaf(tree_type, records)))
        .to_u64()
}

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
    file.append(&node_allocation(btree_v2::internal(
        tree_type, records, &children, WIDTHS,
    )))
    .to_u64()
}

struct Depth3Tree {
    file: Vec<u8>,
}

fn depth_3_tree() -> Depth3Tree {
    let mut image = Image::new();
    image.place(0, &[0u8; 64]);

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
    }
}

const WIDTHS: Widths = Widths::EIGHT;
const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

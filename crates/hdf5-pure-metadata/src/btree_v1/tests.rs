use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{BaseAddressExt, RelativeAddressExt};
use hdf5_pure_core::{BaseAddress, FormatError, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{BTreeV1NodeHeader, FormatWidths, Narrow};
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::btree::v1::{TraversalShape, TraversalTree};
use test_util::widths::Widths;

use super::*;
use crate::address::{AddressMap, ImageFormat};
use crate::placed_source::PlacedSource;
use crate::view::{PhysicalBytes, PhysicalView};

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn collect_symbol_table_nodes_in_tree_order(
    #[case] base: u64,
    #[values((2, 4), (4, 8), (8, 2))] sizes: (u8, u8),
) {
    // One internal node points to two leaf nodes.
    let (os, ls) = sizes;
    let widths = Widths::new(usize::from(os), usize::from(ls));
    let leaf1_offset: usize = 0;
    let leaf2_offset: usize = 256;
    let internal_offset: usize = 512;

    let leaf1 =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0, 5], &[0xA00], widths);
    let leaf2 =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[5, 10], &[0xB00], widths);
    let internal = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        1,
        &[0, 5, 10],
        &[leaf1_offset as u64, leaf2_offset as u64],
        widths,
    );

    let mut file = vec![0u8; 1024];
    file[leaf1_offset..leaf1_offset + leaf1.len()].copy_from_slice(&leaf1);
    file[leaf2_offset..leaf2_offset + leaf2.len()].copy_from_slice(&leaf2);
    file[internal_offset..internal_offset + internal.len()].copy_from_slice(&internal);

    let format_widths = FormatWidths::from_sizes(os, ls).unwrap();
    let source = PlacedSource::new(base, file.clone());
    let expected = vec![RelativeAddress::new(0xA00), RelativeAddress::new(0xB00)];
    assert_eq!(
        collect_symbol_table_nodes_from_source(
            &source.framed(),
            RelativeAddress::new(internal_offset as u64),
            format_widths,
        )
        .unwrap(),
        expected,
    );
    let header_size = BTreeV1NodeHeader::encoded_len(format_widths.offsets);
    assert_eq!(
        source.reads.into_inner(),
        vec![
            (base + 512, header_size),
            (base + 512, internal.len()),
            (base, header_size),
            (base, leaf1.len()),
            (base + 256, header_size),
            (base + 256, leaf2.len())
        ],
    );
    file.splice(..0, vec![0; base.to_usize().unwrap()]);
    let snods = collect_symbol_table_nodes(
        PhysicalBytes::new(
            &file,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        ),
        RelativeAddress::new(internal_offset as u64),
        FormatWidths::from_sizes(os, ls).unwrap(),
    )
    .unwrap();
    assert_eq!(
        snods,
        vec![RelativeAddress::new(0xA00), RelativeAddress::new(0xB00)]
    );
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn collect_rejects_wrong_node_type(#[case] base: u64) {
    let data =
        btree_v1::node_with_group_keys(btree_v1::NodeType::CHUNK, 0, &[0, 1], &[0x100], WIDTHS);
    let mut file = vec![0u8; 512];
    file[..data.len()].copy_from_slice(&data);
    assert_eq!(
        collect_symbol_table_nodes_from_source(
            &PlacedSource::new(base, file.clone()).framed(),
            RelativeAddress::new(0),
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap_err(),
        FormatError::InvalidBTreeNodeType(1),
    );
    file.splice(..0, vec![0; base.to_usize().unwrap()]);
    let err = collect_symbol_table_nodes(
        PhysicalBytes::new(
            &file,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        ),
        RelativeAddress::new(0),
        FormatWidths::from_sizes(8, 8).unwrap(),
    )
    .unwrap_err();
    assert_eq!(err, FormatError::InvalidBTreeNodeType(1));
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn collect_symbol_table_nodes_rejects_cyclic_btree(#[case] base: u64) {
    // An internal node (level 1) whose only child points back at itself.
    let os: u8 = 8;
    let ls: u8 = 8;
    let node = btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 1, &[0, 0], &[0], WIDTHS);
    let mut file = vec![0u8; 1024];
    file[..node.len()].copy_from_slice(&node);

    let source = PlacedSource::new(base, file.clone());
    assert_eq!(
        collect_symbol_table_nodes_from_source(
            &source.framed(),
            RelativeAddress::new(0),
            FormatWidths::from_sizes(os, ls).unwrap(),
        )
        .unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
    assert_eq!(
        source.reads.into_inner(),
        vec![(base, 24), (base, node.len())]
    );
    file.splice(..0, vec![0; base.to_usize().unwrap()]);
    let err = collect_symbol_table_nodes(
        PhysicalBytes::new(
            &file,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        ),
        RelativeAddress::new(0),
        FormatWidths::from_sizes(os, ls).unwrap(),
    )
    .unwrap_err();
    assert_eq!(err, FormatError::InvalidBTreeSignature);
}

#[rstest]
#[case::repeated_siblings(GroupTreeError::RepeatedSiblings, vec![0, 256])]
#[case::diamond(GroupTreeError::Diamond, vec![0, 256, 768, 512])]
#[case::ancestor_cycle(GroupTreeError::AncestorCycle, vec![0, 256])]
#[case::wrong_level(GroupTreeError::WrongLevel, vec![0, 256])]
fn group_walk_rejects_malformed_tree_before_repeated_reads(
    #[case] corruption: GroupTreeError,
    #[case] expected_reads: Vec<u64>,
    #[values(0, 512)] base: u64,
) {
    let (root_level, root_children, left_level, left_children, right_level, right_children) =
        match corruption {
            GroupTreeError::AncestorCycle => (2, vec![256], 1, vec![0], 0, vec![]),
            GroupTreeError::Diamond => (2, vec![256, 512], 1, vec![768], 1, vec![768]),
            GroupTreeError::RepeatedSiblings => (1, vec![256, 256], 0, vec![0xA00], 0, vec![]),
            GroupTreeError::WrongLevel => (2, vec![256], 0, vec![0xA00], 0, vec![]),
        };
    let mut image = vec![0; 1024];
    for (address, level, children) in [
        (0, root_level, root_children),
        (256, left_level, left_children),
        (512, right_level, right_children),
        (768, 0, vec![0xB00]),
    ] {
        let keys = vec![0; children.len() + 1];
        let node = btree_v1::node_with_group_keys(
            btree_v1::NodeType::GROUP,
            level,
            &keys,
            &children,
            WIDTHS,
        );
        image[address..address + node.len()].copy_from_slice(&node);
    }
    let source = PlacedSource::new(base, image.clone());
    assert_eq!(
        collect_symbol_table_nodes_from_source(
            &source.framed(),
            RelativeAddress::ZERO,
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
    let reads = source.reads.into_inner();
    assert_eq!(reads.len(), expected_reads.len() * 2);
    assert_eq!(
        reads
            .iter()
            .step_by(2)
            .map(|&(address, len)| {
                assert_eq!(len, 24);
                address - base
            })
            .collect::<Vec<_>>(),
        expected_reads,
    );
    image.splice(..0, vec![0; base.to_usize().unwrap()]);
    assert_eq!(
        collect_symbol_table_nodes(
            PhysicalBytes::new(
                &image,
                AddressMap::from_effective_base(BaseAddress::new(base))
            ),
            RelativeAddress::ZERO,
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
}

enum GroupTreeError {
    AncestorCycle,
    Diamond,
    RepeatedSiblings,
    WrongLevel,
}

#[rstest]
#[case::single_leaf(TraversalShape::Binary(0))]
#[case::sixteen_leaves(TraversalShape::Binary(4))]
#[case::two_hundred_fifty_six_leaves(TraversalShape::Binary(8))]
#[case::deep_unique_chain(TraversalShape::Chain(u8::MAX))]
#[case::shared_chain(TraversalShape::SharedChain(12))]
fn group_walk_work_matches_distinct_node_count(#[case] shape: TraversalShape) {
    let TraversalTree {
        bytes,
        nodes,
        payloads,
    } = TraversalTree::group(shape);
    let base = 512;
    let source = PlacedSource::new(base, bytes.clone());
    let actual = collect_symbol_table_nodes_from_source(
        &source.framed(),
        RelativeAddress::ZERO,
        FormatWidths::from_sizes(8, 8).unwrap(),
    );
    let expected = match shape {
        TraversalShape::Binary(_) | TraversalShape::Chain(_) => Ok(payloads
            .iter()
            .copied()
            .map(RelativeAddress::new)
            .collect::<Vec<_>>()),
        TraversalShape::SharedChain(_) => Err(FormatError::InvalidBTreeSignature),
    };
    assert_eq!(actual, expected);
    let reads = source.reads.take();
    assert_eq!(reads.len(), 2 * nodes.len());
    let mut observed = reads
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            assert_eq!(
                pair[0],
                (
                    pair[1].0,
                    BTreeV1NodeHeader::encoded_len(OffsetWidth::Eight)
                )
            );
            (pair[1].0 - base, pair[1].1)
        })
        .collect::<Vec<_>>();
    observed.sort_unstable();
    assert_eq!(observed, nodes);
    let mut resident = vec![0; base.to_usize().unwrap()];
    resident.extend_from_slice(&bytes);
    assert_eq!(
        collect_symbol_table_nodes(
            PhysicalBytes::new(
                &resident,
                AddressMap::from_effective_base(BaseAddress::new(base))
            ),
            RelativeAddress::ZERO,
            FormatWidths::from_sizes(8, 8).unwrap(),
        ),
        expected,
    );
}

#[rstest]
#[case::short_header(7, 24, btree_v1::NodeType::GROUP)]
#[case::short_header_before_node_type(7, 24, btree_v1::NodeType::CHUNK)]
#[case::short_body(47, 48, btree_v1::NodeType::GROUP)]
fn collect_preserves_physical_eof_coordinates(
    #[case] available: usize,
    #[case] required: usize,
    #[case] node_type: btree_v1::NodeType,
    #[values(0, 512)] base: usize,
) {
    let mut image = vec![0; base];
    let node = btree_v1::node_with_group_keys(node_type, 0, &[0, 1], &[0x100], WIDTHS);
    assert_eq!(node.len(), 48);
    image.extend_from_slice(&node[..available]);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base.to_u64()));
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    assert_eq!(
        collect_symbol_table_nodes(
            PhysicalBytes::new(&image, addresses),
            RelativeAddress::ZERO,
            widths
        )
        .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: base + required,
            available: image.len()
        },
    );
    let stored =
        PhysicalView::with_format(image.as_slice(), ImageFormat::new(widths, addresses)).stored();
    assert_eq!(
        collect_symbol_table_nodes_from_source(&stored, RelativeAddress::ZERO, widths).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: (base + required).to_u64(),
            available: image.len().to_u64(),
        },
    );
}

#[test]
fn collect_preserves_address_overflow() {
    let addresses = AddressMap::from_effective_base(BaseAddress::new(512));
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let stored = PhysicalView::with_format(&[][..], ImageFormat::new(widths, addresses)).stored();
    let expected = FormatError::OffsetOverflow {
        offset: u64::MAX - 1,
        length: 512,
    };
    assert_eq!(
        collect_symbol_table_nodes(
            PhysicalBytes::new(&[], addresses),
            RelativeAddress::new(u64::MAX - 1),
            widths
        )
        .unwrap_err(),
        expected,
    );
    assert_eq!(
        collect_symbol_table_nodes_from_source(&stored, RelativeAddress::new(u64::MAX - 1), widths)
            .unwrap_err(),
        expected,
    );
}

const WIDTHS: Widths = Widths::EIGHT;

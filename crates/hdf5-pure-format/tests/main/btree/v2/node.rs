use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, StoredAddress};
use hdf5_pure_format::__private::{
    BTREE_V2_LINK_NAME, BTreeV2CollectionRoot, BTreeV2Header, BTreeV2Layout, BTreeV2NodeView,
    DecodeFrame, FormatWidths,
};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::widths::Widths;

#[rstest]
fn decode_frame_reads_leaf_node_records_and_returns_no_children(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let header = parse_header(
        btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 0x200, 2),
        offset_width,
    );
    let layout = BTreeV2Layout::new(&header, offset_width).unwrap();
    let root = layout.root().unwrap();
    let bytes = btree_v2::leaf(BTREE_V2_LINK_NAME, &[vec![0x11; 11], vec![0x22; 11]]);
    assert_eq!(root.encoded_len().unwrap(), bytes.len());

    let view = BTreeV2NodeView::decode_frame(&bytes, root).unwrap();
    assert_eq!(view.record_count(), 2);
    assert_eq!(view.record(0).unwrap(), &[0x11; 11]);
    assert_eq!(view.record(1).unwrap(), &[0x22; 11]);
    assert_eq!(view.record(0).unwrap().as_ptr(), bytes[6..].as_ptr());
    assert_eq!(
        view.record(2).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(view.child(0).unwrap(), None);
}

#[rstest]
#[case::two_byte_addresses(OffsetWidth::Two, 512, 1, 2)]
#[case::four_byte_addresses(OffsetWidth::Four, 4096, 2, 3)]
#[case::eight_byte_addresses(OffsetWidth::Eight, 512, 1, 2)]
fn decode_frame_reads_internal_node_records_and_children(
    #[case] offset_width: OffsetWidth,
    #[case] node_size: u32,
    #[case] records_width: usize,
    #[case] subtree_width: usize,
) {
    let wire_widths = Widths::new(usize::from(offset_width.get()), 8);
    let header = parse_header(
        btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 0x200, 1)
            .node_size(node_size)
            .depth(2)
            .total_records(7),
        offset_width,
    );
    let layout = BTreeV2Layout::new(&header, offset_width).unwrap();
    let root = layout.root().unwrap();
    let children = [0x400, 0x800].map(|address| btree_v2::Child {
        address,
        records: 1,
        records_width,
        subtree: Some(btree_v2::Subtree {
            records: 3,
            width: subtree_width,
        }),
    });
    let bytes = btree_v2::internal(
        BTREE_V2_LINK_NAME,
        &[vec![0x7a; 11]],
        &children,
        wire_widths,
    );
    assert_eq!(root.encoded_len().unwrap(), bytes.len());

    let view = BTreeV2NodeView::decode_frame(&bytes, root).unwrap();
    assert_eq!(view.record_count(), 1);
    assert_eq!(view.record(0).unwrap(), &[0x7a; 11]);
    assert_eq!(view.record(0).unwrap().as_ptr(), bytes[6..].as_ptr());

    let first = view.child(0).unwrap().unwrap();
    assert_eq!(first.address(), StoredAddress::new(0x400));
    assert_eq!(first.total_records(), 3);
    let second = view.child(1).unwrap().unwrap();
    assert_eq!(second.address(), StoredAddress::new(0x800));
    assert_eq!(second.total_records(), 3);
    assert_eq!(
        view.child(2).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
}

#[rstest]
#[case::leaf(NodeKind::Leaf)]
#[case::internal(NodeKind::Internal)]
fn decode_frame_rejects_truncated_and_overlong_node_frames(#[case] kind: NodeKind) {
    let header = kind.header();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let root = layout.root().unwrap();
    let bytes = kind.bytes();
    let encoded_len = root.encoded_len().unwrap();
    assert_eq!(bytes.len(), encoded_len);

    for available in 0..encoded_len {
        let Err(error) = BTreeV2NodeView::decode_frame(&bytes[..available], root) else {
            panic!("expected truncated node frame at {available} bytes");
        };
        assert_eq!(
            error,
            FormatError::UnexpectedEof {
                expected: encoded_len,
                available,
            }
        );
    }

    let mut with_one_trailing = bytes.clone();
    with_one_trailing.push(0x00);
    let Err(error) = BTreeV2NodeView::decode_frame(&with_one_trailing, root) else {
        panic!("expected trailing metadata bytes");
    };
    assert_eq!(
        error,
        FormatError::TrailingMetadataBytes {
            consumed: encoded_len,
            frame_len: encoded_len + 1,
        }
    );

    let mut with_allocation_slack = bytes;
    with_allocation_slack.resize(512, 0xff);
    let Err(error) = BTreeV2NodeView::decode_frame(&with_allocation_slack, root) else {
        panic!("expected allocation slack to be rejected by decode_frame");
    };
    assert_eq!(
        error,
        FormatError::TrailingMetadataBytes {
            consumed: encoded_len,
            frame_len: 512,
        }
    );
}

#[rstest]
#[case::corrupted_signature(0, b'X', FormatError::InvalidBTreeV2Signature)]
#[case::invalid_version(4, 1, FormatError::InvalidBTreeV2Version(1))]
#[case::mismatched_tree_type(5, 8, FormatError::InvalidBTreeNodeType(8))]
fn decode_frame_rejects_invalid_node_prefix_fields(
    #[values(NodeKind::Leaf, NodeKind::Internal)] kind: NodeKind,
    #[case] index: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
) {
    let header = kind.header();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let root = layout.root().unwrap();
    let mut bytes = kind.bytes();
    bytes[index] = value;

    let Err(error) = BTreeV2NodeView::decode_frame(&bytes, root) else {
        panic!("expected invalid node prefix");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::leaf_with_internal_signature(NodeKind::Leaf, b"BTIN")]
#[case::internal_with_leaf_signature(NodeKind::Internal, b"BTLF")]
fn decode_frame_rejects_swapped_leaf_and_internal_signatures(
    #[case] kind: NodeKind,
    #[case] wrong_signature: &[u8; 4],
) {
    let header = kind.header();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let root = layout.root().unwrap();
    let mut bytes = kind.bytes();
    bytes[..4].copy_from_slice(wrong_signature);

    let Err(error) = BTreeV2NodeView::decode_frame(&bytes, root) else {
        panic!("expected invalid node signature");
    };
    assert_eq!(error, FormatError::InvalidBTreeV2Signature);
}

#[rstest]
#[case::leaf(NodeKind::Leaf)]
#[case::internal(NodeKind::Internal)]
fn decode_frame_checks_node_checksum_only_when_enabled(#[case] kind: NodeKind) {
    let header = kind.header();
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let root = layout.root().unwrap();
    let mut bytes = kind.bytes();
    let checksum_at = bytes.len() - 4;
    let stored = u32::from_le_bytes(bytes[checksum_at..].try_into().unwrap());
    bytes[6] ^= 1;
    let computed = checksum::lookup3(&bytes[..checksum_at]);

    let result = BTreeV2NodeView::decode_frame(&bytes, root);
    if cfg!(feature = "checksum") {
        let Err(error) = result else {
            panic!("expected checksum mismatch");
        };
        assert_eq!(
            error,
            FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            }
        );
    } else {
        let view = result.unwrap();
        assert_eq!(view.record_count(), 1);
    }
}

#[test]
fn decode_frame_accepts_legacy_empty_collection_root() {
    let header = parse_header(
        btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 0x200, 0),
        OffsetWidth::Eight,
    );
    let layout = BTreeV2Layout::for_collection(&header, OffsetWidth::Eight).unwrap();
    assert!(matches!(
        layout.collection_root(),
        BTreeV2CollectionRoot::LegacyEmpty
    ));
    let root = layout.root().unwrap();
    let bytes = btree_v2::leaf(BTREE_V2_LINK_NAME, &[]);
    assert_eq!(root.encoded_len().unwrap(), bytes.len());

    let view = BTreeV2NodeView::decode_frame(&bytes, root).unwrap();
    assert_eq!(view.record_count(), 0);
    assert_eq!(view.child(0).unwrap(), None);
}

#[derive(Clone, Copy)]
enum NodeKind {
    Internal,
    Leaf,
}

impl NodeKind {
    fn header(self) -> BTreeV2Header {
        let (depth, total) = match self {
            Self::Internal => (1, 3),
            Self::Leaf => (0, 1),
        };
        parse_header(
            btree_v2::Header::new(BTREE_V2_LINK_NAME, 11, 0x200, 1)
                .depth(depth)
                .total_records(total),
            OffsetWidth::Eight,
        )
    }

    fn bytes(self) -> Vec<u8> {
        let records = [vec![0x5a; 11]];
        match self {
            Self::Internal => btree_v2::internal(
                BTREE_V2_LINK_NAME,
                &records,
                &[0x400, 0x800].map(|address| btree_v2::Child {
                    address,
                    records: 1,
                    records_width: 1,
                    subtree: None,
                }),
                Widths::EIGHT,
            ),
            Self::Leaf => btree_v2::leaf(BTREE_V2_LINK_NAME, &records),
        }
    }
}

fn parse_header(builder: btree_v2::Header, offset_width: OffsetWidth) -> BTreeV2Header {
    let wire_widths = Widths::new(usize::from(offset_width.get()), 8);
    let format_widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };
    BTreeV2Header::decode_frame(&builder.build(wire_widths), format_widths).unwrap()
}

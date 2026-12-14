use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    BTreeV1ChunkNode, BTreeV1ChunkNodeContext, BTreeV1Node, BTreeV1NodeHeader, BTreeV1NodeType,
    DecodeFrame, DecodePrefix, FormatWidths, Narrow,
};
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::widths::Widths;

fn widths(offsets: OffsetWidth, lengths: LengthWidth) -> (Widths, FormatWidths) {
    (
        Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
        FormatWidths { offsets, lengths },
    )
}

fn push_address(out: &mut Vec<u8>, address: Option<RelativeAddress>, offset_width: OffsetWidth) {
    let raw = match address {
        Some(address) => address.get(),
        None => RelativeAddress::undefined(offset_width).get(),
    };
    match offset_width {
        OffsetWidth::Two => out.extend_from_slice(&u16::try_from(raw).unwrap().to_le_bytes()),
        OffsetWidth::Four => out.extend_from_slice(&u32::try_from(raw).unwrap().to_le_bytes()),
        OffsetWidth::Eight => out.extend_from_slice(&raw.to_le_bytes()),
    }
}

fn header_bytes(
    node_type: u8,
    node_level: u8,
    entries_used: u16,
    left_sibling: Option<RelativeAddress>,
    right_sibling: Option<RelativeAddress>,
    offset_width: OffsetWidth,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(BTreeV1NodeHeader::encoded_len(offset_width));
    out.extend_from_slice(btree_v1::SIGNATURE);
    out.push(node_type);
    out.push(node_level);
    out.extend_from_slice(&entries_used.to_le_bytes());
    push_address(&mut out, left_sibling, offset_width);
    push_address(&mut out, right_sibling, offset_width);
    out
}

fn sample_siblings(offset_width: OffsetWidth) -> (RelativeAddress, RelativeAddress) {
    match offset_width {
        OffsetWidth::Two => (RelativeAddress::new(0x0120), RelativeAddress::new(0x0340)),
        OffsetWidth::Four => (
            RelativeAddress::new(0x0012_3400),
            RelativeAddress::new(0x0056_7800),
        ),
        OffsetWidth::Eight => (
            RelativeAddress::new(0x0102_0304_0506_0700),
            RelativeAddress::new(0x0807_0605_0403_0200),
        ),
    }
}

#[rstest]
#[case::group(BTreeV1NodeType::Group, 0)]
#[case::chunk(BTreeV1NodeType::Chunk, 1)]
fn header_decodes_prefix_and_frame_across_widths_and_siblings(
    #[case] expected_type: BTreeV1NodeType,
    #[case] raw_type: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let (left, right) = sample_siblings(offset_width);
    let expected_len = BTreeV1NodeHeader::encoded_len(offset_width);

    for (left_sibling, right_sibling) in [(Some(left), Some(right)), (None, None)] {
        let bytes = header_bytes(raw_type, 2, 7, left_sibling, right_sibling, offset_width);
        assert_eq!(bytes.len(), expected_len);
        let mut with_trailing = bytes.clone();
        with_trailing.extend_from_slice(&[0xaa, 0xbb, 0xcc]);

        let parsed = BTreeV1NodeHeader::decode_prefix(&with_trailing, offset_width).unwrap();
        assert_eq!(parsed.consumed(), expected_len);
        let header = parsed.into_value();
        assert_eq!(header.node_type(), expected_type);
        assert_eq!(header.node_level(), 2);
        assert_eq!(header.entries_used(), 7);
        assert_eq!(header.left_sibling(), left_sibling);
        assert_eq!(header.right_sibling(), right_sibling);

        assert_eq!(
            BTreeV1NodeHeader::decode_frame(&bytes, offset_width).unwrap(),
            header,
        );
        assert_eq!(
            BTreeV1NodeHeader::decode_frame(&with_trailing, offset_width).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: expected_len,
                frame_len: expected_len + 3,
            },
        );
    }
}

#[rstest]
#[case::valid_header(false, 0, None)]
#[case::bad_signature(true, 99, Some(FormatError::InvalidBTreeSignature))]
#[case::unknown_node_type(false, 2, Some(FormatError::InvalidBTreeNodeType(2)))]
fn header_acquires_full_header_before_checking_signature_and_node_type(
    #[case] corrupt_signature: bool,
    #[case] raw_type: u8,
    #[case] full_error: Option<FormatError>,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let expected_len = BTreeV1NodeHeader::encoded_len(offset_width);
    let mut bytes = header_bytes(raw_type, 0, 1, None, None, offset_width);
    if corrupt_signature {
        bytes[0] = b'X';
    }

    for available in 0..expected_len {
        let error = FormatError::UnexpectedEof {
            expected: expected_len,
            available,
        };
        assert_eq!(
            BTreeV1NodeHeader::decode_prefix(&bytes[..available], offset_width).unwrap_err(),
            error,
        );
        assert_eq!(
            BTreeV1NodeHeader::decode_frame(&bytes[..available], offset_width).unwrap_err(),
            error,
        );
    }

    if let Some(expected_error) = full_error {
        assert_eq!(
            BTreeV1NodeHeader::decode_prefix(&bytes, offset_width).unwrap_err(),
            expected_error,
        );
        assert_eq!(
            BTreeV1NodeHeader::decode_frame(&bytes, offset_width).unwrap_err(),
            expected_error,
        );
    }
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn group_node_decodes_prefix_and_frame_across_widths_with_trailing_bytes(
    #[case] offset_width: OffsetWidth,
    #[case] length_width: LengthWidth,
) {
    let (raw_widths, format_widths) = widths(offset_width, length_width);
    let header_len = BTreeV1NodeHeader::encoded_len(offset_width);
    let key_len = usize::from(length_width.get());
    let child_len = usize::from(offset_width.get());

    for (keys, children, level) in [
        (vec![0u64], vec![], 0u8),
        (vec![0u64, 12, 24], vec![0x100u64, 0x200], 1u8),
    ] {
        let mut node_bytes = btree_v1::node_with_group_keys(
            btree_v1::NodeType::GROUP,
            level,
            &keys,
            &children,
            raw_widths,
        );
        let (left, right) = sample_siblings(offset_width);
        let sibling_header = header_bytes(
            btree_v1::NodeType::GROUP.0,
            level,
            u16::try_from(children.len()).unwrap(),
            Some(left),
            Some(right),
            offset_width,
        );
        node_bytes[..header_len].copy_from_slice(&sibling_header);

        let expected_len = header_len + children.len() * (key_len + child_len) + key_len;
        assert_eq!(node_bytes.len(), expected_len);

        let mut with_trailing = node_bytes.clone();
        with_trailing.extend_from_slice(&[0x55; 16]);

        let expected = BTreeV1Node {
            node_level: level,
            entries_used: u16::try_from(children.len()).unwrap(),
            left_sibling: Some(left),
            right_sibling: Some(right),
            keys,
            children: children.into_iter().map(RelativeAddress::new).collect(),
        };

        let parsed = BTreeV1Node::decode_prefix(&with_trailing, format_widths).unwrap();
        assert_eq!(parsed.consumed(), expected_len);
        assert_eq!(parsed.into_value(), expected);

        assert_eq!(
            BTreeV1Node::decode_frame(&node_bytes, format_widths).unwrap(),
            expected,
        );
        assert_eq!(
            BTreeV1Node::decode_frame(&with_trailing, format_widths).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: expected_len,
                frame_len: with_trailing.len(),
            },
        );
    }
}

#[rstest]
#[case::chunk_node(1)]
#[case::unknown_node(2)]
fn group_node_rejects_wrong_and_unknown_node_type_before_reading_keys(
    #[case] raw_type: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let format_widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };
    let header_only = header_bytes(raw_type, 0, 5, None, None, offset_width);
    let expected = FormatError::InvalidBTreeNodeType(raw_type);

    assert_eq!(
        BTreeV1Node::decode_prefix(&header_only, format_widths).unwrap_err(),
        expected,
    );
    assert_eq!(
        BTreeV1Node::decode_frame(&header_only, format_widths).unwrap_err(),
        expected,
    );
    assert_eq!(
        BTreeV1Node::parse_at(&header_only, 0, format_widths).unwrap_err(),
        expected,
    );
    assert_eq!(
        BTreeV1Node::parse_from_source(
            header_only.as_slice(),
            hdf5_pure_core::PhysicalAddress::new(0),
            format_widths,
        )
        .unwrap_err(),
        expected,
    );
}

#[rstest]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
fn group_node_rejects_truncated_header_and_body(
    #[case] offset_width: OffsetWidth,
    #[case] length_width: LengthWidth,
) {
    let (raw_widths, format_widths) = widths(offset_width, length_width);
    let header_len = BTreeV1NodeHeader::encoded_len(offset_width);
    let node_bytes = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, 10],
        &[0x100],
        raw_widths,
    );

    for available in 0..header_len {
        let error = FormatError::UnexpectedEof {
            expected: header_len,
            available,
        };
        assert_eq!(
            BTreeV1Node::decode_prefix(&node_bytes[..available], format_widths).unwrap_err(),
            error,
        );
        assert_eq!(
            BTreeV1Node::decode_frame(&node_bytes[..available], format_widths).unwrap_err(),
            error,
        );
    }

    for available in header_len..node_bytes.len() {
        let error = FormatError::UnexpectedEof {
            expected: node_bytes.len(),
            available,
        };
        assert_eq!(
            BTreeV1Node::decode_prefix(&node_bytes[..available], format_widths).unwrap_err(),
            error,
        );
        assert_eq!(
            BTreeV1Node::decode_frame(&node_bytes[..available], format_widths).unwrap_err(),
            error,
        );
    }
}

#[test]
fn group_node_rejects_bad_signature_before_node_type() {
    let format_widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let mut header_only = header_bytes(1, 0, 2, None, None, OffsetWidth::Eight);
    header_only[0] = b'X';

    assert_eq!(
        BTreeV1Node::decode_prefix(&header_only, format_widths).unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
    assert_eq!(
        BTreeV1Node::decode_frame(&header_only, format_widths).unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
}

#[rstest]
#[case::leaf(0)]
#[case::internal(1)]
fn chunk_node_decodes_prefix_and_frame_across_widths_with_trailing_bytes(
    #[case] level: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let (raw_widths, _) = widths(offset_width, LengthWidth::Eight);
    let context = BTreeV1ChunkNodeContext::new(offset_width, 2).unwrap();
    assert_eq!(context.offset_width(), offset_width);
    assert_eq!(context.ndims(), 2);

    let keys = [
        btree_v1::chunk_key(160, 0, &[0, 0]),
        btree_v1::chunk_key(96, 2, &[20, 0]),
        btree_v1::chunk_key(0, 0, &[40, 0]),
    ];
    let node_bytes = btree_v1::node(
        btree_v1::NodeType::CHUNK,
        level,
        &keys,
        &[0x1000, 0x2000],
        raw_widths,
    );
    let mut with_trailing = node_bytes.clone();
    with_trailing.extend_from_slice(&[0x77; 24]);

    let parsed = BTreeV1ChunkNode::decode_prefix(&with_trailing, context).unwrap();
    assert_eq!(parsed.consumed(), node_bytes.len());
    let node = parsed.into_value();
    assert_eq!(node.node_level(), level);
    assert_eq!(node.entries_used(), 2);
    assert_eq!(node.stored_len(), node_bytes.len());

    let exact = BTreeV1ChunkNode::decode_frame(&node_bytes, context).unwrap();
    assert_eq!(exact, node);

    assert_eq!(
        BTreeV1ChunkNode::decode_frame(&with_trailing, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: node_bytes.len(),
            frame_len: with_trailing.len(),
        },
    );
}

#[rstest]
#[case::group_node(0)]
#[case::unknown_node(3)]
fn chunk_node_rejects_wrong_and_unknown_node_type_before_reading_keys(
    #[case] raw_type: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let context = BTreeV1ChunkNodeContext::new(offset_width, 2).unwrap();
    let header_only = header_bytes(raw_type, 0, 4, None, None, offset_width);
    let expected = FormatError::InvalidBTreeNodeType(raw_type);

    assert_eq!(
        BTreeV1ChunkNode::decode_prefix(&header_only, context).unwrap_err(),
        expected,
    );
    assert_eq!(
        BTreeV1ChunkNode::decode_frame(&header_only, context).unwrap_err(),
        expected,
    );
}

#[rstest]
fn chunk_node_rejects_truncated_header_and_body(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
) {
    let (raw_widths, _) = widths(offset_width, LengthWidth::Eight);
    let header_len = BTreeV1NodeHeader::encoded_len(offset_width);
    let context = BTreeV1ChunkNodeContext::new(offset_width, 2).unwrap();
    let node_bytes = btree_v1::node(
        btree_v1::NodeType::CHUNK,
        0,
        &[
            btree_v1::chunk_key(160, 0, &[0, 0]),
            btree_v1::chunk_key(0, 0, &[20, 0]),
        ],
        &[0x1000],
        raw_widths,
    );

    for available in 0..header_len {
        let error = FormatError::UnexpectedEof {
            expected: header_len,
            available,
        };
        assert_eq!(
            BTreeV1ChunkNode::decode_prefix(&node_bytes[..available], context).unwrap_err(),
            error,
        );
        assert_eq!(
            BTreeV1ChunkNode::decode_frame(&node_bytes[..available], context).unwrap_err(),
            error,
        );
    }

    for available in header_len..node_bytes.len() {
        let error = FormatError::UnexpectedEof {
            expected: node_bytes.len(),
            available,
        };
        assert_eq!(
            BTreeV1ChunkNode::decode_prefix(&node_bytes[..available], context).unwrap_err(),
            error,
        );
        assert_eq!(
            BTreeV1ChunkNode::decode_frame(&node_bytes[..available], context).unwrap_err(),
            error,
        );
    }
}

#[test]
fn chunk_node_rejects_bad_signature_before_node_type() {
    let context = BTreeV1ChunkNodeContext::new(OffsetWidth::Eight, 2).unwrap();
    let mut header_only = header_bytes(0, 0, 2, None, None, OffsetWidth::Eight);
    header_only[0] = b'X';

    assert_eq!(
        BTreeV1ChunkNode::decode_prefix(&header_only, context).unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
    assert_eq!(
        BTreeV1ChunkNode::decode_frame(&header_only, context).unwrap_err(),
        FormatError::InvalidBTreeSignature,
    );
}

#[test]
fn chunk_node_context_and_decode_reject_size_overflow() {
    assert_eq!(
        BTreeV1ChunkNodeContext::new(OffsetWidth::Eight, usize::MAX).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: usize::MAX.to_u64(),
            length: 8,
        },
    );
    assert_eq!(
        BTreeV1ChunkNodeContext::new(OffsetWidth::Eight, usize::MAX / 8 - 1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: (usize::MAX - 7).to_u64(),
            length: 8,
        },
    );

    let ndims = usize::MAX / 16;
    let context = BTreeV1ChunkNodeContext::new(OffsetWidth::Eight, ndims).unwrap();
    let entry_len = ndims * 8 + 8 + 8;
    let header_only = header_bytes(1, 0, 2, None, None, OffsetWidth::Eight);
    let expected = FormatError::OffsetOverflow {
        offset: 2,
        length: entry_len.to_u64(),
    };

    assert_eq!(
        BTreeV1ChunkNode::decode_prefix(&header_only, context).unwrap_err(),
        expected,
    );
    assert_eq!(
        BTreeV1ChunkNode::decode_frame(&header_only, context).unwrap_err(),
        expected,
    );
}

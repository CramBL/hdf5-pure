use std::collections::BTreeMap;

use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    self as format, BTREE_V2_LINK_NAME, BTreeV2Header, BTreeV2Layout, BTreeV2NodeView, BTreeV2Plan,
    BTreeV2WriteDialect, DecodeFrame, Encode, FormatWidths,
};
use rstest::rstest;

#[rstest]
fn header_encoding_writes_bounded_checksummed_frame_and_roundtrips(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let plan = BTreeV2Plan::new(BTREE_V2_LINK_NAME, 3, 11, 512, offsets).unwrap();
    let root_address = RelativeAddress::new(0x0400);
    let placement = plan.place(&[root_address]).unwrap();
    let header_encoding = placement.header_encoding(lengths).unwrap();
    let expected_len = format::btree_v2_header_size(offsets, lengths);
    assert_eq!(header_encoding.encoded_len(), expected_len);

    let mut short = vec![0xA5; expected_len - 1];
    assert_eq!(
        FormatError::from(header_encoding.encode_into(&mut short).unwrap_err()),
        FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xA5));

    let mut output = vec![0xA5; expected_len + 4];
    let written = header_encoding.encode_into(&mut output).unwrap();
    assert_eq!(written, expected_len);
    assert_eq!(&output[written..], &[0xA5; 4]);
    assert_eq!(
        &output[..written],
        placement.serialize_header(lengths).unwrap()
    );
    assert_eq!(
        &output[written - 4..written],
        &format::jenkins_lookup3(&output[..written - 4]).to_le_bytes()
    );

    let decoded =
        BTreeV2Header::decode_frame(&output[..written], FormatWidths { offsets, lengths }).unwrap();
    assert_eq!(
        decoded,
        BTreeV2Header {
            tree_type: BTREE_V2_LINK_NAME,
            node_size: 512,
            record_size: 11,
            depth: 0,
            root_node_address: root_address,
            num_records_in_root: 3,
            total_records: 3,
        }
    );
}

#[rstest]
fn empty_tree_header_encoding_writes_undefined_root_address(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let plan = BTreeV2Plan::new_with_undefined_empty_root(
        BTreeV2WriteDialect::Libhdf5Global,
        BTREE_V2_LINK_NAME,
        0,
        11,
        512,
        offsets,
    )
    .unwrap();
    let placement = plan.place(&[]).unwrap();
    let header_encoding = placement.header_encoding(LengthWidth::Eight).unwrap();
    let expected_len = format::btree_v2_header_size(offsets, LengthWidth::Eight);
    assert_eq!(header_encoding.encoded_len(), expected_len);

    let mut output = vec![0xA5; expected_len];
    let written = header_encoding.encode_into(&mut output).unwrap();
    assert_eq!(written, expected_len);
    let decoded = BTreeV2Header::decode_frame(
        &output,
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(
        decoded.root_node_address,
        RelativeAddress::undefined(offsets)
    );
    assert_eq!(decoded.num_records_in_root, 0);
    assert_eq!(decoded.total_records, 0);
}

#[rstest]
#[case::leaf_two(OffsetWidth::Two, 2)]
#[case::internal_two(OffsetWidth::Two, 50)]
#[case::internal_four(OffsetWidth::Four, 50)]
#[case::internal_eight(OffsetWidth::Eight, 50)]
fn node_encoding_writes_bounded_checksummed_zero_filled_nodes_and_roundtrips(
    #[case] offsets: OffsetWidth,
    #[case] record_count: usize,
) {
    const NODE_SIZE: u32 = 512;
    const RECORD_SIZE: u16 = 11;

    let plan = BTreeV2Plan::new(
        BTREE_V2_LINK_NAME,
        record_count,
        RECORD_SIZE,
        NODE_SIZE,
        offsets,
    )
    .unwrap();
    let addresses: Vec<RelativeAddress> = (0..plan.block_lengths().len())
        .map(|index| RelativeAddress::new(0x0400 + (index as u64 + 1) * u64::from(NODE_SIZE)))
        .collect();
    let placement = plan.place(&addresses).unwrap();
    let records: Vec<u8> = (0..record_count * usize::from(RECORD_SIZE))
        .map(|index| (index % 251) as u8)
        .collect();

    let serialized: Vec<(RelativeAddress, Vec<u8>)> = placement
        .serialize_nodes(&records)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    let mut encoded_by_address = BTreeMap::new();
    for ((address, node_encoding), (expected_address, expected_bytes)) in placement
        .node_encodings(&records)
        .unwrap()
        .zip(serialized.iter())
    {
        assert_eq!(address, *expected_address);
        assert_eq!(node_encoding.encoded_len(), NODE_SIZE as usize);

        let mut short = vec![0xA5; NODE_SIZE as usize - 1];
        assert_eq!(
            FormatError::from(node_encoding.encode_into(&mut short).unwrap_err()),
            FormatError::UnexpectedEof {
                expected: NODE_SIZE as usize,
                available: NODE_SIZE as usize - 1,
            }
        );
        assert!(short.iter().all(|&byte| byte == 0xA5));

        let mut output = vec![0xA5; NODE_SIZE as usize + 4];
        let written = node_encoding.encode_into(&mut output).unwrap();
        assert_eq!(written, NODE_SIZE as usize);
        assert_eq!(&output[written..], &[0xA5; 4]);
        assert_eq!(&output[..written], expected_bytes.as_slice());

        encoded_by_address.insert(address.get(), output[..written].to_vec());
    }

    let header_bytes = placement.serialize_header(LengthWidth::Eight).unwrap();
    let header = BTreeV2Header::decode_frame(
        &header_bytes,
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    let layout = BTreeV2Layout::new(&header, offsets).unwrap();
    let mut visited = Vec::new();
    let mut stack = vec![layout.root().unwrap()];
    while let Some(node) = stack.pop() {
        let bytes = &encoded_by_address[&node.address().get()];
        let used_len = node.encoded_len().unwrap();
        assert!(used_len < NODE_SIZE as usize);
        assert_eq!(
            &bytes[used_len - 4..used_len],
            &format::jenkins_lookup3(&bytes[..used_len - 4]).to_le_bytes()
        );
        assert!(bytes[used_len..].iter().all(|&byte| byte == 0));

        let view = BTreeV2NodeView::decode_frame(&bytes[..used_len], node).unwrap();
        for index in 0..=view.record_count() {
            if let Some(child) = view.child(index).unwrap() {
                stack.push(child);
            }
        }
        visited.push(view.record_count());
    }
    assert_eq!(visited.len(), addresses.len());
    assert_eq!(visited.into_iter().sum::<usize>(), record_count);
}

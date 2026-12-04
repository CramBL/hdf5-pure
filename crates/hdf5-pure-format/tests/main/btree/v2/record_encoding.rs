use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::AttributeCreationOrderRecord;
use hdf5_pure_format::__private::AttributeNameRecord;
use hdf5_pure_format::__private::AttributeRecord;
use hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_CREATION_ORDER;
use hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_NAME;
use hdf5_pure_format::__private::BTREE_V2_LINK_CREATION_ORDER;
use hdf5_pure_format::__private::BTREE_V2_LINK_NAME;
use hdf5_pure_format::__private::BTreeV2LinkRecord;
use hdf5_pure_format::__private::BTreeV2LinkRecordContext;
use hdf5_pure_format::__private::BTreeV2Record;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::DenseAttributeRecord;
use hdf5_pure_format::__private::DenseAttributeRecordContext;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::HugeObjectRecord;
use hdf5_pure_format::__private::LinkIndexRecord;
use hdf5_pure_format::__private::MessageFlags;
use rstest::rstest;

#[rstest]
#[case::address_two(OffsetWidth::Two, LengthWidth::Eight, 65_536, 17, 3, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
#[case::address_four(OffsetWidth::Four, LengthWidth::Eight, 0x1_0000_0000, 17, 3, FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 })]
#[case::undefined_two(OffsetWidth::Two, LengthWidth::Eight, 65_535, 17, 3, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
#[case::undefined_four(OffsetWidth::Four, LengthWidth::Eight, 0xFFFF_FFFF, 17, 3, FormatError::DefinedAddressIsUndefined { address: 0xFFFF_FFFF, offset_size: 4 })]
#[case::undefined_eight(OffsetWidth::Eight, LengthWidth::Eight, u64::MAX, 17, 3, FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 })]
#[case::length_two(OffsetWidth::Eight, LengthWidth::Two, 1024, 65_536, 3, FormatError::LengthTooLarge { length: 65_536, length_size: 2 })]
#[case::length_four(OffsetWidth::Eight, LengthWidth::Four, 1024, 0x1_0000_0000, 3, FormatError::LengthTooLarge { length: 0x1_0000_0000, length_size: 4 })]
#[case::id_two(OffsetWidth::Eight, LengthWidth::Two, 1024, 17, 65_536, FormatError::LengthTooLarge { length: 65_536, length_size: 2 })]
#[case::id_four(OffsetWidth::Eight, LengthWidth::Four, 1024, 17, 0x1_0000_0000, FormatError::LengthTooLarge { length: 0x1_0000_0000, length_size: 4 })]
fn huge_record_rejection_preserves_the_destination(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] address: u64,
    #[case] length: u64,
    #[case] id: u64,
    #[case] expected: FormatError,
) {
    let record = HugeObjectRecord {
        address: StoredAddress::new(address),
        length,
        id,
    };
    let mut bytes = vec![0xAB, 0xCD];
    assert_eq!(
        record.encode(&mut bytes, offsets, lengths).unwrap_err(),
        expected
    );
    assert_eq!(bytes, [0xAB, 0xCD]);
}

#[rstest]
#[case::address_limit(true)]
#[case::length_and_id_limit(false)]
fn huge_records_preserve_each_representable_field(
    #[case] address_limit: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let maximum_length = u64::MAX >> (64 - 8 * lengths.get());
    let record = HugeObjectRecord {
        address: StoredAddress::new(if address_limit {
            StoredAddress::undefined(offsets).get() - 1
        } else {
            0
        }),
        length: if address_limit { 1 } else { maximum_length },
        id: maximum_length,
    };
    let mut bytes = vec![0xAB, 0xCD];
    record.encode(&mut bytes, offsets, lengths).unwrap();
    let mut expected = vec![0xAB, 0xCD];
    expected.extend_from_slice(&record.address.get().to_le_bytes()[..usize::from(offsets.get())]);
    expected.extend_from_slice(&record.length.to_le_bytes()[..usize::from(lengths.get())]);
    expected.extend_from_slice(&record.id.to_le_bytes()[..usize::from(lengths.get())]);
    assert_eq!(bytes, expected);
    assert_eq!(
        BTreeV2Record {
            data: bytes[2..].to_vec()
        }
        .huge_object(offsets, lengths)
        .unwrap(),
        record
    );
}

#[test]
fn attribute_name_record_encodes_bounded_frame_and_roundtrips() {
    let heap_id = [1, 2, 3, 4, 5, 6, 7, 8];
    let flags = MessageFlags::SHARED;
    let creation_order = 0x0A0B_0C0D;
    let name_hash = 0x1122_3344;
    let record = AttributeNameRecord::new(&heap_id, flags, creation_order, name_hash).unwrap();
    let expected_len = usize::from(AttributeRecord::name_record_size(8));
    assert_eq!(record.encoded_len(), expected_len);

    let mut short = vec![0xA5; expected_len - 1];
    assert_eq!(
        FormatError::from(record.encode_into(&mut short).unwrap_err()),
        FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xA5));

    let mut output = vec![0xA5; expected_len + 3];
    let written = record.encode_into(&mut output).unwrap();
    assert_eq!(written, expected_len);
    assert_eq!(&output[written..], &[0xA5; 3]);
    assert_eq!(
        &output[..written],
        &[
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            flags.get(),
            0x0D,
            0x0C,
            0x0B,
            0x0A,
            0x44,
            0x33,
            0x22,
            0x11,
        ]
    );

    let context = DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_NAME, 8).unwrap();
    let decoded = DenseAttributeRecord::decode_frame(&output[..written], context).unwrap();
    assert_eq!(decoded.flags(), flags);
    assert_eq!(decoded.creation_order(), creation_order);
}

#[test]
fn attribute_creation_order_record_encodes_bounded_frame_and_roundtrips() {
    let heap_id = [9, 8, 7, 6, 5, 4, 3, 2];
    let flags = MessageFlags::CONSTANT;
    let creation_order = 0x0102_0304;
    let record = AttributeCreationOrderRecord::new(&heap_id, flags, creation_order).unwrap();
    let expected_len = usize::from(AttributeRecord::creation_order_record_size(8));
    assert_eq!(record.encoded_len(), expected_len);

    let mut short = vec![0xA5; expected_len - 1];
    assert_eq!(
        FormatError::from(record.encode_into(&mut short).unwrap_err()),
        FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xA5));

    let mut output = vec![0xA5; expected_len + 3];
    let written = record.encode_into(&mut output).unwrap();
    assert_eq!(written, expected_len);
    assert_eq!(&output[written..], &[0xA5; 3]);
    assert_eq!(
        &output[..written],
        &[9, 8, 7, 6, 5, 4, 3, 2, flags.get(), 0x04, 0x03, 0x02, 0x01]
    );

    let context = DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_CREATION_ORDER, 8).unwrap();
    let decoded = DenseAttributeRecord::decode_frame(&output[..written], context).unwrap();
    assert_eq!(decoded.flags(), flags);
    assert_eq!(decoded.creation_order(), creation_order);
}

#[rstest]
#[case::empty_id(0)]
#[case::oversized_name_id(usize::from(u16::MAX) - 8)]
fn attribute_name_record_rejects_invalid_heap_id_lengths(#[case] len: usize) {
    let heap_id = vec![0; len];
    assert_eq!(
        AttributeNameRecord::new(&heap_id, MessageFlags::NONE, 0, 0).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    let mut buf = vec![0xAB, 0xCD];
    assert_eq!(
        AttributeRecord {
            heap_id: &heap_id,
            flags: MessageFlags::NONE,
            creation_order: 0,
        }
        .encode_name_record(&mut buf, 0)
        .unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(buf, [0xAB, 0xCD]);
}

#[rstest]
#[case::empty_id(0)]
#[case::oversized_creation_order_id(usize::from(u16::MAX) - 4)]
fn attribute_creation_order_record_rejects_invalid_heap_id_lengths(#[case] len: usize) {
    let heap_id = vec![0; len];
    assert_eq!(
        AttributeCreationOrderRecord::new(&heap_id, MessageFlags::NONE, 0).unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    let mut buf = vec![0xAB, 0xCD];
    assert_eq!(
        AttributeRecord {
            heap_id: &heap_id,
            flags: MessageFlags::NONE,
            creation_order: 0,
        }
        .encode_creation_order_record(&mut buf)
        .unwrap_err(),
        FormatError::InvalidBTreeV2Signature
    );
    assert_eq!(buf, [0xAB, 0xCD]);
}

#[rstest]
#[case::name_index(BTREE_V2_LINK_NAME, 4)]
#[case::creation_order_index(BTREE_V2_LINK_CREATION_ORDER, 8)]
fn link_index_record_encodes_bounded_frame_and_roundtrips(
    #[case] tree_type: u8,
    #[case] key_len: usize,
) {
    let heap_id = [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70];
    let record = if tree_type == BTREE_V2_LINK_NAME {
        LinkIndexRecord::name(0x1122_3344, &heap_id).unwrap()
    } else {
        LinkIndexRecord::creation_order(0x0102_0304_0506_0708, &heap_id).unwrap()
    };
    let expected_len = key_len + heap_id.len();
    assert_eq!(record.encoded_len(), expected_len);

    let mut short = vec![0xA5; expected_len - 1];
    assert_eq!(
        FormatError::from(record.encode_into(&mut short).unwrap_err()),
        FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xA5));

    let mut output = vec![0xA5; expected_len + 3];
    let written = record.encode_into(&mut output).unwrap();
    assert_eq!(written, expected_len);
    assert_eq!(&output[written..], &[0xA5; 3]);
    let expected_key: &[u8] = if tree_type == BTREE_V2_LINK_NAME {
        &[0x44, 0x33, 0x22, 0x11]
    } else {
        &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
    };
    assert_eq!(&output[..key_len], expected_key);
    assert_eq!(&output[key_len..written], &heap_id);

    let context = BTreeV2LinkRecordContext::new(tree_type, 7).unwrap();
    let decoded = BTreeV2LinkRecord::decode_prefix(&output[..written], context).unwrap();
    assert_eq!(decoded.consumed(), expected_len);
    assert_eq!(decoded.into_value().heap_id(), &heap_id);
}

#[rstest]
#[case::empty_name_id(BTREE_V2_LINK_NAME, 0)]
#[case::oversized_name_id(BTREE_V2_LINK_NAME, usize::from(u16::MAX) - 3)]
#[case::empty_creation_order_id(BTREE_V2_LINK_CREATION_ORDER, 0)]
#[case::oversized_creation_order_id(BTREE_V2_LINK_CREATION_ORDER, usize::from(u16::MAX) - 7)]
fn link_index_record_rejects_invalid_heap_id_lengths(#[case] tree_type: u8, #[case] len: usize) {
    let heap_id = vec![0; len];
    let error = if tree_type == BTREE_V2_LINK_NAME {
        LinkIndexRecord::name(0, &heap_id).unwrap_err()
    } else {
        LinkIndexRecord::creation_order(0, &heap_id).unwrap_err()
    };
    assert_eq!(error, FormatError::InvalidBTreeV2Signature);
}

use hdf5_pure_core::{FormatError, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    self, DecodeFrame as _, DecodePrefix as _, FHEAP_ID_LEN, SharedMessageTableMessage,
    SohmIndexHeader, SohmIndexKind, SohmList, SohmListContext, SohmLocation, SohmRecord, SohmTable,
    SohmTableContext,
};
use rstest::rstest;
use test_util::checksum;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame, FrameSpec};
use test_util::sohm;
use test_util::widths::Widths;
use test_util_io::UnreachableReadAt;

use crate::conformance;

fn widths_for(offset_width: OffsetWidth) -> Widths {
    Widths::new(usize::from(offset_width.get()), 8)
}

fn address_for(offset_width: OffsetWidth, base: u64) -> u64 {
    match offset_width {
        OffsetWidth::Two => base,
        OffsetWidth::Four => 0x0010_0000 + base,
        OffsetWidth::Eight => 0x0102_0304_0000_0000 + base,
    }
}

fn sample_indexes(offset_width: OffsetWidth) -> (Vec<sohm::Index>, Vec<SohmIndexHeader>) {
    let first_index_addr = address_for(offset_width, 0x0240);
    let first_heap_addr = address_for(offset_width, 0x0480);
    let raw = vec![
        sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: (1 << 1) | (1 << 3),
            min_message_size: 250,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            index_address: Some(first_index_addr),
            heap_address: Some(first_heap_addr),
        },
        sohm::Index {
            kind: sohm::Kind::BTREE,
            message_type_flags: 1 << 12,
            min_message_size: 64,
            list_max: 10,
            btree_min: 5,
            message_count: 0,
            index_address: None,
            heap_address: None,
        },
    ];
    let expected = vec![
        SohmIndexHeader {
            message_type_flags: (1 << 1) | (1 << 3),
            min_message_size: 250,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            kind: SohmIndexKind::List,
            index_address: Some(RelativeAddress::new(first_index_addr)),
            heap_address: Some(RelativeAddress::new(first_heap_addr)),
        },
        SohmIndexHeader {
            message_type_flags: 1 << 12,
            min_message_size: 64,
            list_max: 10,
            btree_min: 5,
            message_count: 0,
            kind: SohmIndexKind::BTree,
            index_address: None,
            heap_address: None,
        },
    ];
    (raw, expected)
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn table_message_codec_consumes_exact_bytes_and_rejects_trailing_bytes(
    #[case] offset_width: OffsetWidth,
) {
    let table_address = address_for(offset_width, 0x0400);
    let body = sohm::table_message(table_address, 3, widths_for(offset_width));
    let expected_len = SharedMessageTableMessage::encoded_len(offset_width);
    assert_eq!(body.len(), expected_len);

    let expected = SharedMessageTableMessage {
        table_address: RelativeAddress::new(table_address),
        index_count: 3,
    };
    conformance::assert_decode_prefix_roundtrip(&body, offset_width, &[0xaa, 0xbb], &expected);
    conformance::assert_decode_frame_roundtrip(&body, offset_width, &[0xaa, 0xbb], &expected);
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn table_message_codec_rejects_truncated_input(#[case] offset_width: OffsetWidth) {
    let body = sohm::table_message(
        address_for(offset_width, 0x0400),
        2,
        widths_for(offset_width),
    );
    let addr_end = 1 + usize::from(offset_width.get());
    let expected_for = |available: usize| {
        let expected = if available < 1 {
            1
        } else if available < addr_end {
            addr_end
        } else {
            body.len()
        };
        FormatError::UnexpectedEof {
            expected,
            available,
        }
    };
    let frame = FrameSpec::new(&body);
    conformance::assert_decode_prefix_truncated::<SharedMessageTableMessage, _, _>(
        &frame,
        offset_width,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
    conformance::assert_decode_frame_truncated::<SharedMessageTableMessage, _, _>(
        &frame,
        offset_width,
        |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
    );
}

#[test]
fn table_message_codec_rejects_invalid_version_and_index_count() {
    let valid = sohm::table_message(0x0400, 1, Widths::EIGHT);
    FrameSpec::new(&valid).check_bad_versions(0, [1, 2, 255], |version, mutated| {
        assert_eq!(
            SharedMessageTableMessage::decode_prefix(mutated, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmTableVersion(version),
        );
        assert_eq!(
            SharedMessageTableMessage::decode_frame(mutated, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmTableVersion(version),
        );
    });

    for invalid_count in [0u8, 9u8] {
        let bad_count = sohm::table_message(0x0400, invalid_count, Widths::EIGHT);
        assert_eq!(
            SharedMessageTableMessage::decode_prefix(&bad_count, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmIndexCount(invalid_count),
        );
        assert_eq!(
            SharedMessageTableMessage::decode_frame(&bad_count, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmIndexCount(invalid_count),
        );
    }
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn table_context_checks_index_count_bounds_and_encoded_len(#[case] offset_width: OffsetWidth) {
    for invalid_count in [0u8, 9u8, u8::MAX] {
        assert_eq!(
            SohmTableContext::new(invalid_count, offset_width).unwrap_err(),
            FormatError::InvalidSohmIndexCount(invalid_count),
        );
    }
    for count in 1u8..=8u8 {
        let context = SohmTableContext::new(count, offset_width).unwrap();
        assert_eq!(context.index_count(), count);
        assert_eq!(context.offset_width(), offset_width);
        let expected_len = 8 + usize::from(count) * (14 + 2 * usize::from(offset_width.get()));
        assert_eq!(context.encoded_len(), expected_len);
    }
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn table_codec_decodes_exact_span_and_rejects_trailing_bytes(#[case] offset_width: OffsetWidth) {
    let (raw_indexes, expected_indexes) = sample_indexes(offset_width);
    let image = sohm::table(&raw_indexes, widths_for(offset_width));
    let context = SohmTableContext::new(2, offset_width).unwrap();
    assert_eq!(image.len(), context.encoded_len());

    let expected = SohmTable {
        indexes: expected_indexes,
    };
    conformance::assert_decode_prefix_roundtrip(&image, context, &[0xde, 0xad, 0xbe], &expected);
    conformance::assert_decode_frame_roundtrip(&image, context, &[0xde, 0xad, 0xbe], &expected);
}

#[test]
fn table_codec_rejects_bad_signature_version_kind_and_truncation() {
    let (raw_indexes, _) = sample_indexes(OffsetWidth::Eight);
    let image = sohm::table(&raw_indexes[..1], Widths::EIGHT);
    let context = SohmTableContext::new(1, OffsetWidth::Eight).unwrap();
    let frame = ChecksummedFrame::new(&image);

    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"X", update, |bad_sig| {
            assert_eq!(
                SohmTable::decode_prefix(bad_sig, context).unwrap_err(),
                FormatError::InvalidSohmTableSignature,
            );
            assert_eq!(
                SohmTable::decode_frame(bad_sig, context).unwrap_err(),
                FormatError::InvalidSohmTableSignature,
            );
        });
    }

    frame.check_bad_versions(
        4,
        [1, 2, 255],
        ChecksumUpdate::Restamp,
        |version, bad_ver| {
            assert_eq!(
                SohmTable::decode_prefix(bad_ver, context).unwrap_err(),
                FormatError::InvalidSohmTableVersion(version),
            );
            assert_eq!(
                SohmTable::decode_frame(bad_ver, context).unwrap_err(),
                FormatError::InvalidSohmTableVersion(version),
            );
        },
    );

    let bad_kind = checksum::with_mutated_frame(&image, |frame| frame[5] = 2);
    assert_eq!(
        SohmTable::decode_prefix(&bad_kind, context).unwrap_err(),
        FormatError::InvalidSohmIndexKind(2),
    );
    assert_eq!(
        SohmTable::decode_frame(&bad_kind, context).unwrap_err(),
        FormatError::InvalidSohmIndexKind(2),
    );

    conformance::assert_decode_prefix_truncated::<SohmTable, _, _>(
        frame.frame(),
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: context.encoded_len(),
                    available,
                },
            );
        },
    );
    conformance::assert_decode_frame_truncated::<SohmTable, _, _>(
        frame.frame(),
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: context.encoded_len(),
                    available,
                },
            );
        },
    );
}

#[test]
fn table_codec_rejects_checksum_mismatch() {
    let (raw_indexes, _) = sample_indexes(OffsetWidth::Eight);
    let image = sohm::table(&raw_indexes[..1], Widths::EIGHT);
    let context = SohmTableContext::new(1, OffsetWidth::Eight).unwrap();
    ChecksummedFrame::new(&image).check_bad_checksum(|mutated, corrupted| {
        let expected = FormatError::ChecksumMismatch {
            expected: corrupted.stored,
            computed: corrupted.computed,
        };
        assert_eq!(
            SohmTable::decode_prefix(mutated, context).unwrap_err(),
            expected,
        );
        assert_eq!(
            SohmTable::decode_frame(mutated, context).unwrap_err(),
            expected,
        );
    });
}

#[test]
fn table_read_from_source_validates_index_count_before_reading() {
    let source =
        UnreachableReadAt::with_internal_error(0, "source read ran for an invalid index count");

    for invalid_count in [0u8, 9u8] {
        let message = SharedMessageTableMessage {
            table_address: RelativeAddress::new(0x40),
            index_count: invalid_count,
        };
        assert_eq!(
            SohmTable::read_from_source(&source, &message, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmIndexCount(invalid_count),
        );
        assert_eq!(
            SohmTable::read(&[], &message, OffsetWidth::Eight).unwrap_err(),
            FormatError::InvalidSohmIndexCount(invalid_count),
        );
    }
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn record_codec_consumes_full_union_slot_for_heap_and_object_header(
    #[case] offset_width: OffsetWidth,
) {
    let widths = widths_for(offset_width);
    let slot_len = SohmRecord::encoded_len(offset_width);
    assert_eq!(slot_len, usize::from(sohm::RECORD_SIZE));

    let heap_id = [1, 2, 3, 4, 5, 6, 7, 8];
    let heap_bytes = sohm::heap_record(0xDEAD_BEEF, 3, heap_id, widths);
    let expected_heap = SohmRecord {
        hash: 0xDEAD_BEEF,
        location: SohmLocation::Heap {
            reference_count: 3,
            heap_id,
        },
    };
    conformance::assert_decode_prefix_roundtrip(
        &heap_bytes,
        offset_width,
        &[0xfe, 0xed],
        &expected_heap,
    );
    conformance::assert_decode_frame_roundtrip(
        &heap_bytes,
        offset_width,
        &[0xfe, 0xed],
        &expected_heap,
    );

    let obj_addr = address_for(offset_width, 0x1234);
    let mut obj_bytes = sohm::object_header_record(0x0102_0304, 0x0C, 7, obj_addr, widths);
    obj_bytes[5] = 0x5A;
    let padding_start = sohm::OBJECT_HEADER_ADDRESS_OFFSET + usize::from(offset_width.get());
    for byte in &mut obj_bytes[padding_start..] {
        *byte = 0xA5;
    }
    let expected_obj = SohmRecord {
        hash: 0x0102_0304,
        location: SohmLocation::ObjectHeader {
            message_type: 0x0C,
            creation_index: 7,
            address: RelativeAddress::new(obj_addr),
        },
    };
    conformance::assert_decode_prefix_roundtrip(&obj_bytes, offset_width, &[0x99], &expected_obj);
    conformance::assert_decode_frame_roundtrip(&obj_bytes, offset_width, &[0x99], &expected_obj);
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn record_codec_rejects_truncation_and_invalid_location(#[case] offset_width: OffsetWidth) {
    let slot_len = SohmRecord::encoded_len(offset_width);
    let mut invalid = sohm::heap_record(7, 1, [0; FHEAP_ID_LEN], widths_for(offset_width));
    invalid[0] = 9;

    assert_eq!(
        SohmRecord::decode_frame(&invalid, offset_width).unwrap_err(),
        FormatError::InvalidSohmRecordLocation(9),
    );
    let frame = FrameSpec::new(&invalid);
    conformance::assert_decode_prefix_truncated::<SohmRecord, _, _>(
        &frame,
        offset_width,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: slot_len,
                    available,
                },
            );
        },
    );
    conformance::assert_decode_frame_truncated::<SohmRecord, _, _>(
        &frame,
        offset_width,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: slot_len,
                    available,
                },
            );
        },
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn list_codec_decodes_in_use_span_and_rejects_trailing_bytes(#[case] offset_width: OffsetWidth) {
    let widths = widths_for(offset_width);
    let heap_id = [9, 8, 7, 6, 5, 4, 3, 2];
    let obj_addr = address_for(offset_width, 0x0500);
    let raw_heap = sohm::heap_record(0x1111_2222, 4, heap_id, widths);
    let raw_obj = sohm::object_header_record(0x3333_4444, 0x0C, 2, obj_addr, widths);
    let image = sohm::list(&[raw_heap, raw_obj]);
    let context = SohmListContext::new(2, offset_width);
    assert_eq!(context.message_count(), 2);
    assert_eq!(context.offset_width(), offset_width);
    assert_eq!(
        context.encoded_len(),
        __private::sohm_list_len(2, offset_width)
    );
    assert_eq!(context.encoded_len(), image.len());

    let expected = SohmList {
        records: vec![
            SohmRecord {
                hash: 0x1111_2222,
                location: SohmLocation::Heap {
                    reference_count: 4,
                    heap_id,
                },
            },
            SohmRecord {
                hash: 0x3333_4444,
                location: SohmLocation::ObjectHeader {
                    message_type: 0x0C,
                    creation_index: 2,
                    address: RelativeAddress::new(obj_addr),
                },
            },
        ],
    };

    let reserved_capacity = vec![0u8; 3 * SohmRecord::encoded_len(offset_width)];
    conformance::assert_decode_prefix_roundtrip(&image, context, &reserved_capacity, &expected);
    conformance::assert_decode_frame_roundtrip(&image, context, &reserved_capacity, &expected);
}

#[test]
fn list_codec_decodes_empty_list() {
    let image = sohm::list(&[]);
    let context = SohmListContext::new(0, OffsetWidth::Eight);
    assert_eq!(context.encoded_len(), 8);
    assert_eq!(
        SohmList::decode_frame(&image, context).unwrap(),
        SohmList { records: vec![] },
    );
}

#[test]
fn list_codec_rejects_bad_signature_truncation_and_invalid_record() {
    let record = sohm::heap_record(0xDEAD_BEEF, 1, [0; FHEAP_ID_LEN], Widths::EIGHT);
    let image = sohm::list(&[record]);
    let context = SohmListContext::new(1, OffsetWidth::Eight);
    let frame = ChecksummedFrame::new(&image);

    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"X", update, |bad_sig| {
            assert_eq!(
                SohmList::decode_prefix(bad_sig, context).unwrap_err(),
                FormatError::InvalidSohmListSignature,
            );
            assert_eq!(
                SohmList::decode_frame(bad_sig, context).unwrap_err(),
                FormatError::InvalidSohmListSignature,
            );
        });
    }

    let bad_record = checksum::with_mutated_frame(&image, |frame| frame[4] = 9);
    assert_eq!(
        SohmList::decode_prefix(&bad_record, context).unwrap_err(),
        FormatError::InvalidSohmRecordLocation(9),
    );
    assert_eq!(
        SohmList::decode_frame(&bad_record, context).unwrap_err(),
        FormatError::InvalidSohmRecordLocation(9),
    );

    conformance::assert_decode_prefix_truncated::<SohmList, _, _>(
        frame.frame(),
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: context.encoded_len(),
                    available,
                },
            );
        },
    );
    conformance::assert_decode_frame_truncated::<SohmList, _, _>(
        frame.frame(),
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: context.encoded_len(),
                    available,
                },
            );
        },
    );
}

#[test]
fn list_codec_rejects_checksum_mismatch() {
    let record = sohm::heap_record(0xDEAD_BEEF, 1, [0; FHEAP_ID_LEN], Widths::EIGHT);
    let image = sohm::list(&[record]);
    let context = SohmListContext::new(1, OffsetWidth::Eight);
    ChecksummedFrame::new(&image).check_bad_checksum(|mutated, corrupted| {
        let expected = FormatError::ChecksumMismatch {
            expected: corrupted.stored,
            computed: corrupted.computed,
        };
        assert_eq!(
            SohmList::decode_prefix(mutated, context).unwrap_err(),
            expected,
        );
        assert_eq!(
            SohmList::decode_frame(mutated, context).unwrap_err(),
            expected,
        );
    });
}

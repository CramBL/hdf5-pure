use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::{
    AttrValue, BaseAddress, MessageType, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::write::{self, HeaderMessageV1};
use hdf5_pure_format::__private::{
    FormatWidths, GroupInfo, LayoutVersion, LinkInfoMessage, MessageFlags,
    OBJECT_HEADER_V1_MESSAGE_BODY_MAX, ObjectHeaderContinuation, ObjectHeaderV1ContinuationChunk,
    ObjectHeaderV1ContinuedChunkZero, ObjectHeaderV1RootBlock, ObjectHeaderV1RootChunk,
};
use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};

use super::*;
use crate::edit::attributes::{self, AttrOp, EditedAttrs};
use crate::edit::group::{LinkPatches, PreparedLinkRecord};
use crate::edit::object_header::{self, HeaderRecordFormat, ObjectHeaderChunks};
use crate::object_path::PathComponentBuf;
use crate::source::{BytesSource, OpenedSource};

fn address_map_zero() -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::ZERO)
}

#[test]
fn read_oh_v1_chunks_walks_continuation_chain_and_preserves_prefix_and_records() {
    let widths = FormatWidths::EIGHT;
    let base = address_map_zero();

    let mut continuation_records = Vec::new();
    HeaderMessageV1::raw(MessageFlags::NONE, MessageType::NIL, &[])
        .unwrap()
        .append_to(&mut continuation_records)
        .unwrap();
    HeaderMessageV1::new(
        MessageFlags::NONE,
        write::DataLayout::compact(LayoutVersion::Three, &[1, 2, 3, 4]).unwrap(),
    )
    .unwrap()
    .append_to(&mut continuation_records)
    .unwrap();
    let continuation_chunk =
        ObjectHeaderV1ContinuationChunk::new(widths, &continuation_records).unwrap();
    let continuation_bytes = continuation_chunk.to_bytes().unwrap();

    let continuation_addr = 128u64;
    let continuation = ObjectHeaderContinuation::new(
        RelativeAddress::new(continuation_addr),
        continuation_bytes.len() as u64,
        widths,
    )
    .unwrap();
    let chunk_zero = ObjectHeaderV1ContinuedChunkZero::with_minimum_len(
        3,
        widths,
        &[],
        continuation,
        continuation_chunk.message_count(),
    )
    .unwrap();
    let chunk_zero_bytes = chunk_zero.to_bytes().unwrap();

    let mut image = vec![0u8; continuation_addr as usize + continuation_bytes.len()];
    image[..chunk_zero_bytes.len()].copy_from_slice(&chunk_zero_bytes);
    image[continuation_addr as usize..].copy_from_slice(&continuation_bytes);

    let src = BytesSource::new(image);
    let chunks = read_oh_v1_chunks(&src, PhysicalAddress::new(0), base, widths).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].span.start(), PhysicalAddress::new(0));
    assert_eq!(chunks[0].span.length(), chunk_zero_bytes.len() as u64);
    assert_eq!(chunks[0].prefix().unwrap().reference_count(), 3);
    assert_eq!(chunks[0].prefix().unwrap().message_count(), 2);
    assert_eq!(
        chunks[1].span.start(),
        PhysicalAddress::new(continuation_addr)
    );
    assert_eq!(chunks[1].span.length(), continuation_bytes.len() as u64);
    assert_eq!(chunks[1].record_count(), 1);

    let detected =
        object_header::read_header_chunks(&src, PhysicalAddress::new(0), base, widths).unwrap();
    assert!(detected.is_v1());
    assert_eq!(detected.reference_count().unwrap(), 3);
    let region = detected.to_region(widths).unwrap();
    assert!(region.is_v1());
    let mut types = Vec::new();
    let mut pos = 0;
    while let Some(record) = region.next_record(pos).unwrap() {
        types.push(record.msg_type());
        pos = record.range().end;
    }
    assert_eq!(types, [MessageType::DATA_LAYOUT]);
}

#[test]
fn read_oh_v1_chunks_rejects_reference_count_message_and_fail_if_unknown_for_write() {
    let widths = FormatWidths::EIGHT;
    let base = address_map_zero();

    let mut raw_rc = Vec::new();
    HeaderMessageV1::raw(
        MessageFlags::NONE,
        MessageType::OBJECT_REFERENCE_COUNT,
        &[0, 2, 0, 0, 0, 0, 0, 0],
    )
    .unwrap()
    .append_to(&mut raw_rc)
    .unwrap();
    let rc_header = ObjectHeaderV1RootBlock::with_minimum_len(1, &raw_rc)
        .unwrap()
        .to_bytes()
        .unwrap();
    let err = read_oh_v1_chunks(
        &BytesSource::new(rc_header),
        PhysicalAddress::new(0),
        base,
        widths,
    )
    .err()
    .unwrap();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::UnsupportedMessage(id))
                if id == MessageType::OBJECT_REFERENCE_COUNT.to_u16()
        ),
        "{err:?}"
    );

    let mut raw_unknown = Vec::new();
    HeaderMessageV1::raw(
        MessageFlags::FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE,
        MessageType::from_u16(0x00FE),
        &[1, 2, 3, 4],
    )
    .unwrap()
    .append_to(&mut raw_unknown)
    .unwrap();
    let unknown_header = ObjectHeaderV1RootBlock::with_minimum_len(1, &raw_unknown)
        .unwrap()
        .to_bytes()
        .unwrap();
    let err = read_oh_v1_chunks(
        &BytesSource::new(unknown_header),
        PhysicalAddress::new(0),
        base,
        widths,
    )
    .err()
    .unwrap();
    assert!(
        matches!(err, Error::Format(FormatError::UnsupportedMessage(0x00FE))),
        "{err:?}"
    );
}

#[test]
fn v1_oh_region_splices_compact_layout_and_builds_continuation_capable_header() {
    let widths = FormatWidths::EIGHT;
    let mut region = OhRegion::empty_v1(widths);
    region
        .push_message(
            write::DataLayout::compact(LayoutVersion::Three, &[1, 2, 3]).unwrap(),
            MessageFlags::NONE,
            0,
        )
        .unwrap();
    let updated = object_header::rebuild_compact_layout_region(&region, &[9, 8, 7, 6, 5]).unwrap();
    let record = updated.next_record(0).unwrap().unwrap();
    assert_eq!(record.msg_type(), MessageType::DATA_LAYOUT);
    assert_eq!(record.body().len() % 8, 0);
    assert_eq!(&record.body()[4..9], &[9, 8, 7, 6, 5]);

    let empty = OhRegion::empty_v1(widths);
    let encoded = build_v1_object_header_continuation_capable(&empty, 1).unwrap();
    let min_chunk_zero = ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0).unwrap();
    assert_eq!(encoded.len(), min_chunk_zero);
    let parsed = ObjectHeaderV1RootChunk::decode_frame(&encoded, ()).unwrap();
    assert_eq!(parsed.prefix().reference_count(), 1);
}

#[test]
fn v1_attributes_stay_compact_beyond_eight_and_reject_oversized_or_attribute_info() {
    let widths = FormatWidths::EIGHT;
    let src = BytesSource::new(Vec::new());
    let opened = OpenedSource::from_source(&src, ImageFormat::new(widths, address_map_zero()));
    let mut region = OhRegion::empty_v1(widths);

    let ops: Vec<AttrOp> = (0..12)
        .map(|index| AttrOp::Set {
            name: alloc::format!("attr_{index:02}"),
            value: AttrValue::U32(index),
            committed_datatype: None,
        })
        .collect();
    let op_refs: Vec<&AttrOp> = ops.iter().collect();
    let edits = attributes::plan_attr_ops_with_target(&opened, &region, &op_refs, None).unwrap();
    assert!(!edits.replaces_dense_storage);
    let EditedAttrs::RebuildCompact(compact) = edits.attrs else {
        panic!("version 1 attributes must stay compact");
    };
    let records = compact.into_ready_records().ok().unwrap();
    region = edits.region;
    region.push_bytes(&records);
    attributes::ensure_attribute_info(&mut region).unwrap();

    let mut attr_count = 0usize;
    let mut pos = 0;
    while let Some(record) = region.next_record(pos).unwrap() {
        assert_ne!(record.msg_type(), MessageType::ATTRIBUTE_INFO);
        if record.msg_type() == MessageType::ATTRIBUTE {
            attr_count += 1;
        }
        pos = record.range().end;
    }
    assert_eq!(attr_count, 12);

    let oversized = AttrOp::Set {
        name: "huge".into(),
        value: AttrValue::U8Array(vec![0u8; OBJECT_HEADER_V1_MESSAGE_BODY_MAX]),
        committed_datatype: None,
    };
    let err = attributes::plan_attr_ops_with_target(&opened, &region, &[&oversized], None)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("attribute is too large to encode in a version 1 object header")
        ),
        "{err:?}"
    );

    let mut with_info = OhRegion::empty_v1(widths);
    with_info
        .push_raw_record(MessageType::ATTRIBUTE_INFO, MessageFlags::NONE, 0, &[0; 8])
        .unwrap();
    let small = AttrOp::Set {
        name: "a".into(),
        value: AttrValue::U32(1),
        committed_datatype: None,
    };
    let err = attributes::plan_attr_ops_with_target(&opened, &with_info, &[&small], None)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a version 1 object header with an Attribute Info message cannot be edited in place"
            )
        ),
        "{err:?}"
    );
}

#[test]
fn v1_prepared_hard_link_and_link_patches_preserve_eight_byte_alignment() {
    let widths = FormatWidths::EIGHT;
    let mut region = OhRegion::empty_v1(widths);
    region
        .push_message(
            LinkInfoMessage::compact(OffsetWidth::Eight, None, false),
            MessageFlags::NONE,
            0,
        )
        .unwrap();
    region
        .push_message(GroupInfo::DEFAULT, MessageFlags::NONE, 0)
        .unwrap();

    let mut record = PreparedLinkRecord::hard(
        OffsetWidth::Eight,
        HeaderRecordFormat::V1,
        &PathComponentBuf::new("child").unwrap(),
        None,
    )
    .unwrap();
    record.patch_target(RelativeAddress::new(0x1000)).unwrap();
    assert_eq!(record.as_bytes().len() % 8, 0);
    assert_eq!(record.name_bytes().unwrap(), b"child");
    region.push_bytes(record.as_bytes());

    let mut patches = LinkPatches::new(&mut region, core::iter::once("child"));
    patches.patch_next(RelativeAddress::new(0x2000)).unwrap();

    let src = BytesSource::new(Vec::new());
    let opened = OpenedSource::from_source(&src, ImageFormat::new(widths, address_map_zero()));
    let inspected = crate::edit::group_links::inspect(&opened, widths, &region).unwrap();
    assert_eq!(inspected.links().len(), 1);
    assert_eq!(inspected.links()[0].name(), b"child");
    assert_eq!(
        inspected.links()[0].target(),
        &hdf5_pure_format::__private::OwnedLinkTarget::Hard {
            object_header_address: RelativeAddress::new(0x2000),
        }
    );

    let root_bytes = build_v1_object_header_continuation_capable(&region, 1).unwrap();
    let chunk = OhV1Chunk::from_root_bytes(
        FileRange::new(PhysicalAddress::new(0), root_bytes.len() as u64).unwrap(),
        root_bytes,
    )
    .unwrap();
    let chunks = ObjectHeaderChunks::V1(vec![chunk]);
    assert!(chunks.describes_group().unwrap());
    assert!(!chunks.has_symbol_table().unwrap());
    assert!(!chunks.is_undersized_chunk0(widths).unwrap());
}

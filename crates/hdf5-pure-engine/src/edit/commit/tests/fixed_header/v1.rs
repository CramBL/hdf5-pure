use alloc::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
use hdf5_pure_core::{
    AttrValue, BaseAddress, CharacterSet, Dataspace, Datatype, MaxExtent, MessageType, OffsetWidth,
    PhysicalAddress, RelativeAddress, SuperblockVersion,
};
use hdf5_pure_format::__private::{
    DecodeFrame as _, Encode as _, FormatWidths, LinkInfoMessage, LinkMessageView, MessageFlags,
    OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET, ObjectHeaderContinuation,
    ObjectHeaderV1ContinuationChunk, ObjectHeaderV1ContinuedChunkZero, ObjectHeaderV1RootBlock,
    write,
};
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::disk_log::{self, IoEvent};
use test_util::image::Image;
use test_util::local_heap::Segment as LocalHeapSegment;
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::superblock::v0 as v0_superblock;
use test_util::superblock::v2 as v2_superblock;
use test_util::symbol_table;
use test_util::widths::Widths;

use super::support;
use crate::attribute_request::AttributeName;
use crate::edit::commit::fixed_header::FixedHeaderSwitches;
use crate::edit::object_header::fixed_v1::{V1ObjectRevisionPlan, V1ObjectRevisionSpec};
use crate::edit::object_header::fixed_v2::ChunkZeroRetention;
use crate::edit::object_header::fixed_v2_counts::{V2ObjectRevisionPlan, V2ObjectRevisionSpec};
use crate::edit::object_header::{self, ObjectHeaderChunks, OhRegion, TimestampUpdate};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{ContiguousStorage, File, FileBuilder, Layout, LibVer, SyncPolicy};

const WIDTHS: FormatWidths = FormatWidths::EIGHT;

fn pad_v1(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    bytes
}

fn compact_link_info_bytes() -> Vec<u8> {
    LinkInfoMessage::compact(OffsetWidth::Eight, None, false)
        .to_bytes()
        .unwrap()
}

fn hard_link_bytes(name: &str, target: u64) -> Vec<u8> {
    write::Link::hard(
        OffsetWidth::Eight,
        name,
        RelativeAddress::new(target),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes()
}

fn group_info_bytes() -> Vec<u8> {
    vec![0u8, 0]
}

fn datatype_i32_le_bytes() -> Vec<u8> {
    write::Datatype::new(&Datatype::i32(), OffsetWidth::Eight)
        .unwrap()
        .to_bytes()
}

fn dataspace_bytes(dims: &[u64], max_dims: Option<Vec<MaxExtent>>) -> Vec<u8> {
    let ds = Dataspace::simple(dims.to_vec(), max_dims).unwrap();
    let msg = write::Dataspace::new(&ds, WIDTHS.lengths).unwrap();
    let mut out = vec![0u8; msg.encoded_len()];
    msg.encode_into(&mut out).unwrap();
    out
}

fn contiguous_layout_bytes(addr: u64, size: u64) -> Vec<u8> {
    let mut out = vec![3, 1];
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out
}

fn attr_bytes(name: &str, value: &AttrValue) -> Vec<u8> {
    let message = AttributeName::try_from(name)
        .unwrap()
        .build_value(value)
        .unwrap();
    write::AttributeBody::new(&message, WIDTHS)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn build_v1_root_block_bytes(
    reference_count: u32,
    chunk_len: u64,
    messages: &[(MessageType, &[u8])],
) -> Vec<u8> {
    let mut region = OhRegion::empty_v1(WIDTHS);
    for &(msg_type, body) in messages {
        region
            .push_raw_record(msg_type, MessageFlags::NONE, 0, body)
            .unwrap();
    }
    ObjectHeaderV1RootBlock::new(reference_count, chunk_len, &region)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn build_v2_header_bytes(messages: Vec<Message>, min_len: usize) -> Vec<u8> {
    let mut builder = v2_header::Header::new().messages(messages);
    let current = builder.build().len();
    if current < min_len {
        let pad = min_len - current;
        let body_len = pad.saturating_sub(4);
        builder = builder.message(Message::new(RecordType::NIL, &vec![0u8; body_len]));
    }
    builder.build()
}

fn write_v2_root_file(path: &Path, mut image: Image, root_addr: u64) {
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(path, image.build()).unwrap();
}

fn write_v0_root_file(path: &Path, mut image: Image, root_addr: u64) {
    let eof = image.as_bytes().len() as u64;
    let sb = v0_superblock::Superblock::new(Widths::EIGHT)
        .root_group(0, root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(path, image.build()).unwrap();
}

fn build_v1_contiguous_dataset_image(
    path: &Path,
    chunk0_len: u64,
    values: &[i32],
    attr_tag: Option<&str>,
) -> (PhysicalAddress, PhysicalAddress) {
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = image.append_aligned(&raw, 8) as u64;

    let dt = datatype_i32_le_bytes();
    let ds = dataspace_bytes(&[values.len() as u64], None);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64);
    let tag_bytes = attr_tag.map(|tag| attr_bytes("tag", &AttrValue::String(tag.into())));

    let mut msgs: Vec<(MessageType, &[u8])> = vec![
        (MessageType::DATATYPE, &dt),
        (MessageType::DATASPACE, &ds),
        (MessageType::DATA_LAYOUT, &dl),
    ];
    if let Some(tag) = tag_bytes.as_deref() {
        msgs.push((MessageType::ATTRIBUTE, tag));
    }

    let ds_header = build_v1_root_block_bytes(1, chunk0_len, &msgs);
    let ds_addr = image.append_aligned(&ds_header, 512) as u64;

    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &compact_link_info_bytes()),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &hard_link_bytes("data", ds_addr)),
        ],
        128,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v2_root_file(path, image, root_addr);
    (
        PhysicalAddress::new(root_addr),
        PhysicalAddress::new(ds_addr),
    )
}

fn build_split_v1_contiguous_dataset_image(
    path: &Path,
    values: &[i32],
    tag: &str,
) -> (PhysicalAddress, FileRange, FileRange) {
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = image.append_aligned(&raw, 8) as u64;

    let dt = datatype_i32_le_bytes();
    let ds = dataspace_bytes(&[values.len() as u64], None);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64);
    let tag_bytes = attr_bytes("tag", &AttrValue::String(tag.into()));

    let mut continuation_region = OhRegion::empty_v1(WIDTHS);
    continuation_region
        .push_raw_record(MessageType::DATATYPE, MessageFlags::NONE, 0, &dt)
        .unwrap();
    continuation_region
        .push_raw_record(MessageType::DATASPACE, MessageFlags::NONE, 0, &ds)
        .unwrap();
    continuation_region
        .push_raw_record(MessageType::DATA_LAYOUT, MessageFlags::NONE, 0, &dl)
        .unwrap();
    continuation_region
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &tag_bytes)
        .unwrap();

    let continuation_chunk =
        ObjectHeaderV1ContinuationChunk::with_length(WIDTHS, 256, &continuation_region).unwrap();
    let continuation_bytes = continuation_chunk.to_bytes().unwrap();
    let continuation_addr = image.append_aligned(&continuation_bytes, 512) as u64;
    let continuation_span = FileRange::new(
        PhysicalAddress::new(continuation_addr),
        continuation_bytes.len() as u64,
    )
    .unwrap();

    let cont = ObjectHeaderContinuation::new(
        RelativeAddress::new(continuation_addr),
        continuation_span.length(),
        WIDTHS,
    )
    .unwrap();
    let chunk_zero = ObjectHeaderV1ContinuedChunkZero::with_minimum_len(
        1,
        WIDTHS,
        &[],
        cont,
        continuation_chunk.message_count(),
    )
    .unwrap();
    let chunk_zero_bytes = chunk_zero.to_bytes().unwrap();
    let chunk_zero_addr = image.append_aligned(&chunk_zero_bytes, 512) as u64;
    let chunk_zero_span = FileRange::new(
        PhysicalAddress::new(chunk_zero_addr),
        chunk_zero_bytes.len() as u64,
    )
    .unwrap();

    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &compact_link_info_bytes()),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &hard_link_bytes("data", chunk_zero_addr)),
        ],
        128,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v2_root_file(path, image, root_addr);
    (
        PhysicalAddress::new(chunk_zero_addr),
        chunk_zero_span,
        continuation_span,
    )
}

fn read_v1_reference_count(bytes: &[u8], addr: PhysicalAddress) -> Result<u32, String> {
    let chunks = object_header::read_header_chunks(
        &BytesSource::new(bytes.to_vec()),
        addr,
        AddressMap::from_effective_base(BaseAddress::ZERO),
        WIDTHS,
    )
    .map_err(|error| format!("read_header_chunks failed: {error:?}"))?;
    chunks
        .reference_count()
        .map_err(|error| format!("reference_count failed: {error:?}"))
}

fn live_link_count_to_address(file: &File, target_addr: u64) -> u32 {
    file.root()
        .datasets()
        .unwrap()
        .into_iter()
        .filter(|name| {
            file.dataset(name)
                .ok()
                .and_then(|ds| ds.header_address().ok())
                .is_some_and(|addr| addr == target_addr)
        })
        .count() as u32
}

#[test]
fn v1_single_sector_root_option_a_skips_allocations_and_survives_power_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_option_a.h5");
    let (_, ds_addr) = build_v1_contiguous_dataset_image(&path, 256, &[1, 2, 3, 4], Some("alpha1"));
    let ds_span = FileRange::new(ds_addr, 256).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data").unwrap(),
            "tag",
            AttrValue::String("bravo2".into()),
        )
        .unwrap();
    let base_bytes = engine.image.disk_bytes().unwrap();
    let sb_range = support::superblock_range(&engine);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    assert!(support::resize_event_indices(&recording).is_empty());
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    let ds_writes = support::write_event_indices_overlapping(&recording, ds_span);
    assert_eq!(ds_writes.len(), 1);
    let IoEvent::Write {
        offset, requested, ..
    } = recording.events[ds_writes[0]]
    else {
        panic!("expected Write event");
    };
    let written = FileRange::new(PhysicalAddress::new(offset), requested as u64).unwrap();
    assert!(written.within_single_physical_sector());

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let ds = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?;
        if ds.read::<i32>().map_err(|e| format!("{e:?}"))? != [1, 2, 3, 4] {
            return Err("dataset values corrupted".into());
        }
        let AttrValue::String(tag) = ds
            .attr("tag")
            .map_err(|e| format!("{e:?}"))?
            .unwrap()
            .value()
            .map_err(|e| format!("{e:?}"))?
        else {
            return Err("unexpected tag type".into());
        };
        observed.insert(tag);
        Ok(())
    });
    report.assert_clean("v1-root-option-a");
    assert_eq!(
        observed,
        BTreeSet::from(["alpha1".to_owned(), "bravo2".to_owned()])
    );
    assert_eq!(support::dataset_header_address(&path, "data"), ds_addr);
}

#[test]
fn v1_split_continuation_chunk_in_place_matches_count_and_falls_back_to_continuation_switch_when_count_changes()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_split_continuation_in_place.h5");
    let (ds_addr, chunk_zero_span, continuation_span) =
        build_split_v1_contiguous_dataset_image(&path, &[5, 6, 7], "aa");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data").unwrap(),
            "tag",
            AttrValue::String("bb".into()),
        )
        .unwrap();
    let sb_range = support::superblock_range(&engine);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    assert!(support::resize_event_indices(&recording).is_empty());
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert!(support::write_event_indices_overlapping(&recording, chunk_zero_span).is_empty());
    let continuation_writes =
        support::write_event_indices_overlapping(&recording, continuation_span);
    assert_eq!(continuation_writes.len(), 1);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data").unwrap(),
            "extra",
            AttrValue::I32(42),
        )
        .unwrap();
    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let switch_recording = disk_log::finish();
    drop(engine);

    assert!(
        !support::write_event_indices_overlapping(&switch_recording, chunk_zero_span).is_empty()
    );
    assert_eq!(support::dataset_header_address(&path, "data"), ds_addr);

    let trace = PowerLossTrace::parse(base_bytes, &switch_recording).unwrap();
    let mut seen_extra = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let ds = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?;
        if ds.read::<i32>().map_err(|e| format!("{e:?}"))? != [5, 6, 7] {
            return Err("dataset values corrupted".into());
        }
        let attrs = ds
            .attrs()
            .and_then(crate::reader::collect_attrs)
            .map_err(|e| format!("{e:?}"))?;
        if attrs.get("tag") != Some(&AttrValue::String("bb".into())) {
            return Err("tag attribute corrupted".into());
        }
        let extra = match attrs.get("extra") {
            None => None,
            Some(AttrValue::I32(value)) => Some(*value),
            other => return Err(format!("unexpected extra value: {other:?}")),
        };
        seen_extra.insert(extra);
        Ok(())
    });
    report.assert_clean("v1-continuation-switch");
    assert_eq!(seen_extra, BTreeSet::from([None, Some(42)]));
}

fn build_v1_chunked_dataset_image(
    path: &Path,
    chunk0_len: u64,
    values: &[i32],
    chunks: &[u64],
    unlimited: bool,
    fletcher32: bool,
) -> PhysicalAddress {
    let mut fb = FileBuilder::new();
    fb.with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = fb
        .create_dataset("data")
        .with_data::<i32>(values)
        .with_chunks(chunks);
    if unlimited {
        ds.with_shape(&[values.len() as u64])
            .with_maxshape(&[MaxExtent::unlimited()]);
    }
    if fletcher32 {
        ds.with_fletcher32();
    }
    fb.write(path).unwrap();
    let bytes = fs::read(path).unwrap();
    let located = hdf5_pure_metadata::__private::superblock::read(bytes.as_slice()).unwrap();
    let sb = located.superblock;
    let base = AddressMap::from_effective_base(sb.base_address());
    let old_ds_addr = {
        let f = File::from_bytes(bytes.clone()).unwrap();
        PhysicalAddress::new(f.dataset("data").unwrap().header_address().unwrap())
    };
    let old_ds_chunks =
        object_header::read_oh_chunks(&BytesSource::new(bytes.clone()), old_ds_addr, base, WIDTHS)
            .unwrap();
    let old_ds_region = OhRegion::from_chunks(&old_ds_chunks, WIDTHS).unwrap();

    let mut v1_region = OhRegion::empty_v1(WIDTHS);
    let mut pos = 0;
    while let Some(record) = old_ds_region.next_record(pos).unwrap() {
        let range = record.range();
        if record.msg_type() != MessageType::NIL {
            v1_region
                .push_raw_record(record.msg_type(), record.flags(), 0, record.body())
                .unwrap();
        }
        pos = range.end;
    }

    let mut image = Image::starting_with(&bytes);
    let v1_ds_bytes = ObjectHeaderV1RootBlock::new(1, chunk0_len, &v1_region)
        .unwrap()
        .to_bytes()
        .unwrap();
    let v1_ds_addr = image.append_aligned(&v1_ds_bytes, 512) as u64;

    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &compact_link_info_bytes()),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &hard_link_bytes("data", v1_ds_addr)),
        ],
        128,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v2_root_file(path, image, root_addr);
    PhysicalAddress::new(v1_ds_addr)
}

#[test]
fn v1_first_split_and_chunked_overwrite_survive_power_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_split_and_chunked.h5");
    let ds_addr = build_v1_chunked_dataset_image(&path, 160, &[10, 20, 30, 40], &[2], false, true);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let long_value = "x".repeat(180);
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data").unwrap(),
            "long_attr",
            AttrValue::String(long_value.clone()),
        )
        .unwrap();
    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let split_recording = disk_log::finish();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "data"), ds_addr);
    let trace = PowerLossTrace::parse(base_bytes, &split_recording).unwrap();
    let mut seen_attr = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let ds = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?;
        if ds.read::<i32>().map_err(|e| format!("{e:?}"))? != [10, 20, 30, 40] {
            return Err("values corrupted during first split".into());
        }
        let attr = match ds
            .attrs()
            .and_then(crate::reader::collect_attrs)
            .map_err(|e| format!("{e:?}"))?
            .get("long_attr")
        {
            None => None,
            Some(AttrValue::String(value)) => Some(value.clone()),
            other => return Err(format!("unexpected long_attr value: {other:?}")),
        };
        seen_attr.insert(attr);
        Ok(())
    });
    report.assert_clean("v1-first-split");
    assert_eq!(seen_attr, BTreeSet::from([None, Some(long_value)]));

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut builder = DatasetBuilder::new("data");
    builder.with_data::<i32>(&[100, 200, 300, 400]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("data").unwrap(), builder)
        .unwrap();
    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let overwrite_recording = disk_log::finish();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "data"), ds_addr);
    let trace = PowerLossTrace::parse(base_bytes, &overwrite_recording).unwrap();
    let mut observed_values = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|e| format!("{e:?}"))?
            .read::<i32>()
            .map_err(|e| format!("{e:?}"))?;
        observed_values.insert(values);
        Ok(())
    });
    report.assert_clean("v1-chunked-overwrite");
    assert_eq!(
        observed_values,
        BTreeSet::from([vec![10, 20, 30, 40], vec![100, 200, 300, 400]])
    );
}

#[rstest]
#[case::chunk_zero_retained_dataspace(true)]
#[case::continuation_chunk_dataspace(false)]
fn immediate_append_on_split_v1_header_updates_in_place_and_survives_power_loss(
    #[case] retain_dataspace_in_chunk_zero: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_split_immediate_append.h5");
    let ds_addr = build_v1_chunked_dataset_image(&path, 160, &[1, 2, 3, 4], &[4], true, false);

    if retain_dataspace_in_chunk_zero {
        let file = File::open_rw(&path).unwrap();
        file.dataset("data")
            .unwrap()
            .set_attr("pad", AttrValue::String("a".repeat(200)))
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    } else {
        let mut engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            Some(WriteBuffering::Unbuffered),
            MetadataCacheConfig::disabled(),
        );
        let chunks = object_header::read_header_chunks(
            &engine.image(),
            ds_addr,
            engine.context.address_map(),
            WIDTHS,
        )
        .unwrap();
        let ObjectHeaderChunks::V1(v1_chunks) = chunks else {
            panic!("expected v1 chunks");
        };
        let mut region = OhRegion::from_v1_chunks(&v1_chunks, WIDTHS).unwrap();
        let attr_body = attr_bytes("pad", &AttrValue::String("b".repeat(200)));
        region
            .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &attr_body)
            .unwrap();
        let V1ObjectRevisionPlan::Ready(revision) = V1ObjectRevisionPlan::plan(
            v1_chunks,
            WIDTHS,
            V1ObjectRevisionSpec::default().with_stage_3b(region),
            ChunkZeroRetention::None,
        )
        .unwrap() else {
            panic!("expected Ready continuation-chunk split plan");
        };
        engine
            .execute_fixed_header_commit(|phase_one| {
                let mut switches = FixedHeaderSwitches::default();
                revision.write_phase_one(phase_one, &mut switches)?;
                Ok(switches)
            })
            .unwrap();
        drop(engine);
    }

    let chunks_after_split = object_header::read_header_chunks(
        &BytesSource::new(fs::read(&path).unwrap()),
        ds_addr,
        AddressMap::from_effective_base(BaseAddress::ZERO),
        WIDTHS,
    )
    .unwrap();
    let ObjectHeaderChunks::V1(v1_chunks) = chunks_after_split else {
        panic!("expected v1 chunks");
    };
    assert!(v1_chunks.len() >= 2);
    let chunk0_has_dataspace = v1_chunks[0]
        .frame()
        .unwrap()
        .records()
        .any(|entry| entry.unwrap().msg_type() == MessageType::DATASPACE);
    assert_eq!(chunk0_has_dataspace, retain_dataspace_in_chunk_zero);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine.append_inplace_i32("data", &[5, 6, 7, 8]).unwrap();
    let recording = disk_log::finish();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "data"), ds_addr);
    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|e| format!("{e:?}"))?
            .read::<i32>()
            .map_err(|e| format!("{e:?}"))?;
        observed.insert(values);
        Ok(())
    });
    report.assert_clean("v1-split-immediate-append");
    assert_eq!(
        observed,
        BTreeSet::from([vec![1, 2, 3, 4], vec![1, 2, 3, 4, 5, 6, 7, 8]])
    );
}

#[test]
fn v1_unlink_hard_link_from_v2_parent_decrements_prefix_and_survives_power_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_hard_link_unlink.h5");
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let raw: Vec<u8> = [11_i32, 22, 33]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let data_addr = image.append_aligned(&raw, 8) as u64;
    let dt = datatype_i32_le_bytes();
    let ds = dataspace_bytes(&[3], None);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64);
    let v1_ds = build_v1_root_block_bytes(
        2,
        128,
        &[
            (MessageType::DATATYPE, &dt),
            (MessageType::DATASPACE, &ds),
            (MessageType::DATA_LAYOUT, &dl),
        ],
    );
    let ds_addr = PhysicalAddress::new(image.append_aligned(&v1_ds, 512) as u64);
    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &compact_link_info_bytes()),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &hard_link_bytes("a", ds_addr.get())),
            Message::new(RecordType::LINK, &hard_link_bytes("b", ds_addr.get())),
        ],
        256,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v2_root_file(&path, image, root_addr);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine.delete(&ObjectPathBuf::parse("a").unwrap()).unwrap();
    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let refcount_range = FileRange::new(
        ds_addr
            .checked_add(OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET)
            .unwrap(),
        4,
    )
    .unwrap();
    let rc_writes = support::write_event_indices_overlapping(&recording, refcount_range);
    assert_eq!(rc_writes.len(), 1);
    let IoEvent::Write {
        offset, requested, ..
    } = recording.events[rc_writes[0]]
    else {
        panic!("expected Write event");
    };
    assert_eq!(offset, refcount_range.start().get());
    assert_eq!(requested, 4);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let live_links = live_link_count_to_address(&file, ds_addr.get());
        let stored_count = read_v1_reference_count(state.bytes(), ds_addr)?;
        if stored_count < live_links {
            return Err(format!(
                "stored_count={stored_count} < live_links={live_links}"
            ));
        }
        let values = file
            .dataset("b")
            .map_err(|e| format!("{e:?}"))?
            .read::<i32>()
            .map_err(|e| format!("{e:?}"))?;
        if values != [11, 22, 33] {
            return Err("surviving dataset values corrupted".into());
        }
        observed.insert((stored_count, live_links));
        Ok(())
    });
    report.assert_clean("v1-stage-3d-decrement");
    assert!(observed.contains(&(2, 2)));
    assert!(observed.contains(&(2, 1)));
    assert!(observed.contains(&(1, 1)));
}

#[test]
fn v1_power_loss_multi_stage_increment_edit_unlink_decrement_maintains_stored_count_ge_live_links()
{
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_multi_stage_coherence.h5");
    let (root_addr, ds_addr) =
        build_v1_contiguous_dataset_image(&path, 256, &[10, 20, 30, 40], Some("alpha_01"));

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let addresses = engine.context.address_map();
    let dataset_stored = addresses.to_stored(ds_addr).unwrap();

    let ObjectHeaderChunks::V1(v1_chunks) =
        object_header::read_header_chunks(&engine.image(), ds_addr, addresses, WIDTHS).unwrap()
    else {
        panic!("expected v1 dataset chunks");
    };
    let mut edited_dataset = OhRegion::from_v1_chunks(&v1_chunks, WIDTHS).unwrap();
    support::replace_compact_attribute(
        &mut edited_dataset,
        "tag",
        &AttrValue::String("beta_002".into()),
    );
    let V1ObjectRevisionPlan::Ready(dataset_revision) = V1ObjectRevisionPlan::plan(
        v1_chunks,
        WIDTHS,
        V1ObjectRevisionSpec::default()
            .with_increment(1)
            .with_stage_3b(edited_dataset)
            .with_decrement(1),
        ChunkZeroRetention::None,
    )
    .unwrap() else {
        panic!("expected Ready multi-stage v1 revision");
    };

    let root_chunks = support::read_object_chunks(&engine, root_addr);
    let mut root_stage_3b = OhRegion::from_chunks(&root_chunks, WIDTHS).unwrap();
    let alias_link = write::Link::hard(
        WIDTHS.offsets,
        "alias",
        dataset_stored,
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    root_stage_3b
        .push_raw_record(MessageType::LINK, MessageFlags::NONE, 0, &alias_link)
        .unwrap();
    let mut root_stage_3c = root_stage_3b.empty_like();
    let mut pos = 0;
    while let Some(record) = root_stage_3b.next_record(pos).unwrap() {
        let range = record.range();
        let is_data = record.msg_type() == MessageType::LINK
            && LinkMessageView::decode_frame(record.body(), WIDTHS.offsets)
                .is_ok_and(|view| view.name_bytes() == b"data");
        if !is_data {
            root_stage_3c.push_bytes(&root_stage_3b[range.clone()]);
        }
        pos = range.end;
    }
    let V2ObjectRevisionPlan::Ready(root_revision) = V2ObjectRevisionPlan::plan(
        root_chunks,
        WIDTHS,
        V2ObjectRevisionSpec::default()
            .with_stage_3b(root_stage_3b)
            .with_stage_3c(root_stage_3c),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap() else {
        panic!("expected Ready v2 root revision");
    };

    let base_bytes = engine.image.disk_bytes().unwrap();
    disk_log::start();
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            dataset_revision.write_phase_one(phase_one, &mut switches)?;
            root_revision.write_phase_one(phase_one, &mut switches)?;
            Ok(switches)
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let live_links = live_link_count_to_address(&file, ds_addr.get());
        if live_links == 0 {
            return Err("dataset lost all live links mid-commit".into());
        }
        let stored_count = read_v1_reference_count(state.bytes(), ds_addr)?;
        if stored_count < live_links {
            return Err(format!(
                "stored_count={stored_count} < live_links={live_links}"
            ));
        }
        let live_name = if file.dataset("alias").is_ok() {
            "alias"
        } else {
            "data"
        };
        let ds = file
            .dataset(live_name)
            .map_err(|e| format!("open {live_name:?} failed: {e:?}"))?;
        if ds.read::<i32>().map_err(|e| format!("{e:?}"))? != [10, 20, 30, 40] {
            return Err("corrupt dataset values".into());
        }
        let AttrValue::String(tag) = ds
            .attr("tag")
            .map_err(|e| format!("{e:?}"))?
            .unwrap()
            .value()
            .map_err(|e| format!("{e:?}"))?
        else {
            return Err("unexpected tag type".into());
        };
        observed.insert((stored_count, live_links, tag));
        Ok(())
    });
    report.assert_clean("v1-multi-stage-coherence");
    assert!(observed.contains(&(1, 1, "alpha_01".into())));
    assert!(observed.contains(&(2, 1, "alpha_01".into())));
    assert!(observed.contains(&(2, 2, "beta_002".into())));
    assert!(observed.contains(&(2, 1, "beta_002".into())));
    assert!(observed.contains(&(1, 1, "beta_002".into())));
}

#[test]
fn undersized_v1_non_root_relocates_once_under_v2_parent_and_rejects_multi_link_or_zero_count() {
    let dir = tempfile::tempdir().unwrap();
    let narrow_widths = FormatWidths::from_sizes(2, 8).unwrap();
    let narrow_tu = Widths::new(2, 8);
    let min_chunk_zero =
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(narrow_widths, 0).unwrap();
    let narrow_link_info = LinkInfoMessage::compact(OffsetWidth::Two, None, false)
        .to_bytes()
        .unwrap();
    let make_narrow_link = |name: &str, target: u64| {
        write::Link::hard(
            OffsetWidth::Two,
            name,
            RelativeAddress::new(target),
            None,
            CharacterSet::Ascii,
        )
        .unwrap()
        .to_bytes()
    };

    let single_path = dir.path().join("undersized_v1_rc1.h5");
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(narrow_tu).build().len();
    image.append(&vec![0u8; sb_len]);
    let child_bytes = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(
            RecordType::LINK_INFO,
            &pad_v1(narrow_link_info.clone()),
        ))
        .build();
    assert!(child_bytes.len() < min_chunk_zero);
    let child_addr = image.append_aligned(&child_bytes, 8) as u64;
    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &narrow_link_info),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &make_narrow_link("sub", child_addr)),
        ],
        128,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(narrow_tu)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&single_path, image.build()).unwrap();

    let file = crate::reader::test_util::open_rw(&single_path).unwrap();
    file.group("sub")
        .unwrap()
        .set_attr("tag", AttrValue::String("relocated_v1".into()))
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let relocated_addr = support::group_header_address(&single_path, "sub");
    assert_ne!(relocated_addr.get(), child_addr);

    let file = crate::reader::test_util::open_rw(&single_path).unwrap();
    file.group("sub")
        .unwrap()
        .set_attr("second", AttrValue::I32(99))
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    assert_eq!(
        support::group_header_address(&single_path, "sub"),
        relocated_addr
    );
    let reopened = File::open(&single_path).unwrap();
    let sub = reopened.group("sub").unwrap();
    assert_eq!(
        crate::reader::attrs_map(sub.attrs().unwrap()).get("tag"),
        Some(&AttrValue::String("relocated_v1".into()))
    );
    assert_eq!(
        crate::reader::attrs_map(sub.attrs().unwrap()).get("second"),
        Some(&AttrValue::I32(99))
    );
    drop(sub);
    reopened.close().unwrap();

    for (label, ref_count) in [("multi_link", 2u32), ("zero_count", 0u32)] {
        let reject_path = dir.path().join(format!("undersized_v1_{label}.h5"));
        let mut image = Image::new();
        image.append(&vec![0u8; sb_len]);
        let child_bytes = v1_header::Header::new()
            .reference_count(ref_count)
            .message(Message::new(
                RecordType::LINK_INFO,
                &pad_v1(narrow_link_info.clone()),
            ))
            .build();
        assert!(child_bytes.len() < min_chunk_zero);
        let child_addr = image.append_aligned(&child_bytes, 8) as u64;
        let mut root_msgs = vec![
            Message::new(RecordType::LINK_INFO, &narrow_link_info),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(RecordType::LINK, &make_narrow_link("a", child_addr)),
        ];
        if ref_count > 1 {
            root_msgs.push(Message::new(
                RecordType::LINK,
                &make_narrow_link("b", child_addr),
            ));
        }
        let root_bytes = build_v2_header_bytes(root_msgs, 128);
        let root_addr = image.append_aligned(&root_bytes, 512) as u64;
        let eof = image.as_bytes().len() as u64;
        let sb = v2_superblock::Superblock::new(narrow_tu)
            .root_header_address(root_addr)
            .eof_address(eof)
            .build();
        image.place(0, &sb);
        fs::write(&reject_path, image.build()).unwrap();

        let before = fs::read(&reject_path).unwrap();
        let file = crate::reader::test_util::open_rw(&reject_path).unwrap();
        file.group("a")
            .unwrap()
            .set_attr("tag", AttrValue::String("cannot_relocate".into()))
            .unwrap();
        let err = file.commit().unwrap_err();
        let Error::EditUnsupported(reason) = err else {
            panic!("expected EditUnsupported for {label}, got {err:?}");
        };
        if ref_count > 1 {
            assert_eq!(
                reason,
                "cannot relocate an undersized object header with multiple hard links"
            );
        } else {
            assert_eq!(reason, "object header has a zero stored reference count");
        }
        drop(file);
        assert_eq!(fs::read(&reject_path).unwrap(), before);
    }
}

#[rstest]
#[case::v0_superblock(SuperblockVersion::Zero)]
#[case::v1_superblock(SuperblockVersion::One)]
#[case::v2_superblock(SuperblockVersion::Two)]
fn undersized_v1_root_relocates_once_and_stays_fixed(#[case] version: SuperblockVersion) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("undersized_v1_root_{version:?}.h5"));
    let min_chunk_zero = ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(WIDTHS, 0).unwrap();

    let mut image = Image::new();
    let sb_len = match version {
        SuperblockVersion::Zero => v0_superblock::Superblock::new(Widths::EIGHT).build().len(),
        SuperblockVersion::One => v0_superblock::Superblock::new(Widths::EIGHT)
            .version_1()
            .build()
            .len(),
        SuperblockVersion::Two | SuperblockVersion::Three => {
            v2_superblock::Superblock::new(Widths::EIGHT).build().len()
        }
    };
    image.append(&vec![0u8; sb_len]);

    let root_bytes = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(
            RecordType::GROUP_INFO,
            &pad_v1(group_info_bytes()),
        ))
        .build();
    assert!(root_bytes.len() < min_chunk_zero);
    let old_root_addr = image.append_aligned(&root_bytes, 8) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = match version {
        SuperblockVersion::Zero => v0_superblock::Superblock::new(Widths::EIGHT)
            .root_group(0, old_root_addr)
            .eof_address(eof)
            .build(),
        SuperblockVersion::One => v0_superblock::Superblock::new(Widths::EIGHT)
            .version_1()
            .root_group(0, old_root_addr)
            .eof_address(eof)
            .build(),
        SuperblockVersion::Two | SuperblockVersion::Three => {
            v2_superblock::Superblock::new(Widths::EIGHT)
                .root_header_address(old_root_addr)
                .eof_address(eof)
                .build()
        }
    };
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.root()
        .set_attr("first", AttrValue::String("relocate_v1_root".into()))
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let relocated_root = File::open(&path).unwrap().superblock().root_group_address();
    assert_ne!(relocated_root.get(), old_root_addr);
    let relocated_chunks = object_header::read_header_chunks(
        &BytesSource::new(fs::read(&path).unwrap()),
        PhysicalAddress::new(relocated_root.get()),
        AddressMap::from_effective_base(BaseAddress::ZERO),
        WIDTHS,
    )
    .unwrap();
    let ObjectHeaderChunks::V1(relocated_v1) = relocated_chunks else {
        panic!("expected relocated root to stay version 1");
    };
    let relocated_span = relocated_v1[0].span;
    assert!(relocated_span.within_single_physical_sector());
    assert!(relocated_span.length() <= PHYSICAL_SECTOR_SIZE);

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.root().set_attr("second", AttrValue::I32(7)).unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address(), relocated_root);
    let attrs = crate::reader::attrs_map(reopened.root().attrs().unwrap());
    assert_eq!(
        attrs.get("first"),
        Some(&AttrValue::String("relocate_v1_root".into()))
    );
    assert_eq!(attrs.get("second"), Some(&AttrValue::I32(7)));
    reopened.close().unwrap();
}

#[test]
fn non_symbol_table_v1_group_supports_creations_replacements_and_deletions_on_fixed_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_non_symbol_table_group.h5");
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let raw: Vec<u8> = [1_i32, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = image.append_aligned(&raw, 8) as u64;
    let dt = datatype_i32_le_bytes();
    let ds = dataspace_bytes(&[2], None);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64);
    let leaf_bytes = build_v1_root_block_bytes(
        1,
        128,
        &[
            (MessageType::DATATYPE, &dt),
            (MessageType::DATASPACE, &ds),
            (MessageType::DATA_LAYOUT, &dl),
        ],
    );
    let leaf_addr = image.append_aligned(&leaf_bytes, 512) as u64;

    let link_info = compact_link_info_bytes();
    let group_info = group_info_bytes();
    let leaf_link = hard_link_bytes("old_leaf", leaf_addr);
    let root_bytes = build_v1_root_block_bytes(
        1,
        256,
        &[
            (MessageType::LINK_INFO, &link_info),
            (MessageType::GROUP_INFO, &group_info),
            (MessageType::LINK, &leaf_link),
        ],
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v0_root_file(&path, image, root_addr);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut created = DatasetBuilder::new("created");
    created.with_data::<i32>(&[10, 20, 30]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("created").unwrap(), created)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("old_leaf").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    assert_eq!(
        reopened.dataset("created").unwrap().read::<i32>().unwrap(),
        [10, 20, 30]
    );
    let err = reopened.dataset("old_leaf").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = err else {
        panic!("expected PathNotFound for deleted leaf, got {err:?}");
    };
    assert_eq!(missing, "old_leaf");
    reopened.close().unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut replacement = DatasetBuilder::new("created");
    replacement.with_data::<i32>(&[99, 100]);
    engine
        .delete(&ObjectPathBuf::parse("created").unwrap())
        .unwrap();
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("created").unwrap(), replacement)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    assert_eq!(
        reopened.dataset("created").unwrap().read::<i32>().unwrap(),
        [99, 100]
    );
    reopened.close().unwrap();
}

#[test]
fn symbol_table_v1_group_routes_attribute_edits_link_mutations_and_deletions_fixed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_symbol_table_routing.h5");
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let mut heap_segment = LocalHeapSegment::of_names(0, &[""]);
    heap_segment
        .bytes
        .resize(heap_segment.bytes.len().next_multiple_of(8), 0);
    heap_segment.at = image.append_aligned(&heap_segment.bytes, 8) as u64;
    let heap_addr = image.append_aligned(&heap_segment.header(Widths::EIGHT), 8) as u64;
    let tree =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0], &[], Widths::EIGHT);
    let btree_addr = image.append_aligned(&tree, 8) as u64;
    let mut sym_body = Vec::with_capacity(16);
    sym_body.extend_from_slice(&btree_addr.to_le_bytes());
    sym_body.extend_from_slice(&heap_addr.to_le_bytes());
    let init_attr = attr_bytes("init", &AttrValue::I32(1));
    let sym_group_bytes = build_v1_root_block_bytes(
        1,
        128,
        &[
            (MessageType::SYMBOL_TABLE, &sym_body),
            (MessageType::ATTRIBUTE, &init_attr),
        ],
    );
    let sym_group_addr = image.append_aligned(&sym_group_bytes, 512) as u64;

    let root_bytes = build_v2_header_bytes(
        vec![
            Message::new(RecordType::LINK_INFO, &compact_link_info_bytes()),
            Message::new(RecordType::GROUP_INFO, &group_info_bytes()),
            Message::new(
                RecordType::LINK,
                &hard_link_bytes("legacy_group", sym_group_addr),
            ),
        ],
        128,
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v2_root_file(&path, image, root_addr);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("legacy_group").unwrap(),
            "added",
            AttrValue::I32(2),
        )
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    assert_eq!(
        support::group_header_address(&path, "legacy_group").get(),
        sym_group_addr
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        crate::reader::attrs_map(reopened.group("legacy_group").unwrap().attrs().unwrap())
            .get("added"),
        Some(&AttrValue::I32(2))
    );
    reopened.close().unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut ds = DatasetBuilder::new("child");
    ds.with_data::<i32>(&[1]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("legacy_group/child").unwrap(), ds)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    assert_eq!(
        support::group_header_address(&path, "legacy_group").get(),
        sym_group_addr
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset("legacy_group/child")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1]
    );
    reopened.close().unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .delete(&ObjectPathBuf::parse("legacy_group").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert!(matches!(
        reopened.group("legacy_group"),
        Err(Error::Format(FormatError::PathNotFound(_)))
    ));
    reopened.close().unwrap();

    let mut leaf_image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    leaf_image.append(&vec![0u8; sb_len]);
    let mut heap_segment = LocalHeapSegment::of_names(0, &["", "entry"]);
    heap_segment
        .bytes
        .resize(heap_segment.bytes.len().next_multiple_of(8), 0);
    heap_segment.at = leaf_image.append_aligned(&heap_segment.bytes, 8) as u64;
    let heap_addr = leaf_image.append_aligned(&heap_segment.header(Widths::EIGHT), 8) as u64;
    let raw: Vec<u8> = [7_i32, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = leaf_image.append_aligned(&raw, 8) as u64;
    let dt = datatype_i32_le_bytes();
    let ds = dataspace_bytes(&[2], None);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64);
    let leaf_bytes = build_v1_root_block_bytes(
        1,
        128,
        &[
            (MessageType::DATATYPE, &dt),
            (MessageType::DATASPACE, &ds),
            (MessageType::DATA_LAYOUT, &dl),
        ],
    );
    let leaf_addr = leaf_image.append_aligned(&leaf_bytes, 512) as u64;
    let snod = symbol_table::node(
        &[symbol_table::Entry::new(
            heap_segment.offset_of(1),
            leaf_addr,
        )],
        Widths::EIGHT,
    );
    let snod_addr = leaf_image.append_aligned(&snod, 8) as u64;
    let tree = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, heap_segment.offset_of(1)],
        &[snod_addr],
        Widths::EIGHT,
    );
    let btree_addr = leaf_image.append_aligned(&tree, 8) as u64;
    let mut sym_body = Vec::with_capacity(16);
    sym_body.extend_from_slice(&btree_addr.to_le_bytes());
    sym_body.extend_from_slice(&heap_addr.to_le_bytes());
    let root_bytes = build_v1_root_block_bytes(1, 128, &[(MessageType::SYMBOL_TABLE, &sym_body)]);
    let root_addr = leaf_image.append_aligned(&root_bytes, 512) as u64;
    let entry_path = dir.path().join("v1_symbol_table_with_entry.h5");
    write_v0_root_file(&entry_path, leaf_image, root_addr);

    let opened = File::open(&entry_path).unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(_),
        ..
    } = opened.dataset("entry").unwrap().layout().unwrap()
    else {
        panic!("expected contiguous layout");
    };
    opened.close().unwrap();

    let mut engine = support::open_engine(
        &entry_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("entry").unwrap(),
            "k",
            AttrValue::I32(5),
        )
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    assert_eq!(
        support::dataset_header_address(&entry_path, "entry").get(),
        leaf_addr
    );
    let reopened = File::open(&entry_path).unwrap();
    assert_eq!(
        crate::reader::attrs_map(reopened.dataset("entry").unwrap().attrs().unwrap()).get("k"),
        Some(&AttrValue::I32(5))
    );
    reopened.close().unwrap();
}

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings};
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::ObjectHeaderAnchor;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::write;
use rstest::rstest;
use test_util::disk_log::{self, IoEvent, Synchronization};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};

use super::support::{self, FixtureKind};
use crate::attribute_request::AttributeName;
use crate::edit::WriteEngine;
use crate::edit::commit::fixed_header::FixedHeaderSwitches;
use crate::edit::object_header::in_place::{
    BatchInPlaceOutcome, InPlaceDecline, InPlaceRewriteBatch,
};
use crate::edit::object_header::{self, OhChunk, OhRegion, TimestampUpdate};
use crate::image::WriteBuffering;
use crate::source::{BytesSource, MetadataCacheConfig, Source};
use crate::{File, FileBuilder, LibVer, SyncPolicy};

fn apply_file_space_settings(builder: &mut FileBuilder, kind: FixtureKind) {
    match kind {
        FixtureKind::NonPersistentNone => {
            builder.with_file_space_settings(FileSpaceSettings::none());
        }
        FixtureKind::NonPersistentFsmAggr => {
            builder.with_file_space_settings(
                FileSpaceSettings::fsm_aggr()
                    .with_persistence(false)
                    .with_threshold(1),
            );
        }
        FixtureKind::NonPersistentPage => {
            builder.with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(false)
                    .with_page_size(FileSpacePageSize::try_from(512).unwrap())
                    .with_threshold(1),
            );
        }
        FixtureKind::PersistentFsmAggr => {
            builder.with_file_space_settings(
                FileSpaceSettings::fsm_aggr()
                    .with_persistence(true)
                    .with_threshold(1),
            );
        }
        FixtureKind::PersistentPage => {
            builder.with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(true)
                    .with_page_size(FileSpacePageSize::try_from(512).unwrap())
                    .with_threshold(1),
            );
        }
    }
}

fn replace_compact_attribute(region: &mut OhRegion, name: &str, value: &AttrValue) {
    let widths = region.widths();
    let encoded_message = AttributeName::try_from(name)
        .unwrap()
        .build_value(value)
        .unwrap();
    let body = write::AttributeBody::new(&encoded_message, widths)
        .unwrap()
        .to_bytes()
        .unwrap();
    let mut updated = OhRegion::empty(widths, region.props());
    let mut pos = 0;
    let mut replaced = false;
    while let Some(record) = region.next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if record.msg_type() == MessageType::ATTRIBUTE
            && AttributeMessage::parse_name(record.body())
                .unwrap()
                .into_value()
                == name
        {
            updated
                .push_raw_record(
                    MessageType::ATTRIBUTE,
                    record.flags(),
                    record.creation_index().unwrap_or(0),
                    &body,
                )
                .unwrap();
            replaced = true;
        } else {
            updated.push_bytes(&region[range]);
        }
    }
    assert!(replaced, "attribute {name:?} not found in region");
    *region = updated;
}

fn object_address(path: &Path, name: &str) -> PhysicalAddress {
    let file = File::open(path).unwrap();
    let addr = file.dataset(name).unwrap().header_address().unwrap();
    drop(file);
    PhysicalAddress::new(addr)
}

fn read_object_chunks(engine: &WriteEngine, addr: PhysicalAddress) -> Vec<OhChunk> {
    object_header::read_oh_chunks(
        &engine.image(),
        addr,
        engine.context.address_map(),
        engine.context.widths(),
    )
    .unwrap()
}

fn build_single_sector_dataset_file(path: &Path, kind: FixtureKind, userblock: u64) {
    let mut builder = FileBuilder::new();
    apply_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
        builder.with_userblock_content(b"option-a-userblock");
    }
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String("alpha_01".into()));
    builder.write(path).unwrap();
}

fn build_split_header_dataset_file(path: &Path) -> (PhysicalAddress, PhysicalAddress) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("a", AttrValue::U32(1))
        .set_attr("b", AttrValue::String("old_val!".into()));
    builder.write(path).unwrap();

    let addr = object_address(path, "data");
    let mut engine = support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let chunks = read_object_chunks(&engine, addr);
    assert_eq!(chunks.len(), 1);
    let root_span = chunks[0].span;
    let prefix = chunks[0].props();
    let raw_chunk0 = engine
        .image
        .read_exact_at(root_span.start().get(), root_span.length() as usize)
        .unwrap();
    let (parsed_root, _) = ObjectHeaderRootChunk::parse_prefix(&raw_chunk0).unwrap();

    let (region, start) = chunks[0].message_region();
    let all_records = &region[start..];

    let min_body = ObjectHeaderContinuationChunk::new(prefix.layout, widths, all_records).unwrap();
    let body_len = (min_body.encoded_len() + 32) as u64;
    assert!(body_len <= 512);
    let body_chunk =
        ObjectHeaderContinuationChunk::with_length(prefix.layout, widths, body_len, all_records)
            .unwrap();
    let body_bytes = body_chunk.to_bytes().unwrap();

    let pad_len = (512 - (engine.image.len() % 512)) % 512;
    if pad_len > 0 {
        let _ = engine.append(&vec![0u8; pad_len as usize]).unwrap();
    }
    let body_phys = PhysicalAddress::new(engine.append(&body_bytes).unwrap());
    let body_stored = engine.context.address_map().to_stored(body_phys).unwrap();
    let continuation = ObjectHeaderContinuation::new(body_stored, body_len, widths).unwrap();
    let anchor = ObjectHeaderAnchor::new(
        prefix,
        widths,
        parsed_root.prefix().size_width(),
        root_span.length(),
        &[],
        continuation,
    )
    .unwrap();
    let anchor_bytes = anchor.to_bytes().unwrap();
    assert_eq!(anchor_bytes.len() as u64, root_span.length());
    engine
        .write_at(root_span.start().get(), &anchor_bytes)
        .unwrap();
    engine
        .publish_eof_only(PhysicalAddress::new(engine.image.len()))
        .unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(path).unwrap();
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        file.dataset("data")
            .unwrap()
            .attr("a")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::U32(1)
    );
    assert_eq!(
        file.dataset("data")
            .unwrap()
            .attr("b")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::String("old_val!".into())
    );
    drop(file);

    (root_span.start(), body_phys)
}

#[rstest]
#[case::non_persistent_none_always(FixtureKind::NonPersistentNone, SyncPolicy::Always, 0)]
#[case::persistent_fsm_aggr_always(FixtureKind::PersistentFsmAggr, SyncPolicy::Always, 0)]
#[case::persistent_page_always(FixtureKind::PersistentPage, SyncPolicy::Always, 0)]
#[case::persistent_fsm_aggr_on_close(FixtureKind::PersistentFsmAggr, SyncPolicy::OnClose, 0)]
#[case::persistent_fsm_aggr_userblock_512(FixtureKind::PersistentFsmAggr, SyncPolicy::Always, 512)]
fn option_a_single_sector_chunk_zero_rewrite_updates_attribute_with_one_write_zero_allocs_and_zero_superblock_writes(
    #[case] kind: FixtureKind,
    #[case] policy: SyncPolicy,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("option_a_root.h5");
    build_single_sector_dataset_file(&path, kind, userblock);

    let addr = object_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let reused_before = engine.space.reused_allocations();
    let chunks = read_object_chunks(&engine, addr);
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].span.within_single_physical_sector());
    assert!(chunks[0].span.length() <= 512);

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "tag",
                &AttrValue::String("beta_2".into()),
            );
            block.apply_timestamp_update(TimestampUpdate::CurrentTime)?;
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected Option A encoding for single-sector dataset header");
    };
    assert_eq!(writes.len(), 1);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    let write_events: Vec<_> = recording
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => Some((index, offset, requested)),
            _ => None,
        })
        .collect();
    assert_eq!(
        write_events.len(),
        1,
        "Option A rewrite must emit exactly one write_at: {recording:?}"
    );
    let (write_index, offset, requested) = write_events[0];
    assert_eq!(offset, chunks[0].span.start().get());
    assert_eq!(requested as u64, chunks[0].span.length());
    assert!(requested <= 512);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert!(support::resize_event_indices(&recording).is_empty());
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);

    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    match policy {
        SyncPolicy::Always => {
            assert_eq!(syncs.len(), 1);
            assert!(write_index < syncs[0]);
        }
        SyncPolicy::OnClose => {
            assert!(syncs.is_empty());
        }
    }

    engine.close_session(false).unwrap();
    drop(engine);

    if userblock > 0 {
        let raw = fs::read(&path).unwrap();
        assert!(raw.starts_with(b"option-a-userblock"));
    }
    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("beta_2".into())
    );
    drop(reopened);
}

#[test]
fn option_a_ochk_continuation_block_rewrite_updates_body_without_touching_chunk_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("option_a_ochk.h5");
    let (root_addr, body_addr) = build_split_header_dataset_file(&path);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let chunks = read_object_chunks(&engine, root_addr);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[1].span.start(), body_addr);
    assert!(chunks[1].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[1], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "b",
                &AttrValue::String("updated_ochk_value".into()),
            );
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected Option A encoding for single-sector OCHK block");
    };
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].range(), chunks[1].span);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    let write_events: Vec<_> = recording
        .events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, IoEvent::Write { .. }))
        .collect();
    assert_eq!(write_events.len(), 1);
    assert_eq!(
        support::write_event_indices_overlapping(&recording, chunks[1].span),
        vec![write_events[0].0]
    );
    assert!(support::write_event_indices_overlapping(&recording, chunks[0].span).is_empty());
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(
        support::sync_event_indices(&recording, Synchronization::All).len(),
        1
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("a").unwrap().unwrap().value().unwrap(),
        AttrValue::U32(1)
    );
    assert_eq!(
        dataset.attr("b").unwrap().unwrap().value().unwrap(),
        AttrValue::String("updated_ochk_value".into())
    );
    drop(reopened);
}

#[test]
fn option_a_multiple_edits_to_same_block_merge_into_one_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("option_a_merge.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3])
        .set_attr("a", AttrValue::U32(1))
        .set_attr("b", AttrValue::U32(2));
    builder.write(&path).unwrap();

    let addr = object_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let sb_range = support::superblock_range(&engine);
    let chunks = read_object_chunks(&engine, addr);
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            replace_compact_attribute(block.records_mut(), "a", &AttrValue::U32(10));
            Ok(())
        })
        .unwrap();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            replace_compact_attribute(block.records_mut(), "b", &AttrValue::U32(20));
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("merged edits should fit in single-sector block");
    };
    assert_eq!(writes.len(), 1);

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();

    let write_count = recording
        .events
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();
    assert_eq!(write_count, 1);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![1, 2, 3]);
    assert_eq!(
        dataset.attr("a").unwrap().unwrap().value().unwrap(),
        AttrValue::U32(10)
    );
    assert_eq!(
        dataset.attr("b").unwrap().unwrap().value().unwrap(),
        AttrValue::U32(20)
    );
    drop(reopened);
}

#[test]
fn declined_straddling_and_overflowing_blocks_leave_file_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let overflow_path = dir.path().join("overflow.h5");
    build_single_sector_dataset_file(&overflow_path, FixtureKind::PersistentFsmAggr, 0);
    let before_overflow = fs::read(&overflow_path).unwrap();

    let addr = object_address(&overflow_path, "data");
    let engine = support::open_engine(
        &overflow_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let chunks = read_object_chunks(&engine, addr);
    assert!(chunks[0].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "tag",
                &AttrValue::String("a_much_longer_value_that_exceeds_block_length".into()),
            );
            Ok(())
        })
        .unwrap();
    assert_eq!(
        batch.encode_all().unwrap(),
        BatchInPlaceOutcome::Declined {
            span: chunks[0].span,
            reason: InPlaceDecline::ExceedsBlockLength,
        }
    );
    drop(engine);
    assert_eq!(fs::read(&overflow_path).unwrap(), before_overflow);

    let straddle_path = dir.path().join("straddle.h5");
    let mut found_straddle = false;
    for pad_len in (0..450).step_by(16) {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(FileSpaceSettings::none());
        builder.with_libver_bounds(LibVer::V110, LibVer::V114);
        builder
            .create_dataset("pad")
            .with_data::<u8>(&[0xAA; 8])
            .set_attr("pad_attr", AttrValue::String("x".repeat(pad_len)));
        builder
            .create_dataset("target")
            .with_data::<i32>(&[7, 8, 9])
            .set_attr("tag", AttrValue::String("hello".into()));
        builder.write(&straddle_path).unwrap();

        let addr = object_address(&straddle_path, "target");
        let engine = support::open_engine(
            &straddle_path,
            SyncPolicy::Always,
            Some(WriteBuffering::Unbuffered),
            MetadataCacheConfig::disabled(),
        );
        let chunks = read_object_chunks(&engine, addr);
        if !chunks[0].span.within_single_physical_sector() {
            let before_straddle = fs::read(&straddle_path).unwrap();
            let mut batch = InPlaceRewriteBatch::new();
            batch
                .edit_chunk(&chunks[0], engine.context.widths(), |block| {
                    replace_compact_attribute(
                        block.records_mut(),
                        "tag",
                        &AttrValue::String("world".into()),
                    );
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                batch.encode_all().unwrap(),
                BatchInPlaceOutcome::Declined {
                    span: chunks[0].span,
                    reason: InPlaceDecline::StraddlesPhysicalSector,
                }
            );
            drop(engine);
            assert_eq!(fs::read(&straddle_path).unwrap(), before_straddle);
            found_straddle = true;
            break;
        }
        drop(engine);
    }
    assert!(
        found_straddle,
        "expected a straddling target header fixture"
    );
}

#[test]
fn option_a_single_sector_chunk_zero_rewrite_survives_power_loss_without_tearing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_root.h5");
    build_single_sector_dataset_file(&path, FixtureKind::PersistentFsmAggr, 0);

    let addr = object_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let chunks = read_object_chunks(&engine, addr);
    assert!(chunks[0].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "tag",
                &AttrValue::String("gamma_02".into()),
            );
            block.apply_timestamp_update(TimestampUpdate::Touch(1_700_000_000))?;
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected Option A encoding");
    };
    let base_bytes = engine.image.disk_bytes().unwrap();

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if !state.torn_operations().is_empty() {
            return Err(format!(
                "single-sector Option A write must never tear: {:?}",
                state.torn_operations()
            ));
        }
        let verified =
            object_header::read_oh_chunks(&BytesSource::new(state.bytes()), addr, base_map, widths)
                .map_err(|error| format!("chunk checksum verification failed: {error:?}"))?;
        if verified.len() != 1 {
            return Err(format!("expected 1 chunk, got {}", verified.len()));
        }
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let dataset = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?;
        let values = dataset
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values != vec![10, 20, 30, 40] {
            return Err(format!("corrupt dataset values: {values:?}"));
        }
        let attr = dataset
            .attr("tag")
            .map_err(|error| format!("attr read failed: {error:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|error| format!("attr value failed: {error:?}"))?;
        match attr {
            Some(AttrValue::String(value)) if value == "alpha_01" || value == "gamma_02" => {
                observed.insert(value);
                Ok(())
            }
            other => Err(format!("unexpected tag attribute value: {other:?}")),
        }
    });

    report.assert_clean("option-a-chunk-zero");
    assert_eq!(
        observed,
        ["alpha_01", "gamma_02"]
            .into_iter()
            .map(str::to_string)
            .collect::<BTreeSet<_>>()
    );
}

#[test]
fn option_a_ochk_continuation_block_rewrite_survives_power_loss_without_tearing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_ochk.h5");
    let (root_addr, _body_addr) = build_split_header_dataset_file(&path);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let chunks = read_object_chunks(&engine, root_addr);
    assert_eq!(chunks.len(), 2);
    assert!(chunks[1].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[1], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "b",
                &AttrValue::String("new_val!".into()),
            );
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected Option A encoding for OCHK block");
    };
    let base_bytes = engine.image.disk_bytes().unwrap();

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if !state.torn_operations().is_empty() {
            return Err(format!(
                "single-sector OCHK Option A write must never tear: {:?}",
                state.torn_operations()
            ));
        }
        let verified = object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            root_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("chunk checksum verification failed: {error:?}"))?;
        if verified.len() != 2 {
            return Err(format!("expected 2 chunks, got {}", verified.len()));
        }
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let dataset = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?;
        let values = dataset
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values != vec![10, 20, 30, 40] {
            return Err(format!("corrupt dataset values: {values:?}"));
        }
        let attr_a = dataset
            .attr("a")
            .map_err(|error| format!("attr a read failed: {error:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|error| format!("attr a value failed: {error:?}"))?;
        if attr_a != Some(AttrValue::U32(1)) {
            return Err("attribute a was corrupted".into());
        }
        let attr_b = dataset
            .attr("b")
            .map_err(|error| format!("attr b read failed: {error:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|error| format!("attr b value failed: {error:?}"))?;
        match attr_b {
            Some(AttrValue::String(value)) if value == "old_val!" || value == "new_val!" => {
                observed.insert(value);
                Ok(())
            }
            other => Err(format!("unexpected attr b value: {other:?}")),
        }
    });

    report.assert_clean("option-a-ochk");
    assert_eq!(
        observed,
        ["old_val!", "new_val!"]
            .into_iter()
            .map(str::to_string)
            .collect::<BTreeSet<_>>()
    );
}

#[test]
fn option_a_multi_block_commit_survives_power_loss_with_per_object_atomicity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_multi_block.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("first")
        .with_data::<i32>(&[1, 2])
        .set_attr("tag", AttrValue::String("old1".into()));
    builder
        .create_dataset("second")
        .with_data::<i32>(&[3, 4])
        .set_attr("tag", AttrValue::String("old2".into()));
    builder.write(&path).unwrap();

    let first_addr = object_address(&path, "first");
    let second_addr = object_address(&path, "second");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let first_chunks = read_object_chunks(&engine, first_addr);
    let second_chunks = read_object_chunks(&engine, second_addr);
    assert!(first_chunks[0].span.within_single_physical_sector());
    assert!(second_chunks[0].span.within_single_physical_sector());

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&first_chunks[0], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "tag",
                &AttrValue::String("new1".into()),
            );
            Ok(())
        })
        .unwrap();
    batch
        .edit_chunk(&second_chunks[0], widths, |block| {
            replace_compact_attribute(
                block.records_mut(),
                "tag",
                &AttrValue::String("new2".into()),
            );
            Ok(())
        })
        .unwrap();
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected Option A encoding for both datasets");
    };
    assert_eq!(writes.len(), 2);
    let base_bytes = engine.image.disk_bytes().unwrap();

    disk_log::start();
    engine
        .execute_fixed_header_switches(FixedHeaderSwitches {
            object_and_link_switches: writes,
            ..FixedHeaderSwitches::default()
        })
        .unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if !state.torn_operations().is_empty() {
            return Err(format!(
                "single-sector Option A writes must never tear: {:?}",
                state.torn_operations()
            ));
        }
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            first_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("first header checksum failed: {error:?}"))?;
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            second_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("second header checksum failed: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let first = file
            .dataset("first")
            .map_err(|error| format!("first open failed: {error:?}"))?;
        let second = file
            .dataset("second")
            .map_err(|error| format!("second open failed: {error:?}"))?;
        if first
            .read::<i32>()
            .map_err(|error| format!("first read failed: {error:?}"))?
            != vec![1, 2]
        {
            return Err("first dataset data corrupted".into());
        }
        if second
            .read::<i32>()
            .map_err(|error| format!("second read failed: {error:?}"))?
            != vec![3, 4]
        {
            return Err("second dataset data corrupted".into());
        }
        let Some(AttrValue::String(first_tag)) = first
            .attr("tag")
            .map_err(|error| format!("first attr read failed: {error:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|error| format!("first attr value failed: {error:?}"))?
        else {
            return Err("missing first tag".into());
        };
        let Some(AttrValue::String(second_tag)) = second
            .attr("tag")
            .map_err(|error| format!("second attr read failed: {error:?}"))?
            .map(|attr| attr.value())
            .transpose()
            .map_err(|error| format!("second attr value failed: {error:?}"))?
        else {
            return Err("missing second tag".into());
        };
        if (first_tag != "old1" && first_tag != "new1")
            || (second_tag != "old2" && second_tag != "new2")
        {
            return Err(format!(
                "unexpected tag pair: ({first_tag:?}, {second_tag:?})"
            ));
        }
        observed.insert((first_tag, second_tag));
        Ok(())
    });

    report.assert_clean("option-a-multi-block");
    assert_eq!(
        observed,
        [
            ("old1", "old2"),
            ("new1", "old2"),
            ("old1", "new2"),
            ("new1", "new2"),
        ]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect::<BTreeSet<_>>()
    );
}

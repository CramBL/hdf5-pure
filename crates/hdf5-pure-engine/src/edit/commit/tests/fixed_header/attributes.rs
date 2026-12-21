use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::{Arc, Mutex};

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::{Extent, FreeClass};
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::disk_log::{self, IoEvent, Synchronization};
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::sohm;
use test_util::superblock::v0 as v0_superblock;
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;

use super::support::{self, FixtureKind};
use crate::edit::object_header;
use crate::edit::test_util as edit_test_util;
use crate::edit::{SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT, WriteEngine};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig, OriginalSource};
use crate::{File, FileAccessProperties, FileBuilder, LibVer, Object, SyncPolicy};

fn resolve_physical(engine: &WriteEngine, path: &str) -> PhysicalAddress {
    let opened = engine.opened_source();
    let addr = group_v2::resolve_path_any(
        opened.physical_view(),
        hdf5_pure_format::__private::AccessMode::ReadWrite,
        engine.context.superblock(),
        &ObjectPathBuf::parse(path).as_path(),
    )
    .unwrap();
    PhysicalAddress::new(addr)
}

fn chunk_message_types(chunk: &object_header::OhChunk) -> Vec<MessageType> {
    let mut types = Vec::new();
    let (_, mut pos) = chunk.message_region();
    while let Some(record) = chunk.next_record(pos).unwrap() {
        pos = record.range().end;
        types.push(record.msg_type());
    }
    types
}

fn build_single_sector_file(path: &Path, kind: FixtureKind) {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String("alpha_01".into()));
    builder.write(path).unwrap();
}

#[rstest]
#[case::none(FixtureKind::NonPersistentNone)]
#[case::fsm_aggr(FixtureKind::NonPersistentFsmAggr)]
#[case::page(FixtureKind::NonPersistentPage)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn option_a_attribute_commit_performs_zero_allocations_and_one_single_sector_write(
    #[case] kind: FixtureKind,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("option_a_attr.h5");
    build_single_sector_file(&path, kind);

    let addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = support::superblock_range(&engine);
    let chunks_before = support::read_object_chunks(&engine, addr);
    assert_eq!(chunks_before.len(), 1);
    assert!(chunks_before[0].span.within_single_physical_sector());
    let len_before = engine.image.len();
    let reused_before = engine.space.reused_allocations();
    let gen_before = engine.staged_generation();

    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "tag",
            AttrValue::String("beta_2".into()),
        )
        .unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let write_events: Vec<_> = recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => Some((offset, requested)),
            _ => None,
        })
        .collect();
    assert_eq!(write_events.len(), 1, "expected 1 write: {write_events:?}");
    assert_eq!(write_events[0].0, chunks_before[0].span.start().get());
    assert!(write_events[0].1 <= 512);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    assert_eq!(engine.staged_generation(), gen_before + 1);
    assert!(!engine.has_staged_edits());
    assert!(!engine.proved_free_of_references);

    let sync_count = support::sync_event_indices(&recording, Synchronization::All).len();
    match policy {
        SyncPolicy::Always => assert_eq!(sync_count, 1),
        SyncPolicy::OnClose => assert_eq!(sync_count, 0),
    }

    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "data"), addr);
    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        dataset.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("beta_2".into())
    );
}

#[test]
fn option_a_compact_attribute_commit_skips_allocation_snapshot_with_populated_free_lists() {
    let dir = tempfile::tempdir().unwrap();
    let small_path = dir.path().join("small_free_list.h5");
    let large_path = dir.path().join("large_free_list.h5");

    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, FixtureKind::PersistentFsmAggr);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("tag", AttrValue::String("alpha_01".into()))
        .set_attr("count", AttrValue::I64(1));
    builder.write(&small_path).unwrap();
    fs::copy(&small_path, &large_path).unwrap();

    let addr = support::dataset_header_address(&large_path, "data");
    let mut small = support::open_engine(
        &small_path,
        SyncPolicy::OnClose,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut large = support::open_engine(
        &large_path,
        SyncPolicy::OnClose,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let populate = |engine: &mut WriteEngine, free_count: u64, heap_count: u64| {
        let base_eoa = engine.end_of_allocation().unwrap();
        let synthetic_eoa = RelativeAddress::new(base_eoa.get() + free_count * 128);
        for index in 0..free_count {
            let start = RelativeAddress::new(base_eoa.get() + index * 128);
            engine.space.record_freed(
                synthetic_eoa,
                Extent::new(start, ByteLength::new(64)).unwrap(),
                FreeClass::Dead,
            );
        }
        for index in 0..heap_count {
            let heap_path = ObjectPathBuf::parse(&format!("dataset_{index}"));
            engine.vl_overwrite_heaps.insert(
                heap_path,
                vec![FileRange::new(PhysicalAddress::new(index * 64), 32).unwrap()],
            );
        }
    };
    populate(&mut small, 4, 2);
    populate(&mut large, 512, 64);

    let len_before = large.image.len();
    let reused_before = large.space.reused_allocations();

    for engine in [&mut small, &mut large] {
        engine
            .set_dataset_attr(&ObjectPathBuf::parse("data"), "count", AttrValue::I64(2))
            .unwrap();
        engine
            .set_dataset_attr(
                &ObjectPathBuf::parse("data"),
                "tag",
                AttrValue::String("beta_002".into()),
            )
            .unwrap();
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (small_res, small_measured) =
            allocation::measure("option_a_compact_attr_small_free_list", || small.commit());
        small_res.unwrap();

        let (large_res, large_measured) =
            allocation::measure("option_a_compact_attr_large_free_list", || large.commit());
        large_res.unwrap();

        large
            .remove_dataset_attr(&ObjectPathBuf::parse("data"), "count")
            .unwrap();
        let (remove_res, remove_measured) =
            allocation::measure("option_a_compact_attr_remove_large_free_list", || {
                large.commit()
            });
        remove_res.unwrap();

        let (snapshot_guard, snapshot_control) =
            allocation::measure("option_a_compact_attr_snapshot_control", || {
                (
                    large.space.append_snapshot(),
                    large.vl_overwrite_heaps.clone(),
                )
            });
        drop(snapshot_guard);

        assert!(
            snapshot_control.bytes >= 16_384,
            "control must capture populated free lists and heap map: {snapshot_control}"
        );
        assert_eq!(
            large_measured.bytes, small_measured.bytes,
            "Option A compact attribute commit scaled with free-list size: large={large_measured}, small={small_measured}"
        );
        assert_eq!(
            large_measured.blocks, small_measured.blocks,
            "Option A compact attribute commit block count scaled with free-list size: large={large_measured}, small={small_measured}"
        );
        assert!(
            large_measured.bytes < snapshot_control.bytes,
            "Option A compact edit must skip snapshot capture: edit={large_measured}, control={snapshot_control}"
        );
        assert!(
            remove_measured.bytes < snapshot_control.bytes,
            "Option A compact removal must skip snapshot capture: remove={remove_measured}, control={snapshot_control}"
        );
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        small.commit().unwrap();
        large.commit().unwrap();
        large
            .remove_dataset_attr(&ObjectPathBuf::parse("data"), "count")
            .unwrap();
        large.commit().unwrap();
    }

    assert_eq!(large.image.len(), len_before);
    assert_eq!(large.space.reused_allocations(), reused_before);
    drop(small);
    drop(large);

    assert_eq!(support::dataset_header_address(&large_path, "data"), addr);
    let reopened = File::open(&large_path).unwrap();
    let ds = reopened.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        ds.attr("tag").unwrap().unwrap().value().unwrap(),
        AttrValue::String("beta_002".into())
    );
    assert!(ds.attr("count").unwrap().is_none());
}

#[test]
fn attribute_commit_merges_multiple_edits_per_object_and_partitions_option_a_from_splits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partitioned.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("small")
        .with_data::<i32>(&[1, 2])
        .set_attr("a", AttrValue::U32(1))
        .set_attr("b", AttrValue::U32(2));
    builder
        .create_dataset("growing")
        .with_data::<i32>(&[3, 4])
        .set_attr("k", AttrValue::U32(10));
    builder.write(&path).unwrap();

    let small_addr = support::dataset_header_address(&path, "small");
    let growing_addr = support::dataset_header_address(&path, "growing");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let small_chunks = support::read_object_chunks(&engine, small_addr);
    assert_eq!(small_chunks.len(), 1);
    assert!(small_chunks[0].span.within_single_physical_sector());

    engine
        .set_dataset_attr(&ObjectPathBuf::parse("small"), "a", AttrValue::U32(11))
        .unwrap();
    engine
        .set_dataset_attr(&ObjectPathBuf::parse("small"), "b", AttrValue::U32(22))
        .unwrap();
    engine
        .set_dataset_attr(&ObjectPathBuf::parse("small"), "a", AttrValue::U32(111))
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("growing"),
            "large",
            AttrValue::String("x".repeat(300)),
        )
        .unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let small_writes = support::write_event_indices_overlapping(&recording, small_chunks[0].span);
    assert_eq!(small_writes.len(), 1);
    assert_eq!(support::read_object_chunks(&engine, small_addr).len(), 1);
    assert_eq!(support::read_object_chunks(&engine, growing_addr).len(), 2);

    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "small"), small_addr);
    assert_eq!(
        support::dataset_header_address(&path, "growing"),
        growing_addr
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset("small")
            .unwrap()
            .attr("a")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::U32(111)
    );
    assert_eq!(
        reopened
            .dataset("small")
            .unwrap()
            .attr("b")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::U32(22)
    );
    assert_eq!(
        reopened
            .dataset("growing")
            .unwrap()
            .attr("large")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::String("x".repeat(300))
    );
}

#[test]
fn attribute_commit_edits_root_nested_group_dataset_and_committed_datatype_at_fixed_addresses() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("all_kinds.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.set_attr("root_old", AttrValue::I64(1));
    builder.commit_datatype("mytype", Datatype::i32());
    builder
        .create_group_with("nested", |group| {
            group.set_attr("grp_old", AttrValue::I64(2));
            group
                .create_dataset("ds")
                .with_data::<i32>(&[7, 8, 9])
                .set_attr("ds_old", AttrValue::I64(3));
            Ok(())
        })
        .unwrap();
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let root_addr = resolve_physical(&engine, "");
    let nested_addr = resolve_physical(&engine, "nested");
    let ds_addr = resolve_physical(&engine, "nested/ds");

    engine
        .set_group_attr(&ObjectPathBuf::root(), "root_old", AttrValue::I64(10))
        .unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::root(),
            "root_new",
            AttrValue::String("added".into()),
        )
        .unwrap();
    engine
        .remove_group_attr(&ObjectPathBuf::parse("nested"), "grp_old")
        .unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("nested"),
            "grp_new",
            AttrValue::U32(9),
        )
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("nested/ds"),
            "ds_new",
            AttrValue::String("expanded_dataset_attr".into()),
        )
        .unwrap();
    engine.commit().unwrap();

    assert_eq!(resolve_physical(&engine, ""), root_addr);
    assert_eq!(resolve_physical(&engine, "nested"), nested_addr);
    assert_eq!(resolve_physical(&engine, "nested/ds"), ds_addr);
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(file.root().attrs().unwrap()["root_old"], AttrValue::I64(10));
    assert_eq!(
        file.root().attrs().unwrap()["root_new"],
        AttrValue::String("added".into())
    );
    let nested_attrs = file.group("nested").unwrap().attrs().unwrap();
    assert!(!nested_attrs.contains_key("grp_old"));
    assert_eq!(nested_attrs["grp_new"], AttrValue::U32(9));
    let ds_attrs = file.dataset("nested/ds").unwrap().attrs().unwrap();
    assert_eq!(ds_attrs["ds_old"], AttrValue::I64(3));
    assert_eq!(
        ds_attrs["ds_new"],
        AttrValue::String("expanded_dataset_attr".into())
    );
    drop(file);

    let padded_type_path = dir.path().join("committed_type_fixed.h5");
    let mut padded_builder = FileBuilder::new();
    padded_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    padded_builder.commit_datatype("mytype", Datatype::i32());
    padded_builder.write(&padded_type_path).unwrap();

    let type_addr_before = {
        let eng = support::open_engine(
            &padded_type_path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        resolve_physical(&eng, "mytype")
    };
    let mut engine = support::open_engine(
        &padded_type_path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    let chunks = support::read_object_chunks(&engine, type_addr_before);
    assert!(chunks[0].span.length() < 31);
    engine
        .set_dataset_attr(&ObjectPathBuf::parse("mytype"), "tag", AttrValue::I64(42))
        .unwrap();
    engine.commit().unwrap();
    let type_addr_after_reloc = resolve_physical(&engine, "mytype");
    assert_ne!(type_addr_after_reloc, type_addr_before);
    assert!(
        support::read_object_chunks(&engine, type_addr_after_reloc)[0]
            .span
            .length()
            >= 31
    );

    engine
        .set_dataset_attr(&ObjectPathBuf::parse("mytype"), "tag", AttrValue::I64(99))
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("mytype"),
            "second",
            AttrValue::String("fixed_on_committed_datatype".into()),
        )
        .unwrap();
    engine.commit().unwrap();
    assert_eq!(resolve_physical(&engine, "mytype"), type_addr_after_reloc);
    engine.close_session(false).unwrap();
    drop(engine);

    let eng_check = support::open_engine(
        &padded_type_path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    let chunks_final = support::read_object_chunks(&eng_check, type_addr_after_reloc);
    assert!(!chunks_final.is_empty());
}

#[rstest]
#[case::none(FixtureKind::NonPersistentNone)]
#[case::fsm_aggr(FixtureKind::NonPersistentFsmAggr)]
#[case::page(FixtureKind::NonPersistentPage)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn attribute_commit_supports_compact_dense_transitions_and_vlen_strings(#[case] kind: FixtureKind) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_transitions.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("target")
        .with_data::<i32>(&[1, 2, 3, 4])
        .set_attr("seed", AttrValue::I32(0));
    builder.write(&path).unwrap();

    let target_addr = support::dataset_header_address(&path, "target");

    let file = File::open_rw(&path).unwrap();
    let mut ds = file.dataset("target").unwrap();
    for i in 0..10 {
        ds.set_attr(
            &format!("k{i}"),
            AttrValue::VarLenString(format!("value_{i}")),
        )
        .unwrap();
    }
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), target_addr.get());
    assert_eq!(ds.attrs().unwrap().len(), 11);

    let dense_bytes_before_update = file.file_size();
    ds.set_attr("k0", AttrValue::VarLenString("updated_zero".into()))
        .unwrap();
    ds.set_attr("k10", AttrValue::I64(100)).unwrap();
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), target_addr.get());
    assert_eq!(
        ds.attrs().unwrap()["k0"],
        AttrValue::VarLenString("updated_zero".into())
    );
    assert_eq!(ds.attrs().unwrap()["k10"], AttrValue::I64(100));
    assert!(file.file_size() >= dense_bytes_before_update);

    for i in 0..9 {
        ds.remove_attr(&format!("k{i}")).unwrap();
    }
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), target_addr.get());
    let compact_attrs = ds.attrs().unwrap();
    assert_eq!(compact_attrs.len(), 3);
    assert_eq!(compact_attrs["seed"], AttrValue::I32(0));
    assert_eq!(
        compact_attrs["k9"],
        AttrValue::VarLenString("value_9".into())
    );
    assert_eq!(compact_attrs["k10"], AttrValue::I64(100));

    ds.remove_attr("seed").unwrap();
    ds.remove_attr("k9").unwrap();
    ds.remove_attr("k10").unwrap();
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), target_addr.get());
    assert!(ds.attrs().unwrap().is_empty());

    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("target").unwrap();
    assert_eq!(ds.header_address().unwrap(), target_addr.get());
    assert_eq!(ds.read::<i32>().unwrap(), vec![1, 2, 3, 4]);
    assert!(ds.attrs().unwrap().is_empty());
}

#[test]
fn attribute_commit_scales_with_path_depth_on_two_hundred_fifty_sibling_objects() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("many_siblings.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    for i in 0..250 {
        builder
            .create_dataset(&format!("sibling_{i:03}"))
            .with_data::<u8>(&[u8::try_from(i % 251).unwrap(); 32]);
    }
    builder
        .create_group_with("branch", |group| {
            group
                .create_dataset("leaf")
                .with_data::<i32>(&[5, 6, 7])
                .set_attr("version", AttrValue::I64(1));
            Ok(())
        })
        .unwrap();
    builder.write(&path).unwrap();

    let reads = Arc::new(Mutex::new(Vec::new()));
    let mut engine = edit_test_util::open_observed_engine(&path, Arc::clone(&reads));
    let root_addr = resolve_physical(&engine, "");
    let branch_addr = resolve_physical(&engine, "branch");
    let leaf_addr = resolve_physical(&engine, "branch/leaf");
    let sibling_addr = resolve_physical(&engine, "sibling_125");
    let sibling_span = support::read_object_chunks(&engine, sibling_addr)[0].span;
    let root_before = support::read_object_chunks(&engine, root_addr)[0]
        .raw_bytes()
        .to_vec();
    let branch_before = support::read_object_chunks(&engine, branch_addr)[0]
        .raw_bytes()
        .to_vec();

    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("branch/leaf"),
            "version",
            AttrValue::I64(2),
        )
        .unwrap();

    reads.lock().unwrap().clear();
    engine.commit().unwrap();
    let recorded_reads = reads.lock().unwrap().clone();

    assert!(
        recorded_reads.len() <= 30,
        "expected O(path depth) reads independent of 250 siblings, got {}",
        recorded_reads.len()
    );
    assert!(
        recorded_reads
            .iter()
            .all(|read| !read.overlaps(sibling_span)),
        "attribute commit must not read unrelated sibling header {sibling_span:?}"
    );
    assert_eq!(resolve_physical(&engine, ""), root_addr);
    assert_eq!(resolve_physical(&engine, "branch"), branch_addr);
    assert_eq!(resolve_physical(&engine, "branch/leaf"), leaf_addr);
    assert_eq!(
        support::read_object_chunks(&engine, root_addr)[0].raw_bytes(),
        root_before.as_slice()
    );
    assert_eq!(
        support::read_object_chunks(&engine, branch_addr)[0].raw_bytes(),
        branch_before.as_slice()
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset("branch/leaf")
            .unwrap()
            .attr("version")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I64(2)
    );
}

#[test]
fn attribute_commit_relocates_undersized_v2_keeps_v1_fixed_and_falls_back_for_mixed_commits() {
    let dir = tempfile::tempdir().unwrap();

    let undersized_path = dir.path().join("undersized_root.h5");
    let widths = Widths::new(2, 8);
    let sb_placeholder = v2_superblock::Superblock::new(widths).build();
    let root_addr = u64::try_from(sb_placeholder.len()).unwrap();
    let link_info = [0u8, 0, 0xFF, 0xFF, 0xFF, 0xFF];
    let root_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .build();
    assert_eq!(root_bytes.len(), 21);
    let eof = root_addr + u64::try_from(root_bytes.len()).unwrap();
    let mut image = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.extend_from_slice(&root_bytes);
    fs::write(&undersized_path, &image).unwrap();

    let file = File::open_rw(&undersized_path).unwrap();
    let old_root = file.superblock().root_group_address();
    file.root().set_attr("k", AttrValue::I32(5)).unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().attrs().unwrap()["k"], AttrValue::I32(5));
    file.close().unwrap();
    assert_ne!(
        File::open(&undersized_path)
            .unwrap()
            .superblock()
            .root_group_address(),
        old_root
    );

    let v1_path = dir.path().join("v1_root.h5");
    let v0_widths = Widths::EIGHT;
    let v0_sb_len = v0_superblock::Superblock::new(v0_widths).build().len() as u64;
    let btree_addr = v0_sb_len + 64;
    let heap_addr = btree_addr + 64;
    let mut btree = vec![0u8; 64];
    btree[0..4].copy_from_slice(b"TREE");
    btree[4] = 0;
    btree[5] = 0;
    btree[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    btree[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    let mut heap = vec![0u8; 64];
    heap[0..4].copy_from_slice(b"HEAP");
    heap[8..16].copy_from_slice(&16u64.to_le_bytes());
    heap[16..24].copy_from_slice(&1u64.to_le_bytes());
    heap[24..32].copy_from_slice(&(heap_addr + 32).to_le_bytes());
    let mut sym_body = Vec::with_capacity(16);
    sym_body.extend_from_slice(&btree_addr.to_le_bytes());
    sym_body.extend_from_slice(&heap_addr.to_le_bytes());
    let v1_root = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &sym_body))
        .build();
    assert!(v1_root.len() <= 64);
    let mut v1_img = v0_superblock::Superblock::new(v0_widths)
        .root_group(0, v0_sb_len)
        .eof_address(heap_addr + 64)
        .build();
    v1_img.extend_from_slice(&v1_root);
    v1_img.resize(usize::try_from(btree_addr).unwrap(), 0);
    v1_img.extend_from_slice(&btree);
    v1_img.extend_from_slice(&heap);
    fs::write(&v1_path, &v1_img).unwrap();

    let v1_file = File::open_rw(&v1_path).unwrap();
    let v1_old_root = v1_file.superblock().root_group_address();
    v1_file.root().set_attr("v1_ok", AttrValue::I32(9)).unwrap();
    v1_file.commit().unwrap();
    assert_eq!(v1_file.root().attrs().unwrap()["v1_ok"], AttrValue::I32(9));
    v1_file.close().unwrap();
    assert_eq!(
        File::open(&v1_path)
            .unwrap()
            .superblock()
            .root_group_address(),
        v1_old_root
    );

    let mixed_path = dir.path().join("mixed.h5");
    build_single_sector_file(&mixed_path, FixtureKind::NonPersistentNone);
    let mixed = File::open_rw(&mixed_path).unwrap();
    let mixed_old_root = mixed.superblock().root_group_address();
    mixed
        .dataset("data")
        .unwrap()
        .set_attr("tag", AttrValue::String("mixed".into()))
        .unwrap();
    mixed.copy("data", "copied").unwrap();
    mixed.commit().unwrap();
    assert_eq!(
        mixed
            .dataset("data")
            .unwrap()
            .attr("tag")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::String("mixed".into())
    );
    assert_eq!(
        mixed.dataset("copied").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    mixed.close().unwrap();
    assert_ne!(
        File::open(&mixed_path)
            .unwrap()
            .superblock()
            .root_group_address(),
        mixed_old_root
    );
}

#[test]
fn attribute_commit_clears_reference_proof_so_subsequent_legacy_commit_repoints_references() {
    let dir = tempfile::tempdir().unwrap();
    let narrow_path = dir.path().join("narrow_proof.h5");
    let mut narrow_builder = FileBuilder::new();
    narrow_builder.with_offset_width(OffsetWidth::Four);
    narrow_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    narrow_builder
        .create_dataset("target")
        .with_data::<i32>(&[1, 2, 3])
        .set_attr("tag", AttrValue::I32(1));
    narrow_builder.write(&narrow_path).unwrap();

    let mut narrow_engine = support::open_engine(
        &narrow_path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    narrow_engine
        .copy(
            &ObjectPathBuf::parse("target"),
            &ObjectPathBuf::parse("seed_copy"),
        )
        .unwrap();
    narrow_engine.commit().unwrap();
    assert!(narrow_engine.proved_free_of_references);

    narrow_engine
        .set_dataset_attr(&ObjectPathBuf::parse("target"), "tag", AttrValue::I32(2))
        .unwrap();
    narrow_engine.commit().unwrap();
    assert!(!narrow_engine.proved_free_of_references);
    narrow_engine.close_session(false).unwrap();
    drop(narrow_engine);

    let path = dir.path().join("coexistence_refs.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("target")
        .with_data::<i32>(&[10, 20, 30])
        .set_attr("tag", AttrValue::I32(1));
    builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    let target_addr_before = resolve_physical(&engine, "target");

    engine
        .set_dataset_attr(&ObjectPathBuf::parse("target"), "tag", AttrValue::I32(2))
        .unwrap();
    engine.commit().unwrap();
    assert_eq!(resolve_physical(&engine, "target"), target_addr_before);
    assert!(!engine.proved_free_of_references);

    engine
        .create_group(&ObjectPathBuf::parse("later_group"))
        .unwrap();
    engine.commit().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let deref = file.dataset("refs").unwrap().dereference().unwrap();
    let [Object::Dataset(ds)] = deref.as_slice() else {
        panic!("expected dereferenced dataset, got {deref:?}");
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30]);
    assert_eq!(ds.attrs().unwrap()["tag"], AttrValue::I32(2));
}

#[test]
fn attribute_commit_rejects_sohm_referenced_header_and_missing_targets_in_phase_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase0_screening.h5");
    build_single_sector_file(&path, FixtureKind::NonPersistentNone);
    let original_bytes = fs::read(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let gen0 = engine.staged_generation();
    engine
        .set_dataset_attr(&ObjectPathBuf::root(), "bad", AttrValue::I32(1))
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    assert!(
        disk_log::finish()
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. }))
    );
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "cannot set a dataset attribute on the root group; use set_group_attr"
            )
        ),
        "{err:?}"
    );
    assert!(!engine.has_staged_edits());
    assert!(engine.generation_discarded(gen0));
    assert_eq!(engine.staged_generation(), gen0 + 1);

    let gen1 = engine.staged_generation();
    engine
        .set_dataset_attr(&ObjectPathBuf::parse("missing"), "k", AttrValue::I32(1))
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    assert!(
        disk_log::finish()
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. }))
    );
    let Error::Format(FormatError::PathNotFound(missing_path)) = err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing_path, "missing");
    assert!(!engine.has_staged_edits());
    assert!(engine.generation_discarded(gen1));

    let gen2 = engine.staged_generation();
    engine
        .remove_dataset_attr(&ObjectPathBuf::parse("data"), "nonexistent")
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    assert!(
        disk_log::finish()
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. }))
    );
    assert!(
        matches!(
            err,
            Error::EditUnsupported("attribute to remove was not found")
        ),
        "{err:?}"
    );
    assert!(!engine.has_staged_edits());
    assert!(engine.generation_discarded(gen2));

    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), original_bytes);

    let sohm_path = dir.path().join("sohm_screen.h5");
    let widths = Widths::EIGHT;
    let sb_len = v2_superblock::Superblock::new(widths).build().len() as u64;
    let root_bytes = v2_header::Header::new()
        .message(Message::new(
            RecordType::LINK_INFO,
            &hdf5_pure_format::__private::LinkInfoMessage::compact(OffsetWidth::Eight, None, false)
                .to_bytes()
                .unwrap(),
        ))
        .build();
    let root_addr = sb_len;
    let list_addr = root_addr + root_bytes.len() as u64;
    let list_bytes = sohm::list(&[sohm::object_header_record(
        0x1234_5678,
        MessageType::ATTRIBUTE.to_u16() as u8,
        0,
        root_addr,
        widths,
    )]);
    let table_addr = list_addr + list_bytes.len() as u64;
    let table_bytes = sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 0x0010,
            min_message_size: 1,
            list_max: 50,
            btree_min: 40,
            message_count: 1,
            index_address: Some(list_addr),
            heap_address: None,
        }],
        widths,
    );
    let ext_addr = table_addr + table_bytes.len() as u64;
    let ext_bytes = v2_header::Header::new()
        .message(Message::new(
            RecordType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_addr, 1, widths),
        ))
        .build();
    let eof = ext_addr + ext_bytes.len() as u64;
    let mut sohm_img = v2_superblock::Superblock::new(widths)
        .extension_address(ext_addr)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    sohm_img.extend_from_slice(&root_bytes);
    sohm_img.extend_from_slice(&list_bytes);
    sohm_img.extend_from_slice(&table_bytes);
    sohm_img.extend_from_slice(&ext_bytes);
    fs::write(&sohm_path, &sohm_img).unwrap();

    let mut sohm_engine = support::open_engine(
        &sohm_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sohm_gen = sohm_engine.staged_generation();
    sohm_engine
        .set_group_attr(&ObjectPathBuf::root(), "k", AttrValue::I32(1))
        .unwrap();
    disk_log::start();
    let err = sohm_engine.commit().unwrap_err();
    assert!(
        disk_log::finish()
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { .. }))
    );
    assert!(
        matches!(
            err,
            Error::EditUnsupported(SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT)
        ),
        "{err:?}"
    );
    assert!(!sohm_engine.has_staged_edits());
    assert!(sohm_engine.generation_discarded(sohm_gen));
    drop(sohm_engine);
    assert_eq!(fs::read(&sohm_path).unwrap(), sohm_img);
}

#[test]
fn attribute_commit_fault_injection_rolls_back_pre_mutation_and_interrupts_post_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fault_injection.h5");
    build_single_sector_file(&path, FixtureKind::PersistentFsmAggr);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let addr = resolve_physical(&engine, "data");
    let before_bytes = engine.image.disk_bytes().unwrap();

    let gen_pre = engine.staged_generation();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "large",
            AttrValue::String("y".repeat(320)),
        )
        .unwrap();
    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let err = engine.commit().unwrap_err();
    disk_log::clear_failures();
    let _ = disk_log::finish();
    let Error::Io(io_err) = err else {
        panic!("expected pre-mutation Error::Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::Other);
    assert!(!engine.has_staged_edits());
    assert!(engine.generation_discarded(gen_pre));
    assert_eq!(engine.image.disk_bytes().unwrap(), before_bytes);

    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "large",
            AttrValue::String("y".repeat(320)),
        )
        .unwrap();
    engine.commit().unwrap();
    assert_eq!(resolve_physical(&engine, "data"), addr);

    let gen_post = engine.staged_generation();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "tag",
            AttrValue::String("z".repeat(400)),
        )
        .unwrap();
    let sb_offset = engine.context.signature().get();
    let control_path = dir.path().join("fault_control.h5");
    engine.close_session(false).unwrap();
    drop(engine);
    fs::copy(&path, &control_path).unwrap();

    let mut control = support::open_engine(
        &control_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    control
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "tag",
            AttrValue::String("z".repeat(400)),
        )
        .unwrap();
    disk_log::start();
    control.commit().unwrap();
    let control_recording = disk_log::finish();
    let sb_write_index = control_recording
        .events
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .position(|event| matches!(event, IoEvent::Write { offset, .. } if *offset == sb_offset))
        .expect("expected Phase 2 superblock write");
    drop(control);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("data"),
            "tag",
            AttrValue::String("z".repeat(400)),
        )
        .unwrap();
    disk_log::start();
    disk_log::fail_write_after(sb_write_index, 0);
    let err = engine.commit().unwrap_err();
    disk_log::clear_failures();
    let _ = disk_log::finish();
    let Error::CommitInterrupted { source } = err else {
        panic!("expected Error::CommitInterrupted, got {err:?}");
    };
    let Error::Io(io_err) = *source else {
        panic!("expected inner Error::Io, got {source:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::Other);
    assert!(!engine.has_staged_edits());
    assert!(!engine.generation_discarded(gen_post));

    engine
        .set_dataset_attr(&ObjectPathBuf::parse("data"), "after", AttrValue::I32(1))
        .unwrap();
    let follow_err = engine.commit().unwrap_err();
    assert!(
        matches!(follow_err, Error::AllocationPublicationUncertain),
        "expected AllocationPublicationUncertain, got {follow_err:?}"
    );
    drop(engine);
}

#[test]
fn attribute_commit_split_preserves_dataspace_in_anchor_and_allows_immediate_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extensible_split_append.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .set_attr("note", AttrValue::String("initial".into()));
    builder.write(&path).unwrap();

    let series_addr = support::dataset_header_address(&path, "series");
    let file = File::open_rw(&path).unwrap();
    let mut ds = file.dataset("series").unwrap();
    ds.set_attr("large_meta", AttrValue::String("m".repeat(320)))
        .unwrap();
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), series_addr.get());

    ds.append(&[5, 6, 7, 8]).unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);

    ds.set_attr("after_append", AttrValue::I64(99)).unwrap();
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), series_addr.get());
    ds.append(&[9, 10]).unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    drop(ds);
    file.close().unwrap();

    let engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    let chunks = support::read_object_chunks(&engine, series_addr);
    assert_eq!(chunks.len(), 2);
    assert!(chunk_message_types(&chunks[0]).contains(&MessageType::DATASPACE));
    assert!(!chunk_message_types(&chunks[1]).contains(&MessageType::DATASPACE));
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("series").unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    assert_eq!(
        ds.attrs().unwrap()["large_meta"],
        AttrValue::String("m".repeat(320))
    );
    assert_eq!(ds.attrs().unwrap()["after_append"], AttrValue::I64(99));
}

#[derive(Clone, Copy, Debug)]
enum PowerLossScenario {
    DenseTransition,
    FirstSplit,
    MultiObjectMixed,
    OptionA,
    SubsequentSwitch,
}

#[rstest]
#[case::option_a_none(PowerLossScenario::OptionA, FixtureKind::NonPersistentNone)]
#[case::split_fsm(PowerLossScenario::FirstSplit, FixtureKind::PersistentFsmAggr)]
#[case::split_page(PowerLossScenario::FirstSplit, FixtureKind::PersistentPage)]
#[case::split_nonpersistent_page(PowerLossScenario::FirstSplit, FixtureKind::NonPersistentPage)]
#[case::switch_fsm(PowerLossScenario::SubsequentSwitch, FixtureKind::PersistentFsmAggr)]
#[case::dense_fsm(PowerLossScenario::DenseTransition, FixtureKind::PersistentFsmAggr)]
#[case::dense_page(PowerLossScenario::DenseTransition, FixtureKind::PersistentPage)]
#[case::multi_mixed_fsm(PowerLossScenario::MultiObjectMixed, FixtureKind::PersistentFsmAggr)]
fn attribute_commit_power_loss_replay_preserves_per_object_atomicity(
    #[case] scenario: PowerLossScenario,
    #[case] kind: FixtureKind,
) {
    let policy = SyncPolicy::Always;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("power_loss_attr_commit.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("first")
        .with_data::<i32>(&[10, 20, 30])
        .set_attr("tag", AttrValue::String("alpha_01".into()));
    builder
        .create_dataset("second")
        .with_data::<i32>(&[40, 50])
        .set_attr("tag", AttrValue::String("second_old".into()));
    builder.write(&path).unwrap();

    let first_addr = support::dataset_header_address(&path, "first");
    let second_addr = support::dataset_header_address(&path, "second");

    if matches!(scenario, PowerLossScenario::SubsequentSwitch) {
        let setup = File::open_rw(&path).unwrap();
        setup
            .dataset("first")
            .unwrap()
            .set_attr("tag", AttrValue::String("s".repeat(260)))
            .unwrap();
        setup.commit().unwrap();
        setup.close().unwrap();
    }

    let mut engine = support::open_engine(
        &path,
        policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    match scenario {
        PowerLossScenario::OptionA => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("beta_2".into()),
                )
                .unwrap();
        }
        PowerLossScenario::FirstSplit => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("s".repeat(260)),
                )
                .unwrap();
        }
        PowerLossScenario::SubsequentSwitch => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("t".repeat(360)),
                )
                .unwrap();
        }
        PowerLossScenario::DenseTransition => {
            for i in 0..10 {
                engine
                    .set_dataset_attr(
                        &ObjectPathBuf::parse("first"),
                        &format!("d{i}"),
                        AttrValue::I64(i),
                    )
                    .unwrap();
            }
        }
        PowerLossScenario::MultiObjectMixed => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("beta_2".into()),
                )
                .unwrap();
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("second"),
                    "tag",
                    AttrValue::String("w".repeat(280)),
                )
                .unwrap();
        }
    }

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed_first = BTreeSet::new();
    let mut observed_second = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            first_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("first header unreadable: {error:?}"))?;
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            second_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("second header unreadable: {error:?}"))?;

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
            != vec![10, 20, 30]
        {
            return Err("first dataset data corrupted".into());
        }
        if second
            .read::<i32>()
            .map_err(|error| format!("second read failed: {error:?}"))?
            != vec![40, 50]
        {
            return Err("second dataset data corrupted".into());
        }

        let first_attrs = first
            .attrs()
            .map_err(|error| format!("first attrs failed: {error:?}"))?;
        let second_attrs = second
            .attrs()
            .map_err(|error| format!("second attrs failed: {error:?}"))?;

        match scenario {
            PowerLossScenario::OptionA => {
                let tag = first_attrs.get("tag").cloned();
                if tag != Some(AttrValue::String("alpha_01".into()))
                    && tag != Some(AttrValue::String("beta_2".into()))
                {
                    return Err(format!("unexpected option_a tag: {tag:?}"));
                }
                observed_first.insert(format!("{tag:?}"));
            }
            PowerLossScenario::FirstSplit => {
                let tag = first_attrs.get("tag").cloned();
                if tag != Some(AttrValue::String("alpha_01".into()))
                    && tag != Some(AttrValue::String("s".repeat(260)))
                {
                    return Err(format!("unexpected first_split tag: {tag:?}"));
                }
                observed_first.insert(format!("{tag:?}"));
            }
            PowerLossScenario::SubsequentSwitch => {
                let tag = first_attrs.get("tag").cloned();
                if tag != Some(AttrValue::String("s".repeat(260)))
                    && tag != Some(AttrValue::String("t".repeat(360)))
                {
                    return Err(format!("unexpected switch tag: {tag:?}"));
                }
                observed_first.insert(format!("{tag:?}"));
            }
            PowerLossScenario::DenseTransition => {
                let is_old = first_attrs.len() == 1
                    && first_attrs.get("tag") == Some(&AttrValue::String("alpha_01".into()));
                let is_new = first_attrs.len() == 11
                    && (0..10)
                        .all(|i| first_attrs.get(&format!("d{i}")) == Some(&AttrValue::I64(i)));
                if !is_old && !is_new {
                    return Err(format!("partial dense transition: {first_attrs:?}"));
                }
                observed_first.insert(if is_new { "new".into() } else { "old".into() });
            }
            PowerLossScenario::MultiObjectMixed => {
                let f_tag = first_attrs.get("tag").cloned();
                let s_tag = second_attrs.get("tag").cloned();
                let f_ok = f_tag == Some(AttrValue::String("alpha_01".into()))
                    || f_tag == Some(AttrValue::String("beta_2".into()));
                let s_ok = s_tag == Some(AttrValue::String("second_old".into()))
                    || s_tag == Some(AttrValue::String("w".repeat(280)));
                if !f_ok || !s_ok {
                    return Err(format!("unexpected mixed tags: ({f_tag:?}, {s_tag:?})"));
                }
                observed_first.insert(format!("{f_tag:?}"));
                observed_second.insert(format!("{s_tag:?}"));
            }
        }
        Ok(())
    });

    report.assert_clean("fixed-header-attribute-commit");
    assert_eq!(observed_first.len(), 2, "expected both old and new states");
    if matches!(scenario, PowerLossScenario::MultiObjectMixed) {
        assert_eq!(
            observed_second.len(),
            2,
            "expected both old and new states for second"
        );
    }
}

#[rstest]
#[case::option_a(PowerLossScenario::OptionA, FixtureKind::NonPersistentNone)]
#[case::split(PowerLossScenario::FirstSplit, FixtureKind::PersistentFsmAggr)]
#[case::switch(PowerLossScenario::SubsequentSwitch, FixtureKind::PersistentFsmAggr)]
#[case::dense(PowerLossScenario::DenseTransition, FixtureKind::PersistentPage)]
#[case::multi(PowerLossScenario::MultiObjectMixed, FixtureKind::PersistentFsmAggr)]
fn attribute_commit_on_close_preserves_ordered_kill_states_and_quarantines_freed_blocks(
    #[case] scenario: PowerLossScenario,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("on_close_attr_commit.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("first")
        .with_data::<i32>(&[10, 20, 30])
        .set_attr("tag", AttrValue::String("alpha_01".into()));
    builder
        .create_dataset("second")
        .with_data::<i32>(&[40, 50])
        .set_attr("tag", AttrValue::String("second_old".into()));
    builder.write(&path).unwrap();

    let first_addr = support::dataset_header_address(&path, "first");
    let second_addr = support::dataset_header_address(&path, "second");

    if matches!(scenario, PowerLossScenario::SubsequentSwitch) {
        let setup = File::open_rw(&path).unwrap();
        setup
            .dataset("first")
            .unwrap()
            .set_attr("tag", AttrValue::String("s".repeat(260)))
            .unwrap();
        setup.commit().unwrap();
        setup.close().unwrap();
    }

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::OnClose,
        None,
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    match scenario {
        PowerLossScenario::OptionA => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("beta_2".into()),
                )
                .unwrap();
        }
        PowerLossScenario::FirstSplit => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("s".repeat(260)),
                )
                .unwrap();
        }
        PowerLossScenario::SubsequentSwitch => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("t".repeat(360)),
                )
                .unwrap();
        }
        PowerLossScenario::DenseTransition => {
            for i in 0..10 {
                engine
                    .set_dataset_attr(
                        &ObjectPathBuf::parse("first"),
                        &format!("d{i}"),
                        AttrValue::I64(i),
                    )
                    .unwrap();
            }
        }
        PowerLossScenario::MultiObjectMixed => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("first"),
                    "tag",
                    AttrValue::String("beta_2".into()),
                )
                .unwrap();
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("second"),
                    "tag",
                    AttrValue::String("w".repeat(280)),
                )
                .unwrap();
        }
    }

    disk_log::start();
    engine.commit().unwrap();
    let ops = disk_log::take();
    if matches!(scenario, PowerLossScenario::SubsequentSwitch) {
        assert!(engine.space.has_deferred_frees());
    }
    engine.close_session(false).unwrap();
    drop(engine);

    let mut state = base_bytes;
    let mut states = vec![state.clone()];
    for op in &ops {
        op.apply(&mut state);
        states.push(state.clone());
    }

    let mut observed_first = BTreeSet::new();
    for snapshot in &states {
        object_header::read_oh_chunks(&BytesSource::new(snapshot), first_addr, base_map, widths)
            .unwrap();
        object_header::read_oh_chunks(&BytesSource::new(snapshot), second_addr, base_map, widths)
            .unwrap();
        let file = File::from_bytes(snapshot.clone()).unwrap();
        let first = file.dataset("first").unwrap();
        let second = file.dataset("second").unwrap();
        assert_eq!(first.read::<i32>().unwrap(), vec![10, 20, 30]);
        assert_eq!(second.read::<i32>().unwrap(), vec![40, 50]);
        let attrs = first.attrs().unwrap();
        observed_first.insert(attrs.len());
    }
    if matches!(scenario, PowerLossScenario::DenseTransition) {
        assert_eq!(observed_first, BTreeSet::from([1, 11]));
    }
}

#[test]
fn attribute_commit_works_under_session_write_buffering_and_reopens_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session_buffered_attr.h5");
    build_single_sector_file(&path, FixtureKind::PersistentPage);
    let addr = support::dataset_header_address(&path, "data");

    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(64 * 1024),
    )
    .unwrap();
    file.dataset("data")
        .unwrap()
        .set_attr("tag", AttrValue::String("beta_2".into()))
        .unwrap();
    file.commit().unwrap();
    file.dataset("data")
        .unwrap()
        .set_attr("grown", AttrValue::String("g".repeat(320)))
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    assert_eq!(support::dataset_header_address(&path, "data"), addr);
    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(
        ds.attrs().unwrap()["tag"],
        AttrValue::String("beta_2".into())
    );
    assert_eq!(
        ds.attrs().unwrap()["grown"],
        AttrValue::String("g".repeat(320))
    );
}

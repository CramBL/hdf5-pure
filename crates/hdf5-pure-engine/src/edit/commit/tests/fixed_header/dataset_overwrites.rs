use core::num::NonZeroU32;
use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::{Arc, Mutex};

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
#[cfg(feature = "deflate")]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::ReferenceType;
use hdf5_pure_format::__private as format;
use hdf5_pure_metadata::__private::ObjectId;
use rstest::rstest;
use test_util::disk_log::{self, IoEvent, Synchronization};
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::sohm;
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;
use test_util_hdf5::global_heap_fixture::{Fixture, Form};

use super::support::{self, FixtureKind};
use crate::edit::object_header;
use crate::edit::test_util as edit_test_util;
use crate::edit::{
    REFERENCE_INTO_RECLAIMED_SPACE, SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT, WriteEngine,
};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};
use crate::{ContiguousStorage, File, FileBuilder, Layout, LibVer, Object, SyncPolicy};

#[derive(Clone, Copy, Debug)]
enum ChunkedCase {
    ExtensibleArrayFiltered,
    ExtensibleArrayUnfiltered,
    FixedArrayFiltered,
    FixedArrayUnfiltered,
    SingleChunkFiltered,
    SingleChunkUnfiltered,
}

fn build_chunked_file(path: &Path, case: ChunkedCase, kind: FixtureKind, values: &[i32]) {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = builder
        .create_dataset("data")
        .with_data::<i32>(values)
        .with_shape(&[values.len() as u64]);
    match case {
        ChunkedCase::SingleChunkUnfiltered => {
            ds.with_chunks(&[values.len() as u64]);
        }
        ChunkedCase::SingleChunkFiltered => {
            ds.with_chunks(&[values.len() as u64]).with_fletcher32();
        }
        ChunkedCase::FixedArrayUnfiltered => {
            ds.with_chunks(&[16]);
        }
        ChunkedCase::FixedArrayFiltered => {
            ds.with_chunks(&[16]).with_fletcher32();
        }
        ChunkedCase::ExtensibleArrayUnfiltered => {
            ds.with_chunks(&[16])
                .with_maxshape(&[MaxExtent::unlimited()]);
        }
        ChunkedCase::ExtensibleArrayFiltered => {
            ds.with_chunks(&[16])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_fletcher32();
        }
    }
    builder.write(path).unwrap();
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

fn stage_i32_overwrite(engine: &mut WriteEngine, path: &str, values: &[i32]) {
    let mut builder = DatasetBuilder::new("");
    builder.with_data::<i32>(values);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse(path), builder)
        .unwrap();
}

#[rstest]
#[case::single_unfiltered_none(ChunkedCase::SingleChunkUnfiltered, FixtureKind::NonPersistentNone)]
#[case::single_filtered_aggr(ChunkedCase::SingleChunkFiltered, FixtureKind::NonPersistentAggr)]
#[case::fixed_unfiltered_none(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentNone)]
#[case::fixed_unfiltered_aggr(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentAggr)]
#[case::fixed_unfiltered_fsm(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentFsmAggr)]
#[case::fixed_unfiltered_pfsm(ChunkedCase::FixedArrayUnfiltered, FixtureKind::PersistentFsmAggr)]
#[case::fixed_unfiltered_page(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentPage)]
#[case::fixed_unfiltered_ppage(ChunkedCase::FixedArrayUnfiltered, FixtureKind::PersistentPage)]
#[case::fixed_filtered_pfsm(ChunkedCase::FixedArrayFiltered, FixtureKind::PersistentFsmAggr)]
#[case::fixed_filtered_ppage(ChunkedCase::FixedArrayFiltered, FixtureKind::PersistentPage)]
#[case::extensible_unfiltered_pfsm(
    ChunkedCase::ExtensibleArrayUnfiltered,
    FixtureKind::PersistentFsmAggr
)]
#[case::extensible_filtered_ppage(
    ChunkedCase::ExtensibleArrayFiltered,
    FixtureKind::PersistentPage
)]
fn chunked_overwrite_power_loss_replay_preserves_all_old_or_all_new_values(
    #[case] case: ChunkedCase,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_power_loss.h5");
    let old_values: Vec<i32> = (0..64).collect();
    let new_values: Vec<i32> = (1000..1064).collect();
    build_chunked_file(&path, case, kind, &old_values);

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    stage_i32_overwrite(&mut engine, "data", &new_values);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("header unreadable: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values == old_values {
            observed.insert("old");
            Ok(())
        } else if values == new_values {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!(
                "partial mix of old and new chunk values: {values:?}"
            ))
        }
    });
    report.assert_clean("fixed-header-chunked-overwrite");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
}

#[cfg(feature = "deflate")]
#[rstest]
#[case::shrinking(FixtureKind::PersistentFsmAggr, true)]
#[case::growing(FixtureKind::PersistentPage, false)]
fn deflate_chunked_overwrite_power_loss_replay_preserves_all_old_or_all_new_values(
    #[case] kind: FixtureKind,
    #[case] shrink: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deflate_power_loss.h5");
    let noisy: Vec<i32> = (0..128_i32)
        .map(|i| i.wrapping_mul(2_654_435_761_u32 as i32) ^ (i << 3))
        .collect();
    let uniform: Vec<i32> = vec![42; 128];
    let (old_values, new_values) = if shrink {
        (noisy, uniform)
    } else {
        (uniform, noisy)
    };

    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&old_values)
        .with_shape(&[128])
        .with_chunks(&[32])
        .with_deflate(DeflateLevel::Six);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    stage_i32_overwrite(&mut engine, "data", &new_values);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("header unreadable: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values == old_values {
            observed.insert("old");
            Ok(())
        } else if values == new_values {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("partial mix of deflate chunk values: {values:?}"))
        }
    });
    report.assert_clean("fixed-header-deflate-chunked-overwrite");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
}

#[rstest]
#[case::none(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentNone)]
#[case::aggr(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentAggr)]
#[case::fsm_aggr(ChunkedCase::FixedArrayFiltered, FixtureKind::NonPersistentFsmAggr)]
#[case::persistent_fsm(ChunkedCase::ExtensibleArrayUnfiltered, FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(ChunkedCase::ExtensibleArrayFiltered, FixtureKind::PersistentPage)]
#[case::nonpersistent_page(ChunkedCase::FixedArrayUnfiltered, FixtureKind::NonPersistentPage)]
fn chunked_overwrite_on_close_preserves_ordered_kill_states_and_quarantines_old_storage(
    #[case] case: ChunkedCase,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_on_close.h5");
    let old_values: Vec<i32> = (0..64).collect();
    let new_values: Vec<i32> = (2000..2064).collect();
    build_chunked_file(&path, case, kind, &old_values);

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::OnClose,
        None,
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    stage_i32_overwrite(&mut engine, "data", &new_values);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    assert!(support::sync_event_indices(&recording, Synchronization::All).is_empty());
    assert_eq!(
        engine.space.has_deferred_frees(),
        matches!(
            kind,
            FixtureKind::NonPersistentFsmAggr
                | FixtureKind::PersistentFsmAggr
                | FixtureKind::PersistentPage
        )
    );
    engine.close_session(false).unwrap();
    drop(engine);

    let mut state = base_bytes;
    let mut observed = BTreeSet::new();
    for step in 0..=recording.operations.len() {
        if step > 0 {
            recording.operations[step - 1].apply(&mut state);
        }
        object_header::read_oh_chunks(&BytesSource::new(&state), header_addr, base_map, widths)
            .unwrap();
        let file = File::from_bytes(state.clone()).unwrap();
        let values = file.dataset("data").unwrap().read::<i32>().unwrap();
        if values == old_values {
            observed.insert("old");
        } else if values == new_values {
            observed.insert("new");
        } else {
            panic!("partial mix at operation {step}: {values:?}");
        }
    }
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        new_values
    );
}

#[rstest]
#[case::unfiltered(ChunkedCase::FixedArrayUnfiltered)]
#[case::filtered(ChunkedCase::FixedArrayFiltered)]
fn chunked_overwrite_never_writes_into_old_chunk_or_index_extents(#[case] case: ChunkedCase) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_no_overwrite_in_place.h5");
    let old_values: Vec<i32> = (0..64).collect();
    let new_values: Vec<i32> = (500..564).collect();
    build_chunked_file(&path, case, FixtureKind::PersistentFsmAggr, &old_values);

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let old_spans = engine
        .chunked_storage_spans(ObjectId::new(header_addr))
        .unwrap();
    assert!(!old_spans.is_empty());

    stage_i32_overwrite(&mut engine, "data", &new_values);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    for (span, _) in &old_spans {
        assert!(
            support::write_event_indices_overlapping(&recording, *span).is_empty(),
            "chunked overwrite wrote into old span {span:?}"
        );
    }
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        new_values
    );
}

#[rstest]
#[case::none(FixtureKind::NonPersistentNone)]
#[case::aggr(FixtureKind::NonPersistentAggr)]
#[case::fsm_aggr(FixtureKind::NonPersistentFsmAggr)]
#[case::page(FixtureKind::NonPersistentPage)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn same_length_contiguous_overwrite_writes_in_place_without_pre_read_or_phase_two(
    #[case] kind: FixtureKind,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("contiguous_in_place.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4, 5, 6, 7, 8]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let data_range = support::dataset_data_range(&path, "data");

    let reads = Arc::new(Mutex::new(Vec::new()));
    let mut observed_engine = edit_test_util::open_observed_engine(&path, Arc::clone(&reads));
    stage_i32_overwrite(&mut observed_engine, "data", &[8, 7, 6, 5, 4, 3, 2, 1]);
    reads.lock().unwrap().clear();
    observed_engine.commit().unwrap();
    let read_ranges = reads.lock().unwrap().clone();
    assert!(
        read_ranges.iter().all(|range| !range.overlaps(data_range)),
        "same-length contiguous overwrite must not pre-read old payload: {read_ranges:?}"
    );
    observed_engine.close_session(false).unwrap();
    drop(observed_engine);

    let mut engine = support::open_engine(
        &path,
        policy,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = support::superblock_range(&engine);
    let len_before = engine.image.len();
    let reused_before = engine.space.reused_allocations();
    let gen_before = engine.staged_generation();

    stage_i32_overwrite(&mut engine, "data", &[10, 20, 30, 40, 50, 60, 70, 80]);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let writes: Vec<_> = recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => Some((offset, requested)),
            _ => None,
        })
        .collect();
    assert_eq!(
        writes,
        vec![(data_range.start().get(), data_range.length() as usize)]
    );
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert_eq!(engine.image.len(), len_before);
    assert_eq!(engine.space.reused_allocations(), reused_before);
    assert_eq!(engine.staged_generation(), gen_before + 1);
    assert!(!engine.proved_free_of_references);
    let syncs = support::sync_event_indices(&recording, Synchronization::All).len();
    match policy {
        SyncPolicy::Always => assert_eq!(syncs, 1),
        SyncPolicy::OnClose => assert_eq!(syncs, 0),
    }

    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    assert_eq!(support::dataset_data_range(&path, "data"), data_range);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );
}

#[rstest]
#[case::none(FixtureKind::NonPersistentNone)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
#[case::nonpersistent_page(FixtureKind::NonPersistentPage)]
fn unallocated_contiguous_overwrite_allocates_in_phase_one_and_switches_layout_in_stage_3b(
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unallocated_contiguous.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("blank")
        .with_unallocated_storage(Datatype::i32(), &[8]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "blank");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();
    let sb_range = support::superblock_range(&engine);
    let header_span = support::read_object_chunks(&engine, header_addr)[0].span;

    let new_values = vec![11, 22, 33, 44, 55, 66, 77, 88];
    stage_i32_overwrite(&mut engine, "blank", &new_values);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let header_writes = support::write_event_indices_overlapping(&recording, header_span);
    assert!(!sb_writes.is_empty());
    assert!(!header_writes.is_empty());
    assert!(sb_writes[0] < header_writes[0]);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("header unreadable: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("blank")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values == vec![0; 8] {
            observed.insert("old");
            Ok(())
        } else if values == new_values {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!(
                "unexpected unallocated overwrite state: {values:?}"
            ))
        }
    });
    report.assert_clean("unallocated-contiguous-overwrite");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "blank"), header_addr);
    let reopened = File::open(&path).unwrap();
    assert!(matches!(
        reopened.dataset("blank").unwrap().layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::Allocated(_),
            size: 32
        }
    ));
}

#[test]
fn vlen_string_contiguous_overwrite_places_heap_in_phase_one_before_stage_3b_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_contiguous_phase1.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("labels")
        .with_vlen_strings(&["alpha", "beta", "gamma"]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "labels");
    let data_range = support::dataset_data_range(&path, "labels");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_range = support::superblock_range(&engine);
    let base_bytes = engine.image.disk_bytes().unwrap();

    let mut first = DatasetBuilder::new("");
    first.with_vlen_strings(&["one-longer", "two-longer", "three-longer"]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("labels"), first)
        .unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let sb_writes = support::write_event_indices_overlapping(&recording, sb_range);
    let data_writes = support::write_event_indices_overlapping(&recording, data_range);
    assert!(!sb_writes.is_empty());
    assert_eq!(data_writes.len(), 1);
    assert!(sb_writes[0] < data_writes[0]);

    let first_heaps = engine.vl_overwrite_heaps[&ObjectPathBuf::parse("labels")].clone();
    assert!(!first_heaps.is_empty());

    let mut second = DatasetBuilder::new("");
    second.with_vlen_strings(&["second-a", "second-b", "second-c"]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("labels"), second)
        .unwrap();
    engine.commit().unwrap();

    let freed_first = first_heaps[0];
    assert!(engine.reusable_ranges().any(|range| {
        let range = range.unwrap();
        range.start() <= freed_first.start() && freed_first.end() <= range.end()
    }));

    engine.close_session(false).unwrap();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let strings = file
            .dataset("labels")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read_string()
            .map_err(|error| format!("read_string failed: {error:?}"))?;
        for (index, value) in strings.iter().enumerate() {
            let expected_old = ["alpha", "beta", "gamma"][index];
            let expected_new = ["one-longer", "two-longer", "three-longer"][index];
            if value != expected_old && value != expected_new {
                return Err(format!("unexpected string at {index}: {value:?}"));
            }
        }
        Ok(())
    });
    report.assert_clean("vlen-contiguous-phase1");
    assert_eq!(
        support::dataset_header_address(&path, "labels"),
        header_addr
    );
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("labels")
            .unwrap()
            .read_string()
            .unwrap(),
        vec!["second-a", "second-b", "second-c"]
    );
}

#[test]
fn compact_dataset_overwrite_updates_option_a_and_anchor_switch_at_fixed_address() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compact_overwrite.h5");
    let mut fixture = Fixture::new();
    let initial: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let messages = Form::CompactDataset.messages(&mut fixture, &Datatype::i32(), &initial);
    fixture.object("compact", messages);
    fixture.write(&path);

    let header_addr = support::dataset_header_address(&path, "compact");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let sb_range = support::superblock_range(&engine);
    let chunks_before = support::read_object_chunks(&engine, header_addr);
    assert_eq!(chunks_before.len(), 1);
    assert!(chunks_before[0].span.within_single_physical_sector());
    let len_before = engine.image.len();
    let base_bytes = engine.image.disk_bytes().unwrap();

    stage_i32_overwrite(&mut engine, "compact", &[10, 20, 30, 40]);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let writes: Vec<_> = recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } => Some((offset, requested)),
            _ => None,
        })
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].0, chunks_before[0].span.start().get());
    assert!(writes[0].1 <= 512);
    assert!(support::write_event_indices_overlapping(&recording, sb_range).is_empty());
    assert_eq!(engine.image.len(), len_before);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("header unreadable: {error:?}"))?;
        let values = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("open failed: {error:?}"))?
            .dataset("compact")
            .map_err(|error| format!("dataset failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("read failed: {error:?}"))?;
        if values == vec![1, 2, 3, 4] {
            observed.insert("old");
            Ok(())
        } else if values == vec![10, 20, 30, 40] {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("unexpected compact values: {values:?}"))
        }
    });
    report.assert_clean("compact-option-a");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));

    let base_before_split = engine.image.disk_bytes().unwrap();
    stage_i32_overwrite(&mut engine, "compact", &[100, 200, 300, 400]);
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("compact"),
            "big",
            AttrValue::String("k".repeat(320)),
        )
        .unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let split_recording = disk_log::finish();
    assert_eq!(support::read_object_chunks(&engine, header_addr).len(), 2);
    engine.close_session(false).unwrap();
    drop(engine);

    let split_trace = PowerLossTrace::parse(base_before_split, &split_recording).unwrap();
    let mut split_observed = BTreeSet::new();
    let split_report = split_trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("open failed: {error:?}"))?;
        let ds = file
            .dataset("compact")
            .map_err(|error| format!("dataset failed: {error:?}"))?;
        let values = ds
            .read::<i32>()
            .map_err(|error| format!("read failed: {error:?}"))?;
        let has_big = ds
            .attr("big")
            .map_err(|error| format!("attr failed: {error:?}"))?
            .is_some();
        if values == vec![10, 20, 30, 40] && !has_big {
            split_observed.insert("old");
            Ok(())
        } else if values == vec![100, 200, 300, 400] && has_big {
            split_observed.insert("new");
            Ok(())
        } else {
            Err(format!(
                "torn combined state: values={values:?} has_big={has_big}"
            ))
        }
    });
    split_report.assert_clean("compact-anchor-switch");
    assert_eq!(split_observed, BTreeSet::from(["old", "new"]));
    assert_eq!(
        support::dataset_header_address(&path, "compact"),
        header_addr
    );
}

#[test]
fn combined_attribute_and_repeated_dataset_overwrites_merge_into_one_header_switch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("combined_merge.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("chunked")
        .with_data::<i32>(&[1, 2, 3, 4, 5, 6, 7, 8])
        .with_chunks(&[4])
        .set_attr("tag", AttrValue::I64(1));
    builder
        .create_dataset("contig")
        .with_data::<i32>(&[10, 20, 30, 40])
        .set_attr("label", AttrValue::String("a".into()));
    builder.write(&path).unwrap();

    let chunked_addr = support::dataset_header_address(&path, "chunked");
    let contig_addr = support::dataset_header_address(&path, "contig");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let chunked_header_span = support::read_object_chunks(&engine, chunked_addr)[0].span;
    let contig_header_span = support::read_object_chunks(&engine, contig_addr)[0].span;

    stage_i32_overwrite(&mut engine, "chunked", &[11, 12, 13, 14, 15, 16, 17, 18]);
    stage_i32_overwrite(&mut engine, "chunked", &[21, 22, 23, 24, 25, 26, 27, 28]);
    engine
        .set_dataset_attr(&ObjectPathBuf::parse("chunked"), "tag", AttrValue::I64(2))
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("chunked"),
            "extra",
            AttrValue::String("combined".into()),
        )
        .unwrap();

    stage_i32_overwrite(&mut engine, "contig", &[100, 200, 300, 400]);
    stage_i32_overwrite(&mut engine, "contig", &[500, 600, 700, 800]);
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("contig"),
            "label",
            AttrValue::String("b".into()),
        )
        .unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(
        support::write_event_indices_overlapping(&recording, chunked_header_span).len(),
        1
    );
    assert_eq!(
        support::write_event_indices_overlapping(&recording, contig_header_span).len(),
        1
    );
    assert_eq!(
        support::dataset_header_address(&path, "chunked"),
        chunked_addr
    );
    assert_eq!(
        support::dataset_header_address(&path, "contig"),
        contig_addr
    );

    let reopened = File::open(&path).unwrap();
    let chunked = reopened.dataset("chunked").unwrap();
    assert_eq!(
        chunked.read::<i32>().unwrap(),
        vec![21, 22, 23, 24, 25, 26, 27, 28]
    );
    assert_eq!(chunked.attrs().unwrap()["tag"], AttrValue::I64(2));
    assert_eq!(
        chunked.attrs().unwrap()["extra"],
        AttrValue::String("combined".into())
    );
    let contig = reopened.dataset("contig").unwrap();
    assert_eq!(contig.read::<i32>().unwrap(), vec![500, 600, 700, 800]);
    assert_eq!(
        contig.attrs().unwrap()["label"],
        AttrValue::String("b".into())
    );
}

#[rstest]
#[case::persistent_fsm_always(FixtureKind::PersistentFsmAggr, SyncPolicy::Always)]
#[case::persistent_page_always(FixtureKind::PersistentPage, SyncPolicy::Always)]
#[case::persistent_fsm_on_close(FixtureKind::PersistentFsmAggr, SyncPolicy::OnClose)]
#[case::persistent_page_on_close(FixtureKind::PersistentPage, SyncPolicy::OnClose)]
fn repeated_chunked_overwrites_reclaim_and_reuse_space_without_leaking(
    #[case] kind: FixtureKind,
    #[case] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_reuse.h5");
    let initial: Vec<i32> = (0..256).collect();
    build_chunked_file(&path, ChunkedCase::FixedArrayUnfiltered, kind, &initial);

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(&path, policy, None, MetadataCacheConfig::disabled());
    let mut sizes = Vec::new();
    for round in 0..16_i32 {
        let values: Vec<i32> = (0..256).map(|i| round * 1000 + i).collect();
        stage_i32_overwrite(&mut engine, "data", &values);
        engine.commit().unwrap();
        if policy == SyncPolicy::OnClose {
            engine.force_sync().unwrap();
        }
        sizes.push(engine.image.len());
    }
    engine.close_session(false).unwrap();
    drop(engine);

    let settled = *sizes[..6].iter().max().unwrap();
    assert!(
        sizes[6..].iter().all(|&size| size <= settled),
        "repeated chunked overwrites leaked file space: {sizes:?}"
    );
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    let expected: Vec<i32> = (0..256).map(|i| 15 * 1000 + i).collect();
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        expected
    );
}

#[test]
fn phase_zero_rejects_mismatches_groups_earlier_invalid_overwrites_and_sohm_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase_zero_rejections.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.create_group_with("grp", |_| Ok(())).unwrap();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2]);
    builder.write(&path).unwrap();

    let before = fs::read(&path).unwrap();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let gen_type = engine.staged_generation();
    let mut wrong_type = DatasetBuilder::new("");
    wrong_type.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("data"), wrong_type)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::EditUnsupported(
            "write_dataset datatype does not match the on-disk dataset (overwrite, not retype)"
        )
    ));
    assert!(engine.generation_discarded(gen_type));
    assert!(!engine.has_staged_edits());

    let gen_shape = engine.staged_generation();
    stage_i32_overwrite(&mut engine, "data", &[1, 2]);
    stage_i32_overwrite(&mut engine, "data", &[5, 6, 7, 8]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::EditUnsupported(
            "write_dataset shape does not match the on-disk dataset (overwrite, not reshape)"
        )
    ));
    assert!(engine.generation_discarded(gen_shape));

    stage_i32_overwrite(&mut engine, "grp", &[1, 2, 3, 4]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::EditUnsupported("write_dataset target is a group, not a dataset")
    ));

    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);

    let sohm_path = dir.path().join("sohm_dataset.h5");
    let mut base_builder = FileBuilder::new();
    base_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    base_builder.with_file_space_settings(FileSpaceSettings::none());
    base_builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2]);
    base_builder.write(&sohm_path).unwrap();
    let ds_addr = support::dataset_header_address(&sohm_path, "data").get();
    let root_addr = File::open(&sohm_path)
        .unwrap()
        .superblock()
        .root_group_address();
    let widths = Widths::EIGHT;
    let mut img = fs::read(&sohm_path).unwrap();
    let list_addr = img.len() as u64;
    let list_bytes = sohm::list(&[sohm::object_header_record(
        0x1234_5678,
        MessageType::DATATYPE.to_u16() as u8,
        0,
        ds_addr,
        widths,
    )]);
    img.extend_from_slice(&list_bytes);
    let table_addr = img.len() as u64;
    let table_bytes = sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 0x0002,
            min_message_size: 1,
            list_max: 50,
            btree_min: 40,
            message_count: 1,
            index_address: Some(list_addr),
            heap_address: None,
        }],
        widths,
    );
    img.extend_from_slice(&table_bytes);
    let ext_addr = img.len() as u64;
    let ext_bytes = v2_header::Header::new()
        .message(Message::new(
            RecordType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_addr, 1, widths),
        ))
        .build();
    img.extend_from_slice(&ext_bytes);
    let eof = img.len() as u64;
    let sb_bytes = v2_superblock::Superblock::new(widths)
        .extension_address(ext_addr)
        .root_header_address(root_addr.get())
        .eof_address(eof)
        .build();
    img[..sb_bytes.len()].copy_from_slice(&sb_bytes);
    fs::write(&sohm_path, &img).unwrap();
    let sohm_before = fs::read(&sohm_path).unwrap();

    let mut sohm_engine = support::open_engine(
        &sohm_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_overwrite(&mut sohm_engine, "data", &[9, 8, 7, 6]);
    disk_log::start();
    let err = sohm_engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::EditUnsupported(reason) if reason == SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT
    ));
    sohm_engine.close_session(false).unwrap();
    drop(sohm_engine);
    assert_eq!(fs::read(&sohm_path).unwrap(), sohm_before);
}

#[test]
fn dataset_overwrite_falls_back_to_legacy_for_mixed_commits_and_undersized_headers() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_path = dir.path().join("mixed_fallback.h5");
    build_chunked_file(
        &mixed_path,
        ChunkedCase::FixedArrayUnfiltered,
        FixtureKind::NonPersistentNone,
        &[1, 2, 3, 4, 5, 6, 7, 8],
    );
    let old_root = File::open(&mixed_path)
        .unwrap()
        .superblock()
        .root_group_address();
    let file = File::open_rw(&mixed_path).unwrap();
    file.dataset("data")
        .unwrap()
        .write_staged(|b| {
            b.with_data::<i32>(&[8, 7, 6, 5, 4, 3, 2, 1]);
        })
        .unwrap();
    file.copy("data", "copied").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&mixed_path).unwrap();
    assert_ne!(reopened.superblock().root_group_address(), old_root);
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![8, 7, 6, 5, 4, 3, 2, 1]
    );
    assert_eq!(
        reopened.dataset("copied").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    drop(reopened);

    let undersized_path = dir.path().join("undersized_group_with_dataset.h5");
    let widths = Widths::new(2, 8);
    let sb_len = v2_superblock::Superblock::new(widths).build().len() as u64;
    let link_info = [0u8, 0, 0xFF, 0xFF, 0xFF, 0xFF];
    let group_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .build();
    let group_addr = sb_len;
    let mut link_msg = vec![1u8, 0x00, 1, b'g'];
    link_msg.extend_from_slice(&(u16::try_from(group_addr).unwrap()).to_le_bytes());
    let root_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::LINK, &link_msg))
        .build();
    let root_addr = group_addr + group_bytes.len() as u64;
    let eof = root_addr + root_bytes.len() as u64;
    let mut img = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    img.extend_from_slice(&group_bytes);
    img.extend_from_slice(&root_bytes);
    fs::write(&undersized_path, &img).unwrap();

    let file = File::open_rw(&undersized_path).unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let old_root = File::open(&undersized_path)
        .unwrap()
        .superblock()
        .root_group_address();
    let old_group_addr = support::group_header_address(&undersized_path, "g");
    let old_dataset_addr = support::dataset_header_address(&undersized_path, "d");
    let file = File::open_rw(&undersized_path).unwrap();
    file.group("g")
        .unwrap()
        .set_attr("k", AttrValue::I32(1))
        .unwrap();
    file.dataset("d")
        .unwrap()
        .write_staged(|b| {
            b.with_data::<i32>(&[4, 5, 6]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let reopened = File::open(&undersized_path).unwrap();
    assert_eq!(
        reopened.group("g").unwrap().attrs().unwrap()["k"],
        AttrValue::I32(1)
    );
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![4, 5, 6]
    );
    assert_eq!(reopened.superblock().root_group_address(), old_root);
    drop(reopened);
    assert_ne!(
        support::group_header_address(&undersized_path, "g"),
        old_group_addr
    );
    assert_eq!(
        support::dataset_header_address(&undersized_path, "d"),
        old_dataset_addr
    );
}

#[test]
fn dataset_overwrite_fault_injection_rolls_back_phase_one_and_interrupts_after_live_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("overwrite_faults.h5");
    let old_values: Vec<i32> = (0..64).collect();
    let new_values: Vec<i32> = (100..164).collect();
    build_chunked_file(
        &path,
        ChunkedCase::FixedArrayUnfiltered,
        FixtureKind::PersistentFsmAggr,
        &old_values,
    );

    let before_bytes = fs::read(&path).unwrap();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let gen_pre = engine.staged_generation();
    stage_i32_overwrite(&mut engine, "data", &new_values);
    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let err = engine.commit().unwrap_err();
    disk_log::clear_failures();
    let _ = disk_log::finish();
    let Error::Io(io_err) = err else {
        panic!("expected Error::Io before live mutation, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::Other);
    assert!(!engine.has_staged_edits());
    assert!(engine.generation_discarded(gen_pre));
    assert_eq!(engine.image.disk_bytes().unwrap(), before_bytes);

    let control_path = dir.path().join("overwrite_fault_control.h5");
    engine.close_session(false).unwrap();
    drop(engine);
    fs::copy(&path, &control_path).unwrap();

    let mut control = support::open_engine(
        &control_path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let sb_offset = control.context.signature().get();
    stage_i32_overwrite(&mut control, "data", &new_values);
    disk_log::start();
    control.commit().unwrap();
    let control_rec = disk_log::finish();
    let sb_write_index = control_rec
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
    let gen_post = engine.staged_generation();
    stage_i32_overwrite(&mut engine, "data", &new_values);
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

    stage_i32_overwrite(&mut engine, "data", &new_values);
    assert!(matches!(
        engine.commit().unwrap_err(),
        Error::AllocationPublicationUncertain
    ));
    drop(engine);
}

#[test]
fn chunked_overwrite_retains_dataspace_in_anchor_and_supports_immediate_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_overwrite_then_append.h5");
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
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "series");
    let file = File::open_rw(&path).unwrap();
    let mut ds = file.dataset("series").unwrap();
    ds.write_staged(|b| {
        b.with_data::<i32>(&[10, 20, 30, 40]);
    })
    .unwrap();
    ds.set_attr("note", AttrValue::String("n".repeat(320)))
        .unwrap();
    file.commit().unwrap();
    assert_eq!(ds.header_address().unwrap(), header_addr.get());

    ds.append(&[50, 60, 70, 80]).unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );

    ds.write_staged(|b| {
        b.with_data::<i32>(&[100, 200, 300, 400, 500, 600, 700, 800]);
    })
    .unwrap();
    file.commit().unwrap();
    ds.append(&[900, 1000]).unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        vec![100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    );
    drop(ds);
    file.close().unwrap();

    let engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    let chunks = support::read_object_chunks(&engine, header_addr);
    assert_eq!(chunks.len(), 2);
    assert!(chunk_message_types(&chunks[0]).contains(&MessageType::DATASPACE));
    assert!(!chunk_message_types(&chunks[1]).contains(&MessageType::DATASPACE));
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("series").unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        vec![100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    );
    assert_eq!(
        ds.attrs().unwrap()["note"],
        AttrValue::String("n".repeat(320))
    );
}

#[test]
fn truncated_contiguous_overwrite_never_frees_newly_allocated_payload_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncated_contiguous.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, FixtureKind::NonPersistentFsmAggr);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("other")
        .with_data::<i32>(&[1, 2, 3, 4]);
    let old_values: Vec<i32> = (0..64).collect();
    builder.create_dataset("data").with_data::<i32>(&old_values);
    builder.write(&path).unwrap();

    let (old_offset, old_size) = {
        let file = File::open(&path).unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(offset),
            size,
        } = file.dataset("data").unwrap().layout().unwrap()
        else {
            panic!("expected allocated contiguous layout");
        };
        (offset.get(), size)
    };
    let mut bytes = fs::read(&path).unwrap();
    assert_eq!(old_size, 256);
    assert_eq!(old_offset + old_size, bytes.len() as u64);

    let truncated_eof = old_offset + 64;
    bytes.truncate(usize::try_from(truncated_eof).unwrap());
    bytes[28..36].copy_from_slice(&truncated_eof.to_le_bytes());
    let sb_checksum = format::jenkins_lookup3(&bytes[0..44]);
    bytes[44..48].copy_from_slice(&sb_checksum.to_le_bytes());
    fs::write(&path, &bytes).unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let new_values: Vec<i32> = (1000..1064).collect();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_overwrite(&mut engine, "data", &new_values);
    engine.commit().unwrap();

    let after_first = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(new_offset),
        size: new_size,
    } = after_first.dataset("data").unwrap().layout().unwrap()
    else {
        panic!("expected allocated contiguous layout after overwrite");
    };
    drop(after_first);
    let new_offset = new_offset.get();
    assert_eq!(new_size, 256);
    assert!(new_offset >= truncated_eof);
    let new_end = new_offset + new_size;
    for (section, _) in engine.space.admitted_snapshot().sections() {
        let sec_start = section.start().get();
        let sec_end = section.end().get();
        assert!(
            sec_end <= new_offset || sec_start >= new_end,
            "freed section {sec_start}..{sec_end} overlaps live payload {new_offset}..{new_end}"
        );
    }

    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("other"),
            "pad",
            AttrValue::String("x".repeat(400)),
        )
        .unwrap();
    engine.commit().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        new_values
    );
    assert_eq!(
        reopened.dataset("other").unwrap().attrs().unwrap()["pad"],
        AttrValue::String("x".repeat(400))
    );
}

#[test]
fn phase_zero_rejects_unreadable_fill_value_on_partial_edge_chunked_overwrite_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unreadable_fill_partial_edge.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4, 5])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let mut bytes = fs::read(&path).unwrap();
    {
        let engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        let chunks = support::read_object_chunks(&engine, header_addr);
        assert_eq!(chunks.len(), 1);
        let chunk = &chunks[0];
        let (_, mut pos) = chunk.message_region();
        let mut fill_body_start = None;
        while let Some(record) = chunk.next_record(pos).unwrap() {
            pos = record.range().end;
            if record.msg_type() == MessageType::FILL_VALUE {
                fill_body_start = Some(record.body_range().start);
                break;
            }
        }
        let body_offset = fill_body_start.expect("chunked dataset has FILL_VALUE message");
        let chunk_start = usize::try_from(chunk.span.start().get()).unwrap();
        let chunk_len = usize::try_from(chunk.span.length()).unwrap();
        bytes[chunk_start + body_offset] = 0xFF;
        let checksum = format::jenkins_lookup3(&bytes[chunk_start..chunk_start + chunk_len - 4]);
        bytes[chunk_start + chunk_len - 4..chunk_start + chunk_len]
            .copy_from_slice(&checksum.to_le_bytes());
    }
    fs::write(&path, &bytes).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_overwrite(&mut engine, "data", &[10, 20, 30, 40, 50]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(
        matches!(err, Error::Format(FormatError::UnreadableFillValue)),
        "expected UnreadableFillValue, got {err:?}"
    );
    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[test]
fn phase_zero_rejects_unreadable_reference_datatype_and_reclaimed_storage_reference_with_zero_writes()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reference_screening.h5");
    let region_dt = Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(12).unwrap() },
        ReferenceKind::DatasetRegion,
    ));
    let obj_dt = Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    ));
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("chunked")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2]);
    builder
        .create_dataset("region_refs")
        .with_raw_data(region_dt.clone(), vec![0_u8; 12], 1);
    builder
        .create_dataset("obj_refs")
        .with_raw_data(obj_dt.clone(), vec![0_u8; 8], 1);
    builder.write(&path).unwrap();

    let old_chunk_addr = {
        let file = File::open(&path).unwrap();
        let addr = file.dataset("chunked").unwrap().chunks().unwrap()[0]
            .address()
            .get();
        file.close().unwrap();
        addr
    };
    let before = fs::read(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    let mut region_write = DatasetBuilder::new("");
    region_write.with_raw_data(region_dt, vec![1_u8; 12], 1);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("region_refs"), region_write)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for region reference, got {err:?}");
    };
    assert_eq!(
        reason,
        "a reference this commit writes sits in a datatype whose addresses this screen \
         cannot read — a width other than eight, a dataset-region reference, a \
         variable length of them, or a compound holding one beside a reference it can \
         read — so it cannot be checked against what this commit vacates; supply an \
         8-byte object reference (`with_reference_data`)"
    );

    stage_i32_overwrite(&mut engine, "chunked", &[10, 20, 30, 40]);
    let mut reclaimed_ref = DatasetBuilder::new("");
    reclaimed_ref.with_raw_data(obj_dt, old_chunk_addr.to_le_bytes().to_vec(), 1);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("obj_refs"), reclaimed_ref)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for reclaimed storage reference, got {err:?}");
    };
    assert_eq!(reason, REFERENCE_INTO_RECLAIMED_SPACE);

    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn fixed_header_overwrite_accepts_object_reference_to_coedited_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("coedited_object_reference.h5");
    let obj_dt = Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    ));
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("chunked")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2]);
    builder
        .create_dataset("obj_refs")
        .with_raw_data(obj_dt.clone(), vec![0_u8; 8], 1);
    builder.write(&path).unwrap();

    let chunked_addr = support::dataset_header_address(&path, "chunked");
    let refs_addr = support::dataset_header_address(&path, "obj_refs");

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_overwrite(&mut engine, "chunked", &[100, 200, 300, 400]);
    let mut ref_write = DatasetBuilder::new("");
    ref_write.with_raw_data(obj_dt, chunked_addr.get().to_le_bytes().to_vec(), 1);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("obj_refs"), ref_write)
        .unwrap();
    engine.commit().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(
        support::dataset_header_address(&path, "chunked"),
        chunked_addr
    );
    assert_eq!(
        support::dataset_header_address(&path, "obj_refs"),
        refs_addr
    );
    let reopened = File::open(&path).unwrap();
    let targets = reopened.dataset("obj_refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected dereferenced dataset");
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![100, 200, 300, 400]);
}

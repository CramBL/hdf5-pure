use alloc::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
#[cfg(feature = "deflate")]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderContinuedChunkZero;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::ObjectId;
use rstest::rstest;
use test_util::disk_log::{self, IoEvent, Synchronization};
use test_util::extensible_array;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::sohm;
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;

use super::support::{self, FixtureKind};
use crate::edit::AppendBuilder;
use crate::edit::object_header;
use crate::edit::{SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT, WriteEngine};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{File, FileBuilder, LibVer, Object, SyncPolicy};

#[derive(Clone, Copy, Debug)]
enum AppendIndexCase {
    ExtensibleArrayFiltered,
    ExtensibleArrayUnfiltered,
    FixedArrayFiltered,
    FixedArrayUnfiltered,
    SingleChunkFiltered,
    SingleChunkUnfiltered,
}

fn build_appendable_file(
    path: &Path,
    case: AppendIndexCase,
    kind: FixtureKind,
    initial: &[i32],
    chunk_elems: u64,
) {
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = builder
        .create_dataset("data")
        .with_data::<i32>(initial)
        .with_shape(&[initial.len() as u64])
        .with_chunks(&[chunk_elems]);
    match case {
        AppendIndexCase::SingleChunkUnfiltered => {
            ds.with_maxshape(&[MaxExtent::fixed(chunk_elems).unwrap()]);
        }
        AppendIndexCase::SingleChunkFiltered => {
            ds.with_maxshape(&[MaxExtent::fixed(chunk_elems).unwrap()])
                .with_fletcher32();
        }
        AppendIndexCase::FixedArrayUnfiltered => {
            ds.with_maxshape(&[MaxExtent::fixed(chunk_elems * 8).unwrap()]);
        }
        AppendIndexCase::FixedArrayFiltered => {
            ds.with_maxshape(&[MaxExtent::fixed(chunk_elems * 8).unwrap()])
                .with_fletcher32();
        }
        AppendIndexCase::ExtensibleArrayUnfiltered => {
            ds.with_maxshape(&[MaxExtent::unlimited()]);
        }
        AppendIndexCase::ExtensibleArrayFiltered => {
            ds.with_maxshape(&[MaxExtent::unlimited()])
                .with_fletcher32();
        }
    }
    builder.write(path).unwrap();
}

fn stage_i32_append(engine: &mut WriteEngine, path: &str, values: &[i32]) {
    let mut builder = AppendBuilder::new();
    builder.append::<i32>(values);
    engine
        .stage_dataset_append(&ObjectPathBuf::parse(path).unwrap(), builder)
        .unwrap();
}

fn stage_i32_overwrite(engine: &mut WriteEngine, path: &str, values: &[i32]) {
    let mut builder = DatasetBuilder::new("");
    builder.with_data::<i32>(values);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse(path).unwrap(), builder)
        .unwrap();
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

pub(super) fn write_tight_chunk_zero_appendable_file(
    path: &Path,
    initial: &[i32],
    chunk_elems: u64,
    max_extent: MaxExtent,
    filtered: bool,
) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let ds = builder
        .create_dataset("data")
        .with_data::<i32>(initial)
        .with_shape(&[initial.len() as u64])
        .with_chunks(&[chunk_elems])
        .with_maxshape(&[max_extent]);
    if filtered {
        ds.with_fletcher32();
    }
    builder.write(path).unwrap();

    let header_addr = support::dataset_header_address(path, "data");
    let mut bytes = fs::read(path).unwrap();
    let (widths, base_map, root_addr, continuation_messages, prefix) = {
        let engine = support::open_engine(
            path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        let widths = engine.context.widths();
        let base_map = engine.context.address_map();
        let root_addr = base_map
            .to_physical(engine.context.superblock().root_group_address())
            .unwrap();
        let chunks = support::read_object_chunks(&engine, header_addr);
        assert_eq!(chunks.len(), 1);
        let prefix = chunks[0].props();
        let (region_bytes, mut pos) = chunks[0].message_region();
        let mut all_msgs = Vec::new();
        while let Some(record) = chunks[0].next_record(pos).unwrap() {
            let range = record.range();
            pos = range.end;
            if record.msg_type() != MessageType::NIL
                && record.msg_type() != MessageType::OBJECT_HEADER_CONTINUATION
            {
                all_msgs.extend_from_slice(&region_bytes[range]);
            }
        }
        (widths, base_map, root_addr, all_msgs, prefix)
    };

    let continuation_chunk =
        ObjectHeaderContinuationChunk::new(prefix.layout, widths, &continuation_messages)
            .unwrap()
            .to_bytes()
            .unwrap();
    let continuation_offset = bytes.len() as u64;
    bytes.extend_from_slice(&continuation_chunk);

    let cont = ObjectHeaderContinuation::new(
        base_map
            .to_stored(PhysicalAddress::new(continuation_offset))
            .unwrap(),
        continuation_chunk.len() as u64,
        widths,
    )
    .unwrap();
    let min_empty_len =
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0).unwrap();
    let tight_chunk_zero = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        min_empty_len as u64,
        &[],
        cont,
    )
    .unwrap()
    .encoding()
    .to_bytes()
    .unwrap();
    let tight_offset = bytes.len() as u64;
    bytes.extend_from_slice(&tight_chunk_zero);

    let root_chunks =
        object_header::read_oh_chunks(&BytesSource::new(&bytes), root_addr, base_map, widths)
            .unwrap();
    assert_eq!(root_chunks.len(), 1);
    let root_prefix = root_chunks[0].props();
    let mut root_region = object_header::OhRegion::empty(widths, root_prefix);
    let (root_bytes, mut pos) = root_chunks[0].message_region();
    while let Some(record) = root_chunks[0].next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if record.msg_type() == MessageType::LINK {
            let link = write::Link::hard(
                widths.offsets,
                "data",
                base_map
                    .to_stored(PhysicalAddress::new(tight_offset))
                    .unwrap(),
                None,
                hdf5_pure_core::CharacterSet::Ascii,
            )
            .unwrap();
            root_region
                .push_raw_record(MessageType::LINK, MessageFlags::NONE, 0, &link.to_bytes())
                .unwrap();
        } else if record.msg_type() != MessageType::NIL {
            root_region.push_bytes(&root_bytes[range]);
        }
    }
    let new_root_bytes = object_header::build_v2_object_header(&root_region).unwrap();
    let new_root_offset = bytes.len() as u64;
    bytes.extend_from_slice(&new_root_bytes);

    let eof = bytes.len() as u64;
    let sb = v2_superblock::Superblock::new(Widths::EIGHT)
        .root_header_address(new_root_offset)
        .eof_address(eof)
        .build();
    bytes[..sb.len()].copy_from_slice(&sb);
    fs::write(path, &bytes).unwrap();
}

#[rstest]
#[case::single_unfiltered_none(
    AppendIndexCase::SingleChunkUnfiltered,
    FixtureKind::NonPersistentNone
)]
#[case::single_filtered_aggr(AppendIndexCase::SingleChunkFiltered, FixtureKind::NonPersistentAggr)]
#[case::fixed_unfiltered_none(
    AppendIndexCase::FixedArrayUnfiltered,
    FixtureKind::NonPersistentNone
)]
#[case::fixed_unfiltered_aggr(
    AppendIndexCase::FixedArrayUnfiltered,
    FixtureKind::NonPersistentAggr
)]
#[case::fixed_unfiltered_fsm(
    AppendIndexCase::FixedArrayUnfiltered,
    FixtureKind::NonPersistentFsmAggr
)]
#[case::fixed_unfiltered_pfsm(
    AppendIndexCase::FixedArrayUnfiltered,
    FixtureKind::PersistentFsmAggr
)]
#[case::fixed_unfiltered_page(
    AppendIndexCase::FixedArrayUnfiltered,
    FixtureKind::NonPersistentPage
)]
#[case::fixed_unfiltered_ppage(AppendIndexCase::FixedArrayUnfiltered, FixtureKind::PersistentPage)]
#[case::fixed_filtered_pfsm(AppendIndexCase::FixedArrayFiltered, FixtureKind::PersistentFsmAggr)]
#[case::fixed_filtered_ppage(AppendIndexCase::FixedArrayFiltered, FixtureKind::PersistentPage)]
#[case::extensible_unfiltered_pfsm(
    AppendIndexCase::ExtensibleArrayUnfiltered,
    FixtureKind::PersistentFsmAggr
)]
#[case::extensible_filtered_ppage(
    AppendIndexCase::ExtensibleArrayFiltered,
    FixtureKind::PersistentPage
)]
fn staged_append_power_loss_replay_preserves_all_old_or_all_new_values(
    #[case] case: AppendIndexCase,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_append_power_loss.h5");
    let (initial, appended, chunk_elems): (Vec<i32>, Vec<i32>, u64) = match case {
        AppendIndexCase::SingleChunkUnfiltered | AppendIndexCase::SingleChunkFiltered => {
            ((0..6).collect(), (6..16).collect(), 16)
        }
        AppendIndexCase::ExtensibleArrayFiltered
        | AppendIndexCase::ExtensibleArrayUnfiltered
        | AppendIndexCase::FixedArrayFiltered
        | AppendIndexCase::FixedArrayUnfiltered => ((0..22).collect(), (22..54).collect(), 16),
    };
    let expected: Vec<i32> = initial.iter().chain(&appended).copied().collect();
    build_appendable_file(&path, case, kind, &initial, chunk_elems);

    let header_addr = support::dataset_header_address(&path, "data");
    let full_chunk_before: Option<u64> = {
        let file = File::open(&path).unwrap();
        let chunks = file.dataset("data").unwrap().chunks().unwrap();
        let addr = (initial.len() as u64 >= chunk_elems).then(|| chunks[0].address().get());
        file.close().unwrap();
        addr
    };

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    stage_i32_append(&mut engine, "data", &appended);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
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
        if values == initial {
            observed.insert("old");
            Ok(())
        } else if values == expected {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("partial append state observed: {values:?}"))
        }
    });
    report.assert_clean("fixed-header-staged-append");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), expected);
    if let Some(kept_addr) = full_chunk_before {
        assert_eq!(ds.chunks().unwrap()[0].address().get(), kept_addr);
    }
    reopened.close().unwrap();
}

#[rstest]
#[case::single_unfiltered(AppendIndexCase::SingleChunkUnfiltered, FixtureKind::PersistentFsmAggr)]
#[case::single_filtered(AppendIndexCase::SingleChunkFiltered, FixtureKind::PersistentPage)]
#[case::fixed_unfiltered(AppendIndexCase::FixedArrayUnfiltered, FixtureKind::PersistentFsmAggr)]
#[case::fixed_filtered(AppendIndexCase::FixedArrayFiltered, FixtureKind::PersistentPage)]
#[case::extensible_unfiltered(
    AppendIndexCase::ExtensibleArrayUnfiltered,
    FixtureKind::PersistentFsmAggr
)]
#[case::extensible_filtered(AppendIndexCase::ExtensibleArrayFiltered, FixtureKind::PersistentPage)]
fn staged_append_from_empty_dataset_keeps_header_fixed_and_replays_cleanly(
    #[case] case: AppendIndexCase,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_append_empty.h5");
    let chunk_elems = 8;
    let appended: Vec<i32> = match case {
        AppendIndexCase::SingleChunkUnfiltered | AppendIndexCase::SingleChunkFiltered => {
            (0..5).collect()
        }
        AppendIndexCase::ExtensibleArrayFiltered
        | AppendIndexCase::ExtensibleArrayUnfiltered
        | AppendIndexCase::FixedArrayFiltered
        | AppendIndexCase::FixedArrayUnfiltered => (0..19).collect(),
    };
    build_appendable_file(&path, case, kind, &[], chunk_elems);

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

    stage_i32_append(&mut engine, "data", &appended);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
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
        if values.is_empty() {
            observed.insert("old");
            Ok(())
        } else if values == appended {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("unexpected empty-to-nonempty state: {values:?}"))
        }
    });
    report.assert_clean("fixed-header-empty-staged-append");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
}

#[rstest]
#[case::none(AppendIndexCase::FixedArrayUnfiltered, FixtureKind::NonPersistentNone)]
#[case::aggr(AppendIndexCase::FixedArrayUnfiltered, FixtureKind::NonPersistentAggr)]
#[case::fsm_aggr(AppendIndexCase::FixedArrayFiltered, FixtureKind::NonPersistentFsmAggr)]
#[case::persistent_fsm(
    AppendIndexCase::ExtensibleArrayUnfiltered,
    FixtureKind::PersistentFsmAggr
)]
#[case::persistent_page(AppendIndexCase::ExtensibleArrayFiltered, FixtureKind::PersistentPage)]
#[case::nonpersistent_page(AppendIndexCase::FixedArrayUnfiltered, FixtureKind::NonPersistentPage)]
fn staged_append_on_close_preserves_ordered_kill_states_and_reclaims_replaced_storage(
    #[case] case: AppendIndexCase,
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_append_on_close.h5");
    let initial: Vec<i32> = (0..22).collect();
    let appended: Vec<i32> = (22..40).collect();
    let expected: Vec<i32> = (0..40).collect();
    build_appendable_file(&path, case, kind, &initial, 16);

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

    stage_i32_append(&mut engine, "data", &appended);
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    assert!(support::sync_event_indices(&recording, Synchronization::All).is_empty());
    assert_eq!(
        engine.space.reusable_bytes().unwrap().get() > 0,
        matches!(
            kind,
            FixtureKind::NonPersistentFsmAggr
                | FixtureKind::PersistentFsmAggr
                | FixtureKind::PersistentPage
        )
    );
    assert_eq!(
        engine.fsm_dirty,
        matches!(
            kind,
            FixtureKind::PersistentFsmAggr | FixtureKind::PersistentPage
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
        if values == initial {
            observed.insert("old");
        } else if values == expected {
            observed.insert("new");
        } else {
            panic!("partial append mix at operation {step}: {values:?}");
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
        expected
    );
}

#[test]
fn combined_overwrite_multiple_staged_appends_and_attributes_merge_into_one_header_switch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("combined_append_merge.h5");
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
        .set_attr("tag", AttrValue::I64(1));
    builder
        .create_dataset("multi")
        .with_data::<i32>(&[10, 20, 30])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("refs")
        .with_path_references(&["series", "multi"]);
    builder.write(&path).unwrap();

    let series_addr = support::dataset_header_address(&path, "series");
    let multi_addr = support::dataset_header_address(&path, "multi");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let series_span = support::read_object_chunks(&engine, series_addr)[0].span;
    let multi_span = support::read_object_chunks(&engine, multi_addr)[0].span;

    stage_i32_overwrite(&mut engine, "series", &[100, 200, 300, 400]);
    stage_i32_append(&mut engine, "series", &[500, 600]);
    stage_i32_append(&mut engine, "series", &[700, 800, 900]);
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("series").unwrap(),
            "tag",
            AttrValue::I64(2),
        )
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("series").unwrap(),
            "note",
            AttrValue::String("merged".into()),
        )
        .unwrap();

    stage_i32_append(&mut engine, "multi", &[40, 50]);
    stage_i32_append(&mut engine, "multi", &[60, 70, 80]);

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(
        support::write_event_indices_overlapping(&recording, series_span).len(),
        1
    );
    assert_eq!(
        support::write_event_indices_overlapping(&recording, multi_span).len(),
        1
    );
    assert_eq!(
        support::dataset_header_address(&path, "series"),
        series_addr
    );
    assert_eq!(support::dataset_header_address(&path, "multi"), multi_addr);

    let reopened = File::open(&path).unwrap();
    let series = reopened.dataset("series").unwrap();
    assert_eq!(
        series.read::<i32>().unwrap(),
        vec![100, 200, 300, 400, 500, 600, 700, 800, 900]
    );
    assert_eq!(
        crate::reader::attrs_map(series.attrs().unwrap())["tag"],
        AttrValue::I64(2)
    );
    assert_eq!(
        crate::reader::attrs_map(series.attrs().unwrap())["note"],
        AttrValue::String("merged".into())
    );
    assert_eq!(
        reopened.dataset("multi").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );
    let deref = reopened.dataset("refs").unwrap().dereference().unwrap();
    match (&deref[0], &deref[1]) {
        (Object::Dataset(a), Object::Dataset(b)) => {
            assert_eq!(
                a.read::<i32>().unwrap(),
                vec![100, 200, 300, 400, 500, 600, 700, 800, 900]
            );
            assert_eq!(
                b.read::<i32>().unwrap(),
                vec![10, 20, 30, 40, 50, 60, 70, 80]
            );
        }
        other => panic!("expected two datasets from references, got {other:?}"),
    }
    reopened.close().unwrap();
}

#[test]
fn staged_append_followed_by_overwrite_checks_grown_shape() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_then_overwrite.h5");
    build_appendable_file(
        &path,
        AppendIndexCase::ExtensibleArrayUnfiltered,
        FixtureKind::PersistentFsmAggr,
        &[1, 2, 3, 4],
        4,
    );

    let before = fs::read(&path).unwrap();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &[5, 6]);
    stage_i32_overwrite(&mut engine, "data", &[10, 20, 30, 40]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::EditUnsupported(
            "dataset overwrite shape does not match the on-disk dataset (overwrite, not reshape)"
        )
    ));
    assert_eq!(engine.image.disk_bytes().unwrap(), before);

    stage_i32_append(&mut engine, "data", &[5, 6]);
    stage_i32_overwrite(&mut engine, "data", &[10, 20, 30, 40, 50, 60]);
    engine.commit().unwrap();
    engine.close_session(false).unwrap();
    drop(engine);

    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![10, 20, 30, 40, 50, 60]
    );
}

#[rstest]
#[case::persistent_fsm_always(FixtureKind::PersistentFsmAggr, SyncPolicy::Always)]
#[case::persistent_page_always(FixtureKind::PersistentPage, SyncPolicy::Always)]
#[case::persistent_fsm_on_close(FixtureKind::PersistentFsmAggr, SyncPolicy::OnClose)]
#[case::persistent_page_on_close(FixtureKind::PersistentPage, SyncPolicy::OnClose)]
fn repeated_partial_tail_staged_appends_reclaim_index_and_tail_without_leaking(
    #[case] kind: FixtureKind,
    #[case] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repeated_partial_append.h5");
    build_appendable_file(
        &path,
        AppendIndexCase::ExtensibleArrayUnfiltered,
        kind,
        &(0..10).collect::<Vec<_>>(),
        128,
    );

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(&path, policy, None, MetadataCacheConfig::disabled());
    let mut sizes = Vec::new();
    let mut expected: Vec<i32> = (0..10).collect();
    for round in 0..24_i32 {
        let next = [10 + round];
        expected.extend_from_slice(&next);
        stage_i32_append(&mut engine, "data", &next);
        engine.commit().unwrap();
        sizes.push(engine.image.len());
    }
    engine.close_session(false).unwrap();
    drop(engine);

    let settled = *sizes[..14].iter().max().unwrap();
    assert!(
        sizes[14..].iter().all(|&size| size <= settled),
        "repeated partial-tail staged appends leaked file space: {sizes:?}"
    );
    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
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
fn staged_append_with_userblock_keeps_header_fixed_and_reads_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_append_userblock.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4, 5])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.dataset("data")
        .unwrap()
        .append_staged(|b| {
            b.append::<i32>(&[6, 7, 8, 9, 10]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        (1..=10).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::single_unfiltered(AppendIndexCase::SingleChunkUnfiltered, false)]
#[case::single_filtered(AppendIndexCase::SingleChunkFiltered, true)]
#[case::fixed_unfiltered(AppendIndexCase::FixedArrayUnfiltered, false)]
#[case::fixed_filtered(AppendIndexCase::FixedArrayFiltered, true)]
#[case::extensible_unfiltered(AppendIndexCase::ExtensibleArrayUnfiltered, false)]
#[case::extensible_filtered(AppendIndexCase::ExtensibleArrayFiltered, true)]
fn immediate_append_and_buffered_appender_on_split_chunk_zero_dataspace_update_chunk_zero(
    #[case] case: AppendIndexCase,
    #[case] filtered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split_chunk_zero_immediate_append.h5");
    let chunk_elems = 4_u64;
    build_appendable_file(
        &path,
        case,
        FixtureKind::PersistentFsmAggr,
        &[],
        chunk_elems,
    );
    let header_addr = support::dataset_header_address(&path, "data");

    {
        let file = crate::reader::test_util::open_rw(&path).unwrap();
        let mut ds = file.dataset("data").unwrap();
        ds.set_attr("split_pad", AttrValue::String("x".repeat(320)))
            .unwrap();
        drop(ds);
        file.commit().unwrap();
        file.close().unwrap();
    }

    let (chunk0_span, ochk_span) = {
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
        assert!(chunk_message_types(&chunks[1]).contains(&MessageType::DATA_LAYOUT));
        (chunks[0].span, chunks[1].span)
    };

    let mut expected = Vec::new();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    let first_batch = vec![10_i32, 20];
    expected.extend_from_slice(&first_batch);
    let first_raw: Vec<u8> = first_batch.iter().flat_map(|v| v.to_le_bytes()).collect();
    disk_log::start();
    engine
        .append_inplace_bytes(
            crate::edit::AppendTarget::Path(&ObjectPathBuf::parse("data").unwrap()),
            crate::edit::AppendOptions::new(),
            Some(&Datatype::i32()),
            &first_raw,
        )
        .unwrap();
    let first_recording = disk_log::finish();

    let chunk0_writes: Vec<_> = first_recording
        .events
        .iter()
        .filter_map(|event| match *event {
            IoEvent::Write {
                offset, requested, ..
            } if offset >= chunk0_span.start().get()
                && offset + requested as u64 <= chunk0_span.end().get() =>
            {
                Some((offset, requested))
            }
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } | IoEvent::Write { .. } => None,
        })
        .collect();
    assert_eq!(chunk0_writes.len(), 1);
    assert!(chunk0_writes[0].0 > chunk0_span.start().get());
    assert!(chunk0_writes[0].1 < chunk0_span.length() as usize);
    let ochk_writes = support::write_event_indices_overlapping(&first_recording, ochk_span);
    match case {
        AppendIndexCase::SingleChunkUnfiltered
        | AppendIndexCase::SingleChunkFiltered
        | AppendIndexCase::FixedArrayUnfiltered
        | AppendIndexCase::FixedArrayFiltered => assert!(!ochk_writes.is_empty()),
        AppendIndexCase::ExtensibleArrayUnfiltered | AppendIndexCase::ExtensibleArrayFiltered => {
            assert!(ochk_writes.is_empty());
        }
    }

    let trace = PowerLossTrace::parse(base_bytes, &first_recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("split header unreadable: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values.is_empty() {
            observed.insert("old");
            Ok(())
        } else if values == first_batch {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("torn split-header immediate append: {values:?}"))
        }
    });
    report.assert_clean("split-header-immediate-append");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));

    engine.close_session(false).unwrap();
    drop(engine);

    {
        let file = crate::reader::test_util::open_rw(&path).unwrap();
        let mut ds = file.dataset("data").unwrap();
        let second: Vec<i32> = match case {
            AppendIndexCase::SingleChunkUnfiltered | AppendIndexCase::SingleChunkFiltered => {
                vec![30, 40]
            }
            AppendIndexCase::ExtensibleArrayFiltered
            | AppendIndexCase::ExtensibleArrayUnfiltered
            | AppendIndexCase::FixedArrayFiltered
            | AppendIndexCase::FixedArrayUnfiltered => (30..130).step_by(10).collect(),
        };
        expected.extend_from_slice(&second);
        let mut appender = ds.buffered_appender().unwrap();
        appender.append(&second[..1]).unwrap();
        appender.append(&second[1..]).unwrap();
        appender.finish().unwrap();
        assert_eq!(ds.read::<i32>().unwrap(), expected);
        assert_eq!(ds.filters().unwrap().is_empty(), !filtered);
        drop(ds);
        file.close().unwrap();
    }

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), expected);
    assert_eq!(
        crate::reader::attrs_map(ds.attrs().unwrap())["split_pad"],
        AttrValue::String("x".repeat(320))
    );
    reopened.close().unwrap();
}

#[rstest]
#[case::single_unfiltered(MaxExtent::fixed(4).unwrap(), false)]
#[case::single_filtered(MaxExtent::fixed(4).unwrap(), true)]
#[case::fixed_unfiltered(MaxExtent::fixed(20).unwrap(), false)]
#[case::fixed_filtered(MaxExtent::fixed(20).unwrap(), true)]
#[case::extensible_unfiltered(MaxExtent::unlimited(), false)]
#[case::extensible_filtered(MaxExtent::unlimited(), true)]
fn immediate_append_and_buffered_appender_work_when_dataspace_lives_in_ochk_continuation(
    #[case] max_extent: MaxExtent,
    #[case] filtered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("continuation_dataspace_immediate_append.h5");
    write_tight_chunk_zero_appendable_file(&path, &[], 4, max_extent, filtered);
    let header_addr = support::dataset_header_address(&path, "data");

    {
        let engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        let chunks = support::read_object_chunks(&engine, header_addr);
        assert_eq!(chunks.len(), 2);
        assert!(!chunk_message_types(&chunks[0]).contains(&MessageType::DATASPACE));
        assert!(chunk_message_types(&chunks[1]).contains(&MessageType::DATASPACE));
        assert!(chunk_message_types(&chunks[1]).contains(&MessageType::DATA_LAYOUT));
    }

    let mut expected = vec![1_i32, 2];
    {
        let file = crate::reader::test_util::open_rw(&path).unwrap();
        let mut ds = file.dataset("data").unwrap();
        ds.append(&expected).unwrap();
        let more: Vec<i32> = if max_extent.size() == Some(4) {
            vec![3, 4]
        } else {
            (3..=11).collect()
        };
        expected.extend_from_slice(&more);
        let mut appender = ds.buffered_appender().unwrap();
        appender.append(&more[..1]).unwrap();
        appender.append(&more[1..]).unwrap();
        appender.finish().unwrap();
        drop(ds);
        file.close().unwrap();
    }

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        expected
    );
    reopened.close().unwrap();
}

#[test]
fn interleaving_immediate_append_and_staged_edits_on_split_header_stays_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interleaved_append_edits.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("other")
        .with_data::<i32>(&[100, 200])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let series_addr = support::dataset_header_address(&path, "series");
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut series = file.dataset("series").unwrap();
    let mut other = file.dataset("other").unwrap();

    series.append(&[3, 4]).unwrap();
    series
        .set_attr("pad", AttrValue::String("p".repeat(320)))
        .unwrap();
    let conflict = series.append(&[5]).unwrap_err();
    let Error::AppendInPlaceUnsupported(reason) = conflict else {
        panic!("expected AppendInPlaceUnsupported, got {conflict:?}");
    };
    assert_eq!(
        reason,
        "the dataset or an ancestor has a staged edit pending in this session\n\
         HINT: commit the staged edits first, or use append_staged"
    );
    other.append(&[300]).unwrap();
    file.commit().unwrap();

    series.append(&[5, 6]).unwrap();
    series
        .append_staged(|b| {
            b.append::<i32>(&[7, 8, 9]);
        })
        .unwrap();
    let conflict = series.append(&[10]).unwrap_err();
    let Error::AppendInPlaceUnsupported(reason) = conflict else {
        panic!("expected AppendInPlaceUnsupported, got {conflict:?}");
    };
    assert_eq!(
        reason,
        "the dataset or an ancestor has a staged edit pending in this session\n\
         HINT: commit the staged edits first, or use append_staged"
    );
    file.commit().unwrap();

    series.append(&[10, 11]).unwrap();
    series
        .write_staged(|b| {
            b.with_data::<i32>(&(101..=111).collect::<Vec<_>>());
        })
        .unwrap();
    series
        .append_staged(|b| {
            b.append::<i32>(&[112, 113]);
        })
        .unwrap();
    file.commit().unwrap();

    {
        let mut appender = series.buffered_appender().unwrap();
        appender.append(&[114, 115, 116]).unwrap();
        appender.finish().unwrap();
    }
    assert_eq!(
        series.read::<i32>().unwrap(),
        (101..=116).collect::<Vec<_>>()
    );
    assert_eq!(other.read::<i32>().unwrap(), vec![100, 200, 300]);
    drop(other);
    drop(series);
    file.close().unwrap();

    assert_eq!(
        support::dataset_header_address(&path, "series"),
        series_addr
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("series").unwrap().read::<i32>().unwrap(),
        (101..=116).collect::<Vec<_>>()
    );
    assert_eq!(
        reopened.dataset("other").unwrap().read::<i32>().unwrap(),
        vec![100, 200, 300]
    );
    reopened.close().unwrap();
}

#[test]
fn phase_zero_rejects_invalid_staged_appends_and_sohm_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phase_zero_append_rejections.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.create_group_with("grp", |_| {});
    builder
        .create_dataset("contig")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder
        .create_dataset("capped")
        .with_data::<i32>(&[1, 2, 3])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(6).unwrap()]);
    builder
        .create_dataset("rank2")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[2, 2])
        .with_chunks(&[2, 2])
        .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(2).unwrap()]);
    builder.write(&path).unwrap();

    let before = fs::read(&path).unwrap();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );

    stage_i32_append(&mut engine, "capped", &[4, 5, 6, 7]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported("append exceeds the dataset's maximum first dimension")
    ));
    assert!(!engine.has_staged_edits());

    let mut wrong_type = AppendBuilder::new();
    wrong_type.append::<f64>(&[1.0]);
    engine
        .stage_dataset_append(&ObjectPathBuf::parse("capped").unwrap(), wrong_type)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported(
            "append datatype does not match the on-disk dataset (wrong element type or byte order)"
        )
    ));

    stage_i32_append(&mut engine, "contig", &[5]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported("append requires a chunked dataset")
    ));

    stage_i32_append(&mut engine, "rank2", &[5, 6]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported("append requires a rank-1 dataset in this release")
    ));

    stage_i32_append(&mut engine, "grp", &[5]);
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported("append target is a group, not a dataset")
    ));

    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);

    let sohm_path = dir.path().join("sohm_append.h5");
    build_appendable_file(
        &sohm_path,
        AppendIndexCase::ExtensibleArrayUnfiltered,
        FixtureKind::NonPersistentNone,
        &[1, 2, 3, 4],
        4,
    );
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
    stage_i32_append(&mut sohm_engine, "data", &[5, 6]);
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
fn staged_append_fault_injection_rolls_back_phase_one_and_interrupts_after_live_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_faults.h5");
    build_appendable_file(
        &path,
        AppendIndexCase::ExtensibleArrayUnfiltered,
        FixtureKind::PersistentFsmAggr,
        &(0..10).collect::<Vec<_>>(),
        8,
    );

    let before_bytes = fs::read(&path).unwrap();
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &(10..20).collect::<Vec<_>>());
    disk_log::start();
    disk_log::fail_write_after(0, 0);
    let err = engine.commit().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();
    let Error::Io(io_err) = err else {
        panic!("expected Error::Io before live mutation, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::Other);
    assert!(!engine.has_staged_edits());
    assert_eq!(engine.image.disk_bytes().unwrap(), before_bytes);

    let control_path = dir.path().join("append_fault_control.h5");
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
    stage_i32_append(&mut control, "data", &(10..20).collect::<Vec<_>>());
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
    stage_i32_append(&mut engine, "data", &(10..20).collect::<Vec<_>>());
    disk_log::start();
    disk_log::fail_write_after(sb_write_index, 0);
    let err = engine.commit().unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();
    let Error::CommitInterrupted { source } = err else {
        panic!("expected Error::CommitInterrupted, got {err:?}");
    };
    let Error::Io(io_err) = *source else {
        panic!("expected inner Error::Io, got {source:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::Other);
    assert!(!engine.has_staged_edits());

    stage_i32_append(&mut engine, "data", &[99]);
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(err, Error::AllocationPublicationUncertain),
        "{err:?}"
    );
    drop(engine);
}

#[test]
fn staged_append_keeps_mixed_commits_fixed_and_relocates_only_undersized_group() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_path = dir.path().join("mixed_append_fixed.h5");
    build_appendable_file(
        &mixed_path,
        AppendIndexCase::ExtensibleArrayUnfiltered,
        FixtureKind::NonPersistentNone,
        &[1, 2, 3, 4],
        4,
    );
    let old_root = File::open(&mixed_path)
        .unwrap()
        .superblock()
        .root_group_address();
    let file = crate::reader::test_util::open_rw(&mixed_path).unwrap();
    file.dataset("data")
        .unwrap()
        .append_staged(|b| {
            b.append::<i32>(&[5, 6, 7, 8]);
        })
        .unwrap();
    file.copy("data", "copied").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&mixed_path).unwrap();
    assert_eq!(reopened.superblock().root_group_address(), old_root);
    assert_eq!(
        reopened.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        reopened.dataset("copied").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    reopened.close().unwrap();

    let undersized_path = dir.path().join("undersized_append_fallback.h5");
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

    let file = crate::reader::test_util::open_rw(&undersized_path).unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_data::<i32>(&[1, 2, 3])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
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
    let file = crate::reader::test_util::open_rw(&undersized_path).unwrap();
    file.group("g")
        .unwrap()
        .set_attr("k", AttrValue::I32(1))
        .unwrap();
    file.dataset("d")
        .unwrap()
        .append_staged(|b| {
            b.append::<i32>(&[4, 5, 6]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&undersized_path).unwrap();
    assert_eq!(reopened.superblock().root_group_address(), old_root);
    assert_eq!(
        crate::reader::attrs_map(reopened.group("g").unwrap().attrs().unwrap())["k"],
        AttrValue::I32(1)
    );
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6]
    );
    reopened.close().unwrap();
    assert_ne!(
        support::group_header_address(&undersized_path, "g"),
        old_group_addr
    );
    assert_eq!(
        support::dataset_header_address(&undersized_path, "d"),
        old_dataset_addr
    );
}

#[cfg(feature = "deflate")]
#[test]
fn phase_zero_rejects_unreadable_fill_value_on_partial_staged_append_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unreadable_fill_append.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_deflate(DeflateLevel::Six);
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
    stage_i32_append(&mut engine, "data", &[5, 6]);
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
fn phase_zero_rejects_shared_fill_value_on_partial_staged_append_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_fill_append.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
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
        let mut fill_flags_offset = None;
        while let Some(record) = chunk.next_record(pos).unwrap() {
            pos = record.range().end;
            if record.msg_type() == MessageType::FILL_VALUE {
                fill_flags_offset = Some(record.range().start + 3);
                break;
            }
        }
        let flags_offset = fill_flags_offset.expect("chunked dataset has FILL_VALUE message");
        let chunk_start = usize::try_from(chunk.span.start().get()).unwrap();
        let chunk_len = usize::try_from(chunk.span.length()).unwrap();
        bytes[chunk_start + flags_offset] |= MessageFlags::SHARED.get();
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
    stage_i32_append(&mut engine, "data", &[5, 6]);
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

#[rstest]
#[case::without_userblock(None)]
#[case::with_userblock(Some(UserblockSize::MIN))]
fn staged_append_on_multi_block_extensible_array_reclaims_index_and_partial_tail(
    #[case] userblock: Option<UserblockSize>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ea_multi_block_reclaim.h5");
    let fixture = build_multi_block_extensible_array_fixture(&path, 502, 4, userblock);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &[502, 503, 504, 505, 506, 507]);
    engine.commit().unwrap();

    for &span in &fixture.index_spans {
        assert!(
            reusable_contains(&engine, span),
            "old ExtensibleArray index span {span:?} was not reclaimed"
        );
    }
    assert!(
        reusable_contains(&engine, fixture.tail_range),
        "replaced partial tail {:?} was not reclaimed",
        fixture.tail_range
    );
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), (0..508).collect::<Vec<_>>());
    let new_chunks = ds.chunks().unwrap();
    for (index, &kept) in fixture.kept_ranges.iter().enumerate() {
        assert_eq!(new_chunks[index].address(), kept.start());
    }
    reopened.close().unwrap();
}

#[rstest]
#[case::base_address_overflow(KeptChunkOverflowKind::BaseAddress)]
#[case::range_end_overflow(KeptChunkOverflowKind::RangeEnd)]
fn staged_append_skips_reclamation_when_kept_chunk_physical_range_overflows(
    #[case] kind: KeptChunkOverflowKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kept_chunk_overflow.h5");
    let userblock = match kind {
        KeptChunkOverflowKind::BaseAddress => Some(UserblockSize::MIN),
        KeptChunkOverflowKind::RangeEnd => None,
    };
    let fixture = build_multi_block_extensible_array_fixture(&path, 502, 4, userblock);
    let base_offset = userblock.map_or(0, UserblockSize::get);
    let old_stored = fixture.kept_ranges[0].start().get() - base_offset;
    let overflowing_stored = match kind {
        KeptChunkOverflowKind::BaseAddress => u64::MAX - (base_offset / 2),
        KeptChunkOverflowKind::RangeEnd => u64::MAX - (fixture.kept_ranges[0].length() / 2),
    };
    patch_inline_ea_chunk_address(&path, &fixture.index_spans, old_stored, overflowing_stored);

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &[502, 503, 504, 505]);
    engine.commit().unwrap();

    for &span in &fixture.index_spans {
        assert!(
            !reusable_overlaps(&engine, span),
            "old index span {span:?} must not be reclaimed when a kept chunk overflows"
        );
    }
    assert!(
        !reusable_overlaps(&engine, fixture.tail_range),
        "old partial tail {:?} must not be reclaimed when a kept chunk overflows",
        fixture.tail_range
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[rstest]
#[case::first(IndexSpanPosition::First)]
#[case::middle(IndexSpanPosition::Middle)]
#[case::last(IndexSpanPosition::Last)]
fn staged_append_skips_index_reclamation_when_kept_chunk_overlaps_index_span(
    #[case] position: IndexSpanPosition,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kept_chunk_overlaps_index.h5");
    let fixture = build_multi_block_extensible_array_fixture(&path, 502, 4, None);
    let target_span = match position {
        IndexSpanPosition::First => fixture.index_spans[0],
        IndexSpanPosition::Middle => fixture.index_spans[fixture.index_spans.len() / 2],
        IndexSpanPosition::Last => *fixture.index_spans.last().unwrap(),
    };
    let patched_kept =
        FileRange::new(target_span.start(), fixture.kept_ranges[0].length()).unwrap();
    assert!(!patched_kept.overlaps(fixture.tail_range));
    patch_inline_ea_chunk_address(
        &path,
        &fixture.index_spans,
        fixture.kept_ranges[0].start().get(),
        target_span.start().get(),
    );

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &[502, 503, 504, 505]);
    engine.commit().unwrap();

    for &span in &fixture.index_spans {
        assert!(
            !reusable_overlaps(&engine, span),
            "old index span {span:?} must not be reclaimed when a kept chunk overlaps {position:?}"
        );
    }
    assert!(
        reusable_contains(&engine, fixture.tail_range),
        "disjoint partial tail {:?} should still be reclaimed",
        fixture.tail_range
    );
    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn staged_append_skips_tail_reclamation_when_kept_chunk_overlaps_partial_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kept_chunk_overlaps_tail.h5");
    let fixture = build_multi_block_extensible_array_fixture(&path, 502, 4, None);
    let patched_kept =
        FileRange::new(fixture.tail_range.start(), fixture.kept_ranges[0].length()).unwrap();
    assert!(
        fixture
            .index_spans
            .iter()
            .all(|span| !span.overlaps(patched_kept))
    );
    patch_inline_ea_chunk_address(
        &path,
        &fixture.index_spans,
        fixture.kept_ranges[0].start().get(),
        fixture.tail_range.start().get(),
    );

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        None,
        MetadataCacheConfig::disabled(),
    );
    stage_i32_append(&mut engine, "data", &[502, 503, 504, 505]);
    engine.commit().unwrap();

    assert!(
        !reusable_overlaps(&engine, fixture.tail_range),
        "partial tail {:?} must not be reclaimed when a kept chunk overlaps it",
        fixture.tail_range
    );
    for &span in &fixture.index_spans {
        assert!(
            reusable_contains(&engine, span),
            "disjoint index span {span:?} should still be reclaimed"
        );
    }
    engine.close_session(false).unwrap();
    drop(engine);
}

#[test]
fn repeated_small_staged_appends_defer_truncation_until_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("small_staged_append_loop.h5");
    let initial: Vec<u64> = (0..40).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("rows")
        .with_data::<u64>(&initial)
        .with_shape(&[40])
        .with_chunks(&[64])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let sb_range = FileRange::new(PhysicalAddress::ZERO, 48).unwrap();
    let total_appends = 10u64;
    let file = File::open_rw(&path).unwrap();
    let mut steady_syncs = Vec::new();
    let mut steady_sb_writes = Vec::new();
    let mut steady_resizes = Vec::new();

    for step in 0..total_appends {
        let next_value = 40 + step;
        file.dataset("rows")
            .unwrap()
            .append_staged(|append| {
                append.append::<u64>(&[next_value]);
            })
            .unwrap();
        disk_log::start();
        file.commit().unwrap();
        let recording = disk_log::finish();
        if step >= 1 {
            steady_syncs.push(support::sync_event_indices(&recording, Synchronization::All).len());
            steady_sb_writes
                .push(support::write_event_indices_overlapping(&recording, sb_range).len());
            steady_resizes.push(support::resize_event_indices(&recording).len());
        }
    }

    assert!(
        steady_syncs.iter().all(|&count| count <= 2),
        "steady-state commits must perform at most 2 SyncAll barriers each: {steady_syncs:?}"
    );
    assert!(
        steady_sb_writes.iter().all(|&count| count == 0),
        "steady-state commits must perform 0 superblock writes: {steady_sb_writes:?}"
    );
    assert!(
        steady_resizes.iter().all(|&count| count == 0),
        "steady-state commits must perform 0 truncations: {steady_resizes:?}"
    );

    let len_before_close = fs::metadata(&path).unwrap().len();
    disk_log::start();
    file.close().unwrap();
    let close_recording = disk_log::finish();

    let close_sb_writes = support::write_event_indices_overlapping(&close_recording, sb_range);
    let close_resizes = support::resize_event_indices(&close_recording);
    let close_syncs = support::sync_event_indices(&close_recording, Synchronization::All);
    assert_eq!(close_sb_writes.len(), 1);
    assert_eq!(close_resizes.len(), 1);
    assert!(close_sb_writes[0] < close_resizes[0]);
    assert!(
        close_syncs
            .iter()
            .any(|&sync| sync > close_sb_writes[0] && sync < close_resizes[0])
    );
    assert!(close_syncs.iter().any(|&sync| sync > close_resizes[0]));

    let len_after_close = fs::metadata(&path).unwrap().len();
    assert!(
        len_after_close < len_before_close,
        "close must shrink deferred trailing free space ({len_before_close} -> {len_after_close})"
    );
    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.file_size(), len_after_close);
    assert_eq!(
        reopened.dataset("rows").unwrap().read::<u64>().unwrap(),
        (0..40 + total_appends).collect::<Vec<u64>>()
    );
    reopened.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum KeptChunkOverflowKind {
    BaseAddress,
    RangeEnd,
}

#[derive(Clone, Copy, Debug)]
enum IndexSpanPosition {
    First,
    Last,
    Middle,
}

struct MultiBlockAppendFixture {
    index_spans: Vec<FileRange>,
    kept_ranges: Vec<FileRange>,
    tail_range: FileRange,
}

fn reusable_contains(engine: &WriteEngine, range: FileRange) -> bool {
    let stored = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    let end = stored.get() + range.length();
    engine
        .space
        .reusable_sections()
        .any(|section| section.start().get() <= stored.get() && end <= section.end().get())
}

fn reusable_overlaps(engine: &WriteEngine, range: FileRange) -> bool {
    let stored = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    let end = stored.get() + range.length();
    engine
        .space
        .reusable_sections()
        .any(|section| section.start().get() < end && stored.get() < section.end().get())
}

fn build_multi_block_extensible_array_fixture(
    path: &Path,
    initial_len: i32,
    chunk_elems: u64,
    userblock: Option<UserblockSize>,
) -> MultiBlockAppendFixture {
    let initial: Vec<i32> = (0..initial_len).collect();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_threshold(1));
    if let Some(size) = userblock {
        builder.with_userblock(size);
    }
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("data")
        .with_data::<i32>(&initial)
        .with_shape(&[initial.len() as u64])
        .with_chunks(&[chunk_elems])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(path).unwrap();

    let header_addr = support::dataset_header_address(path, "data");
    let chunk_ranges: Vec<FileRange> = {
        let file = File::open(path).unwrap();
        let ranges = file
            .dataset("data")
            .unwrap()
            .chunks()
            .unwrap()
            .into_iter()
            .map(|chunk| FileRange::new(chunk.address(), chunk.storage_size()).unwrap())
            .collect();
        file.close().unwrap();
        ranges
    };
    let index_spans = {
        let mut engine = support::open_engine(
            path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        let spans = engine
            .chunked_index_spans(ObjectId::new(header_addr))
            .unwrap();
        engine.close_session(false).unwrap();
        spans
    };
    assert!(
        index_spans.len() >= 5,
        "expected multi-block ExtensibleArray index, got {} spans",
        index_spans.len()
    );
    assert!(index_spans.windows(2).all(|pair| pair[0].precedes(pair[1])));
    let (&tail_range, kept_slice) = chunk_ranges.split_last().unwrap();
    MultiBlockAppendFixture {
        index_spans,
        kept_ranges: kept_slice.to_vec(),
        tail_range,
    }
}

fn patch_inline_ea_chunk_address(
    path: &Path,
    index_spans: &[FileRange],
    old_stored_address: u64,
    new_stored_address: u64,
) {
    let mut bytes = fs::read(path).unwrap();
    let eaib_span = index_spans
        .iter()
        .copied()
        .find(|span| {
            let start = usize::try_from(span.start().get()).unwrap();
            let end = usize::try_from(span.end().get()).unwrap();
            bytes[start..end].starts_with(extensible_array::INDEX_SIGNATURE)
                && end - start
                    > extensible_array::INDEX_SIGNATURE.len() + extensible_array::CHECKSUM_BYTES
        })
        .expect("ExtensibleArray index must contain an EAIB block");
    let block_start = usize::try_from(eaib_span.start().get()).unwrap();
    let block_end = usize::try_from(eaib_span.end().get()).unwrap();
    let checksum_start = block_end - extensible_array::CHECKSUM_BYTES;
    let old_bytes = old_stored_address.to_le_bytes();
    let payload = &bytes[block_start..checksum_start];
    let matches: Vec<usize> = payload
        .windows(old_bytes.len())
        .enumerate()
        .filter_map(|(offset, window)| (window == old_bytes).then_some(offset))
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "expected unique stored chunk address {old_stored_address:#x} in EAIB, found {matches:?}"
    );
    let patch_pos = block_start + matches[0];
    bytes[patch_pos..patch_pos + old_bytes.len()]
        .copy_from_slice(&new_stored_address.to_le_bytes());
    let checksum = format::jenkins_lookup3(&bytes[block_start..checksum_start]);
    bytes[checksum_start..block_end].copy_from_slice(&checksum.to_le_bytes());
    fs::write(path, &bytes).unwrap();
}

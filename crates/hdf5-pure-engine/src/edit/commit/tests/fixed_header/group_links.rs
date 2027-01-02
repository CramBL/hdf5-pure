use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
#[cfg(feature = "deflate")]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::{
    AttrValue, BaseAddress, CharacterSet, ExternalLink, FileSpaceSettings, IterationOrder,
    MaxExtent, MessageType, PhysicalAddress, SoftLink, UserblockSize,
};
use hdf5_pure_format::__private::{
    DecodeFrame as _, LinkInfoMessage, MessageFlags, ObjectHeaderContinuedChunkZero, write,
};
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::disk_log::{self, IoEvent};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};

use super::support::{self, FixtureKind};
use crate::edit::commit::fixed_header::{FixedHeaderSwitches, SwitchStage};
use crate::edit::object_header::fixed_v2::{ChunkZeroRetention, V2HeaderUpdatePlan};
use crate::edit::object_header::fixed_v2_counts::{V2ObjectRevisionPlan, V2ObjectRevisionSpec};
use crate::edit::object_header::{self, OhRegion, TimestampUpdate};
use crate::edit::{WriteEngine, open_observed_engine};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{
    AppendBuilder, ContiguousStorage, CreationOrder, File, FileAccessProperties, FileBuilder,
    FileLocking, Layout, LibVer, LinkPhaseChange, Object, PersistedFreeSpacePolicy, SyncPolicy,
};

fn open_rw_engine(path: &Path) -> WriteEngine {
    WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap()
}

fn refcount_body(count: u32) -> [u8; 5] {
    let mut body = [0u8; 5];
    body[1..5].copy_from_slice(&count.to_le_bytes());
    body
}

fn assert_first_block_sector_contained_and_continuation_capable(
    engine: &WriteEngine,
    addr: PhysicalAddress,
) {
    let chunks = support::read_object_chunks(engine, addr);
    let root_chunk = &chunks[0];
    let min_chunk_zero = ObjectHeaderContinuedChunkZero::minimum_chunk_len(
        root_chunk.props(),
        engine.context.widths(),
        0,
    )
    .unwrap();
    assert!(
        root_chunk.span.length() >= min_chunk_zero as u64,
        "chunk 0 length {} is below minimum continuation-capable chunk 0 length {min_chunk_zero}",
        root_chunk.span.length()
    );
    if root_chunk.span.length() <= PHYSICAL_SECTOR_SIZE {
        let start = root_chunk.span.start().get();
        let last = root_chunk.span.end().get() - 1;
        assert_eq!(
            start / PHYSICAL_SECTOR_SIZE,
            last / PHYSICAL_SECTOR_SIZE,
            "chunk 0 {start}..{} straddles a 512-byte physical sector boundary",
            root_chunk.span.end().get()
        );
    }
}

fn read_stored_count(engine: &WriteEngine, addr: PhysicalAddress) -> u32 {
    let chunks = support::read_object_chunks(engine, addr);
    OhRegion::from_chunks(&chunks, engine.context.widths())
        .unwrap()
        .reference_count()
        .unwrap()
}

fn extent_is_reusable(engine: &WriteEngine, range: FileRange) -> bool {
    let stored = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    engine.space.reusable_sections().any(|section| {
        section.start() <= stored && section.end().get() >= stored.get() + range.length()
    })
}

fn install_hard_link_in_root(engine: &mut WriteEngine, link_name: &str, target: PhysicalAddress) {
    let root_addr = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let stored_target = engine.context.address_map().to_stored(target).unwrap();
    let target_chunks = support::read_object_chunks(engine, target);
    let mut target_region = OhRegion::from_chunks(&target_chunks, engine.context.widths()).unwrap();
    let next_count = target_region.reference_count().unwrap() + 1;
    let body = refcount_body(next_count);
    if let Some(splice) = target_region
        .splice_first(MessageType::OBJECT_REFERENCE_COUNT)
        .unwrap()
    {
        target_region = target_region.with_bytes(splice.replace_body(&body).unwrap());
    } else {
        target_region
            .push_raw_record(
                MessageType::OBJECT_REFERENCE_COUNT,
                MessageFlags::NONE,
                0,
                &body,
            )
            .unwrap();
    }
    let root_chunks = support::read_object_chunks(engine, root_addr);
    let mut root_region = OhRegion::from_chunks(&root_chunks, engine.context.widths()).unwrap();
    let link = write::Link::hard(
        engine.context.widths().offsets,
        link_name,
        stored_target,
        None,
        CharacterSet::Ascii,
    )
    .unwrap();
    root_region
        .push_message(link, MessageFlags::NONE, 0)
        .unwrap();

    let target_plan = V2HeaderUpdatePlan::plan(
        &target_chunks,
        &target_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(target_prepared) = target_plan else {
        panic!("expected ready target plan when installing hard link");
    };
    let root_plan = V2HeaderUpdatePlan::plan(
        &root_chunks,
        &root_region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(root_prepared) = root_plan else {
        panic!("expected ready root plan when installing hard link");
    };
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            target_prepared
                .write_phase_one(phase_one)?
                .extend_switches(SwitchStage::ReferenceCountIncrement, &mut switches);
            root_prepared
                .write_phase_one(phase_one)?
                .extend_switches(SwitchStage::ObjectAndLink, &mut switches);
            Ok(switches)
        })
        .unwrap();
    engine.force_sync().unwrap();
}

#[rstest]
#[case::no_userblock(0)]
#[case::userblock_512(512)]
fn creating_nested_groups_and_diverse_datasets_places_sector_contained_headers_without_moving_siblings(
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("creations.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    builder
        .create_dataset("sibling")
        .with_data::<i32>(&[10, 20]);
    builder
        .create_dataset("appendable")
        .with_data::<i32>(&[1, 2])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.create_group("existing");
    builder.write(&path).unwrap();

    let root_before = {
        let f = File::open(&path).unwrap();
        PhysicalAddress::new(f.root().header_address().unwrap())
    };
    let sibling_before = support::dataset_header_address(&path, "sibling");
    let appendable_before = support::dataset_header_address(&path, "appendable");
    let existing_before = support::group_header_address(&path, "existing");

    let mut engine = open_rw_engine(&path);
    engine
        .create_group(&ObjectPathBuf::parse("nested").unwrap())
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("nested/a").unwrap())
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("nested/a/b").unwrap())
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("nested").unwrap())
        .unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("nested/a").unwrap(),
            "label",
            AttrValue::I64(42),
        )
        .unwrap();

    let mut contiguous = DatasetBuilder::new("cont");
    contiguous.with_data::<i32>(&[3, 4, 5]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("existing/cont").unwrap(), contiguous)
        .unwrap();

    let mut chunked = DatasetBuilder::new("chunked");
    chunked
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_shuffle()
        .set_attr("created_attr", AttrValue::I32(7));
    #[cfg(feature = "deflate")]
    chunked.with_deflate(DeflateLevel::Six);
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("nested/a/b/chunked").unwrap(),
            chunked,
        )
        .unwrap();

    let mut strings = DatasetBuilder::new("strings");
    strings.with_vlen_strings(&["alpha", "beta"]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("nested/strings").unwrap(), strings)
        .unwrap();

    let mut path_refs = DatasetBuilder::new("path_refs");
    path_refs.with_path_references(&["nested/a/b/chunked", "existing"]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("path_refs").unwrap(), path_refs)
        .unwrap();

    let mut raw_refs = DatasetBuilder::new("raw_refs");
    raw_refs.with_reference_data(&[existing_before.get() - userblock]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("raw_refs").unwrap(), raw_refs)
        .unwrap();

    let mut overwrite = DatasetBuilder::new("");
    overwrite.with_data::<i32>(&[30, 40]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("sibling").unwrap(), overwrite)
        .unwrap();

    let mut append = AppendBuilder::new();
    append.append::<i32>(&[3, 4]);
    engine
        .stage_dataset_append(&ObjectPathBuf::parse("appendable").unwrap(), append)
        .unwrap();

    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();

    let created_groups = ["nested", "nested/a", "nested/a/b"];
    let created_datasets = [
        "existing/cont",
        "nested/a/b/chunked",
        "nested/strings",
        "path_refs",
        "raw_refs",
    ];
    let snapshot_bytes = engine.image.disk_bytes().unwrap();
    let reopened = File::from_bytes(snapshot_bytes).unwrap();
    assert_eq!(
        PhysicalAddress::new(reopened.root().header_address().unwrap()),
        root_before
    );
    assert_eq!(
        PhysicalAddress::new(
            reopened
                .dataset("sibling")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        sibling_before
    );
    assert_eq!(
        PhysicalAddress::new(
            reopened
                .dataset("appendable")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        appendable_before
    );
    assert_eq!(
        PhysicalAddress::new(
            reopened
                .group("existing")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        existing_before
    );
    for group_path in created_groups {
        let addr = PhysicalAddress::new(
            reopened
                .group(group_path)
                .unwrap()
                .header_address()
                .unwrap(),
        );
        assert_first_block_sector_contained_and_continuation_capable(&engine, addr);
    }
    for dataset_path in created_datasets {
        let addr = PhysicalAddress::new(
            reopened
                .dataset(dataset_path)
                .unwrap()
                .header_address()
                .unwrap(),
        );
        assert_first_block_sector_contained_and_continuation_capable(&engine, addr);
    }
    drop(reopened);

    engine
        .set_group_attr(
            &ObjectPathBuf::parse("nested/a/b").unwrap(),
            "second_commit",
            AttrValue::I32(99),
        )
        .unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("sibling").unwrap().read::<i32>().unwrap(),
        [30, 40]
    );
    assert_eq!(
        file.dataset("appendable").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        file.dataset("existing/cont")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [3, 4, 5]
    );
    assert_eq!(
        file.dataset("nested/a/b/chunked")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        crate::reader::attrs_map(file.dataset("nested/a/b/chunked").unwrap().attrs().unwrap())["created_attr"],
        AttrValue::I32(7)
    );
    assert_eq!(
        file.dataset("nested/strings")
            .unwrap()
            .read_string()
            .unwrap(),
        ["alpha", "beta"]
    );
    assert_eq!(
        crate::reader::attrs_map(file.group("nested/a").unwrap().attrs().unwrap())["label"],
        AttrValue::I64(42)
    );
    assert_eq!(
        crate::reader::attrs_map(file.group("nested/a/b").unwrap().attrs().unwrap())["second_commit"],
        AttrValue::I32(99)
    );
    let resolved_path_refs = file.dataset("path_refs").unwrap().dereference().unwrap();
    assert_eq!(resolved_path_refs.len(), 2);
    assert!(
        matches!(&resolved_path_refs[0], Object::Dataset(ds) if ds.read::<i32>().unwrap() == [1, 2, 3, 4])
    );
    assert!(
        matches!(&resolved_path_refs[1], Object::Group(g) if g.datasets().unwrap() == ["cont"])
    );
    let resolved_raw_refs = file.dataset("raw_refs").unwrap().dereference().unwrap();
    assert!(matches!(&resolved_raw_refs[0], Object::Group(g) if g.datasets().unwrap() == ["cont"]));
    drop(file);
}

#[test]
fn creating_under_dense_parent_transitions_from_compact_reclaims_old_link_storage_and_skips_sibling_reads()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_parent.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    let parent = builder.create_group("parent");
    parent.with_link_phase_change(LinkPhaseChange::from_constants::<4, 2>());
    for index in 0..4 {
        parent
            .create_dataset(&format!("seed_{index}"))
            .with_data::<i32>(&[index]);
    }
    builder.write(&path).unwrap();

    let parent_addr = support::group_header_address(&path, "parent");
    let sibling_addrs: Vec<PhysicalAddress> = (0..4)
        .map(|index| support::dataset_header_address(&path, &format!("parent/seed_{index}")))
        .collect();

    let reads = Arc::new(Mutex::new(Vec::<FileRange>::new()));
    let file = File::from_test_edit_session(
        open_observed_engine(&path, Arc::clone(&reads)),
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::disabled()),
    )
    .unwrap();
    file.group("parent")
        .unwrap()
        .create_dataset("fifth", |ds| {
            ds.with_data::<i32>(&[55]);
        })
        .unwrap();
    reads.lock().unwrap().clear();
    file.commit().unwrap();
    let compact_to_dense_reads = core::mem::take(&mut *reads.lock().unwrap());
    for &sibling in &sibling_addrs {
        let sig = FileRange::new(sibling, 4).unwrap();
        assert!(
            compact_to_dense_reads
                .iter()
                .all(|read| !read.overlaps(sig)),
            "compact-to-dense commit read untouched sibling header {sig:?}"
        );
    }
    assert_eq!(
        PhysicalAddress::new(file.group("parent").unwrap().header_address().unwrap()),
        parent_addr
    );
    file.close().unwrap();

    let old_dense_spans = {
        let engine = open_rw_engine(&path);
        let chunks = support::read_object_chunks(&engine, parent_addr);
        let region = OhRegion::from_chunks(&chunks, engine.context.widths()).unwrap();
        let mut pos = 0;
        let mut link_info = None;
        while let Some(record) = region.next_record(pos).unwrap() {
            pos = record.range().end;
            if record.msg_type() == MessageType::LINK_INFO {
                link_info = Some(
                    LinkInfoMessage::decode_frame(record.body(), engine.context.widths().offsets)
                        .unwrap(),
                );
            }
        }
        let info = link_info.expect("parent must store dense link info");
        let heap = engine
            .context
            .address_map()
            .to_physical(info.fractal_heap_address().unwrap())
            .unwrap();
        let btree = engine
            .context
            .address_map()
            .to_physical(info.btree_name_index_address().unwrap())
            .unwrap();
        (heap, btree)
    };

    let reads = Arc::new(Mutex::new(Vec::<FileRange>::new()));
    let file = File::from_test_edit_session(
        open_observed_engine(&path, Arc::clone(&reads)),
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::disabled()),
    )
    .unwrap();
    file.group("parent")
        .unwrap()
        .create_dataset("sixth", |ds| {
            ds.with_data::<i32>(&[66]);
        })
        .unwrap();
    reads.lock().unwrap().clear();
    file.commit().unwrap();
    let dense_update_reads = core::mem::take(&mut *reads.lock().unwrap());
    for &sibling in &sibling_addrs {
        let sig = FileRange::new(sibling, 4).unwrap();
        assert!(
            dense_update_reads.iter().all(|read| !read.overlaps(sig)),
            "dense parent update read untouched sibling header {sig:?}"
        );
    }
    let free = file.reusable_free_sections().unwrap();
    for old_addr in [old_dense_spans.0, old_dense_spans.1] {
        assert!(
            free.sections()
                .iter()
                .any(|section| section.address() <= old_addr && old_addr < section.end_address()),
            "old dense link structure at {old_addr:?} was not reclaimed in {free:?}"
        );
    }
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        PhysicalAddress::new(reopened.group("parent").unwrap().header_address().unwrap()),
        parent_addr
    );
    for (index, &sibling) in sibling_addrs.iter().enumerate() {
        let ds = reopened.dataset(&format!("parent/seed_{index}")).unwrap();
        assert_eq!(PhysicalAddress::new(ds.header_address().unwrap()), sibling);
        assert_eq!(ds.read::<i32>().unwrap(), [index as i32]);
    }
    assert_eq!(
        reopened
            .dataset("parent/fifth")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [55]
    );
    assert_eq!(
        reopened
            .dataset("parent/sixth")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [66]
    );
    drop(reopened);
}

#[test]
fn phase_zero_rejects_libver_violation_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("libver_reject.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V18, LibVer::V18);
    builder.create_dataset("keep").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .set_libver_bounds(Some((LibVer::V18, LibVer::V18)))
        .unwrap();
    let mut chunked = DatasetBuilder::new("bad");
    chunked
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("bad").unwrap(), chunked)
        .unwrap();
    disk_log::start();
    let error = engine.commit().unwrap_err();
    let writes = disk_log::take();
    assert!(
        writes.is_empty(),
        "Phase 0 failure wrote to disk: {writes:?}"
    );
    assert!(
        matches!(
            error,
            Error::Format(FormatError::LibverTooOldForContent { .. })
        ),
        "{error:?}"
    );
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn phase_zero_rejects_raw_reference_to_replaced_dying_target_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dying_ref_reject.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.create_dataset("target").with_data::<i32>(&[1, 2]);
    builder.write(&path).unwrap();
    let target_addr = support::dataset_header_address(&path, "target");
    let before = fs::read(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("target").unwrap())
        .unwrap();
    let mut replacement = DatasetBuilder::new("target");
    replacement.with_data::<i32>(&[9, 9]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("target").unwrap(), replacement)
        .unwrap();
    let mut refs = DatasetBuilder::new("refs");
    refs.with_reference_data(&[target_addr.get()]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("refs").unwrap(), refs)
        .unwrap();
    disk_log::start();
    let error = engine.commit().unwrap_err();
    let writes = disk_log::take();
    assert!(
        writes.is_empty(),
        "Phase 0 failure wrote to disk: {writes:?}"
    );
    let Error::EditUnsupported(reason) = error else {
        panic!("expected EditUnsupported, got {error:?}");
    };
    assert_eq!(
        reason,
        "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim"
    );
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::replace_dataset_with_dataset(true)]
#[case::replace_dataset_with_group(false)]
fn same_commit_replacement_switches_atomically_under_power_loss_and_reclaims_old_leaf(
    #[case] replace_with_dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_leaf.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.create_dataset("keep").with_data::<i32>(&[11, 22]);
    builder
        .create_dataset("target")
        .with_data::<i32>(&vec![7; 512]);
    builder.write(&path).unwrap();

    let root_before = {
        let f = File::open(&path).unwrap();
        PhysicalAddress::new(f.root().header_address().unwrap())
    };
    let old_target_addr = support::dataset_header_address(&path, "target");
    let old_data_range = {
        let f = File::open(&path).unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(addr),
            size,
        } = f.dataset("target").unwrap().layout().unwrap()
        else {
            panic!("expected contiguous target");
        };
        FileRange::new(addr, size).unwrap()
    };

    let base_bytes = fs::read(&path).unwrap();
    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .delete(&ObjectPathBuf::parse("target").unwrap())
        .unwrap();
    if replace_with_dataset {
        let mut replacement = DatasetBuilder::new("target");
        replacement.with_data::<i32>(&[99, 100, 101]);
        engine
            .stage_created_dataset(&ObjectPathBuf::parse("target").unwrap(), replacement)
            .unwrap();
    } else {
        engine
            .create_group(&ObjectPathBuf::parse("target").unwrap())
            .unwrap();
        engine
            .set_group_attr(
                &ObjectPathBuf::parse("target").unwrap(),
                "kind",
                AttrValue::I32(123),
            )
            .unwrap();
    }
    engine.plan_fixed_header_edits().unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    assert!(extent_is_reusable(&engine, old_data_range));
    assert!(extent_is_reusable(
        &engine,
        FileRange::new(old_target_addr, 32).unwrap()
    ));
    engine.finalize_persist().unwrap();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_old = false;
    let mut saw_new = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        if PhysicalAddress::new(file.root().header_address().unwrap()) != root_before {
            return Err("root address moved during same-commit replacement".into());
        }
        if file.dataset("keep").unwrap().read::<i32>().unwrap() != [11, 22] {
            return Err("sibling dataset changed".into());
        }
        if replace_with_dataset {
            let values = file
                .dataset("target")
                .map_err(|error| format!("target absent in crash state: {error:?}"))?
                .read::<i32>()
                .map_err(|error| format!("target unreadable: {error:?}"))?;
            if values == vec![7; 512] {
                saw_old = true;
            } else if values == vec![99, 100, 101] {
                saw_new = true;
            } else {
                return Err(format!("unexpected target values: {values:?}"));
            }
        } else if let Ok(ds) = file.dataset("target") {
            let values = ds
                .read::<i32>()
                .map_err(|error| format!("old target unreadable: {error:?}"))?;
            if values != vec![7; 512] {
                return Err(format!("unexpected old target values: {values:?}"));
            }
            saw_old = true;
        } else {
            let group = file
                .group("target")
                .map_err(|error| format!("target absent in crash state: {error:?}"))?;
            let attrs = group
                .attrs()
                .and_then(crate::reader::collect_attrs)
                .map_err(|error| format!("new group attrs unreadable: {error:?}"))?;
            if attrs.get("kind") != Some(&AttrValue::I32(123)) {
                return Err(format!("unexpected new group attrs: {attrs:?}"));
            }
            saw_new = true;
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(
        saw_old && saw_new,
        "power-loss trace must visit old and new states"
    );
}

#[test]
fn same_commit_replacement_of_shared_target_decrements_count_after_switch_and_merges_with_edits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_shared.h5");
    support::build_fixture(&path, FixtureKind::PersistentFsmAggr, 32);

    let shared_addr = support::dataset_header_address(&path, "slot");
    let mut engine = open_rw_engine(&path);
    install_hard_link_in_root(&mut engine, "alias", shared_addr);
    assert_eq!(read_stored_count(&engine, shared_addr), 2);
    drop(engine);

    let base_bytes = fs::read(&path).unwrap();
    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .delete(&ObjectPathBuf::parse("alias").unwrap())
        .unwrap();
    let mut replacement = DatasetBuilder::new("alias");
    replacement.with_data::<i32>(&[500, 600]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("alias").unwrap(), replacement)
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("slot").unwrap(),
            "edited",
            AttrValue::I32(8),
        )
        .unwrap();

    engine.plan_fixed_header_edits().unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    assert_eq!(read_stored_count(&engine, shared_addr), 1);
    engine.finalize_persist().unwrap();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_before_switch = false;
    let mut saw_after_switch_count_two = false;
    let mut saw_final_count_one = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let slot = file
            .dataset("slot")
            .map_err(|error| format!("slot missing: {error:?}"))?;
        if PhysicalAddress::new(slot.header_address().unwrap()) != shared_addr {
            return Err("shared object relocated".into());
        }
        let alias = file
            .dataset("alias")
            .map_err(|error| format!("alias missing: {error:?}"))?;
        let alias_addr = PhysicalAddress::new(alias.header_address().unwrap());
        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            shared_addr,
            AddressMap::from_effective_base(BaseAddress::ZERO),
            crate::file_writer::WIDTHS,
        )
        .map_err(|error| format!("header read failed: {error:?}"))?;
        let stored_count = OhRegion::from_chunks(&chunks, crate::file_writer::WIDTHS)
            .map_err(|error| format!("region decode failed: {error:?}"))?
            .reference_count()
            .map_err(|error| format!("rc decode failed: {error:?}"))?;
        if alias_addr == shared_addr {
            if stored_count < 2 {
                return Err(format!("pre-switch state has rc={stored_count} < 2"));
            }
            saw_before_switch = true;
        } else {
            if alias.read::<i32>().unwrap() != [500, 600] {
                return Err("replacement alias data mismatch".into());
            }
            let slot_attrs = crate::reader::attrs_map(slot.attrs().unwrap());
            if !slot_attrs.is_empty() && slot_attrs.get("edited") != Some(&AttrValue::I32(8)) {
                return Err(format!("unexpected slot attrs: {slot_attrs:?}"));
            }
            if stored_count < 1 {
                return Err(format!("post-switch state has rc={stored_count} < 1"));
            }
            if stored_count == 2 {
                saw_after_switch_count_two = true;
            } else if stored_count == 1 {
                if slot_attrs.get("edited") != Some(&AttrValue::I32(8)) {
                    return Err("final state missing merged edit on surviving shared object".into());
                }
                saw_final_count_one = true;
            }
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_before_switch);
    assert!(saw_after_switch_count_two);
    assert!(saw_final_count_one);
}

#[test]
fn replacing_dying_non_empty_group_commits_on_fixed_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_non_empty_group.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let doomed = builder.create_group("doomed");
    doomed.create_dataset("inner").with_data::<i32>(&[1, 2]);
    builder.write(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert!(file.group("doomed").unwrap().datasets().unwrap().is_empty());
    drop(file);
}

#[test]
fn replacing_session_local_vl_dataset_reclaims_global_heap_collection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_vl.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.create_dataset("keep").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    let mut vl = DatasetBuilder::new("vl");
    vl.with_vlen_strings(&["session_local_value_one", "session_local_value_two"]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("vl").unwrap(), vl)
        .unwrap();
    engine.commit().unwrap();
    let vl_addr = PhysicalAddress::new(
        File::from_bytes(engine.image.disk_bytes().unwrap())
            .unwrap()
            .dataset("vl")
            .unwrap()
            .header_address()
            .unwrap(),
    );
    let vl_heaps = engine
        .vl_overwrite_heaps
        .get(&vl_addr)
        .cloned()
        .expect("newly created vl dataset must record session-local global heap ranges");
    assert!(!vl_heaps.is_empty());

    engine.delete(&ObjectPathBuf::parse("vl").unwrap()).unwrap();
    let mut replacement = DatasetBuilder::new("vl");
    replacement.with_data::<i32>(&[42]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("vl").unwrap(), replacement)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    for heap_range in vl_heaps {
        assert!(
            extent_is_reusable(&engine, heap_range),
            "session-local VL heap {heap_range:?} was not reclaimed"
        );
    }
    engine.finalize_persist().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("vl").unwrap().read::<i32>().unwrap(), [42]);
    drop(file);
}

#[test]
fn replacing_target_with_zero_stored_reference_count_rejects_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("zero_rc_replace.h5");
    support::build_fixture(&path, FixtureKind::PersistentFsmAggr, 32);

    let target_addr = support::dataset_header_address(&path, "slot");
    let mut engine = open_rw_engine(&path);
    let chunks = support::read_object_chunks(&engine, target_addr);
    let mut region = OhRegion::from_chunks(&chunks, engine.context.widths()).unwrap();
    let zero_rc = refcount_body(0);
    region
        .push_raw_record(
            MessageType::OBJECT_REFERENCE_COUNT,
            MessageFlags::NONE,
            0,
            &zero_rc,
        )
        .unwrap();
    let plan = V2HeaderUpdatePlan::plan(
        &chunks,
        &region,
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2HeaderUpdatePlan::Ready(prepared) = plan else {
        panic!("expected ready plan");
    };
    engine
        .execute_fixed_header_commit(|phase_one| {
            let mut switches = FixedHeaderSwitches::default();
            prepared
                .write_phase_one(phase_one)?
                .extend_switches(SwitchStage::ObjectAndLink, &mut switches);
            Ok(switches)
        })
        .unwrap();
    engine.finalize_persist().unwrap();
    drop(engine);

    let before = fs::read(&path).unwrap();
    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("slot").unwrap())
        .unwrap();
    let mut replacement = DatasetBuilder::new("slot");
    replacement.with_data::<i32>(&[5]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("slot").unwrap(), replacement)
        .unwrap();
    disk_log::start();
    let error = engine.commit().unwrap_err();
    let writes = disk_log::take();
    assert!(
        writes.is_empty(),
        "Phase 0 failure wrote to disk: {writes:?}"
    );
    let Error::EditUnsupported(reason) = error else {
        panic!("expected EditUnsupported, got {error:?}");
    };
    assert_eq!(reason, "object header has a zero stored reference count");
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn multi_stage_revision_reclaims_intermediate_continuation_chunk_past_pre_phase_one_eof_and_screens_superseded_spans()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("follow_up_20b.h5");
    support::build_fixture(&path, FixtureKind::PersistentFsmAggr, 32);

    let shared_addr = support::dataset_header_address(&path, "slot");
    let mut engine = open_rw_engine(&path);
    install_hard_link_in_root(&mut engine, "alias", shared_addr);
    let pre_phase_one_len = engine.image.len();

    engine
        .delete(&ObjectPathBuf::parse("alias").unwrap())
        .unwrap();
    let mut replacement = DatasetBuilder::new("alias");
    replacement.with_data::<i32>(&[1]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("alias").unwrap(), replacement)
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("slot").unwrap(),
            "large_attr",
            AttrValue::U8Array(vec![0xAB; 2_500]),
        )
        .unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let max_write_end = recording
        .events
        .iter()
        .filter_map(|event| match event {
            IoEvent::Write {
                offset, written, ..
            } => Some(*offset + *written as u64),
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } => None,
        })
        .max()
        .unwrap();
    assert!(max_write_end > pre_phase_one_len);

    let final_chunks = support::read_object_chunks(&engine, shared_addr);
    assert_eq!(final_chunks.len(), 2);
    let live_continuation = final_chunks[1].span;
    assert!(live_continuation.start().get() > pre_phase_one_len);
    let reclaimed_past_pre_phase_one: u64 = engine
        .space
        .reusable_sections()
        .map(|section| {
            let start = engine
                .context
                .address_map()
                .to_physical(section.start())
                .unwrap()
                .get();
            let end = start + section.len().get();
            let overlap_start = start.max(pre_phase_one_len);
            let overlap_end = end.min(live_continuation.start().get());
            overlap_end.saturating_sub(overlap_start)
        })
        .sum();
    assert!(
        reclaimed_past_pre_phase_one >= 2_500,
        "intermediate Stage 3b continuation chunk allocated past pre_phase_one_len ({pre_phase_one_len}) was \
         not reclaimed (reclaimed_past_pre_phase_one={reclaimed_past_pre_phase_one}, live_continuation={live_continuation:?})"
    );

    let superseded_chunks = support::read_object_chunks(&engine, shared_addr);
    let pre_existing_continuation = superseded_chunks[1].span;
    let mut second_attr_region =
        OhRegion::from_chunks(&superseded_chunks, engine.context.widths()).unwrap();
    support::set_compact_attribute(
        &mut second_attr_region,
        "grow_more",
        &AttrValue::U8Array(vec![0xCD; 700]),
    );
    let growing_plan = V2ObjectRevisionPlan::plan(
        superseded_chunks,
        engine.context.widths(),
        V2ObjectRevisionSpec::default().with_stage_3b(second_attr_region),
        ChunkZeroRetention::None,
        TimestampUpdate::Preserve,
    )
    .unwrap();
    let V2ObjectRevisionPlan::Ready(growing_prepared) = growing_plan else {
        panic!("expected ready growing revision plan");
    };
    let growing_screened: Vec<FileRange> = growing_prepared.superseded_header_spans().collect();
    assert!(
        growing_screened.contains(&pre_existing_continuation),
        "PreparedV2ObjectRevision::superseded_header_spans must expose pre-existing continuation {pre_existing_continuation:?}, got {growing_screened:?}"
    );
    engine.finalize_persist().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let attrs: BTreeMap<_, _> =
        crate::reader::attrs_map(file.dataset("slot").unwrap().attrs().unwrap());
    assert_eq!(attrs["large_attr"], AttrValue::U8Array(vec![0xAB; 2_500]));
    drop(file);
}

#[test]
fn tracked_groups_emit_mixed_links_in_staging_order_and_untracked_groups_keep_placement_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("link_order.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[5]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[7]);
    builder.create_group_with("tracked_existing", |group| {
        group.with_link_creation_order(CreationOrder::Tracked);
        group.create_dataset("initial").with_data::<i32>(&[0]);
    });
    builder.create_group("untracked_existing");
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let tracked_existing = file.group("tracked_existing").unwrap();
    tracked_existing
        .create_soft_link("z_soft", SoftLink::new("/seed").unwrap())
        .unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/tracked_existing/y_cross")
        .unwrap();
    tracked_existing
        .create_dataset("x_refs", |dataset| {
            dataset.with_path_references(&["tracked_existing/a_target"]);
        })
        .unwrap();
    tracked_existing.create_group("w_group").unwrap();
    file.copy("/seed", "/tracked_existing/v_same").unwrap();
    tracked_existing
        .create_external_link("u_ext", ExternalLink::new("other.h5", "/p").unwrap())
        .unwrap();
    tracked_existing
        .create_dataset("a_target", |dataset| {
            dataset.with_data::<i32>(&[42]);
        })
        .unwrap();

    file.root()
        .create_group_with("tracked_new", |group| {
            group.with_link_creation_order(CreationOrder::Tracked);
            group.create_soft_link("z_soft", SoftLink::new("/seed").unwrap());
            group.create_dataset("y_ds", |dataset| {
                dataset.with_data::<i32>(&[1]);
            });
            group.create_group("x_group");
            group.create_external_link("w_ext", ExternalLink::new("other.h5", "/q").unwrap());
        })
        .unwrap();
    file.copy("/seed", "/tracked_new/v_same").unwrap();

    let untracked = file.group("untracked_existing").unwrap();
    untracked
        .create_soft_link("z_soft", SoftLink::new("/seed").unwrap())
        .unwrap();
    untracked.create_group("y_group").unwrap();
    untracked
        .create_dataset("x_refs", |dataset| {
            dataset.with_path_references(&["untracked_existing/a_target"]);
        })
        .unwrap();
    untracked
        .create_dataset("a_target", |dataset| {
            dataset.with_data::<i32>(&[9]);
        })
        .unwrap();
    file.copy("/seed", "/untracked_existing/b_same").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/untracked_existing/c_cross")
        .unwrap();

    file.commit().unwrap();
    drop((tracked_existing, untracked));
    file.close().unwrap();
    foreign.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let tracked_existing = reopened.group("tracked_existing").unwrap();
    let tracked_native: Vec<(String, Option<u64>)> = tracked_existing
        .links()
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        tracked_native,
        vec![
            ("initial".into(), Some(0)),
            ("z_soft".into(), Some(1)),
            ("y_cross".into(), Some(2)),
            ("x_refs".into(), Some(3)),
            ("w_group".into(), Some(4)),
            ("v_same".into(), Some(5)),
            ("u_ext".into(), Some(6)),
            ("a_target".into(), Some(7)),
        ]
    );
    let tracked_by_order: Vec<(String, Option<u64>)> = tracked_existing
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(tracked_by_order, tracked_native);

    let tracked_new = reopened.group("tracked_new").unwrap();
    let new_native: Vec<(String, Option<u64>)> = tracked_new
        .links()
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        new_native,
        vec![
            ("z_soft".into(), Some(0)),
            ("y_ds".into(), Some(1)),
            ("x_group".into(), Some(2)),
            ("w_ext".into(), Some(3)),
            ("v_same".into(), Some(4)),
        ]
    );

    let untracked = reopened.group("untracked_existing").unwrap();
    let untracked_native: Vec<(String, Option<u64>)> = untracked
        .links()
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        untracked_native,
        vec![
            ("b_same".into(), None),
            ("c_cross".into(), None),
            ("a_target".into(), None),
            ("x_refs".into(), None),
            ("y_group".into(), None),
            ("z_soft".into(), None),
        ]
    );

    drop((tracked_existing, tracked_new, untracked));
    reopened.close().unwrap();
    dir.close().unwrap();
}

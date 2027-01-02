use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use hdf5_pure_core::__private::{FileRange, SuperblockExt as _};
use hdf5_pure_core::{
    AttrValue, CharacterSet, FileSpaceSettings, MaxExtent, MessageType, OffsetWidth,
    PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::disk_log::{self, DiskOp, IoEvent, Synchronization};
use test_util::global_heap;
use test_util::image::Image;
use test_util::link_info::{self, CreationIndex, Width as LinkInfoWidth};
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::sohm;
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;

use super::support::{self, FixtureKind};
use crate::edit::commit::fixed_edits::deletions;
use crate::edit::object_header::{self, OhRegion, reference_count};
use crate::edit::{
    self, REFERENCE_INTO_RECLAIMED_SPACE, SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT, WriteEngine,
};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::reader::test_util as reader_test_util;
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{
    ContiguousStorage, File, FileBuilder, FileLocking, Layout, LibVer, LinkPhaseChange,
    PersistedFreeSpacePolicy, SyncPolicy,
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

fn extent_is_reusable(engine: &WriteEngine, range: FileRange) -> bool {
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

fn extent_overlaps_reusable(engine: &WriteEngine, range: FileRange) -> bool {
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

fn hard_link_message(name: &str, target: u64) -> Message {
    let body = write::Link::hard(
        OffsetWidth::Eight,
        name,
        RelativeAddress::new(target),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    Message::new(RecordType::LINK, &body)
}

fn group_info_message() -> Message {
    Message::new(RecordType::GROUP_INFO, &[0, 0])
}

fn compact_link_info_message() -> Message {
    let body = link_info::Body::new(
        LinkInfoWidth::Eight,
        None,
        None,
        None,
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    Message::new(RecordType::LINK_INFO, &body)
}

fn append_padded_v2_header(image: &mut Image, builder: v2_header::Header) -> u64 {
    let bytes = builder
        .message(Message::new(RecordType::NIL, &[0u8; 24]))
        .build();
    let cur = image.as_bytes().len();
    let rem = cur % 512;
    if rem + bytes.len() > 512 {
        image.append(&vec![0u8; 512 - rem]);
    }
    image.append(&bytes) as u64
}

fn contiguous_i32_messages(image: &mut Image, values: &[i32]) -> (FileRange, Vec<Message>) {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = image.append(&raw) as u64;
    let range = FileRange::new(PhysicalAddress::new(data_addr), raw.len() as u64).unwrap();
    let dt = [
        0x10, 0x08, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00,
    ];
    let mut ds = vec![2, 1, 0, 1];
    ds.extend_from_slice(&(values.len() as u64).to_le_bytes());
    let mut layout = vec![3, 1];
    layout.extend_from_slice(&data_addr.to_le_bytes());
    layout.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    (
        range,
        vec![
            Message::new(RecordType::DATATYPE, &dt),
            Message::new(RecordType::DATASPACE, &ds),
            Message::new(RecordType::DATA_LAYOUT, &layout),
        ],
    )
}

fn write_v2_image_with_root(path: &Path, mut image: Image, root_addr: u64) {
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(path, image.build()).unwrap();
}

fn write_empty_superblock_slot() -> Image {
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    Image::starting_with(&vec![0u8; sb_len])
}

fn count_stored_links_and_refcount(
    bytes: &[u8],
    target_addr: PhysicalAddress,
    parent_addr: PhysicalAddress,
) -> Result<(u32, usize), String> {
    let file = File::from_bytes(bytes.to_vec()).map_err(|error| format!("{error:?}"))?;
    let widths = file.widths();
    let base = AddressMap::from_effective_base(file.superblock().base_address());
    let source = crate::source::BytesSource::new(bytes);
    let target_chunks = object_header::read_oh_chunks(&source, target_addr, base, widths)
        .map_err(|error| format!("target chunks: {error:?}"))?;
    let stored = reference_count::reference_count_in_chunks(&target_chunks)
        .map_err(|error| format!("target refcount: {error:?}"))?;

    let parent_chunks = object_header::read_oh_chunks(&source, parent_addr, base, widths)
        .map_err(|error| format!("parent chunks: {error:?}"))?;
    let parent_region =
        OhRegion::from_chunks(&parent_chunks, widths).map_err(|error| format!("{error:?}"))?;
    let mut incoming = 0usize;
    let mut pos = 0;
    while let Some(record) = parent_region
        .next_record(pos)
        .map_err(|error| format!("{error:?}"))?
    {
        if record.msg_type() == MessageType::LINK
            && let Some((_, link_target)) =
                hdf5_pure_format::__private::LinkMessage::discover_hard_link(
                    record.body(),
                    widths.offsets,
                )
                .map_err(|error| format!("{error:?}"))?
            && base
                .to_physical(link_target)
                .map_err(|error| format!("{error:?}"))?
                == target_addr
        {
            incoming += 1;
        }
        pos = record.range().end;
    }
    Ok((stored, incoming))
}

fn write_overlapping(op: &DiskOp, range: FileRange) -> bool {
    match op {
        DiskOp::Write { offset, bytes } => {
            let end = offset.saturating_add(bytes.len() as u64);
            *offset < range.end().get() && range.start().get() < end
        }
        DiskOp::SetLen(_) => false,
    }
}

fn event_write_overlapping(event: &IoEvent, range: FileRange) -> bool {
    match event {
        IoEvent::Write {
            offset, written, ..
        } => {
            let end = offset.saturating_add(*written as u64);
            *offset < range.end().get() && range.start().get() < end
        }
        IoEvent::Resize { .. } | IoEvent::Synchronize { .. } => false,
    }
}

#[rstest]
#[case::non_persistent_fsm(FixtureKind::NonPersistentFsmAggr)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn deleting_nested_subtree_with_dense_and_chunked_storage_reclaims_contiguous_storage_and_keeps_survivors(
    #[case] kind: FixtureKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested_subtree.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("keep_a")
        .with_data::<i32>(&[1, 2, 3]);

    let top = builder.create_group("subtree");
    top.with_link_phase_change(LinkPhaseChange::from_constants::<2, 1>());
    for i in 0..10 {
        top.set_attr(&format!("top_attr_{i:02}"), AttrValue::I64(i));
    }
    top.create_dataset("contig").with_data::<i32>(&vec![7; 512]);
    top.create_dataset("chunked")
        .with_data::<i32>(&vec![9; 256])
        .with_shape(&[256])
        .with_chunks(&[64])
        .with_maxshape(&[MaxExtent::unlimited()]);
    let child = top.create_group("nested");
    for i in 0..5 {
        child
            .create_dataset(&format!("leaf_{i}"))
            .with_data::<i32>(&[i, i + 1]);
    }
    builder
        .create_dataset("ceiling")
        .with_data::<i32>(&vec![5; 256]);
    builder.write(&path).unwrap();

    let (keep_addr, ceiling_addr, contig_range) = {
        let f = File::open(&path).unwrap();
        let keep_addr = f.dataset("keep_a").unwrap().header_address().unwrap();
        let ceiling_addr = f.dataset("ceiling").unwrap().header_address().unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(addr),
            size,
        } = f.dataset("subtree/contig").unwrap().layout().unwrap()
        else {
            panic!("expected contiguous layout for subtree/contig");
        };
        (
            keep_addr,
            ceiling_addr,
            FileRange::new(PhysicalAddress::new(addr.get()), size).unwrap(),
        )
    };

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("subtree").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    assert!(extent_is_reusable(&engine, contig_range));
    engine.finalize_persist().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.group("subtree").unwrap_err(), "subtree");
    assert_eq!(
        f.dataset("keep_a").unwrap().header_address().unwrap(),
        keep_addr
    );
    assert_eq!(
        f.dataset("ceiling").unwrap().header_address().unwrap(),
        ceiling_addr
    );
    assert_eq!(
        f.dataset("keep_a").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        f.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        vec![5; 256]
    );
    drop(f);
}

#[test]
fn deleting_internal_diamond_dag_reclaims_shared_target_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("internal_diamond.h5");
    let mut image = write_empty_superblock_slot();

    let (shared_raw, mut shared_msgs) = contiguous_i32_messages(&mut image, &vec![42; 512]);
    shared_msgs.push(Message::reference_count(2));
    let shared_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(shared_msgs));

    let left_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("shared", shared_addr),
        ]),
    );
    let right_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("shared", shared_addr),
        ]),
    );
    let top_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("left", left_addr),
            hard_link_message("right", right_addr),
        ]),
    );
    let (_, ceiling_msgs) = contiguous_i32_messages(&mut image, &vec![99; 256]);
    let ceiling_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(ceiling_msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("top", top_addr),
            hard_link_message("ceiling", ceiling_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("top").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    assert!(extent_is_reusable(&engine, shared_raw));
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.group("top").unwrap_err(), "top");
    assert_eq!(
        f.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        vec![99; 256]
    );
    drop(f);
}

#[test]
fn deleting_partially_external_diamond_dag_decrements_shared_target_by_two_and_keeps_storage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("external_diamond.h5");
    let mut image = write_empty_superblock_slot();

    let (shared_raw, mut shared_msgs) = contiguous_i32_messages(&mut image, &vec![55; 256]);
    shared_msgs.push(Message::reference_count(3));
    let shared_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(shared_msgs));

    let left_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("shared", shared_addr),
        ]),
    );
    let right_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("shared", shared_addr),
        ]),
    );
    let top_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("left", left_addr),
            hard_link_message("right", right_addr),
        ]),
    );
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("top", top_addr),
            hard_link_message("keep_alias", shared_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("top").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    assert!(!extent_overlaps_reusable(&engine, shared_raw));
    let shared_chunks = support::read_object_chunks(&engine, PhysicalAddress::new(shared_addr));
    assert_eq!(
        reference_count::reference_count_in_chunks(&shared_chunks).unwrap(),
        1
    );
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.group("top").unwrap_err(), "top");
    assert_eq!(
        f.dataset("keep_alias").unwrap().header_address().unwrap(),
        shared_addr
    );
    assert_eq!(
        f.dataset("keep_alias").unwrap().read::<i32>().unwrap(),
        vec![55; 256]
    );
    drop(f);
}

#[rstest]
#[case::self_loop(true)]
#[case::two_node_cycle(false)]
fn deleting_parent_link_to_hard_link_cycle_terminates_and_keeps_cycle_live(
    #[case] self_loop: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cycle_delete.h5");
    let mut image = write_empty_superblock_slot();

    let (cycle_entry_addr, cycle_entry_span) = if self_loop {
        let placeholder = v2_header::Header::new()
            .messages([
                compact_link_info_message(),
                group_info_message(),
                Message::reference_count(2),
                hard_link_message("self_link", 0),
                Message::new(RecordType::NIL, &[0u8; 24]),
            ])
            .build();
        let cur = image.as_bytes().len();
        let rem = cur % 512;
        if rem + placeholder.len() > 512 {
            image.append(&vec![0u8; 512 - rem]);
        }
        let addr = image.as_bytes().len() as u64;
        let real = v2_header::Header::new()
            .messages([
                compact_link_info_message(),
                group_info_message(),
                Message::reference_count(2),
                hard_link_message("self_link", addr),
                Message::new(RecordType::NIL, &[0u8; 24]),
            ])
            .build();
        assert_eq!(real.len(), placeholder.len());
        image.append(&real);
        (
            addr,
            FileRange::new(PhysicalAddress::new(addr), real.len() as u64).unwrap(),
        )
    } else {
        let placeholder_a = v2_header::Header::new()
            .messages([
                compact_link_info_message(),
                group_info_message(),
                Message::reference_count(2),
                hard_link_message("to_b", 0),
                Message::new(RecordType::NIL, &[0u8; 24]),
            ])
            .build();
        let cur = image.as_bytes().len();
        let rem = cur % 512;
        if rem + placeholder_a.len() > 512 {
            image.append(&vec![0u8; 512 - rem]);
        }
        let addr_a = image.append(&placeholder_a) as u64;
        let addr_b = append_padded_v2_header(
            &mut image,
            v2_header::Header::new().messages([
                compact_link_info_message(),
                group_info_message(),
                hard_link_message("to_a", addr_a),
            ]),
        );
        let real_a = v2_header::Header::new()
            .messages([
                compact_link_info_message(),
                group_info_message(),
                Message::reference_count(2),
                hard_link_message("to_b", addr_b),
                Message::new(RecordType::NIL, &[0u8; 24]),
            ])
            .build();
        assert_eq!(real_a.len(), placeholder_a.len());
        image.place(addr_a as usize, &real_a);
        (
            addr_a,
            FileRange::new(PhysicalAddress::new(addr_a), real_a.len() as u64).unwrap(),
        )
    };

    let (_, keep_msgs) = contiguous_i32_messages(&mut image, &[1, 2, 3]);
    let keep_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(keep_msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("cycle", cycle_entry_addr),
            hard_link_message("keep", keep_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("cycle").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    assert!(!extent_overlaps_reusable(&engine, cycle_entry_span));
    let chunks = support::read_object_chunks(&engine, PhysicalAddress::new(cycle_entry_addr));
    assert_eq!(
        reference_count::reference_count_in_chunks(&chunks).unwrap(),
        1
    );
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.group("cycle").unwrap_err(), "cycle");
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
    drop(f);
}

#[test]
fn same_commit_replacement_of_non_empty_group_publishes_atomically_and_reclaims_old_subtree() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_non_empty_atomic.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(false));
    let old_group = builder.create_group("box");
    old_group
        .create_dataset("old_leaf")
        .with_data::<i32>(&vec![11; 512]);
    builder
        .create_dataset("ceiling")
        .with_data::<i32>(&vec![7; 128]);
    builder.write(&path).unwrap();

    let old_leaf_range = {
        let f = File::open(&path).unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(addr),
            size,
        } = f.dataset("box/old_leaf").unwrap().layout().unwrap()
        else {
            panic!("expected contiguous layout");
        };
        FileRange::new(PhysicalAddress::new(addr.get()), size).unwrap()
    };
    let base = fs::read(&path).unwrap();

    disk_log::start();
    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .delete(&ObjectPathBuf::parse("box").unwrap())
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("box").unwrap())
        .unwrap();
    let mut fresh = DatasetBuilder::new("new_leaf");
    fresh.with_data::<i32>(&[99, 100, 101]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("box/new_leaf").unwrap(), fresh)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    assert!(extent_is_reusable(&engine, old_leaf_range));
    drop(engine);

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let grp = f
            .group("box")
            .map_err(|error| format!("box missing: {error:?}"))?;
        let mut datasets = grp.datasets().map_err(|error| format!("{error:?}"))?;
        datasets.sort();
        if datasets == ["old_leaf"] {
            let values = grp
                .dataset("old_leaf")
                .and_then(|d| d.read::<i32>())
                .map_err(|error| format!("{error:?}"))?;
            if values != vec![11; 512] {
                return Err("old_leaf corrupted before switch".into());
            }
        } else if datasets == ["new_leaf"] {
            let values = grp
                .dataset("new_leaf")
                .and_then(|d| d.read::<i32>())
                .map_err(|error| format!("{error:?}"))?;
            if values != [99, 100, 101] {
                return Err("new_leaf corrupted after switch".into());
            }
        } else {
            return Err(format!(
                "unexpected box datasets in crash state: {datasets:?}"
            ));
        }
        Ok(())
    });
    report.assert_clean("replace-non-empty-group-atomic");
}

#[test]
fn deletion_merges_stage_3d_decrement_with_edits_to_surviving_shared_dataset_and_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("merge_3d_with_edits.h5");
    let mut image = write_empty_superblock_slot();

    let (_, mut ds_msgs) = contiguous_i32_messages(&mut image, &[1, 2, 3, 4]);
    ds_msgs.push(Message::reference_count(2));
    let ds_addr = append_padded_v2_header(&mut image, v2_header::Header::new().messages(ds_msgs));

    let grp_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            Message::reference_count(2),
        ]),
    );
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("d1", ds_addr),
            hard_link_message("d2", ds_addr),
            hard_link_message("g1", grp_addr),
            hard_link_message("g2", grp_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let mut engine = open_rw_engine(&path);
    engine.delete(&ObjectPathBuf::parse("d1").unwrap()).unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("d2").unwrap(),
            "tag",
            AttrValue::I64(7),
        )
        .unwrap();
    engine.delete(&ObjectPathBuf::parse("g1").unwrap()).unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("g2").unwrap(),
            "gtag",
            AttrValue::I64(11),
        )
        .unwrap();
    let mut added_child = DatasetBuilder::new("child");
    added_child.with_data::<i32>(&[8, 9]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("g2/child").unwrap(), added_child)
        .unwrap();
    let mut root_added = DatasetBuilder::new("fresh");
    root_added.with_data::<i32>(&[10]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("fresh").unwrap(), root_added)
        .unwrap();

    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    assert_eq!(
        reference_count::reference_count_in_chunks(&support::read_object_chunks(
            &engine,
            PhysicalAddress::new(ds_addr),
        ))
        .unwrap(),
        1
    );
    assert_eq!(
        reference_count::reference_count_in_chunks(&support::read_object_chunks(
            &engine,
            PhysicalAddress::new(grp_addr),
        ))
        .unwrap(),
        1
    );
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.dataset("d1").unwrap_err(), "d1");
    reader_test_util::assert_path_not_found(&f.group("g1").unwrap_err(), "g1");
    assert_eq!(f.dataset("d2").unwrap().header_address().unwrap(), ds_addr);
    assert_eq!(
        crate::reader::attrs_map(f.dataset("d2").unwrap().attrs().unwrap())["tag"],
        AttrValue::I64(7)
    );
    assert_eq!(f.group("g2").unwrap().header_address().unwrap(), grp_addr);
    assert_eq!(
        crate::reader::attrs_map(f.group("g2").unwrap().attrs().unwrap())["gtag"],
        AttrValue::I64(11)
    );
    assert_eq!(
        f.dataset("g2/child").unwrap().read::<i32>().unwrap(),
        [8, 9]
    );
    assert_eq!(f.dataset("fresh").unwrap().read::<i32>().unwrap(), [10]);
    drop(f);
}

#[test]
fn deletion_worklist_adds_stage_3a_increments_before_decrementing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("worklist_stage_3a.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("target")
        .with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();

    let target_addr = support::dataset_header_address(&path, "target");
    let engine = open_rw_engine(&path);
    let root_addr = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();

    let mut stage_3a = BTreeMap::new();
    stage_3a.insert(target_addr, 1);
    let planned = deletions::plan_deleted_subtrees(
        &engine,
        root_addr,
        &[target_addr],
        &stage_3a,
        |_| false,
        |_| None,
    )
    .unwrap();
    assert!(planned.dying_objects.is_empty());
    assert!(planned.dying_spans.is_empty());
    assert_eq!(planned.surviving_decrements.len(), 1);
    assert_eq!(planned.surviving_decrements[0].0, target_addr);
    assert_eq!(planned.surviving_decrements[0].1, 1);
    drop(engine);
}

#[test]
fn stage_3c_unlink_precedes_stage_3d_decrement_across_barrier_under_power_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stage_3c_3d_power_loss.h5");
    let mut image = write_empty_superblock_slot();

    let (_, mut target_msgs) = contiguous_i32_messages(&mut image, &[10, 20, 30, 40]);
    target_msgs.push(Message::reference_count(2));
    let target_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(target_msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("a", target_addr),
            hard_link_message("b", target_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let base = fs::read(&path).unwrap();
    let target_phys = PhysicalAddress::new(target_addr);
    let root_phys = PhysicalAddress::new(root_addr);

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    let root_span = support::read_object_chunks(&engine, root_phys)[0].span;
    let target_span = support::read_object_chunks(&engine, target_phys)[0].span;

    disk_log::start();
    engine.delete(&ObjectPathBuf::parse("a").unwrap()).unwrap();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let unlink_pos = recording
        .events
        .iter()
        .position(|event| event_write_overlapping(event, root_span))
        .expect("Stage 3c root unlink write must occur");
    let dec_pos = recording
        .events
        .iter()
        .position(|event| event_write_overlapping(event, target_span))
        .expect("Stage 3d target decrement write must occur");
    assert!(
        unlink_pos < dec_pos,
        "Stage 3c unlink ({unlink_pos}) must precede Stage 3d decrement ({dec_pos})"
    );
    assert!(
        recording.events[unlink_pos + 1..dec_pos]
            .iter()
            .any(|event| matches!(
                event,
                IoEvent::Synchronize {
                    kind: Synchronization::All,
                    ..
                }
            )),
        "a Sync(All) barrier must separate Stage 3c unlink and Stage 3d decrement"
    );

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let (stored, incoming) =
            count_stored_links_and_refcount(state.bytes(), target_phys, root_phys)?;
        if u64::from(stored) < incoming as u64 {
            return Err(format!(
                "crash state observed undercount: stored={stored} < incoming={incoming}"
            ));
        }
        Ok(())
    });
    report.assert_clean("stage-3c-before-3d-no-undercount");
}

#[rstest]
#[case::dataset(false)]
#[case::group(true)]
fn timestamped_decrement_only_target_emits_only_stage_3d_without_stage_3b(#[case] is_group: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("timestamped_decrement_only.h5");
    let mut image = write_empty_superblock_slot();

    let ts = v2_header::Timestamps {
        access: 100,
        modification: 100,
        change: 100,
        birth: 100,
    };
    let target_header = if is_group {
        v2_header::Header::new().timestamps(ts).messages([
            compact_link_info_message(),
            group_info_message(),
            Message::reference_count(2),
        ])
    } else {
        let (_, mut msgs) = contiguous_i32_messages(&mut image, &[1, 2, 3, 4]);
        msgs.push(Message::reference_count(2));
        v2_header::Header::new().timestamps(ts).messages(msgs)
    };
    let target_addr = append_padded_v2_header(&mut image, target_header);
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("a", target_addr),
            hard_link_message("b", target_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let target_phys = PhysicalAddress::new(target_addr);
    let root_phys = PhysicalAddress::new(root_addr);
    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    let root_span = support::read_object_chunks(&engine, root_phys)[0].span;
    let target_span = support::read_object_chunks(&engine, target_phys)[0].span;

    disk_log::start();
    engine.delete(&ObjectPathBuf::parse("a").unwrap()).unwrap();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let unlink_pos = recording
        .operations
        .iter()
        .position(|op| write_overlapping(op, root_span))
        .expect("root unlink write must occur");
    let target_writes: Vec<usize> = recording
        .operations
        .iter()
        .enumerate()
        .filter_map(|(idx, op)| write_overlapping(op, target_span).then_some(idx))
        .collect();
    assert_eq!(
        target_writes.len(),
        1,
        "timestamped decrement-only target must emit only one Stage 3d write and no Stage 3b write, got {target_writes:?}"
    );
    assert!(
        target_writes[0] > unlink_pos,
        "target write at {} must occur after Stage 3c unlink at {unlink_pos}",
        target_writes[0]
    );
}

#[test]
fn dying_dataset_storage_is_not_overwritten_during_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dying_storage_barrier.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(false));
    builder
        .create_dataset("doomed")
        .with_data::<u8>(&vec![0x5A; 4096]);
    builder
        .create_dataset("ceiling")
        .with_data::<u8>(&vec![0x3C; 512]);
    builder.write(&path).unwrap();

    let doomed_range = {
        let f = File::open(&path).unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(addr),
            size,
        } = f.dataset("doomed").unwrap().layout().unwrap()
        else {
            panic!("expected contiguous layout");
        };
        FileRange::new(PhysicalAddress::new(addr.get()), size).unwrap()
    };

    disk_log::start();
    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .delete(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    assert!(extent_is_reusable(&engine, doomed_range));
    drop(engine);

    assert!(
        recording
            .operations
            .iter()
            .all(|op| !write_overlapping(op, doomed_range)),
        "dying dataset storage must not be overwritten during its deletion commit"
    );
}

#[test]
fn phase_0_rejects_zero_count_underflow_and_repeated_count_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();

    let zero_path = dir.path().join("zero_count.h5");
    let mut image = write_empty_superblock_slot();
    let (_, mut msgs) = contiguous_i32_messages(&mut image, &[1, 2]);
    msgs.push(Message::reference_count(0));
    let target_addr = append_padded_v2_header(&mut image, v2_header::Header::new().messages(msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("bad", target_addr),
        ]),
    );
    write_v2_image_with_root(&zero_path, image, root_addr);
    let before = fs::read(&zero_path).unwrap();
    disk_log::start();
    let mut engine = open_rw_engine(&zero_path);
    engine
        .delete(&ObjectPathBuf::parse("bad").unwrap())
        .unwrap();
    let err = engine.commit().unwrap_err();
    let ops = disk_log::finish().operations;
    drop(engine);
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for stored == 0, got {err:?}");
    };
    assert_eq!(reason, "object header has a zero stored reference count");
    assert!(
        ops.iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
    assert_eq!(fs::read(&zero_path).unwrap(), before);

    let underflow_path = dir.path().join("underflow_count.h5");
    let mut image = write_empty_superblock_slot();
    let (_, msgs) = contiguous_i32_messages(&mut image, &[3, 4]);
    let target_addr = append_padded_v2_header(&mut image, v2_header::Header::new().messages(msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("a", target_addr),
            hard_link_message("b", target_addr),
        ]),
    );
    write_v2_image_with_root(&underflow_path, image, root_addr);
    let before = fs::read(&underflow_path).unwrap();
    disk_log::start();
    let mut engine = open_rw_engine(&underflow_path);
    engine.delete(&ObjectPathBuf::parse("a").unwrap()).unwrap();
    engine.delete(&ObjectPathBuf::parse("b").unwrap()).unwrap();
    let err = engine.commit().unwrap_err();
    let ops = disk_log::finish().operations;
    drop(engine);
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for underflow, got {err:?}");
    };
    assert_eq!(reason, "the planned reference count drops below one");
    assert!(
        ops.iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
    assert_eq!(fs::read(&underflow_path).unwrap(), before);

    let repeated_path = dir.path().join("repeated_count.h5");
    let mut image = write_empty_superblock_slot();
    let (_, mut msgs) = contiguous_i32_messages(&mut image, &[5, 6]);
    msgs.push(Message::reference_count(2));
    msgs.push(Message::reference_count(2));
    let target_addr = append_padded_v2_header(&mut image, v2_header::Header::new().messages(msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("dup", target_addr),
        ]),
    );
    write_v2_image_with_root(&repeated_path, image, root_addr);
    let before = fs::read(&repeated_path).unwrap();
    disk_log::start();
    let mut engine = open_rw_engine(&repeated_path);
    engine
        .delete(&ObjectPathBuf::parse("dup").unwrap())
        .unwrap();
    let err = engine.commit().unwrap_err();
    let ops = disk_log::finish().operations;
    drop(engine);
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for repeated count, got {err:?}");
    };
    assert_eq!(
        reason,
        "object header has repeated reference-count messages"
    );
    assert!(
        ops.iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
    assert_eq!(fs::read(&repeated_path).unwrap(), before);
}

#[test]
fn phase_0_rejects_staged_reference_to_deleted_object_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("referenced_delete.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.create_dataset("target").with_data::<i32>(&[1, 2]);
    builder.write(&path).unwrap();
    let target_addr = support::dataset_header_address(&path, "target").get();
    let before = fs::read(&path).unwrap();

    disk_log::start();
    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("target").unwrap())
        .unwrap();
    let mut refs = DatasetBuilder::new("refs");
    refs.with_reference_data(&[target_addr]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("refs").unwrap(), refs)
        .unwrap();
    let err = engine.commit().unwrap_err();
    let ops = disk_log::finish().operations;
    drop(engine);

    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for reference to deleted target, got {err:?}");
    };
    assert_eq!(reason, REFERENCE_INTO_RECLAIMED_SPACE);
    assert!(
        ops.iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn phase_0_rejects_deleting_object_in_sohm_index_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sohm_delete.h5");
    let widths = Widths::EIGHT;
    let mut image = write_empty_superblock_slot();

    let (_, target_msgs) = contiguous_i32_messages(&mut image, &[1, 2, 3]);
    let target_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(target_msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("shared_target", target_addr),
        ]),
    );
    let list_bytes = sohm::list(&[sohm::object_header_record(
        0x1234_5678,
        MessageType::DATATYPE.to_u16() as u8,
        0,
        target_addr,
        widths,
    )]);
    let list_addr = image.append(&list_bytes) as u64;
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
    let table_addr = image.append(&table_bytes) as u64;
    let ext_bytes = v2_header::Header::new()
        .message(Message::new(
            RecordType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_addr, 1, widths),
        ))
        .build();
    let ext_addr = image.append(&ext_bytes) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .extension_address(ext_addr)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();
    let before = fs::read(&path).unwrap();

    disk_log::start();
    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("shared_target").unwrap())
        .unwrap();
    let err = engine.commit().unwrap_err();
    let ops = disk_log::finish().operations;
    drop(engine);

    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported for SOHM-indexed target, got {err:?}");
    };
    assert_eq!(reason, SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT);
    assert!(
        ops.iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn deleting_v2_group_containing_v1_child_runs_on_fixed_header_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2_parent_v1_child.h5");
    let mut image = write_empty_superblock_slot();

    let (_, child_msgs) = contiguous_i32_messages(&mut image, &[7, 8]);
    let padded_child_msgs: Vec<Message> = child_msgs
        .into_iter()
        .map(|mut msg| {
            let aligned = msg.data.len().next_multiple_of(8);
            msg.data.resize(aligned, 0);
            msg
        })
        .collect();
    let v1_child_bytes = v1_header::Header::new()
        .reference_count(1)
        .messages(padded_child_msgs)
        .build();
    let v1_child_addr = image.append(&v1_child_bytes) as u64;
    let parent_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("v1_leaf", v1_child_addr),
        ]),
    );
    let (_, keep_msgs) = contiguous_i32_messages(&mut image, &[1, 2]);
    let keep_addr =
        append_padded_v2_header(&mut image, v2_header::Header::new().messages(keep_msgs));
    let root_addr = append_padded_v2_header(
        &mut image,
        v2_header::Header::new().messages([
            compact_link_info_message(),
            group_info_message(),
            hard_link_message("doomed", parent_addr),
            hard_link_message("keep", keep_addr),
        ]),
    );
    write_v2_image_with_root(&path, image, root_addr);

    let mut engine = open_rw_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    reader_test_util::assert_path_not_found(&f.group("doomed").unwrap_err(), "doomed");
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2]);
    drop(f);
}

#[test]
fn session_local_vlen_heaps_are_reclaimed_while_pre_session_heaps_stay_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_reclaim_policy.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("pre_session")
        .with_vlen_strings(&["earlier_session_alpha", "earlier_session_beta"]);
    builder.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();

    let pre_collections = global_heap::collection_ranges(&fs::read(&path).unwrap(), Widths::EIGHT);
    assert_eq!(pre_collections.len(), 1);
    let pre_range = FileRange::new(
        PhysicalAddress::new(pre_collections[0].start),
        pre_collections[0].end - pre_collections[0].start,
    )
    .unwrap();

    let reads: Arc<Mutex<Vec<FileRange>>> = Arc::new(Mutex::new(Vec::new()));
    let mut engine = edit::open_observed_engine(&path, Arc::clone(&reads));

    engine
        .create_group(&ObjectPathBuf::parse("g").unwrap())
        .unwrap();
    let mut session_vl = DatasetBuilder::new("vl");
    session_vl.with_vlen_strings(&["session_local_one", "session_local_two"]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("g/vl").unwrap(), session_vl)
        .unwrap();
    let mut ceiling = DatasetBuilder::new("ceiling");
    ceiling.with_data::<i32>(&vec![4; 256]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("ceiling").unwrap(), ceiling)
        .unwrap();
    engine.commit().unwrap();

    let vl_addr = PhysicalAddress::new(
        File::from_bytes(engine.image.disk_bytes().unwrap())
            .unwrap()
            .dataset("g/vl")
            .unwrap()
            .header_address()
            .unwrap(),
    );
    let session_heaps = engine
        .vl_overwrite_heaps
        .get(&vl_addr)
        .cloned()
        .expect("session-local vlen dataset must record global-heap ranges");
    assert!(!session_heaps.is_empty());

    reads.lock().unwrap().clear();
    engine
        .delete(&ObjectPathBuf::parse("pre_session").unwrap())
        .unwrap();
    engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    engine.commit().unwrap();
    let commit_reads = core::mem::take(&mut *reads.lock().unwrap());

    assert!(
        !extent_overlaps_reusable(&engine, pre_range),
        "pre-session global-heap collection must stay untouched"
    );
    assert!(
        commit_reads.iter().all(|read| !read.overlaps(pre_range)),
        "fixed-header deletion must not read or scan pre-session global-heap collections"
    );
    for heap_range in session_heaps {
        assert!(
            extent_is_reusable(&engine, heap_range),
            "session-local global-heap collection {heap_range:?} must be reclaimed in Phase 5"
        );
    }
    assert!(!engine.vl_overwrite_heaps.contains_key(&vl_addr));
    engine.finalize_persist().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
    assert_eq!(
        f.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        vec![4; 256]
    );
    drop(f);
}

#[test]
fn deleting_subtree_never_reads_or_moves_untouched_siblings_or_ancestors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaling_siblings.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    for i in 0..20 {
        builder
            .create_dataset(&format!("sib_{i:02}"))
            .with_data::<i32>(&[i, i + 1, i + 2, i + 3]);
    }
    let doomed = builder.create_group("doomed");
    doomed.create_dataset("leaf").with_data::<i32>(&[9, 8, 7]);
    builder.write(&path).unwrap();

    let (root_addr, sibling_addrs) = {
        let f = File::open(&path).unwrap();
        let root_addr = f.superblock().root_group_address().get();
        let addrs: Vec<_> = (0..20)
            .map(|i| {
                let name = format!("sib_{i:02}");
                let addr =
                    PhysicalAddress::new(f.dataset(&name).unwrap().header_address().unwrap());
                (name, addr)
            })
            .collect();
        drop(f);
        (root_addr, addrs)
    };
    let sibling_ranges: Vec<_> = {
        let engine = open_rw_engine(&path);
        let ranges = sibling_addrs
            .into_iter()
            .map(|(name, addr)| {
                let span = support::read_object_chunks(&engine, addr)[0].span;
                (name, addr, span)
            })
            .collect();
        drop(engine);
        ranges
    };

    let reads: Arc<Mutex<Vec<FileRange>>> = Arc::new(Mutex::new(Vec::new()));
    let mut engine = edit::open_observed_engine(&path, Arc::clone(&reads));
    engine
        .delete(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    reads.lock().unwrap().clear();
    engine.commit().unwrap();
    let commit_reads = core::mem::take(&mut *reads.lock().unwrap());
    drop(engine);

    for (name, _, span) in &sibling_ranges {
        assert!(
            commit_reads.iter().all(|read| !read.overlaps(*span)),
            "deleting doomed must not read untouched sibling {name} header {span:?}"
        );
    }

    let f = File::open(&path).unwrap();
    assert_eq!(f.superblock().root_group_address().get(), root_addr);
    for (name, addr, _) in &sibling_ranges {
        assert_eq!(
            f.dataset(name).unwrap().header_address().unwrap(),
            addr.get()
        );
    }
    drop(f);
}

#[test]
fn surviving_hard_linked_session_local_vlen_dataset_keeps_heap() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_session_vlen.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(false));
    builder.create_dataset("keep").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    let mut vl = DatasetBuilder::new("vl");
    vl.with_vlen_strings(&["shared_vl_one", "shared_vl_two"]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("vl").unwrap(), vl)
        .unwrap();
    let mut ceiling = DatasetBuilder::new("ceiling");
    ceiling.with_data::<i32>(&vec![2; 256]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("ceiling").unwrap(), ceiling)
        .unwrap();
    engine.commit().unwrap();

    let vl_addr = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        PhysicalAddress::new(f.dataset("vl").unwrap().header_address().unwrap())
    };
    let session_heaps = engine
        .vl_overwrite_heaps
        .get(&vl_addr)
        .cloned()
        .expect("session-local vlen dataset must record global-heap ranges");
    assert!(!session_heaps.is_empty());
    let root_addr = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap();
    let widths = engine.context.widths();
    let base = engine.context.address_map();

    let target_chunks = support::read_object_chunks(&engine, vl_addr);
    let mut target_region = OhRegion::from_chunks(&target_chunks, widths).unwrap();
    target_region.reference_count_mut().unwrap().set(2).unwrap();
    let target_bytes = object_header::build_v2_object_header(&target_region).unwrap();
    let new_target_addr = engine
        .place_sector_aligned_object_header(&target_bytes)
        .unwrap();
    let root_chunks = support::read_object_chunks(&engine, root_addr);
    let mut root_region = OhRegion::from_chunks(&root_chunks, widths).unwrap();
    root_region = edit::group::remove_links_from_region(
        &root_region,
        [crate::object_path::PathComponentBuf::new("vl").unwrap()].iter(),
    )
    .unwrap();
    let link_a = write::Link::hard(
        widths.offsets,
        "vl",
        base.to_stored(new_target_addr.header_address()).unwrap(),
        None,
        CharacterSet::Ascii,
    )
    .unwrap();
    let link_b = write::Link::hard(
        widths.offsets,
        "vl_alias",
        base.to_stored(new_target_addr.header_address()).unwrap(),
        None,
        CharacterSet::Ascii,
    )
    .unwrap();
    root_region
        .push_message(&link_a, hdf5_pure_format::__private::MessageFlags::NONE, 0)
        .unwrap();
    root_region
        .push_message(&link_b, hdf5_pure_format::__private::MessageFlags::NONE, 0)
        .unwrap();
    let new_root = object_header::build_v2_object_header(&root_region).unwrap();
    let new_root_id = engine
        .place_sector_aligned_object_header(&new_root)
        .unwrap();
    let mut sb = engine.context.superblock().clone();
    sb.set_root_group_address(base.to_stored(new_root_id.header_address()).unwrap());
    sb.set_eof_address(hdf5_pure_core::EofAddress::new(engine.image.len()));
    let publication = engine.context.propose(sb).unwrap().encode().unwrap();
    engine
        .write_at(engine.context.signature().get(), publication.bytes())
        .unwrap();
    engine.context.adopt(publication.into_proposed()).unwrap();
    let moved_heaps = engine.vl_overwrite_heaps.remove(&vl_addr).unwrap();
    engine
        .vl_overwrite_heaps
        .insert(new_target_addr.header_address(), moved_heaps);

    engine.delete(&ObjectPathBuf::parse("vl").unwrap()).unwrap();
    engine.commit().unwrap();
    for heap_range in &session_heaps {
        assert!(
            !extent_overlaps_reusable(&engine, *heap_range),
            "surviving hard-linked vlen dataset must retain its session-local heap {heap_range:?}"
        );
    }
    assert_eq!(
        engine
            .vl_overwrite_heaps
            .get(&new_target_addr.header_address()),
        Some(&session_heaps)
    );

    let mut replacement = DatasetBuilder::new("vl_alias");
    replacement.with_vlen_strings(&["overwritten_alias_one", "overwritten_alias_two"]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("vl_alias").unwrap(), replacement)
        .unwrap();
    engine.commit().unwrap();
    for heap_range in &session_heaps {
        assert!(
            extent_is_reusable(&engine, *heap_range),
            "overwriting surviving alias must reclaim the prior session-local heap {heap_range:?}"
        );
    }
    let replaced_heaps = engine
        .vl_overwrite_heaps
        .get(&new_target_addr.header_address())
        .cloned()
        .expect("overwritten alias must record replacement heap provenance under object address");
    assert_ne!(replaced_heaps, session_heaps);

    let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
    assert_eq!(
        f.dataset("vl_alias").unwrap().read_string().unwrap(),
        ["overwritten_alias_one", "overwritten_alias_two"]
    );
    drop(f);

    let mut ceiling2 = DatasetBuilder::new("ceiling2");
    ceiling2.with_data::<i32>(&vec![3; 2_048]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("ceiling2").unwrap(), ceiling2)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("vl_alias").unwrap())
        .unwrap();
    engine.commit().unwrap();
    for heap_range in &replaced_heaps {
        assert!(
            extent_is_reusable(&engine, *heap_range),
            "deleting final alias must reclaim its replacement heap {heap_range:?}"
        );
    }
    assert!(
        !engine
            .vl_overwrite_heaps
            .contains_key(&new_target_addr.header_address())
    );
    drop(engine);

    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1]);
    assert!(matches!(
        f.dataset("vl_alias").unwrap_err(),
        Error::Format(FormatError::PathNotFound(ref p)) if p == "vl_alias"
    ));
    drop(f);
}

#[rstest]
#[case::non_persistent_fsm(FixtureKind::NonPersistentFsmAggr)]
#[case::persistent_fsm(FixtureKind::PersistentFsmAggr)]
#[case::non_persistent_page(FixtureKind::NonPersistentPage)]
#[case::persistent_page(FixtureKind::PersistentPage)]
fn open_rw_and_commit_do_not_read_untouched_sibling_headers(#[case] kind: FixtureKind) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("open_and_commit_siblings.h5");
    let mut builder = FileBuilder::new();
    support::configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    for i in 0..16 {
        builder
            .create_dataset(&format!("sib_{i:02}"))
            .with_data::<i32>(&[i, i + 1, i + 2, i + 3]);
    }
    builder
        .create_dataset("target_attr")
        .with_data::<i32>(&[10, 20]);
    builder
        .create_dataset("target_overwrite")
        .with_data::<i32>(&[30, 40]);
    builder
        .create_dataset("target_delete")
        .with_data::<i32>(&[50, 60]);
    builder.write(&path).unwrap();

    let sibling_ranges: Vec<_> = {
        let f = File::open(&path).unwrap();
        let addrs: Vec<_> = (0..16)
            .map(|i| {
                let name = format!("sib_{i:02}");
                let addr =
                    PhysicalAddress::new(f.dataset(&name).unwrap().header_address().unwrap());
                (name, addr)
            })
            .collect();
        drop(f);
        let engine = open_rw_engine(&path);
        let ranges = addrs
            .into_iter()
            .map(|(name, addr)| {
                let span = support::read_object_chunks(&engine, addr)[0].span;
                (name, addr, span)
            })
            .collect();
        drop(engine);
        ranges
    };

    let reads: Arc<Mutex<Vec<FileRange>>> = Arc::new(Mutex::new(Vec::new()));
    let mut engine = edit::open_observed_engine(&path, Arc::clone(&reads));
    let open_reads = core::mem::take(&mut *reads.lock().unwrap());
    for (name, _, span) in &sibling_ranges {
        assert!(
            open_reads.iter().all(|read| !read.overlaps(*span)),
            "open_rw must not read untouched sibling {name} header {span:?}"
        );
    }

    let mut created = DatasetBuilder::new("created");
    created.with_data::<i32>(&[70, 80, 90]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("created").unwrap(), created)
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("target_attr").unwrap(),
            "tag",
            AttrValue::I64(99),
        )
        .unwrap();
    let mut overwritten = DatasetBuilder::new("target_overwrite");
    overwritten.with_data::<i32>(&[300, 400]);
    engine
        .stage_dataset_write(
            &ObjectPathBuf::parse("target_overwrite").unwrap(),
            overwritten,
        )
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("target_delete").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let commit_reads = core::mem::take(&mut *reads.lock().unwrap());
    engine.finalize_persist().unwrap();
    drop(engine);

    for (name, _, span) in &sibling_ranges {
        assert!(
            commit_reads.iter().all(|read| !read.overlaps(*span)),
            "commit must not read untouched sibling {name} header {span:?}"
        );
    }

    let f = File::open(&path).unwrap();
    for (i, (name, addr, _)) in sibling_ranges.iter().enumerate() {
        let index = i as i32;
        let ds = f.dataset(name).unwrap();
        assert_eq!(ds.header_address().unwrap(), addr.get());
        assert_eq!(
            ds.read::<i32>().unwrap(),
            [index, index + 1, index + 2, index + 3]
        );
    }
    assert_eq!(
        f.dataset("created").unwrap().read::<i32>().unwrap(),
        [70, 80, 90]
    );
    assert_eq!(
        crate::reader::attrs_map(f.dataset("target_attr").unwrap().attrs().unwrap())["tag"],
        AttrValue::I64(99)
    );
    assert_eq!(
        f.dataset("target_overwrite")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [300, 400]
    );
    reader_test_util::assert_path_not_found(
        &f.dataset("target_delete").unwrap_err(),
        "target_delete",
    );
    drop(f);
}

#[test]
fn group_replacement_switches_before_unreplaced_group_unlink() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_before_unlink.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("replaced_parent", |group| {
        group.create_group("target");
        group.create_dataset("keep").with_data::<i32>(&[1, 2, 3, 4]);
    });
    builder.create_group_with("unlinked_parent", |group| {
        group
            .create_dataset("doomed")
            .with_data::<i32>(&[5, 6, 7, 8]);
        group.create_dataset("keep").with_data::<i32>(&[9, 10]);
    });
    builder.write(&path).unwrap();

    let replaced_parent_addr = support::group_header_address(&path, "replaced_parent");
    let unlinked_parent_addr = support::group_header_address(&path, "unlinked_parent");

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    let replaced_parent_span = support::read_object_chunks(&engine, replaced_parent_addr)[0].span;
    let unlinked_parent_span = support::read_object_chunks(&engine, unlinked_parent_addr)[0].span;

    let replaced_target = ObjectPathBuf::parse("replaced_parent/target").unwrap();
    engine.delete(&replaced_target).unwrap();
    engine.create_group(&replaced_target).unwrap();
    engine
        .delete(&ObjectPathBuf::parse("unlinked_parent/doomed").unwrap())
        .unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    drop(engine);

    let replace_writes = support::write_event_indices_overlapping(&recording, replaced_parent_span);
    let unlink_writes = support::write_event_indices_overlapping(&recording, unlinked_parent_span);
    let syncs = support::sync_event_indices(&recording, Synchronization::All);
    assert!(!replace_writes.is_empty());
    assert!(!unlink_writes.is_empty());
    let last_replace = *replace_writes.last().unwrap();
    let first_unlink = unlink_writes[0];
    assert!(
        last_replace < first_unlink,
        "replaced parent write {last_replace} must precede unreplaced unlink write {first_unlink}"
    );
    assert!(
        syncs
            .iter()
            .any(|&sync| last_replace < sync && sync < first_unlink),
        "expected Synchronization::All between stage 3b ({last_replace}) and stage 3c ({first_unlink}): {syncs:?}"
    );

    let reopened = File::open(&path).unwrap();
    assert!(
        reopened
            .group("replaced_parent/target")
            .unwrap()
            .datasets()
            .unwrap()
            .is_empty()
    );
    reader_test_util::assert_path_not_found(
        &reopened.dataset("unlinked_parent/doomed").unwrap_err(),
        "unlinked_parent/doomed",
    );
    drop(reopened);
    dir.close().unwrap();
}

#[rstest]
#[case::unrelated_existing_parent("other/copied")]
#[case::replaced_recreated_parent("replaced/copied")]
fn copy_destination_with_present_ancestors_commits_alongside_group_replacement(
    #[case] destination: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copy_replace_ancestor.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("src").with_data::<i32>(&[11, 22]);
    builder.create_group_with("replaced", |group| {
        group.create_group("missing");
    });
    builder.create_group("other");
    builder.write(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    let replaced = ObjectPathBuf::parse("replaced").unwrap();
    engine.delete(&replaced).unwrap();
    engine.create_group(&replaced).unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("src").unwrap(),
            &ObjectPathBuf::parse(destination).unwrap(),
        )
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset(destination)
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11, 22]
    );
    drop(reopened);
    dir.close().unwrap();
}

#[test]
fn copy_destination_under_unrecreated_replaced_ancestor_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copy_replace_missing_ancestor.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("src").with_data::<i32>(&[11, 22]);
    builder.create_group_with("replaced", |group| {
        group.create_group("missing");
    });
    builder.write(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    let replaced = ObjectPathBuf::parse("replaced").unwrap();
    engine.delete(&replaced).unwrap();
    engine.create_group(&replaced).unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("src").unwrap(),
            &ObjectPathBuf::parse("replaced/missing/copied").unwrap(),
        )
        .unwrap();

    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a staged edit names a group at or under a replaced path that this \
                 commit does not itself create\n\
                 HINT: create it in the same commit, or use separate commits"
            )
        ),
        "{err:?}"
    );
    drop(engine);
    dir.close().unwrap();
}

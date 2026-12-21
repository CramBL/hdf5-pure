use std::fs;
use std::path::Path;

use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
use hdf5_pure_core::{
    AttrValue, BaseAddress, CharacterSet, PhysicalAddress, RelativeAddress, SuperblockVersion,
};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, LengthWidth, ObjectHeaderAnchor, OffsetWidth, write,
};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::disk_log::{self, IoEvent};
use test_util::fractal_heap::Header as FractalHeap;
use test_util::image::Image;
use test_util::link_info::{self, CreationIndex, Width as LinkInfoWidth};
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
use crate::edit::WriteEngine;
use crate::edit::attributes;
use crate::edit::commit::fixed_edits::FixedEditRouting;
use crate::edit::object_header::{self, reference_count};
use crate::error::Error;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig, OpenedSource, OriginalSource};
use crate::{File, FileLocking, Object, PersistedFreeSpacePolicy, SyncPolicy};

fn open_rw_engine(path: &Path) -> WriteEngine {
    WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap()
}

fn hard_link_message(offset_width: OffsetWidth, name: &str, target: u64) -> Message {
    let body = write::Link::hard(
        offset_width,
        name,
        RelativeAddress::new(target),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    Message::new(RecordType::LINK, &body)
}

fn refcount_message(count: u32) -> Message {
    let mut body = [0u8; 5];
    body[1..5].copy_from_slice(&count.to_le_bytes());
    Message::new(RecordType::OBJECT_REFERENCE_COUNT, &body)
}

fn group_info_message() -> Message {
    Message::new(RecordType::GROUP_INFO, &[0, 0])
}

fn compact_link_info_message(width: LinkInfoWidth) -> Message {
    let body = link_info::Body::new(width, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build();
    Message::new(RecordType::LINK_INFO, &body)
}

fn append_dense_single_link_info(
    image: &mut Image,
    link_name: &str,
    target_addr: u64,
    widths: Widths,
) -> Message {
    let offset_width = OffsetWidth::try_from(widths.offset as u8).unwrap();
    let link_bytes = write::Link::hard(
        offset_width,
        link_name,
        RelativeAddress::new(target_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let heap_placeholder = FractalHeap::new(0).build(widths);
    let heap_addr = image.append(&vec![0u8; heap_placeholder.len()]) as u64;
    let template = FractalHeap::new(0);
    let direct_bytes = template.direct_block(heap_addr, &link_bytes, widths);
    let direct_addr = image.append(&direct_bytes) as u64;
    let heap_bytes = FractalHeap::new(direct_addr)
        .managed_object_count(1)
        .build(widths);
    image.place(heap_addr as usize, &heap_bytes);

    let prefix_len = template.direct_block_prefix_len(widths) as u16;
    let heap_id = template.managed_id(prefix_len, link_bytes.len() as u8);
    let hash = checksum::lookup3(link_name.as_bytes());
    let mut record = Vec::with_capacity(4 + heap_id.len());
    record.extend_from_slice(&hash.to_le_bytes());
    record.extend_from_slice(&heap_id);

    let mut leaf = Vec::new();
    leaf.extend_from_slice(b"BTLF");
    leaf.push(0);
    leaf.push(BTREE_V2_LINK_NAME_TYPE);
    leaf.extend_from_slice(&record);
    checksum::append(&mut leaf);
    let leaf_addr = image.append(&leaf) as u64;
    let btree_bytes =
        btree_v2::Header::new(BTREE_V2_LINK_NAME_TYPE, record.len() as u16, leaf_addr, 1)
            .build(widths);
    let btree_addr = image.append(&btree_bytes) as u64;

    let info_width = match widths.offset {
        2 => LinkInfoWidth::Two,
        4 => LinkInfoWidth::Four,
        8 => LinkInfoWidth::Eight,
        other => panic!("unsupported offset width {other}"),
    };
    let info_body = link_info::Body::new(
        info_width,
        None,
        Some(heap_addr),
        Some(btree_addr),
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    Message::new(RecordType::LINK_INFO, &info_body)
}

fn append_dense_undersized_v2_group(
    image: &mut Image,
    link_name: &str,
    target_addr: u64,
    widths: Widths,
) -> (u64, u64) {
    let link_info = append_dense_single_link_info(image, link_name, target_addr, widths);
    let header_bytes = v2_header::Header::new().message(link_info).build();
    assert_eq!(header_bytes.len(), 21);
    let header_addr = image.append(&header_bytes) as u64;
    (header_addr, header_bytes.len() as u64)
}

fn assert_sector_contained_and_anchor_sized(engine: &WriteEngine, addr: PhysicalAddress) {
    let chunks = support::read_object_chunks(engine, addr);
    let root_chunk = &chunks[0];
    let min_anchor =
        ObjectHeaderAnchor::minimum_chunk_len(root_chunk.props(), engine.context.widths(), 0)
            .unwrap();
    assert!(root_chunk.span.length() >= min_anchor as u64);
    if root_chunk.span.length() <= PHYSICAL_SECTOR_SIZE {
        let start = root_chunk.span.start().get();
        let last = root_chunk.span.end().get() - 1;
        assert_eq!(start / PHYSICAL_SECTOR_SIZE, last / PHYSICAL_SECTOR_SIZE);
    }
}

#[test]
fn undersized_non_root_v2_header_with_single_link_relocates_reclaims_old_chunk_and_stays_fixed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("undersized_non_root.h5");
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .build();
    assert!(child_bytes.len() < 25, "child must be undersized");
    let old_child_addr = image.append(&child_bytes) as u64;
    let old_child_len = child_bytes.len() as u64;

    let root_bytes = v2_header::Header::new()
        .messages([
            compact_link_info_message(LinkInfoWidth::Two),
            group_info_message(),
            hard_link_message(OffsetWidth::Two, "target", old_child_addr),
        ])
        .build();
    assert!(root_bytes.len() >= 25, "root must be anchor-sized");
    let root_addr = image.append(&root_bytes) as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .set_group_attr(&ObjectPathBuf::parse("target"), "tag", AttrValue::I32(17))
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let relocated_addr = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        assert_eq!(f.root().header_address().unwrap(), root_addr);
        PhysicalAddress::new(f.group("target").unwrap().header_address().unwrap())
    };
    assert_ne!(relocated_addr.get(), old_child_addr);
    assert_sector_contained_and_anchor_sized(&engine, relocated_addr);
    let old_range = FileRange::new(PhysicalAddress::new(old_child_addr), old_child_len).unwrap();
    assert!(
        engine.space.reusable_sections().any(|section| {
            section.start().get() <= old_range.start().get()
                && section.end().get() >= old_range.end().get()
        }),
        "old undersized chunk {old_range:?} was not reclaimed"
    );

    engine
        .set_group_attr(&ObjectPathBuf::parse("target"), "tag", AttrValue::I32(29))
        .unwrap();
    engine.commit().unwrap();
    let after_second_edit = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        PhysicalAddress::new(f.group("target").unwrap().header_address().unwrap())
    };
    assert_eq!(after_second_edit, relocated_addr);
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_old = false;
    let mut saw_new = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let target = f
            .group("target")
            .map_err(|error| format!("target missing: {error:?}"))?;
        let attrs = target
            .attrs()
            .map_err(|error| format!("attrs unreadable: {error:?}"))?;
        if attrs.is_empty() {
            if target.header_address().unwrap() != old_child_addr {
                return Err("pre-relocation address mismatch".into());
            }
            saw_old = true;
        } else {
            if attrs.get("tag") != Some(&AttrValue::I32(17)) {
                return Err(format!("unexpected attrs: {attrs:?}"));
            }
            if target.header_address().unwrap() != relocated_addr.get() {
                return Err("post-relocation address mismatch".into());
            }
            saw_new = true;
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_old && saw_new);
}

#[rstest]
#[case::hard_linked(
    2,
    "cannot relocate an undersized object header with multiple hard links"
)]
#[case::explicit_zero(0, "object header has a zero stored reference count")]
fn undersized_non_root_v2_header_with_non_unit_count_rejects_in_phase_zero_with_zero_writes(
    #[case] count: u32,
    #[case] expected_reason: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("undersized_rc_{count}.h5"));
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = v2_header::Header::new()
        .messages([group_info_message(), refcount_message(count)])
        .build();
    assert!(
        child_bytes.len() < 31,
        "child must be undersized: {}",
        child_bytes.len()
    );
    let child_addr = image.append(&child_bytes) as u64;

    let mut root_messages = vec![
        compact_link_info_message(LinkInfoWidth::Eight),
        group_info_message(),
        hard_link_message(OffsetWidth::Eight, "target", child_addr),
    ];
    if count == 2 {
        root_messages.push(hard_link_message(OffsetWidth::Eight, "alias", child_addr));
    }
    let root_bytes = v2_header::Header::new().messages(root_messages).build();
    let root_addr = image.append(&root_bytes) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();
    let before = fs::read(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .set_group_attr(&ObjectPathBuf::parse("target"), "tag", AttrValue::I32(5))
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
    assert_eq!(reason, expected_reason);
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn cascading_undersized_child_parent_and_root_all_relocate_in_one_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cascade_undersized.h5");
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .build();
    assert!(child_bytes.len() < 25);
    let old_child_addr = image.append(&child_bytes) as u64;

    let (old_parent_addr, _) =
        append_dense_undersized_v2_group(&mut image, "c", old_child_addr, widths);
    let (old_root_addr, _) =
        append_dense_undersized_v2_group(&mut image, "p", old_parent_addr, widths);

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(old_root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .set_group_attr(&ObjectPathBuf::parse("p/c"), "deep", AttrValue::I32(101))
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));
    engine.commit().unwrap();

    let (new_root, new_parent, new_child) = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        (
            PhysicalAddress::new(f.root().header_address().unwrap()),
            PhysicalAddress::new(f.group("p").unwrap().header_address().unwrap()),
            PhysicalAddress::new(f.group("p/c").unwrap().header_address().unwrap()),
        )
    };
    assert_ne!(new_root.get(), old_root_addr);
    assert_ne!(new_parent.get(), old_parent_addr);
    assert_ne!(new_child.get(), old_child_addr);
    for addr in [new_root, new_parent, new_child] {
        assert_sector_contained_and_anchor_sized(&engine, addr);
    }

    engine
        .set_group_attr(&ObjectPathBuf::parse("p/c"), "second", AttrValue::I32(202))
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    assert_eq!(f.root().header_address().unwrap(), new_root.get());
    assert_eq!(
        f.group("p").unwrap().header_address().unwrap(),
        new_parent.get()
    );
    assert_eq!(
        f.group("p/c").unwrap().header_address().unwrap(),
        new_child.get()
    );
    assert_eq!(
        f.group("p/c").unwrap().attrs().unwrap()["deep"],
        AttrValue::I32(101)
    );
    assert_eq!(
        f.group("p/c").unwrap().attrs().unwrap()["second"],
        AttrValue::I32(202)
    );
    drop(f);
}

#[test]
fn undersized_v2_child_under_v1_symbol_table_parent_relocates_child_and_converts_parent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_parent_undersized_child.h5");
    let widths = Widths::new(4, 8);
    let mut image = Image::new();
    let placeholder_sb = v0_superblock::Superblock::new(widths).build();
    image.append(&vec![0u8; placeholder_sb.len()]);

    let child_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Four))
        .build();
    assert!(child_bytes.len() < 27);
    let child_addr = image.append(&child_bytes) as u64;

    let mut heap_segment = LocalHeapSegment::of_names(0, &["", "child"]);
    heap_segment
        .bytes
        .resize(heap_segment.bytes.len().next_multiple_of(8), 0);
    heap_segment.at = image.append_aligned(&heap_segment.bytes, 8) as u64;
    let heap_addr = image.append_aligned(&heap_segment.header(widths), 8) as u64;
    let snod = symbol_table::node(
        &[symbol_table::Entry::new(
            heap_segment.offset_of(1),
            child_addr,
        )],
        widths,
    );
    let snod_addr = image.append_aligned(&snod, 8) as u64;
    let tree = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, heap_segment.offset_of(1)],
        &[snod_addr],
        widths,
    );
    let btree_addr = image.append_aligned(&tree, 8) as u64;
    let mut sym_body = Vec::with_capacity(8);
    sym_body.extend_from_slice(&(btree_addr as u32).to_le_bytes());
    sym_body.extend_from_slice(&(heap_addr as u32).to_le_bytes());

    let root_v1 = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &sym_body))
        .message(Message::new(RecordType::NIL, &[]))
        .build();
    assert_eq!(root_v1.len(), 40);
    let root_addr = image.append_aligned(&root_v1, 8) as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = v0_superblock::Superblock::new(widths)
        .root_group(0, root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();

    let mut engine = open_rw_engine(&path);
    engine
        .set_group_attr(&ObjectPathBuf::parse("child"), "tag", AttrValue::I32(1))
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));
    engine.commit().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    assert_eq!(f.root().header_address().unwrap(), root_addr);
    let new_child_addr = f.group("child").unwrap().header_address().unwrap();
    assert_ne!(new_child_addr, child_addr);
    assert_eq!(
        f.group("child").unwrap().attrs().unwrap()["tag"],
        AttrValue::I32(1)
    );
    f.close().unwrap();
}

#[rstest]
#[case::v2_superblock_no_userblock(SuperblockVersion::Two, 0)]
#[case::v2_superblock_with_userblock(SuperblockVersion::Two, 512)]
#[case::v0_superblock(SuperblockVersion::Zero, 0)]
#[case::v1_superblock(SuperblockVersion::One, 0)]
fn undersized_v2_root_header_relocates_through_superblock_survives_power_loss_and_stays_fixed(
    #[case] version: SuperblockVersion,
    #[case] userblock: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("undersized_root_{version:?}_{userblock}.h5"));
    let mut image = Image::new();
    image.append(&vec![0u8; userblock]);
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

    let old_root_bytes = v2_header::Header::new()
        .message(group_info_message())
        .build();
    assert!(old_root_bytes.len() < 31);
    let old_root_phys = image.append(&old_root_bytes) as u64;
    let old_root_rel = old_root_phys - userblock as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = match version {
        SuperblockVersion::Zero => v0_superblock::Superblock::new(Widths::EIGHT)
            .base_address(userblock as u64)
            .root_group(0, old_root_rel)
            .eof_address(eof)
            .build(),
        SuperblockVersion::One => v0_superblock::Superblock::new(Widths::EIGHT)
            .version_1()
            .base_address(userblock as u64)
            .root_group(0, old_root_rel)
            .eof_address(eof)
            .build(),
        SuperblockVersion::Two | SuperblockVersion::Three => {
            v2_superblock::Superblock::new(Widths::EIGHT)
                .base_address(userblock as u64)
                .root_header_address(old_root_rel)
                .eof_address(eof)
                .build()
        }
    };
    image.place(userblock, &sb);
    fs::write(&path, image.build()).unwrap();
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .set_group_attr(&ObjectPathBuf::root(), "hello", AttrValue::I32(77))
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let new_root = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        PhysicalAddress::new(f.root().header_address().unwrap())
    };
    assert_ne!(new_root.get(), old_root_phys);
    assert_sector_contained_and_anchor_sized(&engine, new_root);

    let old_root_stored = RelativeAddress::new(old_root_rel);
    assert!(
        engine.space.reusable_sections().any(|section| {
            section.start() <= old_root_stored
                && section.end().get() >= old_root_stored.get() + old_root_bytes.len() as u64
        }),
        "old undersized root chunk was not reclaimed"
    );

    if matches!(version, SuperblockVersion::Zero | SuperblockVersion::One) {
        let fixed_prefix = if version == SuperblockVersion::Zero {
            24u64
        } else {
            28u64
        };
        let eof_offset = userblock as u64 + fixed_prefix + 2 * 8;
        let root_oh_offset = userblock as u64 + fixed_prefix + 4 * 8 + 8;
        let eof_pos = recording
            .events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    IoEvent::Write {
                        offset, written, ..
                    } if *offset == eof_offset && *written == 8
                )
            })
            .expect("v0/v1 root relocation must issue separate EOF-only write");
        let root_pos = recording
            .events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    IoEvent::Write {
                        offset, written, ..
                    } if *offset == root_oh_offset && *written == 32
                )
            })
            .expect(
                "v0/v1 root relocation must issue contiguous 32-byte root symbol-table entry write",
            );
        assert!(
            eof_pos < root_pos,
            "Phase 2 EOF write ({eof_pos}) must precede Stage 3 root entry write ({root_pos})"
        );
    }

    engine
        .set_group_attr(&ObjectPathBuf::root(), "second", AttrValue::I32(88))
        .unwrap();
    engine.commit().unwrap();
    let after_second = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        PhysicalAddress::new(f.root().header_address().unwrap())
    };
    assert_eq!(after_second, new_root);
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_old = false;
    let mut saw_new = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let attrs = f
            .root()
            .attrs()
            .map_err(|error| format!("root attrs unreadable: {error:?}"))?;
        if attrs.is_empty() {
            if f.root().header_address().unwrap() != old_root_phys {
                return Err("pre-relocation root address mismatch".into());
            }
            saw_old = true;
        } else {
            if attrs.get("hello") != Some(&AttrValue::I32(77)) {
                return Err(format!("unexpected root attrs: {attrs:?}"));
            }
            if f.root().header_address().unwrap() != new_root.get() {
                return Err("post-relocation root address mismatch".into());
            }
            saw_new = true;
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_old && saw_new);
}

#[test]
fn undersized_child_relocation_preserves_edits_on_hard_linked_dense_parent_at_deeper_alias() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hard_linked_dense_parent.h5");
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .build();
    assert!(child_bytes.len() < 25, "child must be undersized");
    let old_child_addr = image.append(&child_bytes) as u64;
    let old_child_len = child_bytes.len() as u64;

    let parent_link_info = append_dense_single_link_info(&mut image, "c", old_child_addr, widths);
    let dense_group_info = Message::new(RecordType::GROUP_INFO, &[0, 1, 1, 0, 1, 0]);
    let parent_bytes = v2_header::Header::new()
        .message(refcount_message(2))
        .message(dense_group_info)
        .message(parent_link_info)
        .build();
    assert!(parent_bytes.len() >= 25, "parent must be anchor-sized");
    let parent_addr = image.append(&parent_bytes) as u64;
    let parent_span =
        FileRange::new(PhysicalAddress::new(parent_addr), parent_bytes.len() as u64).unwrap();

    let y_bytes = v2_header::Header::new()
        .message(group_info_message())
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .message(hard_link_message(OffsetWidth::Two, "z", parent_addr))
        .build();
    let y_addr = image.append(&y_bytes) as u64;

    let x_bytes = v2_header::Header::new()
        .message(group_info_message())
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .message(hard_link_message(OffsetWidth::Two, "y", y_addr))
        .build();
    let x_addr = image.append(&x_bytes) as u64;

    let root_bytes = v2_header::Header::new()
        .message(group_info_message())
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .message(hard_link_message(OffsetWidth::Two, "a", parent_addr))
        .message(hard_link_message(OffsetWidth::Two, "x", x_addr))
        .build();
    let root_addr = image.append(&root_bytes) as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    let base_bytes = image.build();
    fs::write(&path, &base_bytes).unwrap();

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("x/y/z"),
            "parent_attr",
            AttrValue::I32(101),
        )
        .unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("x/y/z/sibling"))
        .unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("a/c"),
            "child_attr",
            AttrValue::I32(202),
        )
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let parent_switch_writes = recording
        .events
        .iter()
        .filter(|event| match event {
            IoEvent::Write {
                offset, written, ..
            } => {
                let end = *offset + *written as u64;
                *offset < parent_span.end().get() && end > parent_span.start().get()
            }
            _ => false,
        })
        .count();
    assert_eq!(
        parent_switch_writes, 1,
        "parent header must be switched exactly once"
    );

    let new_child_addr = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        assert_eq!(f.root().header_address().unwrap(), root_addr);
        assert_eq!(f.group("a").unwrap().header_address().unwrap(), parent_addr);
        assert_eq!(
            f.group("x/y/z").unwrap().header_address().unwrap(),
            parent_addr
        );
        for alias in ["a", "x/y/z"] {
            let group = f.group(alias).unwrap();
            assert_eq!(
                group.attrs().unwrap().get("parent_attr"),
                Some(&AttrValue::I32(101))
            );
            let mut children = group.groups().unwrap();
            children.sort();
            assert_eq!(children, ["c", "sibling"]);
        }
        let child_via_a = f.group("a/c").unwrap().header_address().unwrap();
        let child_via_xyz = f.group("x/y/z/c").unwrap().header_address().unwrap();
        assert_eq!(child_via_a, child_via_xyz);
        assert_ne!(child_via_a, old_child_addr);
        assert_eq!(
            f.group("a/c").unwrap().attrs().unwrap().get("child_attr"),
            Some(&AttrValue::I32(202))
        );
        assert_eq!(
            f.group("x/y/z/c")
                .unwrap()
                .attrs()
                .unwrap()
                .get("child_attr"),
            Some(&AttrValue::I32(202))
        );
        PhysicalAddress::new(child_via_a)
    };
    assert_sector_contained_and_anchor_sized(&engine, new_child_addr);
    let old_child_span =
        FileRange::new(PhysicalAddress::new(old_child_addr), old_child_len).unwrap();
    assert!(
        engine.space.reusable_sections().any(|section| {
            section.start().get() <= old_child_span.start().get()
                && section.end().get() >= old_child_span.end().get()
        }),
        "old child chunk must be reclaimed"
    );

    engine
        .create_group(&ObjectPathBuf::parse("x/y/z/after"))
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let f = File::open(&path).unwrap();
    let mut a_children = f.group("a").unwrap().groups().unwrap();
    a_children.sort();
    assert_eq!(a_children, ["after", "c", "sibling"]);
    let mut xyz_children = f.group("x/y/z").unwrap().groups().unwrap();
    xyz_children.sort();
    assert_eq!(xyz_children, ["after", "c", "sibling"]);
    assert_eq!(
        f.group("a").unwrap().attrs().unwrap().get("parent_attr"),
        Some(&AttrValue::I32(101))
    );
    assert_eq!(
        f.group("a/c").unwrap().attrs().unwrap().get("child_attr"),
        Some(&AttrValue::I32(202))
    );
    drop(f);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_old = false;
    let mut saw_new = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let parent_attrs = f
            .group("x/y/z")
            .map_err(|error| format!("x/y/z unreadable: {error:?}"))?
            .attrs()
            .map_err(|error| format!("x/y/z attrs unreadable: {error:?}"))?;
        if parent_attrs.is_empty() {
            if f.group("a/c").unwrap().header_address().unwrap() != old_child_addr {
                return Err("pre-switch state pointed a/c away from old child".into());
            }
            if f.group("a").unwrap().groups().unwrap() != ["c"] {
                return Err("pre-switch state mutated parent links".into());
            }
            saw_old = true;
        } else {
            if parent_attrs.get("parent_attr") != Some(&AttrValue::I32(101)) {
                return Err(format!("unexpected parent_attr: {parent_attrs:?}"));
            }
            let mut children = f.group("a").unwrap().groups().unwrap();
            children.sort();
            if children != ["c", "sibling"] {
                return Err("post-switch state lost sibling link on parent".into());
            }
            if f.group("a/c").unwrap().header_address().unwrap() != new_child_addr.get() {
                return Err("post-switch state did not repoint a/c atomically".into());
            }
            if f.group("a/c").unwrap().attrs().unwrap().get("child_attr")
                != Some(&AttrValue::I32(202))
            {
                return Err("post-switch state lost child_attr".into());
            }
            saw_new = true;
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_old && saw_new);
}

#[rstest]
#[case::mutual_cycle(false)]
#[case::self_loop(true)]
fn undersized_relocation_cycle_rejects_in_phase_zero_with_zero_writes(#[case] self_loop: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("undersized_cycle_{self_loop}.h5"));
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let a_addr = image.append(&[0u8; 21]) as u64;
    if self_loop {
        let a_link_info = append_dense_single_link_info(&mut image, "self", a_addr, widths);
        let a_header = v2_header::Header::new().message(a_link_info).build();
        assert_eq!(a_header.len(), 21);
        image.place(a_addr as usize, &a_header);
    } else {
        let (b_addr, _) = append_dense_undersized_v2_group(&mut image, "a", a_addr, widths);
        let a_link_info = append_dense_single_link_info(&mut image, "b", b_addr, widths);
        let a_header = v2_header::Header::new().message(a_link_info).build();
        assert_eq!(a_header.len(), 21);
        image.place(a_addr as usize, &a_header);
    }

    let root_bytes = v2_header::Header::new()
        .message(group_info_message())
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .message(hard_link_message(OffsetWidth::Two, "a", a_addr))
        .build();
    let root_addr = image.append(&root_bytes) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    let base_bytes = image.build();
    fs::write(&path, &base_bytes).unwrap();

    let mut engine = open_rw_engine(&path);
    if self_loop {
        engine
            .set_group_attr(&ObjectPathBuf::parse("a/self"), "tag", AttrValue::I32(1))
            .unwrap();
    } else {
        engine
            .set_group_attr(&ObjectPathBuf::parse("a/b"), "tag_b", AttrValue::I32(1))
            .unwrap();
        engine
            .set_group_attr(&ObjectPathBuf::parse("a/b/a"), "tag_a", AttrValue::I32(2))
            .unwrap();
    }

    disk_log::start();
    let result = engine.commit();
    let recording = disk_log::finish();
    let err = result.unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "cannot relocate undersized object headers in a hard-link cycle"
    );
    assert!(
        !recording
            .events
            .iter()
            .any(|event| matches!(event, IoEvent::Write { .. })),
        "cycle rejection must perform zero writes"
    );
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), base_bytes);
}

#[derive(Clone, Copy)]
enum SurvivingGroupChildKind {
    Group,
    CommittedDatatype,
    CommittedDatatypeWithDatasetAttrOnParent,
}

#[rstest]
#[case::undersized_group_child(SurvivingGroupChildKind::Group)]
#[case::undersized_non_group_child(SurvivingGroupChildKind::CommittedDatatype)]
#[case::undersized_non_group_child_with_dataset_attr_on_parent(
    SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent
)]
fn surviving_hard_linked_dense_group_merges_replacement_decrement_with_undersized_child_relocation(
    #[case] kind: SurvivingGroupChildKind,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("surviving_group_replace_and_relocate.h5");
    let (widths, offset_width, link_info_width) = match kind {
        SurvivingGroupChildKind::Group => (Widths::new(2, 8), OffsetWidth::Two, LinkInfoWidth::Two),
        SurvivingGroupChildKind::CommittedDatatype
        | SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => {
            (Widths::new(8, 8), OffsetWidth::Eight, LinkInfoWidth::Eight)
        }
    };
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = match kind {
        SurvivingGroupChildKind::Group => v2_header::Header::new()
            .message(compact_link_info_message(link_info_width))
            .build(),
        SurvivingGroupChildKind::CommittedDatatype
        | SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => {
            let i32_datatype = [0x10_u8, 0x08, 0x00, 0x00, 4, 0, 0, 0, 0, 0, 32, 0];
            v2_header::Header::new()
                .message(Message::new(RecordType::DATATYPE, &i32_datatype))
                .build()
        }
    };
    let expected_min = match kind {
        SurvivingGroupChildKind::Group => 25,
        SurvivingGroupChildKind::CommittedDatatype
        | SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => 31,
    };
    assert!(
        child_bytes.len() < expected_min,
        "child header ({} B) must be undersized (< {expected_min} B)",
        child_bytes.len()
    );
    let old_child_addr = image.append(&child_bytes) as u64;
    let old_child_len = child_bytes.len() as u64;

    let parent_link_info = append_dense_single_link_info(&mut image, "c", old_child_addr, widths);
    let dense_group_info = Message::new(RecordType::GROUP_INFO, &[0, 1, 1, 0, 1, 0]);
    let parent_bytes = v2_header::Header::new()
        .message(refcount_message(2))
        .message(dense_group_info)
        .message(parent_link_info)
        .build();
    assert!(
        parent_bytes.len() >= expected_min,
        "parent must be anchor-sized"
    );
    let parent_addr = image.append(&parent_bytes) as u64;

    let root_bytes = v2_header::Header::new()
        .message(group_info_message())
        .message(compact_link_info_message(link_info_width))
        .message(hard_link_message(offset_width, "a", parent_addr))
        .message(hard_link_message(offset_width, "b", parent_addr))
        .build();
    let root_addr = image.append(&root_bytes) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    let base_bytes = image.build();
    fs::write(&path, &base_bytes).unwrap();

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine.delete(&ObjectPathBuf::parse("b")).unwrap();
    engine.create_group(&ObjectPathBuf::parse("b")).unwrap();
    match kind {
        SurvivingGroupChildKind::Group => {
            engine
                .set_group_attr(
                    &ObjectPathBuf::parse("a/c"),
                    "child_attr",
                    AttrValue::I32(202),
                )
                .unwrap();
        }
        SurvivingGroupChildKind::CommittedDatatype => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("a/c"),
                    "child_attr",
                    AttrValue::I32(202),
                )
                .unwrap();
        }
        SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => {
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("a"),
                    "parent_attr",
                    AttrValue::I32(99),
                )
                .unwrap();
            engine
                .set_dataset_attr(
                    &ObjectPathBuf::parse("a/c"),
                    "child_attr",
                    AttrValue::I32(202),
                )
                .unwrap();
        }
    }
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let parent_chunks = support::read_object_chunks(&engine, PhysicalAddress::new(parent_addr));
    assert_eq!(
        reference_count::reference_count_in_chunks(&parent_chunks).unwrap(),
        1
    );

    let format_widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };
    let image_format = ImageFormat::new(
        format_widths,
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let child_path = ObjectPathBuf::parse("a/c");
    let resolve_child_addr =
        |bytes: &[u8], sb: &hdf5_pure_core::Superblock| -> Result<u64, String> {
            let opened = OpenedSource::from_bytes(bytes, image_format);
            let resident = opened.physical_view().resident().unwrap();
            group_v2::resolve_path_any_from_bytes(
                resident,
                AccessMode::ReadWrite,
                sb,
                format_widths,
                &child_path.as_path(),
            )
            .map_err(|error| format!("a/c unreadable: {error:?}"))
        };
    let read_child_attr_i32 = |bytes: &[u8], addr: u64| -> Option<i32> {
        let opened = OpenedSource::from_bytes(bytes, image_format);
        let attrs = attributes::read_object_attrs(
            &opened,
            AccessMode::ReadWrite,
            addr,
            format_widths,
            |_| Ok(()),
        )
        .unwrap();
        attrs
            .into_iter()
            .find(|attr| attr.message.name == "child_attr")
            .map(|attr| i32::from_le_bytes(attr.message.raw_data.as_slice().try_into().unwrap()))
    };

    let disk_after_first = engine.image.disk_bytes().unwrap();
    let new_child_addr = {
        let f = File::from_bytes(disk_after_first.clone()).unwrap();
        assert_eq!(f.root().header_address().unwrap(), root_addr);
        assert_eq!(f.group("a").unwrap().header_address().unwrap(), parent_addr);
        assert_ne!(f.group("b").unwrap().header_address().unwrap(), parent_addr);
        if matches!(
            kind,
            SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent
        ) {
            assert_eq!(
                f.group("a").unwrap().attrs().unwrap().get("parent_attr"),
                Some(&AttrValue::I32(99))
            );
        }
        match kind {
            SurvivingGroupChildKind::Group => {
                let child = f.group("a/c").unwrap();
                assert_eq!(
                    child.attrs().unwrap().get("child_attr"),
                    Some(&AttrValue::I32(202))
                );
                PhysicalAddress::new(child.header_address().unwrap())
            }
            SurvivingGroupChildKind::CommittedDatatype
            | SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => {
                let _ = f.group("a").unwrap().named_datatype("c").unwrap();
                let child_addr = resolve_child_addr(&disk_after_first, f.superblock()).unwrap();
                assert_eq!(
                    read_child_attr_i32(&disk_after_first, child_addr),
                    Some(202)
                );
                PhysicalAddress::new(child_addr)
            }
        }
    };
    assert_ne!(new_child_addr.get(), old_child_addr);
    assert_sector_contained_and_anchor_sized(&engine, new_child_addr);
    let old_child_span =
        FileRange::new(PhysicalAddress::new(old_child_addr), old_child_len).unwrap();
    assert!(
        engine.space.reusable_sections().any(|section| {
            section.start().get() <= old_child_span.start().get()
                && section.end().get() >= old_child_span.end().get()
        }),
        "old child chunk must be reclaimed"
    );

    engine
        .create_group(&ObjectPathBuf::parse("a/after"))
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let after_second_bytes = fs::read(&path).unwrap();
    let f = File::open(&path).unwrap();
    assert_eq!(f.group("a").unwrap().header_address().unwrap(), parent_addr);
    assert!(f.group("a/after").unwrap().groups().unwrap().is_empty());
    match kind {
        SurvivingGroupChildKind::Group => {
            assert_eq!(
                f.group("a/c").unwrap().header_address().unwrap(),
                new_child_addr.get()
            );
            assert_eq!(
                f.group("a/c").unwrap().attrs().unwrap().get("child_attr"),
                Some(&AttrValue::I32(202))
            );
        }
        SurvivingGroupChildKind::CommittedDatatype
        | SurvivingGroupChildKind::CommittedDatatypeWithDatasetAttrOnParent => {
            let _ = f.group("a").unwrap().named_datatype("c").unwrap();
            let child_addr = resolve_child_addr(&after_second_bytes, f.superblock()).unwrap();
            assert_eq!(child_addr, new_child_addr.get());
            assert_eq!(
                read_child_attr_i32(&after_second_bytes, child_addr),
                Some(202)
            );
        }
    }
    drop(f);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_pre_decrement = false;
    let mut saw_post_decrement = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let bytes = state.bytes();
        let f = File::from_bytes(bytes.to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let a_addr = f
            .group("a")
            .map_err(|error| format!("a unreadable: {error:?}"))?
            .header_address()
            .unwrap();
        let b_addr = f
            .group("b")
            .map_err(|error| format!("b unreadable: {error:?}"))?
            .header_address()
            .unwrap();
        if a_addr != parent_addr {
            return Err("parent group address changed".into());
        }
        let live_links = if b_addr == parent_addr { 2 } else { 1 };
        let child_addr = resolve_child_addr(bytes, f.superblock())?;
        if child_addr != old_child_addr && child_addr != new_child_addr.get() {
            return Err(format!("unexpected child address {child_addr:#x}"));
        }
        let chunks = object_header::read_oh_chunks(
            &BytesSource::new(bytes),
            PhysicalAddress::new(parent_addr),
            AddressMap::from_effective_base(BaseAddress::ZERO),
            format_widths,
        )
        .map_err(|error| format!("parent chunks unreadable: {error:?}"))?;
        let stored = reference_count::reference_count_in_chunks(&chunks)
            .map_err(|error| format!("refcount unreadable: {error:?}"))?;
        if stored < live_links {
            return Err(format!(
                "stored refcount {stored} fell below live link count {live_links}"
            ));
        }
        if stored == 1 {
            if live_links != 1 {
                return Err("Stage 3d decrement occurred before Stage 3b unlink".into());
            }
            if child_addr != new_child_addr.get() {
                return Err(
                    "Stage 3d decrement reverted Stage 3b child relocation to old address".into(),
                );
            }
            saw_post_decrement = true;
        } else {
            saw_pre_decrement = true;
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_pre_decrement && saw_post_decrement);
}

fn append_compact_object_reference_dataset(image: &mut Image, target_addr: u64) -> u64 {
    let mut dataspace = vec![2u8, 1, 0, 1];
    dataspace.extend_from_slice(&1u64.to_le_bytes());
    let datatype = [0x17u8, 0, 0, 0, 8, 0, 0, 0];
    let mut layout = vec![3u8, 0, 8, 0];
    layout.extend_from_slice(&target_addr.to_le_bytes());
    let ds_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::DATASPACE, &dataspace))
        .message(Message::new(RecordType::DATATYPE, &datatype))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout))
        .build();
    image.append(&ds_bytes) as u64
}

#[rstest]
#[case::non_root_group(false)]
#[case::root_group(true)]
fn undersized_v2_relocation_repoints_existing_stored_object_references_before_reclamation(
    #[case] relocate_root: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("undersized_ref_{relocate_root}.h5"));
    let widths = Widths::new(8, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let (root_addr, old_target_addr, old_target_len, edit_path) = if relocate_root {
        let root_addr = image.append(&[0u8; 27]) as u64;
        let refs_addr = append_compact_object_reference_dataset(&mut image, root_addr);
        let root_bytes = v2_header::Header::new()
            .message(hard_link_message(OffsetWidth::Eight, "r", refs_addr))
            .build();
        assert_eq!(root_bytes.len(), 27, "root must be undersized (< 31 B)");
        image.place(root_addr as usize, &root_bytes);
        (root_addr, root_addr, 27u64, ObjectPathBuf::root())
    } else {
        let leaf_bytes = v2_header::Header::new()
            .message(group_info_message())
            .message(compact_link_info_message(LinkInfoWidth::Eight))
            .build();
        let leaf_addr = image.append(&leaf_bytes) as u64;
        let target_bytes = v2_header::Header::new()
            .message(hard_link_message(OffsetWidth::Eight, "s", leaf_addr))
            .build();
        assert_eq!(target_bytes.len(), 27, "target must be undersized (< 31 B)");
        let target_addr = image.append(&target_bytes) as u64;
        let refs_addr = append_compact_object_reference_dataset(&mut image, target_addr);
        let root_bytes = v2_header::Header::new()
            .message(group_info_message())
            .message(compact_link_info_message(LinkInfoWidth::Eight))
            .message(hard_link_message(OffsetWidth::Eight, "t", target_addr))
            .message(hard_link_message(OffsetWidth::Eight, "r", refs_addr))
            .build();
        assert!(root_bytes.len() >= 31, "root must be anchor-sized");
        let root_addr = image.append(&root_bytes) as u64;
        (root_addr, target_addr, 27u64, ObjectPathBuf::parse("t"))
    };

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    let base_bytes = image.build();
    fs::write(&path, &base_bytes).unwrap();

    let mut engine = open_rw_engine(&path);
    engine.set_sync_policy(SyncPolicy::Always);
    engine
        .set_group_attr(&edit_path, "tag", AttrValue::I32(19))
        .unwrap();
    assert!(matches!(
        engine.plan_fixed_header_edits().unwrap(),
        FixedEditRouting::FixedHeader(_)
    ));

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let new_target_addr = {
        let f = File::from_bytes(engine.image.disk_bytes().unwrap()).unwrap();
        let actual_target = if relocate_root {
            f.root().header_address().unwrap()
        } else {
            f.group("t").unwrap().header_address().unwrap()
        };
        assert_ne!(actual_target, old_target_addr);
        let deref = f.dataset("r").unwrap().dereference().unwrap();
        assert_eq!(deref.len(), 1);
        let Object::Group(ref_group) = &deref[0] else {
            panic!("expected Group from dereference, got {:?}", deref[0]);
        };
        assert_eq!(ref_group.header_address().unwrap(), actual_target);
        assert_eq!(
            ref_group.attrs().unwrap().get("tag"),
            Some(&AttrValue::I32(19))
        );
        PhysicalAddress::new(actual_target)
    };
    assert_sector_contained_and_anchor_sized(&engine, new_target_addr);
    let old_span = FileRange::new(PhysicalAddress::new(old_target_addr), old_target_len).unwrap();
    assert!(
        engine.space.reusable_sections().any(|section| {
            section.start().get() <= old_span.start().get()
                && section.end().get() >= old_span.end().get()
        }),
        "old undersized target chunk must be reclaimed"
    );
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut saw_old_ref = false;
    let mut saw_new_ref = false;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let deref = f
            .dataset("r")
            .map_err(|error| format!("r unreadable: {error:?}"))?
            .dereference()
            .map_err(|error| format!("dereference failed: {error:?}"))?;
        let [Object::Group(ref_group)] = deref.as_slice() else {
            return Err(format!("unexpected dereference result: {deref:?}"));
        };
        let addr = ref_group.header_address().unwrap();
        if addr == old_target_addr {
            saw_old_ref = true;
        } else if addr == new_target_addr.get() {
            if ref_group.attrs().unwrap().get("tag") != Some(&AttrValue::I32(19)) {
                return Err("repointed reference target missing staged attribute".into());
            }
            saw_new_ref = true;
        } else {
            return Err(format!("reference pointed to unexpected address {addr:#x}"));
        }
        Ok(())
    });
    assert!(report.is_clean(), "{report:?}");
    assert!(saw_old_ref && saw_new_ref);
}

const BTREE_V2_LINK_NAME_TYPE: u8 = 5;

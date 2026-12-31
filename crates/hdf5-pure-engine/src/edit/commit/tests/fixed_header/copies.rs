use alloc::sync::Arc;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use hdf5_pure_core::__private::FileRange;
#[cfg(feature = "deflate")]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::{
    AttrValue, CharacterSet, FileSpaceSettings, MaxExtent, MessageType, OffsetWidth,
    PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{
    Encode as _, FormatWidths, MessageFlags, ObjectHeaderContinuedChunkZero, ObjectHeaderPrefix,
    SymbolTableEntry, write,
};
use test_util::btree::v1 as btree_v1;
use test_util::disk_log::{self, DiskOp};
use test_util::image::Image;
use test_util::local_heap::Segment as LocalHeapSegment;
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::superblock::v0 as v0_superblock;
use test_util::symbol_table;
use test_util::widths::Widths;

use super::support;
use crate::edit::attributes::DenseAttrSet;
use crate::edit::copy::{CopyLink, CopyNode, CopyTreeBuilder};
use crate::edit::object_header::{self, OhRegion};
use crate::edit::staging::StagedOp;
use crate::edit::{self, AppendBuilder, WriteEngine};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{
    File, FileBuilder, FileLocking, Layout, LibVer, LinkPhaseChange, PersistedFreeSpacePolicy,
};

#[test]
fn same_file_copy_reproduces_layouts_vlen_dense_attrs_and_nested_subtrees_with_sector_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same_file_copy.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("compact")
        .with_data::<i32>(&[10, 20]);
    builder
        .create_dataset("contiguous")
        .with_data::<i64>(&[100, 200, 300, 400]);
    let chunked = builder
        .create_dataset("chunked")
        .with_data::<u32>(&[1, 2, 3, 4, 5, 6])
        .with_chunks(&[2]);
    #[cfg(feature = "deflate")]
    chunked.with_deflate(DeflateLevel::Six);
    #[cfg(not(feature = "deflate"))]
    let _ = chunked;
    builder
        .create_dataset("strings")
        .with_strings(&["alpha", "beta", "gamma"])
        .unwrap();
    let dense = builder
        .create_dataset("dense_attrs")
        .with_data::<i32>(&[7, 8]);
    for index in 0..10 {
        dense.set_attr(&format!("attr_{index:02}"), AttrValue::I32(index));
    }
    let mut tree = builder.create_group("tree");
    tree.set_attr("tag", AttrValue::I64(42));
    let mut sub = tree.create_group("sub");
    sub.create_dataset("leaf").with_data::<i32>(&[9, 8, 7]);
    tree.add_group(sub.finish());
    builder.add_group(tree.finish());
    let empty_group = builder.create_group("empty_group");
    builder.add_group(empty_group.finish());
    builder
        .create_dataset("sibling")
        .with_data::<u32>(&[99, 100]);
    let mut image = builder.finish().unwrap();
    let compact_payload: Vec<u8> = [10_i32, 20]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let compact_addr = {
        let opened = File::from_bytes(image.clone()).unwrap();
        opened.dataset("compact").unwrap().header_address().unwrap() as usize
    };
    v2_header::replace_message(
        &mut image,
        compact_addr,
        RecordType::DATA_LAYOUT,
        &test_util::data_layout::compact(&compact_payload),
    );
    fs::write(&path, &image).unwrap();

    let before_addrs = {
        let engine = open_engine_rw(&path);
        let file = File::open(&path).unwrap();
        let root_addr = PhysicalAddress::new(file.root().header_address().unwrap());
        let sibling_addr =
            PhysicalAddress::new(file.dataset("sibling").unwrap().header_address().unwrap());
        let sources: Vec<(&str, PhysicalAddress, u32)> = [
            "compact",
            "contiguous",
            "chunked",
            "strings",
            "dense_attrs",
            "tree",
            "tree/sub",
            "tree/sub/leaf",
            "empty_group",
        ]
        .into_iter()
        .map(|name| {
            let addr = if matches!(name, "tree" | "tree/sub" | "empty_group") {
                PhysicalAddress::new(file.group(name).unwrap().header_address().unwrap())
            } else {
                PhysicalAddress::new(file.dataset(name).unwrap().header_address().unwrap())
            };
            (name, addr, stored_reference_count(&engine, addr))
        })
        .collect();
        drop(file);
        drop(engine);
        (root_addr, sibling_addr, sources)
    };

    {
        let mut engine = open_engine_rw(&path);
        for (src, dst) in [
            ("compact", "compact_copy"),
            ("contiguous", "contiguous_copy"),
            ("chunked", "chunked_copy"),
            ("strings", "strings_copy"),
            ("dense_attrs", "dense_attrs_copy"),
            ("tree", "tree_copy"),
            ("empty_group", "empty_group_copy"),
        ] {
            engine
                .copy(
                    &ObjectPathBuf::parse(src).unwrap(),
                    &ObjectPathBuf::parse(dst).unwrap(),
                )
                .unwrap();
        }
        engine.commit().unwrap();

        let copied_addrs = {
            let file = File::open(&path).unwrap();
            let addrs = [
                ("compact_copy", false),
                ("contiguous_copy", false),
                ("chunked_copy", false),
                ("strings_copy", false),
                ("dense_attrs_copy", false),
                ("tree_copy", true),
                ("tree_copy/sub", true),
                ("tree_copy/sub/leaf", false),
                ("empty_group_copy", true),
            ]
            .into_iter()
            .map(|(name, is_group)| {
                let addr = if is_group {
                    PhysicalAddress::new(file.group(name).unwrap().header_address().unwrap())
                } else {
                    PhysicalAddress::new(file.dataset(name).unwrap().header_address().unwrap())
                };
                (name, addr)
            })
            .collect::<Vec<_>>();
            drop(file);
            addrs
        };

        for (name, addr) in &copied_addrs {
            assert_header_sector_and_continuation_ready(&engine, *addr);
            assert_eq!(stored_reference_count(&engine, *addr), 1, "{name}");
        }
        for (name, old_addr, old_rc) in &before_addrs.2 {
            assert_eq!(
                stored_reference_count(&engine, *old_addr),
                *old_rc,
                "{name}"
            );
        }
        drop(engine);

        let copied_empty_addr = copied_addrs
            .iter()
            .find(|(name, _)| *name == "empty_group_copy")
            .unwrap()
            .1;
        let copied_compact_addr = copied_addrs
            .iter()
            .find(|(name, _)| *name == "compact_copy")
            .unwrap()
            .1;

        let edit_file = crate::reader::test_util::open_rw(&path).unwrap();
        edit_file
            .group("empty_group_copy")
            .unwrap()
            .set_attr("added", AttrValue::I32(123))
            .unwrap();
        edit_file
            .dataset("compact_copy")
            .unwrap()
            .set_attr("added", AttrValue::I32(456))
            .unwrap();
        edit_file.commit().unwrap();
        assert_eq!(
            PhysicalAddress::new(
                edit_file
                    .group("empty_group_copy")
                    .unwrap()
                    .header_address()
                    .unwrap()
            ),
            copied_empty_addr
        );
        assert_eq!(
            PhysicalAddress::new(
                edit_file
                    .dataset("compact_copy")
                    .unwrap()
                    .header_address()
                    .unwrap()
            ),
            copied_compact_addr
        );
        edit_file.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    assert_eq!(
        PhysicalAddress::new(file.root().header_address().unwrap()),
        before_addrs.0
    );
    assert_eq!(
        PhysicalAddress::new(file.dataset("sibling").unwrap().header_address().unwrap()),
        before_addrs.1
    );
    for (name, old_addr, _) in &before_addrs.2 {
        let current = if matches!(*name, "tree" | "tree/sub" | "empty_group") {
            PhysicalAddress::new(file.group(name).unwrap().header_address().unwrap())
        } else {
            PhysicalAddress::new(file.dataset(name).unwrap().header_address().unwrap())
        };
        assert_eq!(current, *old_addr, "source {name} header moved");
    }

    assert_eq!(
        file.dataset("compact_copy").unwrap().read::<i32>().unwrap(),
        [10, 20]
    );
    assert!(matches!(
        file.dataset("compact_copy").unwrap().layout().unwrap(),
        Layout::Compact { .. }
    ));
    assert_eq!(
        file.dataset("contiguous_copy")
            .unwrap()
            .read::<i64>()
            .unwrap(),
        [100, 200, 300, 400]
    );
    assert_eq!(
        file.dataset("chunked_copy").unwrap().read::<u32>().unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        file.dataset("strings_copy").unwrap().read_string().unwrap(),
        ["alpha", "beta", "gamma"]
    );
    let copied_dense_attrs = file.dataset("dense_attrs_copy").unwrap().attrs().unwrap();
    assert_eq!(copied_dense_attrs.len(), 10);
    for index in 0..10 {
        assert_eq!(
            copied_dense_attrs[&format!("attr_{index:02}")],
            AttrValue::I32(index)
        );
    }
    assert_eq!(
        file.group("tree_copy").unwrap().attrs().unwrap()["tag"],
        AttrValue::I64(42)
    );
    assert_eq!(
        file.dataset("tree_copy/sub/leaf")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [9, 8, 7]
    );
    assert_eq!(
        file.group("empty_group_copy").unwrap().attrs().unwrap()["added"],
        AttrValue::I32(123)
    );
    assert_eq!(
        file.dataset("compact_copy").unwrap().attrs().unwrap()["added"],
        AttrValue::I32(456)
    );
    file.close().unwrap();
}

#[test]
fn copy_preserves_external_alias_counts_and_internal_hard_link_sharing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hard_links.h5");

    let mut image = Image::new();
    let widths = Widths::new(8, 8);
    let sb_len = test_util::superblock::v2::Superblock::new(widths)
        .build()
        .len();
    image.append(&vec![0u8; sb_len]);

    let dt_body = test_util::datatype::f64_le();
    let ds_body = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::NONE,
        test_util::dataspace::Kind::SIMPLE,
        &[2],
        None,
    );
    let payload: Vec<u8> = [11.0_f64, 22.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let compact_body = test_util::data_layout::compact(&payload);
    let shared_ds_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_body))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &compact_body))
        .message(Message::reference_count(2))
        .build();
    let shared_ds_addr = image.append_aligned(&shared_ds_header, 512) as u64;

    let link_info = test_util::link_info::Body::new(
        test_util::link_info::Width::Eight,
        None,
        None,
        None,
        test_util::link_info::CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let group_info = [0u8, 0];
    let link_in_tree = write::Link::hard(
        OffsetWidth::Eight,
        "shared",
        RelativeAddress::new(shared_ds_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let tree_header = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &group_info))
        .message(Message::new(RecordType::LINK, &link_in_tree))
        .build();
    let tree_addr = image.append_aligned(&tree_header, 512) as u64;

    let link_tree = write::Link::hard(
        OffsetWidth::Eight,
        "tree",
        RelativeAddress::new(tree_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let link_ext = write::Link::hard(
        OffsetWidth::Eight,
        "external_alias",
        RelativeAddress::new(shared_ds_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let root_header = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &group_info))
        .message(Message::new(RecordType::LINK, &link_tree))
        .message(Message::new(RecordType::LINK, &link_ext))
        .build();
    let root_addr = image.append_aligned(&root_header, 512) as u64;

    let sb = test_util::superblock::v2::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.as_bytes()).unwrap();

    let mut engine = open_engine_rw(&path);
    engine
        .copy(
            &ObjectPathBuf::parse("tree").unwrap(),
            &ObjectPathBuf::parse("tree_copy").unwrap(),
        )
        .unwrap();
    engine.commit().unwrap();

    assert_eq!(
        stored_reference_count(&engine, PhysicalAddress::new(shared_ds_addr)),
        2
    );
    let copied_shared_addr = {
        let file = File::open(&path).unwrap();
        let addr = PhysicalAddress::new(
            file.dataset("tree_copy/shared")
                .unwrap()
                .header_address()
                .unwrap(),
        );
        assert_ne!(addr.get(), shared_ds_addr);
        assert_eq!(
            file.dataset("tree_copy/shared")
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [11.0, 22.0]
        );
        assert_eq!(
            file.dataset("external_alias")
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [11.0, 22.0]
        );
        file.close().unwrap();
        addr
    };
    assert_eq!(stored_reference_count(&engine, copied_shared_addr), 1);
    assert_header_sector_and_continuation_ready(&engine, copied_shared_addr);

    let mut diamond_builder = CopyTreeBuilder::default();
    let leaf_region = WriteEngine::gather_oh_messages(
        &engine.image(),
        PhysicalAddress::new(shared_ds_addr),
        engine.context.address_map(),
        engine.context.widths(),
    )
    .unwrap();
    let leaf_id = diamond_builder.push(CopyNode::DatasetVerbatim {
        region: leaf_region,
        dense_attrs: DenseAttrSet::default(),
    });
    let mut diamond_root_region = OhRegion::empty(
        FormatWidths::EIGHT,
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    diamond_root_region
        .push_raw_record(MessageType::LINK_INFO, MessageFlags::NONE, 0, &link_info)
        .unwrap();
    diamond_root_region
        .push_raw_record(MessageType::GROUP_INFO, MessageFlags::NONE, 0, &group_info)
        .unwrap();
    let link_a_body = write::Link::hard(
        OffsetWidth::Eight,
        "link_a",
        RelativeAddress::ZERO,
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    diamond_root_region
        .push_raw_record(MessageType::LINK, MessageFlags::NONE, 0, &link_a_body)
        .unwrap();
    let link_a_off = diamond_root_region.len() - 8;
    let link_b_body = write::Link::hard(
        OffsetWidth::Eight,
        "link_b",
        RelativeAddress::ZERO,
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    diamond_root_region
        .push_raw_record(MessageType::LINK, MessageFlags::NONE, 0, &link_b_body)
        .unwrap();
    let link_b_off = diamond_root_region.len() - 8;
    let diamond_tree = diamond_builder.finish(CopyNode::Group {
        region: diamond_root_region,
        links: vec![
            CopyLink {
                addr_off: link_a_off,
                target: leaf_id,
            },
            CopyLink {
                addr_off: link_b_off,
                target: leaf_id,
            },
        ],
        dense_attrs: DenseAttrSet::default(),
    });
    engine.staged.push(StagedOp::CopyObjectFrom(
        ObjectPathBuf::parse("diamond").unwrap(),
        diamond_tree,
    ));
    engine.commit().unwrap();

    let (a_addr, b_addr) = {
        let file = File::open(&path).unwrap();
        let a = PhysicalAddress::new(
            file.dataset("diamond/link_a")
                .unwrap()
                .header_address()
                .unwrap(),
        );
        let b = PhysicalAddress::new(
            file.dataset("diamond/link_b")
                .unwrap()
                .header_address()
                .unwrap(),
        );
        assert_eq!(
            file.dataset("diamond/link_a")
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [11.0, 22.0]
        );
        assert_eq!(
            file.dataset("diamond/link_b")
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [11.0, 22.0]
        );
        file.close().unwrap();
        (a, b)
    };
    assert_eq!(a_addr, b_addr);
    assert_eq!(stored_reference_count(&engine, a_addr), 2);
    assert_header_sector_and_continuation_ready(&engine, a_addr);

    let before_repeated = fs::read(&path).unwrap();
    disk_log::start();
    engine
        .copy(
            &ObjectPathBuf::parse("diamond").unwrap(),
            &ObjectPathBuf::parse("diamond_again").unwrap(),
        )
        .unwrap();
    let err = engine.commit().unwrap_err();
    let recording = disk_log::finish();
    assert!(
        matches!(err, Error::EditUnsupported(reason) if reason == edit::copy::COPY_REPEATED_OBJECT),
        "{err:?}"
    );
    assert_recording_has_no_writes(&recording);
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before_repeated);
}

#[test]
fn same_file_copy_into_compact_dense_v1_symbol_table_and_new_parents() {
    let dir = tempfile::tempdir().unwrap();

    let dense_path = dir.path().join("dense_and_new_parent.h5");
    {
        let mut builder = FileBuilder::new();
        builder.with_libver_bounds(LibVer::V110, LibVer::V114);
        builder
            .create_dataset("source_ds")
            .with_data::<i32>(&[71, 72, 73]);
        let mut dense_parent = builder.create_group("dense_parent");
        dense_parent.with_link_phase_change(
            LinkPhaseChange::builder()
                .max_compact::<4>()
                .min_dense::<2>()
                .build(),
        );
        for index in 0..6 {
            dense_parent
                .create_dataset(&format!("sib_{index:02}"))
                .with_data::<i32>(&[index]);
        }
        builder.add_group(dense_parent.finish());
        let mut compact_parent = builder.create_group("compact_parent");
        compact_parent.create_dataset("keep").with_data::<i32>(&[1]);
        builder.add_group(compact_parent.finish());
        builder.write(&dense_path).unwrap();
    }

    let (dense_parent_addr, compact_parent_addr, sibling_addrs) = {
        let file = File::open(&dense_path).unwrap();
        let dense_addr = PhysicalAddress::new(
            file.group("dense_parent")
                .unwrap()
                .header_address()
                .unwrap(),
        );
        let compact_addr = PhysicalAddress::new(
            file.group("compact_parent")
                .unwrap()
                .header_address()
                .unwrap(),
        );
        let siblings = (0..6)
            .map(|index| {
                PhysicalAddress::new(
                    file.dataset(&format!("dense_parent/sib_{index:02}"))
                        .unwrap()
                        .header_address()
                        .unwrap(),
                )
            })
            .collect::<Vec<_>>();
        file.close().unwrap();
        (dense_addr, compact_addr, siblings)
    };

    let reads = Arc::new(Mutex::new(Vec::<FileRange>::new()));
    {
        let mut engine = edit::open_observed_engine(&dense_path, Arc::clone(&reads));
        engine
            .copy(
                &ObjectPathBuf::parse("source_ds").unwrap(),
                &ObjectPathBuf::parse("dense_parent/copied_dense").unwrap(),
            )
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("source_ds").unwrap(),
                &ObjectPathBuf::parse("compact_parent/copied_compact").unwrap(),
            )
            .unwrap();
        engine
            .create_group(&ObjectPathBuf::parse("fresh_parent").unwrap())
            .unwrap();
        engine
            .create_group(&ObjectPathBuf::parse("fresh_parent/nested").unwrap())
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("source_ds").unwrap(),
                &ObjectPathBuf::parse("fresh_parent/nested/copied_new").unwrap(),
            )
            .unwrap();
        reads.lock().unwrap().clear();
        engine.commit().unwrap();
        let recorded_reads = core::mem::take(&mut *reads.lock().unwrap());
        for &sib in &sibling_addrs {
            let sig = FileRange::new(sib, 4).unwrap();
            assert!(
                recorded_reads.iter().all(|read| !read.overlaps(sig)),
                "dense copy parent commit read untouched sibling header {sig:?}"
            );
        }
        drop(engine);
    }

    let file = File::open(&dense_path).unwrap();
    assert_eq!(
        PhysicalAddress::new(
            file.group("dense_parent")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        dense_parent_addr
    );
    assert_eq!(
        PhysicalAddress::new(
            file.group("compact_parent")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        compact_parent_addr
    );
    for path_str in [
        "dense_parent/copied_dense",
        "compact_parent/copied_compact",
        "fresh_parent/nested/copied_new",
    ] {
        assert_eq!(
            file.dataset(path_str).unwrap().read::<i32>().unwrap(),
            [71, 72, 73]
        );
    }
    file.close().unwrap();

    let sym_path = dir.path().join("v1_and_symbol_table_parent.h5");
    let (v1_parent_addr, sym_parent_addr, snod_tail_range) =
        build_v1_and_symbol_table_parent_fixture(&sym_path);

    {
        let mut engine = open_engine_rw(&sym_path);
        engine
            .copy(
                &ObjectPathBuf::parse("v2_src").unwrap(),
                &ObjectPathBuf::parse("v1_parent/copied_in_v1").unwrap(),
            )
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("v2_src").unwrap(),
                &ObjectPathBuf::parse("sym_parent/copied_in_sym").unwrap(),
            )
            .unwrap();
        engine.commit().unwrap();
        drop(engine);
    }

    let bytes_after = fs::read(&sym_path).unwrap();
    let tail_start = snod_tail_range.start().get() as usize;
    assert_eq!(
        &bytes_after[tail_start..tail_start + SymbolTableEntry::TAIL_LEN],
        &[0u8; SymbolTableEntry::TAIL_LEN]
    );
    let file = File::open(&sym_path).unwrap();
    assert_eq!(
        PhysicalAddress::new(file.group("v1_parent").unwrap().header_address().unwrap()),
        v1_parent_addr
    );
    assert_eq!(
        PhysicalAddress::new(file.group("sym_parent").unwrap().header_address().unwrap()),
        sym_parent_addr
    );
    assert_eq!(
        file.dataset("v1_parent/copied_in_v1")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [5.0, 6.0, 7.0]
    );
    assert_eq!(
        file.dataset("sym_parent/copied_in_sym")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [5.0, 6.0, 7.0]
    );
    assert_eq!(
        file.dataset("sym_parent/existing")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [5.0, 6.0, 7.0]
    );
    file.close().unwrap();
}

#[test]
fn same_file_copy_with_committed_datatype_updates_reference_count_in_stage_3a() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed_dt_copy.h5");
    let dt_addr = build_committed_datatype_fixture(&path);

    {
        let mut engine = open_engine_rw(&path);
        assert_eq!(stored_reference_count(&engine, dt_addr), 2);
        engine
            .copy(
                &ObjectPathBuf::parse("source").unwrap(),
                &ObjectPathBuf::parse("copy_one").unwrap(),
            )
            .unwrap();
        engine.commit().unwrap();
        assert_eq!(stored_reference_count(&engine, dt_addr), 3);

        engine
            .copy(
                &ObjectPathBuf::parse("source").unwrap(),
                &ObjectPathBuf::parse("copy_two").unwrap(),
            )
            .unwrap();
        engine
            .delete(&ObjectPathBuf::parse("type").unwrap())
            .unwrap();
        engine.commit().unwrap();
        assert_eq!(stored_reference_count(&engine, dt_addr), 3);
        drop(engine);
    }

    let file = File::open(&path).unwrap();
    assert!(file.root().named_datatypes().unwrap().is_empty());
    for name in ["source", "copy_one", "copy_two"] {
        assert_eq!(file.dataset(name).unwrap().read::<f64>().unwrap(), [17.5]);
    }
    file.close().unwrap();
}

#[test]
fn same_commit_path_replacement_with_copy_publishes_atomically_and_reclaims_or_decrements() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_copy.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder
        .create_dataset("src")
        .with_data::<i32>(&[101, 102, 103, 104]);
    builder
        .create_dataset("target")
        .with_data::<i32>(&vec![7; 256]);
    builder.write(&path).unwrap();

    let old_target_data = support::dataset_data_range(&path, "target");
    let base_bytes = fs::read(&path).unwrap();

    disk_log::start();
    {
        let mut engine = open_engine_rw(&path);
        engine
            .delete(&ObjectPathBuf::parse("target").unwrap())
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("src").unwrap(),
                &ObjectPathBuf::parse("target").unwrap(),
            )
            .unwrap();
        engine.commit().unwrap();
        let free = engine.reusable_free_sections().unwrap();
        assert!(
            free.sections().iter().any(|section| {
                section.address() <= old_target_data.start()
                    && old_target_data.end() <= section.end_address()
            }),
            "replaced target data {old_target_data:?} was not reclaimed in {free:?}"
        );
        drop(engine);
    }
    let recording = disk_log::finish();

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let opened =
            File::from_bytes(state.bytes().to_vec()).map_err(|e| format!("open: {e:?}"))?;
        let values = opened
            .dataset("target")
            .map_err(|e| format!("target must never be absent: {e:?}"))?
            .read::<i32>()
            .map_err(|e| format!("read target: {e:?}"))?;
        if values == vec![7; 256] || values == vec![101, 102, 103, 104] {
            Ok(())
        } else {
            Err(format!("unexpected replaced target values: {values:?}"))
        }
    });
    report.assert_clean("fixed-header-copy-path-replacement");

    let shared_path = dir.path().join("replace_shared_target.h5");
    let shared_addr = build_shared_target_for_replacement_fixture(&shared_path);
    {
        let mut engine = open_engine_rw(&shared_path);
        assert_eq!(stored_reference_count(&engine, shared_addr), 2);
        engine
            .delete(&ObjectPathBuf::parse("target").unwrap())
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("src").unwrap(),
                &ObjectPathBuf::parse("target").unwrap(),
            )
            .unwrap();
        engine.commit().unwrap();
        assert_eq!(stored_reference_count(&engine, shared_addr), 1);
        drop(engine);
    }
    let file = File::open(&shared_path).unwrap();
    assert_eq!(
        file.dataset("target").unwrap().read::<f64>().unwrap(),
        [88.0, 99.0]
    );
    assert_eq!(
        file.dataset("alias").unwrap().read::<f64>().unwrap(),
        [11.0, 22.0]
    );
    assert_eq!(
        PhysicalAddress::new(file.dataset("alias").unwrap().header_address().unwrap()),
        shared_addr
    );
    file.close().unwrap();
}

#[test]
fn same_file_copy_combines_with_edits_writes_appends_creations_and_deletions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("combined_copy.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("editable")
        .with_data::<i32>(&[1, 2, 3, 4])
        .set_attr("ver", AttrValue::I32(1));
    builder
        .create_dataset("extensible")
        .with_data::<i32>(&[10, 20])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("moveme")
        .with_strings(&["first", "second"])
        .unwrap();
    builder.write(&path).unwrap();

    let editable_addr = support::dataset_header_address(&path, "editable");
    let extensible_addr = support::dataset_header_address(&path, "extensible");

    {
        let mut engine = open_engine_rw(&path);
        engine
            .copy(
                &ObjectPathBuf::parse("editable").unwrap(),
                &ObjectPathBuf::parse("editable_snapshot").unwrap(),
            )
            .unwrap();
        engine
            .set_dataset_attr(
                &ObjectPathBuf::parse("editable").unwrap(),
                "ver",
                AttrValue::I32(2),
            )
            .unwrap();
        let mut overwrite = DatasetBuilder::new("");
        overwrite.with_data::<i32>(&[9, 8, 7, 6]);
        engine
            .stage_dataset_write(&ObjectPathBuf::parse("editable").unwrap(), overwrite)
            .unwrap();

        engine
            .copy(
                &ObjectPathBuf::parse("extensible").unwrap(),
                &ObjectPathBuf::parse("extensible_snapshot").unwrap(),
            )
            .unwrap();
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[30, 40]);
        engine
            .stage_dataset_append(&ObjectPathBuf::parse("extensible").unwrap(), append)
            .unwrap();

        engine
            .copy(
                &ObjectPathBuf::parse("moveme").unwrap(),
                &ObjectPathBuf::parse("moved").unwrap(),
            )
            .unwrap();
        engine
            .delete(&ObjectPathBuf::parse("moveme").unwrap())
            .unwrap();

        engine.commit().unwrap();
        drop(engine);
    }

    let file = File::open(&path).unwrap();
    assert_eq!(
        PhysicalAddress::new(file.dataset("editable").unwrap().header_address().unwrap()),
        editable_addr
    );
    assert_eq!(
        PhysicalAddress::new(
            file.dataset("extensible")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        extensible_addr
    );
    assert_eq!(
        file.dataset("editable").unwrap().read::<i32>().unwrap(),
        [9, 8, 7, 6]
    );
    assert_eq!(
        file.dataset("editable").unwrap().attrs().unwrap()["ver"],
        AttrValue::I32(2)
    );
    assert_eq!(
        file.dataset("editable_snapshot")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        file.dataset("editable_snapshot").unwrap().attrs().unwrap()["ver"],
        AttrValue::I32(1)
    );
    assert_eq!(
        file.dataset("extensible").unwrap().read::<i32>().unwrap(),
        [10, 20, 30, 40]
    );
    assert_eq!(
        file.dataset("extensible_snapshot")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [10, 20]
    );
    assert_eq!(
        file.dataset("moved").unwrap().read_string().unwrap(),
        ["first", "second"]
    );
    assert!(matches!(
        file.dataset("moveme").unwrap_err(),
        Error::Format(FormatError::PathNotFound(_))
    ));
    file.close().unwrap();
}

#[test]
fn phase_zero_copy_rejections_perform_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rejections.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let mut g = builder.create_group("g");
    g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
    builder.add_group(g.finish());
    builder.create_dataset("slot").with_data::<i32>(&[4, 5]);
    builder
        .create_dataset("refs")
        .with_path_references(&["g/inner"]);
    builder.write(&path).unwrap();

    let assert_zero_write_rejection = |setup: &dyn Fn(&mut WriteEngine), expected: &str| {
        let before = fs::read(&path).unwrap();
        let mut engine = open_engine_rw(&path);
        setup(&mut engine);
        disk_log::start();
        let err = engine.commit().unwrap_err();
        let recording = disk_log::finish();
        assert!(
            matches!(err, Error::EditUnsupported(reason) if reason == expected),
            "expected {expected:?}, got {err:?}"
        );
        assert_recording_has_no_writes(&recording);
        drop(engine);
        assert_eq!(fs::read(&path).unwrap(), before);
    };

    assert_zero_write_rejection(
        &|engine| {
            engine
                .copy(
                    &ObjectPathBuf::root(),
                    &ObjectPathBuf::parse("dup").unwrap(),
                )
                .unwrap();
        },
        "cannot copy the root group",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine
                .copy(
                    &ObjectPathBuf::parse("slot").unwrap(),
                    &ObjectPathBuf::root(),
                )
                .unwrap();
        },
        "copy destination path is empty",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine
                .copy(
                    &ObjectPathBuf::parse("g").unwrap(),
                    &ObjectPathBuf::parse("g/inside").unwrap(),
                )
                .unwrap();
        },
        "cannot copy an object into itself or its own subtree",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine
                .copy(
                    &ObjectPathBuf::parse("slot").unwrap(),
                    &ObjectPathBuf::parse("dup").unwrap(),
                )
                .unwrap();
            engine
                .copy(
                    &ObjectPathBuf::parse("slot").unwrap(),
                    &ObjectPathBuf::parse("dup").unwrap(),
                )
                .unwrap();
        },
        "a link with this name already exists in the target group",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine
                .delete(&ObjectPathBuf::parse("slot").unwrap())
                .unwrap();
            let mut replacement = DatasetBuilder::new("slot");
            replacement.with_data::<i32>(&[9, 9]);
            engine
                .stage_created_dataset(&ObjectPathBuf::parse("slot").unwrap(), replacement)
                .unwrap();
            engine
                .copy(
                    &ObjectPathBuf::parse("slot").unwrap(),
                    &ObjectPathBuf::parse("backup").unwrap(),
                )
                .unwrap();
        },
        "a copy in this commit reads from a path the same commit replaces\nHINT: use separate commits",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
            engine
                .copy(
                    &ObjectPathBuf::parse("slot").unwrap(),
                    &ObjectPathBuf::parse("g/child").unwrap(),
                )
                .unwrap();
        },
        "a deletion overlaps an addition in the same commit\nHINT: replace the path instead, or use separate commits",
    );
    assert_zero_write_rejection(
        &|engine| {
            engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
            engine
                .copy(
                    &ObjectPathBuf::parse("refs").unwrap(),
                    &ObjectPathBuf::parse("refs_copy").unwrap(),
                )
                .unwrap();
        },
        "a reference this commit writes holds the address of an object this commit deletes, or of one under it; the reference would be left pointing at storage the delete can reclaim",
    );

    let libver_path = dir.path().join("libver_reject.h5");
    let mut lb = FileBuilder::new();
    lb.with_libver_bounds(LibVer::V110, LibVer::V114);
    lb.create_dataset("values")
        .with_data::<u8>(&[1, 2, 3, 4])
        .with_chunks(&[2]);
    lb.write(&libver_path).unwrap();
    let before_lb = fs::read(&libver_path).unwrap();
    {
        let mut engine = open_engine_rw(&libver_path);
        engine
            .set_libver_bounds(Some((LibVer::V18, LibVer::V18)))
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("values").unwrap(),
                &ObjectPathBuf::parse("copied").unwrap(),
            )
            .unwrap();
        disk_log::start();
        let err = engine.commit().unwrap_err();
        let recording = disk_log::finish();
        assert!(
            matches!(
                err,
                Error::Format(FormatError::LibverTooOldForContent { .. })
            ),
            "{err:?}"
        );
        assert_recording_has_no_writes(&recording);
        drop(engine);
    }
    assert_eq!(fs::read(&libver_path).unwrap(), before_lb);

    let reloc_path = dir.path().join("reloc_ref_reject.h5");
    build_undersized_group_ref_fixture(&reloc_path);
    let before_reloc = fs::read(&reloc_path).unwrap();
    {
        let mut engine = open_engine_rw(&reloc_path);
        engine
            .set_dataset_attr(
                &ObjectPathBuf::parse("tiny").unwrap(),
                "a",
                AttrValue::I32(99),
            )
            .unwrap();
        engine
            .copy(
                &ObjectPathBuf::parse("refs").unwrap(),
                &ObjectPathBuf::parse("refs_copy").unwrap(),
            )
            .unwrap();
        disk_log::start();
        let err = engine.commit().unwrap_err();
        let recording = disk_log::finish();
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "a reference this commit writes holds the pre-commit address of an object this \
                     commit rewrites elsewhere\n\
                     HINT: refer to the target by its path, or use separate commits"
                )
            ),
            "{err:?}"
        );
        assert_recording_has_no_writes(&recording);
        drop(engine);
    }
    assert_eq!(fs::read(&reloc_path).unwrap(), before_reloc);
}

#[test]
fn power_loss_and_torn_write_replay_across_same_file_and_cross_file_copies() {
    let dir = tempfile::tempdir().unwrap();
    let same_path = dir.path().join("power_loss_same.h5");
    let source_path = dir.path().join("power_loss_source.h5");
    let cross_path = dir.path().join("power_loss_cross.h5");

    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("orig")
        .with_data::<i32>(&[10, 20, 30, 40]);
    let bytes = builder.finish().unwrap();
    fs::write(&same_path, &bytes).unwrap();
    fs::write(&source_path, &bytes).unwrap();

    let mut dst_builder = FileBuilder::new();
    dst_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    dst_builder.create_dataset("keep").with_data::<i32>(&[1, 2]);
    dst_builder.write(&cross_path).unwrap();

    let same_base = fs::read(&same_path).unwrap();
    disk_log::start();
    {
        let mut engine = open_engine_rw(&same_path);
        engine
            .copy(
                &ObjectPathBuf::parse("orig").unwrap(),
                &ObjectPathBuf::parse("copied").unwrap(),
            )
            .unwrap();
        engine.commit().unwrap();
        drop(engine);
    }
    let same_recording = disk_log::finish();
    let same_trace = PowerLossTrace::parse(same_base, &same_recording).unwrap();
    same_trace
        .check_states(&PowerLossConfig::default(), |state| {
            let file =
                File::from_bytes(state.bytes().to_vec()).map_err(|e| format!("open: {e:?}"))?;
            let orig = file
                .dataset("orig")
                .map_err(|e| format!("orig: {e:?}"))?
                .read::<i32>()
                .map_err(|e| format!("read orig: {e:?}"))?;
            if orig != [10, 20, 30, 40] {
                return Err(format!("orig corrupted: {orig:?}"));
            }
            match file.dataset("copied") {
                Ok(ds) => {
                    let vals = ds
                        .read::<i32>()
                        .map_err(|e| format!("read copied: {e:?}"))?;
                    if vals != [10, 20, 30, 40] {
                        return Err(format!("copied corrupted: {vals:?}"));
                    }
                }
                Err(Error::Format(FormatError::PathNotFound(_))) => {}
                Err(other) => return Err(format!("unexpected copied error: {other:?}")),
            }
            Ok(())
        })
        .assert_clean("fixed-header-same-file-copy");

    let cross_base = fs::read(&cross_path).unwrap();
    let keep_addr = support::dataset_header_address(&cross_path, "keep");
    let root_addr = {
        let file = File::open(&cross_path).unwrap();
        let addr = PhysicalAddress::new(file.root().header_address().unwrap());
        file.close().unwrap();
        addr
    };
    disk_log::start();
    {
        let source = File::open(&source_path).unwrap();
        let dst = File::open_rw(&cross_path).unwrap();
        dst.root().create_group("imported_dir").unwrap();
        dst.copy_from(&source, "orig", "imported_dir/copied")
            .unwrap();
        source.close().unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }
    let cross_recording = disk_log::finish();
    let cross_trace = PowerLossTrace::parse(cross_base, &cross_recording).unwrap();
    cross_trace
        .check_states(&PowerLossConfig::default(), |state| {
            let file =
                File::from_bytes(state.bytes().to_vec()).map_err(|e| format!("open: {e:?}"))?;
            let keep = file
                .dataset("keep")
                .map_err(|e| format!("keep: {e:?}"))?
                .read::<i32>()
                .map_err(|e| format!("read keep: {e:?}"))?;
            if keep != [1, 2] {
                return Err(format!("keep corrupted: {keep:?}"));
            }
            match file.dataset("imported_dir/copied") {
                Ok(ds) => {
                    let vals = ds
                        .read::<i32>()
                        .map_err(|e| format!("read copied: {e:?}"))?;
                    if vals != [10, 20, 30, 40] {
                        return Err(format!("copied corrupted: {vals:?}"));
                    }
                }
                Err(Error::Format(FormatError::PathNotFound(_))) => {}
                Err(other) => return Err(format!("unexpected imported error: {other:?}")),
            }
            Ok(())
        })
        .assert_clean("fixed-header-cross-file-copy");

    let final_file = File::open(&cross_path).unwrap();
    assert_eq!(
        PhysicalAddress::new(final_file.root().header_address().unwrap()),
        root_addr
    );
    assert_eq!(
        PhysicalAddress::new(
            final_file
                .dataset("keep")
                .unwrap()
                .header_address()
                .unwrap()
        ),
        keep_addr
    );
    assert_eq!(
        final_file
            .dataset("imported_dir/copied")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [10, 20, 30, 40]
    );
    final_file.close().unwrap();
}

fn build_v1_and_symbol_table_parent_fixture(
    path: &Path,
) -> (PhysicalAddress, PhysicalAddress, FileRange) {
    let widths = Widths::new(8, 8);
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let dt_body = test_util::datatype::f64_le();
    let ds_body = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::NONE,
        test_util::dataspace::Kind::SIMPLE,
        &[3],
        None,
    );
    let payload: Vec<u8> = [5.0_f64, 6.0, 7.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let layout_body = test_util::data_layout::compact(&payload);
    let v2_ds_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_body))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout_body))
        .build();
    let v2_src_addr = image.append_aligned(&v2_ds_header, 512) as u64;
    let existing_ds_addr = image.append_aligned(&v2_ds_header, 512) as u64;

    let mut child_heap = LocalHeapSegment::of_names(0, &["", "existing"]);
    child_heap
        .bytes
        .resize(child_heap.bytes.len().next_multiple_of(8), 0);
    let child_heap_data_addr = image.append_aligned(&child_heap.bytes, 8) as u64;
    child_heap.at = child_heap_data_addr;
    let child_heap_addr = image.append_aligned(&child_heap.header(widths), 8) as u64;
    let child_snod = symbol_table::node(
        &[symbol_table::Entry::new(
            child_heap.offset_of(1),
            existing_ds_addr,
        )],
        widths,
    );
    let child_snod_addr = image.append_aligned(&child_snod, 8) as u64;
    let child_btree = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, child_heap.offset_of(1)],
        &[child_snod_addr],
        widths,
    );
    let child_btree_addr = image.append_aligned(&child_btree, 8) as u64;
    let mut child_stab = Vec::with_capacity(16);
    child_stab.extend_from_slice(&child_btree_addr.to_le_bytes());
    child_stab.extend_from_slice(&child_heap_addr.to_le_bytes());
    let sym_parent_header = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &child_stab))
        .message(Message::new(RecordType::NIL, &[0u8; 32]))
        .build();
    let sym_parent_addr = image.append_aligned(&sym_parent_header, 512) as u64;

    let mut link_info = test_util::link_info::Body::new(
        test_util::link_info::Width::Eight,
        None,
        None,
        None,
        test_util::link_info::CreationIndex::Absent,
    )
    .unwrap()
    .build();
    link_info.resize(link_info.len().next_multiple_of(8), 0);
    let v1_parent_header = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &[0u8; 8]))
        .message(Message::new(RecordType::NIL, &[0u8; 64]))
        .build();
    let v1_parent_addr = image.append_aligned(&v1_parent_header, 512) as u64;

    let mut root_heap = LocalHeapSegment::of_names(0, &["", "sym_parent", "v1_parent", "v2_src"]);
    root_heap
        .bytes
        .resize(root_heap.bytes.len().next_multiple_of(8), 0);
    let root_heap_data_addr = image.append_aligned(&root_heap.bytes, 8) as u64;
    root_heap.at = root_heap_data_addr;
    let root_heap_addr = image.append_aligned(&root_heap.header(widths), 8) as u64;

    let mut sym_entry = symbol_table::Entry::new(root_heap.offset_of(1), sym_parent_addr);
    sym_entry.cache_type = 1;
    sym_entry.scratch_pad.copy_from_slice(&child_stab);
    let v1_entry = symbol_table::Entry::new(root_heap.offset_of(2), v1_parent_addr);
    let src_entry = symbol_table::Entry::new(root_heap.offset_of(3), v2_src_addr);
    let root_snod = symbol_table::node(&[sym_entry, v1_entry, src_entry], widths);
    let root_snod_addr = image.append_aligned(&root_snod, 512) as u64;
    let snod_tail_offset = root_snod_addr
        + symbol_table::NODE_PREFIX as u64
        + symbol_table::Entry::cache_type_at(widths) as u64;
    let snod_tail_range = FileRange::new(
        PhysicalAddress::new(snod_tail_offset),
        SymbolTableEntry::TAIL_LEN as u64,
    )
    .unwrap();
    let root_btree = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, root_heap.offset_of(3)],
        &[root_snod_addr],
        widths,
    );
    let root_btree_addr = image.append_aligned(&root_btree, 8) as u64;
    let mut root_stab = Vec::with_capacity(16);
    root_stab.extend_from_slice(&root_btree_addr.to_le_bytes());
    root_stab.extend_from_slice(&root_heap_addr.to_le_bytes());
    let root_header = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &root_stab))
        .message(Message::new(RecordType::NIL, &[0u8; 32]))
        .build();
    let root_addr = image.append_aligned(&root_header, 512) as u64;

    let sb = v0_superblock::Superblock::new(widths)
        .root_group(0, root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &sb);
    fs::write(path, image.as_bytes()).unwrap();
    (
        PhysicalAddress::new(v1_parent_addr),
        PhysicalAddress::new(sym_parent_addr),
        snod_tail_range,
    )
}

fn build_committed_datatype_fixture(path: &Path) -> PhysicalAddress {
    let widths = Widths::new(8, 8);
    let mut image = Image::new();
    let sb_len = test_util::superblock::v2::Superblock::new(widths)
        .build()
        .len();
    image.append(&vec![0u8; sb_len]);

    let f64_dt = test_util::datatype::f64_le();
    let dt_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &f64_dt))
        .message(Message::reference_count(2))
        .message(Message::new(RecordType::NIL, &[0u8; 32]))
        .build();
    let dt_addr = image.append_aligned(&dt_header, 512) as u64;

    let shared_dt_body =
        write::SharedReference::object_header(OffsetWidth::Eight, RelativeAddress::new(dt_addr))
            .unwrap()
            .to_bytes()
            .unwrap();
    let ds_body = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::NONE,
        test_util::dataspace::Kind::SIMPLE,
        &[1],
        None,
    );
    let payload = 17.5_f64.to_le_bytes();
    let layout_body = test_util::data_layout::compact(&payload);
    let source_header = v2_header::Header::new()
        .message(
            Message::new(RecordType::DATATYPE, &shared_dt_body)
                .with_flags(test_util::object_header::MessageFlags::SHARED),
        )
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout_body))
        .build();
    let source_addr = image.append_aligned(&source_header, 512) as u64;

    let link_info = test_util::link_info::Body::new(
        test_util::link_info::Width::Eight,
        None,
        None,
        None,
        test_util::link_info::CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let link_type = write::Link::hard(
        OffsetWidth::Eight,
        "type",
        RelativeAddress::new(dt_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let link_source = write::Link::hard(
        OffsetWidth::Eight,
        "source",
        RelativeAddress::new(source_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let root_header = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &[0u8, 0]))
        .message(Message::new(RecordType::LINK, &link_type))
        .message(Message::new(RecordType::LINK, &link_source))
        .message(Message::new(RecordType::NIL, &[0u8; 64]))
        .build();
    let root_addr = image.append_aligned(&root_header, 512) as u64;

    let sb = test_util::superblock::v2::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &sb);
    fs::write(path, image.as_bytes()).unwrap();
    PhysicalAddress::new(dt_addr)
}

fn build_shared_target_for_replacement_fixture(path: &Path) -> PhysicalAddress {
    let widths = Widths::new(8, 8);
    let mut image = Image::new();
    let sb_len = test_util::superblock::v2::Superblock::new(widths)
        .build()
        .len();
    image.append(&vec![0u8; sb_len]);

    let dt_body = test_util::datatype::f64_le();
    let ds_body = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::NONE,
        test_util::dataspace::Kind::SIMPLE,
        &[2],
        None,
    );
    let old_payload: Vec<u8> = [11.0_f64, 22.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let new_payload: Vec<u8> = [88.0_f64, 99.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();

    let shared_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_body))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(
            RecordType::DATA_LAYOUT,
            &test_util::data_layout::compact(&old_payload),
        ))
        .message(Message::reference_count(2))
        .build();
    let shared_addr = image.append_aligned(&shared_header, 512) as u64;

    let src_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_body))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(
            RecordType::DATA_LAYOUT,
            &test_util::data_layout::compact(&new_payload),
        ))
        .build();
    let src_addr = image.append_aligned(&src_header, 512) as u64;

    let link_info = test_util::link_info::Body::new(
        test_util::link_info::Width::Eight,
        None,
        None,
        None,
        test_util::link_info::CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let make_link = |name: &str, target: u64| {
        write::Link::hard(
            OffsetWidth::Eight,
            name,
            RelativeAddress::new(target),
            None,
            CharacterSet::Ascii,
        )
        .unwrap()
        .to_bytes()
    };
    let root_header = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &[0u8, 0]))
        .message(Message::new(
            RecordType::LINK,
            &make_link("target", shared_addr),
        ))
        .message(Message::new(
            RecordType::LINK,
            &make_link("alias", shared_addr),
        ))
        .message(Message::new(RecordType::LINK, &make_link("src", src_addr)))
        .build();
    let root_addr = image.append_aligned(&root_header, 512) as u64;

    let sb = test_util::superblock::v2::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &sb);
    fs::write(path, image.as_bytes()).unwrap();
    PhysicalAddress::new(shared_addr)
}

fn build_undersized_group_ref_fixture(path: &Path) {
    let widths = Widths::new(8, 8);
    let mut image = Image::new();
    let sb_len = test_util::superblock::v2::Superblock::new(widths)
        .build()
        .len();
    image.append(&vec![0u8; sb_len]);

    let link_info = test_util::link_info::Body::new(
        test_util::link_info::Width::Eight,
        None,
        None,
        None,
        test_util::link_info::CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let tiny_object = v2_header::Header::new()
        .message(Message::new(RecordType::NIL, &[0u8; 4]))
        .build();
    let tiny_addr = image.append_aligned(&tiny_object, 512) as u64;

    let ref_dt = test_util::datatype::object_reference(8);
    let ds_body = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::NONE,
        test_util::dataspace::Kind::SIMPLE,
        &[1],
        None,
    );
    let layout_body = test_util::data_layout::compact(&tiny_addr.to_le_bytes());
    let refs_header = v2_header::Header::new()
        .message(Message::new(RecordType::DATATYPE, &ref_dt))
        .message(Message::new(RecordType::DATASPACE, &ds_body))
        .message(Message::new(RecordType::DATA_LAYOUT, &layout_body))
        .build();
    let refs_addr = image.append_aligned(&refs_header, 512) as u64;

    let make_link = |name: &str, target: u64| {
        write::Link::hard(
            OffsetWidth::Eight,
            name,
            RelativeAddress::new(target),
            None,
            CharacterSet::Ascii,
        )
        .unwrap()
        .to_bytes()
    };
    let root_header = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &[0u8, 0]))
        .message(Message::new(
            RecordType::LINK,
            &make_link("tiny", tiny_addr),
        ))
        .message(Message::new(
            RecordType::LINK,
            &make_link("refs", refs_addr),
        ))
        .build();
    let root_addr = image.append_aligned(&root_header, 512) as u64;

    let sb = test_util::superblock::v2::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &sb);
    fs::write(path, image.as_bytes()).unwrap();
}

fn open_engine_rw(path: &Path) -> WriteEngine {
    WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Disabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap()
}

fn assert_header_sector_and_continuation_ready(engine: &WriteEngine, addr: PhysicalAddress) {
    let chunks = support::read_object_chunks(engine, addr);
    assert!(!chunks.is_empty());
    let span = chunks[0].span;
    assert!(
        span.within_single_physical_sector(),
        "chunk 0 at {span:?} crosses a 512-byte physical sector"
    );
    let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(
        chunks[0].props(),
        engine.context.widths(),
        0,
    )
    .unwrap();
    assert!(
        span.length() >= min_len as u64,
        "chunk 0 length {} is below minimum continuation-capable chunk 0 length {min_len}",
        span.length()
    );
}

fn stored_reference_count(engine: &WriteEngine, addr: PhysicalAddress) -> u32 {
    object_header::read_header_chunks(
        &engine.image(),
        addr,
        engine.context.address_map(),
        engine.context.widths(),
    )
    .unwrap()
    .reference_count()
    .unwrap()
}

fn assert_recording_has_no_writes(recording: &disk_log::Recording) {
    assert!(
        recording
            .operations
            .iter()
            .all(|op| !matches!(op, DiskOp::Write { .. } | DiskOp::SetLen(_)))
    );
}

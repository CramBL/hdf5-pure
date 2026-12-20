#![cfg(feature = "__libhdf5-1.10")]

use std::fs;
use std::path::Path;

use hdf5_pure::{
    AttrValue, DeflateLevel, File, FileBuilder, FileSpaceSettings, LibVer, LinkPhaseChange,
    MaxExtent,
};
use hdf5_pure_core::{CharacterSet, RelativeAddress, SuperblockVersion};
use hdf5_pure_format::__private::{OffsetWidth, write};
use libhdf5::types::VarLenUnicode;
use libhdf5::{ObjectReference, ObjectReference1, ReferencedObject};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::fractal_heap::Header as FractalHeap;
use test_util::image::Image;
use test_util::link_info::{self, CreationIndex, Width as LinkInfoWidth};
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::superblock::v0 as v0_superblock;
use test_util::superblock::v2 as v2_superblock;
use test_util::widths::Widths;
use test_util_hdf5::file;

use crate::test_util::c_object;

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

fn group_info_message() -> Message {
    Message::new(RecordType::GROUP_INFO, &[0, 0])
}

fn compact_link_info_message(width: LinkInfoWidth) -> Message {
    let body = link_info::Body::new(width, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build();
    Message::new(RecordType::LINK_INFO, &body)
}

fn append_dense_undersized_v2_group(
    image: &mut Image,
    link_name: &str,
    target_addr: u64,
    widths: Widths,
) -> u64 {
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

    let info_body = link_info::Body::new(
        LinkInfoWidth::Two,
        None,
        Some(heap_addr),
        Some(btree_addr),
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let header_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &info_body))
        .build();
    assert_eq!(header_bytes.len(), 21);
    image.append(&header_bytes) as u64
}

fn write_undersized_root_file(path: &Path, version: SuperblockVersion) -> u64 {
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = match version {
        SuperblockVersion::Zero => v0_superblock::Superblock::new(widths).build().len(),
        SuperblockVersion::One => v0_superblock::Superblock::new(widths)
            .version_1()
            .build()
            .len(),
        SuperblockVersion::Two | SuperblockVersion::Three => {
            v2_superblock::Superblock::new(widths).build().len()
        }
    };
    image.append(&vec![0u8; sb_len]);
    let root_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .build();
    assert!(root_bytes.len() < 25);
    let root_addr = image.append(&root_bytes) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = match version {
        SuperblockVersion::Zero => v0_superblock::Superblock::new(widths)
            .root_group(0, root_addr)
            .eof_address(eof)
            .build(),
        SuperblockVersion::One => v0_superblock::Superblock::new(widths)
            .version_1()
            .root_group(0, root_addr)
            .eof_address(eof)
            .build(),
        SuperblockVersion::Two | SuperblockVersion::Three => v2_superblock::Superblock::new(widths)
            .root_header_address(root_addr)
            .eof_address(eof)
            .build(),
    };
    image.place(0, &sb);
    fs::write(path, image.build()).unwrap();
    root_addr
}

#[test]
fn libhdf5_reads_and_edits_file_after_fixed_header_creations_and_hard_linked_group_edits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_creations_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let shared = native.create_group("shared").unwrap();
        shared
            .new_dataset_builder()
            .with_data(&[1_i32, 2, 3])
            .create("orig")
            .unwrap();
        native.link_hard("/shared", "/shared_alias").unwrap();
        native.close().unwrap();
    }

    let (root_before, shared_before) = {
        let native = libhdf5::File::open(&path).unwrap();
        let root_addr = c_object::header_address(&native, "/");
        let shared_addr = c_object::header_address(&native, "shared");
        native.close().unwrap();
        (root_addr, shared_addr)
    };

    {
        let f = File::open_rw(&path).unwrap();
        f.root().create_group("nested").unwrap();
        f.root().create_group("nested/sub").unwrap();
        f.group("nested/sub")
            .unwrap()
            .set_attr("tag", AttrValue::I32(12))
            .unwrap();
        f.group("shared")
            .unwrap()
            .create_dataset("added_in_shared", |ds| {
                ds.with_data::<i32>(&[10, 20, 30])
                    .with_chunks(&[2])
                    .with_deflate(DeflateLevel::Six)
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
        f.group("nested/sub")
            .unwrap()
            .create_dataset("strings", |ds| {
                ds.with_vlen_strings(&["one", "two"]);
            })
            .unwrap();
        f.root()
            .create_dataset("refs", |ds| {
                ds.with_path_references(&["nested/sub/strings", "shared"]);
            })
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_before);
        assert_eq!(c_object::header_address(&native, "shared"), shared_before);
        assert_eq!(
            c_object::header_address(&native, "shared_alias"),
            shared_before
        );
        for link in ["shared", "shared_alias"] {
            assert_eq!(
                native
                    .dataset(&format!("{link}/added_in_shared"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [10, 20, 30]
            );
        }
        let strings = native
            .dataset("nested/sub/strings")
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap();
        assert_eq!(
            strings
                .iter()
                .map(VarLenUnicode::as_str)
                .collect::<Vec<_>>(),
            ["one", "two"]
        );
        let refs = native
            .dataset("refs")
            .unwrap()
            .read_raw::<ObjectReference1>()
            .unwrap();
        assert!(matches!(
            refs[0].dereference(&native).unwrap(),
            ReferencedObject::Dataset(_)
        ));
        assert!(matches!(
            refs[1].dereference(&native).unwrap(),
            ReferencedObject::Group(_)
        ));

        native
            .group("nested/sub")
            .unwrap()
            .new_dataset_builder()
            .with_data(&[99_i32, 100])
            .create("from_c")
            .unwrap();
        native.close().unwrap();
    }

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset("nested/sub/from_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [99, 100]
    );
    drop(reopened);
}

#[test]
fn libhdf5_reads_and_edits_file_after_dense_parent_transition_and_updates() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_dense_parent_c.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    let mut parent = builder.create_group("dense");
    parent.with_link_phase_change(
        LinkPhaseChange::builder()
            .max_compact::<4>()
            .min_dense::<2>()
            .build(),
    );
    for i in 0..4 {
        parent
            .create_dataset(&format!("d{i}"))
            .with_data::<i32>(&[i]);
    }
    builder.add_group(parent.finish());
    builder.write(&path).unwrap();

    let parent_before = {
        let native = libhdf5::File::open(&path).unwrap();
        let addr = c_object::header_address(&native, "dense");
        native.close().unwrap();
        addr
    };

    {
        let f = File::open_rw(&path).unwrap();
        for i in 4..8 {
            f.group("dense")
                .unwrap()
                .create_dataset(&format!("d{i}"), |ds| {
                    ds.with_data::<i32>(&[i]);
                })
                .unwrap();
            f.commit().unwrap();
        }
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "dense"), parent_before);
        for i in 0..8 {
            assert_eq!(
                native
                    .dataset(&format!("dense/d{i}"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [i]
            );
        }
        native
            .group("dense")
            .unwrap()
            .new_dataset_builder()
            .with_data(&[8_i32])
            .create("d8")
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("dense/d8").unwrap().read::<i32>().unwrap(), [8]);
    drop(f);
}

#[test]
fn libhdf5_reads_and_edits_file_after_same_commit_leaf_and_shared_replacements() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_replacements_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        native
            .new_dataset_builder()
            .with_data(&[1_i32, 2, 3])
            .create("leaf")
            .unwrap();
        native
            .new_dataset_builder()
            .with_data(&[10_i32, 20])
            .create("shared")
            .unwrap();
        native.link_hard("/shared", "/shared_alias").unwrap();
        native.close().unwrap();
    }

    let shared_addr = {
        let native = libhdf5::File::open(&path).unwrap();
        let addr = c_object::header_address(&native, "shared");
        native.close().unwrap();
        addr
    };

    {
        let f = File::open_rw(&path).unwrap();
        f.root().delete("leaf").unwrap();
        f.root()
            .create_dataset("leaf", |ds| {
                ds.with_data::<i32>(&[77, 88]);
            })
            .unwrap();
        f.root().delete("shared_alias").unwrap();
        f.root()
            .create_dataset("shared_alias", |ds| {
                ds.with_data::<i32>(&[99]);
            })
            .unwrap();
        f.dataset("shared")
            .unwrap()
            .set_attr("kept", AttrValue::I32(5))
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "shared"), shared_addr);
        assert_ne!(
            c_object::header_address(&native, "shared_alias"),
            shared_addr
        );
        assert_eq!(
            native.dataset("leaf").unwrap().read_raw::<i32>().unwrap(),
            [77, 88]
        );
        assert_eq!(
            native
                .dataset("shared_alias")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [99]
        );
        assert_eq!(
            native.dataset("shared").unwrap().read_raw::<i32>().unwrap(),
            [10, 20]
        );
        assert_eq!(
            native
                .dataset("shared")
                .unwrap()
                .attr("kept")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            5
        );
        native
            .new_dataset_builder()
            .with_data(&[123_i32])
            .create("c_after_replace")
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("c_after_replace").unwrap().read::<i32>().unwrap(),
        [123]
    );
    drop(f);
}

#[test]
fn libhdf5_reads_and_edits_file_after_cascading_undersized_v2_relocation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("undersized_cascade_c.h5");
    let widths = Widths::new(2, 8);
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let child_bytes = v2_header::Header::new()
        .message(compact_link_info_message(LinkInfoWidth::Two))
        .build();
    assert!(child_bytes.len() < 25);
    let old_child = image.append(&child_bytes) as u64;

    let old_parent = append_dense_undersized_v2_group(&mut image, "c", old_child, widths);

    let root_bytes = v2_header::Header::new()
        .messages([
            compact_link_info_message(LinkInfoWidth::Two),
            group_info_message(),
            hard_link_message(OffsetWidth::Two, "p", old_parent),
        ])
        .build();
    assert!(root_bytes.len() >= 25);
    let root_addr = image.append(&root_bytes) as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();

    {
        let f = File::open_rw(&path).unwrap();
        f.group("p/c")
            .unwrap()
            .create_dataset("d", |ds| {
                ds.with_data::<i32>(&[5, 6, 7]);
            })
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        assert_ne!(c_object::header_address(&native, "p"), old_parent);
        assert_ne!(c_object::header_address(&native, "p/c"), old_child);
        assert_eq!(
            native.dataset("p/c/d").unwrap().read_raw::<i32>().unwrap(),
            [5, 6, 7]
        );
        native
            .group("p/c")
            .unwrap()
            .new_dataset_builder()
            .with_data(&[8_i32, 9])
            .create("from_c")
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("p/c/from_c").unwrap().read::<i32>().unwrap(),
        [8, 9]
    );
    drop(f);
}

#[rstest]
#[case::v0_superblock(SuperblockVersion::Zero)]
#[case::v1_superblock(SuperblockVersion::One)]
#[case::v2_superblock(SuperblockVersion::Two)]
fn libhdf5_reads_and_edits_file_after_undersized_v2_root_relocation(
    #[case] version: SuperblockVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("undersized_root_c_{version:?}.h5"));
    let old_root = write_undersized_root_file(&path, version);

    let new_root = {
        let f = File::open_rw(&path).unwrap();
        f.root()
            .create_dataset("first", |ds| {
                ds.with_data::<i32>(&[11, 22, 33]);
            })
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();

        let relocated = File::open(&path)
            .unwrap()
            .superblock()
            .root_group_address()
            .get();
        assert_ne!(relocated, old_root);

        let f = File::open_rw(&path).unwrap();
        f.root()
            .set_attr("after_relocate", AttrValue::I32(44))
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();

        assert_eq!(
            File::open(&path)
                .unwrap()
                .superblock()
                .root_group_address()
                .get(),
            relocated
        );
        relocated
    };

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), new_root);
        assert_eq!(
            native.dataset("first").unwrap().read_raw::<i32>().unwrap(),
            [11, 22, 33]
        );
        assert_eq!(
            native
                .attr("after_relocate")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            44
        );
        native
            .new_dataset_builder()
            .with_data(&[55_i32])
            .create("c_added")
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(f.superblock().root_group_address().get(), new_root);
    assert_eq!(f.dataset("c_added").unwrap().read::<i32>().unwrap(), [55]);
    drop(f);
}

const BTREE_V2_LINK_NAME_TYPE: u8 = 5;

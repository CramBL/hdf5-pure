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
use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};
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
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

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
        let f = session::open_rw(&path).unwrap();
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
        let f = session::open_rw(&path).unwrap();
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
        let f = session::open_rw(&path).unwrap();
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
        let f = session::open_rw(&path).unwrap();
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
        let f = session::open_rw(&path).unwrap();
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

        let f = session::open_rw(&path).unwrap();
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

#[test]
fn libhdf5_reads_and_edits_file_after_fixed_header_nested_subtree_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_nested_delete_c.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("keep_a")
        .with_data::<i32>(&[1, 2, 3]);
    let mut top = builder.create_group("subtree");
    top.with_link_phase_change(
        LinkPhaseChange::builder()
            .max_compact::<2>()
            .min_dense::<1>()
            .build(),
    );
    for i in 0..8 {
        top.set_attr(&format!("a{i}"), AttrValue::I32(i));
    }
    top.create_dataset("contig").with_data::<i32>(&vec![7; 256]);
    top.create_dataset("chunked")
        .with_data::<i32>(&vec![9; 128])
        .with_shape(&[128])
        .with_chunks(&[32])
        .with_maxshape(&[MaxExtent::unlimited()]);
    let mut nested = top.create_group("nested");
    for i in 0..4 {
        nested
            .create_dataset(&format!("leaf_{i}"))
            .with_data::<i32>(&[i, i + 10]);
    }
    top.add_group(nested.finish());
    builder.add_group(top.finish());
    builder
        .create_dataset("ceiling")
        .with_data::<i32>(&vec![5; 128]);
    builder.write(&path).unwrap();

    let (root_before, keep_before, ceiling_before) = {
        let native = libhdf5::File::open(&path).unwrap();
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "keep_a"),
            c_object::header_address(&native, "ceiling"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let f = session::open_rw(&path).unwrap();
        f.root().delete("subtree").unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        absence::assert_libhdf5_absent(&native.group("subtree").unwrap_err(), "subtree");
        assert_eq!(c_object::header_address(&native, "/"), root_before);
        assert_eq!(c_object::header_address(&native, "keep_a"), keep_before);
        assert_eq!(c_object::header_address(&native, "ceiling"), ceiling_before);
        assert_eq!(
            native.dataset("keep_a").unwrap().read_raw::<i32>().unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            native
                .dataset("ceiling")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![5; 128]
        );
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([3])
            .create("from_c_after_delete")
            .unwrap()
            .write(&[21_i32, 22, 23])
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("from_c_after_delete")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [21, 22, 23]
    );
    drop(f);
}

#[test]
fn libhdf5_reads_and_edits_file_after_fixed_header_shared_target_unlink() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_shared_unlink_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .create("shared")
            .unwrap()
            .write(&[10_i32, 20, 30, 40])
            .unwrap();
        native.link_hard("/shared", "/shared_alias").unwrap();
        let grp = native.create_group("shared_g").unwrap();
        grp.new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("orig")
            .unwrap()
            .write(&[1_i32, 2])
            .unwrap();
        native.link_hard("/shared_g", "/shared_g_alias").unwrap();
        native.close().unwrap();
    }

    let (shared_addr, shared_g_addr) = {
        let native = libhdf5::File::open(&path).unwrap();
        assert_eq!(native.loc_info_by_name("shared").unwrap().num_links, 2);
        assert_eq!(native.loc_info_by_name("shared_g").unwrap().num_links, 2);
        let addrs = (
            c_object::header_address(&native, "shared"),
            c_object::header_address(&native, "shared_g"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let f = session::open_rw(&path).unwrap();
        f.root().delete("shared_alias").unwrap();
        f.dataset("shared")
            .unwrap()
            .set_attr("edited", AttrValue::I32(9))
            .unwrap();
        f.root().delete("shared_g_alias").unwrap();
        f.group("shared_g")
            .unwrap()
            .create_dataset("added", |ds| {
                ds.with_data::<i32>(&[7, 8]);
            })
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        absence::assert_libhdf5_absent(
            &native.dataset("shared_alias").unwrap_err(),
            "shared_alias",
        );
        absence::assert_libhdf5_absent(
            &native.group("shared_g_alias").unwrap_err(),
            "shared_g_alias",
        );
        assert_eq!(c_object::header_address(&native, "shared"), shared_addr);
        assert_eq!(c_object::header_address(&native, "shared_g"), shared_g_addr);
        assert_eq!(native.loc_info_by_name("shared").unwrap().num_links, 1);
        assert_eq!(native.loc_info_by_name("shared_g").unwrap().num_links, 1);
        assert_eq!(
            native.dataset("shared").unwrap().read_raw::<i32>().unwrap(),
            [10, 20, 30, 40]
        );
        assert_eq!(
            native
                .dataset("shared")
                .unwrap()
                .attr("edited")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            9
        );
        assert_eq!(
            native
                .dataset("shared_g/added")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [7, 8]
        );
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .group("shared_g")
            .unwrap()
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("from_c")
            .unwrap()
            .write(&[11_i32, 12])
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("shared_g/from_c").unwrap().read::<i32>().unwrap(),
        [11, 12]
    );
    drop(f);
}

#[rstest]
#[case::internal_only(false)]
#[case::partially_external(true)]
fn libhdf5_reads_and_edits_file_after_fixed_header_diamond_dag_deletions(
    #[case] partially_external: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_diamond_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        let top = native.create_group("top").unwrap();
        let left = top.create_group("left").unwrap();
        let _right = top.create_group("right").unwrap();
        left.new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .create("shared")
            .unwrap()
            .write(&[5_i32, 6, 7, 8])
            .unwrap();
        native
            .link_hard("/top/left/shared", "/top/right/shared")
            .unwrap();
        if partially_external {
            native
                .link_hard("/top/left/shared", "/external_alias")
                .unwrap();
        }
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("keep")
            .unwrap()
            .write(&[1_i32, 2])
            .unwrap();
        native.close().unwrap();
    }

    let (keep_addr, external_addr) = {
        let native = libhdf5::File::open(&path).unwrap();
        let keep = c_object::header_address(&native, "keep");
        let external = partially_external.then(|| {
            assert_eq!(
                native.loc_info_by_name("external_alias").unwrap().num_links,
                3
            );
            c_object::header_address(&native, "external_alias")
        });
        native.close().unwrap();
        (keep, external)
    };

    {
        let f = session::open_rw(&path).unwrap();
        f.root().delete("top").unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        absence::assert_libhdf5_absent(&native.group("top").unwrap_err(), "top");
        assert_eq!(c_object::header_address(&native, "keep"), keep_addr);
        assert_eq!(
            native.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
            [1, 2]
        );
        if let Some(addr) = external_addr {
            assert_eq!(c_object::header_address(&native, "external_alias"), addr);
            assert_eq!(
                native.loc_info_by_name("external_alias").unwrap().num_links,
                1
            );
            assert_eq!(
                native
                    .dataset("external_alias")
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [5, 6, 7, 8]
            );
        }
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("c_after_diamond")
            .unwrap()
            .write(&[9_i32, 10])
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("c_after_diamond").unwrap().read::<i32>().unwrap(),
        [9, 10]
    );
    drop(f);
}

#[test]
fn libhdf5_reads_and_edits_file_after_fixed_header_cycle_unlink() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_cycle_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        let a = native.create_group("cycle").unwrap();
        let _b = a.create_group("to_b").unwrap();
        native.link_hard("/cycle", "/cycle/to_b/to_a").unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([3])
            .create("keep")
            .unwrap()
            .write(&[4_i32, 5, 6])
            .unwrap();
        native.close().unwrap();
    }

    let keep_addr = {
        let native = libhdf5::File::open(&path).unwrap();
        assert_eq!(native.loc_info_by_name("cycle").unwrap().num_links, 2);
        let addr = c_object::header_address(&native, "keep");
        native.close().unwrap();
        addr
    };

    {
        let f = session::open_rw(&path).unwrap();
        f.root().delete("cycle").unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        absence::assert_libhdf5_absent(&native.group("cycle").unwrap_err(), "cycle");
        assert_eq!(c_object::header_address(&native, "keep"), keep_addr);
        assert_eq!(
            native.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
            [4, 5, 6]
        );
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("c_after_cycle")
            .unwrap()
            .write(&[31_i32, 32])
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("c_after_cycle").unwrap().read::<i32>().unwrap(),
        [31, 32]
    );
    drop(f);
}

#[test]
fn libhdf5_reads_and_edits_file_after_fixed_header_non_empty_group_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_replace_non_empty_c.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        let box_grp = native.create_group("box").unwrap();
        box_grp
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .create("old_leaf")
            .unwrap()
            .write(&[1_i32, 2, 3, 4])
            .unwrap();
        box_grp
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([8])
            .chunk([4])
            .create("old_chunked")
            .unwrap()
            .write(&[10_i32, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();
        let nested = box_grp.create_group("sub").unwrap();
        nested
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("shared")
            .unwrap()
            .write(&[88_i32, 99])
            .unwrap();
        native.link_hard("/box/sub/shared", "/shared_keep").unwrap();
        native.close().unwrap();
    }

    let (root_addr, shared_addr) = {
        let native = libhdf5::File::open(&path).unwrap();
        assert_eq!(native.loc_info_by_name("shared_keep").unwrap().num_links, 2);
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "shared_keep"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let f = session::open_rw(&path).unwrap();
        f.root().delete("box").unwrap();
        f.root().create_group("box").unwrap();
        f.group("box")
            .unwrap()
            .create_dataset("fresh", |ds| {
                ds.with_data::<i32>(&[41, 42, 43]);
            })
            .unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        absence::assert_libhdf5_absent(
            &native.dataset("box/old_leaf").unwrap_err(),
            "box/old_leaf",
        );
        absence::assert_libhdf5_absent(
            &native.dataset("box/old_chunked").unwrap_err(),
            "box/old_chunked",
        );
        assert_eq!(
            native
                .dataset("box/fresh")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [41, 42, 43]
        );
        assert_eq!(
            c_object::header_address(&native, "shared_keep"),
            shared_addr
        );
        assert_eq!(native.loc_info_by_name("shared_keep").unwrap().num_links, 1);
        assert_eq!(
            native
                .dataset("shared_keep")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [88, 99]
        );
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .group("box")
            .unwrap()
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([2])
            .create("from_c")
            .unwrap()
            .write(&[51_i32, 52])
            .unwrap();
        native.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("box/from_c").unwrap().read::<i32>().unwrap(),
        [51, 52]
    );
    drop(f);
}

const BTREE_V2_LINK_NAME_TYPE: u8 = 5;

#![cfg(feature = "__libhdf5-1.10")]

use std::fs;
use std::path::Path;

use hdf5_pure::{AttrValue, DeflateLevel, File, FileBuilder, LibVer, LinkPhaseChange};
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::{ObjectHeaderContinuedChunkZero, ObjectHeaderRootChunk};
use hdf5_pure_metadata::__private::superblock;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

use crate::test_util::c_object;

#[test]
fn cross_file_copy_keeps_destination_headers_fixed_sector_aligned_and_editable_by_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source.h5");
    let dst_path = dir.path().join("destination.h5");

    let mut src_builder = FileBuilder::new();
    src_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    src_builder
        .create_dataset("contiguous")
        .with_data::<i32>(&[10, 20, 30]);
    src_builder
        .create_dataset("chunked")
        .with_data::<u32>(&[1, 2, 3, 4, 5, 6])
        .with_chunks(&[2])
        .with_deflate(DeflateLevel::Six);
    let dense = src_builder
        .create_dataset("dense_attrs")
        .with_data::<i32>(&[7, 8]);
    for index in 0..10 {
        dense.set_attr(&format!("a_{index:02}"), AttrValue::I32(index));
    }
    let mut bundle = src_builder.create_group("bundle");
    bundle.set_attr("label", AttrValue::I64(55));
    bundle
        .create_dataset("inner")
        .with_data::<i32>(&[91, 92, 93]);
    src_builder.add_group(bundle.finish());
    src_builder.write(&source_path).unwrap();

    let mut dst_builder = FileBuilder::new();
    dst_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let mut parent = dst_builder.create_group("parent");
    parent.create_dataset("sibling").with_data::<i32>(&[41, 42]);
    dst_builder.add_group(parent.finish());
    dst_builder
        .create_dataset("top_sibling")
        .with_data::<u32>(&[77, 88]);
    dst_builder.write(&dst_path).unwrap();

    let (root_addr, parent_addr, sibling_addr, top_sibling_addr) = {
        let native = file::libhdf5_open(&dst_path);
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "parent"),
            c_object::header_address(&native, "parent/sibling"),
            c_object::header_address(&native, "top_sibling"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let source = File::open(&source_path).unwrap();
        let dst = session::open_rw(&dst_path).unwrap();
        dst.copy_from(&source, "contiguous", "parent/contiguous_copy")
            .unwrap();
        dst.copy_from(&source, "chunked", "parent/chunked_copy")
            .unwrap();
        dst.copy_from(&source, "dense_attrs", "parent/dense_attrs_copy")
            .unwrap();
        dst.copy_from(&source, "bundle", "bundle_copy").unwrap();
        source.close().unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }

    let copied_addrs = {
        let native = file::libhdf5_open(&dst_path);
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        assert_eq!(c_object::header_address(&native, "parent"), parent_addr);
        assert_eq!(
            c_object::header_address(&native, "parent/sibling"),
            sibling_addr
        );
        assert_eq!(
            c_object::header_address(&native, "top_sibling"),
            top_sibling_addr
        );
        let addrs = vec![
            c_object::header_address(&native, "parent/contiguous_copy"),
            c_object::header_address(&native, "parent/chunked_copy"),
            c_object::header_address(&native, "parent/dense_attrs_copy"),
            c_object::header_address(&native, "bundle_copy"),
            c_object::header_address(&native, "bundle_copy/inner"),
        ];
        native.close().unwrap();
        addrs
    };

    for addr in &copied_addrs {
        assert_v2_header_sector_and_continuation_ready(&dst_path, *addr);
    }

    {
        let dst = session::open_rw(&dst_path).unwrap();
        dst.group("bundle_copy")
            .unwrap()
            .set_attr("post_edit", AttrValue::I32(999))
            .unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&dst_path).unwrap();
        assert_eq!(
            c_object::header_address(&native, "bundle_copy"),
            copied_addrs[3]
        );
        assert_eq!(
            native
                .dataset("parent/contiguous_copy")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [10, 20, 30]
        );
        assert_eq!(
            native
                .dataset("parent/chunked_copy")
                .unwrap()
                .read_raw::<u32>()
                .unwrap(),
            [1, 2, 3, 4, 5, 6]
        );
        let native_dense = native.dataset("parent/dense_attrs_copy").unwrap();
        assert_eq!(native_dense.read_raw::<i32>().unwrap(), [7, 8]);
        for index in 0..10 {
            assert_eq!(
                native_dense
                    .attr(&format!("a_{index:02}"))
                    .unwrap()
                    .read_scalar::<i32>()
                    .unwrap(),
                index
            );
        }
        drop(native_dense);
        let native_bundle = native.group("bundle_copy").unwrap();
        assert_eq!(
            native_bundle
                .attr("label")
                .unwrap()
                .read_scalar::<i64>()
                .unwrap(),
            55
        );
        assert_eq!(
            native_bundle
                .attr("post_edit")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            999
        );
        assert_eq!(
            native_bundle
                .dataset("inner")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [91, 92, 93]
        );
        native_bundle
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape(2)
            .create("added_by_c")
            .unwrap()
            .write_raw(&[321_i32, 654])
            .unwrap();
        drop(native_bundle);
        native.close().unwrap();
    }

    let reopened = File::open(&dst_path).unwrap();
    assert_eq!(
        reopened
            .dataset("bundle_copy/added_by_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [321, 654]
    );
    assert_eq!(
        reopened
            .dataset("parent/sibling")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [41, 42]
    );
    reopened.close().unwrap();
}

#[test]
fn cross_file_copy_into_symbol_table_and_dense_destination_parents_is_editable_by_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source.h5");
    let sym_dst_path = dir.path().join("sym_destination.h5");
    let dense_dst_path = dir.path().join("dense_destination.h5");

    let mut src_builder = FileBuilder::new();
    src_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    src_builder
        .create_dataset("payload")
        .with_data::<i32>(&[12, 34, 56]);
    src_builder.write(&source_path).unwrap();

    {
        let native = file::libhdf5_create_earliest(&sym_dst_path);
        let group = native.create_group("sym_parent").unwrap();
        group
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape(2)
            .create("existing")
            .unwrap()
            .write_raw(&[1_i32, 2])
            .unwrap();
        drop(group);
        native.close().unwrap();
    }

    let (sym_parent_addr, sym_existing_addr) = {
        let native = file::libhdf5_open(&sym_dst_path);
        let addrs = (
            c_object::header_address(&native, "sym_parent"),
            c_object::header_address(&native, "sym_parent/existing"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let source = File::open(&source_path).unwrap();
        let dst = session::open_rw(&sym_dst_path).unwrap();
        dst.copy_from(&source, "payload", "sym_parent/imported")
            .unwrap();
        source.close().unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&sym_dst_path).unwrap();
        assert_eq!(
            c_object::header_address(&native, "sym_parent"),
            sym_parent_addr
        );
        assert_eq!(
            c_object::header_address(&native, "sym_parent/existing"),
            sym_existing_addr
        );
        let imported_addr = c_object::header_address(&native, "sym_parent/imported");
        let sym = native.group("sym_parent").unwrap();
        assert_eq!(
            sym.dataset("existing").unwrap().read_raw::<i32>().unwrap(),
            [1, 2]
        );
        assert_eq!(
            sym.dataset("imported").unwrap().read_raw::<i32>().unwrap(),
            [12, 34, 56]
        );
        sym.new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape(1)
            .create("from_c")
            .unwrap()
            .write_raw(&[99_i32])
            .unwrap();
        drop(sym);
        native.close().unwrap();
        assert_v2_header_sector_and_continuation_ready(&sym_dst_path, imported_addr);
    }

    let sym_reopened = File::open(&sym_dst_path).unwrap();
    assert_eq!(
        sym_reopened
            .dataset("sym_parent/from_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [99]
    );
    sym_reopened.close().unwrap();

    let mut dense_builder = FileBuilder::new();
    dense_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    let mut dense_parent = dense_builder.create_group("dense_parent");
    dense_parent.with_link_phase_change(
        LinkPhaseChange::builder()
            .max_compact::<4>()
            .min_dense::<2>()
            .build(),
    );
    for index in 0..8 {
        dense_parent
            .create_dataset(&format!("sib_{index:02}"))
            .with_data::<i32>(&[index]);
    }
    dense_builder.add_group(dense_parent.finish());
    dense_builder.write(&dense_dst_path).unwrap();

    let (dense_parent_addr, sibling_addrs) = {
        let native = file::libhdf5_open(&dense_dst_path);
        let parent = c_object::header_address(&native, "dense_parent");
        let siblings = (0..8)
            .map(|index| c_object::header_address(&native, &format!("dense_parent/sib_{index:02}")))
            .collect::<Vec<_>>();
        native.close().unwrap();
        (parent, siblings)
    };

    {
        let source = File::open(&source_path).unwrap();
        let dst = session::open_rw(&dense_dst_path).unwrap();
        dst.copy_from(&source, "payload", "dense_parent/imported")
            .unwrap();
        source.close().unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&dense_dst_path).unwrap();
        assert_eq!(
            c_object::header_address(&native, "dense_parent"),
            dense_parent_addr
        );
        for (index, &expected_addr) in sibling_addrs.iter().enumerate() {
            assert_eq!(
                c_object::header_address(&native, &format!("dense_parent/sib_{index:02}")),
                expected_addr
            );
        }
        let dense = native.group("dense_parent").unwrap();
        assert_eq!(
            dense
                .dataset("imported")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [12, 34, 56]
        );
        for index in 0..8 {
            assert_eq!(
                dense
                    .dataset(&format!("sib_{index:02}"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [index]
            );
        }
        dense
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape(1)
            .create("from_c")
            .unwrap()
            .write_raw(&[88_i32])
            .unwrap();
        drop(dense);
        native.close().unwrap();
    }

    let dense_reopened = File::open(&dense_dst_path).unwrap();
    assert_eq!(
        dense_reopened
            .dataset("dense_parent/from_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [88]
    );
    dense_reopened.close().unwrap();
}

#[test]
fn cross_file_copy_replaces_existing_path_atomically_for_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source.h5");
    let dst_path = dir.path().join("destination.h5");

    let mut src_builder = FileBuilder::new();
    src_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    src_builder
        .create_dataset("replacement")
        .with_data::<i32>(&[500, 600, 700]);
    src_builder.write(&source_path).unwrap();

    let mut dst_builder = FileBuilder::new();
    dst_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    dst_builder
        .create_dataset("slot")
        .with_data::<i32>(&[1, 2, 3, 4]);
    dst_builder
        .create_dataset("sibling")
        .with_data::<i32>(&[9, 10]);
    dst_builder.write(&dst_path).unwrap();

    let (root_addr, sibling_addr) = {
        let native = file::libhdf5_open(&dst_path);
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "sibling"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let source = File::open(&source_path).unwrap();
        let dst = session::open_rw(&dst_path).unwrap();
        dst.root().delete("slot").unwrap();
        dst.copy_from(&source, "replacement", "slot").unwrap();
        source.close().unwrap();
        dst.commit().unwrap();
        dst.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&dst_path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        assert_eq!(c_object::header_address(&native, "sibling"), sibling_addr);
        let new_slot_addr = c_object::header_address(&native, "slot");
        assert_eq!(
            native.dataset("slot").unwrap().read_raw::<i32>().unwrap(),
            [500, 600, 700]
        );
        assert_eq!(
            native
                .dataset("sibling")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [9, 10]
        );
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape(1)
            .create("after_replace")
            .unwrap()
            .write_raw(&[42_i32])
            .unwrap();
        native.close().unwrap();
        assert_v2_header_sector_and_continuation_ready(&dst_path, new_slot_addr);
    }

    let reopened = File::open(&dst_path).unwrap();
    assert_eq!(
        reopened
            .dataset("after_replace")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [42]
    );
    reopened.close().unwrap();
}

#[test]
fn same_file_copy_updates_committed_datatype_count_and_keeps_headers_fixed_for_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same_file_committed_copy.h5");

    {
        let native = file::libhdf5_create_v110(&path);
        let shared = ByteOrder::LittleEndian.f64_datatype();
        native.commit_datatype("shared_f64", &shared).unwrap();
        native
            .new_dataset_builder()
            .empty_as(&shared)
            .shape([3])
            .create("source")
            .unwrap()
            .write_raw(&[1.5_f64, 2.5, 3.5])
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([2])
            .create("untouched")
            .unwrap()
            .write_raw(&[10_i32, 20])
            .unwrap();
        native.close().unwrap();
    }

    let (root_addr, shared_addr, source_addr, untouched_addr) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "shared_f64"),
            c_object::header_address(&native, "source"),
            c_object::header_address(&native, "untouched"),
        );
        native.close().unwrap();
        addrs
    };

    let before = File::open(&path).unwrap();
    assert_eq!(
        before
            .root()
            .named_datatype_references("shared_f64")
            .unwrap(),
        2
    );
    before.close().unwrap();

    {
        let pure = session::open_rw(&path).unwrap();
        pure.copy("source", "copied").unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let after_copy = File::open(&path).unwrap();
    assert_eq!(
        after_copy
            .root()
            .named_datatype_references("shared_f64")
            .unwrap(),
        3
    );
    assert_eq!(
        after_copy.dataset("copied").unwrap().read::<f64>().unwrap(),
        [1.5, 2.5, 3.5]
    );
    after_copy.close().unwrap();

    let copied_addr = {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        assert_eq!(c_object::header_address(&native, "shared_f64"), shared_addr);
        assert_eq!(c_object::header_address(&native, "source"), source_addr);
        assert_eq!(
            c_object::header_address(&native, "untouched"),
            untouched_addr
        );
        let copied_addr = c_object::header_address(&native, "copied");
        assert_eq!(
            native.dataset("copied").unwrap().read_raw::<f64>().unwrap(),
            [1.5, 2.5, 3.5]
        );
        native.unlink("source").unwrap();
        assert_eq!(
            native.dataset("copied").unwrap().read_raw::<f64>().unwrap(),
            [1.5, 2.5, 3.5]
        );
        assert_eq!(
            native
                .dataset("untouched")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [10, 20]
        );
        native.close().unwrap();
        copied_addr
    };
    assert_v2_header_sector_and_continuation_ready(&path, copied_addr);

    let after_unlink = File::open(&path).unwrap();
    assert_eq!(
        after_unlink
            .root()
            .named_datatype_references("shared_f64")
            .unwrap(),
        2
    );
    assert_eq!(
        after_unlink
            .dataset("copied")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [1.5, 2.5, 3.5]
    );
    after_unlink.close().unwrap();
}

#[test]
fn same_file_copy_into_symbol_table_and_dense_parents_and_atomic_replacement_is_editable_by_libhdf5()
 {
    let dir = tempfile::tempdir().unwrap();
    let sym_path = dir.path().join("same_file_sym.h5");
    let dense_path = dir.path().join("same_file_dense.h5");

    {
        let native = file::libhdf5_create_earliest(&sym_path);
        let group = native.create_group("sym_parent").unwrap();
        group
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([2])
            .create("existing")
            .unwrap()
            .write_raw(&[1_i32, 2])
            .unwrap();
        drop(group);
        native.close().unwrap();
    }

    {
        let pure = session::open_rw(&sym_path).unwrap();
        pure.root()
            .create_dataset("payload", |b| {
                b.with_data::<i32>(&[12, 34, 56]);
            })
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let (payload_addr, sym_parent_addr, sym_existing_addr) = {
        let native = file::libhdf5_open(&sym_path);
        let addrs = (
            c_object::header_address(&native, "payload"),
            c_object::header_address(&native, "sym_parent"),
            c_object::header_address(&native, "sym_parent/existing"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let pure = session::open_rw(&sym_path).unwrap();
        pure.copy("payload", "sym_parent/copied").unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let sym_copied_addr = {
        let native = libhdf5::File::open_rw(&sym_path).unwrap();
        assert_eq!(c_object::header_address(&native, "payload"), payload_addr);
        assert_eq!(
            c_object::header_address(&native, "sym_parent"),
            sym_parent_addr
        );
        assert_eq!(
            c_object::header_address(&native, "sym_parent/existing"),
            sym_existing_addr
        );
        let copied_addr = c_object::header_address(&native, "sym_parent/copied");
        let sym = native.group("sym_parent").unwrap();
        assert_eq!(
            sym.dataset("existing").unwrap().read_raw::<i32>().unwrap(),
            [1, 2]
        );
        assert_eq!(
            sym.dataset("copied").unwrap().read_raw::<i32>().unwrap(),
            [12, 34, 56]
        );
        sym.new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([1])
            .create("from_c")
            .unwrap()
            .write_raw(&[99_i32])
            .unwrap();
        drop(sym);
        native.close().unwrap();
        copied_addr
    };
    assert_v2_header_sector_and_continuation_ready(&sym_path, sym_copied_addr);

    let sym_reopened = File::open(&sym_path).unwrap();
    assert_eq!(
        sym_reopened
            .dataset("sym_parent/from_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [99]
    );
    sym_reopened.close().unwrap();

    let mut dense_builder = FileBuilder::new();
    dense_builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    dense_builder
        .create_dataset("payload")
        .with_data::<i32>(&[500, 600, 700]);
    dense_builder
        .create_dataset("slot")
        .with_data::<i32>(&[1, 2, 3, 4]);
    let mut dense_parent = dense_builder.create_group("dense_parent");
    dense_parent.with_link_phase_change(
        LinkPhaseChange::builder()
            .max_compact::<4>()
            .min_dense::<2>()
            .build(),
    );
    for index in 0..8 {
        dense_parent
            .create_dataset(&format!("sib_{index:02}"))
            .with_data::<i32>(&[index]);
    }
    dense_builder.add_group(dense_parent.finish());
    dense_builder.write(&dense_path).unwrap();

    let (root_addr, payload_addr, dense_parent_addr, sibling_addrs) = {
        let native = file::libhdf5_open(&dense_path);
        let root = c_object::header_address(&native, "/");
        let payload = c_object::header_address(&native, "payload");
        let parent = c_object::header_address(&native, "dense_parent");
        let siblings = (0..8)
            .map(|index| c_object::header_address(&native, &format!("dense_parent/sib_{index:02}")))
            .collect::<Vec<_>>();
        native.close().unwrap();
        (root, payload, parent, siblings)
    };

    {
        let pure = session::open_rw(&dense_path).unwrap();
        pure.copy("payload", "dense_parent/copied").unwrap();
        pure.root().delete("slot").unwrap();
        pure.copy("payload", "slot").unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let (dense_copied_addr, replaced_slot_addr) = {
        let native = libhdf5::File::open_rw(&dense_path).unwrap();
        assert_eq!(c_object::header_address(&native, "/"), root_addr);
        assert_eq!(c_object::header_address(&native, "payload"), payload_addr);
        assert_eq!(
            c_object::header_address(&native, "dense_parent"),
            dense_parent_addr
        );
        for (index, &expected_addr) in sibling_addrs.iter().enumerate() {
            assert_eq!(
                c_object::header_address(&native, &format!("dense_parent/sib_{index:02}")),
                expected_addr
            );
        }
        let dense_copied_addr = c_object::header_address(&native, "dense_parent/copied");
        let replaced_slot_addr = c_object::header_address(&native, "slot");
        assert_eq!(
            native.dataset("slot").unwrap().read_raw::<i32>().unwrap(),
            [500, 600, 700]
        );
        let dense = native.group("dense_parent").unwrap();
        assert_eq!(
            dense.dataset("copied").unwrap().read_raw::<i32>().unwrap(),
            [500, 600, 700]
        );
        for index in 0..8 {
            assert_eq!(
                dense
                    .dataset(&format!("sib_{index:02}"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [index]
            );
        }
        dense
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([1])
            .create("from_c")
            .unwrap()
            .write_raw(&[88_i32])
            .unwrap();
        drop(dense);
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([1])
            .create("after_replace")
            .unwrap()
            .write_raw(&[42_i32])
            .unwrap();
        native.close().unwrap();
        (dense_copied_addr, replaced_slot_addr)
    };
    assert_v2_header_sector_and_continuation_ready(&dense_path, dense_copied_addr);
    assert_v2_header_sector_and_continuation_ready(&dense_path, replaced_slot_addr);

    let dense_reopened = File::open(&dense_path).unwrap();
    assert_eq!(
        dense_reopened
            .dataset("dense_parent/from_c")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [88]
    );
    assert_eq!(
        dense_reopened
            .dataset("after_replace")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [42]
    );
    dense_reopened.close().unwrap();
}

fn assert_v2_header_sector_and_continuation_ready(path: &Path, header_addr: u64) {
    let bytes = fs::read(path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let widths = located.widths;
    let offset = usize::try_from(header_addr).unwrap();
    let (root, chunk_len) = ObjectHeaderRootChunk::parse_prefix(&bytes[offset..]).unwrap();
    let span = FileRange::new(PhysicalAddress::new(header_addr), chunk_len as u64).unwrap();
    assert!(
        span.within_single_physical_sector(),
        "copied header chunk 0 at {span:?} crosses a 512-byte sector boundary"
    );
    let prefix = root.prefix().prefix();
    let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0).unwrap();
    assert!(
        span.length() >= min_len as u64,
        "copied header chunk 0 length {} is below minimum continuation-capable chunk 0 length {min_len}",
        span.length()
    );
}

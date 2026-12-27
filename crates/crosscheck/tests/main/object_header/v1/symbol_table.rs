#![cfg(feature = "libhdf5")]

use std::fs;
use std::path::Path;

use hdf5_pure::{AttrValue, Error, File, SuperblockVersion};
use hdf5_pure_format::__private::{AccessMode, FormatWidths};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::{
    AddressMap, ImageFormat, ObjectPath, PhysicalView, superblock,
};
use test_util_hdf5::absence;
use test_util_hdf5::file;
use test_util_hdf5::numeric::ByteOrder;
use test_util_hdf5::session;

fn resolve_header_address(path: &Path, object_path: &str) -> u64 {
    let bytes = fs::read(path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let parsed = ObjectPath::parse(object_path);
    let widths = FormatWidths::from_sizes(
        located.superblock.offset_size().get(),
        located.superblock.length_size().get(),
    )
    .unwrap();
    let format = ImageFormat::new(
        widths,
        AddressMap::from_effective_base(located.superblock.base_address()),
    );
    group_v2::resolve_path_any(
        PhysicalView::with_format(bytes.as_slice(), format),
        AccessMode::ReadOnly,
        &located.superblock,
        &parsed,
    )
    .unwrap()
}

fn v0_root_scratch_pad_tail(path: &Path) -> [u8; 24] {
    let bytes = fs::read(path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    assert_eq!(located.superblock.version(), SuperblockVersion::Zero);
    let offset_size = usize::from(located.superblock.offset_size().get());
    let length_size = usize::from(located.superblock.length_size().get());
    let tail_start = located.address.get() as usize + 24 + 5 * offset_size + length_size;
    bytes[tail_start..tail_start + 24].try_into().unwrap()
}

#[test]
fn libhdf5_earliest_symbol_table_conversions_stay_fixed_and_libhdf5_reads_and_edits_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_stab_convert.h5");

    {
        let native = file::libhdf5_create_earliest(&path);
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let f64_le = ByteOrder::LittleEndian.f64_datatype();

        let keep = native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([3])
            .create("keep")
            .unwrap();
        keep.write_raw(&[1_i32, 2, 3]).unwrap();
        drop(keep);

        let replace_me = native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("replace_me")
            .unwrap();
        replace_me.write_raw(&[10_i32, 20]).unwrap();
        drop(replace_me);

        let delete_me = native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .shape([2])
            .create("delete_me")
            .unwrap();
        delete_me.write_raw(&[1.5_f64, 2.5]).unwrap();
        drop(delete_me);

        native.link_soft("keep", "soft_keep").unwrap();
        native
            .new_attr::<i32>()
            .shape(())
            .create("root_orig")
            .unwrap()
            .write_scalar(&7_i32)
            .unwrap();

        let nested = native.create_group("nested").unwrap();
        nested
            .new_attr::<i32>()
            .shape(())
            .create("nested_orig")
            .unwrap()
            .write_scalar(&11_i32)
            .unwrap();
        let inner = nested
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("inner")
            .unwrap();
        inner.write_raw(&[30_i32, 40]).unwrap();
        drop(inner);
        drop(nested);
        native.close().unwrap();
    }

    let root_before = {
        let pure = File::open(&path).unwrap();
        assert_eq!(pure.superblock().version(), SuperblockVersion::Zero);
        let addr = pure.superblock().root_group_address().get();
        pure.close().unwrap();
        addr
    };
    let nested_before = resolve_header_address(&path, "nested");
    let keep_before = resolve_header_address(&path, "keep");
    let inner_before = resolve_header_address(&path, "nested/inner");

    {
        let session = session::open_rw(&path).unwrap();
        session
            .root()
            .create_dataset("added_top", |b| {
                b.with_data::<i32>(&[100, 200, 300]);
            })
            .unwrap();
        session.root().create_group("added_group").unwrap();
        session
            .group("added_group")
            .unwrap()
            .create_dataset("leaf", |b| {
                b.with_data::<f64>(&[9.25, 10.75]);
            })
            .unwrap();
        session.root().delete("replace_me").unwrap();
        session
            .root()
            .create_dataset("replace_me", |b| {
                b.with_data::<i32>(&[999, 1000]);
            })
            .unwrap();
        session.root().delete("delete_me").unwrap();
        session
            .root()
            .set_attr("root_added", AttrValue::I32(13))
            .unwrap();

        session
            .group("nested")
            .unwrap()
            .create_dataset("nested_added", |b| {
                b.with_data::<i32>(&[50, 60]);
            })
            .unwrap();
        session
            .group("nested")
            .unwrap()
            .set_attr("nested_added_attr", AttrValue::String("converted".into()))
            .unwrap();
        session
            .dataset("nested/inner")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[300, 400]);
            })
            .unwrap();

        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "/"), root_before);
    assert_eq!(resolve_header_address(&path, "nested"), nested_before);
    assert_eq!(resolve_header_address(&path, "keep"), keep_before);
    assert_eq!(resolve_header_address(&path, "nested/inner"), inner_before);
    assert_eq!(v0_root_scratch_pad_tail(&path), [0u8; 24]);

    {
        let native = file::libhdf5_open(&path);
        assert_eq!(
            native.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            native
                .dataset("soft_keep")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            native
                .dataset("added_top")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [100, 200, 300]
        );
        assert_eq!(
            native
                .dataset("added_group/leaf")
                .unwrap()
                .read_raw::<f64>()
                .unwrap(),
            [9.25, 10.75]
        );
        assert_eq!(
            native
                .dataset("replace_me")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [999, 1000]
        );
        absence::assert_libhdf5_absent(&native.dataset("delete_me").unwrap_err(), "delete_me");
        assert_eq!(
            native
                .attr("root_orig")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            7
        );
        assert_eq!(
            native
                .attr("root_added")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            13
        );
        let nested = native.group("nested").unwrap();
        assert_eq!(
            nested
                .attr("nested_orig")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            11
        );
        assert_eq!(
            nested.dataset("inner").unwrap().read_raw::<i32>().unwrap(),
            [300, 400]
        );
        assert_eq!(
            nested
                .dataset("nested_added")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [50, 60]
        );
        drop(nested);
        native.close().unwrap();
    }

    {
        let native_rw = libhdf5::File::open_rw(&path).unwrap();
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let by_c = native_rw
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("created_by_libhdf5")
            .unwrap();
        by_c.write_raw(&[777_i32, 888]).unwrap();
        drop(by_c);

        let c_group = native_rw.create_group("group_by_libhdf5").unwrap();
        c_group
            .new_attr::<i32>()
            .shape(())
            .create("c_attr")
            .unwrap()
            .write_scalar(&55_i32)
            .unwrap();
        drop(c_group);

        let nested = native_rw.group("nested").unwrap();
        let nested_by_c = nested
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("nested_by_libhdf5")
            .unwrap();
        nested_by_c.write_raw(&[123_i32, 456]).unwrap();
        drop(nested_by_c);
        drop(nested);
        native_rw.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    assert_eq!(pure.superblock().root_group_address().get(), root_before);
    assert_eq!(
        pure.dataset("created_by_libhdf5")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [777, 888]
    );
    assert_eq!(
        pure.group("group_by_libhdf5").unwrap().attrs().unwrap()["c_attr"],
        AttrValue::I32(55)
    );
    assert_eq!(
        pure.dataset("nested/nested_by_libhdf5")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [123, 456]
    );
    assert_eq!(
        pure.group("nested").unwrap().attrs().unwrap()["nested_added_attr"],
        AttrValue::String("converted".into())
    );
    pure.close().unwrap();
}

#[test]
fn libhdf5_earliest_symbol_table_dense_conversion_stays_fixed_and_libhdf5_edits_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_stab_dense.h5");

    {
        let native = file::libhdf5_create_earliest(&path);
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let grp = native.create_group("many").unwrap();
        for idx in 0..4_i32 {
            let ds = grp
                .new_dataset_builder()
                .empty_as(&i32_le)
                .shape([1])
                .create(format!("d{idx:02}").as_str())
                .unwrap();
            ds.write_raw(&[idx]).unwrap();
            drop(ds);
        }
        drop(grp);
        native.close().unwrap();
    }

    let many_before = resolve_header_address(&path, "many");

    {
        let session = session::open_rw(&path).unwrap();
        let grp = session.group("many").unwrap();
        for idx in 4..12_i32 {
            let name = format!("d{idx:02}");
            grp.create_dataset(&name, |b| {
                b.with_data::<i32>(&[idx]);
            })
            .unwrap();
        }
        drop(grp);
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "many"), many_before);

    {
        let native_rw = libhdf5::File::open_rw(&path).unwrap();
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let grp = native_rw.group("many").unwrap();
        for idx in 0..12_i32 {
            assert_eq!(
                grp.dataset(&format!("d{idx:02}"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [idx]
            );
        }
        let c_ds = grp
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([1])
            .create("d12")
            .unwrap();
        c_ds.write_raw(&[12_i32]).unwrap();
        drop(c_ds);
        drop(grp);
        native_rw.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "many"), many_before);
    let pure = File::open(&path).unwrap();
    for idx in 0..=12_i32 {
        assert_eq!(
            pure.dataset(&format!("many/d{idx:02}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            [idx]
        );
    }
    pure.close().unwrap();
}

#[test]
fn libhdf5_earliest_deleting_symbol_table_subtree_preserves_hard_linked_survivor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_stab_delete_subtree.h5");

    {
        let native = file::libhdf5_create_earliest(&path);
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let doomed = native.create_group("doomed").unwrap();
        let deep = doomed.create_group("deep").unwrap();

        let shared = deep
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([3])
            .create("shared")
            .unwrap();
        shared.write_raw(&[10_i32, 20, 30]).unwrap();
        drop(shared);

        let local = deep
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("local")
            .unwrap();
        local.write_raw(&[40_i32, 50]).unwrap();
        drop(local);

        drop(deep);
        drop(doomed);
        native.link_hard("doomed/deep/shared", "surviving").unwrap();
        native.close().unwrap();
    }

    let root_before = resolve_header_address(&path, "/");
    let surviving_before = resolve_header_address(&path, "surviving");

    {
        let session = session::open_rw(&path).unwrap();
        session.root().delete("doomed").unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "/"), root_before);
    assert_eq!(resolve_header_address(&path, "surviving"), surviving_before);
    assert_eq!(v0_root_scratch_pad_tail(&path), [0u8; 24]);

    {
        let native_rw = libhdf5::File::open_rw(&path).unwrap();
        absence::assert_libhdf5_absent(&native_rw.group("doomed").unwrap_err(), "doomed");
        assert_eq!(
            native_rw
                .dataset("surviving")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [10, 20, 30]
        );
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let after = native_rw
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([1])
            .create("post_delete")
            .unwrap();
        after.write_raw(&[88_i32]).unwrap();
        drop(after);
        native_rw.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("surviving").unwrap().read::<i32>().unwrap(),
        [10, 20, 30]
    );
    assert_eq!(
        pure.dataset("post_delete").unwrap().read::<i32>().unwrap(),
        [88]
    );
    pure.close().unwrap();
}

#[test]
fn libhdf5_earliest_multi_link_symbol_table_rejects_conversion_and_allows_attribute_edits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_stab_multi_link.h5");

    {
        let native = file::libhdf5_create_earliest(&path);
        let i32_le = ByteOrder::LittleEndian.i32_datatype();
        let shared_grp = native.create_group("g1").unwrap();
        let leaf = shared_grp
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2])
            .create("leaf")
            .unwrap();
        leaf.write_raw(&[3_i32, 4]).unwrap();
        drop(leaf);
        drop(shared_grp);
        native.link_hard("g1", "g2").unwrap();
        native.close().unwrap();
    }

    let shared_addr = resolve_header_address(&path, "g1");
    assert_eq!(resolve_header_address(&path, "g2"), shared_addr);
    let before = fs::read(&path).unwrap();

    {
        let session = session::open_rw(&path).unwrap();
        session
            .group("g1")
            .unwrap()
            .create_dataset("blocked", |b| {
                b.with_data::<i32>(&[5]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        let Error::EditUnsupported(reason) = err else {
            panic!("expected EditUnsupported, got {err:?}");
        };
        assert_eq!(
            reason,
            "cannot convert a symbol-table group with multiple hard links"
        );
        session.close().unwrap();
    }
    assert_eq!(fs::read(&path).unwrap(), before);

    {
        let session = session::open_rw(&path).unwrap();
        session
            .group("g1")
            .unwrap()
            .set_attr("shared_attr", AttrValue::I32(42))
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "g1"), shared_addr);
    assert_eq!(resolve_header_address(&path, "g2"), shared_addr);

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native
            .group("g2")
            .unwrap()
            .attr("shared_attr")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        42
    );
    assert_eq!(
        native
            .dataset("g2/leaf")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [3, 4]
    );
    native.close().unwrap();
}

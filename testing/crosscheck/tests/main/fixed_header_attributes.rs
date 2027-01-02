#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure::{AttrValue, File, FileBuilder, FileSpaceSettings, LibVer, MaxExtent, Object};
use libhdf5::types::{VarLenArray, VarLenUnicode};
use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};
use test_util_hdf5::__private::heap_members::MemberLifetime;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;
use test_util_hdf5::session;

use crate::test_util::c_object;

#[test]
fn libhdf5_reads_fixed_address_attribute_edits_across_option_a_split_and_body_switch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_attr_lifecycle.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        native
            .new_attr::<i64>()
            .create("root_tag")
            .unwrap()
            .write_scalar(&1_i64)
            .unwrap();
        let grp = native.create_group("grp").unwrap();
        grp.new_attr::<i64>()
            .create("grp_tag")
            .unwrap()
            .write_scalar(&2_i64)
            .unwrap();
        let ds = grp
            .new_dataset_builder()
            .with_data(&[10_i32, 20, 30, 40])
            .create("data")
            .unwrap();
        ds.new_attr::<i64>()
            .create("ds_tag")
            .unwrap()
            .write_scalar(&3_i64)
            .unwrap();
        native.close().unwrap();
    }

    let (root_addr, grp_addr, ds_addr) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "/"),
            c_object::header_address(&native, "grp"),
            c_object::header_address(&native, "grp/data"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let pure = session::open_rw(&path).unwrap();
        pure.root()
            .set_attr("root_tag", AttrValue::I64(10))
            .unwrap();
        pure.group("grp")
            .unwrap()
            .set_attr("grp_tag", AttrValue::I64(20))
            .unwrap();
        pure.dataset("grp/data")
            .unwrap()
            .set_attr("ds_tag", AttrValue::I64(30))
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("grp/data")
            .unwrap()
            .set_attr("long_a", AttrValue::String("a".repeat(360)))
            .unwrap();
        pure.group("grp")
            .unwrap()
            .set_attr("vl", AttrValue::VarLenString("group_vlen".into()))
            .unwrap();
        pure.commit().unwrap();

        pure.dataset("grp/data")
            .unwrap()
            .set_attr("long_b", AttrValue::String("b".repeat(420)))
            .unwrap();
        pure.commit().unwrap();

        let mut ds = pure.dataset("grp/data").unwrap();
        for i in 0..10 {
            ds.set_attr(&format!("dense_{i}"), AttrValue::I64(i))
                .unwrap();
        }
        drop(ds);
        pure.commit().unwrap();

        let mut ds = pure.dataset("grp/data").unwrap();
        for i in 0..9 {
            ds.remove_attr(&format!("dense_{i}")).unwrap();
        }
        drop(ds);
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "/"), root_addr);
    assert_eq!(c_object::header_address(&native, "grp"), grp_addr);
    assert_eq!(c_object::header_address(&native, "grp/data"), ds_addr);
    assert_eq!(
        native
            .attr("root_tag")
            .unwrap()
            .read_scalar::<i64>()
            .unwrap(),
        10
    );
    let grp = native.group("grp").unwrap();
    assert_eq!(
        grp.attr("grp_tag").unwrap().read_scalar::<i64>().unwrap(),
        20
    );
    assert_eq!(
        grp.attr("vl")
            .unwrap()
            .read_scalar::<VarLenUnicode>()
            .unwrap()
            .as_str(),
        "group_vlen"
    );
    let ds = grp.dataset("data").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
    assert_eq!(ds.attr("ds_tag").unwrap().read_scalar::<i64>().unwrap(), 30);
    assert_eq!(ds.attr("dense_9").unwrap().read_scalar::<i64>().unwrap(), 9);
    absence::assert_libhdf5_absent(&ds.attr("dense_0").unwrap_err(), "grp/data/@dense_0");
    drop(ds);
    drop(grp);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_multi_hard_link_attribute_edits_staged_through_distinct_paths_in_one_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_hard_link_merge.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        native
            .new_dataset_builder()
            .with_data(&[1_i32, 2, 3])
            .create("ds_a")
            .unwrap();
        native.link_hard("ds_a", "ds_b").unwrap();
        native.create_group("grp_a").unwrap();
        native.link_hard("grp_a", "grp_b").unwrap();
        native.close().unwrap();
    }

    let (ds_addr, grp_addr) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "ds_a"),
            c_object::header_address(&native, "grp_a"),
        );
        assert_eq!(c_object::header_address(&native, "ds_b"), addrs.0);
        assert_eq!(c_object::header_address(&native, "grp_b"), addrs.1);
        native.close().unwrap();
        addrs
    };

    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("ds_a")
            .unwrap()
            .set_attr("shared", AttrValue::I64(1))
            .unwrap();
        pure.dataset("ds_b")
            .unwrap()
            .set_attr("shared", AttrValue::I64(2))
            .unwrap();
        pure.dataset("ds_a")
            .unwrap()
            .set_attr("extra", AttrValue::String("from_a".into()))
            .unwrap();
        pure.group("grp_a")
            .unwrap()
            .set_attr("gkey", AttrValue::I64(10))
            .unwrap();
        pure.group("grp_b")
            .unwrap()
            .set_attr("gkey", AttrValue::I64(20))
            .unwrap();
        pure.group("grp_a")
            .unwrap()
            .set_attr("gextra", AttrValue::String("g".repeat(300)))
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    for ds_name in ["ds_a", "ds_b"] {
        let ds = pure.dataset(ds_name).unwrap();
        assert_eq!(
            test_util_hdf5::attr::attrs_map(ds.attrs().unwrap())["shared"],
            AttrValue::I64(2)
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(ds.attrs().unwrap())["extra"],
            AttrValue::String("from_a".into())
        );
    }
    for grp_name in ["grp_a", "grp_b"] {
        let grp = pure.group(grp_name).unwrap();
        assert_eq!(
            test_util_hdf5::attr::attrs_map(grp.attrs().unwrap())["gkey"],
            AttrValue::I64(20)
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(grp.attrs().unwrap())["gextra"],
            AttrValue::String("g".repeat(300))
        );
    }
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "ds_a"), ds_addr);
    assert_eq!(c_object::header_address(&native, "ds_b"), ds_addr);
    assert_eq!(c_object::header_address(&native, "grp_a"), grp_addr);
    assert_eq!(c_object::header_address(&native, "grp_b"), grp_addr);
    for ds_name in ["ds_a", "ds_b"] {
        let ds = native.dataset(ds_name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3]);
        assert_eq!(ds.attr("shared").unwrap().read_scalar::<i64>().unwrap(), 2);
    }
    for grp_name in ["grp_a", "grp_b"] {
        let grp = native.group(grp_name).unwrap();
        assert_eq!(grp.attr("gkey").unwrap().read_scalar::<i64>().unwrap(), 20);
    }
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_stored_object_and_region_references_unchanged_after_fixed_header_attribute_edits()
{
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_refs.h5");
    let lifetime = MemberLifetime::write(&path);
    {
        let native = file::libhdf5_open_rw(&path);
        let grp = native.create_group("target_group").unwrap();
        grp.new_attr::<i32>()
            .create("state")
            .unwrap()
            .write_scalar(&1_i32)
            .unwrap();
        let data_ref = ObjectReference1::create(&native, "data").unwrap();
        let grp_ref = ObjectReference1::create(&native, "target_group").unwrap();
        native
            .new_dataset::<ObjectReference1>()
            .shape([2])
            .create("obj_refs")
            .unwrap()
            .write(&[data_ref, grp_ref])
            .unwrap();
        let holder = native
            .new_dataset_builder()
            .with_data(&[0_i32])
            .create("dim_holder")
            .unwrap();
        holder
            .new_attr::<VarLenArray<ObjectReference1>>()
            .shape([1])
            .create("DIMENSION_LIST")
            .unwrap()
            .write(&[VarLenArray::from_slice(&[data_ref])])
            .unwrap();
        drop(holder);
        native.close().unwrap();
    }

    let (data_addr, grp_addr, raw_refs_before) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "data"),
            c_object::header_address(&native, "target_group"),
        );
        native.close().unwrap();
        let pure = File::open(&path).unwrap();
        let raw = pure.dataset("obj_refs").unwrap().read_raw().unwrap();
        pure.close().unwrap();
        (addrs.0, addrs.1, raw)
    };

    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("data")
            .unwrap()
            .set_attr("step1", AttrValue::I64(1))
            .unwrap();
        pure.group("target_group")
            .unwrap()
            .set_attr("state", AttrValue::I32(2))
            .unwrap();
        pure.commit().unwrap();

        pure.dataset("data")
            .unwrap()
            .set_attr("split_payload", AttrValue::String("s".repeat(360)))
            .unwrap();
        pure.group("target_group")
            .unwrap()
            .set_attr("split_group", AttrValue::String("g".repeat(360)))
            .unwrap();
        pure.commit().unwrap();

        pure.dataset("data")
            .unwrap()
            .set_attr("switch_payload", AttrValue::String("t".repeat(420)))
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("obj_refs").unwrap().read_raw().unwrap(),
        raw_refs_before
    );
    let objects = pure.dataset("obj_refs").unwrap().dereference().unwrap();
    assert_eq!(objects.len(), 2);
    let Object::Dataset(ref ds) = objects[0] else {
        panic!("expected dataset reference, got {:?}", objects[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![7, 11, 13, 17]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(ds.attrs().unwrap())["step1"],
        AttrValue::I64(1)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(ds.attrs().unwrap())["switch_payload"],
        AttrValue::String("t".repeat(420))
    );
    let Object::Group(ref grp) = objects[1] else {
        panic!("expected group reference, got {:?}", objects[1]);
    };
    assert_eq!(
        test_util_hdf5::attr::attrs_map(grp.attrs().unwrap())["state"],
        AttrValue::I32(2)
    );
    drop(objects);
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "data"), data_addr);
    assert_eq!(c_object::header_address(&native, "target_group"), grp_addr);
    lifetime.original().assert_region(&native);
    lifetime.retained().assert_region(&native);
    let refs = native
        .dataset("obj_refs")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let object = refs[0].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected dereferenced dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), [7, 11, 13, 17]);
    assert_eq!(ds.attr("step1").unwrap().read_scalar::<i64>().unwrap(), 1);
    drop(ds);
    let object = refs[1].dereference(&native).unwrap();
    let ReferencedObject::Group(grp) = object else {
        panic!("expected dereferenced group, got {object:?}");
    };
    assert_eq!(grp.attr("state").unwrap().read_scalar::<i32>().unwrap(), 2);
    drop(grp);
    let dim_list = native
        .dataset("dim_holder")
        .unwrap()
        .attr("DIMENSION_LIST")
        .unwrap()
        .read_raw::<VarLenArray<ObjectReference1>>()
        .unwrap();
    let object = dim_list[0][0].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected DIMENSION_LIST dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), [7, 11, 13, 17]);
    drop(ds);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_immediate_append_after_fixed_header_attribute_split() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split_then_append.h5");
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
        .set_attr("unit", AttrValue::String("m/s".into()));
    builder.write(&path).unwrap();

    let addr_before = {
        let native = file::libhdf5_open(&path);
        let addr = c_object::header_address(&native, "series");
        native.close().unwrap();
        addr
    };

    {
        let pure = session::open_rw(&path).unwrap();
        let mut ds = pure.dataset("series").unwrap();
        ds.set_attr("description", AttrValue::String("d".repeat(360)))
            .unwrap();
        pure.commit().unwrap();
        ds.append(&[5, 6, 7, 8]).unwrap();
        ds.set_attr("count", AttrValue::I64(8)).unwrap();
        pure.commit().unwrap();
        ds.append(&[9, 10]).unwrap();
        drop(ds);
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "series"), addr_before);
    let ds = native.dataset("series").unwrap();
    assert_eq!(
        ds.read_raw::<i32>().unwrap(),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    assert_eq!(ds.attr("count").unwrap().read_scalar::<i64>().unwrap(), 8);
    drop(ds);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_interleaved_fixed_header_attribute_and_legacy_commits_with_references() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interleaved_coexistence.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let grp = native.create_group("g").unwrap();
        grp.new_dataset_builder()
            .with_data(&[42_i32])
            .create("target")
            .unwrap();
        let r = ObjectReference1::create(&native, "g/target").unwrap();
        native
            .new_dataset::<ObjectReference1>()
            .shape([1])
            .create("refs")
            .unwrap()
            .write(&[r])
            .unwrap();
        native.close().unwrap();
    }

    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("g/target")
            .unwrap()
            .set_attr("phase", AttrValue::I64(1))
            .unwrap();
        pure.commit().unwrap();

        pure.group("g")
            .unwrap()
            .create_dataset("sibling", |b| {
                b.with_data::<i32>(&[99]);
            })
            .unwrap();
        pure.commit().unwrap();

        pure.dataset("g/target")
            .unwrap()
            .set_attr("phase", AttrValue::I64(2))
            .unwrap();
        pure.dataset("g/target")
            .unwrap()
            .set_attr("big", AttrValue::String("z".repeat(320)))
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    let refs = native
        .dataset("refs")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let object = refs[0].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected dereferenced dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), [42]);
    assert_eq!(ds.attr("phase").unwrap().read_scalar::<i64>().unwrap(), 2);
    assert_eq!(
        native
            .dataset("g/sibling")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [99]
    );
    drop(ds);
    native.close().unwrap();
}

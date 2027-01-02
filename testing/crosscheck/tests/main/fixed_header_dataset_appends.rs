#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure::{
    AttrValue, DeflateLevel, File, FileBuilder, FileSpaceSettings, LibVer, MaxExtent, Object,
};
use libhdf5::types::VarLenArray;
use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};
use test_util_hdf5::__private::heap_members::MemberLifetime;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

use crate::test_util::c_object;

#[test]
fn libhdf5_reads_staged_appends_and_unchanged_object_and_region_references() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_append_refs.h5");
    let lifetime = MemberLifetime::write(&path);
    {
        let native = libhdf5::File::with_options()
            .with_fapl(|fapl| fapl.libver_v110())
            .open_rw(&path)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([8])
            .deflate(6)
            .shape((6..,))
            .create("shared_a")
            .unwrap()
            .write(&[0_i32, 1, 2, 3, 4, 5])
            .unwrap();
        native.link_hard("shared_a", "shared_b").unwrap();

        let data_ref = ObjectReference1::create(&native, "data").unwrap();
        let shared_ref = ObjectReference1::create(&native, "shared_a").unwrap();
        native
            .new_dataset::<ObjectReference1>()
            .shape([2])
            .create("obj_refs")
            .unwrap()
            .write(&[data_ref, shared_ref])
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
            .write(&[VarLenArray::from_slice(&[shared_ref])])
            .unwrap();
        drop(holder);
        native.close().unwrap();
    }

    let (data_addr, shared_addr, raw_refs_before) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "data"),
            c_object::header_address(&native, "shared_a"),
        );
        assert_eq!(c_object::header_address(&native, "shared_b"), addrs.1);
        native.close().unwrap();
        let pure = File::open(&path).unwrap();
        let raw = pure.dataset("obj_refs").unwrap().read_raw().unwrap();
        pure.close().unwrap();
        (addrs.0, addrs.1, raw)
    };

    let expected: Vec<i32> = (100..118).collect();
    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("shared_a")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[100, 101, 102, 103, 104, 105]);
            })
            .unwrap();
        pure.dataset("shared_b")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[106, 107, 108, 109]);
            })
            .unwrap();
        pure.dataset("shared_a")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[110, 111, 112, 113, 114, 115, 116, 117]);
            })
            .unwrap();
        pure.dataset("shared_b")
            .unwrap()
            .set_attr("note", AttrValue::String("n".repeat(320)))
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
    let Object::Dataset(ref ds_shared) = objects[1] else {
        panic!("expected dataset reference, got {:?}", objects[1]);
    };
    assert_eq!(ds_shared.read::<i32>().unwrap(), expected);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(ds_shared.attrs().unwrap())["note"],
        AttrValue::String("n".repeat(320))
    );
    drop(objects);
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "data"), data_addr);
    assert_eq!(c_object::header_address(&native, "shared_a"), shared_addr);
    assert_eq!(c_object::header_address(&native, "shared_b"), shared_addr);
    lifetime.original().assert_region(&native);
    lifetime.retained().assert_region(&native);
    for link in ["shared_a", "shared_b"] {
        assert_eq!(
            native.dataset(link).unwrap().read_raw::<i32>().unwrap(),
            expected
        );
    }
    let refs = native
        .dataset("obj_refs")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let object = refs[1].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected dereferenced dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), expected);
    drop(ds);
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
    assert_eq!(ds.read_raw::<i32>().unwrap(), expected);
    drop(ds);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_interleaved_staged_and_immediate_appends_on_split_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interleaved_split_appends.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("single")
        .with_data::<i32>(&[1, 2])
        .with_chunks(&[8])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_deflate(DeflateLevel::Six);
    builder
        .create_dataset("fixed")
        .with_data::<i32>(&[10, 20, 30])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(20).unwrap()])
        .with_deflate(DeflateLevel::Six);
    builder
        .create_dataset("extensible")
        .with_data::<i32>(&[100, 200, 300])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_deflate(DeflateLevel::Six);
    builder.write(&path).unwrap();

    let (single_addr, fixed_addr, extensible_addr) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "single"),
            c_object::header_address(&native, "fixed"),
            c_object::header_address(&native, "extensible"),
        );
        native.close().unwrap();
        addrs
    };

    {
        let pure = session::open_rw(&path).unwrap();
        for (name, extra) in [
            ("single", vec![3, 4]),
            ("fixed", vec![40, 50]),
            ("extensible", vec![400, 500]),
        ] {
            let mut ds = pure.dataset(name).unwrap();
            ds.append_staged(|b| {
                b.append::<i32>(&extra);
            })
            .unwrap();
            ds.set_attr("pad", AttrValue::String("x".repeat(320)))
                .unwrap();
            drop(ds);
        }
        pure.commit().unwrap();

        {
            let mut ds = pure.dataset("single").unwrap();
            ds.append(&[5, 6]).unwrap();
            let mut appender = ds.buffered_appender().unwrap();
            appender.append(&[7, 8]).unwrap();
            appender.finish().unwrap();
        }
        {
            let mut ds = pure.dataset("fixed").unwrap();
            ds.append(&[60, 70, 80]).unwrap();
            let mut appender = ds.buffered_appender().unwrap();
            appender.append(&[90, 100, 110, 120]).unwrap();
            appender.finish().unwrap();
        }
        {
            let mut ds = pure.dataset("extensible").unwrap();
            ds.append(&[600, 700, 800]).unwrap();
            let mut appender = ds.buffered_appender().unwrap();
            appender.append(&[900, 1000, 1100, 1200]).unwrap();
            appender.finish().unwrap();
        }

        pure.dataset("fixed")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[130, 140]);
            })
            .unwrap();
        pure.dataset("extensible")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[1300, 1400, 1500]);
            })
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "single"), single_addr);
    assert_eq!(c_object::header_address(&native, "fixed"), fixed_addr);
    assert_eq!(
        c_object::header_address(&native, "extensible"),
        extensible_addr
    );
    assert_eq!(
        native.dataset("single").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        native.dataset("fixed").unwrap().read_raw::<i32>().unwrap(),
        (10..=140).step_by(10).collect::<Vec<_>>()
    );
    assert_eq!(
        native
            .dataset("extensible")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        (100..=1500).step_by(100).collect::<Vec<_>>()
    );
    native.close().unwrap();
}

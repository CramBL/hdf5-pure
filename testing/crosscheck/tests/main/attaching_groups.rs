#![cfg(feature = "libhdf5")]

use core::panic::AssertUnwindSafe;
use std::panic;

use hdf5_pure::AttrValue;
use hdf5_pure::FileBuilder;
use hdf5_pure::LibVer;

#[test]
fn c_reads_attached_and_chained_group_hierarchies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("groups.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    builder.create_group_with("attached", |group| {
        group.set_attr("version", AttrValue::I32(7));
        group.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
        group.create_group_with("nested", |nested| {
            nested.set_attr("scale", AttrValue::F64(0.5));
            nested
                .create_dataset("values")
                .with_data::<f64>(&[4.0, 5.0]);
        });
        let direct = group.create_group("direct");
        direct.create_dataset("data").with_data::<i32>(&[42]);
        direct.set_attr("version", AttrValue::I32(1));
        let panicked = panic::catch_unwind(AssertUnwindSafe(|| {
            group.create_group_with("failed", |failed| {
                failed.create_dataset("data").with_data::<i32>(&[0]);
                panic!("callback panic");
            });
        }));
        assert_eq!(
            panicked.unwrap_err().downcast_ref::<&str>(),
            Some(&"callback panic")
        );
    });
    builder
        .create_group("shed")
        .create_dataset("x")
        .with_data::<i32>(&[2]);
    builder
        .create_group("chained")
        .create_group("leaf")
        .create_dataset("data")
        .with_data::<i32>(&[8, 9]);
    builder.create_group("empty");
    builder.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let mut names = file.member_names().unwrap();
    names.sort();
    assert_eq!(names, ["attached", "chained", "empty", "shed"]);
    assert!(
        file.group("empty")
            .unwrap()
            .member_names()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        file.dataset("shed/x").unwrap().read_raw::<i32>().unwrap(),
        [2]
    );
    let attached = file.group("attached").unwrap();
    let mut names = attached.member_names().unwrap();
    names.sort();
    assert_eq!(names, ["data", "direct", "nested"]);
    assert_eq!(attached.attr_names().unwrap(), ["version"]);
    assert_eq!(
        attached
            .attr("version")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        7
    );
    assert_eq!(
        attached.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3]
    );
    let nested = attached.group("nested").unwrap();
    assert_eq!(nested.member_names().unwrap(), ["values"]);
    assert_eq!(nested.attr_names().unwrap(), ["scale"]);
    assert_eq!(
        nested.attr("scale").unwrap().read_scalar::<f64>().unwrap(),
        0.5
    );
    assert_eq!(
        nested.dataset("values").unwrap().read_raw::<f64>().unwrap(),
        [4.0, 5.0]
    );
    assert_eq!(
        attached
            .dataset("direct/data")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [42]
    );
    assert_eq!(
        attached
            .group("direct")
            .unwrap()
            .attr("version")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        1
    );
    assert_eq!(
        file.dataset("chained/leaf/data")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [8, 9]
    );
}

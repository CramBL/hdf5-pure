#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::{Datatype, DatatypeByteOrder, Error, FixedPointType, FormatError};
use libhdf5::GroupStorageType;
use rstest::rstest;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::{file, user_defined_link};

#[rstest]
#[case::v1_compact_empty(file::libhdf5_create_earliest, false, b"")]
#[case::v1_compact_binary(file::libhdf5_create_earliest, false, b"\x00\xff\x80\x00")]
#[case::v2_compact_empty(file::libhdf5_create_v18, false, b"")]
#[case::v2_compact_binary(file::libhdf5_create_v18, false, b"\x00\xff\x80\x00")]
#[case::v2_dense_empty(file::libhdf5_create_v18, true, b"")]
#[case::v2_dense_binary(file::libhdf5_create_v18, true, b"\x00\xff\x80\x00")]
fn native_groups_with_user_defined_links_list_and_resolve_siblings(
    #[case] create: fn(&Path) -> libhdf5::File,
    #[case] dense: bool,
    #[case] payload: &[u8],
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native_user_defined_links.h5");
    let native = create(&path);

    let mut expected_groups = Vec::new();
    let extra_groups = if dense { 10 } else { 1 };
    for index in 0..extra_groups {
        let name = format!("sub_{index:02}");
        native.create_group(&name).unwrap();
        expected_groups.push(name);
    }
    native
        .new_dataset::<i32>()
        .shape([3])
        .create("values")
        .unwrap()
        .write(&[10, 20, 30])
        .unwrap();
    native
        .commit_datatype("int_type", &libhdf5::Datatype::from_type::<i32>().unwrap())
        .unwrap();
    user_defined_link::create(&native, c"custom", payload);

    let info = native.group("/").unwrap().info().unwrap();
    assert_eq!(info.nlinks, extra_groups as u64 + 3);
    assert_eq!(
        info.storage_type,
        if dense {
            GroupStorageType::Dense
        } else {
            GroupStorageType::Compact
        }
    );
    native.close().unwrap();

    let file = backend.open(&path).unwrap();
    let root = file.root();

    let mut groups = root.groups().unwrap();
    groups.sort();
    assert_eq!(groups, expected_groups);

    let mut iter_groups: Vec<String> = root.iter_groups().unwrap().map(|(name, _)| name).collect();
    iter_groups.sort();
    assert_eq!(iter_groups, expected_groups);

    assert_eq!(root.datasets().unwrap(), vec!["values"]);
    let iter_datasets: Vec<(String, Vec<i32>)> = root
        .iter_datasets()
        .unwrap()
        .map(|(name, dataset)| (name, dataset.read::<i32>().unwrap()))
        .collect();
    assert_eq!(
        iter_datasets,
        vec![(String::from("values"), vec![10, 20, 30])]
    );

    assert_eq!(root.named_datatypes().unwrap(), vec!["int_type"]);

    assert_eq!(
        root.group("sub_00").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(
        root.dataset("values").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
    assert_eq!(
        root.named_datatype("int_type").unwrap(),
        native_i32_datatype()
    );

    let group_err = root.group("custom").err().unwrap();
    assert!(
        matches!(group_err, Error::Format(FormatError::PathNotFound(ref p)) if p == "custom"),
        "expected PathNotFound(\"custom\"), got {group_err:?}"
    );
    let dataset_err = root.dataset("custom").err().unwrap();
    assert!(
        matches!(dataset_err, Error::Format(FormatError::PathNotFound(ref p)) if p == "custom"),
        "expected PathNotFound(\"custom\"), got {dataset_err:?}"
    );
    let dtype_err = root.named_datatype("custom").unwrap_err();
    assert!(
        matches!(dtype_err, Error::Format(FormatError::PathNotFound(ref p)) if p == "custom"),
        "expected PathNotFound(\"custom\"), got {dtype_err:?}"
    );

    drop(root);
    file.close().unwrap();
    dir.close().unwrap();
}

fn native_i32_datatype() -> Datatype {
    let byte_order = if cfg!(target_endian = "big") {
        DatatypeByteOrder::BigEndian
    } else {
        DatatypeByteOrder::LittleEndian
    };
    Datatype::FixedPoint(FixedPointType::new(4, byte_order, true, 0, 32).unwrap())
}

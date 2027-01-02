use alloc::collections::BTreeMap;

use hdf5_pure_core::AttrValue;
use hdf5_pure_engine::File;
use hdf5_pure_mat::userblock;

pub(crate) fn open_verified(bytes: Vec<u8>) -> File {
    userblock::verify_header(&bytes).unwrap();
    File::from_bytes(bytes).unwrap()
}

pub(crate) fn dataset_class(file: &File, path: &str) -> String {
    let attrs = test_util_hdf5::attr::attrs_map(file.dataset(path).unwrap().attrs().unwrap());
    string_attr(&attrs, "MATLAB_class")
}

pub(crate) fn group_class(file: &File, path: &str) -> String {
    let attrs = test_util_hdf5::attr::attrs_map(file.group(path).unwrap().attrs().unwrap());
    string_attr(&attrs, "MATLAB_class")
}

pub(crate) fn string_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> String {
    match attrs.get(key) {
        Some(AttrValue::AsciiString(value) | AttrValue::String(value)) => value.clone(),
        other => panic!("expected string attribute {key:?}, got {other:?}"),
    }
}

pub(crate) fn i32_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> i32 {
    match attrs.get(key) {
        Some(AttrValue::I32(value)) => *value,
        other => panic!("expected i32 attribute {key:?}, got {other:?}"),
    }
}

pub(crate) fn u32_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> u32 {
    match attrs.get(key) {
        Some(AttrValue::U32(value)) => *value,
        other => panic!("expected u32 attribute {key:?}, got {other:?}"),
    }
}

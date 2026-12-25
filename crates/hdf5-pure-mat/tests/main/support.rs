use alloc::collections::BTreeMap;

use hdf5_pure_core::AttrValue;
use hdf5_pure_engine::File;
use hdf5_pure_mat::userblock;

pub fn open_verified(bytes: Vec<u8>) -> File {
    userblock::verify_header(&bytes).unwrap();
    File::from_bytes(bytes).unwrap()
}

pub fn dataset_class(file: &File, path: &str) -> String {
    let attrs = file.dataset(path).unwrap().attrs().unwrap();
    string_attr(&attrs, "MATLAB_class")
}

pub fn group_class(file: &File, path: &str) -> String {
    let attrs = file.group(path).unwrap().attrs().unwrap();
    string_attr(&attrs, "MATLAB_class")
}

pub fn string_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> String {
    match attrs.get(key) {
        Some(AttrValue::AsciiString(value) | AttrValue::String(value)) => value.clone(),
        other => panic!("expected string attribute {key:?}, got {other:?}"),
    }
}

pub fn i32_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> i32 {
    match attrs.get(key) {
        Some(AttrValue::I32(value)) => *value,
        other => panic!("expected i32 attribute {key:?}, got {other:?}"),
    }
}

pub fn u32_attr(attrs: &BTreeMap<String, AttrValue>, key: &str) -> u32 {
    match attrs.get(key) {
        Some(AttrValue::U32(value)) => *value,
        other => panic!("expected u32 attribute {key:?}, got {other:?}"),
    }
}

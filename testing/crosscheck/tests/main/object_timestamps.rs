#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::{
    Datatype, File, FileBuilder, LegacyModificationTime, LegacyUtcTimestamp, ObjectTimes,
    ObjectTimestamps,
};
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use libhdf5::file::LibraryVersion;
use rstest::rstest;
use test_util::checksum;
use test_util::legacy::{self, ObjectMessages};
use test_util::object_header::Message;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::native::file;

#[test]
fn v2_tracked_objects_match_libhdf5_object_info() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2-tracked.h5");
    write_native_v2_tracked_fixture(&path);
    let original_bytes = std::fs::read(&path).unwrap();

    let native = file::libhdf5_open(&path);
    let native_infos: Vec<libhdf5::LocationInfo> = ALL_PATHS
        .iter()
        .map(|object_path| {
            assert_eq!(c_object::header_info(&native, object_path).version, 2);
            native.loc_info_by_name(object_path).unwrap()
        })
        .collect();
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    for (object_path, info) in ALL_PATHS.iter().zip(native_infos) {
        assert!(
            info.btime > 0,
            "{object_path} should have tracked timestamps: {info:?}"
        );
        let expected = ObjectTimes::at(u32::try_from(info.atime).unwrap())
            .with_modification(u32::try_from(info.mtime).unwrap())
            .with_change(u32::try_from(info.ctime).unwrap())
            .with_birth(u32::try_from(info.btime).unwrap());
        assert_eq!(
            read_timestamps(&pure, object_path),
            Some(ObjectTimestamps::V2(expected)),
            "object={object_path}"
        );
    }
    pure.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
    dir.close().unwrap();
}

#[test]
fn v2_untracked_objects_return_none_while_libhdf5_reports_zero_times() {
    let dir = tempfile::tempdir().unwrap();

    let native_path = dir.path().join("v2-untracked-native.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
        .with_fcpl(|p| p.obj_track_times(false))
        .create(&native_path)
        .unwrap();
    native
        .create_group_builder()
        .with_gcpl(|p| p.obj_track_times(false))
        .create("group")
        .unwrap();
    native
        .new_dataset::<i32>()
        .obj_track_times(false)
        .shape([2])
        .create("data")
        .unwrap()
        .write(&[1, 2])
        .unwrap();
    native.close().unwrap();

    let native = file::libhdf5_open(&native_path);
    for object_path in ["/", "/group", "/data"] {
        assert_eq!(c_object::header_info(&native, object_path).version, 2);
        let info = native.loc_info_by_name(object_path).unwrap();
        assert_eq!(
            (info.atime, info.mtime, info.ctime, info.btime),
            (0, 0, 0, 0)
        );
    }
    native.close().unwrap();

    let pure = File::open(&native_path).unwrap();
    for object_path in ["/", "/group", "/data"] {
        assert_eq!(
            read_timestamps(&pure, object_path),
            None,
            "object={object_path}"
        );
    }
    pure.close().unwrap();

    let builder_path = dir.path().join("v2-untracked-builder.h5");
    let mut builder = FileBuilder::new();
    builder.create_group("group");
    builder.create_dataset("data").with_data::<i32>(&[1, 2]);
    builder.commit_datatype("dtype", Datatype::i32());
    builder.write(&builder_path).unwrap();

    let native = file::libhdf5_open(&builder_path);
    for object_path in ALL_PATHS {
        assert_eq!(c_object::header_info(&native, object_path).version, 2);
        let info = native.loc_info_by_name(object_path).unwrap();
        assert_eq!(
            (info.atime, info.mtime, info.ctime, info.btime),
            (0, 0, 0, 0)
        );
    }
    native.close().unwrap();

    let pure = File::open(&builder_path).unwrap();
    for object_path in ALL_PATHS {
        assert_eq!(
            read_timestamps(&pure, object_path),
            None,
            "object={object_path}"
        );
    }
    pure.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn v2_epoch_zero_timestamps_are_distinguished_from_absence_and_accepted_by_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2-epoch-zero.h5");
    write_native_v2_tracked_fixture(&path);

    let native = file::libhdf5_open(&path);
    let addresses: Vec<usize> = ALL_PATHS
        .iter()
        .map(|object_path| usize::try_from(c_object::header_address(&native, object_path)).unwrap())
        .collect();
    native.close().unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    for address in addresses {
        zero_v2_prefix_timestamps(&mut bytes, address);
    }
    std::fs::write(&path, &bytes).unwrap();

    let native = file::libhdf5_open(&path);
    for object_path in ALL_PATHS {
        assert_eq!(c_object::header_info(&native, object_path).version, 2);
        let info = native.loc_info_by_name(object_path).unwrap();
        assert_eq!(
            (info.atime, info.mtime, info.ctime, info.btime),
            (0, 0, 0, 0)
        );
    }
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    for object_path in ALL_PATHS {
        assert_eq!(
            read_timestamps(&pure, object_path),
            Some(ObjectTimestamps::V2(ObjectTimes::at(0))),
            "object={object_path}"
        );
    }
    pure.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn v1_native_earliest_objects_match_libhdf5_object_info() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1-native-earliest.h5");
    let native = file::libhdf5_create_earliest(&path);
    native.create_group("group").unwrap();
    native
        .new_dataset::<i32>()
        .obj_track_times(true)
        .shape([2])
        .create("data")
        .unwrap()
        .write(&[10, 20])
        .unwrap();
    let dtype = libhdf5::Datatype::from_type::<i32>().unwrap();
    native.commit_datatype("dtype", &dtype).unwrap();
    drop(dtype);
    native.close().unwrap();

    let native = file::libhdf5_open(&path);
    let native_infos: Vec<libhdf5::LocationInfo> = ALL_PATHS
        .iter()
        .map(|object_path| {
            assert_eq!(c_object::header_info(&native, object_path).version, 1);
            native.loc_info_by_name(object_path).unwrap()
        })
        .collect();
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    for (object_path, info) in ALL_PATHS.iter().zip(native_infos) {
        assert_eq!((info.atime, info.mtime, info.btime), (0, 0, 0));
        let expected = if *object_path == "/data" {
            assert!(
                info.ctime > 0,
                "{object_path} should carry a v1 modification time: {info:?}"
            );
            Some(ObjectTimestamps::Legacy(
                LegacyModificationTime::EpochSeconds(u32::try_from(info.ctime).unwrap()),
            ))
        } else {
            assert_eq!(
                info.ctime, 0,
                "{object_path} should omit v1 mtime: {info:?}"
            );
            None
        };
        assert_eq!(
            read_timestamps(&pure, object_path),
            expected,
            "object={object_path}"
        );
    }
    pure.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::new_message(
    Message::modification_time(1_700_000_000),
    ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(1_700_000_000)),
    1_700_000_000
)]
#[case::old_message(
    Message::modification_time_old(b"20240229123456"),
    ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap()
    )),
    1_709_210_096
)]
fn v1_legacy_modification_time_messages_match_libhdf5_object_info(
    #[case] message: Message,
    #[case] expected: ObjectTimestamps,
    #[case] expected_seconds: i64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1-legacy-mtime.h5");
    let messages = [message];
    let bytes = legacy::objects_with_messages(ObjectMessages {
        root: &messages,
        group: &messages,
        dataset: &messages,
        datatype: &messages,
    });
    std::fs::write(&path, &bytes).unwrap();

    let native = file::libhdf5_open(&path);
    for object_path in ALL_PATHS {
        assert_eq!(c_object::header_info(&native, object_path).version, 1);
        let info = native.loc_info_by_name(object_path).unwrap();
        assert_eq!(
            (info.atime, info.mtime, info.ctime, info.btime),
            (0, 0, expected_seconds, 0),
            "object={object_path}"
        );
    }
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    for object_path in ALL_PATHS {
        assert_eq!(
            read_timestamps(&pure, object_path),
            Some(expected),
            "object={object_path}"
        );
    }
    pure.close().unwrap();
    dir.close().unwrap();
}

fn write_native_v2_tracked_fixture(path: &Path) {
    let native = file::libhdf5_create_v18(path);
    native
        .create_group_builder()
        .with_gcpl(|p| p.obj_track_times(true))
        .create("group")
        .unwrap();
    native
        .new_dataset::<i32>()
        .obj_track_times(true)
        .shape([2])
        .create("data")
        .unwrap()
        .write(&[1, 2])
        .unwrap();
    let dtype = libhdf5::Datatype::from_type::<i32>().unwrap();
    native.commit_datatype("dtype", &dtype).unwrap();
    drop(dtype);
    native.close().unwrap();
}

fn read_timestamps(file: &File, path: &str) -> Option<ObjectTimestamps> {
    match path {
        "/" => file.root().timestamps().unwrap(),
        "/group" => file.group("group").unwrap().timestamps().unwrap(),
        "/data" => file.dataset("data").unwrap().timestamps().unwrap(),
        "/dtype" => file.root().named_datatype_timestamps("dtype").unwrap(),
        other => panic!("unexpected object path {other:?}"),
    }
}

fn zero_v2_prefix_timestamps(bytes: &mut [u8], header_offset: usize) {
    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&bytes[header_offset..]).unwrap();
    assert!(parsed.prefix().times.is_some());
    let chunk0_len = parsed.chunk0_len().unwrap();
    let frame = &mut bytes[header_offset..header_offset + chunk0_len];
    frame[V2_TIMES_OFFSET..V2_TIMES_OFFSET + V2_TIMES_LEN].fill(0);
    checksum::restamp_frame(frame);
}

const ALL_PATHS: [&str; 4] = ["/", "/group", "/data", "/dtype"];

// Section `subsubsec_fmt4_dataobject_hdr_prefix_two`, version 4.0: signature(4) + version(1) +
// flags(1) precede the four 32-bit timestamps (16 bytes).
const V2_TIMES_OFFSET: usize = 6;
const V2_TIMES_LEN: usize = 16;

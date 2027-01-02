use hdf5_pure::{
    Datatype, Error, File, FileBuilder, FormatError, LegacyModificationTime, LegacyUtcTimestamp,
    Object, ObjectTimes, ObjectTimestamps, SoftLink,
};
use rstest::rstest;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::fractal_heap;
use test_util::group_info::{self as group_info_bytes, HeaderVersion, Userblock};
use test_util::image::Image;
use test_util::legacy::{self, ObjectMessages};
use test_util::link_info::{self, Body as LinkInfoBody};
use test_util::link_message::HardLink;
use test_util::object_header::v1::Header as V1Header;
use test_util::object_header::v2::{Header as V2Header, Timestamps};
use test_util::object_header::{Message, MessageFlags, MessageType};
use test_util::shared_message::{self, Reference};
use test_util::sohm;
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::widths::Widths;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;
use test_util_io::{CountingSource, MemorySource, SharedSource};

#[rstest]
#[case::absent(None, None)]
#[case::epoch_zero(
    Some(Timestamps { access: 0, modification: 0, change: 0, birth: 0 }),
    Some(ObjectTimestamps::V2(ObjectTimes::at(0)))
)]
#[case::distinct_fields(
    Some(Timestamps {
        access: 1_700_000_100,
        modification: 1_700_000_200,
        change: 1_700_000_300,
        birth: 1_700_000_400,
    }),
    Some(ObjectTimestamps::V2(
        ObjectTimes::at(1_700_000_100)
            .with_modification(1_700_000_200)
            .with_change(1_700_000_300)
            .with_birth(1_700_000_400)
    ))
)]
fn v2_prefix_timestamps_distinguish_absence_epoch_zero_and_distinct_fields(
    #[case] prefix_times: Option<Timestamps>,
    #[case] expected: Option<ObjectTimestamps>,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let file = backend
        .open_image(v2_objects_file(prefix_times, &[]))
        .unwrap();
    for target in ALL_TARGETS {
        assert_eq!(
            read_timestamps(&file, target).unwrap(),
            expected,
            "target={target:?}"
        );
    }
    file.close().unwrap();
}

#[rstest]
#[case::absent(None, None)]
#[case::epoch_zero_new_message(
    Some(Message::modification_time(0)),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(0)))
)]
#[case::padded_new_message(
    Some(Message::new(
        MessageType::OBJECT_MODIFICATION_TIME,
        &[1, 0xAA, 0x55, 0xFF, 0x78, 0x56, 0x34, 0x12, 0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0],
    )),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(0x1234_5678)))
)]
#[case::padded_old_message_epoch_zero(
    Some(Message::new(
        MessageType::OBJECT_MODIFICATION_TIME_OLD,
        b"19700101000000\0\0\xDE\xAD\xBE\xEF\x01\x02\x03\x04",
    )),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(1970, 1, 1, 0, 0, 0).unwrap()
    )))
)]
#[case::padded_old_message_leap_day(
    Some(Message::new(
        MessageType::OBJECT_MODIFICATION_TIME_OLD,
        b"20240229123456\xAB\xCD\0\0\0\0\0\0\0\0",
    )),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap()
    )))
)]
#[case::old_message_pre_1970(
    Some(Message::modification_time_old(b"19691231235959")),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(1969, 12, 31, 23, 59, 59).unwrap()
    )))
)]
#[case::old_message_post_2106(
    Some(Message::modification_time_old(b"21060207062816")),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(2106, 2, 7, 6, 28, 16).unwrap()
    )))
)]
fn v1_legacy_modification_time_messages_decode_with_alignment_padding_and_out_of_epoch_dates(
    #[case] message: Option<Message>,
    #[case] expected: Option<ObjectTimestamps>,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let messages: Vec<Message> = message.into_iter().collect();
    let bytes = legacy::objects_with_messages(ObjectMessages {
        root: &messages,
        group: &messages,
        dataset: &messages,
        datatype: &messages,
    });
    let file = backend.open_image(bytes).unwrap();
    for target in ALL_TARGETS {
        assert_eq!(
            read_timestamps(&file, target).unwrap(),
            expected,
            "target={target:?}"
        );
    }
    file.close().unwrap();
}

#[rstest]
#[case::new_message(
    Message::modification_time(1_700_000_000),
    ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(1_700_000_000))
)]
#[case::new_message_epoch_zero(
    Message::modification_time(0),
    ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(0))
)]
#[case::old_message(
    Message::modification_time_old(b"20240229123456"),
    ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap()
    ))
)]
fn v2_header_without_prefix_timestamps_decodes_exact_legacy_modification_time(
    #[case] message: Message,
    #[case] expected: ObjectTimestamps,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let file = backend
        .open_image(v2_objects_file(None, &[message]))
        .unwrap();
    for target in ALL_TARGETS {
        assert_eq!(
            read_timestamps(&file, target).unwrap(),
            Some(expected),
            "target={target:?}"
        );
    }
    file.close().unwrap();
}

#[rstest]
#[case::shared_new_message_from_v2_header(
    false,
    Message::modification_time(1_710_000_000),
    ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(1_710_000_000))
)]
#[case::shared_padded_new_message_from_v1_header(
    true,
    Message::new(
        MessageType::OBJECT_MODIFICATION_TIME,
        &[1, 0, 0, 0, 0x01, 0x02, 0x03, 0x04, 0, 0, 0, 0, 0, 0, 0, 0],
    ),
    ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(0x0403_0201))
)]
#[case::shared_old_message_from_v2_header(
    false,
    Message::modification_time_old(b"19991231235959"),
    ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(1999, 12, 31, 23, 59, 59).unwrap()
    ))
)]
fn shared_object_header_legacy_modification_time_resolves_across_object_kinds(
    #[case] v1_donor: bool,
    #[case] donor_message: Message,
    #[case] expected: ObjectTimestamps,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let bytes =
        v2_objects_file_with_shared_object_header_message(v1_donor, donor_message, None, &[]);
    let file = backend.open_image(bytes).unwrap();
    for target in ALL_TARGETS {
        assert_eq!(
            read_timestamps(&file, target).unwrap(),
            Some(expected),
            "target={target:?}"
        );
    }
    file.close().unwrap();
}

#[rstest]
fn shared_sohm_heap_old_modification_time_resolves_across_object_kinds(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let bytes = v2_objects_file_with_sohm_heap_old_timestamp(b"20240229123456\0\0");
    let expected = ObjectTimestamps::Legacy(LegacyModificationTime::OldUtc(
        LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap(),
    ));
    let file = backend.open_image(bytes).unwrap();
    for target in ALL_TARGETS {
        assert_eq!(
            read_timestamps(&file, target).unwrap(),
            Some(expected),
            "target={target:?}"
        );
    }
    file.close().unwrap();
}

#[test]
fn shared_sohm_heap_old_modification_time_rejects_trailing_bytes() {
    let bytes = v2_objects_file_with_sohm_heap_old_timestamp(b"20240229123456\0\0\xAA");
    let file = File::from_bytes(bytes).unwrap();
    assert_format_error_on_all_targets(
        &file,
        &FormatError::TrailingMetadataBytes {
            consumed: 16,
            frame_len: 17,
        },
    );
    file.close().unwrap();
}

#[rstest]
#[case::duplicate_new(vec![Message::modification_time(10), Message::modification_time(20)])]
#[case::duplicate_old(vec![
    Message::modification_time_old(b"20240101000000"),
    Message::modification_time_old(b"20240102000000"),
])]
#[case::mixed_new_then_old(vec![
    Message::modification_time(10),
    Message::modification_time_old(b"20240101000000"),
])]
#[case::mixed_old_then_new(vec![
    Message::modification_time_old(b"20240101000000"),
    Message::modification_time(10),
])]
fn duplicate_legacy_modification_time_messages_are_rejected(
    #[case] messages: Vec<Message>,
    #[values(false, true)] v1: bool,
) {
    let bytes = if v1 {
        legacy::objects_with_messages(ObjectMessages {
            root: &messages,
            group: &messages,
            dataset: &messages,
            datatype: &messages,
        })
    } else {
        v2_objects_file(None, &messages)
    };
    let file = File::from_bytes(bytes).unwrap();
    assert_format_error_on_all_targets(&file, &FormatError::DuplicateObjectModificationTime);
    file.close().unwrap();
}

#[test]
fn shared_and_inline_legacy_modification_time_messages_are_rejected_as_duplicate() {
    let bytes = v2_objects_file_with_shared_object_header_message(
        false,
        Message::modification_time(10),
        None,
        &[Message::modification_time_old(b"20240101000000")],
    );
    let file = File::from_bytes(bytes).unwrap();
    assert_format_error_on_all_targets(&file, &FormatError::DuplicateObjectModificationTime);
    file.close().unwrap();
}

#[rstest]
#[case::prefix_and_inline_new(Message::modification_time(10), false)]
#[case::prefix_and_inline_old(Message::modification_time_old(b"20240101000000"), false)]
#[case::prefix_and_shared_new(Message::modification_time(10), true)]
#[case::prefix_and_shared_old(Message::modification_time_old(b"20240101000000"), true)]
fn v2_prefix_timestamps_combined_with_legacy_message_are_rejected(
    #[case] message: Message,
    #[case] shared: bool,
) {
    let prefix_times = Some(Timestamps {
        access: 100,
        modification: 200,
        change: 300,
        birth: 400,
    });
    let bytes = if shared {
        v2_objects_file_with_shared_object_header_message(false, message, prefix_times, &[])
    } else {
        v2_objects_file(prefix_times, &[message])
    };
    let file = File::from_bytes(bytes).unwrap();
    assert_format_error_on_all_targets(&file, &FormatError::ConflictingObjectTimestamps);
    file.close().unwrap();
}

#[rstest]
#[case::invalid_new_version_zero(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME, &[0, 0, 0, 0, 0, 0, 0, 0]),
    FormatError::InvalidObjectModificationTimeVersion(0)
)]
#[case::invalid_new_version_two(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME, &[2, 0, 0, 0, 0, 0, 0, 0]),
    FormatError::InvalidObjectModificationTimeVersion(2)
)]
#[case::truncated_new_message(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME, &[1, 0, 0, 0, 1, 2, 3]),
    FormatError::UnexpectedEof { expected: 8, available: 7 }
)]
#[case::trailing_bytes_new_message(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME, &[1, 0, 0, 0, 0x34, 0x12, 0, 0, 0]),
    FormatError::TrailingMetadataBytes { consumed: 8, frame_len: 9 }
)]
#[case::invalid_old_non_digit(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME_OLD, b"2024022912345X\0\0"),
    FormatError::InvalidLegacyModificationTime
)]
#[case::invalid_old_calendar_date(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME_OLD, b"20230229000000\0\0"),
    FormatError::InvalidLegacyModificationTime
)]
#[case::truncated_old_message(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME_OLD, b"20240229123456\0"),
    FormatError::UnexpectedEof { expected: 16, available: 15 }
)]
#[case::trailing_bytes_old_message(
    Message::new(MessageType::OBJECT_MODIFICATION_TIME_OLD, b"20240229123456\0\0\0"),
    FormatError::TrailingMetadataBytes { consumed: 16, frame_len: 17 }
)]
fn malformed_v2_legacy_modification_time_messages_return_exact_format_error(
    #[case] message: Message,
    #[case] expected: FormatError,
) {
    let file = File::from_bytes(v2_objects_file(None, &[message])).unwrap();
    assert_format_error_on_all_targets(&file, &expected);
    file.close().unwrap();
}

#[test]
fn group_timestamps_rejects_non_group_root_header() {
    let mut bytes = group_info_bytes::file(&[], HeaderVersion::V2, Userblock::Absent);
    let root = usize::try_from(test_util::superblock::root_header_address(&bytes, 0)).unwrap();
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK_INFO,
        Message::nil(0),
    );
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK,
        Message::nil(0),
    );
    let file = File::from_bytes(bytes).unwrap();
    let error = file.root().timestamps().unwrap_err();
    let Error::NotAGroup(path) = error else {
        panic!("expected NotAGroup, got {error:?}");
    };
    assert_eq!(path, "");
    file.close().unwrap();
}

#[test]
fn timestamp_queries_check_staged_discarded_stale_replaced_wrong_kind_and_closed_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("timestamps-lifecycle.h5");
    let mut builder = FileBuilder::new();
    builder.create_group("target_group");
    builder
        .create_dataset("target_ds")
        .with_data::<i32>(&[1, 2]);
    builder.create_dataset("replaced").with_data::<i32>(&[3, 4]);
    builder.commit_datatype("existing_dt", Datatype::i32());
    builder
        .create_dataset("refs")
        .with_path_references(&["target_group", "target_ds"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let pending_group = file.root().create_group("pending_group").unwrap();
    let pending_ds = file
        .root()
        .create_dataset("pending_ds", |ds| {
            ds.with_data::<i32>(&[5]);
        })
        .unwrap();
    file.root()
        .commit_datatype("pending_dt", Datatype::f64())
        .unwrap();
    file.root()
        .create_soft_link("pending_link", SoftLink::new("/existing_dt").unwrap())
        .unwrap();

    for (result, expected_path) in [
        (pending_group.timestamps(), "pending_group"),
        (pending_ds.timestamps(), "pending_ds"),
        (
            file.root().named_datatype_timestamps("pending_dt"),
            "pending_dt",
        ),
        (
            file.root().named_datatype_timestamps("pending_link"),
            "pending_link",
        ),
    ] {
        let error = result.unwrap_err();
        let Error::NotCommitted(reported) = error else {
            panic!("expected NotCommitted for {expected_path:?}, got {error:?}");
        };
        assert_eq!(reported, expected_path);
    }

    for wrong_kind in ["target_group", "target_ds", "pending_group"] {
        let error = file
            .root()
            .named_datatype_timestamps(wrong_kind)
            .unwrap_err();
        let Error::NotANamedDatatype(reported) = error else {
            panic!("expected NotANamedDatatype for {wrong_kind:?}, got {error:?}");
        };
        assert_eq!(reported, wrong_kind);
    }

    let error = file
        .root()
        .named_datatype_timestamps("missing")
        .unwrap_err();
    let Error::Format(FormatError::PathNotFound(reported)) = error else {
        panic!("expected PathNotFound, got {error:?}");
    };
    assert_eq!(reported, "missing");

    let error = file
        .root()
        .named_datatype_timestamps("bad\0name")
        .unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(reported)) = error else {
        panic!("expected InvalidLinkName, got {error:?}");
    };
    assert_eq!(reported, "bad\0name");

    let discarded_group = file.root().create_group("discarded_group").unwrap();
    let discarded_ds = file
        .root()
        .create_dataset("discarded_ds", |ds| {
            ds.with_data::<i32>(&[6]);
        })
        .unwrap();
    file.root().delete("discarded_group").unwrap();
    file.root().delete("discarded_ds").unwrap();

    for (result, expected_path) in [
        (discarded_group.timestamps(), "discarded_group"),
        (discarded_ds.timestamps(), "discarded_ds"),
        (
            discarded_group.named_datatype_timestamps("/existing_dt"),
            "discarded_group",
        ),
    ] {
        let error = result.unwrap_err();
        let Error::CreationDiscarded(reported) = error else {
            panic!("expected CreationDiscarded for {expected_path:?}, got {error:?}");
        };
        assert_eq!(reported, expected_path);
    }

    let objects = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(deref_group) = &objects[0] else {
        panic!("expected group, got {:?}", objects[0]);
    };
    let Object::Dataset(deref_ds) = &objects[1] else {
        panic!("expected dataset, got {:?}", objects[1]);
    };
    assert_eq!(deref_group.timestamps().unwrap(), None);
    assert_eq!(deref_ds.timestamps().unwrap(), None);

    let replaced_ds = file.dataset("replaced").unwrap();
    assert_eq!(replaced_ds.timestamps().unwrap(), None);
    file.root().delete("replaced").unwrap();
    file.root().create_group("replaced").unwrap();

    file.commit().unwrap();
    assert_eq!(pending_group.timestamps().unwrap(), None);
    assert_eq!(pending_ds.timestamps().unwrap(), None);
    assert_eq!(
        file.root().named_datatype_timestamps("pending_dt").unwrap(),
        None
    );
    assert_eq!(
        file.root()
            .named_datatype_timestamps("pending_link")
            .unwrap(),
        None
    );
    let error = deref_group.timestamps().unwrap_err();
    assert!(matches!(error, Error::StaleHandle), "{error:?}");
    let error = deref_ds.timestamps().unwrap_err();
    assert!(matches!(error, Error::StaleHandle), "{error:?}");

    let error = replaced_ds.timestamps().unwrap_err();
    let Error::NotADataset(reported) = error else {
        panic!("expected NotADataset, got {error:?}");
    };
    assert_eq!(reported, "replaced");

    file.close().unwrap();
    let error = pending_group.timestamps().unwrap_err();
    assert!(matches!(error, Error::FileClosed), "{error:?}");
    let error = pending_ds.timestamps().unwrap_err();
    assert!(matches!(error, Error::FileClosed), "{error:?}");
    let error = pending_group
        .named_datatype_timestamps("/existing_dt")
        .unwrap_err();
    assert!(matches!(error, Error::FileClosed), "{error:?}");

    drop(objects);
    drop(replaced_ds);
    drop(discarded_group);
    drop(discarded_ds);
    drop(pending_group);
    drop(pending_ds);
    dir.close().unwrap();
}

#[rstest]
#[case::v2_tracked(
    v2_objects_file(
        Some(Timestamps { access: 10, modification: 20, change: 30, birth: 40 }),
        &[]
    ),
    Some(ObjectTimestamps::V2(
        ObjectTimes::at(10)
            .with_modification(20)
            .with_change(30)
            .with_birth(40)
    ))
)]
#[case::v2_untracked(v2_objects_file(None, &[]), None)]
#[case::v1_legacy_new(
    legacy::objects_with_messages(ObjectMessages {
        dataset: &[Message::modification_time(1_700_000_000)],
        ..ObjectMessages::default()
    }),
    Some(ObjectTimestamps::Legacy(LegacyModificationTime::EpochSeconds(1_700_000_000)))
)]
fn dataset_timestamps_reuses_cached_header_with_zero_extra_reads(
    #[case] bytes: Vec<u8>,
    #[case] expected: Option<ObjectTimestamps>,
) {
    let source = SharedSource::new(CountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source(source.clone()).unwrap();
    let dataset = file.dataset("data").unwrap();

    source.reset();
    for _ in 0..3 {
        assert_eq!(dataset.timestamps().unwrap(), expected);
    }
    assert_eq!(source.read_count(), 0);
    assert_eq!(source.bytes_read(), 0);

    drop(dataset);
    file.close().unwrap();
}

#[test]
fn querying_timestamps_does_not_mutate_file_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("readonly-timestamps.h5");
    let original = v2_objects_file(
        Some(Timestamps {
            access: 1_700_000_001,
            modification: 1_700_000_002,
            change: 1_700_000_003,
            birth: 1_700_000_004,
        }),
        &[],
    );
    std::fs::write(&path, &original).unwrap();

    let expected = Some(ObjectTimestamps::V2(
        ObjectTimes::at(1_700_000_001)
            .with_modification(1_700_000_002)
            .with_change(1_700_000_003)
            .with_birth(1_700_000_004),
    ));

    let readonly = File::open(&path).unwrap();
    for target in ALL_TARGETS {
        assert_eq!(read_timestamps(&readonly, target).unwrap(), expected);
    }
    readonly.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original);

    let readwrite = session::open_rw(&path).unwrap();
    for target in ALL_TARGETS {
        assert_eq!(read_timestamps(&readwrite, target).unwrap(), expected);
    }
    readwrite.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original);

    dir.close().unwrap();
}

fn assert_format_error_on_all_targets(file: &File, expected: &FormatError) {
    for target in ALL_TARGETS {
        let error = read_timestamps(file, target).unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected Format for {target:?}, got {error:?}");
        };
        assert_eq!(&actual, expected, "target={target:?}");
    }
}

fn read_timestamps(
    file: &File,
    target: TimestampTarget,
) -> Result<Option<ObjectTimestamps>, Error> {
    match target {
        TimestampTarget::RootGroup => file.root().timestamps(),
        TimestampTarget::ChildGroup => file.group("group")?.timestamps(),
        TimestampTarget::Dataset => file.dataset("data")?.timestamps(),
        TimestampTarget::NamedDatatype => file.root().named_datatype_timestamps("dtype"),
    }
}

fn v2_objects_file(times: Option<Timestamps>, messages: &[Message]) -> Vec<u8> {
    finish_v2_objects_file(Image::starting_with(&[0; 48]), None, times, messages)
}

fn v2_objects_file_with_shared_object_header_message(
    v1_donor: bool,
    donor_message: Message,
    times: Option<Timestamps>,
    extra_messages: &[Message],
) -> Vec<u8> {
    let widths = Widths::EIGHT;
    let msg_type = donor_message.msg_type;
    let mut image = Image::starting_with(&[0; 48]);

    let donor_bytes = if v1_donor {
        V1Header::new().message(donor_message).build()
    } else {
        V2Header::new().message(donor_message).build()
    };
    let donor_address = image.append_aligned(&donor_bytes, 8) as u64;
    let shared_reference = Reference::ObjectHeader {
        version: 3,
        ref_type: shared_message::COMMITTED,
        address: donor_address,
    }
    .build(widths);
    let mut messages =
        vec![Message::new(msg_type, &shared_reference).with_flags(MessageFlags::SHARED)];
    messages.extend_from_slice(extra_messages);

    finish_v2_objects_file(image, None, times, &messages)
}

fn v2_objects_file_with_sohm_heap_old_timestamp(payload: &[u8]) -> Vec<u8> {
    let widths = Widths::EIGHT;
    let mut image = Image::starting_with(&[0; 48]);

    let heap_header_address = image.as_bytes().len() as u64;
    let placeholder_heap = fractal_heap::Header::new(0).heap_id_length(8).build(widths);
    image.append(&placeholder_heap);

    let block_address = image.as_bytes().len() as u64;
    let heap = fractal_heap::Header::new(block_address)
        .heap_id_length(8)
        .managed_space(128)
        .allocated_managed_space(128)
        .managed_object_count(1);
    let direct_block = heap.direct_block(heap_header_address, payload, widths);
    let object_offset = heap.direct_block_prefix_len(widths) as u64;
    image.place(heap_header_address as usize, &heap.build(widths));
    image.append(&direct_block);

    let heap_id_vec = heap.encode_managed_id(object_offset, payload.len() as u64);
    let heap_id: [u8; sohm::HEAP_ID_LEN] = heap_id_vec.try_into().unwrap();
    let list_address =
        image.append(&sohm::list(&[sohm::heap_record(1, 4, heap_id, widths)])) as u64;
    let table_address = image.append(&sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 1 << MessageType::OBJECT_MODIFICATION_TIME_OLD.0,
            min_message_size: 0,
            list_max: 50,
            btree_min: 40,
            message_count: 1,
            index_address: Some(list_address),
            heap_address: Some(heap_header_address),
        }],
        widths,
    )) as u64;
    let extension_address = image.append(
        &V2Header::new()
            .message(Message::new(
                MessageType::SHARED_MESSAGE_TABLE,
                &sohm::table_message(table_address, 1, widths),
            ))
            .build(),
    ) as u64;

    let shared_msg = Message::new(
        MessageType::OBJECT_MODIFICATION_TIME_OLD,
        &sohm::heap_reference(heap_id),
    )
    .with_flags(MessageFlags::SHARED);
    finish_v2_objects_file(image, Some(extension_address), None, &[shared_msg])
}

fn finish_v2_objects_file(
    mut image: Image,
    extension_address: Option<u64>,
    times: Option<Timestamps>,
    messages: &[Message],
) -> Vec<u8> {
    let widths = Widths::EIGHT;
    let dataset_address = image.append(
        &apply_v2_options(
            V2Header::new()
                .message(Message::new(MessageType::DATASPACE, &dataspace::scalar()))
                .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
                .message(Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::compact(&7.0f64.to_le_bytes()),
                )),
            times,
            messages,
        )
        .build(),
    ) as u64;
    let datatype_address = image.append(
        &apply_v2_options(
            V2Header::new().message(Message::new(MessageType::DATATYPE, &datatype::f64_le())),
            times,
            messages,
        )
        .build(),
    ) as u64;
    let child_group_address = image.append(
        &apply_v2_options(
            V2Header::new().message(default_link_info_message()),
            times,
            messages,
        )
        .build(),
    ) as u64;
    let root_address = image.append(
        &apply_v2_options(
            V2Header::new()
                .message(default_link_info_message())
                .message(Message::new(
                    MessageType::LINK,
                    &HardLink::new("data", dataset_address).build(widths),
                ))
                .message(Message::new(
                    MessageType::LINK,
                    &HardLink::new("dtype", datatype_address).build(widths),
                ))
                .message(Message::new(
                    MessageType::LINK,
                    &HardLink::new("group", child_group_address).build(widths),
                )),
            times,
            messages,
        )
        .build(),
    ) as u64;

    let eof = image.as_bytes().len() as u64;
    let mut superblock = V2Superblock::new(widths)
        .root_header_address(root_address)
        .eof_address(eof);
    if let Some(extension_address) = extension_address {
        superblock = superblock.extension_address(extension_address);
    }
    image.place(0, &superblock.build());
    image.build()
}

fn apply_v2_options(
    mut header: V2Header,
    times: Option<Timestamps>,
    messages: &[Message],
) -> V2Header {
    if let Some(times) = times {
        header = header.timestamps(times);
    }
    header.messages(messages.iter().cloned())
}

fn default_link_info_message() -> Message {
    Message::new(
        MessageType::LINK_INFO,
        &LinkInfoBody::new(
            link_info::Width::Eight,
            None,
            None,
            None,
            link_info::CreationIndex::Absent,
        )
        .unwrap()
        .build(),
    )
}

#[derive(Clone, Copy, Debug)]
enum TimestampTarget {
    ChildGroup,
    Dataset,
    NamedDatatype,
    RootGroup,
}

const ALL_TARGETS: [TimestampTarget; 4] = [
    TimestampTarget::RootGroup,
    TimestampTarget::ChildGroup,
    TimestampTarget::Dataset,
    TimestampTarget::NamedDatatype,
];

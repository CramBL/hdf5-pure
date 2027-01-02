use hdf5_pure::{CreationOrder, Error, File, FileBuilder, FormatError, Object};
use rstest::rstest;
use test_util::attribute_info::{AttributeInfo, CreationOrderIndex, Width};
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::group_info::{self as group_info_bytes, HeaderVersion, Userblock};
use test_util::image::Image;
use test_util::link_info::{self, Body as LinkInfoBody};
use test_util::link_message::HardLink;
use test_util::object_header::v2::{Header as V2Header, HeaderFlags};
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::widths::Widths;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
#[case::untracked_without_info(HeaderFlags::default(), None, CreationOrder::Untracked)]
#[case::untracked_with_info(
    HeaderFlags::default(),
    Some(AttributeInfo::new(Width::Eight, None, None, None, CreationOrderIndex::Absent).build()),
    CreationOrder::Untracked
)]
#[case::tracked_without_info(HeaderFlags::TRACKS_CREATION_ORDER, None, CreationOrder::Tracked)]
#[case::tracked_with_info(
    HeaderFlags::TRACKS_CREATION_ORDER,
    Some(AttributeInfo::new(Width::Eight, Some(0), None, None, CreationOrderIndex::Absent).build()),
    CreationOrder::Tracked
)]
#[case::indexed_without_info(
    HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER,
    None,
    CreationOrder::Indexed
)]
#[case::indexed_with_info(
    HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER,
    Some(
        AttributeInfo::new(Width::Eight, Some(0), None, None, CreationOrderIndex::Undefined)
            .build()
    ),
    CreationOrder::Indexed
)]
fn attribute_creation_order_decodes_v2_prefix_and_optional_info(
    #[case] flags: HeaderFlags,
    #[case] attr_info: Option<Vec<u8>>,
    #[case] expected: CreationOrder,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let infos: Vec<Vec<u8>> = attr_info.into_iter().collect();
    let bytes = v2_object_file(flags, &infos, flags, &infos);
    let file = backend.open_image(bytes).unwrap();
    assert_eq!(inspect_order(&file, dataset).unwrap(), expected);
    file.close().unwrap();
}

#[test]
fn attribute_creation_order_returns_untracked_for_v1_headers() {
    let file = File::from_bytes(test_util::legacy::nested_groups()).unwrap();
    assert_eq!(
        file.root().attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert_eq!(
        file.group("a").unwrap().attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert_eq!(
        file.dataset("a/b/c/deep")
            .unwrap()
            .attribute_creation_order()
            .unwrap(),
        CreationOrder::Untracked
    );
    file.close().unwrap();
}

#[rstest]
fn attribute_creation_order_rejects_duplicate_attribute_info(#[values(false, true)] dataset: bool) {
    let info =
        AttributeInfo::new(Width::Eight, None, None, None, CreationOrderIndex::Absent).build();
    let infos = vec![info.clone(), info];
    let bytes = v2_object_file(
        HeaderFlags::default(),
        &infos,
        HeaderFlags::default(),
        &infos,
    );
    let file = File::from_bytes(bytes).unwrap();
    let error = inspect_order(&file, dataset).unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, FormatError::DuplicateAttributeInfo);
    file.close().unwrap();
}

#[rstest]
#[case::prefix_indexed_without_tracking(
    HeaderFlags::INDEXES_CREATION_ORDER,
    None,
    FormatError::AttributeCreationOrderIndexedWithoutTracking
)]
#[case::info_indexed_without_tracking(
    HeaderFlags::default(),
    Some(
        AttributeInfo::new(Width::Eight, None, None, None, CreationOrderIndex::Undefined).build()
    ),
    FormatError::AttributeCreationOrderIndexedWithoutTracking
)]
#[case::prefix_untracked_info_tracked(
    HeaderFlags::default(),
    Some(AttributeInfo::new(Width::Eight, Some(0), None, None, CreationOrderIndex::Absent).build()),
    FormatError::AttributeCreationOrderMetadataMismatch
)]
#[case::prefix_tracked_info_untracked(
    HeaderFlags::TRACKS_CREATION_ORDER,
    Some(AttributeInfo::new(Width::Eight, None, None, None, CreationOrderIndex::Absent).build()),
    FormatError::AttributeCreationOrderMetadataMismatch
)]
#[case::prefix_tracked_info_indexed(
    HeaderFlags::TRACKS_CREATION_ORDER,
    Some(
        AttributeInfo::new(Width::Eight, Some(0), None, None, CreationOrderIndex::Undefined)
            .build()
    ),
    FormatError::AttributeCreationOrderMetadataMismatch
)]
#[case::prefix_indexed_info_tracked(
    HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER,
    Some(AttributeInfo::new(Width::Eight, Some(0), None, None, CreationOrderIndex::Absent).build()),
    FormatError::AttributeCreationOrderMetadataMismatch
)]
#[case::reserved_info_flags(
    HeaderFlags::default(),
    Some(vec![
        0, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff,
    ]),
    FormatError::InvalidAttributeInfoFlags(0x80)
)]
#[case::trailing_info_byte(
    HeaderFlags::default(),
    Some(vec![
        0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0,
    ]),
    FormatError::TrailingMetadataBytes {
        consumed: 18,
        frame_len: 19,
    }
)]
fn attribute_creation_order_rejects_inconsistent_or_malformed_metadata(
    #[case] flags: HeaderFlags,
    #[case] attr_info: Option<Vec<u8>>,
    #[case] expected: FormatError,
    #[values(false, true)] dataset: bool,
) {
    let infos: Vec<Vec<u8>> = attr_info.into_iter().collect();
    let bytes = v2_object_file(flags, &infos, flags, &infos);
    let file = File::from_bytes(bytes).unwrap();
    let error = inspect_order(&file, dataset).unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
    file.close().unwrap();
}

#[test]
fn group_attribute_creation_order_rejects_non_group_root_header() {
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
    let error = file.root().attribute_creation_order().unwrap_err();
    let Error::NotAGroup(path) = error else {
        panic!("expected NotAGroup, got {error:?}");
    };
    assert_eq!(path, "");
    file.close().unwrap();
}

#[test]
fn attribute_creation_order_handles_staged_discarded_stale_replaced_and_closed_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attr-creation-order-lifecycle.h5");
    let mut builder = FileBuilder::new();
    builder.create_group("target_group");
    builder
        .create_dataset("target_ds")
        .with_data::<i32>(&[1, 2]);
    builder.create_dataset("replaced").with_data::<i32>(&[3, 4]);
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

    let error = pending_group.attribute_creation_order().unwrap_err();
    let Error::NotCommitted(reported) = error else {
        panic!("expected NotCommitted, got {error:?}");
    };
    assert_eq!(reported, "pending_group");

    let error = pending_ds.attribute_creation_order().unwrap_err();
    let Error::NotCommitted(reported) = error else {
        panic!("expected NotCommitted, got {error:?}");
    };
    assert_eq!(reported, "pending_ds");

    let discarded_group = file.root().create_group("discarded_group").unwrap();
    let discarded_ds = file
        .root()
        .create_dataset("discarded_ds", |ds| {
            ds.with_data::<i32>(&[6]);
        })
        .unwrap();
    file.root().delete("discarded_group").unwrap();
    file.root().delete("discarded_ds").unwrap();

    let error = discarded_group.attribute_creation_order().unwrap_err();
    let Error::CreationDiscarded(reported) = error else {
        panic!("expected CreationDiscarded, got {error:?}");
    };
    assert_eq!(reported, "discarded_group");

    let error = discarded_ds.attribute_creation_order().unwrap_err();
    let Error::CreationDiscarded(reported) = error else {
        panic!("expected CreationDiscarded, got {error:?}");
    };
    assert_eq!(reported, "discarded_ds");

    let objects = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(deref_group) = &objects[0] else {
        panic!("expected group, got {:?}", objects[0]);
    };
    let Object::Dataset(deref_ds) = &objects[1] else {
        panic!("expected dataset, got {:?}", objects[1]);
    };
    assert_eq!(
        deref_group.attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert_eq!(
        deref_ds.attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );

    let replaced_ds = file.dataset("replaced").unwrap();
    assert_eq!(
        replaced_ds.attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    file.root().delete("replaced").unwrap();
    file.root().create_group("replaced").unwrap();

    file.commit().unwrap();
    assert_eq!(
        pending_group.attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert_eq!(
        pending_ds.attribute_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert!(matches!(
        deref_group.attribute_creation_order(),
        Err(Error::StaleHandle)
    ));
    assert!(matches!(
        deref_ds.attribute_creation_order(),
        Err(Error::StaleHandle)
    ));
    let error = replaced_ds.attribute_creation_order().unwrap_err();
    let Error::NotADataset(reported) = error else {
        panic!("expected NotADataset, got {error:?}");
    };
    assert_eq!(reported, "replaced");

    file.close().unwrap();
    assert!(matches!(
        pending_group.attribute_creation_order(),
        Err(Error::FileClosed)
    ));
    assert!(matches!(
        pending_ds.attribute_creation_order(),
        Err(Error::FileClosed)
    ));

    drop(objects);
    drop(replaced_ds);
    drop(discarded_group);
    drop(discarded_ds);
    drop(pending_group);
    drop(pending_ds);
    dir.close().unwrap();
}

fn v2_object_file(
    group_flags: HeaderFlags,
    group_attr_infos: &[Vec<u8>],
    dataset_flags: HeaderFlags,
    dataset_attr_infos: &[Vec<u8>],
) -> Vec<u8> {
    let widths = Widths::EIGHT;
    let mut image = Image::starting_with(&[0; 48]);

    let mut dataset_header = V2Header::new()
        .flags(dataset_flags)
        .message(Message::new(MessageType::DATASPACE, &dataspace::scalar()))
        .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::compact(&7.0f64.to_le_bytes()),
        ));
    for body in dataset_attr_infos {
        dataset_header = dataset_header.message(Message::new(MessageType::ATTRIBUTE_INFO, body));
    }
    let dataset_address = image.append(&dataset_header.build()) as u64;

    let mut root_header = V2Header::new()
        .flags(group_flags)
        .message(Message::new(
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
        ))
        .message(Message::new(
            MessageType::LINK,
            &HardLink::new("data", dataset_address).build(widths),
        ));
    for body in group_attr_infos {
        root_header = root_header.message(Message::new(MessageType::ATTRIBUTE_INFO, body));
    }
    let root_address = image.append(&root_header.build()) as u64;

    let eof = image.as_bytes().len() as u64;
    image.place(
        0,
        &V2Superblock::new(widths)
            .root_header_address(root_address)
            .eof_address(eof)
            .build(),
    );
    image.build()
}

fn inspect_order(file: &File, dataset: bool) -> Result<CreationOrder, Error> {
    if dataset {
        file.dataset("data").unwrap().attribute_creation_order()
    } else {
        file.root().attribute_creation_order()
    }
}

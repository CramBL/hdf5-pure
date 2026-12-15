use std::ops::Range;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::OffsetWidth;
use hdf5_pure_format::__private::{self as format, Encode};
use hdf5_pure_format::__private::{AttributeCreationOrderIndex, AttributeInfoMessage};
use hdf5_pure_space::__private::AGGREGATE_BLOCK_SIZE;
use rstest::rstest;
use test_util::attribute::Attribute;
use test_util::attribute_info::{AttributeInfo, CreationOrderIndex, Width};
use test_util::data_layout;
use test_util::dataspace;
use test_util::fractal_heap::Header as HeapHeader;
use test_util::global_heap;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags;
use test_util::object_header::MessageType;
use test_util::object_header::v1::Header as HeaderV1;
use test_util::object_header::v2::Header;
use test_util::superblock::v2::Superblock;
use test_util::temp;
use test_util::widths::Widths;
use test_util_hdf5::global_heap_fixture;

use crate::ContiguousStorage;
use crate::Error;
use crate::File;
use crate::FileBuilder;
use crate::Layout;
use crate::edit::SpaceOwnership;
use crate::edit::test_util as edit_test_util;

#[rstest]
#[case::plain(0, &[])]
#[case::userblock(USERBLOCK_SIZE, &[(0, USERBLOCK_SIZE)])]
fn a_contiguous_i32_dataset_has_complete_ownership(
    #[case] userblock: u64,
    #[case] userblock_space: &[(u64, u64)],
) {
    let path = temp::temp_path("supported_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true),
    );
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_i32_data(&[1, 2, 3]);
    builder.write(&path).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let ownership: SpaceOwnership = engine.storage_snapshot();
    assert!(ownership.unclassified_space.is_empty());
    assert_eq!(ownership.userblock_space, userblock_space);
    ownership.assert_exact();
    assert_eq!(
        ownership
            .live_raw_space
            .iter()
            .map(|&(_, len)| len)
            .sum::<u64>(),
        12
    );
    drop(engine);
}

#[rstest]
fn default_creation_leaves_only_unused_metadata_spare_unclassified(
    #[values(0, USERBLOCK_SIZE)] userblock: u64,
) {
    let path = temp::temp_path("default_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_i32_data(&[1, 2, 3]);
    builder.write(&path).unwrap();
    let data = contiguous_extent(&path, "d");
    let reader = File::open(&path).unwrap();
    assert_eq!(reader.dataset("d").unwrap().read_i32().unwrap(), [1, 2, 3]);
    reader.close().unwrap();
    let engine = edit_test_util::open_engine(&path);
    let ownership = engine.storage_snapshot();
    let metadata_end = ownership
        .live_metadata_space
        .iter()
        .map(|&(start, len)| start + len)
        .max()
        .unwrap();
    assert_eq!(ownership.live_raw_space, [(data.start, 12)]);
    assert_eq!(ownership.free_space_manager_space, []);
    assert_eq!(ownership.reusable_free_space, []);
    assert_eq!(ownership.trailing_slack_space, []);
    assert_eq!(
        ownership.unclassified_space,
        [(metadata_end, data.start - metadata_end)]
    );
    let superblock_len = format::write::Superblock::new(engine.superblock())
        .unwrap()
        .encoded_size() as u64;
    assert_eq!(
        data.start,
        userblock + superblock_len + AGGREGATE_BLOCK_SIZE
    );
    ownership.assert_classified(&[(metadata_end, data.start - metadata_end)]);
    assert_eq!(ownership.logical_size, data.end);
    assert_eq!(ownership.physical_size, data.end);
    drop(engine);
}

#[rstest]
#[case::dataset(true, 0)]
#[case::compact_attribute(false, 0)]
#[case::dense_attribute(false, 12)]
fn variable_length_collections_are_live_raw_space(
    #[case] dataset: bool,
    #[case] attributes: usize,
) {
    let path = temp::temp_path("variable_length_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true),
    );
    if dataset {
        builder
            .create_dataset("d")
            .with_vlen_strings(&["alpha", "beta"]);
    } else {
        builder.set_attr(
            "labels",
            AttrValue::VarLenAsciiCharArray(vec!["alpha".into(), "beta".into()]),
        );
        for index in 0..attributes {
            builder.set_attr(&format!("a{index}"), AttrValue::I64(1));
        }
    }
    builder.write(&path).unwrap();
    let mut expected: Vec<(u64, u64)> =
        global_heap::collection_ranges(&std::fs::read(&path).unwrap(), Widths::EIGHT)
            .into_iter()
            .map(|collection| (collection.start, collection.end - collection.start))
            .collect();
    if dataset {
        let data = contiguous_extent(&path, "d");
        expected.push((data.start, data.end - data.start));
    }
    expected.sort_unstable();
    let engine = edit_test_util::open_engine(&path);

    engine.storage_snapshot().assert_exact();
    let mut live_raw_space = engine.storage_snapshot().live_raw_space;
    live_raw_space.sort_unstable();
    assert_eq!(live_raw_space, expected);
    drop(engine);
}

#[test]
fn a_malformed_live_collection_is_an_error() {
    let path = temp::temp_path("malformed_collection_ownership.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_vlen_strings(&["alpha", "beta"]);
    builder.write(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let [collection] = global_heap::collection_starts(&bytes)[..] else {
        panic!("expected one collection");
    };
    bytes[collection as usize + global_heap::VERSION_OFFSET] = 2;
    std::fs::write(&path, bytes).unwrap();
    let engine = edit_test_util::open_engine(&path);

    let error = engine.check_space_ownership().unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::InvalidGlobalHeapVersion(2))
        ),
        "{error:?}"
    );
    drop(engine);
}

#[rstest]
#[case::unknown_message(vec![Message::new(MessageType(0x7f), &[])])]
#[case::shared_dataspace(vec![Message::new(MessageType::DATASPACE, &format::write::SharedReference::heap([0; format::FHEAP_ID_LEN]).to_bytes().unwrap()).with_flags(MessageFlags::SHARED)])]
#[case::shared_attribute(vec![Message::new(MessageType::ATTRIBUTE, &format::write::SharedReference::heap([0; format::FHEAP_ID_LEN]).to_bytes().unwrap()).with_flags(MessageFlags::SHARED)])]
#[case::object_reference_dataset(object_reference_dataset())]
#[case::object_reference_attribute(vec![Message::new(
    MessageType::ATTRIBUTE,
    &Attribute::new(
        "a",
        &format::serialize_datatype(&global_heap_fixture::object_reference()).unwrap(),
        &dataspace::scalar(),
        &vec![0; global_heap_fixture::object_reference().fixed_size().unwrap().get() as usize],
    )
    .build(),
)])]
fn unaccounted_reachable_metadata_withholds_exclusive_reuse(#[case] leaf: Vec<Message>) {
    let path = temp::temp_path("unknown_ownership.h5");
    std::fs::write(&path, ownership_chain(2, &leaf)).unwrap();
    let engine = edit_test_util::open_engine(&path);
    assert_incomplete_reuse(&engine);
    drop(engine);
}

#[rstest]
#[case::at_depth_limit(1_001, false)]
#[case::below_depth_limit(1_000, true)]
fn ownership_is_complete_only_below_the_traversal_depth_limit(
    #[case] depth: usize,
    #[case] complete: bool,
) {
    let path = temp::temp_path("depth_ownership.h5");
    std::fs::write(&path, ownership_chain(depth, &[])).unwrap();
    let engine = edit_test_util::open_engine(&path);
    if complete {
        drop(engine.exclusive_chunk_owners().unwrap());
    } else {
        assert_incomplete_reuse(&engine);
    }
    drop(engine);
}

#[rstest]
#[case::invalid_layout(MessageType::DATA_LAYOUT, vec![0xff, 0], FormatError::InvalidLayoutVersion(0xff))]
#[case::invalid_attribute_info(
    MessageType::ATTRIBUTE_INFO,
    {
        let mut body = AttributeInfo::new(Width::Eight, None, None, None, CreationOrderIndex::Absent).build();
        body[0] = 0xff;
        body
    },
    FormatError::InvalidAttributeInfoVersion(0xff)
)]
#[case::invalid_attribute_heap(
    MessageType::ATTRIBUTE_INFO,
    attribute_heap_at_superblock(),
    FormatError::InvalidFractalHeapSignature
)]
#[case::truncated_attribute(MessageType::ATTRIBUTE, vec![], FormatError::UnexpectedEof { expected: 2, available: 0 })]
#[case::truncated_link(MessageType::LINK, vec![], FormatError::UnexpectedEof { expected: 2, available: 0 })]
#[case::overflowing_raw_address(MessageType::DATA_LAYOUT, data_layout::contiguous(u64::MAX - 1, 8), FormatError::OffsetOverflow { offset: u64::MAX - 1, length: 8 })]
fn reachable_metadata_failures_are_returned(
    #[case] message: MessageType,
    #[case] body: Vec<u8>,
    #[case] expected: FormatError,
) {
    let path = temp::temp_path("malformed_ownership.h5");
    std::fs::write(
        &path,
        ownership_chain(
            2,
            &[
                datatype_message(),
                dataspace_message(),
                Message::new(message, &body),
                Message::nil(128),
            ],
        ),
    )
    .unwrap();
    let engine = edit_test_util::open_engine(&path);
    let error = engine.check_space_ownership().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected format error, got {error:?}")
    };
    assert_eq!(error, expected);
    drop(engine);
}

#[rstest]
#[case::overlap(1, 1)]
#[case::beyond_eof(100_000, 1)]
fn invalid_owned_extents_report_their_geometry(#[case] address: u64, #[case] length: u64) {
    let path = temp::temp_path("owned_extent_geometry.h5");
    let bytes = ownership_chain(
        2,
        &[
            datatype_message(),
            dataspace_message(),
            Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::contiguous(address, length),
            ),
        ],
    );
    let logical_size = bytes.len() as u64;
    std::fs::write(&path, bytes).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let error = engine.check_space_ownership().unwrap_err();
    let Error::InvalidSpaceOwnershipExtent {
        address: actual_address,
        length: actual_length,
        previous_end,
        logical_size: actual_size,
    } = error
    else {
        panic!("expected InvalidSpaceOwnershipExtent, got {error:?}")
    };
    assert_eq!(
        (actual_address, actual_length, actual_size),
        (address, length, logical_size)
    );
    assert_eq!(
        previous_end,
        if address == 1 {
            Superblock::new(Widths::EIGHT).build().len() as u64
        } else {
            logical_size
        }
    );
    drop(engine);
}

#[test]
fn inconsistent_heap_ownership_is_returned_as_a_typed_error() {
    let path = temp::temp_path("inconsistent_heap_ownership.h5");
    let heap = HeapHeader::new(u64::MAX)
        .managed_object_count(1)
        .build(Widths::EIGHT);
    let mut image = Image::new();
    let superblock = Superblock::new(Widths::EIGHT).version(SUPERBLOCK_VERSION);
    let heap_address = superblock.build().len() as u64;
    image.place(heap_address as usize, &heap);
    let info = AttributeInfoMessage::new(
        OffsetWidth::Eight,
        None,
        DecodedRelativeAddress::Defined(RelativeAddress::new(heap_address)),
        DecodedRelativeAddress::Undefined,
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap();
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::ATTRIBUTE_INFO,
                &info.to_bytes().unwrap(),
            ))
            .build(),
    );
    image.place(
        0,
        &superblock
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    std::fs::write(&path, image.build()).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let error = engine.check_space_ownership().unwrap_err();
    let Error::InvalidFractalHeapStorage { address } = error else {
        panic!("expected InvalidFractalHeapStorage, got {error:?}")
    };
    assert_eq!(address, heap_address);
    drop(engine);
}

#[test]
fn a_version_one_header_has_incomplete_ownership() {
    let path = temp::temp_path("version_one_ownership.h5");
    let mut image = Image::new();
    let superblock = Superblock::new(Widths::EIGHT).version(SUPERBLOCK_VERSION);
    let header_address = superblock.build().len();
    image.place(
        header_address,
        &HeaderV1::new().message(Message::nil(0)).build(),
    );
    image.place(
        0,
        &superblock
            .root_header_address(header_address as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    std::fs::write(&path, image.build()).unwrap();
    let engine = edit_test_util::open_engine(&path);
    assert_incomplete_reuse(&engine);
    drop(engine);
}

#[rstest]
#[case::unknown_message(Message::new(MessageType(0x7f), &[]))]
#[case::shared_dataspace(Message::new(MessageType::DATASPACE, &format::write::SharedReference::heap([0; format::FHEAP_ID_LEN]).to_bytes().unwrap()).with_flags(MessageFlags::SHARED))]
#[case::shared_attribute(Message::new(MessageType::ATTRIBUTE, &format::write::SharedReference::heap([0; format::FHEAP_ID_LEN]).to_bytes().unwrap()).with_flags(MessageFlags::SHARED))]
fn incomplete_coverage_still_returns_later_parser_errors(#[case] unsupported: Message) {
    let path = temp::temp_path("incomplete_malformed_ownership.h5");
    let bytes = ownership_chain(
        2,
        &[
            unsupported,
            Message::new(MessageType::DATA_LAYOUT, &[0xff, 0]),
        ],
    );
    std::fs::write(&path, bytes).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let error = engine.check_space_ownership().unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::InvalidLayoutVersion(0xff))
        ),
        "{error:?}"
    );
    drop(engine);
}

fn assert_incomplete_reuse(engine: &crate::edit::WriteEngine) {
    let Err(error) = engine.exclusive_chunk_owners() else {
        panic!("expected exclusive reuse refusal");
    };
    assert!(
        matches!(
            error,
            Error::AppendUnsupported("chunk storage ownership analysis is incomplete")
        ),
        "{error:?}"
    );
}

fn contiguous_extent(path: &Path, dataset: &str) -> Range<u64> {
    let file = File::from_bytes(std::fs::read(path).unwrap()).unwrap();
    let layout = file.dataset(dataset).unwrap().layout().unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = layout
    else {
        panic!("expected allocated contiguous storage, got {layout:?}");
    };
    address.get()..address.get() + size
}

fn ownership_chain(depth: usize, leaf: &[Message]) -> Vec<u8> {
    let mut image = Image::new();
    let superblock = Superblock::new(Widths::EIGHT).version(SUPERBLOCK_VERSION);
    let leaf_address = superblock.build().len();
    image.place(
        leaf_address,
        &Header::new().messages(leaf.iter().cloned()).build(),
    );
    let mut child = leaf_address;
    for _ in 1..depth {
        child = image.append(
            &Header::new()
                .message(Message::new(
                    MessageType::LINK,
                    &HardLink::new("child", child as u64).build(Widths::EIGHT),
                ))
                .build(),
        );
    }
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .version(SUPERBLOCK_VERSION)
            .root_header_address(child as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

fn datatype_message() -> Message {
    Message::new(
        MessageType::DATATYPE,
        &format::serialize_datatype(&Datatype::u8()).unwrap(),
    )
}

fn dataspace_message() -> Message {
    Message::new(MessageType::DATASPACE, &dataspace::scalar())
}

fn object_reference_dataset() -> Vec<Message> {
    let mut messages = global_heap_fixture::dataset_messages(
        &global_heap_fixture::object_reference(),
        &dataspace::scalar(),
    );
    messages.push(Message::new(
        MessageType::DATA_LAYOUT,
        &data_layout::contiguous(global_heap_fixture::UNDEFINED_ADDRESS, 0),
    ));
    messages
}

fn attribute_heap_at_superblock() -> Vec<u8> {
    AttributeInfoMessage::new(
        OffsetWidth::Eight,
        None,
        DecodedRelativeAddress::Defined(RelativeAddress::new(0)),
        DecodedRelativeAddress::Undefined,
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap()
    .to_bytes()
    .unwrap()
}

const SUPERBLOCK_VERSION: u8 = 3;

const USERBLOCK_SIZE: u64 = 512;

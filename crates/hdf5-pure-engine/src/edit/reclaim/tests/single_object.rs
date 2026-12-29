use std::fs;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::Datatype;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageType;
use rstest::rstest;
use test_util::datatype;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::widths::Widths;
use test_util_hdf5::global_heap;
use test_util_hdf5::global_heap::Fixture;
use test_util_hdf5::global_heap::Form;
use test_util_hdf5::userblock;

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::Chunk;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::File;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::FileBuilder;
use crate::LibVer;
use crate::edit::WriteEngine;
use crate::edit::group;
use crate::edit::object_header;
use crate::edit::reclaim::DyingObject;
use crate::edit::test_util as edit_test_util;
use crate::error::Error;
use crate::file_writer;

#[rstest]
#[case::zero(0)]
#[case::userblock(512)]
fn one_object_retains_complete_header_allocations_and_stored_page_classes(#[case] base: usize) {
    let path = test_util::temp::temp_path("complete-object-storage.h5");
    let bytes = test_util::generic_large::generic_large();
    fs::write(&path, &bytes).unwrap();
    if base != 0 {
        userblock::prepend(&path, &vec![0xA5; base]);
    }
    let bytes = fs::read(&path).unwrap();
    let base = u64::try_from(base).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let before = engine.space.reusable_sections().collect::<Vec<_>>();
    let dying = collect_dying(&engine, 512 + base).unwrap();
    assert!(dying.child_hard_links.is_empty());
    assert_eq!(
        dying.spans,
        [
            (range(512 + base, 268), FreeClass::Page(PageType::Meta)),
            (range(1_536 + base, 4_158), FreeClass::Dead),
            (range(1_024 + base, 512), FreeClass::Page(PageType::Raw)),
        ]
    );
    assert_eq!(engine.space.reusable_sections().collect::<Vec<_>>(), before);
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[test]
fn group_storage_lists_children_separately_from_own_spans() {
    let path = test_util::temp::temp_path("group-object-storage.h5");
    let mut fixture = Fixture::new();
    let data = u64::try_from(fixture.image.as_bytes().len()).unwrap();
    let messages = Form::ContiguousDataset.messages(
        &mut fixture,
        &Datatype::i32(),
        &[7_i32.to_le_bytes(), 11_i32.to_le_bytes()].concat(),
    );
    let value = fixture.append_header(messages);
    let value_len = u64::try_from(fixture.image.as_bytes().len()).unwrap() - value;
    let owner = fixture.append_header(vec![
        Message::new(
            MessageType::LINK_INFO,
            &file_writer::compact_link_info(file_writer::OFFSET_WIDTH)
                .to_bytes()
                .unwrap(),
        ),
        Message::new(MessageType::GROUP_INFO, &group::GROUP_INFO_BODY),
        global_heap::hard_link("value", value),
    ]);
    let owner_len = u64::try_from(fixture.image.as_bytes().len()).unwrap() - owner;
    fixture.link("first", owner);
    fixture.link("second", owner);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let own = collect_dying(&engine, owner).unwrap();
    assert_eq!(
        own.spans,
        [(range(owner, owner_len), FreeClass::Page(PageType::Meta))]
    );
    assert_eq!(own.child_hard_links, [PhysicalAddress::new(value)]);
    let child = collect_dying(&engine, value).unwrap();
    assert_eq!(
        child.spans,
        [
            (range(value, value_len), FreeClass::Page(PageType::Meta)),
            (range(data, 8), FreeClass::Page(PageType::Raw)),
        ]
    );
    assert!(child.child_hard_links.is_empty());
}

#[rstest]
#[case::absent(ObjectFailure::Absent)]
#[case::continuation(ObjectFailure::Continuation)]
#[case::unsupported(ObjectFailure::Unsupported)]
fn unaccounted_objects_return_no_reclaimed_storage(#[case] failure: ObjectFailure) {
    let path = test_util::temp::temp_path("unsupported-object-storage.h5");
    let address = match failure {
        ObjectFailure::Absent => {
            let bytes = test_util::generic_large::generic_large();
            let address = u64::try_from(bytes.len()).unwrap();
            fs::write(&path, bytes).unwrap();
            address
        }
        ObjectFailure::Continuation => {
            let mut bytes = test_util::generic_large::generic_large();
            bytes[1_536] ^= 1;
            fs::write(&path, bytes).unwrap();
            512
        }
        ObjectFailure::Unsupported => {
            let mut fixture = Fixture::new();
            let address = fixture.append_header(vec![Message::new(MessageType(0x7F), &[])]);
            fixture.link("unsupported", address);
            fixture.write(&path);
            address
        }
    };
    let engine = edit_test_util::open_engine(&path);
    match failure {
        ObjectFailure::Absent => {
            let err = collect_dying(&engine, address).unwrap_err();
            assert!(
                matches!(err, Error::EditUnsupported("truncated object header")),
                "{err:?}"
            );
        }
        ObjectFailure::Continuation => {
            let err = collect_dying(&engine, address).unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::EditUnsupported("invalid continuation block signature")
                ),
                "{err:?}"
            );
        }
        ObjectFailure::Unsupported => {
            let dying = collect_dying(&engine, address).unwrap();
            assert!(dying.spans.is_empty());
            assert!(dying.child_hard_links.is_empty());
        }
    }
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::plain(false)]
#[case::filtered(true)]
fn chunk_storage_uses_encoded_lengths_and_keeps_index_allocations(#[case] filtered: bool) {
    let path = test_util::temp::temp_path("chunk-object-storage.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page());
    let dataset = builder.create_dataset("d");
    dataset.with_data::<i32>(&[0; 256]).with_chunks(&[64]);
    if filtered {
        dataset.with_deflate(DeflateLevel::Six);
    }
    builder.write(&path).unwrap();
    let reader = File::open(&path).unwrap();
    let address = reader.dataset("d").unwrap().header_address().unwrap();
    let chunks = reader.dataset("d").unwrap().chunks().unwrap();
    assert_eq!(chunks.len(), 4);
    let encoded_bytes = chunks.iter().map(Chunk::storage_size).sum::<u64>();
    if filtered {
        assert!(encoded_bytes < 1_024);
    } else {
        assert_eq!(encoded_bytes, 1_024);
    }
    drop(reader);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.child_hard_links.is_empty());
    assert_eq!(dying.spans.len(), 7);
    for chunk in chunks {
        assert_eq!(
            dying
                .spans
                .iter()
                .filter(|&&(range, class)| {
                    range.start() == chunk.address()
                        && range.length() == chunk.storage_size()
                        && class == FreeClass::Page(PageType::Raw)
                })
                .count(),
            1
        );
    }
}

#[rstest]
#[case::group_info_only(EmptyV2GroupShape::GroupInfoOnly)]
#[case::empty_header(EmptyV2GroupShape::EmptyHeader)]
#[case::continuation_without_group_messages(EmptyV2GroupShape::ContinuationWithoutGroupMessages)]
fn empty_v2_group_without_link_info_or_link_reclaims_header_chunks(
    #[case] shape: EmptyV2GroupShape,
) {
    let path = test_util::temp::temp_path("empty-v2-group-storage.h5");
    let mut fixture = Fixture::new();
    let (address, expected_spans) = match shape {
        EmptyV2GroupShape::GroupInfoOnly => {
            let start = fixture.append_header(vec![Message::new(
                MessageType::GROUP_INFO,
                &group::GROUP_INFO_BODY,
            )]);
            let len = u64::try_from(fixture.image.as_bytes().len()).unwrap() - start;
            (
                start,
                vec![(range(start, len), FreeClass::Page(PageType::Meta))],
            )
        }
        EmptyV2GroupShape::EmptyHeader => {
            let start = fixture.append_header(Vec::new());
            let len = u64::try_from(fixture.image.as_bytes().len()).unwrap() - start;
            (
                start,
                vec![(range(start, len), FreeClass::Page(PageType::Meta))],
            )
        }
        EmptyV2GroupShape::ContinuationWithoutGroupMessages => {
            let continuation = v2_header::continuation_chunk(
                &[Message::nil(8)],
                v2_header::HeaderFlags::default(),
            );
            let continuation_at = fixture.image.append(&continuation);
            let header = v2_header::Header::new()
                .message(Message::nil(8))
                .continuation(continuation_at, &continuation, Widths::EIGHT)
                .build();
            let start = u64::try_from(fixture.image.append(&header)).unwrap();
            let spans = vec![
                (
                    range(start, u64::try_from(header.len()).unwrap()),
                    FreeClass::Page(PageType::Meta),
                ),
                (
                    range(
                        u64::try_from(continuation_at).unwrap(),
                        u64::try_from(continuation.len()).unwrap(),
                    ),
                    FreeClass::Page(PageType::Meta),
                ),
            ];
            (start, spans)
        }
    };
    fixture.link("empty", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.child_hard_links.is_empty());
    assert_eq!(dying.spans, expected_spans);
}

#[test]
fn committed_datatype_without_data_layout_returns_no_reclaimed_storage() {
    let path = test_util::temp::temp_path("committed-datatype-storage.h5");
    let mut fixture = Fixture::new();
    let address = fixture.append_header(vec![Message::new(
        MessageType::DATATYPE,
        &datatype::f64_le(),
    )]);
    fixture.link("named_type", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.spans.is_empty());
    assert!(dying.child_hard_links.is_empty());
}

#[test]
fn empty_v1_header_without_group_or_layout_messages_returns_no_reclaimed_storage() {
    let path = test_util::temp::temp_path("empty-v1-header-storage.h5");
    let mut fixture = Fixture::new();
    let header = v1_header::Header::new().message(Message::nil(8)).build();
    let address = u64::try_from(fixture.image.append(&header)).unwrap();
    fixture.link("empty_v1", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.spans.is_empty());
    assert!(dying.child_hard_links.is_empty());
}

#[test]
fn group_mixing_symbol_table_and_group_info_is_rejected() {
    let path = test_util::temp::temp_path("mixed-symbol-table-group-info.h5");
    let mut fixture = Fixture::new();
    let address = fixture.append_header(vec![
        Message::new(MessageType::SYMBOL_TABLE, &[0; 16]),
        Message::new(MessageType::GROUP_INFO, &group::GROUP_INFO_BODY),
    ]);
    fixture.link("mixed", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let err = collect_dying(&engine, address).unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "a group mixes symbol-table storage with modern link storage"
    );
}

#[test]
fn external_storage_dataset_returns_no_reclaimed_storage() {
    let path = test_util::temp::temp_path("external-dataset-storage.h5");
    let mut fixture = Fixture::new();
    let mut messages = Form::ContiguousDataset.messages(
        &mut fixture,
        &Datatype::i32(),
        &[7_i32.to_le_bytes()].concat(),
    );
    messages.push(Message::new(MessageType::EXTERNAL_DATA_FILES, &[0; 2]));
    let address = fixture.append_header(messages);
    fixture.link("external", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.spans.is_empty());
    assert!(dying.child_hard_links.is_empty());
}

#[test]
fn zero_size_contiguous_dataset_with_defined_address_reclaims_only_its_header() {
    let path = test_util::temp::temp_path("zero-size-contiguous-storage.h5");
    let mut fixture = Fixture::new();
    let data_offset = u64::try_from(fixture.image.append(&[0; 8])).unwrap();
    let layout = file_writer::contiguous_data_layout(
        LibVer::LATEST,
        RelativeAddress::new(data_offset),
        0,
        FormatWidths::EIGHT,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let address = fixture.append_header(vec![Message::new(MessageType::DATA_LAYOUT, &layout)]);
    let header_len = u64::try_from(fixture.image.as_bytes().len()).unwrap() - address;
    fixture.link("empty_contiguous", address);
    fixture.write(&path);
    let engine = edit_test_util::open_engine(&path);
    let dying = collect_dying(&engine, address).unwrap();
    assert!(dying.child_hard_links.is_empty());
    assert_eq!(
        dying.spans,
        [(range(address, header_len), FreeClass::Page(PageType::Meta))]
    );
}

#[derive(Clone, Copy)]
enum EmptyV2GroupShape {
    ContinuationWithoutGroupMessages,
    EmptyHeader,
    GroupInfoOnly,
}

#[derive(Clone, Copy)]
enum ObjectFailure {
    Absent,
    Continuation,
    Unsupported,
}

fn collect_dying(engine: &WriteEngine, address: u64) -> Result<DyingObject, Error> {
    let chunks = object_header::read_header_chunks(
        &engine.image(),
        PhysicalAddress::new(address),
        engine.address_map(),
        engine.widths(),
    )?;
    let region = chunks.to_region(engine.widths())?;
    engine.collect_dying_object_storage(&chunks, &region)
}

fn range(address: u64, length: u64) -> FileRange {
    FileRange::new(PhysicalAddress::new(address), length).unwrap()
}

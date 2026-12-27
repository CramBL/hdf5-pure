use std::io::ErrorKind;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::{Extent, PageTransition, PageType, SessionSpace};
use rstest::rstest;
use test_util::disk_log;
use test_util_hdf5::dataset::FiniteChunkIndex;

use crate::edit::WriteEngine;
use crate::edit::test_util as edit_test_util;
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::source::Source as _;
use crate::{File, FileBuilder};

#[rstest]
#[case::small(4)]
#[case::large(64)]
fn finite_appends_skip_unrelated_groups_before_and_after_commit(
    #[case] groups: usize,
    #[values(FiniteChunkIndex::Fixed, FiniteChunkIndex::Single)] index: FiniteChunkIndex,
) {
    use alloc::sync::Arc;
    use std::sync::Mutex;

    use hdf5_pure_core::__private::FileRange;

    use crate::FileAccessProperties;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("owned.h5");
    let mut builder = FileBuilder::new();
    for name in ["d", "e"] {
        builder
            .create_dataset(name)
            .with_data::<i32>(&[0])
            .with_maxshape(&[MaxExtent::fixed(index.maximum() * 4).unwrap()])
            .with_chunks(&[16]);
    }
    for index in 0..groups {
        let group = builder.create_group(&format!("g{index}")).finish();
        builder.add_group(group);
    }
    builder.write(&path).unwrap();

    let reads = Arc::new(Mutex::new(Vec::<FileRange>::new()));
    let file = File::from_test_edit_session(
        edit_test_util::open_observed_engine(&path, Arc::clone(&reads)),
        FileAccessProperties::new(),
    )
    .unwrap();
    let witness = FileRange::new(
        PhysicalAddress::new(file.group("g0").unwrap().header_address().unwrap()),
        4,
    )
    .unwrap();
    let append = |name, value| {
        let mut dataset = file.dataset(name).unwrap();
        reads.lock().unwrap().clear();
        dataset.append(&[value]).unwrap();
        let observed = core::mem::take(&mut *reads.lock().unwrap());
        observed.iter().any(|read| read.overlaps(witness))
    };
    assert!(!append("d", 1));
    assert!(!append("e", 2));
    file.root().create_group("new").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.group("g0").unwrap().header_address().unwrap(),
        witness.start().get()
    );
    assert!(!append("e", 3));
    assert!(!append("d", 4));
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<i32>().unwrap(), [0, 1, 4]);
    assert_eq!(file.dataset("e").unwrap().read::<i32>().unwrap(), [0, 2, 3]);
    assert_eq!(file.root().groups().unwrap().len(), groups + 1);
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum UnrelatedContent {
    DatasetComment,
    DeepGroupChain,
    ObjectReferenceDataset,
    SharedMessageSibling,
    SiblingComment,
    VersionOneSibling,
}

#[rstest]
#[case::dataset_comment(UnrelatedContent::DatasetComment)]
#[case::sibling_comment(UnrelatedContent::SiblingComment)]
#[case::v1_sibling(UnrelatedContent::VersionOneSibling)]
#[case::shared_message_sibling(UnrelatedContent::SharedMessageSibling)]
#[case::object_reference_dataset(UnrelatedContent::ObjectReferenceDataset)]
#[case::deep_group_chain(UnrelatedContent::DeepGroupChain)]
fn finite_appends_succeed_with_unrelated_objects_and_interleaved_commits(
    #[case] content: UnrelatedContent,
    #[values(FiniteChunkIndex::Fixed, FiniteChunkIndex::Single)] index: FiniteChunkIndex,
) {
    use hdf5_pure_core::AttrValue;
    use hdf5_pure_format::__private as format;
    use hdf5_pure_format::__private::AccessMode;
    use hdf5_pure_format::__private::Encode as _;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_metadata::__private::object_header;
    use test_util::data_layout;
    use test_util::dataspace;
    use test_util::image::Image;
    use test_util::link_message::HardLink;
    use test_util::object_header::Message;
    use test_util::object_header::MessageFlags;
    use test_util::object_header::MessageType as RecordType;
    use test_util::object_header::v1::Header as HeaderV1;
    use test_util::object_header::v2::Header as HeaderV2;
    use test_util::superblock::v2::Superblock;
    use test_util::widths::Widths;
    use test_util_hdf5::global_heap_fixture;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("unrelated.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    let base_bytes = builder.finish().unwrap();

    let base_file = File::from_bytes(base_bytes.clone()).unwrap();
    let dataset_addr = base_file.dataset("d").unwrap().header_address().unwrap();
    let widths = FormatWidths {
        offsets: base_file.superblock().offset_size(),
        lengths: base_file.superblock().length_size(),
    };
    let parsed_dataset = object_header::parse_with_base(
        &base_bytes,
        AccessMode::ReadOnly,
        usize::try_from(dataset_addr).unwrap(),
        widths,
        base_file.base_address(),
    )
    .unwrap();
    let mut dataset_messages = parsed_dataset
        .messages
        .iter()
        .map(|message| Message::new(RecordType(message.msg_type.to_u16()), &message.data))
        .collect::<Vec<_>>();
    base_file.close().unwrap();

    let mut image = Image::starting_with(&base_bytes);
    let dataset_target = if matches!(content, UnrelatedContent::DatasetComment) {
        dataset_messages.push(Message::new(RecordType::OBJECT_COMMENT, b"note\0"));
        image.append(&HeaderV2::new().messages(dataset_messages).build()) as u64
    } else {
        dataset_addr
    };

    let sibling_addr = match content {
        UnrelatedContent::DatasetComment => None,
        UnrelatedContent::SiblingComment => Some(
            image.append(
                &HeaderV2::new()
                    .message(Message::new(RecordType::OBJECT_COMMENT, b"sibling\0"))
                    .build(),
            ) as u64,
        ),
        UnrelatedContent::VersionOneSibling => {
            Some(image.append(&HeaderV1::new().message(Message::nil(0)).build()) as u64)
        }
        UnrelatedContent::SharedMessageSibling => {
            let shared = format::write::SharedReference::heap([0; format::FHEAP_ID_LEN])
                .to_bytes()
                .unwrap();
            Some(
                image.append(
                    &HeaderV2::new()
                        .message(
                            Message::new(RecordType::ATTRIBUTE, &shared)
                                .with_flags(MessageFlags::SHARED),
                        )
                        .build(),
                ) as u64,
            )
        }
        UnrelatedContent::ObjectReferenceDataset => {
            let mut messages = global_heap_fixture::dataset_messages(
                &global_heap_fixture::object_reference(),
                &dataspace::scalar(),
            );
            messages.push(Message::new(
                RecordType::DATA_LAYOUT,
                &data_layout::contiguous(global_heap_fixture::UNDEFINED_ADDRESS, 0),
            ));
            Some(image.append(&HeaderV2::new().messages(messages).build()) as u64)
        }
        UnrelatedContent::DeepGroupChain => {
            let mut child = image.append(&HeaderV2::new().build()) as u64;
            for _ in 0..1_005 {
                child = image.append(
                    &HeaderV2::new()
                        .message(Message::new(
                            RecordType::LINK,
                            &HardLink::new("next", child).build(Widths::EIGHT),
                        ))
                        .build(),
                ) as u64;
            }
            Some(child)
        }
    };

    let mut root_header = HeaderV2::new().message(Message::new(
        RecordType::LINK,
        &HardLink::new("d", dataset_target).build(Widths::EIGHT),
    ));
    if let Some(sibling) = sibling_addr {
        root_header = root_header.message(Message::new(
            RecordType::LINK,
            &HardLink::new("other", sibling).build(Widths::EIGHT),
        ));
    }
    let root_addr = image.append(&root_header.build()) as u64;
    let eof = image.as_bytes().len() as u64;
    let superblock = Superblock::new(Widths::EIGHT)
        .version(3)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &superblock);
    std::fs::write(&path, image.build()).unwrap();

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[1_i32]).unwrap();
    drop(dataset);
    file.root()
        .set_attr("commit_step", AttrValue::I32(1))
        .unwrap();
    file.commit().unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[2_i32, 3_i32]).unwrap();
    drop(dataset);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        reopened
            .root()
            .attr("commit_step")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(1)
    );
    reopened.close().unwrap();
}

#[rstest]
fn hard_linked_finite_datasets_append_in_place(
    #[values(FiniteChunkIndex::Fixed, FiniteChunkIndex::Single)] index: FiniteChunkIndex,
) {
    use hdf5_pure_format::__private::AccessMode;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_metadata::__private::object_header;
    use test_util::image::Image;
    use test_util::link_message::HardLink;
    use test_util::object_header::Message;
    use test_util::object_header::MessageType as RecordType;
    use test_util::object_header::v2::Header as HeaderV2;
    use test_util::superblock::v2::Superblock;
    use test_util::widths::Widths;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("hard_linked.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    let base_bytes = builder.finish().unwrap();

    let base_file = File::from_bytes(base_bytes.clone()).unwrap();
    let dataset_addr = base_file.dataset("d").unwrap().header_address().unwrap();
    let widths = FormatWidths {
        offsets: base_file.superblock().offset_size(),
        lengths: base_file.superblock().length_size(),
    };
    let parsed_dataset = object_header::parse_with_base(
        &base_bytes,
        AccessMode::ReadOnly,
        usize::try_from(dataset_addr).unwrap(),
        widths,
        base_file.base_address(),
    )
    .unwrap();
    let mut dataset_messages = parsed_dataset
        .messages
        .iter()
        .map(|message| Message::new(RecordType(message.msg_type.to_u16()), &message.data))
        .collect::<Vec<_>>();
    base_file.close().unwrap();
    dataset_messages.push(Message::reference_count(2));

    let mut image = Image::starting_with(&base_bytes);
    let shared_addr = image.append(&HeaderV2::new().messages(dataset_messages).build()) as u64;
    let root_addr = image.append(
        &HeaderV2::new()
            .message(Message::new(
                RecordType::LINK,
                &HardLink::new("d", shared_addr).build(Widths::EIGHT),
            ))
            .message(Message::new(
                RecordType::LINK,
                &HardLink::new("alias", shared_addr).build(Widths::EIGHT),
            ))
            .build(),
    ) as u64;
    let superblock = Superblock::new(Widths::EIGHT)
        .version(3)
        .root_header_address(root_addr)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &superblock);
    std::fs::write(&path, image.build()).unwrap();

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[1_i32, 2_i32]).unwrap();
    drop(dataset);
    let mut alias = file.dataset("alias").unwrap();
    alias.append(&[3_i32]).unwrap();
    drop(alias);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        reopened.dataset("alias").unwrap().read::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    reopened.close().unwrap();
}

#[derive(Clone, Copy)]
enum SystemOverlapTarget {
    PersistedFreeSpace,
    PersistedManagerBlock,
    Superblock,
}

#[rstest]
fn finite_chunk_overlapping_free_space_superblock_or_manager_is_rejected(
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
    #[values(
        FileSpaceSettings::fsm_aggr().with_persistence(true),
        FileSpaceSettings::page().with_persistence(true)
    )]
    settings: hdf5_pure_core::ManagedFileSpaceSettings,
    #[values(crate::SyncPolicy::Always, crate::SyncPolicy::OnClose)] policy: crate::SyncPolicy,
    #[values(
        SystemOverlapTarget::PersistedFreeSpace,
        SystemOverlapTarget::PersistedManagerBlock,
        SystemOverlapTarget::Superblock
    )]
    target: SystemOverlapTarget,
) {
    use hdf5_pure_format::__private::Narrow as _;

    use crate::FileAccessProperties;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("system_overlap.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    builder
        .create_dataset("scratch")
        .with_data::<i32>(&[10; 128]);
    builder.write(&path).unwrap();

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.root().delete("scratch").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let engine = edit_test_util::open_engine(&path);
    let widths = engine.context.widths();
    let sb = engine.context.superblock();
    let logical_size = sb.eof_address().get();
    let superblock_len = format::superblock_encoded_len(sb.version(), widths).to_u64();
    let (target_addr, expected_prev_end) = match target {
        SystemOverlapTarget::Superblock => (16_u64, superblock_len),
        SystemOverlapTarget::PersistedFreeSpace => {
            let free = engine
                .reusable_free_sections()
                .unwrap()
                .sections()
                .iter()
                .find(|section| section.length().get() >= 16)
                .copied()
                .expect("deleted scratch dataset should leave persisted free space");
            (
                free.address().get(),
                free.address().get() + free.length().get(),
            )
        }
        SystemOverlapTarget::PersistedManagerBlock => {
            let block = engine
                .persist
                .as_ref()
                .unwrap()
                .old_blocks
                .iter()
                .copied()
                .find(|block| block.len().get() >= 16)
                .expect("persisted file should record active extension/manager blocks");
            (block.start().get(), block.end().get())
        }
    };
    drop(engine);

    let mut bytes = std::fs::read(&path).unwrap();
    let reader = File::from_bytes(bytes.clone()).unwrap();
    let ds_addr = PhysicalAddress::new(reader.dataset("d").unwrap().header_address().unwrap());
    let address_map = reader.address_map();
    reader.close().unwrap();

    retarget_finite_chunk(&mut bytes, ds_addr, address_map, widths, target_addr);

    let before = bytes;
    std::fs::write(&path, &before).unwrap();
    let fapl = FileAccessProperties::new().with_sync_policy(policy);
    let file = File::open_rw_with_options(&path, fapl).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let error = dataset.append(&[1_i32]).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: 16,
                previous_end,
                logical_size: actual_size,
            } if address == target_addr
                && previous_end == expected_prev_end
                && actual_size == logical_size
        ),
        "{error:?}"
    );
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.sync().unwrap();
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
fn fixed_array_cross_window_alias_across_consecutive_appends_is_rejected(
    #[values(
        FileSpaceSettings::fsm_aggr().with_persistence(true),
        FileSpaceSettings::page().with_persistence(true)
    )]
    settings: hdf5_pure_core::ManagedFileSpaceSettings,
    #[values(crate::SyncPolicy::Always, crate::SyncPolicy::OnClose)] policy: crate::SyncPolicy,
) {
    use hdf5_pure_core::__private::FileRegion;
    use hdf5_pure_core::MessageType;
    use hdf5_pure_format::__private::ChunkIndexLayout;
    use hdf5_pure_format::__private::DataLayout;
    use hdf5_pure_format::__private::FixedArrayHeaderLocator;
    use hdf5_pure_format::__private::Narrow as _;
    use test_util::widths::Widths;

    use crate::FileAccessProperties;
    use crate::edit::object_header;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cross_window_alias.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(12).unwrap()])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    let reader = File::from_bytes(bytes.clone()).unwrap();
    let ds_addr = PhysicalAddress::new(reader.dataset("d").unwrap().header_address().unwrap());
    let address_map = reader.address_map();
    let widths = FormatWidths {
        offsets: reader.superblock().offset_size(),
        lengths: reader.superblock().length_size(),
    };
    let orig_addr = reader.dataset("d").unwrap().chunks().unwrap()[0]
        .address()
        .get();
    reader.close().unwrap();

    let chunks = object_header::read_oh_chunks(
        &crate::source::BytesSource::new(&bytes),
        ds_addr,
        address_map,
        widths,
    )
    .unwrap();
    let mut fa_addr = None;
    for chunk in &chunks {
        let (region, mut pos) = chunk.message_region();
        while let Some(record) = chunk.layout().next_message(region, pos).unwrap() {
            if record.msg_type() == MessageType::DATA_LAYOUT {
                let layout = DataLayout::decode_prefix(record.body(), widths)
                    .unwrap()
                    .into_value()
                    .into_layout();
                if let DataLayout::Chunked {
                    index: ChunkIndexLayout::FixedArray { address },
                    ..
                } = layout
                {
                    fa_addr = address;
                }
                break;
            }
            pos = record.range().end;
        }
    }
    let locator =
        FixedArrayHeaderLocator::new(widths, address_map.effective_base(), fa_addr.unwrap());
    let fa_range = locator.parse_range().unwrap();
    let fa_header = locator
        .parse(
            FileRegion::new(
                fa_range,
                &bytes[fa_range.start().get().to_usize().unwrap()
                    ..fa_range.end().get().to_usize().unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    let block = fa_header.data_block().unwrap();
    let records = [
        Some(test_util::fixed_array::Entry {
            address: orig_addr,
            stored_size: 16,
            filter_mask: 0,
        }),
        Some(test_util::fixed_array::Entry {
            address: orig_addr,
            stored_size: 16,
            filter_mask: 0,
        }),
        None,
    ];
    let replacement = test_util::fixed_array::data_block(
        Widths::EIGHT,
        test_util::fixed_array::Client::Unfiltered,
        fa_header.page_bits(),
        &records,
        fa_header.range().start().get(),
    );
    let block_start = block.range().start().get().to_usize().unwrap();
    assert_eq!(replacement.len().to_u64(), block.range().length());
    bytes[block_start..block_start + replacement.len()].copy_from_slice(&replacement);
    std::fs::write(&path, &bytes).unwrap();

    let fapl = FileAccessProperties::new().with_sync_policy(policy);
    let file = File::open_rw_with_options(&path, fapl).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[1_i32, 2, 3]).unwrap();
    let after_first = file.disk_bytes().unwrap();

    let error = dataset.append(&[4_i32]).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: 16,
                previous_end,
                ..
            } if address == orig_addr && previous_end >= orig_addr + 16
        ),
        "{error:?}"
    );
    assert_eq!(file.disk_bytes().unwrap(), after_first);
    drop(dataset);
    file.sync().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    reopened.close().unwrap();
}

#[rstest]
fn fixed_array_data_block_overlapping_superblock_free_space_or_manager_is_rejected(
    #[values(
        SystemOverlapTarget::PersistedFreeSpace,
        SystemOverlapTarget::PersistedManagerBlock,
        SystemOverlapTarget::Superblock
    )]
    target: SystemOverlapTarget,
) {
    use hdf5_pure_core::__private::FileRegion;
    use hdf5_pure_core::MessageType;
    use hdf5_pure_format::__private::ChunkIndexLayout;
    use hdf5_pure_format::__private::DataLayout;
    use hdf5_pure_format::__private::FixedArrayHeaderLocator;
    use hdf5_pure_format::__private::Narrow as _;
    use test_util::widths::Widths;

    use crate::edit::object_header;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fadb_system_overlap.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(12).unwrap()])
        .with_chunks(&[4]);
    builder
        .create_dataset("scratch")
        .with_data::<i32>(&[10; 128]);
    builder.write(&path).unwrap();

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.root().delete("scratch").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let engine = edit_test_util::open_engine(&path);
    let widths = engine.context.widths();
    let sb = engine.context.superblock();
    let superblock_len = format::superblock_encoded_len(sb.version(), widths).to_u64();
    let (target_addr, expected_prev_end) = match target {
        SystemOverlapTarget::Superblock => (0_u64, superblock_len),
        SystemOverlapTarget::PersistedFreeSpace => {
            let free = engine
                .reusable_free_sections()
                .unwrap()
                .sections()
                .iter()
                .find(|section| section.length().get() >= 16)
                .copied()
                .expect("deleted scratch dataset should leave persisted free space");
            (
                free.address().get(),
                free.address().get() + free.length().get(),
            )
        }
        SystemOverlapTarget::PersistedManagerBlock => {
            let block = engine.persist.as_ref().unwrap().old_blocks[0];
            (block.start().get(), block.end().get())
        }
    };
    drop(engine);

    let mut bytes = std::fs::read(&path).unwrap();
    let reader = File::from_bytes(bytes.clone()).unwrap();
    let ds_addr = PhysicalAddress::new(reader.dataset("d").unwrap().header_address().unwrap());
    let address_map = reader.address_map();
    reader.close().unwrap();

    let chunks = object_header::read_oh_chunks(
        &crate::source::BytesSource::new(&bytes),
        ds_addr,
        address_map,
        widths,
    )
    .unwrap();
    let mut fa_addr = None;
    for chunk in &chunks {
        let (region, mut pos) = chunk.message_region();
        while let Some(record) = chunk.layout().next_message(region, pos).unwrap() {
            if record.msg_type() == MessageType::DATA_LAYOUT {
                let layout = DataLayout::decode_prefix(record.body(), widths)
                    .unwrap()
                    .into_value()
                    .into_layout();
                if let DataLayout::Chunked {
                    index: ChunkIndexLayout::FixedArray { address },
                    ..
                } = layout
                {
                    fa_addr = address;
                }
                break;
            }
            pos = record.range().end;
        }
    }
    let locator =
        FixedArrayHeaderLocator::new(widths, address_map.effective_base(), fa_addr.unwrap());
    let fa_range = locator.parse_range().unwrap();
    let fa_start = fa_range.start().get().to_usize().unwrap();
    let fa_end = fa_range.end().get().to_usize().unwrap();
    let fa_header = locator
        .parse(FileRegion::new(fa_range, &bytes[fa_start..fa_end]).unwrap())
        .unwrap();
    let replacement_header = test_util::fixed_array::header(
        Widths::EIGHT,
        test_util::fixed_array::Client::Unfiltered,
        fa_header.page_bits(),
        fa_header.entries(),
        Some(target_addr),
    );
    bytes[fa_start..fa_start + replacement_header.len()].copy_from_slice(&replacement_header);

    let before = bytes;
    std::fs::write(&path, &before).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let error = dataset.append(&[1_i32]).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                previous_end,
                ..
            } if address == target_addr && previous_end == expected_prev_end
        ),
        "{error:?}"
    );
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

fn retarget_finite_chunk(
    bytes: &mut [u8],
    ds_addr: PhysicalAddress,
    address_map: AddressMap,
    widths: FormatWidths,
    target_addr: u64,
) {
    use hdf5_pure_core::__private::FileRegion;
    use hdf5_pure_core::MessageType;
    use hdf5_pure_format::__private::ChunkIndexFields;
    use hdf5_pure_format::__private::ChunkIndexLayout;
    use hdf5_pure_format::__private::ChunkRecord;
    use hdf5_pure_format::__private::DataLayout;
    use hdf5_pure_format::__private::FixedArrayHeaderLocator;
    use hdf5_pure_format::__private::Narrow as _;
    use test_util::checksum;
    use test_util::fixed_array;
    use test_util::widths::Widths;

    use crate::edit::object_header;
    use crate::source::BytesSource;

    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&*bytes), ds_addr, address_map, widths)
            .unwrap();
    let mut layout_pos = None;
    for chunk in &chunks {
        let (region, mut pos) = chunk.message_region();
        while let Some(record) = chunk.layout().next_message(region, pos).unwrap() {
            if record.msg_type() == MessageType::DATA_LAYOUT {
                let body_start =
                    chunk.span.start().get().to_usize().unwrap() + record.body_range().start;
                layout_pos = Some((chunk.span, body_start, record.body().to_vec()));
                break;
            }
            pos = record.range().end;
        }
    }
    let (chunk_span, layout_start, layout_body) = layout_pos.unwrap();
    let (layout, fields) = DataLayout::decode_prefix(&layout_body, widths)
        .unwrap()
        .into_value()
        .into_parts();
    match (layout, fields) {
        (DataLayout::Chunked { .. }, Some(ChunkIndexFields::SingleChunk(field))) => {
            let encoded = field
                .encode(Some(ChunkRecord {
                    address: RelativeAddress::new(target_addr),
                    stored_size: 16,
                    filter_mask: 0,
                }))
                .unwrap();
            let field_start = layout_start + field.range().start;
            bytes[field_start..field_start + encoded.as_bytes().len()]
                .copy_from_slice(encoded.as_bytes());
            checksum::restamp(
                bytes,
                chunk_span.start().get().to_usize().unwrap(),
                chunk_span.length().to_usize().unwrap(),
            );
        }
        (
            DataLayout::Chunked {
                index:
                    ChunkIndexLayout::FixedArray {
                        address: Some(fa_addr),
                    },
                ..
            },
            Some(ChunkIndexFields::FixedArray { .. }),
        ) => {
            let locator =
                FixedArrayHeaderLocator::new(widths, address_map.effective_base(), fa_addr);
            let fa_range = locator.parse_range().unwrap();
            let fa_start = fa_range.start().get().to_usize().unwrap();
            let fa_end = fa_range.end().get().to_usize().unwrap();
            let fa_header = locator
                .parse(FileRegion::new(fa_range, &bytes[fa_start..fa_end]).unwrap())
                .unwrap();
            let block = fa_header.data_block().unwrap();
            let mut records = vec![None; fa_header.entries().to_usize().unwrap()];
            records[0] = Some(fixed_array::Entry {
                address: target_addr,
                stored_size: 16,
                filter_mask: 0,
            });
            let replacement = fixed_array::data_block(
                Widths::EIGHT,
                fixed_array::Client::Unfiltered,
                fa_header.page_bits(),
                &records,
                fa_header.range().start().get(),
            );
            let block_start = block.range().start().get().to_usize().unwrap();
            assert_eq!(replacement.len().to_u64(), block.range().length());
            bytes[block_start..block_start + replacement.len()].copy_from_slice(&replacement);
        }
        other => panic!("unexpected layout: {other:?}"),
    }
}

#[rstest]
fn finite_chunk_overlapping_non_persistent_superblock_extension_is_rejected(
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("non_persistent_ext_overlap.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(false));
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();

    let engine = edit_test_util::open_engine(&path);
    assert!(engine.persist.is_none());
    let ext_chunk = engine.extension_chunks[0];
    let widths = engine.context.widths();
    let logical_size = engine.context.superblock().eof_address().get();
    drop(engine);

    let mut bytes = std::fs::read(&path).unwrap();
    let reader = File::from_bytes(bytes.clone()).unwrap();
    let ds_addr = PhysicalAddress::new(reader.dataset("d").unwrap().header_address().unwrap());
    let address_map = reader.address_map();
    reader.close().unwrap();

    let target_addr = ext_chunk.start().get();
    retarget_finite_chunk(&mut bytes, ds_addr, address_map, widths, target_addr);

    let before = bytes;
    std::fs::write(&path, &before).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let error = dataset.append(&[1_i32]).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: 16,
                previous_end,
                logical_size: actual_size,
            } if address == target_addr
                && previous_end == ext_chunk.end().get()
                && actual_size == logical_size
        ),
        "{error:?}"
    );
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
fn finite_chunk_overlapping_v1_persisting_superblock_extension_is_rejected(
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    use hdf5_pure_core::__private::{FileRange, SuperblockExt as _};
    use hdf5_pure_core::EofAddress;
    use hdf5_pure_format::__private::{Encode as _, write};
    use hdf5_pure_metadata::__private::superblock;
    use test_util::object_header::{Message as WireMessage, MessageType as WireType, v1};

    use crate::PersistedFreeSpacePolicy;
    use crate::edit::{FileContext, OpeningExtension};
    use crate::file_lock::FileLocking;
    use crate::source::{BytesSource, MetadataCacheConfig};

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("v1_persisting_ext_overlap.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    let located = superblock::read(&bytes[..]).unwrap();
    let widths = located.widths;
    let mut sb = located.superblock.clone();
    let context = FileContext::new(located).unwrap();
    let (_, info) = OpeningExtension::read(&BytesSource::new(&bytes), &context)
        .unwrap()
        .info
        .unwrap();
    assert!(info.persist());

    let mut body = write::FileSpaceInfo::new(widths, &info)
        .unwrap()
        .to_bytes()
        .unwrap();
    body.resize(
        body.len().div_ceil(v1::MESSAGE_ALIGNMENT) * v1::MESSAGE_ALIGNMENT,
        0,
    );
    let v1_ext = v1::Header::new()
        .message(WireMessage::new(WireType::FILE_SPACE_INFO, &body))
        .build();
    let v1_ext_addr = bytes.len() as u64;
    let v1_ext_len = v1_ext.len() as u64;
    bytes.extend_from_slice(&v1_ext);
    let logical_size = bytes.len() as u64;
    sb.set_superblock_extension_address(Some(RelativeAddress::new(v1_ext_addr)));
    sb.set_eof_address(EofAddress::new(logical_size));
    let encoded_sb = write::Superblock::new(&sb).unwrap().to_bytes().unwrap();
    bytes[..encoded_sb.len()].copy_from_slice(&encoded_sb);

    let reader = File::from_bytes(bytes.clone()).unwrap();
    let ds_addr = PhysicalAddress::new(reader.dataset("d").unwrap().header_address().unwrap());
    let address_map = reader.address_map();
    reader.close().unwrap();

    retarget_finite_chunk(&mut bytes, ds_addr, address_map, widths, v1_ext_addr);
    let before = bytes;
    std::fs::write(&path, &before).unwrap();

    let Err(strict_error) = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    ) else {
        panic!("strict open accepted a v1 superblock extension");
    };
    let Error::EditUnsupported(reason) = strict_error else {
        panic!("expected EditUnsupported, got {strict_error:?}");
    };
    assert_eq!(reason, "an object does not use a version 2 object header");

    let engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    let persist = engine.persist.as_ref().unwrap();
    assert!(
        persist
            .old_blocks
            .iter()
            .all(|block| block.start().get() != v1_ext_addr)
    );
    let ext_chunk = FileRange::new(PhysicalAddress::new(v1_ext_addr), v1_ext_len).unwrap();
    assert_eq!(engine.extension_chunks, [ext_chunk]);
    drop(engine);

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let error = dataset.append(&[1_i32]).unwrap_err();
    let Error::InvalidSpaceOwnershipExtent {
        address,
        length,
        previous_end,
        logical_size: actual_size,
    } = error
    else {
        panic!("expected InvalidSpaceOwnershipExtent, got {error:?}");
    };
    assert_eq!(address, v1_ext_addr);
    assert_eq!(length, 16);
    assert_eq!(previous_end, ext_chunk.end().get());
    assert_eq!(actual_size, logical_size);
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

mod growth;
mod initialization;

#[rstest]
fn raw_fallback_pads_to_the_prepared_address(#[values(0, 262_144)] base: u64) {
    let (_directory, mut engine) = engine(base);
    let start = engine.image.len();
    let address = PhysicalAddress::new(start + PAGE - 19);
    assert_eq!(
        engine
            .store()
            .append_into_raw_page(0, |at| {
                assert_eq!(at, address);
                Ok(Vec::<u8>::new())
            })
            .unwrap(),
        address.get()
    );
    assert_eq!(engine.image.len(), address.get());
    assert_eq!(engine.space.paged_tail_type(), Some(Some(PageType::Raw)));
    assert_eq!(
        engine.space.pending_padding(PageType::Meta).unwrap(),
        [Extent::new(
            RelativeAddress::new(start - base),
            ByteLength::new(PAGE - 19)
        )
        .unwrap()]
    );
    assert_eq!(
        engine
            .image()
            .read_exact_at(start, (PAGE - 19) as usize)
            .unwrap(),
        vec![0; (PAGE - 19) as usize]
    );
}

#[rstest]
#[case::same_type(true)]
#[case::aligned(false)]
fn raw_fallback_without_a_gap_emits_no_zeros(#[case] same_type: bool) {
    let (_directory, mut engine) = engine(0);
    if same_type {
        engine.begin_page(PageType::Raw).unwrap();
    } else {
        engine.pad_to_page().unwrap();
    }
    let start = engine.image.len();
    disk_log::start();
    assert_eq!(
        engine
            .store()
            .append_into_raw_page(0, |at| {
                assert_eq!(at.get(), start);
                Ok(Vec::<u8>::new())
            })
            .unwrap(),
        start
    );
    assert!(disk_log::take().is_empty());
    assert_eq!(engine.image.len(), start);
    assert_eq!(engine.space.paged_tail_type(), Some(Some(PageType::Raw)));
}

#[rstest]
#[case::preparation(false)]
#[case::length(true)]
fn raw_fallback_preparation_errors_precede_padding(#[case] length: bool) {
    let (_directory, mut engine) = engine(PAGE);
    let start = engine.image.len();
    disk_log::start();
    let error = engine
        .store()
        .append_into_raw_page(0, |at| {
            assert_eq!(at.get(), start + PAGE - 19);
            if length {
                Ok(vec![7])
            } else {
                Err(FormatError::Internal("injected preparation error".into()).into())
            }
        })
        .unwrap_err();
    assert!(
        matches!(&error, Error::Format(FormatError::Internal(reason)) if reason == if length { "prepared allocation length differs from its reservation" } else { "injected preparation error" }),
        "{error:?}"
    );
    assert!(disk_log::take().is_empty());
    assert_eq!(engine.image.len(), start);
    assert_eq!(engine.space.paged_tail_type(), Some(Some(PageType::Meta)));
    assert_eq!(engine.space.pending_padding(PageType::Meta).unwrap(), []);
}

#[test]
fn raw_fallback_partial_padding_keeps_the_outgoing_page_class() {
    let (_directory, mut engine) = engine(PAGE);
    let start = engine.image.len();
    disk_log::fail_write_after(1, 7);
    let error = engine
        .store()
        .append_into_raw_page(0, |at| {
            assert_eq!(at.get(), start + PAGE - 19);
            Ok(Vec::<u8>::new())
        })
        .unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected I/O error, got {error:?}")
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert_eq!(engine.image.len(), start + 65_536);
    assert_eq!(
        engine.image().read_exact_at(start, 65_536).unwrap(),
        vec![0; 65_536]
    );
    assert_eq!(engine.space.paged_tail_type(), Some(Some(PageType::Meta)));
    assert_eq!(engine.space.pending_padding(PageType::Meta).unwrap(), []);
    assert_eq!(engine.space.pending_padding(PageType::Raw).unwrap(), []);
    assert_eq!(engine.space.reusable_sections().collect::<Vec<_>>(), []);
}

fn engine(base: u64) -> (tempfile::TempDir, WriteEngine) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fallback.h5");
    let page = FileSpacePageSize::try_from(PAGE).unwrap();
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(base).unwrap());
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(page),
    );
    builder.write(&path).unwrap();
    let mut engine = edit_test_util::open_engine(&path);
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine.space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    engine
        .space
        .record_transition(PageType::Meta, PageTransition::Unchanged);
    engine.append(&[17; 19]).unwrap();
    (directory, engine)
}

const PAGE: u64 = 262_144;

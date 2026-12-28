use std::fs;
use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{
    AttrValue, FileSpacePageSize, FileSpaceSettings, MessageType, PhysicalAddress,
    SuperblockVersion,
};
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::superblock;
use test_util::disk_log::{IoEvent, Recording, Synchronization};
use test_util::object_header::v1 as v1_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::superblock::v0 as v0_superblock;
use test_util::widths::Widths;

use crate::attribute_request::AttributeName;
use crate::edit::WriteEngine;
use crate::edit::object_header::{self, OhChunk, OhRegion};
use crate::image::WriteBuffering;
use crate::source::MetadataCacheConfig;
use crate::{
    ContiguousStorage, File, FileBuilder, FileLocking, Layout, LibVer, PersistedFreeSpacePolicy,
    SyncPolicy,
};

#[derive(Clone, Copy, Debug)]
pub(super) enum FixtureKind {
    NonPersistentAggr,
    NonPersistentFsmAggr,
    NonPersistentNone,
    NonPersistentPage,
    PersistentFsmAggr,
    PersistentPage,
}

pub(super) fn configure_file_space_settings(builder: &mut FileBuilder, kind: FixtureKind) {
    match kind {
        FixtureKind::NonPersistentAggr => {
            builder.with_file_space_settings(FileSpaceSettings::aggr());
        }
        FixtureKind::NonPersistentNone => {
            builder.with_file_space_settings(FileSpaceSettings::none());
        }
        FixtureKind::NonPersistentFsmAggr => {
            builder.with_file_space_settings(
                FileSpaceSettings::fsm_aggr()
                    .with_persistence(false)
                    .with_threshold(1),
            );
        }
        FixtureKind::NonPersistentPage => {
            builder.with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(false)
                    .with_page_size(FileSpacePageSize::try_from(512).unwrap())
                    .with_threshold(1),
            );
        }
        FixtureKind::PersistentFsmAggr => {
            builder.with_file_space_settings(
                FileSpaceSettings::fsm_aggr()
                    .with_persistence(true)
                    .with_threshold(1),
            );
        }
        FixtureKind::PersistentPage => {
            builder.with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(true)
                    .with_page_size(FileSpacePageSize::try_from(512).unwrap())
                    .with_threshold(1),
            );
        }
    }
}

pub(super) fn build_fixture(path: &Path, kind: FixtureKind, payload_len: usize) {
    let mut builder = FileBuilder::new();
    configure_file_space_settings(&mut builder, kind);
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("slot")
        .with_data::<u8>(&vec![0x11; payload_len]);
    builder
        .create_dataset("tail")
        .with_data::<u8>(&vec![0x22; payload_len]);
    builder.write(path).unwrap();
}

pub(super) fn dataset_header_address(path: &Path, name: &str) -> PhysicalAddress {
    let file = File::open(path).unwrap();
    let addr = file.dataset(name).unwrap().header_address().unwrap();
    drop(file);
    PhysicalAddress::new(addr)
}

pub(super) fn group_header_address(path: &Path, name: &str) -> PhysicalAddress {
    let file = File::open(path).unwrap();
    let addr = file.group(name).unwrap().header_address().unwrap();
    drop(file);
    PhysicalAddress::new(addr)
}

pub(super) fn read_object_chunks(engine: &WriteEngine, addr: PhysicalAddress) -> Vec<OhChunk> {
    object_header::read_oh_chunks(
        &engine.image(),
        addr,
        engine.context.address_map(),
        engine.context.widths(),
    )
    .unwrap()
}

pub(super) fn replace_compact_attribute(region: &mut OhRegion, name: &str, value: &AttrValue) {
    let replaced = write_compact_attribute(region, name, value, false);
    assert!(replaced, "attribute {name:?} not found in region");
}

pub(super) fn set_compact_attribute(region: &mut OhRegion, name: &str, value: &AttrValue) {
    let _ = write_compact_attribute(region, name, value, true);
}

fn write_compact_attribute(
    region: &mut OhRegion,
    name: &str,
    value: &AttrValue,
    allow_insert: bool,
) -> bool {
    let widths = region.widths();
    let encoded_message = AttributeName::try_from(name)
        .unwrap()
        .build_value(value)
        .unwrap();
    let body = write::AttributeBody::new(&encoded_message, widths)
        .unwrap()
        .to_bytes()
        .unwrap();
    let mut updated = if region.is_v1() {
        OhRegion::empty_v1(widths)
    } else {
        OhRegion::empty(widths, region.v2_prefix().unwrap())
    };
    let mut pos = 0;
    let mut replaced = false;
    while let Some(record) = region.next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if record.msg_type() == MessageType::ATTRIBUTE
            && AttributeMessage::parse_name(record.body())
                .unwrap()
                .into_value()
                == name
        {
            updated
                .push_raw_record(
                    MessageType::ATTRIBUTE,
                    record.flags(),
                    record.creation_index().unwrap_or(0),
                    &body,
                )
                .unwrap();
            replaced = true;
        } else {
            updated.push_bytes(&region[range]);
        }
    }
    if !replaced && allow_insert {
        updated
            .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &body)
            .unwrap();
    }
    *region = updated;
    replaced
}

pub(super) struct V0V1Fixture {
    pub(super) eof_field_offset: u64,
    pub(super) root_ste_offset: u64,
    pub(super) root_ste_bytes: Vec<u8>,
    pub(super) switch_offset: PhysicalAddress,
}

pub(super) fn build_v0_or_v1_fixture(path: &Path, version: SuperblockVersion) -> V0V1Fixture {
    let widths = Widths::new(8, 8);
    let mut sb_builder = v0_superblock::Superblock::new(widths);
    if version == SuperblockVersion::One {
        sb_builder = sb_builder.version_1();
    }
    let placeholder_sb = sb_builder.build();
    let root_addr = placeholder_sb.len() as u64;

    let symbol_table_body = [0xFFu8; 16];
    let root_header = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &symbol_table_body))
        .build();
    let switch_offset = PhysicalAddress::new(root_addr + root_header.len() as u64);
    let scratch_payload = [0x33u8; 64];
    let total_eof = switch_offset.get() + scratch_payload.len() as u64;

    let mut sb_bytes = sb_builder
        .root_group(0, root_addr)
        .eof_address(total_eof)
        .build();
    let fields = v0_superblock::Fields::read(&sb_bytes, 0);
    let root_ste_offset = fields.root_header_address_at - widths.length;
    let cache_type_offset = fields.root_header_address_at + widths.offset;
    sb_bytes[cache_type_offset..cache_type_offset + 4].copy_from_slice(&1u32.to_le_bytes());
    let scratch_pad_offset = cache_type_offset + 8;
    for (index, byte) in sb_bytes[scratch_pad_offset..scratch_pad_offset + 16]
        .iter_mut()
        .enumerate()
    {
        *byte = 0xA0 + index as u8;
    }
    let root_ste_bytes = sb_bytes[root_ste_offset..].to_vec();

    let mut image = Vec::with_capacity(total_eof as usize);
    image.extend_from_slice(&sb_bytes);
    image.extend_from_slice(&root_header);
    image.extend_from_slice(&scratch_payload);
    assert_eq!(image.len() as u64, total_eof);
    fs::write(path, &image).unwrap();

    V0V1Fixture {
        eof_field_offset: fields.eof_address_at as u64,
        root_ste_offset: root_ste_offset as u64,
        root_ste_bytes,
        switch_offset,
    }
}

pub(super) fn dataset_data_range(path: &Path, name: &str) -> FileRange {
    let file = File::open(path).unwrap();
    let layout = file.dataset(name).unwrap().layout().unwrap();
    drop(file);
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = layout
    else {
        panic!("expected allocated contiguous dataset {name:?}, got {layout:?}");
    };
    FileRange::new(address, size).unwrap()
}

pub(in crate::edit::commit::tests) fn open_engine(
    path: &Path,
    policy: SyncPolicy,
    buffering: Option<WriteBuffering>,
    cache: MetadataCacheConfig,
) -> WriteEngine {
    let mut engine = WriteEngine::open_rw(
        path,
        cache,
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    engine.set_sync_policy(policy);
    if let Some(mode) = buffering {
        engine.set_write_buffering(mode).unwrap();
    }
    engine
}

pub(in crate::edit::commit::tests) fn superblock_range(engine: &WriteEngine) -> FileRange {
    let start = engine.context.signature();
    let len = write::Superblock::new(engine.context.superblock())
        .unwrap()
        .encoded_size() as u64;
    FileRange::new(start, len).unwrap()
}

pub(in crate::edit::commit::tests) fn write_event_indices_overlapping(
    recording: &Recording,
    range: FileRange,
) -> Vec<usize> {
    recording
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| {
            let IoEvent::Write {
                offset, requested, ..
            } = *event
            else {
                return None;
            };
            let event_range =
                FileRange::new(PhysicalAddress::new(offset), requested as u64).ok()?;
            event_range.overlaps(range).then_some(index)
        })
        .collect()
}

pub(super) fn sync_event_indices(recording: &Recording, kind: Synchronization) -> Vec<usize> {
    recording
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| {
            matches!(event, IoEvent::Synchronize { kind: actual, .. } if *actual == kind)
                .then_some(index)
        })
        .collect()
}

pub(super) fn resize_event_indices(recording: &Recording) -> Vec<usize> {
    recording
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| matches!(event, IoEvent::Resize { .. }).then_some(index))
        .collect()
}

pub(super) fn read_disk_superblock(path: &Path) -> hdf5_pure_core::Superblock {
    let bytes = fs::read(path).unwrap();
    superblock::read(bytes.as_slice()).unwrap().superblock
}

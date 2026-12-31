//! Portable storage-backed editing tests over `InMemoryBackend`.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::SuperblockStatusFlagsExt as _;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockStatusFlags;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::{DecodePrefix as _, read};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util_hdf5::file_space;

use crate::data_read;
use crate::edit::{AppendBuilder, AppendTarget, PersistedFreeSpacePolicy, SyncPolicy, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpaceInfo;
use crate::image::InMemoryBackend;
use crate::object_path::{ObjectPath, ObjectPathBuf};
use crate::source::{self, MetadataCacheConfig, PhysicalBytes};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

#[test]
fn in_memory_storage_creates_overwrites_deletes_groups_datasets_and_attributes() {
    let mut builder = FileBuilder::new();
    builder.set_attr("version", AttrValue::I64(1));
    builder
        .create_dataset("existing")
        .with_data::<i32>(&[1, 2, 3]);
    builder.create_dataset("obsolete").with_data::<i32>(&[99]);
    let initial = builder.finish().unwrap();

    let mut engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();

    let root = ObjectPathBuf::root();
    let nested = ObjectPathBuf::parse("nested").unwrap();
    let added_path = ObjectPathBuf::parse("nested/added").unwrap();
    let existing = ObjectPathBuf::parse("existing").unwrap();
    let obsolete = ObjectPathBuf::parse("obsolete").unwrap();

    engine.create_group(&nested).unwrap();
    let mut added = DatasetBuilder::new("added");
    added
        .with_data::<f64>(&[1.5, 2.5, 3.5])
        .set_attr("unit", AttrValue::String("m".into()));
    engine.stage_created_dataset(&added_path, added).unwrap();

    let mut replacement = DatasetBuilder::new("");
    replacement.with_data::<i32>(&[10, 20, 30]);
    engine.stage_dataset_write(&existing, replacement).unwrap();

    engine.delete(&obsolete).unwrap();
    engine
        .set_group_attr(&root, "version", AttrValue::I64(2))
        .unwrap();
    engine
        .set_group_attr(&nested, "label", AttrValue::String("sub".into()))
        .unwrap();
    engine.commit().unwrap();

    engine
        .set_dataset_attr(&existing, "updated", AttrValue::I64(7))
        .unwrap();
    engine.commit().unwrap();
    let mid_bytes = engine.image.disk_bytes().unwrap();
    let mid_attrs = object_attrs(&mid_bytes, "/existing");
    assert_eq!(
        mid_attrs.keys().cloned().collect::<Vec<_>>(),
        vec!["updated"]
    );
    assert_eq!(
        data_read::read_as_i64(
            &mid_attrs["updated"].raw_data,
            &mid_attrs["updated"].datatype
        )
        .unwrap(),
        vec![7]
    );

    engine.remove_group_attr(&root, "version").unwrap();
    engine.remove_dataset_attr(&existing, "updated").unwrap();
    let final_bytes = close_engine(&mut engine);

    assert_eq!(
        group_child_names(&final_bytes, "/"),
        vec!["existing", "nested"]
    );
    assert_eq!(group_child_names(&final_bytes, "/nested"), vec!["added"]);
    assert_eq!(
        read_i32_dataset(&final_bytes, "/existing"),
        vec![10, 20, 30]
    );
    assert_eq!(
        read_f64_dataset(&final_bytes, "/nested/added"),
        vec![1.5, 2.5, 3.5]
    );
    assert!(object_attrs(&final_bytes, "/").is_empty());
    assert!(object_attrs(&final_bytes, "/existing").is_empty());
    let nested_attrs = object_attrs(&final_bytes, "/nested");
    assert_eq!(
        nested_attrs.keys().cloned().collect::<Vec<_>>(),
        vec!["label"]
    );
    assert_eq!(
        data_read::read_as_strings(
            &nested_attrs["label"].raw_data,
            &nested_attrs["label"].datatype
        )
        .unwrap(),
        vec!["sub"]
    );
    let added_attrs = object_attrs(&final_bytes, "/nested/added");
    assert_eq!(
        added_attrs.keys().cloned().collect::<Vec<_>>(),
        vec!["unit"]
    );
    assert_eq!(
        data_read::read_as_strings(&added_attrs["unit"].raw_data, &added_attrs["unit"].datatype)
            .unwrap(),
        vec!["m"]
    );
}

#[test]
fn in_memory_storage_appends_immediately_and_staged() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("stream")
        .with_data::<i32>(&[1, 2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    builder
        .create_dataset("stream_b")
        .with_data::<i32>(&[100])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    builder
        .create_dataset("staged")
        .with_data::<i32>(&[10, 20])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_chunks(&[4]);
    let initial = builder.finish().unwrap();

    let mut engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();

    let stream = ObjectPathBuf::parse("stream").unwrap();
    let stream_b = ObjectPathBuf::parse("stream_b").unwrap();
    let staged = ObjectPathBuf::parse("staged").unwrap();

    let mut immediate = AppendBuilder::new();
    immediate.append::<i32>(&[3, 4, 5, 6]);
    engine
        .append_inplace_gathered(AppendTarget::Path(&stream), &immediate)
        .unwrap();

    let mut second_immediate = AppendBuilder::new();
    second_immediate.append::<i32>(&[200, 300]);
    engine
        .append_inplace_gathered(AppendTarget::Path(&stream_b), &second_immediate)
        .unwrap();

    let mut deferred = AppendBuilder::new();
    deferred.append::<i32>(&[30, 40, 50]);
    engine.stage_dataset_append(&staged, deferred).unwrap();

    let final_bytes = close_engine(&mut engine);

    assert_eq!(
        read_i32_dataset(&final_bytes, "/stream"),
        vec![1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        read_i32_dataset(&final_bytes, "/stream_b"),
        vec![100, 200, 300]
    );
    assert_eq!(
        read_i32_dataset(&final_bytes, "/staged"),
        vec![10, 20, 30, 40, 50]
    );
}

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr)]
#[case::page(FileSpaceStrategy::Page)]
fn in_memory_storage_recovers_persisted_free_space_across_reopen(
    #[case] strategy: FileSpaceStrategy,
) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true)
    }));
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder
        .create_dataset("reclaim")
        .with_data::<u8>(&vec![7_u8; 4096]);
    builder
        .create_dataset("anchor")
        .with_data::<i32>(&[5, 6, 7, 8]);
    let initial = builder.finish().unwrap();

    let mut first = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    first
        .delete(&ObjectPathBuf::parse("reclaim").unwrap())
        .unwrap();
    let after_delete = close_engine(&mut first);

    let mut reopened = WriteEngine::open_storage(
        InMemoryBackend::from_vec(after_delete),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let stats = reopened.reusable_space_stats().unwrap();
    assert!(
        stats.reusable_free_bytes() > 0,
        "expected persisted free space after reopen for {strategy:?}, got {stats:?}"
    );

    let mut reused = DatasetBuilder::new("reused");
    reused.with_data::<u8>(&vec![9_u8; 1024]);
    reopened
        .stage_created_dataset(&ObjectPathBuf::parse("reused").unwrap(), reused)
        .unwrap();
    let final_bytes = close_engine(&mut reopened);

    assert_eq!(
        group_child_names(&final_bytes, "/"),
        vec!["anchor", "keep", "reused"]
    );
    assert_eq!(read_i32_dataset(&final_bytes, "/keep"), vec![1, 2, 3, 4]);
    assert_eq!(read_i32_dataset(&final_bytes, "/anchor"), vec![5, 6, 7, 8]);
    assert_eq!(read_u8_dataset(&final_bytes, "/reused"), vec![9_u8; 1024]);
}

#[test]
fn in_memory_storage_page_buffer_sets_and_clears_status_flags_and_flushes_on_close() {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    builder.create_dataset("seed").with_data::<i32>(&[1, 2, 3]);
    let initial = builder.finish().unwrap();

    let mut engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    engine.set_sync_policy(SyncPolicy::OnClose);
    let budget = usize::try_from(FileSpacePageSize::DEFAULT.get()).unwrap() * 4;
    engine.set_page_buffer_size(budget).unwrap();

    let marked_bytes = engine.image.disk_bytes().unwrap();
    let marked_sb = superblock::read(marked_bytes.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(
        marked_sb.consistency_flags(),
        SuperblockStatusFlags::write_marked()
    );

    let Err(err) = WriteEngine::open_storage(
        InMemoryBackend::from_vec(marked_bytes),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    ) else {
        panic!("expected write-marked in-memory image to be rejected");
    };
    let Error::FileMarkedInUse(message) = err else {
        panic!("expected FileMarkedInUse, got {err:?}");
    };
    assert!(
        message.contains("a byte source"),
        "expected byte-source target in message, got {message:?}"
    );

    let mut buffered = DatasetBuilder::new("buffered");
    buffered.with_data::<i32>(&[42, 43, 44]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("buffered").unwrap(), buffered)
        .unwrap();
    let final_bytes = close_engine(&mut engine);

    let final_sb = superblock::read(final_bytes.as_slice()).unwrap().superblock;
    assert!(final_sb.consistency_flags().is_empty());
    assert_eq!(
        read_i32_dataset(&final_bytes, "/buffered"),
        vec![42, 43, 44]
    );
    let reopened = WriteEngine::open_storage(
        InMemoryBackend::from_vec(final_bytes),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    assert!(reopened.superblock().consistency_flags().is_empty());
}

#[test]
fn in_memory_storage_rejects_corrupt_persisted_managers_under_strict_and_ignores_under_tolerant() {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.create_dataset("keep").with_data::<i32>(&[1]);
    builder
        .create_dataset("reclaim")
        .with_data::<u8>(&vec![3_u8; 4096]);
    builder.create_dataset("anchor").with_data::<i32>(&[2]);
    let initial = builder.finish().unwrap();

    let mut first = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    first
        .delete(&ObjectPathBuf::parse("reclaim").unwrap())
        .unwrap();
    let mut bytes = close_engine(&mut first);

    let superblock = superblock::read(bytes.as_slice()).unwrap().superblock;
    let widths = widths_of(&superblock);
    let ext_addr = superblock.superblock_extension_address().unwrap().get();
    let ext_header = object_header::parse_with_base(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(ext_addr).unwrap(),
        widths,
        superblock.base_address(),
    )
    .unwrap();
    let info_msg = ext_header
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::FILE_SPACE_INFO)
        .unwrap();
    let info = FileSpaceInfo::decode_prefix(&info_msg.data, widths)
        .unwrap()
        .into_value();
    let (expected_slot, manager_addr) = info
        .manager_addrs()
        .iter()
        .enumerate()
        .find_map(|(slot, addr)| match addr {
            DecodedRelativeAddress::Defined(defined) => Some((slot, defined.get())),
            DecodedRelativeAddress::Undefined => None,
        })
        .unwrap();
    let offset = usize::try_from(manager_addr).unwrap();
    bytes[offset] ^= 0xFF;

    let Err(err) = WriteEngine::open_storage(
        InMemoryBackend::from_vec(bytes.clone()),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    ) else {
        panic!("expected corrupt persisted manager to fail under Strict");
    };
    let Error::PersistedFreeSpace {
        manager_slot,
        header_address,
        source,
        ..
    } = err
    else {
        panic!("expected PersistedFreeSpace, got {err:?}");
    };
    assert_eq!(manager_slot, expected_slot);
    assert_eq!(header_address.get(), manager_addr);
    assert!(
        matches!(
            &*source,
            Error::Format(FormatError::InvalidFreeSpaceManager(_))
        ),
        "expected InvalidFreeSpaceManager source, got {source:?}"
    );

    let tolerant = WriteEngine::open_storage(
        InMemoryBackend::from_vec(bytes),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    assert_eq!(
        tolerant
            .reusable_space_stats()
            .unwrap()
            .reusable_free_bytes(),
        0
    );
}

fn close_engine(engine: &mut WriteEngine) -> Vec<u8> {
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    engine.force_sync().unwrap();
    engine.release_status_flags().unwrap();
    engine.image.disk_bytes().unwrap()
}

fn group_child_names(bytes: &[u8], path: &str) -> Vec<String> {
    let (superblock, header) = parse_object_header(bytes, path);
    let widths = widths_of(&superblock);
    let addresses = AddressMap::from_effective_base(superblock.base_address());
    let mut names: Vec<String> = group_v2::resolve_group_entries_from_bytes(
        PhysicalBytes::new(bytes, addresses),
        AccessMode::ReadOnly,
        &header,
        widths,
        None,
        group_v2::GroupEntryProjection::Text,
    )
    .unwrap()
    .into_iter()
    .map(|entry| entry.name)
    .collect();
    names.sort();
    names
}

fn object_attrs(bytes: &[u8], path: &str) -> BTreeMap<String, AttributeMessage> {
    let (superblock, header) = parse_object_header(bytes, path);
    let widths = widths_of(&superblock);
    attribute::extract_attributes_full_from_bytes(
        source::zero_base_bytes(bytes),
        AccessMode::ReadOnly,
        &header,
        widths,
        None,
    )
    .unwrap()
    .into_iter()
    .map(|attr| (attr.name.clone(), attr))
    .collect()
}

fn read_i32_dataset(bytes: &[u8], path: &str) -> Vec<i32> {
    let (_, datatype, raw) = read_dataset_raw(bytes, path);
    data_read::read_as_i32(&raw, &datatype).unwrap()
}

fn read_f64_dataset(bytes: &[u8], path: &str) -> Vec<f64> {
    let (_, datatype, raw) = read_dataset_raw(bytes, path);
    data_read::read_as_f64(&raw, &datatype).unwrap()
}

fn read_u8_dataset(bytes: &[u8], path: &str) -> Vec<u8> {
    let (_, datatype, raw) = read_dataset_raw(bytes, path);
    data_read::read_as_u8(&raw, &datatype).unwrap()
}

fn read_dataset_raw(bytes: &[u8], path: &str) -> (Dataspace, Datatype, Vec<u8>) {
    let (superblock, header) = parse_object_header(bytes, path);
    let widths = widths_of(&superblock);
    let dataspace = header
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATASPACE)
        .map(|m| Dataspace::parse(&m.data, widths.lengths).unwrap())
        .unwrap();
    let datatype = header
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATATYPE)
        .map(|m| {
            read::Datatype::from_record(&m.data)
                .unwrap()
                .into_datatype()
        })
        .unwrap();
    let layout = header
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATA_LAYOUT)
        .map(|m| {
            DataLayout::decode_prefix(&m.data, widths)
                .unwrap()
                .into_value()
                .into_layout()
        })
        .unwrap();
    let raw = data_read::read_raw_data(bytes, &layout, &dataspace, &datatype).unwrap();
    (dataspace, datatype, raw)
}

fn parse_object_header(bytes: &[u8], path: &str) -> (Superblock, ObjectHeader) {
    let located = superblock::read(bytes).unwrap();
    let superblock = located.superblock;
    let widths = widths_of(&superblock);
    let addresses = AddressMap::from_effective_base(superblock.base_address());
    let address = if path == "/" {
        superblock.root_group_address().get()
    } else {
        group_v2::resolve_path_any_from_bytes(
            PhysicalBytes::new(bytes, addresses),
            AccessMode::ReadOnly,
            &superblock,
            widths,
            &ObjectPath::parse(path).unwrap(),
        )
        .unwrap()
    };
    let header = object_header::parse_with_base(
        bytes,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
        addresses.effective_base(),
    )
    .unwrap();
    (superblock, header)
}

fn widths_of(superblock: &Superblock) -> FormatWidths {
    FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    }
}

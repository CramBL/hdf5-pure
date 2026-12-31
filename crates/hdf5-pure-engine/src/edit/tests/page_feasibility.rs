//! Tests non-persistent PAGE allocation and root publication through the write engine.

use alloc::collections::BTreeSet;
use std::fs;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageType;
use hdf5_pure_space::__private::ReturnedExtents;
use rstest::rstest;
use test_util::disk_log::{self, DiskOp};
use test_util_hdf5::userblock;

use crate::PersistedFreeSpacePolicy;
use crate::dataset_request::PreparedFill;
use crate::edit;
use crate::edit::WriteEngine;
use crate::error::{Error, FormatError};
use crate::file_space_info::FileSpacePageSize;
use crate::file_writer;
use crate::object_path::{ObjectPathBuf, PathComponentBuf};
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::source::OriginalSource as _;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;
use crate::{ContiguousStorage, FileLocking, Layout, SyncPolicy};

#[rstest]
#[case::plain(4096, 0, 0, SyncPolicy::Always)]
#[case::userblock(4096, 4096, 0, SyncPolicy::Always)]
#[case::larger_pages(8192, 8192, 0, SyncPolicy::OnClose)]
#[case::physical_slack(4096, 4096, 37, SyncPolicy::Always)]
fn fresh_page_placement_and_root_publication_preserve_old_allocations(
    #[case] page_size: u64,
    #[case] userblock: u64,
    #[case] slack: usize,
    #[case] sync: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fresh_pages.h5");
    let mut builder = FileBuilder::new();
    builder
        .with_file_space_settings(
            FileSpaceSettings::page()
                .with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
        )
        .with_userblock(UserblockSize::try_from(userblock).unwrap());
    if userblock > 0 {
        builder.with_userblock_content(b"preserve this userblock");
    }
    builder.create_dataset("keep").with_data::<u8>(&[7; 64]);
    builder.write(&path).unwrap();
    let mut original = fs::read(&path).unwrap();
    let stored = superblock::read(original.as_slice()).unwrap();
    let old_stored_eoa = stored
        .superblock
        .eof_address()
        .get()
        .checked_sub(userblock)
        .unwrap();
    assert_eq!(old_stored_eoa % page_size, 0);
    original.extend(vec![0xA5; slack]);
    fs::write(&path, &original).unwrap();
    let file = File::from_bytes(original.clone()).unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(old_raw),
        size: old_raw_len,
    } = file.dataset("keep").unwrap().layout().unwrap()
    else {
        panic!("expected allocated contiguous storage");
    };
    drop(file);

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.sync_policy = sync;
    assert_eq!(engine.context.signature().get(), userblock);
    assert_eq!(
        engine.context.address_map().effective_base().get(),
        userblock
    );
    assert_eq!(
        engine.context.superblock().eof_address().get(),
        userblock + old_stored_eoa
    );
    assert_eq!(engine.image.len(), original.len() as u64);
    assert!(engine.persist.is_none());
    assert!(engine.aggregation.is_none());
    assert!(engine.space.reusable_sections().next().is_none());
    let (_, info) = WriteEngine::extension_fsinfo(&engine.image(), &engine.context)
        .unwrap()
        .unwrap();
    assert_eq!(info.strategy(), FileSpaceStrategy::Page);
    assert_eq!(info.page_size().unwrap().get(), page_size);
    assert!(!info.persist());
    assert!(info.manager_addrs().is_empty());

    let boundary = engine
        .end_of_allocation()
        .unwrap()
        .get()
        .checked_next_multiple_of(page_size)
        .unwrap();
    assert!(boundary >= old_stored_eoa);
    let old_root = engine
        .context
        .address_map()
        .to_physical(engine.context.superblock().root_group_address())
        .unwrap()
        .get();
    let root_spans = engine
        .oh_chunk_spans(PhysicalAddress::new(old_root))
        .unwrap();
    disk_log::start();
    let (raw, header, root) = engine.place_dataset_and_root();
    assert!(raw >= boundary);
    assert_eq!(raw % page_size, 0);
    assert_ne!(raw / page_size, header / page_size);
    assert_eq!(header / page_size, root / page_size);
    engine.pad_to_page().unwrap();
    assert_eq!(engine.end_of_allocation().unwrap().get() % page_size, 0);
    let physical_root = engine
        .context
        .address_map()
        .to_physical(RelativeAddress::new(root))
        .unwrap();
    let mut freed_entries: Vec<(Extent, FreeClass)> = root_spans
        .into_iter()
        .map(|range| {
            let start = engine
                .context
                .address_map()
                .to_stored(range.start())
                .unwrap();
            (
                Extent::new(start, ByteLength::new(range.length())).unwrap(),
                FreeClass::Page(PageType::Meta),
            )
        })
        .chain([(
            Extent::new(
                engine.context.address_map().to_stored(old_raw).unwrap(),
                ByteLength::new(old_raw_len),
            )
            .unwrap(),
            FreeClass::Page(PageType::Raw),
        )])
        .collect();
    freed_entries.sort_unstable_by_key(|(extent, _)| extent.start());
    let freed = ReturnedExtents::from_sorted(freed_entries).unwrap();
    assert_eq!(engine.release_freed(freed).unwrap(), None);
    assert!(engine.space.reusable_sections().next().is_none());
    let new_eof = PhysicalAddress::new(engine.image.len());
    engine.barrier().unwrap();
    engine.publish_eof_only(new_eof).unwrap();
    engine.publish_root_address_only(physical_root).unwrap();
    engine.finalize_persist().unwrap();
    let operations = disk_log::take();
    let superblock_len =
        hdf5_pure_format::__private::write::Superblock::new(engine.context.superblock())
            .unwrap()
            .encoded_size();
    assert_publication_prefixes(&original, &operations, userblock, superblock_len);
    drop(engine);

    let after = fs::read(&path).unwrap();
    let publication = usize::try_from(userblock).unwrap();
    assert_eq!(&after[..publication], &original[..publication]);
    assert_eq!(
        &after[publication + superblock_len..original.len()],
        &original[publication + superblock_len..]
    );
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("keep").unwrap().read::<u8>().unwrap(), [7; 64]);
    assert_eq!(
        file.dataset("added").unwrap().read::<u8>().unwrap(),
        [9; 64]
    );
    assert_eq!(file.file_space_info().unwrap().unwrap(), info);
    assert_eq!(file.persisted_free_sections().unwrap(), None);
    drop(file);
    let mut reopened = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert!(reopened.space.reusable_sections().next().is_none());
    assert!(reopened.persist.is_none());
    let placement = reopened.reserve(64, AllocationClass::Raw).unwrap();
    assert!(placement.address() >= after.len() as u64);
    assert_eq!((placement.address() - userblock) % page_size, 0);
    assert!(reopened.space.reusable_sections().next().is_none());
}

impl WriteEngine {
    /// Writes a dataset and replacement root.
    ///
    /// Returns the stored addresses of the raw data, dataset header, and root header, in that order.
    fn place_dataset_and_root(&mut self) -> (u64, u64, u64) {
        let mut builder = DatasetBuilder::new("added");
        builder.with_data::<u8>(&[9; 64]);
        let dataset = edit::dataset::flatten_dataset(
            file_writer::WIDTHS,
            builder,
            PathComponentBuf::new("added").unwrap(),
        )
        .unwrap();
        let raw = self
            .alloc_or_append_typed(dataset.storage.raw(), AllocationClass::Raw)
            .unwrap();
        let header = file_writer::build_dataset_oh(
            &dataset.dt,
            &DatatypeLocation::Inline,
            &dataset.ds,
            file_writer::contiguous_data_layout(
                self.libver(),
                self.context
                    .address_map()
                    .to_stored(PhysicalAddress::new(raw))
                    .unwrap(),
                dataset.storage.raw().len() as u64,
                file_writer::WIDTHS,
            )
            .unwrap(),
            &dataset.attrs,
            None,
            dataset.fill_time,
            dataset.fill.as_ref().map(PreparedFill::as_bytes),
            file_writer::HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        )
        .unwrap();
        let header = self
            .alloc_or_append_typed(&header, AllocationClass::Metadata)
            .unwrap();
        let old_root = self
            .context
            .address_map()
            .to_physical(self.context.superblock().root_group_address())
            .unwrap()
            .get();
        let mut region = Self::gather_oh_messages(
            &self.image(),
            PhysicalAddress::new(old_root),
            self.context.address_map(),
            self.context.widths(),
        )
        .unwrap();
        region
            .push_link(
                "added",
                self.context
                    .address_map()
                    .to_stored(PhysicalAddress::new(header))
                    .unwrap(),
                None,
            )
            .unwrap();
        let root = self
            .alloc_or_append_typed(
                &edit::object_header::build_v2_object_header(&region).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        (
            self.context
                .address_map()
                .to_stored(PhysicalAddress::new(raw))
                .unwrap()
                .get(),
            self.context
                .address_map()
                .to_stored(PhysicalAddress::new(header))
                .unwrap()
                .get(),
            self.context
                .address_map()
                .to_stored(PhysicalAddress::new(root))
                .unwrap()
                .get(),
        )
    }
}

fn assert_publication_prefixes(
    original: &[u8],
    operations: &[DiskOp],
    base: u64,
    superblock_len: usize,
) {
    let mut replay = original.to_vec();
    let mut publications = 0;
    assert!(!operations.is_empty());
    for operation in operations {
        match operation {
            DiskOp::Write { offset, bytes } => {
                if *offset < original.len() as u64 {
                    assert_eq!(*offset, base);
                    assert_eq!(bytes.len(), superblock_len);
                    publications += 1;
                } else {
                    assert_eq!(publications, 0, "content follows publication");
                }
            }
            DiskOp::SetLen(len) => {
                assert!(*len >= original.len() as u64);
            }
        }
        operation.apply(&mut replay);
        let file = File::from_bytes(replay.clone()).unwrap();
        assert_eq!(file.dataset("keep").unwrap().read::<u8>().unwrap(), [7; 64]);
        let root_switched = publications >= 2;
        assert_eq!(
            file.root().datasets().unwrap(),
            if root_switched {
                vec!["keep", "added"]
            } else {
                vec!["keep"]
            }
        );
        if root_switched {
            assert_eq!(
                file.dataset("added").unwrap().read::<u8>().unwrap(),
                [9; 64]
            );
        }
    }
    assert_eq!(publications, 2);
}

#[rstest]
#[case::plain(4_096, 0, SyncPolicy::Always)]
#[case::userblock(4_096, 4_096, SyncPolicy::Always)]
#[case::subpage_userblock(4_096, 512, SyncPolicy::Always)]
#[case::larger_pages(8_192, 0, SyncPolicy::OnClose)]
fn staged_commits_allocate_only_fresh_pages_and_preserve_userblock(
    #[case] page_size: u64,
    #[case] userblock: u64,
    #[case] sync: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page().with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
    );
    builder.create_dataset("keep").with_data::<u8>(&[7; 64]);
    builder.create_dataset("replace").with_data::<u8>(&[3; 64]);
    builder
        .create_dataset("chunks")
        .with_data::<u8>(&[4; 64])
        .with_chunks(&[16]);
    builder.create_dataset("remove").with_data::<u8>(&[5; 64]);
    let mut group = builder.create_group("group");
    group.set_attr("attribute", AttrValue::I32(9));
    builder.add_group(group.finish());
    builder.write(&path).unwrap();
    if userblock != 0 {
        userblock::prepend(&path, &vec![0xA5; usize::try_from(userblock).unwrap()]);
    }
    let original = fs::read(&path).unwrap();
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::default(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    engine.set_sync_policy(sync);
    let mut replacement = DatasetBuilder::new("replace");
    replacement.with_data::<u8>(&[8; 64]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("replace").unwrap(), replacement)
        .unwrap();
    let mut chunks = DatasetBuilder::new("chunks");
    chunks.with_data::<u8>(&[9; 64]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("chunks").unwrap(), chunks)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("remove").unwrap())
        .unwrap();
    stage_byte_dataset(&mut engine, "added", 6);
    engine
        .copy(
            &ObjectPathBuf::parse("keep").unwrap(),
            &ObjectPathBuf::parse("copied").unwrap(),
        )
        .unwrap();
    disk_log::start();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    let operations = disk_log::take();
    let superblock_len =
        hdf5_pure_format::__private::write::Superblock::new(engine.context.superblock())
            .unwrap()
            .encoded_size();
    let owned = engine.storage_snapshot();
    let boundary = original.len() as u64 - userblock;
    let raw_pages = owned
        .live_raw_space
        .iter()
        .filter(|&&(at, _)| at >= original.len() as u64)
        .flat_map(|&(at, len)| {
            (at - userblock) / page_size..=(at + len - 1 - userblock) / page_size
        })
        .collect::<BTreeSet<_>>();
    let chunks_addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
        engine.opened_source().physical_view(),
        AccessMode::ReadWrite,
        engine.context.superblock(),
        &ObjectPathBuf::parse("chunks").unwrap().as_path(),
    )
    .unwrap();
    let index_spans = engine
        .chunked_index_spans(ObjectId::new(PhysicalAddress::new(chunks_addr)))
        .unwrap();
    assert_eq!(index_spans.len(), 2);
    let metadata_pages = owned
        .live_metadata_space
        .iter()
        .filter(|&&(at, _)| at >= original.len() as u64)
        .flat_map(|&(at, len)| {
            (at - userblock) / page_size..=(at + len - 1 - userblock) / page_size
        })
        .collect::<BTreeSet<_>>();
    assert!(raw_pages.is_disjoint(&metadata_pages));
    for &allocation in &index_spans {
        assert!(allocation.length() > 0);
        assert!(allocation.start().get() >= original.len() as u64);
        assert!(owned.live_metadata_space.iter().any(|&(at, len)| {
            FileRange::new(PhysicalAddress::new(at), len)
                .unwrap()
                .contains(allocation)
        }));
        let first = (allocation.start().get() - userblock) / page_size;
        let last = (allocation.end().get() - 1 - userblock) / page_size;
        assert!((first..=last).all(|page| metadata_pages.contains(&page)));
        if allocation.length() < page_size {
            assert_eq!(first, last);
        } else {
            assert_eq!((allocation.start().get() - userblock) % page_size, 0);
        }
    }
    assert!(
        raw_pages
            .iter()
            .chain(&metadata_pages)
            .all(|&page| page * page_size >= boundary)
    );
    let mut replay = original.clone();
    let mut saw_superblock = false;
    for operation in &operations {
        if let DiskOp::Write { offset, bytes } = operation {
            if *offset == userblock {
                assert_eq!(bytes.len(), superblock_len);
                saw_superblock = true;
            } else if *offset < original.len() as u64 {
                assert!(
                    saw_superblock,
                    "in-place switch write at {offset} preceded superblock EOF publication"
                );
            }
        }
        operation.apply(&mut replay);
        let file = File::from_bytes(replay.clone()).unwrap();
        assert_eq!(file.dataset("keep").unwrap().read::<u8>().unwrap(), [7; 64]);
    }
    assert!(saw_superblock);
    drop(engine);
    let after = fs::read(&path).unwrap();
    assert_eq!(
        &after[..userblock as usize],
        &original[..userblock as usize]
    );
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("replace").unwrap().read::<u8>().unwrap(),
        [8; 64]
    );
    assert_eq!(
        file.dataset("chunks").unwrap().read::<u8>().unwrap(),
        [9; 64]
    );
    file.close().unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    file.root()
        .create_dataset("second", |dataset| {
            dataset.with_data::<u8>(&[11; 64]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(file);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("second").unwrap().read::<u8>().unwrap(),
        [11; 64]
    );
    assert!(!file.file_space_info().unwrap().unwrap().persist());
    assert_eq!(file.persisted_free_sections().unwrap(), None);
    assert_eq!(
        (file.superblock().eof_address().get() - userblock) % page_size,
        0
    );
    assert_eq!(
        file.root().datasets().unwrap(),
        ["keep", "replace", "chunks", "copied", "added", "second"]
    );
    assert_eq!(file.root().groups().unwrap(), ["group"]);
    assert_eq!(
        file.group("group")
            .unwrap()
            .attrs()
            .unwrap()
            .get("attribute"),
        Some(&AttrValue::I32(9))
    );
}

fn stage_byte_dataset(engine: &mut WriteEngine, path: &str, value: u8) {
    let mut dataset = DatasetBuilder::new(path);
    dataset.with_data::<u8>(&[value; 64]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse(path).unwrap(), dataset)
        .unwrap();
}

#[rstest]
#[case::before_superblock(1)]
#[case::beyond_physical_extent(16_384)]
fn invalid_page_eoa_is_rejected_before_mutation(#[case] eoa: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid_eoa.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page());
    builder.create_dataset("keep").with_data::<u8>(&[7; 64]);
    builder.write(&path).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    let mut sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    sb.set_eof_address(EofAddress::new(eoa));
    let encoded = hdf5_pure_format::__private::write::Superblock::new(&sb)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[..encoded.len()].copy_from_slice(&encoded);
    fs::write(&path, &bytes).unwrap();
    let error = crate::reader::test_util::open_rw(&path).unwrap_err();
    if eoa == 1 {
        assert!(
            matches!(
                error,
                Error::InvalidSpaceOwnershipExtent {
                    address: 0,
                    length: 48,
                    previous_end: 0,
                    logical_size: 1
                }
            ),
            "{error:?}"
        );
    } else {
        assert!(
            matches!(
                error,
                Error::Format(FormatError::TruncatedFile {
                    expected_eof: 16_384,
                    actual_len: 8_192
                })
            ),
            "{error:?}"
        );
    }
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[rstest]
#[case::stored_alignment(0, u64::MAX, u64::MAX, u64::MAX, 4_096)]
#[case::physical_resolution(4_096, u64::MAX - 4_096, u64::MAX, u64::MAX - 4_095, 4_096)]
fn overflowing_page_boundary_is_rejected(
    #[case] base: u64,
    #[case] eoa: u64,
    #[case] physical_len: u64,
    #[case] expected_offset: u64,
    #[case] expected_length: u64,
) {
    let error = WriteEngine::fresh_page_boundary(
        AddressMap::from_effective_base(BaseAddress::new(base)),
        RelativeAddress::new(eoa),
        physical_len,
        FileSpacePageSize::DEFAULT,
    )
    .unwrap_err();
    let FormatError::OffsetOverflow { offset, length } = error else {
        panic!("expected OffsetOverflow, got {error:?}");
    };
    assert_eq!((offset, length), (expected_offset, expected_length));
}

#[test]
fn nonpersistent_page_swmr_is_rejected_before_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page());
    builder.write(&path).unwrap();
    let original = fs::read(&path).unwrap();
    let error = File::open_swmr_writer(&path).unwrap_err();
    assert!(
        matches!(
            error,
            Error::SwmrAppendUnsupported(
                "SWMR writing of paged files without persisted free space is unsupported\n\
             HINT: open it with open_rw and commit staged edits instead"
            )
        ),
        "{error:?}"
    );
    assert_eq!(fs::read(&path).unwrap(), original);
}

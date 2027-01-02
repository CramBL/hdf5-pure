//! Storage reclamation, page classification, free lists, and immediate allocation.

use std::path::Path;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::AccessMode;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::ChunkIndexLayout;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::HugeObjectRecord;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::HugeObjectRecordContext;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::{self as format, Encode as _};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapAllocation;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorage;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorageError;
use hdf5_pure_space::__private::AGGREGATE_BLOCK_SIZE;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::Extent as FreeExtent;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::ManagerKind;
use hdf5_pure_space::__private::ManagerSections;
use hdf5_pure_space::__private::PageType;
use hdf5_pure_space::__private::PagedSections;
use hdf5_pure_space::__private::ReturnedExtents;
use hdf5_pure_space::__private::SessionSpace;
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use test_util::btree::v2 as btree_v2;
use test_util::fractal_heap;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::persisted::ManagerSlot;

use super::common;
use crate::PersistedFreeSpacePolicy;
use crate::chunk_index_inplace::Store as _;
use crate::edit;
use crate::edit::AppendBuilder;
use crate::edit::AppendTarget;
use crate::edit::DEFAULT_GATHER_PAGE;
use crate::edit::OhRegion;
use crate::edit::Placement;
use crate::edit::TailPlacement;
use crate::edit::WriteEngine;
use crate::edit::aggregation::AggregateSpace;
use crate::edit::commit::PublicationPurpose;
use crate::edit::reclaim;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_lock::FileLocking;
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::FileSpaceStrategy;
use crate::file_writer::LENGTH_SIZE;
use crate::file_writer::OFFSET_SIZE;
use crate::free_space_manager;
use crate::object_path::ObjectPath;
use crate::object_path::ObjectPathBuf;
use crate::source::{self, BytesSource, MetadataCacheConfig, OriginalSource as _};
use crate::type_builders::DatasetBuilderExt as _;
use crate::writer::FileBuilder;

#[test]
fn strict_persisted_recovery_retains_complete_metadata_allocations() {
    let path = test_util::temp::temp_path("manager-capacity.h5");
    file_space::write_persisted_interior_hole(&path);
    let file = crate::File::open(&path).unwrap();
    let report = file.persisted_free_sections().unwrap().unwrap();
    let address = report.managers()[0].address();
    let mut superblock = file.superblock().clone();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let header_length = usize::try_from(format::free_space_manager_header_len(widths)).unwrap();
    let header_at = usize::try_from(address.get()).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let header = FreeSpaceManagerHeader::parse(widths, &bytes[header_at..]).unwrap();
    let list_at = header.section_list_addr().get();
    let capacity = header.section_list_used() + 128;
    let extension = superblock.superblock_extension_address().unwrap().get();
    superblock.set_eof_address(EofAddress::new(
        superblock.eof_address().get().max(list_at + capacity),
    ));
    drop(file);
    bytes.resize(usize::try_from(superblock.eof_address().get()).unwrap(), 0);
    bytes[header_at + header_length - 12..header_at + header_length - 4]
        .copy_from_slice(&capacity.to_le_bytes());
    test_util::checksum::restamp(&mut bytes, header_at, header_length);
    let encoded = format::write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[..encoded.len()].copy_from_slice(&encoded);
    std::fs::write(&path, &bytes).unwrap();
    let mut expected: Vec<_> = edit::object_header::read_oh_chunks(
        &BytesSource::new(&bytes),
        PhysicalAddress::new(extension),
        AddressMap::from_effective_base(BaseAddress::ZERO),
        crate::file_writer::WIDTHS,
    )
    .unwrap()
    .into_iter()
    .map(|chunk| chunk.span)
    .collect();
    expected.extend(physical_ranges(&[
        (address.get(), u64::try_from(header_length).unwrap()),
        (list_at, capacity),
    ]));
    expected.sort_unstable();
    let engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let mut actual: Vec<_> = engine
        .persist
        .as_ref()
        .unwrap()
        .old_blocks
        .iter()
        .map(|extent| (extent.start(), extent.len().get()))
        .collect();
    actual.sort_unstable();
    let expected: Vec<_> = expected
        .into_iter()
        .map(|range| {
            (
                engine.address_map().to_stored(range.start()).unwrap(),
                range.length(),
            )
        })
        .collect();
    assert_eq!(actual, expected);
    drop(engine);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

#[test]
fn strict_persisted_failure_precedes_image_construction() {
    let path = test_util::temp::temp_path("manager-failure.h5");
    file_space::write_persisted_interior_hole(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = test_util::bytes::find_signature(&bytes, test_util::free_space::SIGNATURE).unwrap();
    let length = usize::try_from(format::free_space_manager_header_len(
        FormatWidths::from_sizes(8, 8).unwrap(),
    ))
    .unwrap();
    let checksum = u32::from_le_bytes(bytes[at + length - 4..at + length].try_into().unwrap());
    bytes[at + length - 4] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    let built = core::cell::Cell::new(false);
    let Err(error) = WriteEngine::open_imaged_with_policy(
        &path,
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
        |handle, len| {
            built.set(true);
            Ok(WriteEngine::handle_image(
                handle,
                len,
                MetadataCacheConfig::disabled(),
            ))
        },
    ) else {
        panic!("expected a manager checksum error");
    };
    let Error::PersistedFreeSpace {
        manager_slot,
        header_address,
        section_list_address,
        section,
        source,
    } = error
    else {
        panic!("{error:?}");
    };
    assert_eq!(
        (manager_slot, header_address, section_list_address, section),
        (
            ManagerSlot::Raw.index(),
            RelativeAddress::new(u64::try_from(at).unwrap()),
            None,
            None
        )
    );
    let Error::Format(FormatError::ChecksumMismatch { expected, computed }) = *source else {
        panic!("{source:?}");
    };
    assert_eq!((expected, computed), (checksum ^ 1, checksum));
    assert!(!built.get());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

#[test]
fn reusable_space_stats_check_aggregate_byte_sums() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("summary-overflow.h5");
    FileBuilder::new().write(&path).unwrap();
    let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    session.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    session.space.seed_persisted(
        None,
        FreeExtent::new(RelativeAddress::new(0), ByteLength::new(u64::MAX)).unwrap(),
    );
    let mut aggregation = AggregateSpace::new(session.end_of_allocation().unwrap());
    aggregation
        .reserve(
            session.context.address_map(),
            &mut session.space,
            NonZeroByteLength::new(1).unwrap(),
            AllocationClass::Raw,
        )
        .unwrap();
    session.aggregation = Some(aggregation);
    assert_eq!(
        session.reusable_space_stats().unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: AGGREGATE_BLOCK_SIZE - 1,
        }
    );
    session.aggregation = None;
    session.space = SessionSpace::Disabled;
}

#[rstest]
#[case::index(AllocationClass::Metadata)]
#[case::chunk(AllocationClass::Raw)]
fn array_store_allocations_reuse_partial_pages_of_the_requested_class(
    #[case] class: AllocationClass,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page_reuse.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let before = engine.space.paged_sections().unwrap().unwrap();
    let length = engine.image.len();
    assert!(
        before
            .metadata()
            .iter()
            .any(|extent| extent.len() >= ByteLength::new(8))
    );
    let at = {
        let mut store = engine.store();
        store
            .allocate(&[0; 8], class)
            .unwrap()
            .range()
            .start()
            .get()
    };
    let (selected, unchanged) = match class {
        AllocationClass::Metadata => (before.metadata(), before.raw()),
        AllocationClass::Raw => (before.raw(), before.metadata()),
    };
    let extent = selected
        .iter()
        .find(|extent| {
            engine
                .address_map()
                .to_physical(extent.start())
                .unwrap()
                .get()
                == at
        })
        .unwrap();
    assert!(extent.len() >= ByteLength::new(8));
    let expected: Vec<_> = selected
        .iter()
        .filter_map(|candidate| {
            if candidate == extent {
                FreeExtent::new(
                    candidate.start().checked_add(8).unwrap(),
                    ByteLength::new(candidate.len().get() - 8),
                )
            } else {
                Some(*candidate)
            }
        })
        .collect();
    let after = engine.space.paged_sections().unwrap().unwrap();
    let (actual, preserved) = match class {
        AllocationClass::Metadata => (after.metadata(), after.raw()),
        AllocationClass::Raw => (after.raw(), after.metadata()),
    };
    assert_eq!(actual, expected);
    assert_eq!(preserved, unchanged);
    assert_eq!(engine.image.len(), length);
    assert_eq!(engine.image.read_exact_at(at, 8).unwrap(), [0; 8]);
}

#[rstest]
#[case::managed_objects(0)]
#[case::huge_objects(2)]
fn deleting_a_dense_attribute_owner_reclaims_its_heap_as_metadata(
    #[case] huge_attrs: usize,
    #[values(0, 512)] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attribute_reclaim.h5");
    write_dense_attribute_owner(&path, huge_attrs, FileSpaceStrategy::Page);
    assert_eq!(
        fractal_heap::huge_object_count(&std::fs::read(&path).unwrap()),
        u64::try_from(huge_attrs).unwrap()
    );
    prepend_userblock(&path, userblock);

    let object = ObjectPathBuf::parse("/g").unwrap();
    let storage = {
        let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let DenseAttributeOwner { addr, storage, .. } = dense_attribute_owner(&session, &object);
        assert_eq!(
            storage.first().map(|&(range, _)| range.start()),
            Some(PhysicalAddress::new(attribute_heap_address(&session, addr)))
        );
        assert!(
            storage
                .windows(2)
                .all(|pair| pair[0].0.end() == pair[1].0.start()),
            "{storage:?}"
        );
        assert!(
            storage
                .iter()
                .all(|&(_, class)| class == FreeClass::Page(PageType::Meta)),
            "{storage:?}"
        );

        session.assert_ownership_covers_storage(&storage, false);

        let chunks = edit::object_header::read_header_chunks(
            &session.image(),
            PhysicalAddress::new(addr),
            session.address_map(),
            session.widths(),
        )
        .unwrap();
        let region = chunks.to_region(session.widths()).unwrap();
        let planned = session
            .collect_dying_object_storage(&chunks, &region)
            .unwrap()
            .spans;
        for span in &storage {
            assert!(planned.contains(span), "{span:?} is not in {planned:?}");
        }

        session.delete(&object).unwrap();
        session.commit().unwrap();
        let before_persist = session
            .space
            .paged_sections()
            .unwrap()
            .expect("the PAGE strategy installs per-type free lists");
        for &(range, _) in &storage {
            let addr = range.start().get();
            let len = range.length();
            assert!(
                freed_as_metadata(&before_persist, stored_range(&session, range)),
                "dense attribute storage ({addr}, {len}) must be reclaimed as metadata free space"
            );
        }
        session.finalize_persist().unwrap();
        storage
    };

    let reopened = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let sections = reopened
        .space
        .paged_sections()
        .unwrap()
        .expect("the PAGE strategy installs per-type free lists");
    let persisted_blocks = &reopened
        .persist
        .as_ref()
        .expect("the PAGE strategy persists managers")
        .old_blocks;
    for &(range, _) in &storage {
        let addr = range.start().get();
        let len = range.length();
        let stored = stored_range(&reopened, range);
        let reused_by_managers = persisted_blocks.iter().any(|block| {
            block.start().get() < stored.end().get() && block.end().get() > stored.start().get()
        });
        assert!(
            freed_as_metadata(&sections, stored) || reused_by_managers,
            "dense attribute storage ({addr}, {len}) must persist as metadata free space or be reused by closing managers"
        );
    }
}

#[rstest]
fn dense_attribute_storage_is_classified_by_its_stored_pages(#[values(0, 512)] userblock: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attribute_pages.h5");
    let mut builder = FileBuilder::new();
    let group = builder.create_group("g");
    for i in 0..12 {
        group.set_attr(&format!("a{i}"), AttrValue::I64(i));
    }
    group.set_attr("huge0", AttrValue::AsciiString("y".repeat(71_267)));
    group.set_attr("huge1", AttrValue::AsciiString("y".repeat(70_000)));
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(DENSE_ATTRIBUTE_PAGE_SIZE).unwrap()),
    );
    builder.write(&path).unwrap();
    prepend_userblock(&path, userblock);

    let session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let DenseAttributeOwner { storage, .. } =
        dense_attribute_owner(&session, &ObjectPathBuf::parse("/g").unwrap());
    let meta = FreeClass::Page(PageType::Meta);
    assert_eq!(
        storage,
        [
            (164, 146, meta),
            (310, 1024, meta),
            (1334, 38, meta),
            (1372, 512, meta),
            (1884, 38, meta),
            (1922, 512, meta),
            (2434, 71_294, meta),
            (18 * DENSE_ATTRIBUTE_PAGE_SIZE, 70_027, FreeClass::Dead),
        ]
        .map(|(addr, len, class)| (
            FileRange::new(PhysicalAddress::new(addr + userblock), len).unwrap(),
            class
        ))
    );
}

#[test]
fn rebuilding_dense_group_attributes_reclaims_the_old_storage_in_flat_space() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attribute_replace.h5");
    write_dense_attribute_owner(&path, 1, FileSpaceStrategy::FsmAggr);

    let object = ObjectPathBuf::parse("/g").unwrap();
    {
        let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let DenseAttributeOwner { storage, .. } = dense_attribute_owner(&session, &object);
        assert!(storage.len() > 2, "{storage:?}");

        session
            .set_group_attr(&object, "a0", AttrValue::I64(99))
            .unwrap();
        for &(range, _) in &storage {
            let addr = range.start().get();
            let len = range.length();
            assert!(
                !reusable_overlaps(&session, range),
                "the old dense storage ({addr}, {len}) stays live until the replacement commits"
            );
        }
        session.commit().unwrap();
        for &(range, _) in &storage {
            let addr = range.start().get();
            let len = range.length();
            assert!(
                reusable_covers(&session, range),
                "the replaced dense storage ({addr}, {len}) must be reusable"
            );
        }
    }

    let attrs = crate::reader::attrs_map(
        crate::reader::File::open(&path)
            .unwrap()
            .group("g")
            .unwrap()
            .attrs()
            .unwrap(),
    );
    assert_eq!(attrs.get("a0"), Some(&AttrValue::I64(99)));
    assert_eq!(
        attrs.get("huge0"),
        Some(&AttrValue::AsciiString("y".repeat(70_000)))
    );
}

#[rstest]
#[case::wrong_block_owner(HeapDamage::DirectBlockOwner)]
#[case::managed_free_space_manager(HeapDamage::FreeSpaceManager)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::unencoded_filtered_block(HeapDamage::UnencodedFilteredBlock)
)]
fn reclamation_retains_storage_after_heap_validation_fails(#[case] damage: HeapDamage) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attribute_rejected_heap.h5");
    let object = ObjectPathBuf::parse("/g").unwrap();
    let RejectedHeapOwner {
        header_spans,
        index,
        heap,
    } = write_rejected_heap_owner(&path, &object, damage);

    let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let chunks = edit::object_header::read_header_chunks(
        &session.image(),
        header_spans[0].start(),
        session.address_map(),
        session.widths(),
    )
    .unwrap();
    let region = chunks.to_region(session.widths()).unwrap();
    let mut collected = session
        .collect_dying_object_storage(&chunks, &region)
        .unwrap()
        .spans;
    let mut expected = reclaim::meta_spans(header_spans.clone())
        .chain(index.iter().copied())
        .collect::<Vec<_>>();
    expected.sort_unstable_by_key(|&(range, _)| range.start());
    collected.sort_unstable_by_key(|&(range, _)| range.start());
    assert_eq!(collected, expected);
    session.delete(&object).unwrap();
    session.commit().unwrap();

    for &range in &header_spans {
        let addr = range.start().get();
        let len = range.length();
        assert!(
            reusable_covers(&session, range),
            "header ({addr}, {len}) is reusable"
        );
    }
    for &(range, _) in &index {
        let addr = range.start().get();
        let len = range.length();
        assert!(
            reusable_covers(&session, range),
            "index ({addr}, {len}) is reusable"
        );
    }
    for (extent, _) in heap.allocations() {
        assert!(
            !reusable_overlaps(
                &session,
                FileRange::new(
                    session.address_map().to_physical(extent.start()).unwrap(),
                    extent.length().get(),
                )
                .unwrap()
            ),
            "the rejected heap allocation {extent:?} must stay allocated"
        );
    }
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr, 0)]
#[case::userblock(FileSpaceStrategy::FsmAggr, 512)]
#[case::paged(FileSpaceStrategy::Page, 0)]
fn deleting_the_owner_of_a_filtered_attribute_heap_reclaims_its_storage(
    #[case] strategy: FileSpaceStrategy,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attribute_filtered_heap.h5");
    write_dense_attribute_owner(&path, 0, strategy);
    prepend_userblock(&path, userblock);
    let object = ObjectPathBuf::parse("/g").unwrap();
    let heap_address = {
        let session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let DenseAttributeOwner { addr, .. } = dense_attribute_owner(&session, &object);
        attribute_heap_address(&session, addr)
    };
    let mut bytes = std::fs::read(&path).unwrap();
    let heap = filter_attribute_heap(&mut bytes, userblock, heap_address, true);
    std::fs::write(&path, bytes).unwrap();
    let attrs = crate::reader::attrs_map(
        crate::reader::File::open(&path)
            .unwrap()
            .group("g")
            .unwrap()
            .attrs()
            .unwrap(),
    );
    assert_eq!(attrs.len(), 12);
    assert_eq!(attrs.get("a3"), Some(&AttrValue::I64(3)));

    let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let DenseAttributeOwner {
        addr,
        header_spans,
        storage,
    } = dense_attribute_owner(&session, &object);
    for &(addr, len) in &heap {
        assert!(
            storage.contains(&(
                FileRange::new(PhysicalAddress::new(addr), len).unwrap(),
                FreeClass::Page(PageType::Meta)
            )),
            "the filtered heap allocation ({addr}, {len}) is in {storage:?}"
        );
    }
    let chunks = edit::object_header::read_header_chunks(
        &session.image(),
        PhysicalAddress::new(addr),
        session.address_map(),
        session.widths(),
    )
    .unwrap();
    let region = chunks.to_region(session.widths()).unwrap();
    let mut collected = session
        .collect_dying_object_storage(&chunks, &region)
        .unwrap()
        .spans;
    let mut expected = reclaim::meta_spans(header_spans.clone())
        .chain(storage.iter().copied())
        .collect::<Vec<_>>();
    expected.sort_unstable_by_key(|&(range, _)| range.start());
    collected.sort_unstable_by_key(|&(range, _)| range.start());
    assert_eq!(collected, expected);
    session.assert_ownership_covers_storage(&storage, true);
    session.delete(&object).unwrap();
    session.commit().unwrap();

    for range in header_spans
        .into_iter()
        .chain(storage.into_iter().map(|(range, _)| range))
    {
        let addr = range.start().get();
        let len = range.length();
        assert!(
            reusable_covers(&session, range),
            "({addr}, {len}) of the deleted object is reusable"
        );
    }
    drop(session);
    let reader = crate::reader::File::open(&path).unwrap();
    let err = reader.group("g").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound for g, got {err:?}");
    };
    assert_eq!(missing, "g");
    assert_eq!(
        reader.dataset("keep").unwrap().read::<i32>().unwrap(),
        (0..1024).collect::<Vec<_>>()
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
fn deleting_a_filtered_heap_with_huge_objects_reclaims_its_encoded_allocations(
    #[values(0, 512)] userblock: u64,
) {
    let path = test_util::temp::temp_path("filtered_huge_reclaim.h5");
    write_dense_attribute_owner(&path, 2, FileSpaceStrategy::FsmAggr);
    prepend_userblock(&path, userblock);
    let object = ObjectPathBuf::parse("/g").unwrap();
    let heap_address = {
        let session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let DenseAttributeOwner { addr, .. } = dense_attribute_owner(&session, &object);
        attribute_heap_address(&session, addr)
    };
    let mut bytes = std::fs::read(&path).unwrap();
    filter_attribute_heap(&mut bytes, userblock, heap_address, true);
    let widths = crate::file_writer::WIDTHS;
    let header =
        FractalHeapHeader::parse_at(&bytes, heap_address.to_usize().unwrap(), widths).unwrap();
    let tree_at = (header.btree_huge_objects_address.get() + userblock)
        .to_usize()
        .unwrap();
    let tree =
        hdf5_pure_format::__private::BTreeV2Header::parse_at(&bytes, tree_at, widths).unwrap();
    assert_eq!(tree.depth, 0);
    let layout = BTreeV2Layout::new(&tree, widths.offsets).unwrap();
    let root = layout.root().unwrap();
    let node_at = (root.address().get() + userblock).to_usize().unwrap();
    let node = root.parse(&bytes[node_at..]).unwrap();
    let records: Vec<_> = (0..node.record_count())
        .map(|index| HugeObjectRecord::decode_frame(node.record(index).unwrap(), widths).unwrap())
        .collect();
    let pipeline = crate::test_data::deflate_pipeline();
    let records: Vec<_> = records
        .into_iter()
        .map(|record| {
            let at = (record.address.get() + userblock).to_usize().unwrap();
            let decoded = &bytes[at..at + record.length.to_usize().unwrap()];
            let encoded = crate::test_data::encode_block(decoded, &pipeline);
            assert!(encoded.len().to_u64() < record.length);
            bytes[at..at + encoded.len()].copy_from_slice(&encoded);
            let mut filtered = record.address.get().to_le_bytes().to_vec();
            filtered.extend_from_slice(&encoded.len().to_u64().to_le_bytes());
            filtered.extend_from_slice(&0u32.to_le_bytes());
            filtered.extend_from_slice(&record.length.to_le_bytes());
            filtered.extend_from_slice(&record.id.to_le_bytes());
            filtered
        })
        .collect();
    let context = HugeObjectRecordContext::new(&header, widths).unwrap();
    let encoded_tree = btree_v2::Header::new(
        context.tree_type(),
        context.record_size(),
        tree.root_node_address.get(),
        tree.num_records_in_root,
    )
    .node_size(tree.node_size)
    .build(Widths::EIGHT);
    bytes[tree_at..tree_at + encoded_tree.len()].copy_from_slice(&encoded_tree);
    let encoded_node = btree_v2::leaf(context.tree_type(), &records);
    assert!(encoded_node.len() <= tree.node_size as usize);
    bytes[node_at..node_at + encoded_node.len()].copy_from_slice(&encoded_node);
    let heap = hdf5_pure_metadata::__private::fractal_heap_storage::collect_fractal_heap_storage_from_source(
        &source::stored_view(
            &BytesSource::new(&bytes),
            AddressMap::from_effective_base(BaseAddress::new(userblock)),
        ),
        RelativeAddress::new(heap_address - userblock),
        widths,
    )
    .unwrap();
    assert_eq!(
        heap.allocations()
            .iter()
            .filter(|(_, kind)| *kind == FractalHeapAllocation::HugeObject)
            .count(),
        2
    );
    std::fs::write(&path, bytes).unwrap();
    let reader = crate::reader::File::open(&path).unwrap();
    let attrs = crate::reader::attrs_map(reader.group("g").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 14);
    assert_eq!(
        attrs.get("huge0"),
        Some(&AttrValue::AsciiString("y".repeat(70_000)))
    );
    drop(reader);
    let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let DenseAttributeOwner { storage, .. } = dense_attribute_owner(&session, &object);
    session.assert_ownership_covers_storage(&storage, false);
    session.delete(&object).unwrap();
    session.commit().unwrap();
    for (extent, _) in heap.allocations() {
        assert!(
            reusable_covers(
                &session,
                FileRange::new(
                    session.address_map().to_physical(extent.start()).unwrap(),
                    extent.length().get(),
                )
                .unwrap()
            ),
            "{extent:?}"
        );
    }
    drop(session);
    let reader = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("keep").unwrap().read::<i32>().unwrap(),
        (0..1024).collect::<Vec<_>>()
    );
    let error = reader.group("g").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = error else {
        panic!("expected PathNotFound, got {error:?}")
    };
    assert_eq!(missing, "g");
}

#[test]
fn deleting_a_dense_link_group_reclaims_its_whole_subtree() {
    let path = test_util::temp::temp_path("huge_links.h5");
    std::fs::write(&path, test_util::modern::huge_links_12()).unwrap();
    edit::test_util::assert_huge_subtree_reclaimed(&path);
}

#[test]
fn deleting_a_compact_group_with_symbolic_links_reclaims_its_hard_linked_subtree() {
    let path = test_util::temp::temp_path("symbolic_links.h5");
    std::fs::write(&path, test_util::modern::v2_symbolic_links()).unwrap();
    let reader = crate::reader::File::open(&path).unwrap();
    let data_blocks: Vec<(FileRange, FreeClass)> = ["g/d", "g/σ/v"]
        .into_iter()
        .map(|dataset_path| {
            let crate::Layout::Contiguous {
                storage: crate::ContiguousStorage::Allocated(data_addr),
                size,
            } = reader.dataset(dataset_path).unwrap().layout().unwrap()
            else {
                panic!("{dataset_path:?} stores its data contiguously");
            };
            (
                FileRange::new(data_addr, size).unwrap(),
                FreeClass::Page(PageType::Raw),
            )
        })
        .collect();
    drop(reader);

    let mut session = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let header_spans = |object_path: &str| {
        let addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
            session.opened_source().physical_view(),
            AccessMode::ReadWrite,
            session.superblock(),
            &ObjectPathBuf::parse(object_path).unwrap().as_path(),
        )
        .unwrap();
        (
            addr,
            session.oh_chunk_spans(PhysicalAddress::new(addr)).unwrap(),
        )
    };
    let (group, _) = header_spans("/g");
    let mut expected: Vec<(FileRange, FreeClass)> = ["/g", "/g/d", "/g/σ", "/g/σ/v"]
        .into_iter()
        .flat_map(|object_path| reclaim::meta_spans(header_spans(object_path).1))
        .chain(data_blocks)
        .collect();
    expected.sort_unstable_by_key(|&(range, _)| range.start());
    let root_addr = session
        .address_map()
        .to_physical(session.superblock().root_group_address())
        .unwrap();
    let mut planned = edit::commit::fixed_edits::deletions::plan_deleted_subtrees(
        &session,
        root_addr,
        &[PhysicalAddress::new(group)],
        &alloc::collections::BTreeMap::new(),
        |_| false,
        |_| None,
    )
    .unwrap()
    .dying_spans;
    planned.sort_unstable_by_key(|&(range, _)| range.start());
    assert_eq!(planned, expected);

    session
        .delete(&ObjectPathBuf::parse("/g").unwrap())
        .unwrap();
    session.commit().unwrap();
    drop(session);
    let reader = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("target").unwrap().read::<i32>().unwrap(),
        [99]
    );
    let err = reader.group("g").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound for g, got {err:?}");
    };
    assert_eq!(missing, "g");
}

#[test]
fn a_v2_btree_chunk_index_is_metadata_when_reclaimed() {
    let btree = ChunkIndexLayout::BTreeV2 {
        address: Some(RelativeAddress::new(4096)),
    };
    assert_eq!(
        reclaim::chunk_index_free_class(btree, false),
        FreeClass::Page(PageType::Meta)
    );
    assert_eq!(
        reclaim::chunk_index_free_class(btree, true),
        FreeClass::Page(PageType::Meta)
    );

    let fixed = ChunkIndexLayout::FixedArray {
        address: Some(RelativeAddress::new(4096)),
    };
    assert_eq!(
        reclaim::chunk_index_free_class(fixed, true),
        FreeClass::Page(PageType::Raw)
    );
    assert_eq!(
        reclaim::chunk_index_free_class(fixed, false),
        FreeClass::Dead
    );
}

#[rstest]
#[case::before(&[(100, 60)], &[(160, 40)], true)]
#[case::after(&[(200, 60)], &[(160, 40)], true)]
#[case::unrelated_payload(&[(100, 60), (900, 60)], &[(160, 40)], true)]
#[case::unordered(&[(100, 60)], &[(180, 20), (160, 20)], true)]
#[case::absent(&[(9_000, 60)], &[(160, 40)], false)]
#[case::one_byte_gap(&[(100, 59)], &[(160, 40)], false)]
#[case::no_payload(&[], &[(160, 40)], false)]
#[case::no_index(&[], &[], true)]
#[case::empty_payload(&[(160, 0)], &[(160, 40)], false)]
#[case::empty_index(&[(100, 60)], &[(160, 0)], false)]
#[case::gap_after_witness(&[(100, 60)], &[(160, 20), (220, 20)], false)]
#[case::gap_before_witness(&[(240, 60)], &[(160, 20), (220, 20)], false)]
#[case::each_run(&[(100, 60), (240, 60)], &[(160, 20), (220, 20)], true)]
#[case::payload_between_runs(&[(180, 40)], &[(160, 20), (220, 20)], true)]
#[case::overlap(&[(100, 60)], &[(160, 30), (180, 20)], false)]
#[case::duplicate(&[(100, 60)], &[(160, 20), (160, 20)], false)]
#[case::gap_and_overlap(&[(100, 60)], &[(160, 30), (180, 20), (210, 20)], false)]
fn each_complete_index_run_requires_its_own_chunk_data_witness(
    #[case] data: &[(u64, u64)],
    #[case] index: &[(u64, u64)],
    #[case] expected: bool,
    #[values(false, true)] indexed: bool,
) {
    let data = physical_ranges(data);
    let data = reclaim::ChunkDataBoundaries::new(&data, indexed);
    assert_eq!(
        data.abuts_index(&physical_ranges(index), |_| true),
        expected
    );
}

#[test]
fn page_zero_detection_checks_each_index_span() {
    const PAGE: FileSpacePageSize = FileSpacePageSize::MIN;
    let c_written = [(48u64, 464u64), (512, 512)];
    assert!(index_abuts_ranges(&[(1024, 512)], &c_written));
    assert!(reclaim::touches_page_zero(
        PAGE,
        c_written
            .iter()
            .map(|&(addr, len)| (RelativeAddress::new(addr), ByteLength::new(len)))
    ));
    assert!(!reclaim::touches_page_zero(
        PAGE,
        [(RelativeAddress::new(1024), ByteLength::new(200))]
    ));
    assert!(reclaim::touches_page_zero(
        PAGE,
        [(RelativeAddress::new(511), ByteLength::new(200))]
    ));
    assert!(!reclaim::touches_page_zero(
        PAGE,
        [(RelativeAddress::new(512), ByteLength::new(200))]
    ));
    assert!(!reclaim::touches_page_zero(
        PAGE,
        [(RelativeAddress::new(0), ByteLength::new(0))]
    ));
    assert!(!reclaim::touches_page_zero(PAGE, []));
}

#[rstest]
fn page_zero_classification_is_relative_to_the_base_address(#[values(0, 512)] userblock: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_index.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(userblock).unwrap());
    b.create_dataset("d").with_data::<i32>(&[1; 100]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::MIN),
    );
    b.write(&path).unwrap();
    let s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();

    let data = physical_ranges(&[(userblock + 1024, 512)]);
    let data = reclaim::ChunkDataBoundaries::new(&data, false);
    assert!(!s.whole_index_is_eligible_for_raw(
        &data,
        &physical_ranges(&[(userblock + 48, 80), (userblock + 512, 512)])
    ));
    assert!(s.whole_index_is_eligible_for_raw(&data, &physical_ranges(&[(userblock + 512, 512)])));
}

#[rstest]
#[case::no_index(&[], &[], &[])]
#[case::contiguous(&[(960, 68)], &[(1_068, 40), (1_028, 40)], &[true, true])]
#[case::mixed_runs(&[(960, 68), (1_284, 80)], &[(1_028, 40), (1_068, 40), (1_204, 40), (1_244, 40), (1_400, 40)], &[true, true, true, true, false])]
#[case::unwitnessed_middle(&[(960, 68), (1_440, 80)], &[(1_400, 40), (1_200, 40), (1_028, 40)], &[true, false, true])]
#[case::page_zero(&[(448, 32)], &[(480, 32), (512, 32)], &[false, false])]
#[case::separated_page_zero(&[(1_024, 64)], &[(48, 80), (952, 72)], &[false, false])]
#[case::internal_witnesses(&[(1_104, 96)], &[(1_024, 80), (1_200, 80)], &[false, false])]
#[case::within_page_after(&[(1_088, 64)], &[(1_024, 64)], &[true])]
#[case::data_starts_on_page_boundary(&[(1_024, 64)], &[(1_088, 64)], &[true])]
#[case::data_ends_on_page_boundary(&[(1_472, 64)], &[(1_408, 64)], &[true])]
#[case::boundary_before(&[(512, 512)], &[(1_024, 64)], &[false])]
#[case::boundary_after(&[(1_024, 512)], &[(952, 72)], &[false])]
#[case::crossing_allocation(&[(900, 52)], &[(952, 96)], &[false])]
#[case::crossing_run(&[(900, 52)], &[(952, 72), (1_024, 64)], &[true, false])]
#[case::whole_pages(&[(4_096, 64)], &[(1_024, 3_072)], &[false])]
fn chunk_index_classes_keep_each_complete_allocation_and_its_run_proof(
    #[case] data: &[(u64, u64)],
    #[case] index: &[(u64, u64)],
    #[case] proven: &[bool],
    #[values(0, 512)] userblock: u64,
    #[values(false, true)] paged: bool,
    #[values(FreeClass::Dead, FreeClass::Page(PageType::Meta))] known: FreeClass,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index_classes.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_data::<i32>(&[1; 100]);
    if paged {
        builder.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::MIN),
        );
    }
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.clear_page_class_facts();
    let shifted = |ranges: &[(u64, u64)]| {
        ranges
            .iter()
            .map(|&(start, length)| (userblock + start, length))
            .collect::<Vec<_>>()
    };
    let data = physical_ranges(&shifted(data));
    let mut index = physical_ranges(&shifted(index));
    index.sort_unstable_by_key(|range| range.start());
    let expected: Vec<_> = index
        .iter()
        .zip(proven)
        .map(|(&range, &proven)| {
            let class = if known == FreeClass::Dead && (!paged || proven) {
                FreeClass::Page(PageType::Raw)
            } else {
                known
            };
            (range, class)
        })
        .collect();
    index.reverse();
    let original = index.clone();
    let mut actual = Vec::new();
    engine.collect_chunk_index_free_spans(&data, index, known, &mut actual);
    assert_eq!(actual, expected);
    drop(engine);
    let mut reopened = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    reopened.clear_page_class_facts();
    let mut after_reopen = Vec::new();
    reopened.collect_chunk_index_free_spans(&data, original, known, &mut after_reopen);
    assert_eq!(after_reopen, expected);
}

#[test]
fn chunk_data_boundary_lookup_borrows_data_or_indexes_shared_witnesses() {
    let data = physical_ranges(&[(100, 60), (100, 60), (180, 40), (220, 0)]);
    let borrowed = reclaim::ChunkDataBoundaries::new(&data, false);
    let indexed = reclaim::ChunkDataBoundaries::new(&data, true);
    let reclaim::ChunkDataBoundaries::Borrowed(view) = &borrowed else {
        panic!("expected the single-run lookup to borrow its payload ranges");
    };
    assert!(core::ptr::eq(view.as_ptr(), data.as_ptr()));
    let reclaim::ChunkDataBoundaries::Indexed { starts, ends } = &indexed else {
        panic!("expected the multi-run lookup to retain payload boundary sets");
    };
    assert_eq!(
        starts
            .iter()
            .map(|address| address.get())
            .collect::<Vec<_>>(),
        [100, 180]
    );
    assert_eq!(
        ends.iter().map(|address| address.get()).collect::<Vec<_>>(),
        [160, 220]
    );
    assert!(borrowed.abuts_index(&physical_ranges(&[(160, 20)]), |_| true));
    assert!(indexed.abuts_index(&physical_ranges(&[(160, 20), (220, 40)]), |_| true));
    assert!(!indexed.abuts_index(&physical_ranges(&[(160, 20), (280, 40)]), |_| true));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::small(16)]
#[case::many(4_096)]
fn chunk_data_boundary_allocations_are_shared_across_run_queries(#[case] count: u64) {
    let data = physical_ranges(
        &(0..count)
            .map(|slot| (100 + slot * 80, 60))
            .collect::<Vec<_>>(),
    );
    let index = physical_ranges(
        &(0..count)
            .map(|slot| (160 + slot * 80, 20))
            .collect::<Vec<_>>(),
    );
    let (borrowed, borrowed_cost) = allocation::measure(&format!("index_borrowed_{count}"), || {
        reclaim::ChunkDataBoundaries::new(&data, false)
    });
    let (indexed, indexed_cost) = allocation::measure(&format!("index_boundaries_{count}"), || {
        reclaim::ChunkDataBoundaries::new(&data, true)
    });
    assert!(indexed_cost.blocks > 0, "{indexed_cost:?}");
    assert!(
        indexed_cost.live_bytes >= 2 * count * size_of::<PhysicalAddress>() as u64,
        "{indexed_cost:?}"
    );
    assert!(
        indexed_cost.peak_bytes <= 128 * count + 1_024,
        "{indexed_cost:?}"
    );
    assert_eq!(borrowed_cost.blocks, 0, "{borrowed_cost:?}");
    assert_eq!(borrowed_cost.bytes, 0, "{borrowed_cost:?}");
    assert_eq!(borrowed_cost.peak_bytes, 0, "{borrowed_cost:?}");
    assert_eq!(borrowed_cost.live_bytes, 0, "{borrowed_cost:?}");
    assert!(borrowed.abuts_index(&index[..1], |_| true));
    let (proven, query_cost) = allocation::measure(&format!("index_queries_{count}"), || {
        indexed.abuts_index(&index, |boundary| !boundary.get().is_multiple_of(512))
    });
    assert!(proven);
    assert_eq!(query_cost.blocks, 0, "{query_cost:?}");
    assert_eq!(query_cost.bytes, 0, "{query_cost:?}");
    assert_eq!(query_cost.peak_bytes, 0, "{query_cost:?}");
    assert_eq!(query_cost.live_bytes, 0, "{query_cost:?}");
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::page_zero("page_zero", (1_024, 64), &[(48, 80), (952, 72)])]
#[case::whole_pages("whole_pages", (960, 64), &[(1_024, 512), (1_536, 512)])]
#[case::crossing("crossing", (900, 100), &[(1_000, 48), (1_512, 48)])]
#[case::boundary_only("boundary_only", (512, 512), &[(1_024, 64), (1_536, 64)])]
fn unprovable_index_classes_do_not_build_a_payload_boundary_index(
    #[case] label: &str,
    #[case] first: (u64, u64),
    #[case] index: &[(u64, u64)],
    #[values(16, 4_096)] count: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("negative_index_classes.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("d").with_data::<i32>(&[1; 100]);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::MIN),
    );
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.clear_page_class_facts();
    let data = physical_ranges(
        &core::iter::once(first)
            .chain((1..count).map(|slot| (4_096 + slot * 1_024, 512)))
            .collect::<Vec<_>>(),
    );
    let index = physical_ranges(index);
    let expected: Vec<_> = index
        .iter()
        .map(|&range| (range, FreeClass::Dead))
        .collect();
    let output = Vec::with_capacity(index.len());
    let (actual, costs) = allocation::measure(&format!("unprovable_index_{label}_{count}"), || {
        let mut output = output;
        engine.collect_chunk_index_free_spans(&data, index, FreeClass::Dead, &mut output);
        output
    });
    let (control, control_cost) =
        allocation::measure(&format!("index_control_{label}_{count}"), || {
            reclaim::ChunkDataBoundaries::new(&data, true)
        });
    assert!(control_cost.blocks > 0, "{control_cost:?}");
    assert!(
        control_cost.live_bytes >= 2 * count * size_of::<PhysicalAddress>() as u64,
        "{control_cost:?}"
    );
    assert!(control.abuts_index(&physical_ranges(&[(first.0 + first.1, 8)]), |_| true));
    assert_eq!(actual, expected);
    assert_eq!(costs.blocks, 0, "{costs:?}");
    assert_eq!(costs.bytes, 0, "{costs:?}");
    assert_eq!(costs.peak_bytes, 0, "{costs:?}");
    assert_eq!(costs.live_bytes, 0, "{costs:?}");
}

#[rstest]
fn paged_open_seeds_each_manager_by_slot(
    #[values(PersistedFreeSpacePolicy::Tolerant, PersistedFreeSpacePolicy::Strict)]
    policy: PersistedFreeSpacePolicy,
) {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_seed.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&(0..1000).collect::<Vec<i32>>())
        .with_shape(&[1000]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.write(&path).unwrap();
    let on_disk: u64 = crate::reader::File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();

    let s = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        policy,
    )
    .unwrap();
    assert_eq!(
        s.space.page_size().expect("a paged file has a page size"),
        FileSpacePageSize::DEFAULT
    );
    let sections = s
        .space
        .paged_sections()
        .unwrap()
        .expect("a paged file installs paged state");
    assert!(
        !sections.metadata().is_empty(),
        "SUPER (slot 0) sections seed the metadata list"
    );
    assert!(
        !sections.raw().is_empty(),
        "DRAW (slot 2) sections seed the raw list, not the metadata list"
    );
    let mut all: Vec<_> = s.space.reusable_sections().collect();
    all.extend_from_slice(sections.unclassified());
    assert!(
        sections.unclassified().is_empty(),
        "our own paged writer files nothing whose page type is unknown"
    );
    let flat: u64 = all.iter().map(|extent| extent.len().get()).sum();
    assert_eq!(
        flat, on_disk,
        "the split lists hold exactly the file's free space"
    );
    all.sort_by_key(|extent| extent.start());
    let mut prev_end = RelativeAddress::ZERO;
    for extent in all {
        assert!(
            extent.start() >= prev_end,
            "the per-type lists do not overlap"
        );
        prev_end = extent.end();
    }
}

#[test]
fn a_chunk_index_is_not_reclaimed_as_raw() {
    let path = test_util::temp::temp_path("paged_index.h5");
    std::fs::write(&path, test_util::paged_index::paged_index()).unwrap();
    edit::test_util::assert_index_reclamation(&path, DatatypeByteOrder::LittleEndian);
}

#[test]
fn padding_a_tail_page_of_unknown_type_records_nothing() {
    use crate::writer::FileBuilder;

    const PAGE: u64 = 4096;
    let dir = tempfile::tempdir().unwrap();

    let build = |path: &Path| {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..1000).collect::<Vec<i32>>())
            .with_shape(&[1000]);
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(0)
                .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
        );
        b.write(path).unwrap();
    };
    let unknown = dir.path().join("unknown_tail.h5");
    build(&unknown);
    let mut s = WriteEngine::open_with_locking(&unknown, FileLocking::Enabled).unwrap();
    s.append(&[0u8; 100]).unwrap(); // leaves the image non-page-aligned
    assert_eq!(s.space.paged_tail_type(), Some(None));
    s.pad_to_page().unwrap();
    assert_eq!(s.image.len() % PAGE, 0, "the file is padded to a page");
    assert!(
        s.space
            .pending_padding(PageType::Meta)
            .expect("the file is paged")
            .is_empty()
            && s.space
                .pending_padding(PageType::Raw)
                .expect("the file is paged")
                .is_empty(),
        "padding a tail page of unknown type must claim no page type"
    );
    drop(s);
    let known = dir.path().join("known_tail.h5");
    build(&known);
    let mut s = WriteEngine::open_with_locking(&known, FileLocking::Enabled).unwrap();
    s.begin_page(PageType::Meta).unwrap();
    s.append(&[0u8; 100]).unwrap();
    s.pad_to_page().unwrap();
    assert_eq!(
        s.space
            .pending_padding(PageType::Meta)
            .expect("the file is paged")
            .len(),
        1,
        "a known metadata tail records its padding as metadata free space"
    );
    assert!(
        s.space
            .pending_padding(PageType::Raw)
            .expect("the file is paged")
            .is_empty()
    );
}

#[rstest]
fn a_generic_large_section_is_only_reusable_as_whole_pages(
    #[values(PersistedFreeSpacePolicy::Tolerant, PersistedFreeSpacePolicy::Strict)]
    policy: PersistedFreeSpacePolicy,
) {
    let path = test_util::temp::temp_path("generic_large.h5");
    std::fs::write(&path, test_util::generic_large::generic_large()).unwrap();
    assert_eq!(
        edit::test_util::assert_generic_large_sections(&path, policy),
        [(5_694, 450)]
    );
}

#[test]
fn a_paged_allocation_only_crosses_page_types_over_whole_free_pages() {
    use crate::writer::FileBuilder;

    const PAGE: u64 = 4096;
    fn session(path: &Path, meta: Option<(u64, u64)>, raw: Option<(u64, u64)>) -> WriteEngine {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..4000).collect::<Vec<i32>>())
            .with_shape(&[4000]);
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(0)
                .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
        );
        b.write(path).unwrap();
        let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
        s.space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(0),
            FileSpacePageSize::DEFAULT,
        );
        if let Some((addr, len)) = meta {
            s.space.seed_persisted(
                Some(ManagerKind::PagedSmallMetadata),
                FreeExtent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap(),
            );
        }
        if let Some((addr, len)) = raw {
            s.space.seed_persisted(
                Some(ManagerKind::PagedSmallRaw),
                FreeExtent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap(),
            );
        }
        s
    }

    let dir = tempfile::tempdir().unwrap();
    let hole_a = (PAGE + 512, 2048);
    let hole_b = (2 * PAGE + 512, 2048);
    let mut s = session(&dir.path().join("a.h5"), Some(hole_a), None);
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Raw).unwrap(),
            Placement::Appended { .. }
        ),
        "a raw allocation must not be served out of a live metadata page"
    );
    drop(s);
    let mut s = session(&dir.path().join("b.h5"), None, Some(hole_b));
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Metadata).unwrap(),
            Placement::Appended { .. }
        ),
        "a metadata allocation must not be served out of a live raw page"
    );
    drop(s);
    let mut s = session(&dir.path().join("c.h5"), Some(hole_a), Some(hole_b));
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Raw).unwrap(),
            Placement::Reused { addr, .. } if addr == hole_b.0
        ),
        "a raw allocation takes the raw hole"
    );
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Metadata).unwrap(),
            Placement::Reused { addr, .. } if addr == hole_a.0
        ),
        "a metadata allocation takes the metadata hole"
    );
    drop(s);
    let mut s = session(&dir.path().join("d.h5"), Some((PAGE, PAGE)), None);
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Raw).unwrap(),
            Placement::Reused { addr, .. } if addr == PAGE
        ),
        "a raw allocation may open an empty metadata page"
    );
    let sections = s.space.paged_sections().unwrap().expect("still paged");
    assert_eq!(
        sections.raw(),
        [FreeExtent::new(
            RelativeAddress::new(PAGE + 1024),
            ByteLength::new(PAGE - 1024)
        )
        .unwrap()],
        "the rest of the claimed page is free space of the claiming type"
    );
    assert!(
        sections.metadata().is_empty(),
        "the page left the list it was claimed from"
    );
    drop(s);
    let mut s = session(
        &dir.path().join("e.h5"),
        None,
        Some((PAGE + 512, 3 * PAGE - 512)),
    );
    assert!(
        matches!(
            s.reserve(1024, AllocationClass::Metadata).unwrap(),
            Placement::Reused { addr, .. } if addr == 2 * PAGE
        ),
        "the claim must begin at the empty page, not at the run's start"
    );
    let sections = s.space.paged_sections().unwrap().expect("still paged");
    assert_eq!(
        sections.raw(),
        [
            FreeExtent::new(
                RelativeAddress::new(PAGE + 512),
                ByteLength::new(PAGE - 512)
            )
            .unwrap(),
            FreeExtent::new(RelativeAddress::new(3 * PAGE), ByteLength::new(PAGE)).unwrap(),
        ],
        "the fragment below the claimed page and the page above it both stay free"
    );
    assert_eq!(
        sections.metadata(),
        [FreeExtent::new(
            RelativeAddress::new(2 * PAGE + 1024),
            ByteLength::new(PAGE - 1024)
        )
        .unwrap()],
        "the rest of the claimed page is free space of the claiming type"
    );
}

#[test]
fn a_reuse_only_tail_rewrite_that_cannot_place_itself_writes_nothing() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse_only.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&(0..400).collect::<Vec<i32>>())
        .with_shape(&[400]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();
    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    let root = s
        .context
        .address_map()
        .to_physical(s.context.superblock().root_group_address())
        .unwrap();
    let len_before = s.image.len();
    let ext_before = s.context.superblock().superblock_extension_address();

    s.commit_persisting(root, &ReturnedExtents::default(), TailPlacement::ReuseOnly)
        .unwrap();
    assert_eq!(
        s.image.len(),
        len_before,
        "a reuse-only rewrite with nothing to reuse must leave the file alone"
    );
    assert_eq!(
        s.context.superblock().superblock_extension_address(),
        ext_before,
        "and must not have published a new extension either"
    );

    s.commit_persisting(root, &ReturnedExtents::default(), TailPlacement::Anywhere)
        .unwrap();
    assert!(
        s.image.len() > len_before,
        "the same rewrite that may append does grow the file, so the case \
         above was a tail declined rather than a tail of no size"
    );
}

#[test]
fn flat_tail_reservation_reduces_a_section_to_a_storable_size() {
    const EXTENSION_LEN: u64 = 100;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_tail_narrow_lengths.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&vec![0; 16_384])
        .with_shape(&[16_384]);
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    let start = RelativeAddress::new(512);
    let free = FreeExtent::new(start, ByteLength::new(32_780)).unwrap();
    engine.space.seed_persisted(Some(ManagerKind::Flat), free);
    let widths = FormatWidths::from_sizes(8, 2).unwrap();
    let eoa = engine.end_of_allocation().unwrap();
    let layout = engine
        .flat_tail_layout(
            eoa,
            &ReturnedExtents::default(),
            &[],
            EXTENSION_LEN,
            widths,
            None,
            PublicationPurpose::Commit,
        )
        .unwrap();
    let (post, managers, location, length, end) = layout.into_parts();
    let section = FreeExtent::between(start.checked_add(169).unwrap(), free.end()).unwrap();
    assert_eq!(post.extents(), [section]);
    assert_eq!((location, length, end), (Some(start), 169, eoa));
    let manager = managers
        .into_plan(start.checked_add(EXTENSION_LEN).unwrap())
        .unwrap()
        .encode_allocations()
        .next()
        .unwrap()
        .unwrap();
    let header = FreeSpaceManagerHeader::parse(widths, manager.header()).unwrap();
    let actual = format::parse_section_info(
        widths,
        manager.section_list(),
        manager.header_address,
        &header,
    )
    .unwrap();
    assert_eq!(
        actual,
        [format::FreeSection {
            addr: section.start(),
            size: section.len().get(),
        }]
    );
}

#[test]
fn a_flat_tail_takes_exactly_the_extent_it_records() {
    use crate::writer::FileBuilder;
    const EXT_LEN: u64 = 100;
    const HOLE_AT: u64 = 512;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flat_tail_exact.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&(0..4000).collect::<Vec<i32>>())
        .with_shape(&[4000]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();
    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let widths = FormatWidths {
        offsets: s.context.superblock().offset_size(),
        lengths: s.context.superblock().length_size(),
    };

    let free_total = |s: &WriteEngine| -> u64 {
        s.space
            .reusable_sections()
            .map(|extent| extent.len().get())
            .sum()
    };

    let (mut placed, mut declined) = (0usize, 0usize);
    for hole in 120..420u64 {
        s.space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(0),
            FileSpacePageSize::DEFAULT,
        );
        s.space.seed_persisted(
            Some(ManagerKind::Flat),
            FreeExtent::new(RelativeAddress::new(HOLE_AT), ByteLength::new(hole)).unwrap(),
        );
        let free_before = free_total(&s);
        let eoa = s.end_of_allocation().unwrap().get();
        let (post, _, at, tail_len, _) = s
            .flat_tail_layout(
                RelativeAddress::new(eoa),
                &ReturnedExtents::default(),
                &[],
                EXT_LEN,
                widths,
                None,
                PublicationPurpose::Commit,
            )
            .unwrap()
            .into_parts();
        let free_after = free_total(&s);
        let managers = ManagerSections::flat(post.extents().iter().copied()).unwrap();
        let written = EXT_LEN + free_space_manager::manager_blocks_len(&managers, widths).unwrap();
        match at {
            Some(at) => {
                placed += 1;
                assert_eq!(
                    free_before - free_after,
                    tail_len,
                    "hole {hole}: the tail took {} bytes at {at:?} for an extent of \
                     {tail_len}",
                    free_before - free_after
                );
                if written < tail_len {
                    assert!(
                        !managers.is_empty(),
                        "hole {hole}: padding has no owning section list"
                    );
                }
            }
            None => {
                declined += 1;
                assert_eq!(
                    free_after, free_before,
                    "hole {hole}: a tail that declines to place itself must hand \
                     back everything it tried"
                );
                assert_eq!(
                    tail_len, written,
                    "hole {hole}: a tail with nowhere to go is appended, and the \
                     length it reports is what it will write there"
                );
            }
        }
    }
    assert!(
        placed > 0,
        "the sweep must reach holes the tail can actually use, or it asserts \
         nothing about placement"
    );
    assert!(
        declined > 0,
        "the sweep must reach holes too small for the tail, or the rule about \
         handing back a failed attempt is never exercised"
    );
}

#[test]
fn flat_tail_layout_reuses_hole_with_padding_when_remaining_managers_shrink_tail() {
    const EXT_LEN: u64 = 100;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flat_tail_shrinking_managers.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&(0..4_000).collect::<Vec<i32>>())
        .with_shape(&[4_000]);
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let widths = FormatWidths {
        offsets: engine.context.superblock().offset_size(),
        lengths: engine.context.superblock().length_size(),
    };
    let probe_sections = ManagerSections::flat([
        FreeExtent::new(RelativeAddress::new(512), ByteLength::new(256)).unwrap(),
        FreeExtent::new(RelativeAddress::new(4_096), ByteLength::new(1_024)).unwrap(),
    ])
    .unwrap();
    let exact_hole_len =
        EXT_LEN + free_space_manager::manager_blocks_len(&probe_sections, widths).unwrap();
    let hole_one =
        FreeExtent::new(RelativeAddress::new(512), ByteLength::new(exact_hole_len)).unwrap();
    let hole_two = FreeExtent::new(RelativeAddress::new(4_096), ByteLength::new(1_024)).unwrap();

    engine.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    engine
        .space
        .seed_persisted(Some(ManagerKind::Flat), hole_one);
    engine
        .space
        .seed_persisted(Some(ManagerKind::Flat), hole_two);
    let eoa = engine.end_of_allocation().unwrap();
    let (post, managers, location, length, end) = engine
        .flat_tail_layout(
            eoa,
            &ReturnedExtents::default(),
            &[],
            EXT_LEN,
            widths,
            None,
            PublicationPurpose::Commit,
        )
        .unwrap()
        .into_parts();

    assert_eq!(location, Some(hole_one.start()));
    assert_eq!(length, exact_hole_len);
    assert_eq!(end, eoa);
    assert_eq!(post.extents(), [hole_two]);
    assert!(!managers.is_empty());
    assert!(EXT_LEN + managers.encoded_len() < length);
}

#[test]
fn paged_tail_allocation_releases_unused_page_bytes() {
    use crate::writer::FileBuilder;

    const PAGE: u64 = 4096;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tail_appends.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&(0..4000).collect::<Vec<i32>>())
        .with_shape(&[4000]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
    );
    b.write(&path).unwrap();
    let before = std::fs::metadata(&path).unwrap().len();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    s.create_group(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    s.commit().unwrap();

    let after = std::fs::metadata(&path).unwrap().len();
    assert!(
        after > before && (after - before).is_multiple_of(PAGE),
        "the commit opened whole pages ({before} -> {after})"
    );
    let sections = s.space.paged_sections().unwrap().expect("still paged");
    let extent = sections
        .metadata()
        .iter()
        .copied()
        .find(|extent| extent.end() == RelativeAddress::new(after))
        .expect("the page the tail opened leaves a free remainder at end-of-file");
    assert!(
        extent.len() < ByteLength::new(PAGE) && extent.start() >= RelativeAddress::new(before),
        "the tail's blocks take the front of the page it opened and the rest is free ({} of \
         {PAGE} at {}, file {before} -> {after})",
        extent.len().get(),
        extent.start().get()
    );
}

#[test]
fn deleted_chunk_index_is_freed_into_a_raw_manager() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_chunk_index_free.h5");
    let page = 4096u64;
    let mut b = FileBuilder::new();
    for name in ["drop", "keep"] {
        b.create_dataset(name)
            .with_data::<i32>(&(0..200).collect::<Vec<i32>>())
            .with_shape(&[200])
            .with_chunks(&[50]);
    }
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
    );
    b.write(&path).unwrap();

    {
        let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        s.delete(&ObjectPathBuf::parse("/drop").unwrap()).unwrap();
        s.commit().unwrap();
    }
    let live_raw_pages: Vec<u64> = {
        let f = crate::reader::File::open(&path).unwrap();
        let ds = f.dataset("keep").unwrap();
        let mut pages: Vec<u64> = ds
            .chunks()
            .unwrap()
            .iter()
            .filter(|c| c.storage_size() > 0)
            .flat_map(|c| {
                (c.address().get() / page)..=((c.address().get() + c.storage_size() - 1) / page)
            })
            .collect();
        pages.sort_unstable();
        pages.dedup();
        pages
    };
    assert!(!live_raw_pages.is_empty(), "expected live raw pages");

    let s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let sections = s
        .space
        .paged_sections()
        .unwrap()
        .expect("a paged file installs paged state");
    for &extent in sections.metadata() {
        for p in (extent.start().get() / page)..=((extent.end().get() - 1) / page) {
            assert!(
                !live_raw_pages.contains(&p),
                "metadata free section ({}, {}) sits in page {p}, which still holds live raw \
                 chunk data",
                extent.start().get(),
                extent.len().get()
            );
        }
    }
    let reclaimed: u64 = s
        .space
        .reusable_sections()
        .map(|extent| extent.len().get())
        .sum();
    assert!(reclaimed > 0, "the delete reclaimed nothing");
}

#[test]
fn failed_paged_commit_leaves_the_free_lists_untouched() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_failed_commit.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep")
        .with_data::<i32>(&(0..200).collect::<Vec<i32>>())
        .with_shape(&[200]);
    b.create_dataset("drop")
        .with_data::<i32>(&(0..200).collect::<Vec<i32>>())
        .with_shape(&[200]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let before = s.reusable_free_sections().unwrap();
    let good_ext = s.context.superblock().superblock_extension_address();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.delete(&ObjectPathBuf::parse("/drop").unwrap()).unwrap();
    let mut added = crate::type_builders::DatasetBuilder::new("");
    added.with_data::<i32>(&[1, 2, 3, 4]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/added").unwrap(), added)
        .unwrap();
    common::assert_unsupported(
        &s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );

    assert_eq!(
        s.reusable_free_sections().unwrap(),
        before,
        "a failed commit must not record still-live regions as free"
    );
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(good_ext);
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.delete(&ObjectPathBuf::parse("/drop").unwrap()).unwrap();
    s.commit()
        .expect("the session is usable after a failed commit");
    s.finalize_persist().unwrap();
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    let kept = f.dataset("keep").unwrap().read::<i32>().unwrap();
    assert_eq!(kept, (0..200).collect::<Vec<i32>>(), "keep survives intact");
    let freed: u64 = f.persisted_free_sections().unwrap().unwrap().free_bytes();
    let live_end = f.file_size();
    assert!(
        freed < live_end,
        "the recorded free space cannot cover the whole file"
    );
}

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr, 0)]
#[case::fsm_aggr_userblock(FileSpaceStrategy::FsmAggr, 512)]
#[case::page(FileSpaceStrategy::Page, 0)]
#[case::page_userblock(FileSpaceStrategy::Page, 4096)]
fn failed_persistent_commit_preserves_live_bytes_and_reusable_space(
    #[case] strategy: FileSpaceStrategy,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("failed_persisting_commit.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(userblock).unwrap());
    b.create_dataset("a").with_data::<i32>(&[1; 100]);
    b.create_dataset("b").with_data::<i32>(&[2; 400]);
    b.create_dataset("c").with_data::<i32>(&[3; 100]);
    b.with_file_space_settings(
        file_space::build_settings(strategy, |managed| managed.with_persistence(true))
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.delete(&ObjectPathBuf::parse("/b").unwrap()).unwrap();
    s.commit().unwrap();
    s.finalize_persist().unwrap();
    let eof = s.context.superblock().eof_address();
    let free = s.reusable_free_sections().unwrap();
    let live_bytes = |s: &WriteEngine| {
        let mut bytes = s
            .image()
            .read_exact_at(0, usize::try_from(eof.get()).unwrap())
            .unwrap();
        for section in free.sections() {
            let address: PhysicalAddress = section.address();
            let at = usize::try_from(address.get()).unwrap();
            bytes[at..at + usize::try_from(section.length().get()).unwrap()].fill(0);
        }
        bytes
    };
    let before = live_bytes(&s);
    let summary_before = s.reusable_space_stats().unwrap();

    let good_ext = s.context.superblock().superblock_extension_address();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.delete(&ObjectPathBuf::parse("/c").unwrap()).unwrap();
    let mut added = crate::type_builders::DatasetBuilder::new("");
    added.with_data::<i32>(&[1, 2, 3, 4]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/added").unwrap(), added)
        .unwrap();
    let err = s.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("an object does not use a version 2 object header")
        ),
        "{err:?}"
    );

    assert_eq!(s.context.superblock().eof_address(), eof);
    assert_eq!(s.reusable_free_sections().unwrap(), free);
    let summary_after = s.reusable_space_stats().unwrap();
    assert_eq!(summary_after.logical_size(), s.image.len());
    let sections = s.reusable_free_sections().unwrap();
    assert_eq!(
        summary_after.reusable_free_bytes(),
        summary_before.reusable_free_bytes()
    );
    test_util_hdf5::assert_free_sections_consistent!(&summary_after, &sections, PhysicalAddress);
    assert!(
        live_bytes(&s) == before,
        "the failed commit changed live bytes"
    );

    let mut superblock = s.context.superblock().clone();

    superblock.set_superblock_extension_address(good_ext);

    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.delete(&ObjectPathBuf::parse("/c").unwrap()).unwrap();
    s.commit().unwrap();
    drop(s);
    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(f.dataset("a").unwrap().read::<i32>().unwrap(), vec![1; 100]);
    assert_eq!(f.file_size(), std::fs::metadata(&path).unwrap().len());
}

#[test]
fn a_failed_commit_leaves_no_reusable_span_the_image_names() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("failed_commit_live_span.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("labels")
        .with_vlen_strings(&["seed-one", "seed-two"]);
    b.create_dataset("big").with_data::<u8>(&vec![0x5A; 40960]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.delete(&ObjectPathBuf::parse("/big").unwrap()).unwrap();
    s.commit().unwrap();

    let round_one = ["round-one-aaaa", "round-one-bbbb"];
    s.stage_dataset_write(&ObjectPathBuf::parse("/labels").unwrap(), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_vlen_strings(&round_one);
        db
    })
    .unwrap();
    s.commit().unwrap();
    let good_ext = s.context.superblock().superblock_extension_address();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/labels").unwrap(), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_vlen_strings(&["round-two-aaaa", "round-two-bbbb"]);
        db
    })
    .unwrap();
    common::assert_unsupported(
        &s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(good_ext);
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    for i in 0..4 {
        s.stage_created_dataset(&ObjectPathBuf::parse(&format!("/filler{i}")).unwrap(), {
            let mut db = crate::type_builders::DatasetBuilder::new("");
            db.with_vlen_strings(&["XXXXXXXXXXXXXXXXXXXX", "YYYYYYYYYYYYYYYYYYYY"]);
            db
        })
        .unwrap();
        s.commit().unwrap();
    }
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("labels").unwrap().read_string().unwrap(),
        round_one
    );
}

#[test]
fn a_commit_after_an_append_preserves_published_raw_page_tails() {
    const PAGE: u64 = 4096;
    const END: i32 = 1900;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("paged_interleave.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
    );
    b.create_dataset("d")
        .with_data::<i32>(&(0..64).collect::<Vec<i32>>())
        .with_shape(&[64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[64]);
    b.write(&p).unwrap();

    let mut engine = WriteEngine::open_with_locking(&p, FileLocking::Enabled).unwrap();
    let mut ab = AppendBuilder::new();
    ab.append::<i32>(&(64..END).collect::<Vec<_>>());
    engine
        .append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()), &ab)
        .unwrap();

    assert_eq!(
        engine.space.paged_tail_type(),
        Some(Some(PageType::Raw)),
        "the append must record that the tail page now holds raw data"
    );
    assert_eq!(
        engine.image.len() % PAGE,
        0,
        "ownership publication pads complete PAGE allocations"
    );

    let before = engine
        .space
        .paged_sections()
        .unwrap()
        .unwrap()
        .raw()
        .to_vec();
    assert!(
        !before.is_empty(),
        "the append must leave a reusable raw tail"
    );
    assert_eq!(
        before.iter().map(|extent| extent.len().get()).sum::<u64>(),
        512
    );

    engine
        .create_group(&ObjectPathBuf::parse("g").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let raw_free = engine
        .space
        .paged_sections()
        .unwrap()
        .expect("the file is paged")
        .raw()
        .to_vec();
    assert!(
        !raw_free.is_empty(),
        "the commit packed metadata into the raw page the append left open"
    );
    assert_eq!(raw_free, before);
    for extent in raw_free {
        assert_eq!(
            extent.end().get() % PAGE,
            0,
            "padding {}+{} does not reach a page boundary",
            extent.start().get(),
            extent.len().get()
        );
    }

    drop(engine);
    assert_eq!(
        crate::File::open(&p)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        (0..END).collect::<Vec<_>>()
    );
}

#[test]
fn inplace_appends_keep_new_index_allocations_in_metadata_pages() {
    const PAGE: u64 = 4096;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("paged_raw.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
    );
    b.create_dataset("d")
        .with_data::<i32>(&(0..64).collect::<Vec<i32>>())
        .with_shape(&[64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[64]);
    b.write(&p).unwrap();

    let mut engine = WriteEngine::open_with_locking(&p, FileLocking::Enabled).unwrap();
    let before = engine.image().len();
    let addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
        engine.opened_source().physical_view(),
        AccessMode::ReadWrite,
        engine.superblock(),
        &ObjectPath::parse("d").unwrap(),
    )
    .unwrap();
    let retained = engine
        .chunked_storage_spans(ObjectId::new(PhysicalAddress::new(addr)))
        .unwrap();
    let retained_index = engine
        .chunked_index_spans(ObjectId::new(PhysicalAddress::new(addr)))
        .unwrap();
    for range in [64..2000, 2000..4000] {
        let mut ab = AppendBuilder::new();
        ab.append::<i32>(&range.collect::<Vec<_>>());
        engine
            .append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()), &ab)
            .unwrap();
    }

    let meta_padding = engine
        .space
        .pending_padding(PageType::Meta)
        .expect("the file is paged");
    let raw_padding = engine
        .space
        .pending_padding(PageType::Raw)
        .expect("the file is paged");
    assert!(
        meta_padding.is_empty() && raw_padding.is_empty(),
        "published allocations leave pending padding: meta_pad={meta_padding:?} raw_pad={raw_padding:?}"
    );
    let spans = engine
        .chunked_storage_spans(ObjectId::new(PhysicalAddress::new(addr)))
        .expect("a chunked dataset has reclaimable spans");
    let fresh = spans
        .iter()
        .filter(|&&(range, _)| range.start().get() >= before)
        .count();
    assert!(
        fresh > 0,
        "the append allocated nothing above {before}, so the assertion above proves nothing"
    );
    let index = engine
        .chunked_index_spans(ObjectId::new(PhysicalAddress::new(addr)))
        .unwrap();
    for allocation in &retained_index {
        assert!(index.contains(allocation));
        assert!(
            spans.contains(
                retained
                    .iter()
                    .find(|(range, _)| range == allocation)
                    .unwrap()
            )
        );
    }
    let fresh_index: Vec<_> = index
        .iter()
        .filter(|range| !retained_index.contains(range))
        .collect();
    assert!(!fresh_index.is_empty());
    for allocation in fresh_index {
        assert!(spans.contains(&(*allocation, FreeClass::Page(PageType::Meta))));
        let start = allocation.start().get();
        let last = allocation.end().get() - 1;
        if allocation.length() < PAGE {
            assert_eq!(start / PAGE, last / PAGE);
        } else {
            assert_eq!(start % PAGE, 0);
        }
        for &(raw, _) in spans
            .iter()
            .filter(|(_, class)| *class == FreeClass::Page(PageType::Raw))
        {
            assert!(
                last / PAGE < raw.start().get() / PAGE
                    || (raw.end().get() - 1) / PAGE < start / PAGE
            );
        }
    }
    for &(allocation, class) in &spans {
        if !index.contains(&allocation) {
            assert_eq!(class, FreeClass::Page(PageType::Raw));
        }
        for free in engine.space.reusable_sections() {
            let start = engine
                .address_map()
                .to_physical(free.start())
                .unwrap()
                .get();
            assert!(
                allocation.end().get() <= start
                    || start + free.len().get() <= allocation.start().get()
            );
        }
    }
    drop(engine);
    let file = crate::File::open(&p).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..4000).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[test]
fn gather_page_size_matches_file_space_properties() {
    let dir = tempfile::tempdir().unwrap();
    let paged = dir.path().join("paged.h5");
    let plain = dir.path().join("plain.h5");
    common::gather_fixture(&paged, 1, true);
    common::gather_fixture(&plain, 1, false);

    let s = WriteEngine::open_with_locking(&paged, FileLocking::Enabled).unwrap();
    assert_eq!(
        s.gather_page_size(),
        16 * 1024,
        "a paged file merges within its own file-space page"
    );
    assert_ne!(
        16 * 1024,
        DEFAULT_GATHER_PAGE,
        "the fixture must not be built at the default, or the assertion above \
         holds for a session that ignores the file entirely"
    );
    drop(s);

    let s = WriteEngine::open_with_locking(&plain, FileLocking::Enabled).unwrap();
    assert_eq!(
        s.gather_page_size(),
        DEFAULT_GATHER_PAGE,
        "an unpaged file has no page size of its own"
    );
}

#[rstest]
#[case::metadata(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16)], &[], &[(1_024, 64)], &[FreeClass::Page(PageType::Meta)])]
#[case::raw(&[(Some(ManagerKind::PagedSmallRaw), 1_400, 16)], &[], &[(1_024, 64)], &[FreeClass::Page(PageType::Raw)])]
#[case::different_page(&[(Some(ManagerKind::PagedSmallMetadata), 1_912, 16)], &[], &[(1_024, 64)], &[FreeClass::Dead])]
#[case::unclassified(&[(None, 1_400, 16)], &[], &[(1_024, 64)], &[FreeClass::Dead])]
#[case::conflicting(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16), (Some(ManagerKind::PagedSmallRaw), 1_450, 16)], &[(960, 68)], &[(1_028, 40)], &[FreeClass::Dead])]
#[case::independent_disagreement(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16)], &[(960, 68)], &[(1_028, 40), (1_068, 40)], &[FreeClass::Dead, FreeClass::Dead])]
#[case::independent_agreement(&[(Some(ManagerKind::PagedSmallRaw), 1_400, 16)], &[(960, 68)], &[(1_028, 40), (1_068, 40)], &[FreeClass::Page(PageType::Raw), FreeClass::Page(PageType::Raw)])]
#[case::mixed_originals(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16), (Some(ManagerKind::PagedSmallRaw), 1_912, 16)], &[], &[(1_024, 28), (1_052, 82), (1_536, 64), (2_048, 32)], &[FreeClass::Page(PageType::Meta), FreeClass::Page(PageType::Meta), FreeClass::Page(PageType::Raw), FreeClass::Dead])]
#[case::whole_free_interiors(&[(Some(ManagerKind::PagedLargeGeneric), 1_024, 512)], &[], &[(1_100, 40)], &[FreeClass::Dead])]
#[case::partial_edges_agree(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16), (Some(ManagerKind::PagedSmallMetadata), 1_912, 16)], &[], &[(1_500, 100)], &[FreeClass::Page(PageType::Meta)])]
#[case::partial_edges_incomplete(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16)], &[], &[(1_500, 100)], &[FreeClass::Dead])]
#[case::partial_edges_disagree(&[(Some(ManagerKind::PagedSmallMetadata), 1_400, 16), (Some(ManagerKind::PagedSmallRaw), 1_912, 16)], &[], &[(1_500, 100)], &[FreeClass::Dead])]
fn chunk_index_classes_use_independent_snapshot_and_payload_facts(
    #[case] seeds: &[(Option<ManagerKind>, u64, u64)],
    #[case] data: &[(u64, u64)],
    #[case] index: &[(u64, u64)],
    #[case] classes: &[FreeClass],
    #[values(0, 512)] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("snapshot-index-classes.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_data::<i32>(&[1; 100]);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::MIN),
    );
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::MIN,
        seeds.iter().map(|&(kind, start, length)| {
            (
                kind,
                FreeExtent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap(),
            )
        }),
    )
    .unwrap();
    let before = engine
        .space
        .admitted_snapshot()
        .sections()
        .collect::<Vec<_>>();
    let shifted = |ranges: &[(u64, u64)]| {
        physical_ranges(
            &ranges
                .iter()
                .map(|&(start, length)| (userblock + start, length))
                .collect::<Vec<_>>(),
        )
    };
    let index = shifted(index);
    let expected: Vec<_> = index.iter().copied().zip(classes.iter().copied()).collect();
    let mut original = index.clone();
    original.reverse();
    let mut actual = Vec::new();
    engine.collect_chunk_index_free_spans(&shifted(data), original, FreeClass::Dead, &mut actual);
    assert_eq!(actual, expected);
    assert_eq!(
        engine
            .space
            .admitted_snapshot()
            .sections()
            .collect::<Vec<_>>(),
        before
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::few(16)]
#[case::many(4_096)]
fn canonical_index_classes_borrow_state_for_page_aligned_chunk_data(#[case] count: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("canonical-index-cost.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("d").with_data::<i32>(&[1; 100]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::MIN,
        (0..count).map(|page| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                FreeExtent::new(
                    RelativeAddress::new(1_400 + page * 512),
                    ByteLength::new(16),
                )
                .unwrap(),
            )
        }),
    )
    .unwrap();
    let index = physical_ranges(
        &(0..count)
            .map(|page| (1_024 + page * 512, 64))
            .collect::<Vec<_>>(),
    );
    let expected: Vec<_> = index
        .iter()
        .map(|&range| (range, FreeClass::Page(PageType::Meta)))
        .collect();
    let data = physical_ranges(
        &core::iter::once((512, 512))
            .chain((1..count).map(|page| ((1_u64 << 32) + page * 1_024, 512)))
            .collect::<Vec<_>>(),
    );
    let output = Vec::with_capacity(index.len());
    let (actual, costs) = allocation::measure(&format!("canonical_index_classes_{count}"), || {
        let mut output = output;
        engine.collect_chunk_index_free_spans(&data, index, FreeClass::Dead, &mut output);
        output
    });
    let (control, control_cost) =
        allocation::measure(&format!("canonical_index_control_{count}"), || {
            reclaim::ChunkDataBoundaries::new(&data, true)
        });
    assert!(control_cost.blocks > 0, "{control_cost:?}");
    assert!(
        control_cost.live_bytes >= 2 * count * size_of::<PhysicalAddress>() as u64,
        "{control_cost:?}"
    );
    assert!(control.abuts_index(&physical_ranges(&[(1_024, 8)]), |_| true));
    assert_eq!(actual, expected);
    assert_eq!(costs.blocks, 0, "{costs:?}");
    assert_eq!(costs.bytes, 0, "{costs:?}");
    assert_eq!(costs.peak_bytes, 0, "{costs:?}");
    assert_eq!(costs.live_bytes, 0, "{costs:?}");
}

#[test]
fn chunk_index_classes_follow_current_admitted_fragments() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("current-index-class.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("d").with_data::<i32>(&[1; 100]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let fragment = FreeExtent::new(RelativeAddress::new(1_400), ByteLength::new(16)).unwrap();
    engine.space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::MIN,
        [(Some(ManagerKind::PagedSmallMetadata), fragment)],
    )
    .unwrap();
    let original = physical_ranges(&[(1_024, 64)]);
    let mut before = Vec::new();
    engine.collect_chunk_index_free_spans(&[], original.clone(), FreeClass::Dead, &mut before);
    assert_eq!(before, [(original[0], FreeClass::Page(PageType::Meta))]);
    assert_eq!(
        engine
            .space
            .allocate(ByteLength::new(16), AllocationClass::Metadata),
        Some(fragment)
    );
    let mut after = Vec::new();
    engine.collect_chunk_index_free_spans(&[], original.clone(), FreeClass::Dead, &mut after);
    assert_eq!(after, [(original[0], FreeClass::Dead)]);
    assert_eq!(before, [(original[0], FreeClass::Page(PageType::Meta))]);
}

fn section_covers(sections: &[FreeExtent], required: AddressRange<RelativeAddress>) -> bool {
    sections
        .iter()
        .any(|extent| extent.range().contains(required))
}

fn write_dense_attribute_owner(path: &Path, huge_attrs: usize, strategy: FileSpaceStrategy) {
    let mut builder = FileBuilder::new();
    let group = builder.create_group("g");
    for i in 0..12 {
        group.set_attr(&format!("a{i}"), AttrValue::I64(i));
    }
    for i in 0..huge_attrs {
        group.set_attr(
            &format!("huge{i}"),
            AttrValue::AsciiString("y".repeat(70_000)),
        );
    }
    builder
        .create_dataset("keep")
        .with_data::<i32>(&(0..1024).collect::<Vec<_>>());
    let settings = file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(0)
    });
    builder.with_file_space_settings(if strategy == FileSpaceStrategy::Page {
        settings.with_page_size(FileSpacePageSize::try_from(DENSE_ATTRIBUTE_PAGE_SIZE).unwrap())
    } else {
        settings
    });
    builder.write(path).unwrap();
}

struct DenseAttributeOwner {
    addr: u64,
    header_spans: Vec<FileRange>,
    storage: Vec<(FileRange, FreeClass)>,
}

fn dense_attribute_owner(session: &WriteEngine, object: &ObjectPathBuf) -> DenseAttributeOwner {
    let addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
        session.opened_source().physical_view(),
        AccessMode::ReadWrite,
        session.superblock(),
        &object.as_path(),
    )
    .unwrap();
    let header_spans = session.oh_chunk_spans(PhysicalAddress::new(addr)).unwrap();
    let mut storage = session
        .dense_attribute_storage_spans(&header_region(session, addr), &header_spans)
        .expect("the dense attribute storage is structurally complete");
    storage.sort_unstable_by_key(|&(range, _)| range.start());
    DenseAttributeOwner {
        addr,
        header_spans,
        storage,
    }
}

fn header_region(session: &WriteEngine, addr: u64) -> OhRegion {
    WriteEngine::gather_oh_messages(
        &session.image(),
        PhysicalAddress::new(addr),
        session.address_map(),
        crate::file_writer::WIDTHS,
    )
    .unwrap()
}

fn attribute_heap_address(session: &WriteEngine, addr: u64) -> u64 {
    let info = edit::attributes::find_attribute_info(&header_region(session, addr))
        .unwrap()
        .expect("a dense object has Attribute Info")
        .2;
    session
        .address_map()
        .to_physical(
            info.fractal_heap_address()
                .expect("the heap address is defined"),
        )
        .unwrap()
        .get()
}

fn reusable_covers(session: &WriteEngine, range: FileRange) -> bool {
    let required = stored_range(session, range);
    session
        .space
        .reusable_sections()
        .any(|extent| extent.range().contains(required))
}

fn reusable_overlaps(session: &WriteEngine, range: FileRange) -> bool {
    let required = stored_range(session, range);
    session
        .space
        .reusable_sections()
        .any(|extent| extent.range().overlaps(required))
}

fn stored_range(session: &WriteEngine, range: FileRange) -> AddressRange<RelativeAddress> {
    AddressRange::new(
        session.address_map().to_stored(range.start()).unwrap(),
        range.length(),
    )
    .unwrap()
}

/// Returns whether each page intersection is free metadata or part of a whole free raw page.
fn freed_as_metadata(sections: &PagedSections, required: AddressRange<RelativeAddress>) -> bool {
    if required.is_empty() {
        return true;
    }
    let page_size = DENSE_ATTRIBUTE_PAGE_SIZE;
    let first = required.start().get() / page_size;
    let last = required.end().checked_sub(1).unwrap().get() / page_size;
    (first..=last).all(|index| {
        let page = AddressRange::new(
            RelativeAddress::new(index.checked_mul(page_size).unwrap()),
            page_size,
        )
        .unwrap();
        let intersection = required.intersection(page).unwrap();
        section_covers(sections.metadata(), intersection) || section_covers(sections.raw(), page)
    })
}

const DENSE_ATTRIBUTE_PAGE_SIZE: u64 = 4096;

/// Writes a zero-filled userblock before the file contents and updates its base and EOF addresses.
fn prepend_userblock(path: &Path, len: u64) {
    let original = std::fs::read(path).unwrap();
    let mut superblock = hdf5_pure_metadata::__private::superblock::read(original.as_slice())
        .unwrap()
        .superblock;
    superblock.set_base_address(BaseAddress::new(len));
    superblock.set_eof_address(EofAddress::new(superblock.eof_address().get() + len));
    let rewritten = format::write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    let prefix = usize::try_from(len).unwrap();
    let mut bytes = vec![0; prefix];
    bytes.extend_from_slice(&original);
    bytes[prefix..prefix + rewritten.len()].copy_from_slice(&rewritten);
    std::fs::write(path, bytes).unwrap();
}

/// Damage applied to a dense attribute heap before reclamation.
#[derive(Clone, Copy, Debug)]
enum HeapDamage {
    /// A direct block whose recorded owner differs from its heap header.
    DirectBlockOwner,
    /// A free-space manager address at the end of the file.
    FreeSpaceManager,
    /// A declared deflate pipeline with raw bytes in the root direct block.
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    UnencodedFilteredBlock,
}

struct RejectedHeapOwner {
    header_spans: Vec<FileRange>,
    index: Vec<(FileRange, FreeClass)>,
    heap: FractalHeapStorage,
}

/// Writes and damages a dense attribute owner, returning its original storage allocations.
fn write_rejected_heap_owner(
    path: &Path,
    object: &ObjectPathBuf,
    damage: HeapDamage,
) -> RejectedHeapOwner {
    write_dense_attribute_owner(path, 0, FileSpaceStrategy::FsmAggr);
    let (addr, header_spans, storage, heap_address, heap) = {
        let session = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
        let DenseAttributeOwner {
            addr,
            header_spans,
            storage,
        } = dense_attribute_owner(&session, object);
        let heap_address = attribute_heap_address(&session, addr);
        let heap = hdf5_pure_metadata::__private::fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &session.opened_source().physical_view().stored(),
            RelativeAddress::new(heap_address),
            crate::file_writer::WIDTHS,
        )
        .unwrap();
        (addr, header_spans, storage, heap_address, heap)
    };

    let mut bytes = std::fs::read(path).unwrap();
    let heap_at = usize::try_from(heap_address).unwrap();
    let mut header =
        FractalHeapHeader::parse_at(&bytes, heap_at, crate::file_writer::WIDTHS).unwrap();
    let rejections = match damage {
        HeapDamage::DirectBlockOwner => {
            assert_eq!(header.current_rows_in_root_indirect_block, 0);
            let owner_at = usize::try_from(header.root_block_address.get()).unwrap()
                + DIRECT_BLOCK_HEAP_ADDRESS_AT;
            bytes[owner_at..owner_at + usize::from(OFFSET_SIZE)]
                .copy_from_slice(&(heap_address + 1).to_le_bytes());
            vec![FractalHeapStorageError::Format(
                FormatError::InvalidFractalHeapBlockOwner {
                    expected: heap_address,
                    actual: heap_address + 1,
                },
            )]
        }
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        HeapDamage::UnencodedFilteredBlock => {
            filter_attribute_heap(&mut bytes, 0, heap_address, false);
            crate::test_data::DEFLATE_HEADER_ERRORS
                .map(|reason| {
                    FractalHeapStorageError::Format(FormatError::FilterError(reason.into()))
                })
                .to_vec()
        }
        HeapDamage::FreeSpaceManager => {
            header.managed_block_free_space_manager_address =
                RelativeAddress::new(u64::try_from(bytes.len()).unwrap());
            let encoded = header
                .serialize(OffsetWidth::Eight, LengthWidth::Eight)
                .unwrap();
            bytes[heap_at..heap_at + encoded.len()].copy_from_slice(&encoded);
            vec![FractalHeapStorageError::Format(
                FormatError::UnexpectedSourceEof {
                    expected: bytes.len().to_u64()
                        + format::free_space_manager_header_len(
                            FormatWidths::from_sizes(OFFSET_SIZE, LENGTH_SIZE).unwrap(),
                        ),
                    available: bytes.len().to_u64(),
                },
            )]
        }
    };
    let err = hdf5_pure_metadata::__private::fractal_heap_storage::collect_fractal_heap_storage_from_source(
        &source::stored_view(
            &BytesSource::new(bytes.as_slice()),
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
        RelativeAddress::new(heap_address),
        crate::file_writer::WIDTHS,
    )
    .unwrap_err();
    assert!(rejections.contains(&err), "{err:?}");
    std::fs::write(path, bytes).unwrap();

    let session = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    let index: Vec<(FileRange, FreeClass)> = storage
        .into_iter()
        .filter(|&(range, _)| {
            heap.allocations().iter().all(|(extent, _)| {
                (extent.start(), extent.length().get())
                    != (
                        session.address_map().to_stored(range.start()).unwrap(),
                        range.length(),
                    )
            })
        })
        .collect();
    assert_eq!(
        session.dense_attribute_storage_spans(&header_region(&session, addr), &header_spans),
        Some(index.clone())
    );
    RejectedHeapOwner {
        header_spans,
        index,
        heap,
    }
}

/// The offset of the Heap Header Address in a version 0 fractal heap direct block.
///
/// The address follows the signature and version in "Fractal Heap" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
const DIRECT_BLOCK_HEAP_ADDRESS_AT: usize = fractal_heap::DIRECT_BLOCK_SIGNATURE.len() + 1;

/// Adds a deflate pipeline and moves the root direct block after the expanded heap header.
///
/// With `encode`, the block is compressed. Otherwise, its first [`UNENCODED_BLOCK_LEN`]
/// bytes are copied without encoding. `base` is the userblock length. Returns the absolute
/// positions and lengths of the rewritten heap header and root block.
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn filter_attribute_heap(
    bytes: &mut [u8],
    base: u64,
    heap_address: u64,
    encode: bool,
) -> Vec<(u64, u64)> {
    let heap_at = usize::try_from(heap_address).unwrap();
    let header = FractalHeapHeader::parse_at(bytes, heap_at, crate::file_writer::WIDTHS).unwrap();
    assert_eq!(header.current_rows_in_root_indirect_block, 0);
    let root_at = usize::try_from(header.root_block_address.get() + base).unwrap();
    let block_len = usize::try_from(header.starting_block_size).unwrap();
    let block = bytes[root_at..root_at + block_len].to_vec();
    let pipeline = crate::test_data::deflate_pipeline();
    let encoded = if encode {
        crate::test_data::encode_block(&block, &pipeline)
    } else {
        block[..UNENCODED_BLOCK_LEN].to_vec()
    };
    let pipeline = pipeline.to_bytes();
    let filtered_header = |root: u64| {
        let unfiltered = FractalHeapHeader {
            root_block_address: RelativeAddress::new(root),
            ..header.clone()
        }
        .serialize(OffsetWidth::Eight, LengthWidth::Eight)
        .unwrap();
        fractal_heap::with_filtering(
            &unfiltered,
            Widths::EIGHT,
            u64::try_from(encoded.len()).unwrap(),
            0,
            &pipeline,
        )
    };
    let header_len = filtered_header(header.root_block_address.get()).len();
    let filtered_root = heap_at + header_len;
    assert!(filtered_root + encoded.len() <= root_at + block_len);
    let filtered = filtered_header(u64::try_from(filtered_root).unwrap() - base);
    bytes[heap_at..heap_at + header_len].copy_from_slice(&filtered);
    bytes[filtered_root..filtered_root + encoded.len()].copy_from_slice(&encoded);
    vec![
        (heap_address, u64::try_from(header_len).unwrap()),
        (
            u64::try_from(filtered_root).unwrap(),
            u64::try_from(encoded.len()).unwrap(),
        ),
    ]
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
const UNENCODED_BLOCK_LEN: usize = 64;

fn index_abuts_ranges(data: &[(u64, u64)], index: &[(u64, u64)]) -> bool {
    let data = physical_ranges(data);
    reclaim::ChunkDataBoundaries::new(&data, index.len() > 1)
        .abuts_index(&physical_ranges(index), |_| true)
}

fn physical_ranges(bounds: &[(u64, u64)]) -> Vec<FileRange> {
    bounds
        .iter()
        .map(|&(start, length)| FileRange::new(PhysicalAddress::new(start), length).unwrap())
        .collect()
}

impl WriteEngine {
    fn clear_page_class_facts(&mut self) {
        if let Some(page_size) = self.space.page_size() {
            self.space = SessionSpace::from_strategy(
                Some(FileSpaceStrategy::Page),
                ByteLength::new(1),
                page_size,
            );
        }
    }
}

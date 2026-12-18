//! Editing fixtures and storage-ownership assertions for private tests.

use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FloatingPointType;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::{self as format, DecodePrefix};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapAllocation;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_space::__private::Extent as FreeExtent;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::PageType;
use test_util::disk_log::DiskOp;
use test_util::object_header::v2;
use test_util::object_header::v2::HeaderFlags;
use test_util::object_header::{Message, MessageFlags as FixtureFlags, MessageType as FixtureType};
use test_util_hdf5::file_space;

use crate::ContiguousStorage;
use crate::FileBuilder;
use crate::FileLocking;
use crate::Layout;
use crate::PersistedFreeSpacePolicy;
use crate::edit::SpaceOwnership;
use crate::edit::WriteEngine;
use crate::edit::append::{AppendBuilder, AppendTarget};
use crate::edit::object_header;
use crate::edit::reclaim;
use crate::edit::reclaim::ObjectStorageKind;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_writer::OFFSET_WIDTH;
use crate::free_space_manager;
use crate::free_space_manager::EncodedManager;
use crate::image::CountingImage;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPath;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::source::OriginalSource;
use crate::source::PhysicalView;
use crate::source::Source;
use crate::source::SourceReader;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};

/// Builds independent record bytes with empty flags and a tracked creation index of zero.
///
/// # Panics
///
/// Panics if the message type or body length exceeds the limits of [`fixture_record`].
pub(in crate::edit) fn fixture_message(
    layout: format::MessageRecordLayout,
    message_type: MessageType,
    body: &[u8],
) -> Vec<u8> {
    fixture_record(layout, message_type, MessageFlags::NONE, 0, body)
}

/// Builds independent record bytes at the selected layout, including the supplied flags.
///
/// # Panics
///
/// Panics if the message type exceeds [`u8::MAX`] or the body length exceeds [`u16::MAX`].
pub(in crate::edit) fn fixture_record(
    layout: format::MessageRecordLayout,
    message_type: MessageType,
    flags: MessageFlags,
    creation_index: u16,
    body: &[u8],
) -> Vec<u8> {
    let header_flags = if layout.tracks_creation_order() {
        HeaderFlags::TRACKS_CREATION_ORDER
    } else {
        HeaderFlags::default()
    };
    v2::message_record(
        &Message::new(FixtureType(message_type.to_u16()), body)
            .with_flags(FixtureFlags(flags.get()))
            .with_creation_order(creation_index),
        header_flags,
    )
}

impl object_header::OhRegion {
    /// Appends an independent fixture record in this region's layout.
    ///
    /// # Panics
    ///
    /// Panics if the message type or body length exceeds the limits of [`fixture_record`].
    pub(in crate::edit) fn push_fixture_message(&mut self, message_type: MessageType, body: &[u8]) {
        self.push_bytes(&fixture_message(self.layout(), message_type, body));
    }
}

/// Decodes emitted manager sections in stored-address order and sums the used bytes.
///
/// # Panics
/// Panics if a header or section list does not parse or disagrees with its allocation.
pub(super) fn decode_manager_sections(
    blocks: &[EncodedManager],
    widths: FormatWidths,
) -> (Vec<FreeExtent>, u64) {
    let mut sections = Vec::new();
    let mut used = 0;
    for block in blocks {
        let header = format::FreeSpaceManagerHeader::parse(widths, block.header()).unwrap();
        assert_eq!(header.section_list_addr(), block.section_list_address);
        assert_eq!(
            header.section_list_allocated(),
            block.section_list().len() as u64
        );
        let decoded =
            format::parse_section_info(widths, block.section_list(), block.header_address, &header)
                .unwrap();
        assert_eq!(decoded.len() as u64, header.total_sections());
        sections.extend(
            decoded.into_iter().map(|section| {
                FreeExtent::new(section.addr, ByteLength::new(section.size)).unwrap()
            }),
        );
        used += block.header().len() as u64 + header.section_list_used();
    }
    sections.sort_unstable_by_key(|section| section.start());
    (sections, used)
}

/// Creates, appends, and reopens finite datasets beside variable-length datasets and attributes.
///
/// Checks recorded widths, unchanged heap bytes, values, and a complete set of reachable
/// collections. Reusable space must be disjoint from every original heap collection. Returns
/// after releasing all file handles for independent observations.
pub(in crate::edit) fn append_with_variable_length_siblings(
    path: &Path,
    widths: FormatWidths,
    strategy: FileSpaceStrategy,
) {
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(widths.offsets)
        .with_length_width(widths.lengths)
        .with_file_space_settings(
            file_space::build_settings(strategy, |managed| {
                managed.with_persistence(true).with_threshold(1)
            })
            .with_page_size(FileSpacePageSize::try_from(512).unwrap()),
        );
    let labels = vec!["alpha".to_string(), String::new(), "ζ".to_string()];
    builder.set_attr("labels", AttrValue::VarLenStringArray(labels.clone()));
    for value in 0..9 {
        builder.set_attr(&format!("number_{value}"), AttrValue::I32(value));
    }
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["alpha", "", "ζ"]);
    builder
        .create_dataset("series")
        .with_data::<i32>(&[0, 1, 2, 3])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(16).unwrap()])
        .set_attr("labels", AttrValue::VarLenStringArray(labels.clone()));
    builder
        .create_dataset("single")
        .with_data::<i32>(&[1])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(4).unwrap()]);
    builder.write(path).unwrap();
    let original = std::fs::read(path).unwrap();
    let heap_ranges = test_util::global_heap::collection_ranges(
        &original,
        test_util::widths::Widths {
            offset: usize::from(widths.offsets.get()),
            length: usize::from(widths.lengths.get()),
        },
    );
    assert!(!heap_ranges.is_empty());
    let expected_collections = heap_ranges.iter().map(|range| range.start).collect();
    for iteration in 0..3 {
        let file = File::open_rw(path).unwrap();
        let start = 4 + iteration * 4;
        file.dataset("series")
            .unwrap()
            .append(&(start..start + 4).collect::<Vec<i32>>())
            .unwrap();
        file.dataset("single")
            .unwrap()
            .append(&[iteration + 2])
            .unwrap();
        file.commit().unwrap();
        assert_eq!(
            file.dataset("series").unwrap().read::<i32>().unwrap(),
            (0..start + 4).collect::<Vec<i32>>()
        );
        assert_eq!(
            file.dataset("single").unwrap().read::<i32>().unwrap(),
            (1..iteration + 3).collect::<Vec<i32>>()
        );
        assert_eq!(
            file.dataset("strings").unwrap().read_string().unwrap(),
            labels
        );
        assert_eq!(
            file.root().attrs().unwrap().remove("labels").unwrap(),
            AttrValue::VarLenStringArray(labels.clone())
        );
        assert_eq!(
            file.dataset("series")
                .unwrap()
                .attrs()
                .unwrap()
                .remove("labels")
                .unwrap(),
            AttrValue::VarLenStringArray(labels.clone())
        );
        file.close().unwrap();
        let current = std::fs::read(path).unwrap();
        assert_eq!(
            &current[9..11],
            &[widths.offsets.get(), widths.lengths.get()]
        );
        for range in &heap_ranges {
            let start = usize::try_from(range.start).unwrap();
            let end = usize::try_from(range.end).unwrap();
            assert_eq!(&current[start..end], &original[start..end]);
        }
        let engine = open_engine(path);
        let live = engine.global_heap_liveness().unwrap();
        assert!(live.analysis_complete);
        assert_eq!(live.referenced_collections, expected_collections);
        let reusable = engine.storage_snapshot();
        for free in reusable.reusable_free_space {
            assert!(
                heap_ranges
                    .iter()
                    .all(|heap| free.0 + free.1 <= heap.start || heap.end <= free.0)
            );
        }
        drop(engine);
    }
}

impl SpaceOwnership {
    /// Asserts complete classification of every byte in the file.
    ///
    /// # Panics
    ///
    /// Panics if the analysis is incomplete, any byte is unclassified, trailing slack is present,
    /// the physical and logical file lengths differ, or the extents do not partition the file
    /// into nonempty ranges.
    pub(crate) fn assert_exact(&self) {
        self.assert_classified(&[]);
    }

    /// Asserts that the ownership categories partition the file with the expected unclassified
    /// extents.
    ///
    /// # Panics
    ///
    /// Panics if the analysis is incomplete, the unclassified extents differ, trailing slack is
    /// present, the physical and logical file lengths differ, or the extents do not partition the
    /// file into nonempty ranges.
    pub(crate) fn assert_classified(&self, expected_unclassified: &[(u64, u64)]) {
        let Self {
            physical_size,
            logical_size,
            userblock_space,
            live_raw_space,
            live_metadata_space,
            free_space_manager_space,
            reusable_free_space,
            unclassified_space,
            trailing_slack_space,
        } = self;
        assert_eq!(unclassified_space, expected_unclassified);
        assert_eq!(trailing_slack_space, &[]);
        assert_eq!(physical_size, logical_size);
        let mut extents = userblock_space
            .iter()
            .chain(live_raw_space)
            .chain(live_metadata_space)
            .chain(free_space_manager_space)
            .chain(reusable_free_space)
            .chain(unclassified_space)
            .chain(trailing_slack_space)
            .copied()
            .collect::<Vec<_>>();
        extents.sort_unstable();
        let mut end = 0;
        for (start, len) in extents {
            assert!(len > 0, "empty ownership extent at {start}");
            assert_eq!(start, end, "ownership partition has a gap or overlap");
            end = start.checked_add(len).unwrap();
            assert!(
                end <= *physical_size,
                "ownership extent exceeds physical EOF"
            );
        }
        assert_eq!(
            end, *physical_size,
            "ownership partition must cover the file"
        );
    }
}

/// Opens a writable fixture with metadata caching disabled.
///
/// # Panics
///
/// Panics if the fixture cannot be opened for editing.
pub(super) fn open_engine(path: &Path) -> WriteEngine {
    WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap()
}

/// Opens an engine without metadata caching and counts image reads.
pub(in crate::edit) fn open_counted_engine(path: &Path) -> (WriteEngine, Arc<AtomicU64>) {
    open_counted_engine_with_bytes(path, Arc::default())
}

/// Opens a fixture with read-byte accounting and requests [`FileLocking::Enabled`].
///
/// Adds requested image-read lengths to `bytes`, including failed requests. Returns the engine
/// and its shared read-call counter. Disables metadata caching and counts reads during opening.
///
/// # Panics
///
/// Panics if the fixture cannot be opened for editing.
pub(in crate::edit) fn open_counted_engine_with_bytes(
    path: &Path,
    bytes: Arc<AtomicU64>,
) -> (WriteEngine, Arc<AtomicU64>) {
    let calls = Arc::new(AtomicU64::new(0));
    let engine = WriteEngine::open_imaged(path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(
            CountingImage::new(
                WriteEngine::handle_image(handle, len, MetadataCacheConfig::disabled()),
                bytes,
                Arc::default(),
            )
            .with_read_calls(Arc::clone(&calls)),
        ))
    })
    .unwrap();
    (engine, calls)
}

/// Opens a fixture without metadata caching and records requested image-read ranges.
///
/// Records reads during opening and requests [`FileLocking::Enabled`].
///
/// # Panics
///
/// Panics if the fixture cannot be opened for editing.
pub(crate) fn open_observed_engine(path: &Path, reads: Arc<Mutex<Vec<FileRange>>>) -> WriteEngine {
    let mut session = WriteEngine::open_imaged(path, FileLocking::Enabled, |handle, len| {
        let image = WriteEngine::handle_image(handle, len, MetadataCacheConfig::disabled());
        Ok(Box::new(
            CountingImage::new(image, Arc::default(), Arc::default()).with_read_ranges(reads),
        ))
    })
    .unwrap();
    session.batched_appends = true;
    session
}

/// Deletes `g` after checking its reclaim plan against its subtree's allocations.
///
/// Requires twelve contiguous child datasets and twelve huge link objects.
/// Reopens the committed file to check that `g` is absent.
///
/// # Panics
///
/// Panics if metadata cannot be read, storage accounting or the reclaim plan differs,
/// deletion or commit fails, or `g` remains accessible.
pub(in crate::edit) fn assert_huge_subtree_reclaimed(path: &Path) {
    let reader = crate::reader::File::open(path).unwrap();
    let link_names = reader.group("g").unwrap().datasets().unwrap();
    assert_eq!(link_names.len(), 12);
    let data_blocks: Vec<(FileRange, FreeClass)> = link_names
        .iter()
        .map(|link_name| {
            let crate::Layout::Contiguous {
                storage: ContiguousStorage::Allocated(data_addr),
                size,
            } = reader
                .dataset(&format!("g/{link_name}"))
                .unwrap()
                .layout()
                .unwrap()
            else {
                panic!("the child {link_name:?} stores its data contiguously");
            };
            (
                FileRange::new(data_addr, size).unwrap(),
                FreeClass::Page(PageType::Raw),
            )
        })
        .collect();
    drop(reader);

    let object = ObjectPathBuf::parse("/g");
    let mut session = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    let resolve = |object_path: &ObjectPathBuf| {
        hdf5_pure_metadata::__private::group::v2::resolve_path_any(
            session.opened_source().physical_view(),
            AccessMode::ReadWrite,
            session.superblock(),
            &object_path.as_path(),
        )
        .unwrap()
    };
    let addr = resolve(&object);
    let header_spans = session.oh_chunk_spans(PhysicalAddress::new(addr)).unwrap();
    let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
        &SourceReader::new(&session.image()),
        AccessMode::ReadWrite,
        addr,
        session.widths(),
        BaseAddress::ZERO,
    )
    .unwrap();
    let link_info = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::LINK_INFO)
        .map(|(_, body)| {
            body.decode::<LinkInfoMessage>(OFFSET_WIDTH)
                .unwrap()
                .into_value()
        })
        .expect("a dense group has a Link Info message");
    let heap_address = link_info
        .fractal_heap_address()
        .expect("a dense group's Link Info message stores its heap");
    let link_storage = session
        .dense_group_storage_spans(&header_spans, None, &link_info)
        .expect("the dense link storage is structurally complete");
    session.assert_ownership_covers_storage(&link_storage, false);
    let heap = hdf5_pure_metadata::__private::fractal_heap_storage::collect_fractal_heap_storage_from_source(
        &session.opened_source().physical_view().stored(),
        heap_address,
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    assert_eq!(
        heap.allocations()
            .iter()
            .filter(|(_, kind)| *kind == FractalHeapAllocation::HugeObject)
            .count(),
        12
    );
    for &(extent, kind) in heap.allocations() {
        let span = (
            FileRange::new(
                session.address_map().to_physical(extent.start()).unwrap(),
                extent.length().get(),
            )
            .unwrap(),
            FreeClass::Page(reclaim::fractal_heap_allocation_class(kind).into()),
        );
        assert!(
            link_storage.contains(&span),
            "{span:?} is not in {link_storage:?}"
        );
    }

    let mut own_storage = Vec::new();
    assert_eq!(
        session.collect_object_storage(ObjectId::new(PhysicalAddress::new(addr)), &mut own_storage),
        Some(ObjectStorageKind::Group)
    );
    let mut expected_own = reclaim::meta_spans(header_spans.clone())
        .chain(link_storage.iter().copied())
        .collect::<Vec<_>>();
    expected_own.sort_unstable_by_key(|&(range, _)| range.start());
    own_storage.sort_unstable_by_key(|&(range, _)| range.start());
    assert_eq!(own_storage, expected_own);
    assert!(data_blocks.iter().all(|block| !own_storage.contains(block)));

    let mut expected: Vec<(FileRange, FreeClass)> = reclaim::meta_spans(header_spans)
        .chain(link_storage)
        .chain(data_blocks)
        .chain(link_names.iter().flat_map(|link_name| {
            let child = resolve(&ObjectPathBuf::parse(&format!("/g/{link_name}")));
            reclaim::meta_spans(session.oh_chunk_spans(PhysicalAddress::new(child)).unwrap())
        }))
        .collect();
    expected.sort_unstable_by_key(|&(range, _)| range.start());
    let incoming = session.count_incoming_hard_links().unwrap();
    let mut planned = Vec::new();
    incoming.collect_free_spans(ObjectId::new(PhysicalAddress::new(addr)), 0, &mut planned);
    planned.sort_unstable_by_key(|&(range, _)| range.start());
    assert_eq!(planned, expected);

    session.delete(&object).unwrap();
    session.commit().unwrap();
    drop(session);
    let err = crate::reader::File::open(path)
        .unwrap()
        .group("g")
        .unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound for g, got {err:?}");
    };
    assert_eq!(missing, "g");
}

impl WriteEngine {
    /// Appends test values to a named dataset through the in-place writer.
    pub(super) fn append_inplace_i32(
        &mut self,
        dataset: &str,
        values: &[i32],
    ) -> Result<(), Error> {
        let mut append = AppendBuilder::new();
        append.append::<i32>(values);
        self.append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse(dataset)), &append)
    }

    /// Reads the complete file through the editing session's retained backing store.
    ///
    /// Pending writes remain buffered, and any session lock remains held.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the length exceeds [`usize::MAX`], or the image error if
    /// reading the length or bytes fails.
    pub(crate) fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        self.image.disk_bytes()
    }

    /// Reads a source subtree from `source` and stages its copy at `dst`.
    ///
    /// Prepares the subtree through [`prepare_copy_from`](Self::prepare_copy_from) before returning
    /// and stages it with [`stage_copy_from`](Self::stage_copy_from) for the next
    /// [`commit`](Self::commit).
    ///
    /// # Errors
    ///
    /// Returns any preparation or staging error from [`prepare_copy_from`](Self::prepare_copy_from)
    /// or [`stage_copy_from`](Self::stage_copy_from).
    pub(crate) fn copy_from(
        &mut self,
        source: &File,
        src: &ObjectPathBuf,
        dst: &ObjectPathBuf,
    ) -> Result<(), Error> {
        let destination_widths = self.context.widths();
        let tree = source.with_opened_source_and_superblock(|opened, superblock| {
            Self::prepare_copy_from(
                destination_widths,
                opened,
                superblock,
                source.access_mode(),
                src,
                dst,
            )
        })?;
        self.stage_copy_from(dst.clone(), tree)
    }

    /// Asserts complete ownership analysis and coverage of every selected allocation.
    ///
    /// With `metadata`, coverage must come entirely from live metadata. Otherwise, both live
    /// metadata and raw storage count toward coverage.
    ///
    /// # Panics
    ///
    /// Panics if analysis fails, is incomplete, or the required storage classes do not cover
    /// every selected byte.
    pub(in crate::edit) fn assert_ownership_covers_storage(
        &self,
        storage: &[(FileRange, FreeClass)],
        metadata: bool,
    ) {
        let owned = self.storage_snapshot();
        for &(range, _) in storage {
            let at = range.start().get();
            let len = range.length();
            let covered =
                test_util::range::covered_len(&owned.live_metadata_space, &(at..at + len));
            let raw = if metadata {
                0
            } else {
                test_util::range::covered_len(&owned.live_raw_space, &(at..at + len))
            };
            assert_eq!(
                covered + raw,
                len,
                "heap storage {at}..{} must be classified",
                at + len
            );
        }
    }
}

/// Checks rollback of writes through two aliases of one data block.
///
/// Uses an invalid extension address to provoke [`Error::EditUnsupported`].
/// Both aliases must retain their original `[1, 2, 3]` values after reopen.
/// With unbuffered writes, also checks disk-write order and newest-first undo.
///
/// # Panics
///
/// Panics if setup or reading fails, or rollback observations differ.
pub(in crate::edit) fn assert_hard_link_undo(path: &Path, buffering: WriteBuffering) {
    let opened = File::open(path).unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(data_address),
        size: 12,
    } = opened.dataset("aa").unwrap().layout().unwrap()
    else {
        panic!("expected allocated three-element storage")
    };
    drop(opened);
    let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    s.set_write_buffering(buffering).unwrap();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    for (name, data) in [("/aa", [9, 9, 9]), ("/bb", [8, 8, 8])] {
        s.stage_dataset_write(&ObjectPathBuf::parse(name), {
            let mut db = crate::type_builders::DatasetBuilder::new("");
            db.with_data::<i32>(&data);
            db
        })
        .unwrap();
    }
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    test_util::disk_log::start();
    let error = s.commit().unwrap_err();
    let operations = test_util::disk_log::take();
    let Error::EditUnsupported(reason) = error else {
        panic!("expected unsupported extension header, got {error:?}");
    };
    assert_eq!(reason, "an object does not use a version 2 object header");
    if buffering == WriteBuffering::Unbuffered {
        let writes = operations
            .into_iter()
            .filter_map(|operation| match operation {
                DiskOp::Write { offset, bytes } if offset == data_address.get() => Some(bytes),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            writes,
            [
                [9i32; 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
                [8i32; 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
                [9i32; 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
                [1i32, 2, 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>()
            ]
        );
    }
    drop(s);

    let f = crate::reader::File::open(path).unwrap();
    assert_eq!(
        f.dataset("aa").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3],
        "the block both links share must hold the value it held before"
    );
    assert_eq!(
        f.dataset("bb").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

/// Returns persisted sub-page fragments after checking that allocations cannot reuse them.
///
/// Requires 512-byte pages and a populated generic-large manager. Checks that
/// each fragment is unclassified and absent from reusable sections under `policy`.
///
/// # Panics
///
/// Panics if metadata cannot be read, the layout premise differs, or a fragment
/// is classified or reusable.
pub(in crate::edit) fn assert_generic_large_sections(
    path: &Path,
    policy: PersistedFreeSpacePolicy,
) -> Vec<(u64, u64)> {
    const PAGE: u64 = 512;
    let opened = crate::reader::File::open(path).unwrap();
    let info = opened
        .file_space_info()
        .unwrap()
        .expect("a persisting file");
    drop(opened);
    assert_eq!(info.page_size().unwrap().get(), PAGE);
    let bytes = std::fs::read(path).unwrap();
    let slot6 = info.manager_addrs()[6];
    assert_ne!(
        slot6,
        DecodedRelativeAddress::Undefined,
        "the large manager is populated"
    );
    let (sections, _) = free_space_manager::read_persisted_sections(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(
                crate::file_writer::WIDTHS,
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        ),
        &[slot6],
    )
    .unwrap();
    let fragments: Vec<(u64, u64)> = sections
        .iter()
        .map(|s| (s.addr.get(), s.size))
        .filter(|&(addr, size)| addr % PAGE != 0 || size % PAGE != 0)
        .collect();
    assert!(
        !fragments.is_empty(),
        "the generic-large manager contains sub-page fragments: {sections:?}"
    );
    let s = WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        policy,
    )
    .unwrap();
    let unclassified = s
        .space
        .paged_sections()
        .expect("a paged file installs paged state")
        .unclassified()
        .to_vec();
    let reusable: Vec<_> = s.space.reusable_sections().collect();
    for &(addr, size) in &fragments {
        let fragment = FreeExtent::new(RelativeAddress::new(addr), ByteLength::new(size))
            .expect("wire sections are non-empty");
        assert!(
            unclassified.contains(&fragment),
            "fragment ({addr}, {size}) must be recorded as unclassified, not lost"
        );
        assert!(
            !reusable.iter().any(|extent| {
                extent.start() < fragment.end() && fragment.start() < extent.end()
            }),
            "fragment ({addr}, {size}) must not be offered to any allocation: {reusable:?}"
        );
    }
    fragments
}

/// Deletes `victim` and checks that replacement raw data avoids its metadata pages.
///
/// Checks the metadata class and independently identified ownership of each index allocation
/// before deletion. Creates `added` with eight [`f64`] values equal to 2.5 and checks the completed
/// hierarchy, dataset metadata, and persisted page policy. `keep` must contain
/// `[1, 2, 3, 4]` as [`i32`] values in `order`.
///
/// # Panics
///
/// Panics if editing or reading fails, ownership analysis is incomplete, an index allocation lacks
/// metadata class or identified ownership, replacement raw data occupies a metadata page, or any
/// observation differs from the expected edited fixture.
pub(in crate::edit) fn assert_index_reclamation(path: &Path, order: DatatypeByteOrder) {
    const PAGE: u64 = 4096;
    let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    let page_size = s.space.page_size().expect("a paged file has a page size");
    assert_eq!(page_size.get(), PAGE);
    let victim_addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
        s.opened_source().physical_view(),
        AccessMode::ReadWrite,
        s.context.superblock(),
        &ObjectPath::parse("victim"),
    )
    .unwrap();
    let index_spans = s
        .chunked_index_spans(ObjectId::new(PhysicalAddress::new(victim_addr)))
        .expect("the extensible-array index is enumerable");
    assert!(!index_spans.is_empty());
    let allocations = s
        .chunked_storage_spans(ObjectId::new(PhysicalAddress::new(victim_addr)))
        .unwrap();
    assert_eq!(
        allocations
            .iter()
            .filter(|(range, _)| index_spans.contains(range))
            .copied()
            .collect::<Vec<_>>(),
        index_spans
            .iter()
            .map(|&range| (range, FreeClass::Page(PageType::Meta)))
            .collect::<Vec<_>>()
    );
    let ownership = s.storage_snapshot();
    for range in &index_spans {
        assert!(
            ownership
                .live_metadata_space
                .iter()
                .any(|&(start, length)| {
                    start <= range.start().get() && range.end().get() <= start + length
                })
        );
    }
    let mut meta_pages: Vec<u64> = vec![s.context.superblock().base_address().get() / PAGE];
    for range in &index_spans {
        for p in (range.start().get() / PAGE)..=((range.end().get() - 1) / PAGE) {
            meta_pages.push(p);
        }
    }
    meta_pages.sort_unstable();
    meta_pages.dedup();
    s.delete(&ObjectPathBuf::parse("/victim")).unwrap();
    s.commit().unwrap();
    let mut db = DatasetBuilder::new("added");
    db.with_data::<f64>(&[2.5f64; 8]).with_shape(&[8]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/added"), db)
        .unwrap();
    s.commit().unwrap();
    drop(s);
    let f = crate::reader::File::open(path).unwrap();
    let added = f.dataset("added").unwrap();
    let crate::Layout::Contiguous {
        storage: ContiguousStorage::Allocated(addr),
        size,
    } = added.layout().unwrap()
    else {
        panic!("a small f64 dataset is stored contiguously");
    };
    let addr = addr.get();
    for p in (addr / PAGE)..=((addr + size - 1) / PAGE) {
        assert!(
            !meta_pages.contains(&p),
            "the new dataset's raw data landed at ({addr}, {size}), in page {p}, \
             which held live metadata before the edit: {meta_pages:?}"
        );
    }

    f.assert_paged_index_edit(order);
}

/// Checks byte-for-byte preservation when rewriting a superblock extension's free-space record.
///
/// # Panics
///
/// Panics if the extension or record cannot be read or rewritten, or the rewritten
/// bytes or header properties differ.
pub(in crate::edit) fn assert_extension_records(source: &impl Source) {
    let located = superblock::read(&SourceReader::new(source)).unwrap();
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let extension = addresses
        .to_physical(located.superblock.superblock_extension_address().unwrap())
        .unwrap()
        .get();
    let region = WriteEngine::gather_oh_messages(
        source,
        PhysicalAddress::new(extension),
        addresses,
        located.widths,
    )
    .unwrap();
    let splice = region
        .splice_first(MessageType::FILE_SPACE_INFO)
        .unwrap()
        .unwrap();
    let info = FileSpaceInfo::decode_prefix(splice.record().body(), located.widths)
        .unwrap()
        .into_value();

    let rewritten = object_header::rewrite_extension_region_bytes(&region, &info).unwrap();

    assert_eq!(rewritten.props(), region.props());
    assert_eq!(&rewritten[..], &region[..]);
}

impl File {
    fn assert_paged_index_edit(&self, order: DatatypeByteOrder) {
        let root = self.root();
        let mut names = root.datasets().unwrap();
        names.sort();
        assert_eq!(names, ["added", "keep"]);
        assert!(root.groups().unwrap().is_empty());
        assert!(root.named_datatypes().unwrap().is_empty());
        assert!(root.attrs().unwrap().is_empty());
        let keep = self.dataset("keep").unwrap();
        assert_eq!(keep.shape().unwrap(), [4]);
        assert_eq!(
            keep.datatype().unwrap(),
            Datatype::FixedPoint(FixedPointType::new(4, order, true, 0, 32).unwrap())
        );
        assert_eq!(keep.read::<i32>().unwrap(), [1, 2, 3, 4]);
        let added = self.dataset("added").unwrap();
        assert_eq!(added.shape().unwrap(), [8]);
        assert_eq!(
            added.datatype().unwrap(),
            Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
                DatatypeByteOrder::LittleEndian
            ))
        );
        assert_eq!(added.read::<f64>().unwrap(), [2.5; 8]);
        for (dataset, expected_size) in [(&keep, 16), (&added, 64)] {
            assert!(dataset.attrs().unwrap().is_empty());
            assert!(dataset.filter_pipeline().unwrap().is_empty());
            assert_eq!(dataset.chunk_shape().unwrap(), None);
            let Layout::Contiguous {
                storage: ContiguousStorage::Allocated(_),
                size,
            } = dataset.layout().unwrap()
            else {
                panic!("expected contiguous storage")
            };
            assert_eq!(size, expected_size);
        }
        let info = self.file_space_info().unwrap().unwrap();
        assert_eq!(info.strategy(), FileSpaceStrategy::Page);
        assert!(info.persist());
        assert_eq!(info.threshold(), 1);
        assert_eq!(info.page_size().unwrap().get(), 4096);
    }
}

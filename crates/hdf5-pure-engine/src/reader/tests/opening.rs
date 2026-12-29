use alloc::sync::Arc;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::io;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::io::Read;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::io::Seek;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::path::Path;

use ::test_util;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::EofAddress;
use hdf5_pure_format::__private::Encode as _;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_format::__private::SharedMessageTableMessage;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::write;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_metadata::__private::ImageFormat;
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::disk_log;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags as WireFlags;
use test_util::object_header::MessageType as WireType;
use test_util::object_header::v1;
use test_util::object_header::v2;
use test_util::sohm;
use test_util::temp;
use test_util::widths::Widths;

use super::super::*;
use crate::FileBuilder;
use crate::source::BytesSource;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::source::SourceReader;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::source::ValidatedSource;

#[derive(Clone, Copy, Debug)]
enum HeaderVersion {
    NestedOne(usize),
    One,
    Two,
}

#[rstest]
#[case::v1(HeaderVersion::One, true)]
#[case::v2(HeaderVersion::Two, true)]
#[case::v1_nested_limit(HeaderVersion::NestedOne(32), true)]
#[case::v1_nested_over_limit(HeaderVersion::NestedOne(33), false)]
fn resident_opening_preserves_complete_extension_values(
    #[case] version: HeaderVersion,
    #[case] readable: bool,
) {
    let fixture = Fixture::new(version, 2);
    if readable {
        let file = File::from_bytes(fixture.bytes.clone()).unwrap();
        assert_file(&file, &fixture.info);
        assert_in_memory_bytes(&file, &fixture.bytes);
        file.close().unwrap();
    } else {
        let error = File::from_bytes(fixture.bytes).unwrap_err();
        assert!(
            matches!(error, Error::Format(FormatError::NestingDepthExceeded)),
            "{error:?}"
        );
    }
}

#[rstest]
#[case::at_limit(32, true)]
#[case::over_limit(33, false)]
fn streaming_opening_preserves_v1_continuation_depth(#[case] depth: usize, #[case] readable: bool) {
    let fixture = Fixture::new(HeaderVersion::NestedOne(depth), 1);
    if readable {
        let file =
            File::from_source_with_options(BytesSource::new(fixture.bytes), properties()).unwrap();
        assert_file(&file, &fixture.info);
        file.close().unwrap();
    } else {
        let error = File::from_source_with_options(BytesSource::new(fixture.bytes), properties())
            .unwrap_err();
        assert!(
            matches!(error, Error::Format(FormatError::NestingDepthExceeded)),
            "{error:?}"
        );
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::v1(HeaderVersion::One)]
#[case::v2(HeaderVersion::Two)]
fn a_complete_resident_open_retains_only_selected_extension_facts(#[case] version: HeaderVersion) {
    let fixture = Fixture::new(version, 8);
    let properties = properties();
    let (current, measured) =
        allocation::measure(&format!("complete_resident_{version:?}"), || {
            File::from_bytes_with_options(fixture.bytes.clone(), properties).unwrap()
        });
    let (prior, control) = allocation::measure(&format!("prior_resident_{version:?}"), || {
        PreviousOpening::from_bytes(fixture.bytes.clone(), properties)
    });
    assert!(control.blocks > 0, "{control}");
    assert!(
        measured.blocks < control.blocks,
        "{measured} versus {control}"
    );
    assert!(
        measured.bytes < control.bytes,
        "{measured} versus {control}"
    );
    assert!(
        measured.live_bytes < control.live_bytes,
        "{measured} versus {control}"
    );
    eprintln!("{version:?}: complete resident opening {measured}; prior {control}");
    assert_file(&current, &fixture.info);
    assert_in_memory_bytes(&current, &fixture.bytes);
    assert_eq!(prior.cached_info.as_ref(), Some(&fixture.info));
    let prior = prior.into_file();
    assert_file(&prior, &fixture.info);
    assert_in_memory_bytes(&prior, &fixture.bytes);
    current.close().unwrap();
    prior.close().unwrap();
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::v1(HeaderVersion::One)]
#[case::v2(HeaderVersion::Two)]
fn a_complete_source_open_reads_the_extension_once(
    #[case] version: HeaderVersion,
    #[values(1, 8)] chunks: usize,
) {
    let fixture = Fixture::new(version, chunks);
    let current_path = temp::temp_path("shared-open.h5");
    let prior_path = temp::temp_path("prior-open.h5");
    std::fs::write(&current_path, &fixture.bytes).unwrap();
    std::fs::write(&prior_path, &fixture.bytes).unwrap();
    let current_counts = Arc::new(Reads::default());
    let prior_counts = Arc::new(Reads::default());
    let properties = properties();
    let (current, measured) =
        allocation::measure(&format!("complete_source_{version:?}_{chunks}"), || {
            File::from_source_with_options(
                DiskSource::new(&current_path, Arc::clone(&current_counts)),
                properties,
            )
            .unwrap()
        });
    let (prior, control) =
        allocation::measure(&format!("prior_source_{version:?}_{chunks}"), || {
            let source: Box<dyn Source + Send + Sync> = Box::new(ValidatedSource::new(
                DiskSource::new(&prior_path, Arc::clone(&prior_counts)),
            ));
            let (superblock, widths, opened) =
                FileInner::parse_superblock(&SourceReader::new(source.as_ref())).unwrap();
            opened.require_complete(source.len()).unwrap();
            file_lock::check_status_flags(
                &superblock,
                OpenIntent::Read(properties.write_mark_policy),
                OpenTarget::SOURCE,
            )
            .unwrap();
            let empty = OpeningMetadata::from_message(
                OpenedSource::from_source(
                    source.as_ref(),
                    ImageFormat::new(widths, opened.address_map()),
                )
                .physical_view(),
                Ok(None),
            )
            .unwrap();
            PreviousOpening::new(
                FileInner::from_parts(
                    Backend::Streaming(source),
                    AccessMode::ReadOnly,
                    superblock,
                    widths,
                    opened,
                    Some(empty),
                    properties,
                )
                .unwrap(),
            )
        });
    assert_eq!(
        prior_counts.calls.load(Ordering::Relaxed) - current_counts.calls.load(Ordering::Relaxed),
        u64::try_from(chunks + 2).unwrap()
    );
    assert!(
        prior_counts.bytes.load(Ordering::Relaxed)
            >= current_counts.bytes.load(Ordering::Relaxed)
                + u64::try_from(chunks * 60_000).unwrap()
    );
    assert!(control.blocks > 0, "{control}");
    assert!(
        measured.bytes < control.bytes,
        "{measured} versus {control}"
    );
    assert!(
        measured.live_bytes < control.live_bytes,
        "{measured} versus {control}"
    );
    assert_eq!(
        current_counts.backend_bytes.load(Ordering::Relaxed),
        current_counts.bytes.load(Ordering::Relaxed)
    );
    assert_eq!(
        prior_counts.backend_bytes.load(Ordering::Relaxed),
        prior_counts.bytes.load(Ordering::Relaxed)
    );
    assert!(
        current_counts.backend_calls.load(Ordering::Relaxed)
            >= current_counts.calls.load(Ordering::Relaxed)
    );
    assert!(
        prior_counts.backend_calls.load(Ordering::Relaxed)
            >= prior_counts.calls.load(Ordering::Relaxed)
    );
    report(
        "source",
        version,
        chunks,
        &measured,
        &control,
        &current_counts,
        &prior_counts,
    );
    assert_file(&current, &fixture.info);
    assert_eq!(prior.cached_info.as_ref(), Some(&fixture.info));
    let prior = prior.into_file();
    assert_file(&prior, &fixture.info);
    current.close().unwrap();
    prior.close().unwrap();
}

#[rstest]
#[case::unset(
    FileAccessProperties::new(),
    FileLocking::Enabled,
    FileLocking::BestEffort
)]
#[case::best_effort(
    FileAccessProperties::new().with_locking(FileLocking::BestEffort),
    FileLocking::BestEffort,
    FileLocking::BestEffort
)]
#[case::disabled(
    FileAccessProperties::new().with_locking(FileLocking::Disabled),
    FileLocking::Disabled,
    FileLocking::Disabled
)]
#[case::enabled(
    FileAccessProperties::new().with_locking(FileLocking::Enabled),
    FileLocking::Enabled,
    FileLocking::Enabled
)]
#[case::snapshot_unset(
    FileAccessProperties::new().with_write_mark_policy(WriteMarkPolicy::AllowSnapshot),
    FileLocking::Enabled,
    FileLocking::Disabled
)]
#[case::snapshot_best_effort(
    FileAccessProperties::new()
        .with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)
        .with_locking(FileLocking::BestEffort),
    FileLocking::BestEffort,
    FileLocking::BestEffort
)]
#[case::snapshot_disabled(
    FileAccessProperties::new()
        .with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)
        .with_locking(FileLocking::Disabled),
    FileLocking::Disabled,
    FileLocking::Disabled
)]
#[case::snapshot_enabled(
    FileAccessProperties::new()
        .with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)
        .with_locking(FileLocking::Enabled),
    FileLocking::Enabled,
    FileLocking::Enabled
)]
fn access_properties_return_the_locking_policy_of_writers_and_readers(
    #[case] properties: FileAccessProperties,
    #[case] writers: FileLocking,
    #[case] readers: FileLocking,
) {
    assert_eq!(properties.locking(), writers);
    assert_eq!(properties.read_locking(), readers);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
fn a_complete_writable_open_reuses_prepared_extension_facts(#[values(1, 8)] chunks: usize) {
    let fixture = Fixture::new(HeaderVersion::Two, chunks);
    let current_path = temp::temp_path("shared-writer-open.h5");
    let prior_path = temp::temp_path("prior-writer-open.h5");
    std::fs::write(&current_path, &fixture.bytes).unwrap();
    std::fs::write(&prior_path, &fixture.bytes).unwrap();
    let properties = properties();
    let (current, measured) = allocation::measure(&format!("complete_writer_{chunks}"), || {
        File::open_rw_with_options(&current_path, properties).unwrap()
    });
    let (prior, control) = allocation::measure(&format!("prior_writer_{chunks}"), || {
        let mut session = WriteEngine::open_rw(
            &prior_path,
            properties.metadata_cache,
            properties.locking(),
            properties.persisted_free_space_policy,
        )
        .unwrap();
        session.set_libver_bounds(properties.libver_bounds).unwrap();
        session.set_sync_policy(properties.sync_policy);
        session
            .set_page_buffer_size(properties.page_buffer_size)
            .unwrap();
        let superblock = session.superblock().clone();
        let widths = session.widths();
        let opened = ImageBounds::reconcile(
            superblock.base_address(),
            superblock.eof_address().get(),
            session.address_map().effective_base().get(),
        )
        .unwrap();
        let empty =
            OpeningMetadata::from_message(session.opened_source().physical_view(), Ok(None))
                .unwrap();
        PreviousOpening::new(
            FileInner::from_parts(
                Backend::Edit(Box::new(session)),
                AccessMode::ReadWrite,
                superblock,
                widths,
                opened,
                Some(empty),
                properties,
            )
            .unwrap(),
        )
    });
    assert!(control.blocks > 0, "{control}");
    assert!(
        measured.blocks < control.blocks,
        "{measured} versus {control}"
    );
    assert!(
        measured.bytes < control.bytes,
        "{measured} versus {control}"
    );
    assert!(
        measured.live_bytes < control.live_bytes,
        "{measured} versus {control}"
    );
    eprintln!("{chunks} chunks: complete opening {measured}; prior {control}");
    assert_eq!(current.disk_bytes().unwrap(), fixture.bytes);
    assert_file(&current, &fixture.info);
    assert_eq!(prior.cached_info.as_ref(), Some(&fixture.info));
    let prior = prior.into_file();
    assert_eq!(prior.disk_bytes().unwrap(), fixture.bytes);
    assert_file(&prior, &fixture.info);
    current.close().unwrap();
    prior.close().unwrap();
}

#[rstest]
#[case::unchanged(0)]
#[case::source_written(4_096)]
fn reader_construction_reloads_after_an_opening_write(#[case] page_buffer: usize) {
    let fixture = Fixture::new(HeaderVersion::Two, 8);
    let path = temp::temp_path("opening-write-phase.h5");
    std::fs::write(&path, &fixture.bytes).unwrap();
    let bytes = Arc::new(AtomicU64::new(0));
    let calls = Arc::new(AtomicU64::new(0));
    let opening =
        WriteEngine::open_prepared_counting(&path, Arc::clone(&bytes), Arc::clone(&calls)).unwrap();
    bytes.store(0, Ordering::Relaxed);
    calls.store(0, Ordering::Relaxed);
    let file = File {
        inner: Arc::new(
            FileInner::from_opening_session(
                opening,
                properties().with_page_buffer_size(page_buffer),
            )
            .unwrap(),
        ),
    };
    let observed = (calls.load(Ordering::Relaxed), bytes.load(Ordering::Relaxed));
    if page_buffer == 0 {
        assert_eq!(observed, (1, u64::try_from(fixture.table_len).unwrap()));
    } else {
        assert!(observed.0 >= 11, "{observed:?}");
        assert!(observed.1 >= 8 * 60_000, "{observed:?}");
    }
    assert_file(&file, &fixture.info);
    file.close().unwrap();
}

#[test]
fn public_file_space_queries_observe_publication_after_opening() {
    let path = temp::temp_path("fresh-file-space-query.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[11, 22, 33, 44]);
    builder
        .create_dataset("remove")
        .with_data::<u8>(&vec![7; 8_192]);
    builder.write(&path).unwrap();
    let file = File::open_rw_with_options(&path, properties()).unwrap();
    let before = file.file_space_info().unwrap().unwrap();
    file.root().delete("remove").unwrap();
    file.commit().unwrap();
    file.sync().unwrap();
    file.commit().unwrap();
    let after = file.file_space_info().unwrap().unwrap();
    assert_ne!(before.manager_addrs(), after.manager_addrs());
    let bytes = file.disk_bytes().unwrap();
    assert_eq!(
        File::from_bytes(bytes).unwrap().file_space_info().unwrap(),
        Some(after)
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [11, 22, 33, 44]
    );
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum StatusFlagWriterMode {
    PageBufferedRw,
    SwmrWriter,
}

#[derive(Clone, Copy)]
enum CorruptSohmKind {
    InvalidMessageVersion,
    InvalidTableSignature,
}

#[rstest]
#[case::swmr_invalid_message(
    StatusFlagWriterMode::SwmrWriter,
    CorruptSohmKind::InvalidMessageVersion,
    FormatError::InvalidSohmTableVersion(99)
)]
#[case::swmr_invalid_table(
    StatusFlagWriterMode::SwmrWriter,
    CorruptSohmKind::InvalidTableSignature,
    FormatError::InvalidSohmTableSignature
)]
#[case::page_buffered_invalid_message(
    StatusFlagWriterMode::PageBufferedRw,
    CorruptSohmKind::InvalidMessageVersion,
    FormatError::InvalidSohmTableVersion(99)
)]
#[case::page_buffered_invalid_table(
    StatusFlagWriterMode::PageBufferedRw,
    CorruptSohmKind::InvalidTableSignature,
    FormatError::InvalidSohmTableSignature
)]
fn status_flag_writer_opens_reject_corrupt_sohm_without_writing_disk(
    #[case] mode: StatusFlagWriterMode,
    #[case] fault: CorruptSohmKind,
    #[case] expected: FormatError,
) {
    let path = temp::temp_path("corrupt-sohm-no-disk-writes.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[11, 22, 33, 44]);
    let mut bytes = builder.finish().unwrap();
    let original = File::from_bytes(bytes.clone()).unwrap();
    let mut block = original.superblock().clone();
    original.close().unwrap();

    let mut table = sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 1 << WireType::DATATYPE.0,
            min_message_size: 8,
            list_max: 4,
            btree_min: 2,
            message_count: 0,
            index_address: None,
            heap_address: None,
        }],
        Widths::EIGHT,
    );
    if matches!(fault, CorruptSohmKind::InvalidTableSignature) {
        table[0] = 0;
    }
    let table_offset = bytes.len();
    bytes.extend_from_slice(&table);

    let mut table_message =
        sohm::table_message(u64::try_from(table_offset).unwrap(), 1, Widths::EIGHT);
    if matches!(fault, CorruptSohmKind::InvalidMessageVersion) {
        table_message[0] = 99;
    }
    let extension_offset = bytes.len();
    let extension = v2::Header::new()
        .message(Message::new(WireType::SHARED_MESSAGE_TABLE, &table_message))
        .build();
    bytes.extend_from_slice(&extension);

    block.set_superblock_extension_address(Some(RelativeAddress::new(
        u64::try_from(extension_offset).unwrap(),
    )));
    block.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let header = write::Superblock::new(&block).unwrap().to_bytes().unwrap();
    bytes[..header.len()].copy_from_slice(&header);
    std::fs::write(&path, &bytes).unwrap();

    disk_log::start();
    let error = match mode {
        StatusFlagWriterMode::SwmrWriter => File::open_swmr_writer(&path).unwrap_err(),
        StatusFlagWriterMode::PageBufferedRw => {
            File::open_rw_with_options(&path, properties().with_page_buffer_size(4_096))
                .unwrap_err()
        }
    };
    let recording = disk_log::finish();

    let Error::Format(format_error) = error else {
        panic!("expected Error::Format({expected:?}), got {error:?}");
    };
    assert_eq!(format_error, expected);
    assert!(recording.events.is_empty(), "{:?}", recording.events);
    assert!(
        recording.operations.is_empty(),
        "{:?}",
        recording.operations
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

fn properties() -> FileAccessProperties {
    FileAccessProperties::new()
        .with_sync_policy(SyncPolicy::OnClose)
        .with_metadata_cache(MetadataCacheConfig::disabled())
        .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct PreviousOpening {
    file: FileInner,
    cached_info: Option<FileSpaceInfo>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl PreviousOpening {
    fn from_bytes(data: Vec<u8>, properties: FileAccessProperties) -> Arc<Self> {
        let (superblock, widths, opened) = FileInner::parse_superblock(data.as_slice()).unwrap();
        opened
            .require_complete(u64::try_from(data.len()).unwrap())
            .unwrap();
        let empty = OpeningMetadata::from_message(
            PhysicalView::with_format(
                data.as_slice(),
                ImageFormat::new(widths, opened.address_map()),
            ),
            Ok(None),
        )
        .unwrap();
        Self::new(
            FileInner::from_parts(
                Backend::InMemory(data),
                AccessMode::ReadOnly,
                superblock,
                widths,
                opened,
                Some(empty),
                properties,
            )
            .unwrap(),
        )
    }

    fn new(mut file: FileInner) -> Arc<Self> {
        let cached_info = file.parse_file_space_info().ok().flatten();
        file.sohm_table = (|| {
            let rel = file.superblock.superblock_extension_address()?;
            let address = file.address_map().to_physical(rel).ok()?.get();
            let header = file.parse_header(address).ok()?;
            let body = header
                .messages
                .iter()
                .find(|message| message.msg_type == MessageType::SHARED_MESSAGE_TABLE)?;
            let message = SharedMessageTableMessage::decode_prefix(&body.data, file.widths.offsets)
                .ok()?
                .into_value();
            file.with_open_read_section(|section| {
                OpeningMetadata::from_message(section.source().physical_view(), Ok(Some(message)))
                    .ok()
                    .and_then(OpeningMetadata::into_table)
            })
            .flatten()
        })();
        Arc::new(Self { file, cached_info })
    }

    fn into_file(self: Arc<Self>) -> File {
        let previous = Arc::try_unwrap(self).ok().unwrap();
        File {
            inner: Arc::new(previous.file),
        }
    }
}

fn assert_file(file: &File, info: &FileSpaceInfo) {
    assert_eq!(file.file_space_info().unwrap().as_ref(), Some(info));
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [11, 22, 33, 44]
    );
    assert_eq!(
        file.inner.sohm_table.as_deref(),
        Some(&SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << WireType::DATATYPE.0,
                min_message_size: 8,
                list_max: 4,
                btree_min: 2,
                message_count: 0,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: None,
            }],
        })
    );
}

fn assert_in_memory_bytes(file: &File, expected: &[u8]) {
    file.inner.backend.read_with(|slot| {
        let Some(Backend::InMemory(bytes)) = slot.as_open() else {
            panic!("expected in-memory backend");
        };
        assert_eq!(bytes, expected);
    });
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Default)]
struct Reads {
    calls: AtomicU64,
    bytes: AtomicU64,
    backend_calls: AtomicU64,
    backend_bytes: AtomicU64,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct DiskSource {
    source: ReadSeekSource<CountedFile>,
    counts: Arc<Reads>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl DiskSource {
    fn new(path: &Path, counts: Arc<Reads>) -> Self {
        Self {
            source: ReadSeekSource::new(CountedFile {
                file: std::fs::File::open(path).unwrap(),
                counts: Arc::clone(&counts),
            })
            .unwrap(),
            counts,
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Source for DiskSource {
    fn len(&self) -> u64 {
        self.source.len()
    }
    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.counts.calls.fetch_add(1, Ordering::Relaxed);
        self.counts
            .bytes
            .fetch_add(u64::try_from(bytes.len()).unwrap(), Ordering::Relaxed);
        self.source.read_at(offset, bytes)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct CountedFile {
    file: std::fs::File,
    counts: Arc<Reads>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Read for CountedFile {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.counts.backend_calls.fetch_add(1, Ordering::Relaxed);
        let n = self.file.read(buffer)?;
        self.counts
            .backend_bytes
            .fetch_add(u64::try_from(n).unwrap(), Ordering::Relaxed);
        Ok(n)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Seek for CountedFile {
    fn seek(&mut self, position: io::SeekFrom) -> io::Result<u64> {
        self.file.seek(position)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn report(
    label: &str,
    version: HeaderVersion,
    chunks: usize,
    measured: &allocation::Measured,
    control: &allocation::Measured,
    current: &Reads,
    prior: &Reads,
) {
    eprintln!(
        "backend reads={} bytes={}, prior reads={} bytes={}",
        current.backend_calls.load(Ordering::Relaxed),
        current.backend_bytes.load(Ordering::Relaxed),
        prior.backend_calls.load(Ordering::Relaxed),
        prior.backend_bytes.load(Ordering::Relaxed)
    );
    eprintln!(
        "{label} {version:?}, {chunks} chunks: {measured}; prior {control}; source reads={} bytes={}, prior reads={} bytes={}",
        current.calls.load(Ordering::Relaxed),
        current.bytes.load(Ordering::Relaxed),
        prior.calls.load(Ordering::Relaxed),
        prior.bytes.load(Ordering::Relaxed)
    );
}

struct Fixture {
    bytes: Vec<u8>,
    info: FileSpaceInfo,
    table_len: usize,
}

impl Fixture {
    fn new(version: HeaderVersion, chunks: usize) -> Self {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
        builder
            .create_dataset("keep")
            .with_data::<i32>(&[11, 22, 33, 44]);
        let mut bytes = builder.finish().unwrap();
        let original = File::from_bytes(bytes.clone()).unwrap();
        let mut block = original.superblock().clone();
        let widths = original.inner.widths;
        let info = original.file_space_info().unwrap().unwrap();
        let table = sohm::table(
            &[sohm::Index {
                kind: sohm::Kind::LIST,
                message_type_flags: 1 << WireType::DATATYPE.0,
                min_message_size: 8,
                list_max: 4,
                btree_min: 2,
                message_count: 0,
                index_address: None,
                heap_address: None,
            }],
            Widths::EIGHT,
        );
        let pieces = Self::pieces(
            version,
            chunks,
            &write::FileSpaceInfo::new(widths, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
        );
        let end = pieces.last().map(|(at, bytes)| at + bytes.len()).unwrap();
        let mut fields = hdf5_pure_core::__private::FileSpaceInfoFields::from(info);
        fields.version_1.as_mut().unwrap().eoa_pre_fsm =
            DecodedRelativeAddress::Defined(RelativeAddress::new(u64::try_from(end).unwrap()));
        let info = fields.build();
        let pieces = Self::pieces(
            version,
            chunks,
            &write::FileSpaceInfo::new(widths, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
        );
        bytes.resize(end, 0);
        bytes[4_096..4_096 + table.len()].copy_from_slice(&table);
        for (at, piece) in pieces {
            bytes[at..at + piece.len()].copy_from_slice(&piece);
        }
        block.set_superblock_extension_address(Some(RelativeAddress::new(8_192)));
        block.set_eof_address(EofAddress::new(u64::try_from(end).unwrap()));
        let header = write::Superblock::new(&block).unwrap().to_bytes().unwrap();
        bytes[..header.len()].copy_from_slice(&header);
        Self {
            bytes,
            info,
            table_len: table.len(),
        }
    }

    fn pieces(version: HeaderVersion, chunks: usize, info: &[u8]) -> Vec<(usize, Vec<u8>)> {
        let message = |kind, data: &[u8]| {
            let mut data = data.to_vec();
            if matches!(version, HeaderVersion::One | HeaderVersion::NestedOne(_)) {
                data.resize(
                    data.len().div_ceil(v1::MESSAGE_ALIGNMENT) * v1::MESSAGE_ALIGNMENT,
                    0,
                );
            }
            Message::new(kind, &data)
        };
        let records = vec![
            Message::nil(60_000),
            message(WireType::FILE_SPACE_INFO, info),
            message(
                WireType::SHARED_MESSAGE_TABLE,
                &sohm::table_message(4_096, 1, Widths::EIGHT),
            ),
            message(WireType::UNKNOWN, &[0xA5; 13]).with_flags(WireFlags::MARK_IF_UNKNOWN),
        ];
        if let HeaderVersion::NestedOne(depth) = version {
            let mut pieces = Vec::with_capacity(depth + 1);
            let mut next = None;
            for index in (0..depth).rev() {
                let mut records = vec![Message::nil(8)];
                if let Some((at, len)) = next {
                    records.push(Message::continuation(at, len, Widths::EIGHT));
                }
                let piece = v1::message_records(&records);
                let at = 131_072 + index * 1_024;
                next = Some((
                    u64::try_from(at).unwrap(),
                    u64::try_from(piece.len()).unwrap(),
                ));
                pieces.push((at, piece));
            }
            let mut root = v1::Header::new().messages(records);
            if let Some((at, len)) = next {
                root = root.message(Message::continuation(at, len, Widths::EIGHT));
            }
            pieces.push((8_192, root.build()));
            pieces.sort_unstable_by_key(|(at, _)| *at);
            return pieces;
        }
        let mut pieces = Vec::new();
        for index in 1..chunks {
            let piece = match version {
                HeaderVersion::One | HeaderVersion::NestedOne(_) => v1::message_records(&records),
                HeaderVersion::Two => {
                    v2::continuation_chunk(&records, v2::HeaderFlags::CHUNK_SIZE_WIDTH)
                }
            };
            pieces.push((131_072 + (index - 1) * 65_536, piece));
        }
        let root = match version {
            HeaderVersion::One | HeaderVersion::NestedOne(_) => {
                let mut header = v1::Header::new().messages(records);
                for (at, piece) in &pieces {
                    header = header.continuation(*at, piece, Widths::EIGHT);
                }
                header.build()
            }
            HeaderVersion::Two => {
                let mut header = v2::Header::new()
                    .flags(v2::HeaderFlags::CHUNK_SIZE_WIDTH)
                    .messages(records);
                for (at, piece) in &pieces {
                    header = header.continuation(*at, piece, Widths::EIGHT);
                }
                header.build()
            }
        };
        pieces.insert(0, (8_192, root));
        pieces
    }
}

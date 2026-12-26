use core::ops::Range;
use std::fs;
use std::io::Error as IoError;
use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::PhysicalAddress;
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent, IoOutcome};
use test_util_hdf5::file_space;

use crate::File;
use crate::FileAccessProperties;
use crate::FileBuilder;
use crate::FileLocking;
use crate::PersistedFreeSpacePolicy;
use crate::SyncPolicy;
use crate::chunk_index_inplace::test_allocations::BlockAllocations;
use crate::edit::AppendTarget;
use crate::edit::WriteEngine;
use crate::edit::aggregation::AllocationClass;
use crate::error::Error;
use crate::error::FormatError;
use crate::image::BufferedStorage;
use crate::image::FileBackend;
use crate::image::FileImage;
use crate::image::LoggedStore;
use crate::image::StorageError;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::MetadataCacheConfig;
use crate::source::Source;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};

#[rstest]
#[case::small(4, 4, 8)]
#[case::raw_refill(4, 4, 1200)]
#[case::index_blocks(4, 1, 1500)]
fn staged_and_immediate_edits_share_aggregate_windows(
    #[case] initial: i32,
    #[case] chunk: u64,
    #[case] end: i32,
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("interleaved.h5");
    write_appendable(&path, initial, chunk, false, strategy);
    let mut engine = open_engine(&path);
    let mut first = DatasetBuilder::new("");
    first.with_data::<i32>(&[41; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("first"), first)
        .unwrap();
    engine.commit().unwrap();
    let state = engine.aggregation.unwrap();
    let raw = state.policy.unused(AllocationClass::Raw).unwrap();
    let metadata = state.policy.unused(AllocationClass::Metadata).unwrap();
    let fsm_hit = engine.space.largest(AllocationClass::Raw) >= ByteLength::new(16);
    let before = BlockAllocations::read(&engine.image.disk_bytes().unwrap(), "values");
    disk_log::start();
    engine
        .append_inplace_i32("values", &(initial..end).collect::<Vec<_>>())
        .unwrap();
    let operations = disk_log::take();
    let allocated =
        BlockAllocations::read(&engine.image.disk_bytes().unwrap(), "values").new_since(&before);
    allocated.assert_issued(&operations);
    assert_eq!(!allocated.data.is_empty(), end != 8);
    if chunk == 1 {
        assert!(!allocated.super_blocks.is_empty());
    }
    let after = engine.aggregation.unwrap();
    if end == 8 {
        assert!(allocated.super_blocks.is_empty());
        assert_eq!(after.eoa, state.eoa);
        assert_eq!(
            after.policy.unused(AllocationClass::Metadata),
            Some(metadata)
        );
        if fsm_hit {
            assert_eq!(after.policy.unused(AllocationClass::Raw), Some(raw));
        } else {
            assert_eq!(
                after.policy.unused(AllocationClass::Raw).unwrap().start(),
                raw.start().checked_add(16).unwrap()
            );
        }
    } else {
        assert!(after.eoa > state.eoa);
        assert_ne!(
            after.policy.unused(AllocationClass::Metadata),
            Some(metadata)
        );
    }
    let ownership = engine.storage_snapshot();
    assert_eq!(ownership.logical_size, ownership.physical_size);
    assert_eq!(ownership.free_space_manager_space, []);
    for &(start, length) in &ownership.reusable_free_space {
        assert!(
            ownership
                .live_metadata_space
                .iter()
                .chain(&ownership.live_raw_space)
                .all(|&(address, size)| start + length <= address || address + size <= start)
        );
    }
    let mut last = DatasetBuilder::new("");
    last.with_data::<i32>(&[43; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("last"), last)
        .unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("first").unwrap().read::<i32>().unwrap(),
        [41; 16]
    );
    assert_eq!(
        file.dataset("last").unwrap().read::<i32>().unwrap(),
        [43; 16]
    );
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..end).collect::<Vec<_>>()
    );
    assert_eq!(file.persisted_free_sections().unwrap(), None);
}

#[rstest]
#[case::unfiltered(false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::filtered(true)
)]
fn reopened_aggregate_appends_keep_published_chunk_allocations_excluded(
    #[case] filtered: bool,
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("aggregate.h5");
    write_appendable(&path, 6, 4, filtered, strategy);
    let fixture = fs::read(&path).unwrap();
    let open = || {
        File::open_rw_with_options(
            &path,
            FileAccessProperties::new()
                .with_locking(FileLocking::Disabled)
                .with_sync_policy(SyncPolicy::Always),
        )
        .unwrap()
    };
    let file = open();
    let base = fs::read(&path).unwrap();
    let root = file.superblock().root_group_address();
    let tail = file.dataset("values").unwrap().chunks().unwrap()[1].address();
    let appended: Vec<i32> = (6..29).collect();
    disk_log::start();
    file.dataset("values").unwrap().append(&appended).unwrap();
    let trace = disk_log::finish();
    let completed = fs::read(&path).unwrap();
    file.close().unwrap();

    let mut image = base.clone();
    let mut syncs = 0;
    let mut saw_replacement = false;
    let mut saw_completed = false;
    for event in trace.events {
        if let Some(index) = event.operation() {
            trace.operations[index].apply(&mut image);
        }
        if !matches!(event, IoEvent::Synchronize { .. }) {
            continue;
        }
        assert_eq!(event.outcome(), IoOutcome::Succeeded);
        let snapshot = File::from_bytes(image.clone()).unwrap();
        assert_eq!(snapshot.superblock().root_group_address(), root);
        let dataset = snapshot.dataset("values").unwrap();
        let mut expected = dataset.read::<i32>().unwrap();
        let end = i32::try_from(expected.len()).unwrap();
        assert!(end == 6 || end == 29, "{expected:?}");
        assert_eq!(expected, (0..end).collect::<Vec<_>>());
        let live = dataset.chunks().unwrap();
        saw_replacement |= end == 6 && live[1].address() != tail;
        saw_completed |= end == 29;

        fs::write(&path, &fixture).unwrap();
        let failed = open();
        assert_eq!(fs::read(&path).unwrap(), base);
        disk_log::start();
        disk_log::fail_sync_after(syncs, FailurePoint::Before);
        let error = failed
            .dataset("values")
            .unwrap()
            .append(&appended)
            .unwrap_err();
        let failure = disk_log::finish();
        disk_log::clear_failures();
        let Error::Io(error) = error else {
            panic!("expected a synchronization error, got {error:?}");
        };
        assert_eq!(error.kind(), ErrorKind::Other);
        assert_eq!(error.to_string(), "injected disk synchronization failure");
        assert_eq!(
            failure.events.last().unwrap().outcome(),
            IoOutcome::Failed(ErrorKind::Other)
        );
        assert_eq!(fs::read(&path).unwrap(), image);
        drop(failed);
        assert_eq!(fs::read(&path).unwrap(), image);

        let retry = open();
        let reusable = retry.reusable_free_sections().unwrap();
        let live: Vec<_> = live.iter().map(chunk_range).collect();
        assert!(
            reusable
                .sections()
                .iter()
                .all(|section| { live.iter().all(|chunk| !section.range().overlaps(*chunk)) })
        );
        let mut dataset = retry.dataset("values").unwrap();
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        dataset.append(&[97_i32, 98]).unwrap();
        let chunks = dataset.chunks().unwrap();
        let result = chunk_range(chunks.last().unwrap());
        assert!(live.iter().all(|range| !range.overlaps(result)));
        assert!(
            result.start().get() >= snapshot.superblock().eof_address().get()
                || reusable
                    .sections()
                    .iter()
                    .any(|section| section.range().contains(result))
        );
        drop(dataset);
        retry.close().unwrap();
        expected.extend_from_slice(&[97, 98]);
        let reopened = File::open(&path).unwrap();
        assert_eq!(
            reopened.dataset("values").unwrap().read::<i32>().unwrap(),
            expected
        );
        reopened.close().unwrap();
        syncs += 1;
    }
    assert_eq!(image, completed);
    assert!(saw_replacement && saw_completed);
}

fn chunk_range(chunk: &crate::Chunk) -> AddressRange<PhysicalAddress> {
    AddressRange::new(chunk.address(), chunk.storage_size()).unwrap()
}

#[rstest]
#[case::unfiltered(false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::filtered(true)
)]
fn bounded_immediate_batches_share_aggregate_state(
    #[case] filtered: bool,
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("batches.h5");
    write_appendable(&path, 6, 512, filtered, strategy);
    let mut engine = open_engine(&path);
    let end = 600_000;
    engine
        .append_inplace_i32("values", &(6..end).collect::<Vec<_>>())
        .unwrap();
    engine
        .append_inplace_i32("values", &[end, end + 1])
        .unwrap();
    let ownership = engine.storage_snapshot();
    assert_eq!(ownership.physical_size, ownership.logical_size);
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..end + 2).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::raw_allocation(FailureTarget::Raw)]
#[case::padding(FailureTarget::Padding)]
#[case::eof(FailureTarget::Eof)]
#[case::index_allocation(FailureTarget::IndexAllocation)]
#[case::index_eof(FailureTarget::IndexEof)]
#[case::index_pointer(FailureTarget::Index)]
#[case::header(FailureTarget::Header)]
#[case::dimension(FailureTarget::Dimension)]
fn failed_immediate_append_preserves_consumed_space(
    #[case] target: FailureTarget,
    #[values(
        FailureMode::WriteBefore,
        FailureMode::WriteAfter,
        FailureMode::BarrierBefore,
        FailureMode::BarrierAfter
    )]
    mode: FailureMode,
    #[values(Continuation::Drop, Continuation::Append, Continuation::Commit)] next: Continuation,
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("failure.h5");
    write_appendable(&path, 4, 1, false, strategy);
    let mut engine = open_engine(&path);
    let address = engine
        .append_prepare(AppendTarget::Path(&ObjectPathBuf::parse("values")))
        .unwrap();
    let state = engine.located[&address].index.allocated().unwrap();
    let index = state.index_block_addr.get();
    let header = state.ea_addr.get() + HEADER_STATISTICS_OFFSET;
    let dimension = state.dimension_offset();
    drop(engine);
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FailureImage {
            inner: BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            target,
            mode,
            armed: false,
            failed: false,
            eof: len,
            index: index..index + 200,
            header,
            dimension,
            eof_writes: 0,
        }))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let error = engine
        .append_inplace_i32("values", &(4..12).collect::<Vec<_>>())
        .unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected injected immediate write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(!engine.aggregation.unwrap().publication_confirmed);
    let snapshot = engine
        .image
        .read_exact_at(0, usize::try_from(engine.image.len()).unwrap())
        .unwrap();
    let published = File::from_bytes(snapshot.clone()).unwrap();
    let expected = published.dataset("values").unwrap().read::<i32>().unwrap();
    let new_dimension =
        matches!(target, FailureTarget::Dimension) && !matches!(mode, FailureMode::WriteBefore);
    assert_eq!(
        expected,
        (0..if new_dimension { 12 } else { 4 }).collect::<Vec<_>>()
    );
    let physical_length = engine.image.len();
    let before = snapshot;
    let error = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(error, Error::AllocationPublicationUncertain),
        "{error:?}"
    );
    assert_eq!(engine.image.len(), physical_length);
    if matches!(next, Continuation::Commit) {
        engine.create_group(&ObjectPathBuf::parse("after")).unwrap();
        let error = engine.commit().unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{error:?}"
        );
    }
    if !matches!(next, Continuation::Drop) {
        let error = engine.append_inplace_i32("values", &[97, 98]).unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{error:?}"
        );
    }
    assert_eq!(
        engine
            .image
            .read_exact_at(0, usize::try_from(engine.image.len()).unwrap())
            .unwrap(),
        before
    );
    drop(engine);
    if !matches!(next, Continuation::Drop) {
        let mut engine = open_engine(&path);
        if matches!(next, Continuation::Commit) {
            engine.create_group(&ObjectPathBuf::parse("after")).unwrap();
            engine.commit().unwrap();
        }
        engine.append_inplace_i32("values", &[97, 98]).unwrap();
        engine.finalize_persist().unwrap();
        drop(engine);
    }
    let file = File::open(&path).unwrap();
    let mut expected = expected;
    if !matches!(next, Continuation::Drop) {
        expected.extend_from_slice(&[97, 98]);
    }
    if matches!(next, Continuation::Commit) {
        assert_eq!(file.root().groups().unwrap(), ["after"]);
    }
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        expected
    );
    assert_eq!(file.persisted_free_sections().unwrap(), None);
}

#[test]
fn failed_commit_restores_spare_returned_during_refill() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("failed_refill.h5");
    FileBuilder::new().write(&path).unwrap();
    let start = fs::metadata(&path).unwrap().len();
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FailureImage {
            inner: BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            target: FailureTarget::Raw,
            mode: FailureMode::WriteBefore,
            armed: false,
            failed: false,
            eof: start + 4096,
            index: 0..0,
            header: 0,
            dimension: 0,
            eof_writes: 0,
        }))
    })
    .unwrap();
    let reservation = engine.reserve(2000, AllocationClass::Metadata).unwrap();
    engine.place(reservation, &[19; 2000]).unwrap();
    let reservation = engine.reserve(64, AllocationClass::Raw).unwrap();
    engine.place(reservation, &[23; 64]).unwrap();
    let state = engine.aggregation;
    let free = engine.reusable_free_sections().unwrap();
    engine.create_group(&ObjectPathBuf::parse("group")).unwrap();
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected aggregate refill write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(!engine.publication.attempted());
    assert_eq!(engine.aggregation, state);
    assert_eq!(engine.reusable_free_sections().unwrap(), free);
    assert_eq!(engine.space.reusable_sections().count(), 0);
    drop(engine);
    assert_eq!(
        File::open(&path).unwrap().root().groups().unwrap(),
        Vec::<String>::new()
    );
}

fn write_appendable(
    path: &Path,
    initial: i32,
    chunk: u64,
    filtered: bool,
    strategy: FileSpaceStrategy,
) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    let dataset = builder.create_dataset("values");
    dataset
        .with_data::<i32>(&(0..initial).collect::<Vec<_>>())
        .with_shape(&[initial as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[chunk]);
    if filtered {
        dataset.with_deflate(DeflateLevel::Six);
    }
    builder.write(path).unwrap();
}

fn open_engine(path: &Path) -> WriteEngine {
    WriteEngine::open_rw(
        path,
        MetadataCacheConfig::default(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Continuation {
    Append,
    Commit,
    Drop,
}

#[derive(Clone, Copy, Debug)]
enum FailureTarget {
    Dimension,
    Eof,
    Header,
    Index,
    IndexAllocation,
    IndexEof,
    Padding,
    Raw,
}

#[derive(Clone, Copy, Debug)]
enum FailureMode {
    BarrierAfter,
    BarrierBefore,
    WriteAfter,
    WriteBefore,
}

struct FailureImage {
    inner: BufferedStorage<LoggedStore<FileBackend>>,
    target: FailureTarget,
    mode: FailureMode,
    armed: bool,
    failed: bool,
    eof: u64,
    index: Range<u64>,
    header: u64,
    dimension: u64,
    eof_writes: usize,
}

impl FailureImage {
    fn before_write(&mut self, offset: u64, bytes: &[u8]) -> Result<bool, StorageError<IoError>> {
        if offset == 0 {
            self.eof_writes += 1;
        }
        let target = match self.target {
            FailureTarget::Raw => offset == self.eof,
            FailureTarget::Padding => offset > self.eof && bytes.iter().all(|&byte| byte == 0),
            FailureTarget::Eof => offset == 0,
            FailureTarget::IndexEof => offset == 0 && self.eof_writes == 2,
            FailureTarget::IndexAllocation => bytes.starts_with(DATA_BLOCK_SIGNATURE),
            FailureTarget::Index => self.index.contains(&offset),
            FailureTarget::Header => offset == self.header,
            FailureTarget::Dimension => offset == self.dimension,
        };
        if target && !self.failed {
            self.armed = true;
            if matches!(self.mode, FailureMode::WriteBefore) {
                self.failed = true;
                return Err(StorageError::Backend(IoError::other(
                    "injected immediate write failure",
                )));
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn after_write(&mut self, target: bool) -> Result<(), StorageError<IoError>> {
        if target && matches!(self.mode, FailureMode::WriteAfter) {
            self.failed = true;
            return Err(StorageError::Backend(IoError::other(
                "injected immediate write failure",
            )));
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), StorageError<IoError>> {
        if self.armed && !self.failed && matches!(self.mode, FailureMode::BarrierBefore) {
            self.failed = true;
            return Err(StorageError::Backend(IoError::other(
                "injected immediate barrier failure",
            )));
        }
        self.inner.sync_data()?;
        if self.armed && !self.failed && matches!(self.mode, FailureMode::BarrierAfter) {
            self.failed = true;
            return Err(StorageError::Backend(IoError::other(
                "injected immediate barrier failure",
            )));
        }
        Ok(())
    }
}

impl FileImage for FailureImage {
    type Error = IoError;

    fn disk_bytes(&self) -> Result<Vec<u8>, StorageError<IoError>> {
        self.inner.disk_bytes()
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_disk_at(offset, bytes)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, StorageError<IoError>> {
        let target = self.before_write(self.inner.len(), bytes)?;
        let offset = self.inner.append(bytes)?;
        self.after_write(target)?;
        Ok(offset)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StorageError<IoError>> {
        let target = self.before_write(offset, bytes)?;
        self.inner.write_at(offset, bytes)?;
        self.after_write(target)
    }

    fn truncate(&mut self, length: u64) -> Result<(), StorageError<IoError>> {
        self.inner.truncate(length)
    }

    fn sync_data(&mut self) -> Result<(), StorageError<IoError>> {
        self.sync()
    }

    fn sync_all(&mut self) -> Result<(), StorageError<IoError>> {
        self.sync()
    }

    fn ordering_barrier(&mut self) -> Result<(), StorageError<IoError>> {
        self.sync()
    }

    fn flush(&mut self) -> Result<(), StorageError<IoError>> {
        self.sync()
    }

    fn discard_pending_writes(&mut self) {
        self.inner.discard_pending_writes();
    }

    fn discard_operation_writes(&mut self) {
        self.inner.discard_operation_writes();
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), StorageError<IoError>> {
        self.inner.set_write_buffering(mode)
    }
}

impl Source for FailureImage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buffer)
    }
}

const HEADER_STATISTICS_OFFSET: u64 = 12;
const DATA_BLOCK_SIGNATURE: &[u8; 4] = b"EADB";

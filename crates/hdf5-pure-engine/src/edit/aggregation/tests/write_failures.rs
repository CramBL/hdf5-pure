use alloc::sync::Arc;
use core::sync::atomic::AtomicBool;
use core::sync::atomic::Ordering;
use std::io::Error as IoError;
use std::io::ErrorKind;

use hdf5_pure_core::FileSpaceStrategy;
use rstest::rstest;
use test_util_hdf5::file_space;

use super::super::WriteEngine;
use crate::FileLocking;
use crate::error::Error;
use crate::image::BufferedStorage;
use crate::image::FaultyImage;
use crate::image::ImageFaults;
use crate::image::LoggedStore;
use crate::image::OperationFault;
use crate::image::SyncKind;
use crate::image::WriteBuffering;
use crate::image::WriteFault;
use crate::image::WriteKind;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

#[rstest]
fn failed_staged_write_restores_aggregate_state(
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("failed.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    builder.create_dataset("keep").with_data::<i32>(&[7]);
    builder.write(&path).unwrap();
    let end = std::fs::metadata(&path).unwrap().len();
    let mut engine = WriteEngine::open_torn_writes(&path, end..u64::MAX).unwrap();
    let original = engine.aggregation;
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[11; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/failed").unwrap(), dataset)
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected device write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(engine.aggregation, original);
    assert_eq!(engine.context.superblock().eof_address().get(), end);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), ["keep"]);
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [7]);
}

#[rstest]
fn failed_staged_write_restores_existing_aggregate_state(
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rollback_reserve.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    builder.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();
    let mut engine =
        WriteEngine::open_torn_writes(&path, start + 2_048 + 64..start + 2_048 + 128).unwrap();
    let mut first = DatasetBuilder::new("");
    first.with_data::<i32>(&[43; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/first").unwrap(), first)
        .unwrap();
    engine.commit().unwrap();
    let state = engine.aggregation;
    let mut second = DatasetBuilder::new("");
    second.with_data::<i32>(&[47; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/second").unwrap(), second)
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected reserved-storage write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(!engine.publication.attempted());
    assert_eq!(engine.aggregation, state);
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), ["first"]);
    assert_eq!(
        file.dataset("first").unwrap().read::<i32>().unwrap(),
        [43; 16]
    );
}

#[rstest]
fn failed_publish_keeps_consumed_aggregate_space(
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("publish.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    builder.create_dataset("keep").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_torn_writes(&path, 0..48).unwrap();
    let original = engine.aggregation;
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[13; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/values").unwrap(), dataset)
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::CommitInterrupted { source } = error else {
        panic!("expected CommitInterrupted after superblock write failure, got {error:?}");
    };
    let Error::Io(error) = *source else {
        panic!("expected device write failure, got {source:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(engine.publication.attempted());
    assert_ne!(engine.aggregation, original);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep"]);
}

#[rstest]
#[case::write_before(PublicationFailure::WriteBefore, false)]
#[case::write_after(PublicationFailure::WriteAfter, true)]
#[case::barrier(PublicationFailure::Barrier, true)]
fn aggregate_teardown_preserves_a_publication_after_transient_failure(
    #[case] failure: PublicationFailure,
    #[case] applied: bool,
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("transient.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    builder.create_dataset("keep").with_data::<i32>(&[41]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, length| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                length,
                MetadataCacheConfig::disabled(),
            ),
            TransientPublicationFaults {
                failure,
                publication_written: false,
                failed: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let initial_eof = engine.context.superblock().eof_address();
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[37; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/values").unwrap(), dataset)
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::CommitInterrupted { source } = error else {
        panic!("expected CommitInterrupted after superblock write failure, got {error:?}");
    };
    let Error::Io(error) = *source else {
        panic!("expected transient publication failure, got {source:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(engine.publication.attempted());
    let published = File::from_bytes(
        engine
            .image
            .read_exact_at(0, usize::try_from(engine.image.len()).unwrap())
            .unwrap(),
    )
    .unwrap();
    if applied {
        assert!(published.superblock().eof_address() > initial_eof);
    } else {
        assert_eq!(published.superblock().eof_address(), initial_eof);
    }
    assert_eq!(published.root().datasets().unwrap(), vec!["keep"]);
    assert!(!engine.aggregation.unwrap().publication_confirmed);
    let physical_size = engine.image.len();
    let issued = engine.disk_bytes().unwrap();
    assert!(matches!(
        engine.commit(),
        Err(Error::AllocationPublicationUncertain)
    ));
    assert!(!engine.aggregation.unwrap().publication_confirmed);
    assert!(matches!(
        engine.finalize_persist(),
        Err(Error::AllocationPublicationUncertain)
    ));
    assert!(matches!(
        engine.force_sync(),
        Err(Error::AllocationPublicationUncertain)
    ));
    assert_eq!(engine.disk_bytes().unwrap(), issued);
    let after_cleanup = engine.image.len();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep"]);
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [41]);
    assert_eq!(after_cleanup, physical_size);
}

#[rstest]
fn failed_non_persistent_tail_truncation_clears_confirmation_and_spare(
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::FsmAggr)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tail-truncate-failure.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    builder.create_dataset("keep").with_data::<i32>(&[41]);
    builder.write(&path).unwrap();
    let armed = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, length| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                length,
                MetadataCacheConfig::disabled(),
            ),
            TruncateFaults {
                armed: armed.clone(),
                failed: failed.clone(),
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[37; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/values").unwrap(), dataset)
        .unwrap();
    engine.commit().unwrap();
    assert!(engine.aggregation.unwrap().unused().next().is_some());
    let length_before = engine.image.len();
    armed.store(true, Ordering::Relaxed);
    let error = engine.finalize_persist().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected truncation I/O error, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(failed.load(Ordering::Relaxed));
    assert!(engine.publication.attempted());
    let state = engine.aggregation.unwrap();
    assert!(!state.publication_confirmed);
    assert!(state.unused().next().is_none());
    assert_eq!(engine.image.len(), length_before);
    let issued = engine.disk_bytes().unwrap();
    let retry_error = engine.finalize_persist().unwrap_err();
    assert!(
        matches!(retry_error, Error::AllocationPublicationUncertain),
        "{retry_error:?}"
    );
    assert_eq!(engine.image.len(), length_before);
    assert_eq!(engine.disk_bytes().unwrap(), issued);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [41]);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [37; 16]
    );
}

struct TruncateFaults {
    armed: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
}

impl ImageFaults for TruncateFaults {
    fn on_truncate(&mut self, _len: u64) -> OperationFault {
        if self.armed.load(Ordering::Relaxed) && !self.failed.swap(true, Ordering::Relaxed) {
            return OperationFault::FailBefore(IoError::other("injected tail truncation failure"));
        }
        OperationFault::Proceed
    }
}

struct TransientPublicationFaults {
    failure: PublicationFailure,
    publication_written: bool,
    failed: bool,
}

impl ImageFaults for TransientPublicationFaults {
    fn on_write(&mut self, kind: WriteKind, offset: u64, _bytes: &[u8]) -> WriteFault {
        if kind != WriteKind::WriteAt || offset != 0 {
            return WriteFault::Proceed;
        }
        if matches!(self.failure, PublicationFailure::WriteBefore) && !self.failed {
            self.failed = true;
            return WriteFault::FailBefore(IoError::other("transient publication write failure"));
        }
        self.publication_written = true;
        if matches!(self.failure, PublicationFailure::WriteAfter) && !self.failed {
            self.failed = true;
            return WriteFault::FailAfter(IoError::other("transient publication write failure"));
        }
        WriteFault::Proceed
    }

    fn on_sync(&mut self, kind: SyncKind) -> OperationFault {
        if kind == SyncKind::All
            && self.publication_written
            && matches!(self.failure, PublicationFailure::Barrier)
            && !self.failed
        {
            self.failed = true;
            return OperationFault::FailAfter(IoError::other(
                "transient publication barrier failure",
            ));
        }
        OperationFault::Proceed
    }
}

#[derive(Clone, Copy)]
enum PublicationFailure {
    Barrier,
    WriteAfter,
    WriteBefore,
}

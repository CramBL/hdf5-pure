use std::io::Error as IoError;
use std::io::ErrorKind;

use hdf5_pure_core::FileSpaceStrategy;
use rstest::rstest;
use test_util_hdf5::file_space;

use super::super::WriteEngine;
use crate::FileLocking;
use crate::error::Error;
use crate::error::FormatError;
use crate::image::BufferedStorage;
use crate::image::FileBackend;
use crate::image::FileImage;
use crate::image::LoggedStore;
use crate::image::StorageError;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::source::Source;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};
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
        .stage_created_dataset(&ObjectPathBuf::parse("/failed"), dataset)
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
        .stage_created_dataset(&ObjectPathBuf::parse("/first"), first)
        .unwrap();
    engine.commit().unwrap();
    let state = engine.aggregation;
    let mut second = DatasetBuilder::new("");
    second.with_data::<i32>(&[47; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/second"), second)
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
        .stage_created_dataset(&ObjectPathBuf::parse("/values"), dataset)
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("/keep"),
            &ObjectPathBuf::parse("/legacy_copy"),
        )
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected device write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(engine.publication.attempted());
    assert_ne!(engine.aggregation, original);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [13; 16]
    );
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
        Ok(Box::new(TransientPublicationImage {
            inner: BufferedStorage::new(
                LoggedStore::new(handle),
                length,
                MetadataCacheConfig::disabled(),
            ),
            failure,
            publication_written: false,
            failed: false,
        }))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[37; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/values"), dataset)
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("/keep"),
            &ObjectPathBuf::parse("/legacy_copy"),
        )
        .unwrap();
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected transient publication failure, got {error:?}");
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
    let expected = if applied {
        vec!["keep", "legacy_copy", "values"]
    } else {
        vec!["keep"]
    };
    assert_eq!(published.root().datasets().unwrap(), expected);
    if applied {
        assert_eq!(
            published.dataset("values").unwrap().read::<i32>().unwrap(),
            [37; 16]
        );
    }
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
    assert_eq!(file.root().datasets().unwrap(), expected);
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [41]);
    if applied {
        assert_eq!(
            file.dataset("values").unwrap().read::<i32>().unwrap(),
            [37; 16]
        );
    }
    assert_eq!(after_cleanup, physical_size);
}

struct TransientPublicationImage {
    inner: BufferedStorage<LoggedStore<FileBackend>>,
    failure: PublicationFailure,
    publication_written: bool,
    failed: bool,
}

impl FileImage for TransientPublicationImage {
    type Error = IoError;

    fn disk_bytes(&self) -> Result<Vec<u8>, StorageError<IoError>> {
        self.inner.disk_bytes()
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_disk_at(offset, bytes)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, StorageError<IoError>> {
        self.inner.append(bytes)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StorageError<IoError>> {
        if offset == 0 && matches!(self.failure, PublicationFailure::WriteBefore) && !self.failed {
            self.failed = true;
            return Err(StorageError::Backend(IoError::other(
                "transient publication write failure",
            )));
        }
        self.inner.write_at(offset, bytes)?;
        if offset == 0 {
            self.publication_written = true;
            if matches!(self.failure, PublicationFailure::WriteAfter) && !self.failed {
                self.failed = true;
                return Err(StorageError::Backend(IoError::other(
                    "transient publication write failure",
                )));
            }
        }
        Ok(())
    }

    fn truncate(&mut self, length: u64) -> Result<(), StorageError<IoError>> {
        self.inner.truncate(length)
    }

    fn sync_data(&mut self) -> Result<(), StorageError<IoError>> {
        self.inner.sync_data()
    }

    fn sync_all(&mut self) -> Result<(), StorageError<IoError>> {
        self.inner.sync_all()?;
        if self.publication_written
            && matches!(self.failure, PublicationFailure::Barrier)
            && !self.failed
        {
            self.failed = true;
            return Err(StorageError::Backend(IoError::other(
                "transient publication barrier failure",
            )));
        }
        Ok(())
    }

    fn ordering_barrier(&mut self) -> Result<(), StorageError<IoError>> {
        self.inner.ordering_barrier()
    }

    fn flush(&mut self) -> Result<(), StorageError<IoError>> {
        self.inner.flush()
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

impl Source for TransientPublicationImage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buffer)
    }
}

#[derive(Clone, Copy)]
enum PublicationFailure {
    Barrier,
    WriteAfter,
    WriteBefore,
}

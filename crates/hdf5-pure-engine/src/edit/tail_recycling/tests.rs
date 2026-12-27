use std::io::Error as IoError;
use std::io::ErrorKind;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceSettings;
use rstest::rstest;

use crate::Error;
use crate::File;
use crate::FileBuilder;
use crate::FileLocking;
use crate::edit::WriteEngine;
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
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};

#[rstest]
#[case::before_publication(Failure::BeforeFirstPublish, false)]
#[case::copy(Failure::TailCopy, true)]
#[case::publication(Failure::TailPublish, true)]
#[case::barrier(Failure::TailBarrier, true)]
fn tail_recycling_failure_preserves_committed_manager_sections(
    #[case] failure: Failure,
    #[case] updated: bool,
    #[values(false, true)] section_list: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("manager-failure.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder.set_attr("generation", AttrValue::I64(-1));
    builder.create_dataset("hole").with_data::<u8>(&[9; 8_192]);
    builder.create_dataset("keep").with_data::<u8>(&[7; 8_192]);
    let mut marker = builder.create_group("marker");
    let child = marker.create_group("child").finish();
    marker.add_group(child);
    builder.add_group(marker.finish());
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let signature: &'static [u8] = if section_list { b"FSSE" } else { b"FSHD" };
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            TailRecyclingFaults {
                failure,
                signature,
                publications: 0,
                failed: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine.delete(&ObjectPathBuf::parse("marker")).unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("keep"),
            &ObjectPathBuf::parse("copied"),
        )
        .unwrap();
    engine
        .set_group_attr(&ObjectPathBuf::root(), "generation", AttrValue::I64(7))
        .unwrap();
    let err = if matches!(failure, Failure::BeforeFirstPublish) {
        let Error::CommitInterrupted { source } = engine.commit().unwrap_err() else {
            panic!("expected CommitInterrupted wrapping injected I/O failure");
        };
        *source
    } else {
        engine.commit().unwrap();
        engine.finalize_persist().unwrap_err()
    };
    let Error::Io(err) = err else {
        panic!("expected injected I/O failure, got {err:?}");
    };
    assert_eq!(err.kind(), ErrorKind::Other);
    if engine.publication.attempted() {
        assert!(!engine.aggregation.unwrap().publication_confirmed);
        let issued = engine.issued_bytes();
        assert!(matches!(
            engine.finalize_persist(),
            Err(Error::AllocationPublicationUncertain)
        ));
        assert_eq!(engine.issued_bytes(), issued);
    }
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.root().attrs().unwrap()["generation"],
        AttrValue::I64(if updated { 7 } else { -1 })
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [7; 8_192]
    );
    assert!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .section_count()
            > 0
    );
    drop(file);
    let file = File::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [7; 8_192]
    );
    file.close().unwrap();
}

#[test]
fn empty_manager_recycling_recovers_exact_allocation_after_reopen() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("empty-manager.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder.create_dataset("hole").with_data::<u8>(&[9; 8_192]);
    builder.create_dataset("keep").with_data::<u8>(&[7; 8_192]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.delete(&ObjectPathBuf::parse("hole")).unwrap();
    engine.commit().unwrap();
    let mut replacement = DatasetBuilder::new("");
    replacement.with_data::<u8>(&[5; 8_192]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("replacement"), replacement)
        .unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    let owned = engine.persist.as_ref().unwrap().old_blocks.clone();
    engine.force_sync().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .section_count(),
        0
    );
    assert!(
        file.file_space_info()
            .unwrap()
            .unwrap()
            .manager_addrs()
            .iter()
            .all(|addr| *addr == DecodedRelativeAddress::Undefined)
    );
    assert_eq!(
        file.dataset("replacement").unwrap().read::<u8>().unwrap(),
        [5; 8_192]
    );
    drop(file);
    let engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert_eq!(engine.persist.as_ref().unwrap().old_blocks, owned);
}

#[derive(Clone, Copy)]
enum Failure {
    BeforeFirstPublish,
    TailBarrier,
    TailCopy,
    TailPublish,
}

struct TailRecyclingFaults {
    failure: Failure,
    signature: &'static [u8],
    publications: usize,
    failed: bool,
}

impl TailRecyclingFaults {
    fn error(&mut self) -> IoError {
        self.failed = true;
        IoError::other("tail recycling failure")
    }
}

impl ImageFaults for TailRecyclingFaults {
    fn on_write(&mut self, kind: WriteKind, offset: u64, bytes: &[u8]) -> WriteFault {
        if !self.failed {
            if kind == WriteKind::WriteAt
                && offset == 0
                && matches!(
                    (self.failure, self.publications),
                    (Failure::BeforeFirstPublish, 0) | (Failure::TailPublish, 1)
                )
            {
                return WriteFault::FailBefore(self.error());
            }
            if self.publications == 1
                && matches!(self.failure, Failure::TailCopy)
                && bytes.starts_with(self.signature)
            {
                return WriteFault::PartialThenFail {
                    prefix_len: bytes.len() / 2,
                    error: self.error(),
                };
            }
        }
        if kind == WriteKind::WriteAt && offset == 0 {
            self.publications += 1;
        }
        WriteFault::Proceed
    }

    fn on_sync(&mut self, kind: SyncKind) -> OperationFault {
        if kind == SyncKind::All
            && !self.failed
            && matches!((self.failure, self.publications), (Failure::TailBarrier, 2))
        {
            return OperationFault::FailAfter(self.error());
        }
        OperationFault::Proceed
    }
}

impl WriteEngine {
    fn issued_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; usize::try_from(self.image.len()).unwrap()];
        self.image.read_disk_at(0, &mut bytes).unwrap();
        bytes
    }
}

use alloc::sync::Arc;
use core::sync::atomic::AtomicBool;
use core::sync::atomic::Ordering;
use std::io::Error as IoError;
use std::io::ErrorKind;
use std::path::Path;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::ReturnedExtents;
use rstest::rstest;

use crate::Error;
use crate::File;
use crate::FileBuilder;
use crate::FileLocking;
use crate::PersistedFreeSpacePolicy;
use crate::chunk_index_inplace::Store as _;
use crate::edit::AppendBuilder;
use crate::edit::AppendTarget;
use crate::edit::WriteEngine;
use crate::edit::aggregation::AllocationClass;
use crate::edit::aggregation::ClassicAggregators;
use crate::edit::aggregation::Extent;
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
fn persistent_reuse_precedes_aggregates(
    #[values(0, 512)] userblock: u64,
    #[values(false, true)] immediate: bool,
    #[values(AllocationClass::Metadata, AllocationClass::Raw)] class: AllocationClass,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("precedence.h5");
    write_file(&path, userblock);
    let mut engine = open_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("scratch").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let expected = engine.space.allocate(ByteLength::new(64), class).unwrap();
    engine.space.return_allocation(expected, class);
    let policy = engine.aggregation.unwrap();
    let address = if immediate {
        let mut store = engine.store();
        let allocation = store.allocate(&[19; 64], class).unwrap();
        let address = allocation.range().start().get();
        store
            .publish_allocations()
            .unwrap()
            .confirm(allocation)
            .unwrap();
        address
    } else {
        let placement = engine.reserve(64, class).unwrap();
        engine.place(placement, &[19; 64]).unwrap()
    };
    assert_eq!(
        address,
        engine
            .address_map()
            .to_physical(expected.start())
            .unwrap()
            .get()
    );
    if !immediate {
        assert_eq!(engine.aggregation, Some(policy));
    } else {
        assert_eq!(
            engine.aggregation.unwrap().unused_bytes().unwrap(),
            ByteLength::new(0)
        );
    }
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [11; 4096]
    );
    assert!(
        !file
            .root()
            .datasets()
            .unwrap()
            .iter()
            .any(|path| path == "scratch")
    );
}

#[rstest]
fn active_spare_is_excluded_until_persistent_settlement(#[values(0, 512)] userblock: u64) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settlement.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.write(&path).unwrap();
    let mut engine = open_engine(&path);
    stage_dataset(&mut engine, "first", 37);
    engine.commit().unwrap();
    let spare = engine.aggregation.unwrap().unused().collect::<Vec<_>>();
    assert_eq!(spare.len(), 2);
    assert_eq!(engine.image.len(), engine.fsm_len);
    assert_spare_excluded(&engine, &spare);
    let before = engine.aggregation.unwrap();
    let placement = engine
        .reserve_aggregated(32, AllocationClass::Raw)
        .unwrap()
        .unwrap();
    engine.place(placement, &[43; 32]).unwrap();
    assert_eq!(engine.image.len(), engine.fsm_len);
    assert_ne!(engine.aggregation, Some(before));
    let mut anchor = DatasetBuilder::new("");
    anchor.with_data::<u8>(&[]);
    anchor.set_attr("padding", AttrValue::AsciiString("p".repeat(4_096)));
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("anchor").unwrap(), anchor)
        .unwrap();
    engine.commit().unwrap();
    let interior = engine
        .aggregation
        .unwrap()
        .policy
        .unused(AllocationClass::Raw)
        .unwrap();
    engine.finalize_persist().unwrap();
    assert_eq!(
        engine.aggregation.unwrap().policy,
        ClassicAggregators::new()
    );
    assert!(
        engine
            .space
            .reusable_sections()
            .any(|extent| { extent.start() <= interior.start() && extent.end() >= interior.end() })
    );
    let length = engine.image.len();
    engine.finalize_persist().unwrap();
    assert_eq!(engine.image.len(), length);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("first").unwrap().read::<u8>().unwrap(),
        [37; 64]
    );
    assert!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .any(|section| { section.range().contains(interior.range()) })
    );
}

#[rstest]
#[case::small_chunks(4, 600)]
#[case::large_chunks(4096, 8192)]
fn persistent_staged_edits_and_immediate_appends_survive_reopen(
    #[case] chunk: usize,
    #[case] end: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("lifecycle.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("values")
        .with_data::<u8>(&vec![7; chunk])
        .with_shape(&[chunk as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[chunk as u64]);
    builder.write(&path).unwrap();
    let mut engine = open_engine(&path);
    stage_dataset(&mut engine, "first", 37);
    engine.commit().unwrap();
    let mut batch = AppendBuilder::new();
    batch.append::<u8>(&vec![11; end - chunk]);
    engine
        .append_inplace_gathered(
            AppendTarget::Path(&ObjectPathBuf::parse("values").unwrap()),
            &batch,
        )
        .unwrap();
    stage_dataset(&mut engine, "last", 43);
    engine.commit().unwrap();
    let ownership = engine.storage_snapshot();
    assert_eq!(ownership.logical_size, ownership.physical_size);
    assert_eq!(ownership.unclassified_space, []);
    assert!(!ownership.free_space_manager_space.is_empty());
    assert_spare_excluded(
        &engine,
        &engine.aggregation.unwrap().unused().collect::<Vec<_>>(),
    );
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("first").unwrap().read::<u8>().unwrap(),
        [37; 64]
    );
    assert_eq!(
        file.dataset("last").unwrap().read::<u8>().unwrap(),
        [43; 64]
    );
    let mut expected = vec![7; chunk];
    expected.extend(vec![11; end - chunk]);
    assert_eq!(
        file.dataset("values").unwrap().read::<u8>().unwrap(),
        expected
    );
    drop(file);
    let mut engine = open_engine(&path);
    engine
        .delete(&ObjectPathBuf::parse("first").unwrap())
        .unwrap();
    engine.commit().unwrap();
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    let mut datasets = file.root().datasets().unwrap();
    datasets.sort_unstable();
    assert_eq!(datasets, ["last", "values"]);
    assert_eq!(
        file.dataset("values").unwrap().read::<u8>().unwrap(),
        expected
    );
}

#[rstest]
#[case::tail_write(Failure::TailWrite, false)]
#[case::before_publish(Failure::BeforePublish, true)]
#[case::after_publish(Failure::AfterPublish, true)]
#[case::barrier(Failure::Barrier, true)]
#[case::before_truncate(Failure::BeforeTruncate, true)]
#[case::after_truncate(Failure::AfterTruncate, true)]
fn persistent_settlement_failure_preserves_publication_order(
    #[case] failure: Failure,
    #[case] attempted: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("failure.h5");
    write_file(&path, 0);
    let armed = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            SettlementFaults {
                failure,
                armed: armed.clone(),
                failed: failed.clone(),
                published: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    stage_dataset(&mut engine, "first", 37);
    engine.commit().unwrap();
    engine
        .delete(&ObjectPathBuf::parse("scratch").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let vacant = engine.image.append(&vec![0; 16_384]).unwrap();
    engine.space.return_allocation(
        Extent::new(RelativeAddress::new(vacant), ByteLength::new(16_384)).unwrap(),
        AllocationClass::Raw,
    );
    engine.synchronize_aggregates().unwrap();
    let before = engine.aggregation;
    let prior = engine.image.len();
    armed.store(true, Ordering::Relaxed);
    let error = engine.finalize_persist().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected settlement I/O failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert!(failed.load(Ordering::Relaxed));
    assert_eq!(engine.publication.attempted(), attempted);
    if !attempted {
        assert_eq!(engine.aggregation, before);
        engine.finalize_persist().unwrap();
        assert!(engine.aggregation.unwrap().publication_confirmed);
    } else {
        assert!(!engine.aggregation.unwrap().publication_confirmed);
        let length = engine.image.len();
        let issued = engine.disk_bytes().unwrap();
        assert!(matches!(
            engine.finalize_persist(),
            Err(Error::AllocationPublicationUncertain)
        ));
        assert_eq!(engine.image.len(), length);
        assert_eq!(engine.disk_bytes().unwrap(), issued);
    }
    assert!(engine.image.len() <= prior);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [11; 4096]
    );
    assert_eq!(
        file.dataset("first").unwrap().read::<u8>().unwrap(),
        [37; 64]
    );
    file.persisted_free_sections().unwrap().unwrap();
}

#[rstest]
#[case::below(49, false)]
#[case::equal(48, true)]
#[case::above(47, true)]
fn abandoned_persistent_spare_uses_threshold(#[case] threshold: u64, #[case] tracked: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("threshold.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(threshold),
    );
    builder.write(&path).unwrap();
    let mut engine = open_engine(&path);
    let start = engine.image.len();
    for (class, bytes) in [
        (AllocationClass::Metadata, vec![19; 2000]),
        (AllocationClass::Raw, vec![23; 64]),
        (AllocationClass::Metadata, vec![29; 64]),
    ] {
        let placement = engine
            .reserve_aggregated(bytes.len() as u64, class)
            .unwrap()
            .unwrap();
        engine.place(placement, &bytes).unwrap();
    }
    let extent = Extent::new(RelativeAddress::new(start + 2000), ByteLength::new(48)).unwrap();
    assert_eq!(
        engine.space.reusable_sections().collect::<Vec<_>>(),
        if tracked { vec![extent] } else { vec![] }
    );
    assert!(engine.aggregation.unwrap().manager_dirty);
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    let free = file.persisted_free_sections().unwrap().unwrap();
    assert_eq!(
        free.sections()
            .any(|section| section.range().contains(extent.range())),
        tracked
    );
}

#[rstest]
#[case::tail_write(Failure::TailWrite, false)]
#[case::before_publish(Failure::BeforePublish, true)]
#[case::after_publish(Failure::AfterPublish, true)]
#[case::barrier(Failure::Barrier, true)]
fn ownership_publication_failure_preserves_known_free_space(
    #[case] failure: Failure,
    #[case] attempted: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("reserve_failure.h5");
    write_file(&path, 0);
    let armed = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            SettlementFaults {
                failure,
                armed: armed.clone(),
                failed: failed.clone(),
                published: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("scratch").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let before = engine.aggregation;
    let free = engine.space.reusable_sections().collect::<Vec<_>>();
    let mut store = engine.store();
    let allocation = store.allocate(&[13; 64], AllocationClass::Raw).unwrap();
    armed.store(true, Ordering::Relaxed);
    let Err(error) = store.publish_allocations() else {
        panic!("expected ownership publication failure");
    };
    let Error::Io(error) = error else {
        panic!("expected ownership publication failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(engine.publication.attempted(), attempted);
    if !attempted {
        assert_eq!(engine.aggregation, before);
        assert_eq!(engine.space.reusable_sections().collect::<Vec<_>>(), free);
        let mut store = engine.store();
        let replacement = store.allocate(&[13; 64], AllocationClass::Raw).unwrap();
        assert_eq!(replacement.range(), allocation.range());
        store
            .publish_allocations()
            .unwrap()
            .confirm(replacement)
            .unwrap();
        engine.finalize_persist().unwrap();
    } else {
        assert!(matches!(
            engine.finalize_persist(),
            Err(Error::AllocationPublicationUncertain)
        ));
    }
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [11; 4096]
    );
    file.persisted_free_sections().unwrap().unwrap();
}

#[rstest]
#[case::manager_write(Failure::ManagerWrite, false, false)]
#[case::before_publish(Failure::BeforePublish, true, false)]
#[case::after_publish(Failure::AfterPublish, true, true)]
#[case::barrier(Failure::Barrier, true, true)]
fn releasing_spare_for_a_deletion_preserves_ownership_on_failure(
    #[case] failure: Failure,
    #[case] attempted: bool,
    #[case] persisted: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deletion_failure.h5");
    write_file(&path, 0);
    let armed = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            SettlementFaults {
                failure,
                armed: armed.clone(),
                failed: failed.clone(),
                published: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let mut first = DatasetBuilder::new("");
    first.with_data::<u8>(&[37; 2_000]);
    first.set_attr("padding", AttrValue::AsciiString("p".repeat(1_550)));
    engine
        .create_group(&ObjectPathBuf::parse("empty").unwrap())
        .unwrap();
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("first").unwrap(), first)
        .unwrap();
    engine.commit().unwrap();
    let before = engine.aggregation;
    assert_eq!(before.unwrap().unused().count(), 2);
    engine
        .delete(&ObjectPathBuf::parse("first").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let before_finalize = engine.aggregation;
    let before_finalize_eof = engine.context.superblock().eof_address();
    let before_finalize_ext = engine.context.superblock().superblock_extension_address();
    armed.store(true, Ordering::Relaxed);
    let error = engine.finalize_persist().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected deletion finalization failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(engine.publication.attempted(), attempted);
    if !attempted {
        assert_eq!(engine.aggregation, before_finalize);
    } else {
        assert_eq!(engine.aggregation.unwrap().unused().count(), 0);
        assert!(!engine.aggregation.unwrap().publication_confirmed);
    }
    drop(engine);
    let file = File::open(&path).unwrap();
    let mut datasets = file.root().datasets().unwrap();
    datasets.sort_unstable();
    if persisted {
        assert!(
            file.superblock().eof_address() != before_finalize_eof
                || file.superblock().superblock_extension_address() != before_finalize_ext,
            "persisted publication must advance superblock EOF or extension address"
        );
    } else {
        assert_eq!(file.superblock().eof_address(), before_finalize_eof);
        assert_eq!(
            file.superblock().superblock_extension_address(),
            before_finalize_ext
        );
    }
    assert_eq!(datasets, vec!["keep", "scratch"]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [11; 4096]
    );
    assert_eq!(
        file.dataset("scratch").unwrap().read::<u8>().unwrap(),
        [7; 4096]
    );
    file.persisted_free_sections().unwrap().unwrap();
}

#[test]
fn synchronize_aggregates_advances_or_preserves_aggregate_eoa() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sync-aggregates.h5");
    write_file(&path, 0);
    let mut engine = open_engine(&path);
    let external = engine.image.append(&[0x5A; 256]).unwrap();
    let after_external = engine.image.len();
    assert_eq!(after_external, external + 256);
    assert!(engine.aggregation.unwrap().eoa().get() < after_external);
    engine.synchronize_aggregates().unwrap();
    assert_eq!(
        engine.aggregation.unwrap().eoa(),
        RelativeAddress::new(after_external)
    );
    let placement = engine
        .reserve_aggregated(64, AllocationClass::Raw)
        .unwrap()
        .unwrap();
    assert!(placement.address() >= after_external);
    let reserved_eoa = engine.aggregation.unwrap().eoa();
    assert!(reserved_eoa.get() > engine.image.len());
    engine.synchronize_aggregates().unwrap();
    assert_eq!(engine.aggregation.unwrap().eoa(), reserved_eoa);
    drop(engine);
}

#[test]
fn release_aggregates_for_tail_retains_spare_when_to_free_is_empty() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("release-tail-empty.h5");
    write_file(&path, 0);
    let mut engine = open_engine(&path);
    let placement = engine
        .reserve_aggregated(64, AllocationClass::Raw)
        .unwrap()
        .unwrap();
    let raw_start = engine.place(placement, &[13; 64]).unwrap();
    engine.space.return_allocation(
        Extent::new(RelativeAddress::new(raw_start), ByteLength::new(64)).unwrap(),
        AllocationClass::Raw,
    );
    let before = engine.aggregation;
    let mut to_free = ReturnedExtents::default();
    engine.release_aggregates_for_tail(&mut to_free).unwrap();
    assert_eq!(engine.aggregation, before);
    assert!(to_free.is_empty());
    drop(engine);
}

#[test]
fn release_aggregates_for_tail_retains_spare_for_interior_dead_bytes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("release-tail-interior.h5");
    write_file(&path, 0);
    let mut engine = open_engine(&path);
    let anchor = engine.image.append(&[1; 128]).unwrap();
    engine.synchronize_aggregates().unwrap();
    let placement = engine
        .reserve_aggregated(64, AllocationClass::Raw)
        .unwrap()
        .unwrap();
    engine.place(placement, &[13; 64]).unwrap();
    let before = engine.aggregation;
    let interior = Extent::new(RelativeAddress::new(anchor), ByteLength::new(64)).unwrap();
    let mut to_free = ReturnedExtents::default();
    to_free.insert(interior, FreeClass::Dead).unwrap();
    engine.release_aggregates_for_tail(&mut to_free).unwrap();
    assert_eq!(engine.aggregation, before);
    assert_eq!(
        to_free.into_iter().collect::<Vec<_>>(),
        [(interior, FreeClass::Dead)]
    );
    drop(engine);
}

#[test]
fn release_aggregates_for_tail_surrenders_spare_when_dead_suffix_extends_tail() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("release-tail-surrender.h5");
    write_file(&path, 0);
    let mut engine = open_engine(&path);
    let placement = engine
        .reserve_aggregated(64, AllocationClass::Raw)
        .unwrap()
        .unwrap();
    let raw_start = engine.place(placement, &[13; 64]).unwrap();
    let before = engine.aggregation.unwrap();
    let spare = before.unused().collect::<Vec<_>>();
    assert_eq!(spare.len(), 1);
    assert!(!before.manager_dirty);
    let dead = Extent::new(RelativeAddress::new(raw_start), ByteLength::new(64)).unwrap();
    let mut to_free = ReturnedExtents::default();
    to_free.insert(dead, FreeClass::Dead).unwrap();
    engine.release_aggregates_for_tail(&mut to_free).unwrap();
    let after = engine.aggregation.unwrap();
    assert_eq!(after.policy, ClassicAggregators::new());
    assert!(after.manager_dirty);
    assert_eq!(after.eoa(), before.eoa());
    assert_eq!(after.publication_confirmed, before.publication_confirmed);
    assert_eq!(
        to_free.into_iter().collect::<Vec<_>>(),
        [(dead, FreeClass::Dead), (spare[0], FreeClass::Dead)]
    );
    drop(engine);
}

#[derive(Clone, Copy)]
enum Failure {
    AfterPublish,
    AfterTruncate,
    Barrier,
    BeforePublish,
    BeforeTruncate,
    ManagerWrite,
    TailWrite,
}

struct SettlementFaults {
    failure: Failure,
    armed: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    published: bool,
}

impl SettlementFaults {
    fn error(&self) -> IoError {
        self.failed.store(true, Ordering::Relaxed);
        IoError::other("persistent aggregate settlement failure")
    }

    fn enabled(&self) -> bool {
        self.armed.load(Ordering::Relaxed) && !self.failed.load(Ordering::Relaxed)
    }
}

impl ImageFaults for SettlementFaults {
    fn on_write(&mut self, kind: WriteKind, offset: u64, bytes: &[u8]) -> WriteFault {
        if self.enabled() {
            if kind == WriteKind::WriteAt
                && offset == 0
                && matches!(self.failure, Failure::BeforePublish)
            {
                return WriteFault::FailBefore(self.error());
            }
            if matches!(self.failure, Failure::TailWrite)
                && (kind == WriteKind::Append || offset != 0)
            {
                return WriteFault::FailBefore(self.error());
            }
            if matches!(self.failure, Failure::ManagerWrite) && bytes.starts_with(FSHD_SIGNATURE) {
                return WriteFault::FailBefore(self.error());
            }
        }
        if kind == WriteKind::WriteAt && offset == 0 && self.armed.load(Ordering::Relaxed) {
            self.published = true;
            if self.enabled() && matches!(self.failure, Failure::AfterPublish) {
                return WriteFault::FailAfter(self.error());
            }
        }
        WriteFault::Proceed
    }

    fn on_truncate(&mut self, _len: u64) -> OperationFault {
        if !self.enabled() {
            return OperationFault::Proceed;
        }
        match self.failure {
            Failure::BeforeTruncate => OperationFault::FailBefore(self.error()),
            Failure::AfterTruncate => OperationFault::FailAfter(self.error()),
            Failure::AfterPublish
            | Failure::Barrier
            | Failure::BeforePublish
            | Failure::ManagerWrite
            | Failure::TailWrite => OperationFault::Proceed,
        }
    }

    fn on_sync(&mut self, kind: SyncKind) -> OperationFault {
        if kind == SyncKind::All
            && self.enabled()
            && self.published
            && matches!(self.failure, Failure::Barrier)
        {
            return OperationFault::FailAfter(self.error());
        }
        OperationFault::Proceed
    }
}

fn assert_spare_excluded(engine: &WriteEngine, spare: &[Extent]) {
    let owned = engine.storage_snapshot();
    for extent in spare {
        let start = engine
            .context
            .address_map()
            .to_physical(extent.start())
            .unwrap()
            .get();
        assert!(
            owned
                .free_space_manager_space
                .iter()
                .all(|&(at, len)| { start + extent.len().get() <= at || at + len <= start })
        );
        let file = File::from_bytes(
            engine
                .image
                .read_exact_at(0, usize::try_from(engine.image.len()).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert!(
            file.persisted_free_sections()
                .unwrap()
                .unwrap()
                .sections()
                .all(|section| { !section.range().overlaps(extent.range()) })
        );
    }
}

fn stage_dataset(engine: &mut WriteEngine, path: &str, value: u8) {
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<u8>(&[value; 64]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse(path).unwrap(), dataset)
        .unwrap();
}

fn write_file(path: &Path, userblock: u64) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder
        .create_dataset("scratch")
        .with_data::<u8>(&[7; 4096]);
    builder.create_dataset("keep").with_data::<u8>(&[11; 4096]);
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

// The "Free-space Index" section of format specification version 4.0 defines this signature.
const FSHD_SIGNATURE: &[u8; 4] = b"FSHD";

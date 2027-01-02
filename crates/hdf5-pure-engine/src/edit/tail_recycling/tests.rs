use std::io::Error as IoError;
use std::io::ErrorKind;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private as format_private;
use hdf5_pure_space::__private::ReturnedExtents;
use rstest::rstest;

use super::FlatProjection;
use super::FreeExtent;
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
#[case::before_publication(Failure::BeforeFirstPublish, false, true)]
#[case::preserve_header_copy(Failure::PreserveCopy(FSHD_SIGNATURE), true, false)]
#[case::preserve_section_list_copy(Failure::PreserveCopy(FSSE_SIGNATURE), true, false)]
#[case::preserve_publication(Failure::PreservePublish, true, true)]
#[case::preserve_barrier(Failure::PreserveBarrier, true, true)]
#[case::recycle_header_copy(Failure::RecycleCopy(FSHD_SIGNATURE), true, true)]
#[case::recycle_section_list_copy(Failure::RecycleCopy(FSSE_SIGNATURE), true, true)]
#[case::recycle_publication(Failure::RecyclePublish, true, true)]
#[case::recycle_barrier(Failure::RecycleBarrier, true, true)]
fn tail_recycling_failure_preserves_committed_manager_sections(
    #[case] failure: Failure,
    #[case] updated: bool,
    #[case] publication_attempted: bool,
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
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    let marker = builder.create_group("marker");
    marker.create_group("child");
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let mut engine = WriteEngine::open_imaged(&path, FileLocking::Enabled, |handle, len| {
        Ok(Box::new(FaultyImage::new(
            BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            ),
            TailRecyclingFaults {
                failure,
                publications: 0,
                failed: false,
            },
        )))
    })
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("marker").unwrap())
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("keep").unwrap(),
            &ObjectPathBuf::parse("copied").unwrap(),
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
        assert!(engine.recyclable_flat_tail().is_some());
        engine.finalize_persist().unwrap_err()
    };
    let Error::Io(err) = err else {
        panic!("expected injected I/O failure, got {err:?}");
    };
    assert_eq!(err.kind(), ErrorKind::Other);
    assert_eq!(engine.publication.attempted(), publication_attempted);
    if publication_attempted {
        assert!(!engine.aggregation.unwrap().publication_confirmed);
        let issued = engine.issued_bytes();
        let retry_err = engine.finalize_persist().unwrap_err();
        assert!(
            matches!(retry_err, Error::AllocationPublicationUncertain),
            "{retry_err:?}"
        );
        assert_eq!(engine.issued_bytes(), issued);
    }
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        crate::reader::attrs_map(file.root().attrs().unwrap())["generation"],
        AttrValue::I64(if updated { 7 } else { -1 })
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![7; 8_192]
    );
    if updated {
        assert_eq!(
            file.dataset("copied").unwrap().read::<u8>().unwrap(),
            vec![7; 8_192]
        );
    }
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
        vec![7; 8_192]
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
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine
        .delete(&ObjectPathBuf::parse("hole").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let mut replacement = DatasetBuilder::new("");
    replacement.with_data::<u8>(&vec![5; 8_192]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("replacement").unwrap(), replacement)
        .unwrap();
    engine.commit().unwrap();
    let target = engine.recyclable_flat_tail().unwrap();
    let len_before = engine.image.len();
    engine.finalize_persist().unwrap();
    let owned = engine.persist.as_ref().unwrap().old_blocks.clone();
    assert_eq!(owned, vec![target]);
    assert_eq!(
        engine.context.superblock().superblock_extension_address(),
        Some(target.start())
    );
    let expected_eof = engine
        .context
        .address_map()
        .to_physical(owned[0].end())
        .unwrap()
        .get();
    assert!(expected_eof <= len_before);
    assert_eq!(engine.image.len(), expected_eof);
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
        vec![5; 8_192]
    );
    drop(file);
    let engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert_eq!(engine.persist.as_ref().unwrap().old_blocks, owned);
}

#[test]
fn repeated_fsm_aggr_finalizations_recycle_sub_threshold_tail_at_bounded_size() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("repeated-recycle.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder.set_attr("generation", AttrValue::I64(0));
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let mut steady_len = None;
    for generation in 1_i64..=5 {
        let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let group_name = format!("tmp_{generation}");
        engine
            .create_group(&ObjectPathBuf::parse(&group_name).unwrap())
            .unwrap();
        engine
            .set_group_attr(
                &ObjectPathBuf::root(),
                "generation",
                AttrValue::I64(generation),
            )
            .unwrap();
        engine.commit().unwrap();
        let commit_target = engine.recyclable_flat_tail().unwrap();
        let len_before_finalize = engine.image.len();
        engine.finalize_persist().unwrap();
        assert_eq!(
            engine.persist.as_ref().unwrap().old_blocks,
            vec![commit_target]
        );
        assert_eq!(
            engine.context.superblock().superblock_extension_address(),
            Some(commit_target.start())
        );
        assert!(engine.aggregation.unwrap().unused().next().is_none());
        assert!(engine.image.len() <= len_before_finalize);

        engine
            .delete(&ObjectPathBuf::parse(&group_name).unwrap())
            .unwrap();
        engine.commit().unwrap();
        let delete_target = engine.recyclable_flat_tail().unwrap();
        let len_before_delete_finalize = engine.image.len();
        engine.finalize_persist().unwrap();
        assert_eq!(
            engine.persist.as_ref().unwrap().old_blocks,
            vec![delete_target]
        );
        assert_eq!(
            engine.context.superblock().superblock_extension_address(),
            Some(delete_target.start())
        );
        assert!(engine.aggregation.unwrap().unused().next().is_none());
        assert!(engine.image.len() <= len_before_delete_finalize);
        let final_len = engine.image.len();
        if let Some(expected_len) = steady_len {
            assert_eq!(final_len, expected_len);
        } else {
            steady_len = Some(final_len);
        }
        engine.force_sync().unwrap();
        drop(engine);
    }

    let file = File::open(&path).unwrap();
    assert_eq!(
        crate::reader::attrs_map(file.root().attrs().unwrap())["generation"],
        AttrValue::I64(5)
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        vec![7; 8_192]
    );
    assert!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .section_count()
            > 0
    );
    drop(file);
}

#[test]
fn recyclable_flat_tail_rejects_paged_strategy() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("paged-persist.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(16_384),
    );
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![1; 8_192]);
    builder.write(&path).unwrap();

    let engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert!(engine.recyclable_flat_tail().is_none());
    drop(engine);
}

#[test]
fn recyclable_flat_tail_checks_threshold_contiguity_and_manager_fit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("eligibility.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let target = engine.recyclable_flat_tail().unwrap();
    let ext_addr = engine
        .context
        .superblock()
        .superblock_extension_address()
        .unwrap();
    let ext_phys = engine.context.address_map().to_physical(ext_addr).unwrap();
    let ext_len: u64 = engine
        .oh_chunk_spans(ext_phys)
        .unwrap()
        .iter()
        .map(|span| span.length())
        .sum();
    let min_manager = format_private::free_space_manager_header_len(engine.widths());
    let min_target_len = ext_len + min_manager;

    engine.persist.as_mut().unwrap().threshold = target.len();
    assert!(engine.recyclable_flat_tail().is_none());

    engine.persist.as_mut().unwrap().threshold = ByteLength::new(target.len().get() + 1);
    assert_eq!(engine.recyclable_flat_tail(), Some(target));

    engine.persist.as_mut().unwrap().threshold = ByteLength::new(4_096);
    let split = target.len().get() / 2;
    let first = FreeExtent::new(target.start(), ByteLength::new(split)).unwrap();
    let second = FreeExtent::new(first.end(), ByteLength::new(target.len().get() - split)).unwrap();
    engine.persist.as_mut().unwrap().old_blocks = vec![second, first];
    assert_eq!(engine.recyclable_flat_tail(), Some(target));

    let gapped = FreeExtent::new(
        first.end().checked_add(1).unwrap(),
        ByteLength::new(target.len().get() - split),
    )
    .unwrap();
    engine.persist.as_mut().unwrap().old_blocks = vec![first, gapped];
    assert!(engine.recyclable_flat_tail().is_none());

    let too_small = FreeExtent::new(target.start(), ByteLength::new(min_target_len - 1)).unwrap();
    engine.persist.as_mut().unwrap().old_blocks = vec![too_small];
    assert!(engine.recyclable_flat_tail().is_none());

    let exact_min = FreeExtent::new(target.start(), ByteLength::new(min_target_len)).unwrap();
    engine.persist.as_mut().unwrap().old_blocks = vec![exact_min];
    assert_eq!(engine.recyclable_flat_tail(), Some(exact_min));
    drop(engine);

    let empty_path = directory.path().join("eligibility-empty.h5");
    let mut empty_builder = FileBuilder::new();
    empty_builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    empty_builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    empty_builder.write(&empty_path).unwrap();
    let engine = WriteEngine::open_with_locking(&empty_path, FileLocking::Enabled).unwrap();
    let empty_target = engine.recyclable_flat_tail().unwrap();
    assert!(empty_target.len().get() < min_target_len);
    drop(engine);
}

#[test]
fn recycled_tail_layout_enforces_target_capacity_and_eoa_shortening() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("layout-boundaries.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let ext_len = 128_u64;
    let empty_returned = ReturnedExtents::default();
    let base_eoa = engine.end_of_allocation().unwrap();
    let (probe_post, _) = engine
        .flat_post_free(base_eoa, &empty_returned, &[])
        .unwrap();
    let projection = FlatProjection::new(probe_post, engine.context.widths()).unwrap();
    let needed = ext_len + projection.managers().encoded_len();
    assert!(projection.managers().encoded_len() > 0);

    let start = RelativeAddress::new(base_eoa.get() + 256);

    let undersized = FreeExtent::new(start, ByteLength::new(needed - 1)).unwrap();
    assert!(
        engine
            .recycled_tail_layout(undersized.end(), &empty_returned, &[], ext_len, undersized)
            .unwrap()
            .is_none()
    );

    let exact = FreeExtent::new(start, ByteLength::new(needed)).unwrap();
    let (_, _, placed_at, length, eoa) = engine
        .recycled_tail_layout(exact.end(), &empty_returned, &[], ext_len, exact)
        .unwrap()
        .unwrap()
        .into_parts();
    assert_eq!(placed_at, Some(exact.start()));
    assert_eq!(length, needed);
    assert_eq!(eoa, exact.end());

    let oversized = FreeExtent::new(start, ByteLength::new(needed + 64)).unwrap();
    let (_, _, placed_at, length, eoa) = engine
        .recycled_tail_layout(oversized.end(), &empty_returned, &[], ext_len, oversized)
        .unwrap()
        .unwrap()
        .into_parts();
    assert_eq!(placed_at, Some(oversized.start()));
    assert_eq!(length, oversized.len().get());
    assert_eq!(eoa, oversized.end());
    drop(engine);

    let empty_path = directory.path().join("layout-empty.h5");
    let mut empty_builder = FileBuilder::new();
    empty_builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    empty_builder
        .create_dataset("keep")
        .with_data::<u8>(&vec![7; 8_192]);
    empty_builder.write(&empty_path).unwrap();
    let empty_engine = WriteEngine::open_with_locking(&empty_path, FileLocking::Enabled).unwrap();
    let empty_base = empty_engine.end_of_allocation().unwrap();
    let empty_target = FreeExtent::new(
        RelativeAddress::new(empty_base.get() + 256),
        ByteLength::new(ext_len + 64),
    )
    .unwrap();

    let (_, _, placed_at, length, eoa) = empty_engine
        .recycled_tail_layout(
            empty_target.end(),
            &empty_returned,
            &[],
            ext_len,
            empty_target,
        )
        .unwrap()
        .unwrap()
        .into_parts();
    assert_eq!(placed_at, Some(empty_target.start()));
    assert_eq!(length, ext_len);
    assert_eq!(eoa, empty_target.start().checked_add(ext_len).unwrap());

    let beyond = empty_target.end().checked_add(128).unwrap();
    let (_, _, placed_at, length, eoa) = empty_engine
        .recycled_tail_layout(beyond, &empty_returned, &[], ext_len, empty_target)
        .unwrap()
        .unwrap()
        .into_parts();
    assert_eq!(placed_at, Some(empty_target.start()));
    assert_eq!(length, ext_len);
    assert_eq!(eoa, beyond);
    drop(empty_engine);
}

#[test]
fn recycle_flat_tail_falls_back_to_fresh_allocation_when_managers_outgrow_target() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("recycle-overflow.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(4_096),
    );
    builder
        .create_dataset("a_seed")
        .with_data::<u8>(&vec![9; 8_192]);
    builder
        .create_dataset("b_keep")
        .with_data::<u8>(&[8; 1_024]);
    for index in 0_u8..6 {
        let drop_len = 4_096 + usize::from(index) * 64;
        builder
            .create_dataset(&format!("d_{index}_drop"))
            .with_data::<u8>(&vec![index + 1; drop_len]);
        builder
            .create_dataset(&format!("d_{index}_keep"))
            .with_data::<u8>(&[index + 10; 1_024]);
    }
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("a_seed").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    for index in 0_u8..6 {
        engine
            .delete(&ObjectPathBuf::parse(&format!("d_{index}_drop")).unwrap())
            .unwrap();
    }
    engine.commit().unwrap();

    let target = engine.recyclable_flat_tail().unwrap();
    engine.finalize_persist().unwrap();
    let owned = engine.persist.as_ref().unwrap().old_blocks.clone();
    assert_eq!(owned.len(), 1);
    assert!(owned[0].len() > target.len());
    assert_ne!(owned[0].start(), target.start());
    engine.force_sync().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("b_keep").unwrap().read::<u8>().unwrap(),
        [8; 1_024]
    );
    for index in 0_u8..6 {
        assert_eq!(
            file.dataset(&format!("d_{index}_keep"))
                .unwrap()
                .read::<u8>()
                .unwrap(),
            [index + 10; 1_024]
        );
    }
    assert!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .section_count()
            >= 7
    );
    drop(file);

    let file = File::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("d_0_keep").unwrap().read::<u8>().unwrap(),
        [10; 1_024]
    );
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum Failure {
    BeforeFirstPublish,
    PreserveBarrier,
    PreserveCopy(&'static [u8]),
    PreservePublish,
    RecycleBarrier,
    RecycleCopy(&'static [u8]),
    RecyclePublish,
}

struct TailRecyclingFaults {
    failure: Failure,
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
                    (Failure::BeforeFirstPublish, 0)
                        | (Failure::PreservePublish, 1)
                        | (Failure::RecyclePublish, 2)
                )
            {
                return WriteFault::FailBefore(self.error());
            }
            if let (Failure::PreserveCopy(signature), 1) | (Failure::RecycleCopy(signature), 2) =
                (self.failure, self.publications)
                && bytes.starts_with(signature)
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
            && matches!(
                (self.failure, self.publications),
                (Failure::PreserveBarrier, 2) | (Failure::RecycleBarrier, 3)
            )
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

// Section `subsec_fmt4_infra_freespaceindex`, version 4.0, defines the Free-space Manager Header
// and Free-space Section Information signatures.
const FSHD_SIGNATURE: &[u8; 4] = b"FSHD";
const FSSE_SIGNATURE: &[u8; 4] = b"FSSE";

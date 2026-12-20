//! Commit rollback, append publication, buffering, and synchronization.

use std::io::ErrorKind;

use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::__private::SuperblockStatusFlagsExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SuperblockStatusFlags;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::superblock::LocatedSuperblock;
use rstest::rstest;
use test_util::disk_log;
use test_util::identity::Fixture as IdentityFixture;
use test_util_hdf5::assertion::StatusOpen;
use test_util_hdf5::file_space;
use test_util_hdf5::identity;
use test_util_hdf5::reader::ReadBackend;

use super::common;
use crate::ContiguousStorage;
use crate::Layout;
use crate::PersistedFreeSpacePolicy;
use crate::edit::AppendBuilder;
use crate::edit::AppendTarget;
use crate::edit::SyncPolicy;
use crate::edit::WRITE_GATHER_BYTES;
use crate::edit::WriteEngine;
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::FileSpaceStrategy;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};
use crate::writer::FileBuilder;

#[test]
fn failed_chunk_reservations_preserve_the_published_tree_and_reusable_space() {
    use hdf5_pure_core::OffsetWidth;
    use test_util::disk_log::IoEvent;

    use crate::FileAccessProperties;

    let path = test_util::temp::temp_path("chunk-reservation-limit.h5");
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(OffsetWidth::Two)
        .with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(1)
                .with_page_size(FileSpacePageSize::try_from(512).unwrap()),
        );
    builder.create_dataset("hole").with_data::<u8>(&[7; 1_024]);
    builder.create_dataset("kept").with_data::<u8>(&[11, 13]);
    builder.write(&path).unwrap();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(hole),
        size,
    } = file.dataset("hole").unwrap().layout().unwrap()
    else {
        panic!("expected an allocated hole");
    };
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.sync().unwrap();
    let before = std::fs::read(&path).unwrap();
    let free = file.reusable_free_sections().unwrap();
    let reusable = |start, length| {
        free.sections().iter().any(|section| {
            section.address().get() <= start && start + length <= section.end_address().get()
        })
    };
    assert!(
        reusable(hole.get(), size),
        "deleted allocation is absent from {free:?}"
    );

    file.root()
        .create_dataset("too_large", |dataset| {
            dataset
                .with_data::<u8>(&vec![17; 65_536])
                .with_chunks(&[512]);
        })
        .unwrap();
    disk_log::start();
    let error = file.commit().unwrap_err();
    let failed = disk_log::finish();
    let Error::Format(error) = error else {
        panic!("unexpected error: {error:?}")
    };
    assert_eq!(
        error,
        FormatError::AddressTooLarge {
            address: 65_536,
            offset_size: 2
        }
    );
    let issued_write = failed
        .events
        .iter()
        .any(|event| matches!(event, IoEvent::Write { .. }));
    assert!(!issued_write);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(file.reusable_free_sections().unwrap(), free);
    assert!(!file.has_staged_edits());
    assert_eq!(file.root().datasets().unwrap(), ["kept"]);
    assert_eq!(
        file.dataset("kept").unwrap().read::<u8>().unwrap(),
        [11, 13]
    );

    file.root()
        .create_dataset("fit", |dataset| {
            dataset.with_data::<u8>(&[19; 512]).with_chunks(&[512]);
        })
        .unwrap();
    file.commit().unwrap();
    let chunks = file.dataset("fit").unwrap().chunks().unwrap();
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    assert!(
        reusable(chunk.address().get(), chunk.storage_size()),
        "{chunk:?} did not reuse {free:?}"
    );
    file.close().unwrap();
    let reopened = File::open(&path).unwrap();
    let fit = reopened.dataset("fit").unwrap().read::<u8>().unwrap();
    let kept = reopened.dataset("kept").unwrap().read::<u8>().unwrap();
    assert_eq!(fit, [19; 512]);
    assert_eq!(kept, [11, 13]);
}

#[rstest]
#[case::before_publication(false)]
#[case::after_publication(true)]
fn failed_mixed_overwrites_restore_old_values_before_publication_and_keep_new_values_after(
    #[case] published: bool,
) {
    let path = test_util::temp::temp_path("mixed.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("fixed").with_data::<i32>(&[1, 2, 3]);
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["old", "values"]);
    builder.create_dataset("refs").with_path_references(&[""]);
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    builder.write(&path).unwrap();
    let references = {
        let file = File::open(&path).unwrap();
        let Layout::Contiguous {
            storage: ContiguousStorage::Allocated(address),
            size,
        } = file.dataset("refs").unwrap().layout().unwrap()
        else {
            panic!("expected allocated contiguous reference storage");
        };
        address.get()..address.get() + size
    };
    let mut engine = if published {
        WriteEngine::open_torn_writes(&path, references).unwrap()
    } else {
        WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap()
    };
    let original_heaps = engine.vl_overwrite_heaps.clone();
    if !published {
        let mut superblock = engine.context.superblock().clone();
        superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
        let proposed = engine.context.propose(superblock).unwrap();
        engine.context.adopt(proposed).unwrap();
    }
    let mut strings = DatasetBuilder::new("");
    strings.with_vlen_strings(&["replacement", "strings"]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("strings"), strings)
        .unwrap();
    let mut fixed = DatasetBuilder::new("");
    fixed.with_data::<i32>(&[11, 22, 33]);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("fixed"), fixed)
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("fixed"),
            &ObjectPathBuf::parse("legacy_trigger"),
        )
        .unwrap();
    let error = engine.commit().unwrap_err();
    if published {
        let Error::Io(error) = error else {
            panic!("expected the injected reference write error, got {error:?}");
        };
        assert_eq!(error.kind(), ErrorKind::Other);
        assert_eq!(error.to_string(), "simulated device write failure");
        assert!(!engine.vl_overwrite_heaps.is_empty());
    } else {
        let Error::EditUnsupported(reason) = error else {
            panic!("expected the invalid extension error, got {error:?}");
        };
        assert_eq!(reason, "an object does not use a version 2 object header");
        assert_eq!(engine.vl_overwrite_heaps, original_heaps);
    }
    assert_eq!(engine.publication.attempted(), published);
    assert!(!engine.has_staged_edits());
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("fixed").unwrap().read::<i32>().unwrap(),
        if published { [11, 22, 33] } else { [1, 2, 3] }
    );
    assert_eq!(
        file.dataset("strings").unwrap().read_string().unwrap(),
        if published {
            ["replacement", "strings"]
        } else {
            ["old", "values"]
        }
    );
}

#[rstest]
#[case::raise_before_write(0, false)]
#[case::raise_partial_write(17, false)]
#[case::raise_completed_write(usize::MAX, false)]
#[case::clear_before_write(0, true)]
#[case::clear_partial_write(17, true)]
#[case::clear_completed_write(usize::MAX, true)]
fn failed_flag_publication_preserves_the_confirmed_context(
    #[case] prefix: usize,
    #[case] clearing: bool,
    #[values(false, true)] gathered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flags.h5");
    common::build_appendable(&path, 4, 4);
    let original = std::fs::read(&path).unwrap();
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    if !gathered {
        engine
            .set_write_buffering(WriteBuffering::Unbuffered)
            .unwrap();
    }
    if clearing {
        engine
            .set_consistency_flags(SuperblockStatusFlags::write_marked())
            .unwrap();
    }
    let before = engine.context.superblock().clone();
    test_util::disk_log::fail_write_after(0, prefix);
    let error = if clearing {
        engine.release_status_flags()
    } else {
        engine.set_consistency_flags(SuperblockStatusFlags::write_marked())
    }
    .unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected injected disk write failure, got {error:?}");
    };
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert_eq!(engine.context.superblock(), &before);
    if clearing {
        engine.append_inplace_i32("d", &[5, 6, 7, 8]).unwrap();
        assert!(engine.context.superblock().eof_address() > before.eof_address());
        assert_eq!(
            engine.context.superblock().consistency_flags(),
            SuperblockStatusFlags::write_marked()
        );
        engine.force_sync().unwrap();
        engine.release_status_flags().unwrap();
        assert_eq!(
            engine.context.superblock().consistency_flags(),
            SuperblockStatusFlags::new()
        );
        drop(engine);
        let file = crate::reader::File::open(&path).unwrap();
        assert_eq!(
            file.superblock().consistency_flags(),
            SuperblockStatusFlags::new()
        );
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            vec![0, 1, 2, 3, 5, 6, 7, 8]
        );
    } else {
        assert_eq!(
            engine.held_status_flags,
            SuperblockStatusFlags::write_marked()
        );
        engine
            .set_consistency_flags(SuperblockStatusFlags::new())
            .unwrap();
        assert_eq!(engine.context.superblock(), &before);
        engine.force_sync().unwrap();
        drop(engine);
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
}

#[rstest]
#[case::legacy("c/1.8/v1_superblock.h5", SuperblockVersion::One, 0)]
#[case::modern("c/1.8/v2_superblock.h5", SuperblockVersion::Two, 0)]
#[case::modern_userblock("c/1.8/v2_superblock.h5", SuperblockVersion::Two, 512)]
fn publication_encodes_the_physical_root_once(
    #[case] fixture: &str,
    #[case] version: SuperblockVersion,
    #[case] userblock: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = test_util::copy_data(fixture, directory.path());
    if userblock != 0 {
        test_util_hdf5::userblock::prepend(&path, &vec![0xA5; userblock]);
    }
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    assert_eq!(engine.context.superblock().version(), version);
    let stored_root = engine.context.superblock().root_group_address();
    let root = engine
        .context
        .address_map()
        .to_physical(stored_root)
        .unwrap();
    assert_eq!(root.get(), userblock as u64 + stored_root.get());
    let eof = engine.image.len();
    engine.publish_nonpersisting(root, None).unwrap();
    assert_eq!(
        engine.context.superblock().root_group_address(),
        stored_root
    );
    assert_eq!(engine.context.superblock().eof_address().get(), eof);
    drop(engine);
    let file = crate::reader::File::open(&path).unwrap();
    assert_eq!(file.superblock().root_group_address(), stored_root);
    assert_eq!(file.superblock().eof_address().get(), eof);
    assert_eq!(
        file.dataset("values").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5, 3.5, 4.5]
    );
    drop(file);
    assert_eq!(
        &std::fs::read(&path).unwrap()[..userblock],
        &vec![0xA5; userblock]
    );
}

#[rstest]
#[case::before_base(0)]
#[case::last_userblock_byte(511)]
fn publication_rejects_a_physical_root_below_base(#[case] root: u64) {
    let directory = tempfile::tempdir().unwrap();
    let path = test_util::copy_data("c/1.8/v2_superblock.h5", directory.path());
    test_util_hdf5::userblock::prepend(&path, &[0xA5; 512]);
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let before = engine.context.superblock().clone();
    let bytes = engine.page_publication_snapshot().unwrap();
    let error = engine
        .publish_nonpersisting(PhysicalAddress::new(root), None)
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a root below the address base");
    };
    assert_eq!(
        error,
        FormatError::AddressBelowBase {
            address: root,
            base: 512
        }
    );
    assert_eq!(engine.context.superblock(), &before);
    assert_eq!(engine.page_publication_snapshot().unwrap(), bytes);
}

#[rstest]
fn context_tracks_root_publication_and_ordered_append(
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("published_context.h5");
    common::build_appendable(&path, 4, 4);
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    engine.set_sync_policy(sync);
    let old_root = engine.context.superblock().root_group_address();
    let mut added = DatasetBuilder::new("added");
    added.with_data::<u8>(&[9]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("added"), added)
        .unwrap();
    engine
        .copy(&ObjectPathBuf::parse("d"), &ObjectPathBuf::parse("d_copy"))
        .unwrap();
    engine.commit().unwrap();
    let root = engine.context.superblock().root_group_address();
    assert_ne!(root, old_root);
    let bytes = engine.page_publication_snapshot().unwrap();
    let published = hdf5_pure_metadata::__private::superblock::read(bytes.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(
        engine.context.superblock().root_group_address(),
        published.root_group_address()
    );
    assert_eq!(
        engine.context.superblock().eof_address(),
        published.eof_address()
    );
    engine.append_inplace_i32("d", &[5, 6, 7, 8]).unwrap();
    assert_eq!(engine.context.superblock().root_group_address(), root);
    assert_eq!(
        engine.context.superblock().eof_address().get(),
        engine.image.len()
    );
    let bytes = engine.page_publication_snapshot().unwrap();
    let published = hdf5_pure_metadata::__private::superblock::read(bytes.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(
        engine.context.superblock().root_group_address(),
        published.root_group_address()
    );
    assert_eq!(
        engine.context.superblock().eof_address(),
        published.eof_address()
    );
    drop(engine);
    let file = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![0, 1, 2, 3, 5, 6, 7, 8]
    );
}

#[test]
fn failed_commit_restores_heap_collection_ownership_records() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("failed_commit_vl_provenance.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("labels")
        .with_vlen_strings(&["seed-one", "seed-two"]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/labels"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_vlen_strings(&["round-one-aaaa", "round-one-bbbb"]);
        db
    })
    .unwrap();
    s.commit().unwrap();
    let recorded = s.vl_overwrite_heaps.clone();
    assert!(!recorded.is_empty(), "the good round recorded nothing");
    let good_ext = s.context.superblock().superblock_extension_address();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/labels"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_vlen_strings(&["round-two-aaaa", "round-two-bbbb"]);
        db
    })
    .unwrap();
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );

    assert_eq!(
        s.vl_overwrite_heaps, recorded,
        "a failed commit must not leave a record naming space it gave back"
    );
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(good_ext);
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/labels"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_vlen_strings(&["round-three-a", "round-three-b"]);
        db
    })
    .unwrap();
    s.commit()
        .expect("the session is usable after a failed commit");
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("labels").unwrap().read_string().unwrap(),
        vec!["round-three-a".to_string(), "round-three-b".to_string()]
    );
}

#[test]
fn a_failed_commit_that_reused_free_space_leaves_the_file_intact() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse_failed_commit.h5");
    let victim: Vec<f64> = (0..4096).map(|i| (i % 13) as f64).collect();
    let ceiling: Vec<i32> = (0..500).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("victim")
        .with_data::<f64>(&victim)
        .with_shape(&[4096])
        .with_chunks(&[512]);
    b.create_dataset("ceiling")
        .with_data::<i32>(&ceiling)
        .with_shape(&[500]);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.delete(&ObjectPathBuf::parse("/victim")).unwrap();
    s.commit().unwrap();
    let free_before = s.reusable_free_sections().unwrap();
    let len_before = std::fs::metadata(&path).unwrap().len();
    assert!(
        free_before
            .sections()
            .iter()
            .any(|section| section.length().get() > 4096 * 8 / 2),
        "the deleted chunked dataset left a hole worth reusing: {free_before:?}"
    );
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    let mut db = crate::type_builders::DatasetBuilder::new("fresh");
    db.with_data::<f64>(&vec![7.5f64; 4096])
        .with_shape(&[4096])
        .with_chunks(&[512]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/fresh"), db)
        .unwrap();
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    assert_eq!(
        s.reusable_free_sections().unwrap(),
        free_before,
        "the failed commit gives back the region it drew from"
    );
    drop(s);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), len_before);
    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(f.file_size(), len_before);
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        f.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        ceiling
    );
    let error = f.dataset("victim").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = error else {
        panic!("expected PathNotFound, got {error:?}");
    };
    assert_eq!(path, "victim");
    let error = f.dataset("fresh").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = error else {
        panic!("expected PathNotFound, got {error:?}");
    };
    assert_eq!(path, "fresh");
}

#[test]
fn a_failed_commit_puts_back_the_value_it_overwrote() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inplace_partial.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();

    let good_ext = s.context.superblock().superblock_extension_address();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/nums"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[9, 9, 9]);
        db
    })
    .unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(good_ext);
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/later"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[7]);
        db
    })
    .unwrap();
    s.commit()
        .expect("the session is usable after a failed commit");
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("nums").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3],
        "the refused batch's value overwrite is in the file"
    );
    let error = f.dataset("extra").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = error else {
        panic!("expected PathNotFound, got {error:?}");
    };
    assert_eq!(path, "extra");
    assert_eq!(f.dataset("later").unwrap().read::<i32>().unwrap(), vec![7]);
}

#[test]
fn failed_contiguous_overwrite_reports_commit_interrupted() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inplace_fast_path_torn.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("kept").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("victim").with_data::<i32>(&[4, 5, 6]);
    b.write(&path).unwrap();
    let victim_block = {
        let f = crate::reader::File::open(&path).unwrap();
        match f.dataset("victim").unwrap().layout().unwrap() {
            crate::Layout::Contiguous {
                storage: ContiguousStorage::Allocated(a),
                size,
            } => a.get()..a.get() + size,
            other => panic!("expected a contiguous victim: {other:?}"),
        }
    };

    let mut s = WriteEngine::open_torn_writes(&path, victim_block).unwrap();
    for (name, data) in [("/kept", [9, 9, 9]), ("/victim", [8, 8, 8])] {
        s.stage_dataset_write(&ObjectPathBuf::parse(name), {
            let mut db = crate::type_builders::DatasetBuilder::new("");
            db.with_data::<i32>(&data);
            db
        })
        .unwrap();
    }
    let error = s.commit().unwrap_err();
    let Error::CommitInterrupted { source } = error else {
        panic!("expected CommitInterrupted, got {error:?}");
    };
    assert_device_write_failure(*source);
    assert!(matches!(
        s.commit().unwrap_err(),
        Error::AllocationPublicationUncertain
    ));
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("kept").unwrap().read::<i32>().unwrap(),
        vec![9, 9, 9]
    );
    assert_eq!(
        f.dataset("victim").unwrap().read::<i32>().unwrap(),
        vec![8, 8, 8]
    );
}

#[test]
fn a_commit_that_fails_past_its_repoint_keeps_the_value_it_published() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inplace_after_repoint.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("refs").with_path_references(&[""]);
    b.write(&path).unwrap();

    let refs_block = {
        let f = crate::reader::File::open(&path).unwrap();
        match f.dataset("refs").unwrap().layout().unwrap() {
            crate::Layout::Contiguous {
                storage: ContiguousStorage::Allocated(a),
                size,
            } => a.get()..a.get() + size,
            other => panic!("expected a contiguous reference dataset: {other:?}"),
        }
    };

    let mut s = WriteEngine::open_torn_writes(&path, refs_block).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/nums"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[9, 9, 9]);
        db
    })
    .unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    s.copy(
        &ObjectPathBuf::parse("/nums"),
        &ObjectPathBuf::parse("/nums_copy"),
    )
    .unwrap();
    assert_device_write_failure(s.commit().unwrap_err());
    assert!(
        s.publication.attempted(),
        "the failure has to be past the publish for this test to mean anything"
    );
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("nums").unwrap().read::<i32>().unwrap(),
        vec![9, 9, 9],
        "the published overwrite must not be rolled back under it"
    );
    assert_eq!(f.dataset("extra").unwrap().read::<i32>().unwrap(), vec![42]);
}

#[test]
fn open_rejection_precedes_image_construction() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let flagged = dir.path().join("flagged.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    b.write(&flagged).unwrap();
    let ancient = dir.path().join("ancient.h5");
    std::fs::copy(&flagged, &ancient).unwrap();
    for (path, version, flags) in [
        (&flagged, 3, SuperblockStatusFlags::swmr_write_marked()),
        (&ancient, 9, SuperblockStatusFlags::new()),
    ] {
        let mut data = std::fs::read(path).unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = hdf5_pure_metadata::__private::superblock::read(data.as_slice()).unwrap();
        let off = usize::try_from(address.get()).unwrap();
        sb.set_consistency_flags(flags).unwrap();
        let mut bytes = hdf5_pure_format::__private::write::Superblock::new(&sb)
            .unwrap()
            .to_bytes()
            .unwrap();
        bytes[hdf5_pure_format::__private::HDF5_SIGNATURE.len()] = version;
        data[off..off + bytes.len()].copy_from_slice(&bytes);
        std::fs::write(path, &data).unwrap();
    }

    for path in [&flagged, &ancient] {
        let built = std::cell::Cell::new(false);
        let err = match WriteEngine::open_imaged(path, FileLocking::Enabled, |h, len| {
            built.set(true);
            Ok(WriteEngine::handle_image(
                h,
                len,
                MetadataCacheConfig::disabled(),
            ))
        }) {
            Err(e) => e,
            Ok(_) => panic!("{} must be refused", path.display()),
        };
        assert!(
            !built.get(),
            "{} was refused with {err:?}, but the image was built first",
            path.display()
        );
    }
}

#[test]
fn a_stale_consistency_flag_is_rejected_then_cleared_by_a_commit() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stale_flag.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();
    {
        let mut data = std::fs::read(&path).unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = hdf5_pure_metadata::__private::superblock::read(data.as_slice()).unwrap();
        let off = usize::try_from(address.get()).unwrap();
        assert!(
            matches!(
                sb.version(),
                SuperblockVersion::Two | SuperblockVersion::Three
            ),
            "FileBuilder should emit a v2/v3 superblock"
        );
        sb.set_consistency_flags(SuperblockStatusFlags::swmr_write_marked())
            .unwrap();
        let bytes = hdf5_pure_format::__private::write::Superblock::new(&sb)
            .unwrap()
            .to_bytes()
            .unwrap();
        data[off..off + bytes.len()].copy_from_slice(&bytes);
        std::fs::write(&path, &data).unwrap();
        assert_eq!(
            hdf5_pure_metadata::__private::superblock::read(data.as_slice())
                .unwrap()
                .superblock
                .consistency_flags(),
            SuperblockStatusFlags::swmr_write_marked()
        );
    }
    let error = match WriteEngine::open_with_locking(&path, FileLocking::Enabled) {
        Err(error) => error,
        Ok(_) => panic!("a flagged file must not be edited in place"),
    };
    let Error::FileMarkedInUse(reason) = error else {
        panic!("expected FileMarkedInUse, got {error:?}");
    };
    assert_eq!(
        reason,
        StatusOpen::Write(&path).message(SuperblockStatusFlags::swmr_write_marked())
    );
    {
        let mut data = std::fs::read(&path).unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = hdf5_pure_metadata::__private::superblock::read(data.as_slice()).unwrap();
        let off = usize::try_from(address.get()).unwrap();
        sb.set_version(SuperblockVersion::Two).unwrap();
        sb.set_consistency_flags(SuperblockStatusFlags::write_marked())
            .unwrap();
        let bytes = hdf5_pure_format::__private::write::Superblock::new(&sb)
            .unwrap()
            .to_bytes()
            .unwrap();
        data[off..off + bytes.len()].copy_from_slice(&bytes);
        std::fs::write(&path, &data).unwrap();
    }
    {
        let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled)
            .expect("the gate skips a v2 superblock, so this opens");
        let mut b = DatasetBuilder::new("e");
        b.with_data::<i32>(&[4, 5]);
        s.stage_created_dataset(&ObjectPathBuf::parse("e"), b)
            .unwrap();
        s.commit().unwrap();
    }

    let data = std::fs::read(&path).unwrap();
    assert_eq!(
        hdf5_pure_metadata::__private::superblock::read(data.as_slice())
            .unwrap()
            .superblock
            .consistency_flags(),
        SuperblockStatusFlags::new(),
        "commit must clear the stale consistency flag"
    );
}

#[test]
fn bounded_persist_append_without_finalize_is_readable() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("persist_crash.h5");
    let mut b = crate::writer::FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.create_dataset("d")
        .with_data::<i32>(&(0..6).collect::<Vec<i32>>())
        .with_shape(&[6])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    b.write(&p).unwrap();
    {
        let mut engine = common::open_bounded_session(&p);
        assert!(engine.persist.is_some(), "persist state is armed at open");
        let addr = common::dataset_addr(&engine);
        let mut ab = AppendBuilder::new();
        ab.append::<i32>(&(6..20).collect::<Vec<_>>());
        engine
            .append_inplace_gathered(
                AppendTarget::Header(ObjectId::new(PhysicalAddress::new(addr))),
                &ab,
            )
            .unwrap();
    }
    let got = crate::File::open(&p)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<i32>()
        .unwrap();
    assert_eq!(got, (0..20).collect::<Vec<_>>());
}

#[test]
fn bounded_paged_reopen_after_publication_stays_aligned_and_readable() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("paged_crash.h5");
    let mut b = crate::writer::FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.create_dataset("d")
        .with_data::<i32>(&(0..64).collect::<Vec<i32>>())
        .with_shape(&[64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[64]);
    b.write(&p).unwrap();
    {
        let mut engine = common::open_bounded_session(&p);
        let addr = common::dataset_addr(&engine);
        let mut ab = AppendBuilder::new();
        ab.append::<i32>(&(64..2000).collect::<Vec<_>>());
        engine
            .append_inplace_gathered(
                AppendTarget::Header(ObjectId::new(PhysicalAddress::new(addr))),
                &ab,
            )
            .unwrap();
    }
    assert_eq!(
        std::fs::metadata(&p).unwrap().len() % FileSpacePageSize::DEFAULT.get(),
        0,
        "ownership publication covers page padding before interruption"
    );
    {
        let mut engine = common::open_bounded_session(&p);
        let addr = common::dataset_addr(&engine);
        let mut ab = AppendBuilder::new();
        ab.append::<i32>(&(2000..2500).collect::<Vec<_>>());
        engine
            .append_inplace_gathered(
                AppendTarget::Header(ObjectId::new(PhysicalAddress::new(addr))),
                &ab,
            )
            .unwrap();
        engine.finalize_persist().unwrap();
        engine.barrier().unwrap();
    }
    assert_eq!(
        std::fs::metadata(&p).unwrap().len() % 4096,
        0,
        "reopen + append + finalize re-aligns the paged file"
    );
    let got = crate::File::open(&p)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<i32>()
        .unwrap();
    assert_eq!(got, (0..2500).collect::<Vec<_>>());
}

#[test]
fn a_bounded_commit_reads_far_less_than_the_file() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bulk.h5");
    let rows = 2_000_000i32;
    common::build_appendable(&p, rows, 8192);
    let file_len = std::fs::metadata(&p).unwrap().len();
    assert!(file_len > 4 << 20, "file is only {file_len} bytes");

    let read_bytes = Arc::new(AtomicU64::new(0));
    {
        let mut engine = WriteEngine::open_bounded_counting(&p, Arc::clone(&read_bytes)).unwrap();
        engine.create_group(&ObjectPathBuf::parse("g")).unwrap();
        engine.commit().unwrap();
    }
    let read = read_bytes.load(Ordering::Relaxed);

    assert!(
        read > 0,
        "the commit read nothing, so the test proves nothing"
    );
    assert!(
        read < 64 << 10,
        "a bounded commit read {read} bytes of a {file_len}-byte file"
    );
}

#[test]
fn gathering_writes_costs_fewer_of_them_and_changes_no_byte() {
    let dir = tempfile::tempdir().unwrap();
    for paged in [false, true] {
        let straight = dir.path().join(std::format!("straight_{paged}.h5"));
        let gathered = dir.path().join(std::format!("gathered_{paged}.h5"));
        common::gather_fixture(&straight, 4, paged);
        common::gather_fixture(&gathered, 4, paged);

        let mut a = WriteEngine::open_with_locking(&straight, FileLocking::Enabled).unwrap();
        a.set_sync_policy(SyncPolicy::OnClose);
        a.image
            .set_write_buffering(WriteBuffering::Unbuffered)
            .unwrap();
        let (straight_appends, straight_commit) = gather_workload(&mut a);
        a.force_sync().unwrap();
        drop(a);

        let mut b = WriteEngine::open_with_locking(&gathered, FileLocking::Enabled).unwrap();
        b.set_sync_policy(SyncPolicy::OnClose);
        let (gathered_appends, gathered_commit) = gather_workload(&mut b);
        b.force_sync().unwrap();
        drop(b);
        assert!(
            gathered_commit * 3 < straight_commit,
            "paged={paged}: gathering must cost meaningfully fewer writes for a \
             commit, but cost {gathered_commit} against {straight_commit}"
        );
        assert!(
            gathered_appends <= straight_appends,
            "paged={paged}: gathering must not cost more writes for the appends, \
             but cost {gathered_appends} against {straight_appends}"
        );
        assert_eq!(
            std::fs::read(&straight).unwrap(),
            std::fs::read(&gathered).unwrap(),
            "paged={paged}: gathering changed the file it produced"
        );
    }
}

#[test]
fn a_status_flag_write_leaves_a_userblock_files_root_alone() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("userblock.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(4096).unwrap());
    b.create_dataset("d")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4]);
    b.write(&path).unwrap();
    let before = std::fs::read(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert_eq!(
        s.context.superblock().base_address(),
        BaseAddress::new(4096),
        "the fixture must have a userblock, or this test holds for a file \
         whose absolute and relative roots are the same number"
    );
    s.set_consistency_flags(SuperblockStatusFlags::write_marked())
        .unwrap();
    s.set_consistency_flags(SuperblockStatusFlags::new())
        .unwrap();
    s.force_sync().unwrap();
    drop(s);

    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "raising and clearing the flags must leave the file as it was"
    );
    assert_eq!(
        crate::reader::File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![1, 2, 3, 4],
        "and the file must still read"
    );
}

#[test]
fn a_page_buffered_session_flushes_when_it_exceeds_its_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outrun.h5");
    common::gather_fixture(&path, 1, true);

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    s.set_page_buffer_size(WRITE_GATHER_BYTES).unwrap();
    disk_log::start_write_ranges(0);
    s.append_inplace_i32("t0", &vec![7i32; 1 << 20]).unwrap();
    let during = disk_log::take_write_ranges().len();
    s.force_sync().unwrap();
    s.release_status_flags().unwrap();
    drop(s);

    assert!(
        during > 0,
        "a session that wrote four times its budget issued nothing until it \
         closed, so the budget it was given is not the one it asked for"
    );
    assert_eq!(
        crate::reader::File::open(&path)
            .unwrap()
            .dataset("t0")
            .unwrap()
            .read::<i32>()
            .unwrap()
            .len(),
        256 + (1 << 20),
        "and the flushed append must still read back whole"
    );
}

#[rstest]
#[case::scattered(true)]
#[case::long_run(false)]
fn page_buffer_budget_controls_writes_within_publication_batches(
    #[case] scattered: bool,
    #[values(4096, 65_536)] smaller: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let fixture = |path: &std::path::Path, tables: usize| {
        use crate::writer::FileBuilder;
        let mut b = FileBuilder::new();
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
        for t in 0..tables {
            b.create_dataset(&std::format!("t{t}"))
                .with_data::<i32>(&(0..256).collect::<Vec<_>>())
                .with_shape(&[256])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[64]);
        }
        b.write(path).unwrap();
    };
    let run = |path: &std::path::Path, budget: usize, workload: &dyn Fn(&mut WriteEngine)| {
        let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        s.set_page_buffer_size(budget).unwrap();
        disk_log::start_write_ranges(0);
        workload(&mut s);
        s.force_sync().unwrap();
        s.release_status_flags().unwrap();
        let issued = disk_log::take_write_ranges().len();
        drop(s);
        issued
    };
    let workload = |scattered: bool| {
        move |s: &mut WriteEngine| {
            if scattered {
                for round in 0..4 {
                    for t in 0..8 {
                        s.append_inplace_i32(&std::format!("t{t}"), &[round; 64])
                            .unwrap();
                    }
                }
            } else {
                s.append_inplace_i32("t0", &vec![7i32; 1 << 20]).unwrap();
            }
        }
    };

    let label = if scattered { "scattered" } else { "long_run" };
    let tables = if scattered { 8 } else { 1 };
    let workload = workload(scattered);
    let at = |budget: usize| {
        let path = dir.path().join(std::format!("{label}_{budget}.h5"));
        fixture(&path, tables);
        let count = run(&path, budget, &workload);
        let file = File::open(&path).unwrap();
        for table in 0..tables {
            let mut expected: Vec<i32> = (0..256).collect();
            if scattered {
                expected.extend((0..4).flat_map(|round| core::iter::repeat_n(round, 64)));
            } else {
                expected.extend(core::iter::repeat_n(7, 1 << 20));
            }
            assert_eq!(
                file.dataset(&std::format!("t{table}"))
                    .unwrap()
                    .read::<i32>()
                    .unwrap(),
                expected
            );
        }
        drop(file);
        count
    };
    let ample = at(WRITE_GATHER_BYTES);
    let below = at(smaller);
    assert!(ample > 0, "{label}: the workload must issue writes");
    if scattered {
        assert!(
            below >= ample,
            "publication batches issue {below} writes with budget {smaller}, against {ample} at {WRITE_GATHER_BYTES}"
        );
    } else {
        assert!(
            below > ample,
            "{label}: a {smaller}-byte budget issued {below} writes against {ample} at {WRITE_GATHER_BYTES}"
        );
    }
}

#[rstest]
fn a_page_buffer_marks_a_userblock_file_without_repointing_its_root(
    #[values(false, true)] paged: bool,
) {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub_buffered.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(4096).unwrap());
    if paged {
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
    }
    b.create_dataset("t0")
        .with_data::<i32>(&(0..256).collect::<Vec<_>>())
        .with_shape(&[256]);
    b.write(&path).unwrap();
    let userblock_before = std::fs::read(&path).unwrap()[..4096].to_vec();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    assert_eq!(
        s.context.superblock().base_address(),
        BaseAddress::new(4096),
        "the fixture must have a userblock, or this test says nothing about \
         the conversion it exists for"
    );
    s.set_sync_policy(SyncPolicy::OnClose);
    s.set_page_buffer_size(1 << 20)
        .expect("a userblock file must accept a page buffer");
    assert_eq!(
        s.held_status_flags,
        SuperblockStatusFlags::write_marked(),
        "a page-buffered session must hold the crash mark"
    );
    for t in 0..3 {
        let mut db = crate::type_builders::DatasetBuilder::new(&std::format!("n{t}"));
        db.with_data::<f64>(&[2.5f64; 32]).with_shape(&[32]);
        s.stage_created_dataset(&ObjectPathBuf::parse(&std::format!("/n{t}")), db)
            .unwrap();
    }
    s.commit().unwrap();
    s.force_sync().unwrap();
    s.release_status_flags().unwrap();
    drop(s);

    assert_eq!(
        &std::fs::read(&path).unwrap()[..4096],
        &userblock_before[..],
        "the page-buffered session rewrote the userblock"
    );
    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("t0").unwrap().read::<i32>().unwrap(),
        (0..256).collect::<Vec<_>>(),
        "the commit must have left the original dataset alone"
    );
    for t in 0..3 {
        assert_eq!(
            f.dataset(&std::format!("n{t}"))
                .unwrap()
                .read::<f64>()
                .unwrap(),
            vec![2.5f64; 32],
            "n{t}: the committed dataset must read back"
        );
    }
}

#[rstest]
#[case::paged(true)]
#[case::unpaged(false)]
fn append_publication_drains_explicit_page_buffers(#[case] paged: bool) {
    let dir = tempfile::tempdir().unwrap();
    let run = |path: &std::path::Path, page_buffer: usize| {
        let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        if page_buffer != 0 {
            s.set_page_buffer_size(page_buffer).unwrap();
        }
        let (appends, commit) = gather_workload(&mut s);
        assert!(
            appends > 0,
            "appends must issue allocation and reference writes"
        );
        s.force_sync().unwrap();
        s.release_status_flags().unwrap();
        drop(s);
        appends + commit
    };

    let label = if paged { "paged" } else { "unpaged" };
    let per_op = dir.path().join(std::format!("{label}_per_op.h5"));
    let buffered = dir.path().join(std::format!("{label}_buffered.h5"));
    common::gather_fixture(&per_op, 4, paged);
    common::gather_fixture(&buffered, 4, paged);
    run(&per_op, 0);
    run(&buffered, 1 << 20);
    assert_eq!(
        std::fs::read(&per_op).unwrap(),
        std::fs::read(&buffered).unwrap(),
        "{label}: a page buffer changed the file it produced"
    );
}

#[test]
fn a_page_buffer_below_the_gather_budget_writes_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let run = |path: &std::path::Path, budget: usize| -> Vec<i32> {
        let file = crate::reader::File::create_with_options(
            path,
            crate::FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(true)
                    .with_page_size(FileSpacePageSize::try_from(16 * 1024).unwrap())
                    .build(),
            ),
            crate::FileAccessProperties::new()
                .with_sync_policy(SyncPolicy::OnClose)
                .with_page_buffer_size(budget),
        )
        .unwrap();
        file.root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&(0..64).collect::<Vec<i32>>())
                    .with_shape(&[64])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[64]);
            })
            .unwrap();
        file.commit().unwrap();
        for round in 0..8i32 {
            let mut ds = file.dataset("d").unwrap();
            ds.append(&vec![round; 64]).unwrap();
        }
        file.root()
            .create_dataset("added", |b| {
                b.with_data::<f64>(&[2.5f64; 32]).with_shape(&[32]);
            })
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();

        let reopened = crate::reader::File::open(path).unwrap();
        assert_eq!(
            reopened.dataset("added").unwrap().read::<f64>().unwrap(),
            vec![2.5f64; 32],
            "the dataset committed through the buffer must read back"
        );
        reopened.dataset("d").unwrap().read::<i32>().unwrap()
    };

    let small = dir.path().join("small_budget.h5");
    let ample = dir.path().join("ample_budget.h5");
    let from_small = run(&small, 256 * 1024);
    let from_ample = run(&ample, 1 << 20);

    let mut expected: Vec<i32> = (0..64).collect();
    for round in 0..8i32 {
        expected.extend(std::iter::repeat_n(round, 64));
    }
    assert_eq!(
        from_small, expected,
        "a 256 KiB page buffer did not append what it was given"
    );
    assert_eq!(
        from_ample, expected,
        "and neither did the 1 MiB one, so the file comparison below would be \
         two arms agreeing on the wrong answer"
    );
    assert_eq!(
        std::fs::read(&small).unwrap(),
        std::fs::read(&ample).unwrap(),
        "a 256 KiB page buffer produced a different file from a 1 MiB one"
    );
}

#[test]
fn a_barrier_orders_the_publish_point_last_under_every_policy() {
    let dir = tempfile::tempdir().unwrap();
    for policy in [SyncPolicy::Always, SyncPolicy::OnClose] {
        let path = dir.path().join(std::format!("order_{policy:?}.h5"));
        common::gather_fixture(&path, 1, false);

        let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        s.set_sync_policy(policy);

        let mut db = crate::type_builders::DatasetBuilder::new("added");
        db.with_data::<f64>(&[2.5f64; 64]).with_shape(&[64]);
        s.stage_created_dataset(&ObjectPathBuf::parse("/added"), db)
            .unwrap();
        let root_span = s
            .oh_chunk_spans(
                s.context
                    .address_map()
                    .to_physical(s.context.superblock().root_group_address())
                    .unwrap(),
            )
            .unwrap()[0];
        let root_start = root_span.start().get();
        let root_end = root_span.end().get();
        disk_log::start_write_ranges(0);
        s.commit().unwrap();

        let order = disk_log::take_write_ranges();
        let signature = s.context.signature().get();
        let superblock = order
            .iter()
            .position(|&(at, _)| at == signature)
            .unwrap_or_else(|| panic!("{policy:?}: the commit never wrote the superblock"));
        let root_publish = order
            .iter()
            .rposition(|&(at, len)| at < root_end && at + len > root_start)
            .unwrap_or_else(|| panic!("{policy:?}: the commit never switched the root header"));
        let content = order
            .iter()
            .rposition(|&(at, len)| at != signature && !(at < root_end && at + len > root_start))
            .unwrap_or_else(|| panic!("{policy:?}: the commit wrote no new content"));
        assert!(
            superblock > content && root_publish > superblock,
            "{policy:?}: publish writes were not ordered after content (content={content}, \
             superblock={superblock}, root_publish={root_publish}): {order:?}"
        );
        disk_log::start_write_ranges(0);
        s.append_inplace_i32("t0", &[7; 64]).unwrap();
        let order = disk_log::take_write_ranges();
        let highest = order
            .iter()
            .map(|&(at, _)| at)
            .max()
            .expect("the append wrote");
        assert!(
            order.last().expect("the append wrote").0 < highest,
            "{policy:?}: the append's last write is its highest-addressed one, so \
             the whole append went out in address order and the dimension that \
             publishes the new rows preceded the chunk bytes: {order:?}"
        );
    }
}

#[test]
fn a_page_buffer_changes_no_byte_through_the_bounded_backing() {
    use crate::reader::File;

    let dir = tempfile::tempdir().unwrap();
    let run = |name: &str, page_buffer: usize| {
        let path = dir.path().join(name);
        common::gather_fixture(&path, 4, true);
        {
            let props = crate::FileAccessProperties::new()
                .with_sync_policy(SyncPolicy::OnClose)
                .with_page_buffer_size(page_buffer);
            let file = File::open_rw_with_options(&path, props).unwrap();
            let root = file.root();
            for round in 0..4u8 {
                for t in 0..4 {
                    let mut ds = file.dataset(&std::format!("t{t}")).unwrap();
                    ds.append(&[i32::from(round); 64]).unwrap();
                }
            }
            for t in 0..4 {
                root.create_dataset(&std::format!("n{t}"), |b| {
                    b.with_data::<f64>(&[2.5f64; 32]).with_shape(&[32]);
                })
                .unwrap();
            }
            file.commit().unwrap();
            root.set_attr("tag", hdf5_pure_core::AttrValue::I32(1))
                .unwrap();
            file.commit().unwrap();
            file.close().unwrap();
        }
        std::fs::read(&path).unwrap()
    };

    assert_eq!(
        run("bounded_plain.h5", 0),
        run("bounded_buffered.h5", 1 << 20),
        "a page buffer changed the file the bounded backing produced"
    );
}

#[test]
fn a_finished_operation_has_nothing_left_to_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("finished_op.h5");
    common::gather_fixture(&path, 1, false);

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);

    disk_log::start_write_ranges(0);
    s.append_inplace_i32("t0", &[7; 64]).unwrap();
    assert!(
        !disk_log::take_write_ranges().is_empty(),
        "the append issued nothing"
    );
    disk_log::start_write_ranges(0);
    s.force_sync().unwrap();
    assert!(
        disk_log::take_write_ranges().is_empty(),
        "a finished append left writes in this process's memory"
    );

    let mut db = crate::type_builders::DatasetBuilder::new("added");
    db.with_data::<f64>(&[1.5f64; 8]).with_shape(&[8]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/added"), db)
        .unwrap();
    disk_log::start_write_ranges(0);
    s.commit().unwrap();
    assert!(
        !disk_log::take_write_ranges().is_empty(),
        "the commit issued nothing"
    );
    disk_log::start_write_ranges(0);
    s.force_sync().unwrap();
    assert!(
        disk_log::take_write_ranges().is_empty(),
        "a finished commit left writes in this process's memory"
    );
    drop(s);
    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(f.dataset("t0").unwrap().read::<i32>().unwrap().len(), 320);
    assert_eq!(
        f.dataset("added").unwrap().read::<f64>().unwrap(),
        vec![1.5f64; 8]
    );
}

#[test]
fn finalize_persist_has_nothing_left_to_write() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("persisting.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.create_dataset("t0")
        .with_data::<i32>(&(0..256).collect::<Vec<_>>())
        .with_shape(&[256])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[64]);
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    s.append_inplace_i32("t0", &[7; 64]).unwrap();

    s.finalize_persist().unwrap();
    disk_log::start_write_ranges(0);
    s.force_sync().unwrap();
    assert!(
        disk_log::take_write_ranges().is_empty(),
        "finalize_persist returned with writes still gathered"
    );
}

#[test]
fn swmr_issues_payload_before_the_eof_that_covers_it() {
    use std::fs;

    use test_util::disk_log::{DiskOp, IoEvent, IoOutcome};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr.h5");
    common::gather_fixture(&path, 1, false);
    let fixture = fs::read(&path).unwrap();
    let open = || {
        File::open_swmr_writer_with_options(
            &path,
            crate::FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap()
    };
    let writer = open();
    let base = fs::read(&path).unwrap();
    let values = [7_i32; 64];
    let payload = values
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    disk_log::start();
    writer.dataset("t0").unwrap().append(&values).unwrap();
    let trace = disk_log::finish();
    let writes = trace
        .events
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();
    assert!(
        (1..=10).contains(&writes),
        "SWMR append issued {writes} writes"
    );
    let reader = File::open_swmr(&path).unwrap();
    let dataset = reader.dataset("t0").unwrap();
    let expected: Vec<i32> = (0..256).chain(values).collect();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let chunks = dataset.chunks().unwrap();
    let appended = chunks.last().unwrap();
    assert_eq!(appended.offset(), [256]);
    assert_eq!(appended.storage_size(), payload.len() as u64);
    let raw_at = usize::try_from(appended.address().get()).unwrap();
    assert!(raw_at >= base.len());
    drop(dataset);
    reader.close().unwrap();
    writer.close().unwrap();

    let eof_operation = trace
        .operations
        .iter()
        .position(|operation| matches!(operation, DiskOp::Write { offset: 0, .. }))
        .unwrap();
    assert!(
        trace.operations[..eof_operation]
            .iter()
            .any(|operation| matches!(
                operation,
                DiskOp::Write { offset, bytes } if *offset == appended.address().get() && bytes == &payload
            ))
    );
    let eof_event = trace
        .events
        .iter()
        .position(|event| event.operation() == Some(eof_operation))
        .unwrap();
    let preceding_writes = trace.events[..eof_event]
        .iter()
        .filter(|event| matches!(event, IoEvent::Write { .. }))
        .count();
    let mut interrupted = base.clone();
    for operation in &trace.operations[..eof_operation] {
        operation.apply(&mut interrupted);
    }

    fs::write(&path, &fixture).unwrap();
    let writer = open();
    assert_eq!(fs::read(&path).unwrap(), base);
    disk_log::start();
    disk_log::fail_write_after(preceding_writes, 0);
    let error = writer.dataset("t0").unwrap().append(&values).unwrap_err();
    let trace = disk_log::finish();
    disk_log::clear_failures();
    let Error::Io(error) = error else {
        panic!("expected an EOF write error, got {error:?}")
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert!(matches!(
        trace.events.last(),
        Some(IoEvent::Write {
            offset: 0,
            outcome: IoOutcome::Failed(ErrorKind::Other),
            written: 0,
            ..
        })
    ));
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes, interrupted);
    assert_eq!(&bytes[raw_at..raw_at + payload.len()], &payload);

    let reader = File::open_swmr(&path).unwrap();
    assert_eq!(
        reader.dataset("t0").unwrap().read::<i32>().unwrap(),
        (0..256).collect::<Vec<i32>>()
    );
    reader.close().unwrap();
    drop(writer);
    File::clear_status_flags(&path).unwrap();
    let reader = File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("t0").unwrap().read::<i32>().unwrap(),
        (0..256).collect::<Vec<i32>>()
    );
    reader.close().unwrap();
}

#[test]
fn sync_policy_governs_every_barrier() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let run = |name: &str, policy: SyncPolicy| -> [u64; 5] {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
        b.write(&path).unwrap();

        let syncs = Arc::new(AtomicU64::new(0));
        let mut s = WriteEngine::open_sync_counting(&path, policy, Arc::clone(&syncs)).unwrap();
        s.append_inplace_i32("d", &[8, 9, 10, 11]).unwrap();
        let after_append = syncs.load(Ordering::Relaxed);
        let mut db = crate::type_builders::DatasetBuilder::new("added");
        db.with_data::<f64>(&[2.5f64; 8]).with_shape(&[8]);
        s.stage_created_dataset(&ObjectPathBuf::parse("/added"), db)
            .unwrap();
        s.commit().unwrap();
        let after_commit = syncs.load(Ordering::Relaxed);
        let mut ow = crate::type_builders::DatasetBuilder::new("added");
        ow.with_data::<f64>(&[4.5f64; 8]).with_shape(&[8]);
        s.stage_dataset_write(&ObjectPathBuf::parse("/added"), ow)
            .unwrap();
        s.commit().unwrap();
        let after_overwrite = syncs.load(Ordering::Relaxed);
        s.delete(&ObjectPathBuf::parse("/added")).unwrap();
        s.commit().unwrap();
        let after_truncate = syncs.load(Ordering::Relaxed);

        s.force_sync().unwrap();
        let after_forced = syncs.load(Ordering::Relaxed);
        drop(s);
        let f = crate::reader::File::open(&path).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read::<i32>().unwrap(),
            (0..12).collect::<Vec<_>>(),
            "the append must land under {policy:?}"
        );
        let error = f.dataset("added").unwrap_err();
        let Error::Format(FormatError::PathNotFound(path)) = error else {
            panic!("expected PathNotFound, got {error:?}");
        };
        assert_eq!(path, "added");
        [
            after_append,
            after_commit,
            after_overwrite,
            after_truncate,
            after_forced,
        ]
    };

    let always = run("always.h5", SyncPolicy::Always);
    assert!(always[0] > 0, "an immediate append syncs under Always");
    assert!(always[1] > always[0], "so does a commit");
    assert!(
        always[2] > always[1],
        "so does the same-length-overwrite fast path"
    );
    assert!(
        always[3] > always[2],
        "so does a commit that truncates the file"
    );
    assert_eq!(
        always[4],
        always[3] + 1,
        "and a forced sync is exactly one more"
    );

    let deferred = run("on_close.h5", SyncPolicy::OnClose);
    assert_eq!(
        &deferred[..4],
        &[0, 0, 0, 0],
        "OnClose must leave every one of those in-session barriers unissued"
    );
    assert_eq!(
        deferred[4], 1,
        "a forced sync is issued whatever the policy says — it is what the \
         teardown path and File::sync both take"
    );
}

#[test]
fn sync_policy_governs_the_persisting_and_flag_barriers() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let run = |name: &str, strategy: FileSpaceStrategy, policy: SyncPolicy| -> [u64; 3] {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
        b.create_dataset("victim")
            .with_data::<f64>(&[1.5f64; 64])
            .with_shape(&[64]);
        b.with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed
                .with_persistence(true)
                .with_threshold(if strategy == FileSpaceStrategy::Page {
                    0
                } else {
                    1
                })
        }));
        b.write(&path).unwrap();

        let syncs = Arc::new(AtomicU64::new(0));
        let mut s = WriteEngine::open_sync_counting(&path, policy, Arc::clone(&syncs)).unwrap();
        assert!(
            s.persist.is_some(),
            "the fixture must persist its free space, or this tests the wrong tail"
        );
        s.delete(&ObjectPathBuf::parse("/victim")).unwrap();
        s.commit().unwrap();
        let after_commit = syncs.load(Ordering::Relaxed);

        s.set_consistency_flags(SuperblockStatusFlags::new())
            .unwrap();
        let after_flags = syncs.load(Ordering::Relaxed);
        disk_log::start_write_ranges(0);
        s.force_sync().unwrap();
        assert!(
            disk_log::take_write_ranges().is_empty(),
            "{policy:?}: the consistency-flag write was left gathered"
        );
        s.append_inplace_i32("d", &[8, 9, 10, 11]).unwrap();
        s.append_inplace_i32("d", &[12]).unwrap();
        s.append_inplace_i32("d", &[13]).unwrap();
        let before_close = syncs.load(Ordering::Relaxed);
        s.finalize_persist().unwrap();
        let after_close = syncs.load(Ordering::Relaxed) - before_close;

        drop(s);
        let f = crate::reader::File::open(&path).unwrap();
        let error = f.dataset("victim").unwrap_err();
        let Error::Format(FormatError::PathNotFound(path)) = error else {
            panic!("expected PathNotFound, got {error:?}");
        };
        assert_eq!(path, "victim");
        assert_eq!(
            f.dataset("d").unwrap().read::<i32>().unwrap(),
            (0..14).collect::<Vec<_>>(),
            "and so must the append under {policy:?}"
        );
        [after_commit, after_flags, after_close]
    };
    for (label, strategy) in [
        ("fsmaggr", FileSpaceStrategy::FsmAggr),
        ("paged", FileSpaceStrategy::Page),
    ] {
        let always = run(&format!("{label}_always.h5"), strategy, SyncPolicy::Always);
        assert!(
            always[0] > 0,
            "the {label} persisting commit tail syncs under Always"
        );
        assert!(
            always[1] > always[0],
            "so does the consistency-flag write a SWMR session makes ({label})"
        );
        assert!(
            always[2] > 0,
            "so does the manager re-homing close owes ({label})"
        );

        assert_eq!(
            run(
                &format!("{label}_on_close.h5"),
                strategy,
                SyncPolicy::OnClose
            ),
            [0, 0, 0],
            "OnClose must leave the {label} persisting tail, the flag write, and the \
             close-time manager re-homing with no fsync at all"
        );
    }
}

#[test]
fn a_commit_whose_publish_write_fails_rolls_nothing_back() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("torn_publish.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();
    let mut s = WriteEngine::open_torn_writes(&path, 0..48).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/nums"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[9, 9, 9]);
        db
    })
    .unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    s.copy(
        &ObjectPathBuf::parse("/nums"),
        &ObjectPathBuf::parse("/nums_copy"),
    )
    .unwrap();
    assert_device_write_failure(s.commit().unwrap_err());
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("extra").unwrap().read::<i32>().unwrap(),
        vec![42],
        "the publish landed despite reporting failure, so this commit is live"
    );
    assert_eq!(
        f.dataset("nums").unwrap().read::<i32>().unwrap(),
        vec![9, 9, 9],
        "a rollback under a commit that did publish would tear it"
    );
}

#[rstest]
#[case::gathered(WriteBuffering::Operation { page_size: 4_096, max_bytes: WRITE_GATHER_BYTES })]
#[case::unbuffered(WriteBuffering::Unbuffered)]
fn an_undo_replays_two_hard_links_to_one_block_newest_first(
    #[case] buffering: WriteBuffering,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
) {
    let path = test_util::temp::temp_path("hard_link_undo.h5");
    std::fs::write(&path, test_util::identity::hard_link_undo()).unwrap();
    crate::edit::test_util::assert_hard_link_undo(&path, buffering);
    let bytes = std::fs::read(&path).unwrap();
    let file = backend.open(&path).unwrap();
    identity::assert_contents(
        &file,
        IdentityFixture::HardLinkUndo,
        DatatypeByteOrder::LittleEndian,
    );
    identity::assert_storage(&file, &bytes, IdentityFixture::HardLinkUndo);
    drop(file);
}

#[test]
fn a_failed_commit_puts_back_every_chunk_it_overwrote() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_undo.h5");
    let original: Vec<i32> = (0..4096i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ i)
        .collect();
    let mut b = FileBuilder::new();
    b.create_dataset("grid")
        .with_data::<i32>(&original)
        .with_shape(&[4096])
        .with_chunks(&[512])
        .with_deflate(DeflateLevel::Six);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_dataset_write(&ObjectPathBuf::parse("/grid"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&vec![0i32; 4096]);
        db
    })
    .unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("grid").unwrap().read::<i32>().unwrap(),
        original,
        "every chunk, and the index sizing them, must read as it did before"
    );
}

#[test]
fn a_commit_does_not_replay_a_journal_it_did_not_write() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stale_journal.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let nums_block = {
        let f = crate::reader::File::open(&path).unwrap();
        match f.dataset("nums").unwrap().layout().unwrap() {
            crate::Layout::Contiguous {
                storage: ContiguousStorage::Allocated(a),
                ..
            } => a.get(),
            other => panic!("expected a contiguous dataset: {other:?}"),
        }
    };

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let stale: Vec<u8> = [7i32, 7, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    s.inplace_undo
        .push((PhysicalAddress::new(nums_block), stale));
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    s.stage_created_dataset(&ObjectPathBuf::parse("/extra"), {
        let mut db = crate::type_builders::DatasetBuilder::new("");
        db.with_data::<i32>(&[42]);
        db
    })
    .unwrap();
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    drop(s);

    let f = crate::reader::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("nums").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3],
        "the commit replayed a journal entry that was not its own"
    );
}

#[rstest]
#[case::no_overwrite(false, 0)]
#[case::overwrite(true, 1)]
fn a_rollback_orders_the_values_it_puts_back(
    #[case] with_overwrite: bool,
    #[case] expected_syncs: u64,
) {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rollback_syncs.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.write(&path).unwrap();

    let syncs = Arc::new(AtomicU64::new(0));
    let mut s =
        WriteEngine::open_sync_counting(&path, SyncPolicy::Always, Arc::clone(&syncs)).unwrap();
    let mut superblock = s.context.superblock().clone();
    superblock.set_superblock_extension_address(Some(RelativeAddress::ZERO));
    let proposed = s.context.propose(superblock).unwrap();
    s.context.adopt(proposed).unwrap();
    if with_overwrite {
        s.stage_dataset_write(&ObjectPathBuf::parse("/nums"), {
            let mut db = crate::type_builders::DatasetBuilder::new("");
            db.with_data::<i32>(&[9, 9, 9]);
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
    s.copy(
        &ObjectPathBuf::parse("/nums"),
        &ObjectPathBuf::parse("/nums_copy"),
    )
    .unwrap();
    let before = syncs.load(Ordering::Relaxed);
    common::assert_unsupported(
        s.commit().unwrap_err(),
        "an object does not use a version 2 object header",
    );
    assert_eq!(syncs.load(Ordering::Relaxed) - before, expected_syncs);
}

#[test]
fn a_bounded_contiguous_overwrite_skips_reading_replaced_values() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("journal_reads.h5");
    let data: Vec<i32> = (0..250_000).collect();
    let payload = (data.len() * 4) as u64;
    let mut b = FileBuilder::new();
    b.create_dataset("nums").with_data::<i32>(&data);
    b.write(&p).unwrap();

    let read_bytes = Arc::new(AtomicU64::new(0));
    let mut engine = WriteEngine::open_bounded_counting(&p, Arc::clone(&read_bytes)).unwrap();
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("/nums"), {
            let mut db = crate::type_builders::DatasetBuilder::new("");
            db.with_data::<i32>(&data);
            db
        })
        .unwrap();
    let before = read_bytes.load(Ordering::Relaxed);
    engine.commit().unwrap();
    let read = read_bytes.load(Ordering::Relaxed) - before;

    assert!(
        read < (64 << 10),
        "same-length contiguous overwrite must not pre-read replaced values: {read} vs {payload}"
    );
}

/// Runs immediate appends and a staged commit, returning their separate write counts.
fn gather_workload(session: &mut WriteEngine) -> (usize, usize) {
    disk_log::start_write_ranges(0);
    for round in 0..4 {
        for t in 0..4 {
            session
                .append_inplace_i32(&std::format!("t{t}"), &[round; 64])
                .unwrap();
        }
    }
    for t in 0..8 {
        let mut db = crate::type_builders::DatasetBuilder::new(&std::format!("n{t}"));
        db.with_data::<f64>(&[2.5f64; 32]).with_shape(&[32]);
        session
            .stage_created_dataset(&ObjectPathBuf::parse(&std::format!("/n{t}")), db)
            .unwrap();
    }
    let appends = disk_log::take_write_ranges().len();
    disk_log::start_write_ranges(0);
    session.commit().unwrap();
    (appends, disk_log::take_write_ranges().len())
}

/// Asserts the injected device-write error's kind and complete message.
fn assert_device_write_failure(error: Error) {
    let Error::Io(error) = error else {
        panic!("expected device write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "simulated device write failure");
}

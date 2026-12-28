use ::test_util;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private::Encode as _;
use rstest::rstest;
use test_util::disk_log;

use super::super::*;
use crate::FileBuilder;

#[rstest]
fn ordinary_sync_preserves_reference_handles_and_staged_edits(
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ordinary_sync.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("keep").with_data::<u8>(&[7; 64]);
    builder
        .create_dataset("refs")
        .with_path_references(&["keep"]);
    builder.write(&path).unwrap();
    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(sync))
            .unwrap();
    let reference = file
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0);
    let Object::Dataset(reference) = reference else {
        panic!("expected dataset reference");
    };
    assert_eq!(reference.read::<u8>().unwrap(), [7; 64]);
    let address_revision = file.inner.address_revision();
    let content_revision = file.inner.content_revision();
    disk_log::start();
    file.sync().unwrap();
    assert!(disk_log::take().is_empty());
    assert_eq!(file.inner.address_revision(), address_revision);
    assert_eq!(file.inner.content_revision(), content_revision);
    assert_eq!(reference.read::<u8>().unwrap(), [7; 64]);
    file.root()
        .create_dataset("later", |dataset| {
            dataset.with_data::<u8>(&[29; 64]);
        })
        .unwrap();
    file.sync().unwrap();
    assert!(file.has_staged_edits());
    let issued = File::from_bytes(file.page_publication_snapshot().unwrap()).unwrap();
    assert_eq!(issued.root().datasets().unwrap(), ["keep", "refs"]);
    assert_eq!(
        issued.dataset("keep").unwrap().read::<u8>().unwrap(),
        [7; 64]
    );
    file.close().unwrap();
}

#[test]
fn every_read_write_open_carries_the_fapl_sync_policy() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = |name: &str| {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&[1, 2, 3, 4])
            .with_shape(&[4])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[2]);
        b.write(&path).unwrap();
        path
    };
    let props = || FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
    let policy_of = |file: &File| {
        file.inner.backend.read_with(|slot| {
            let Some(Backend::Edit(engine)) = slot.as_open() else {
                panic!("a read-write open must build an editing session");
            };
            engine.sync_policy()
        })
    };

    let opened = File::open_rw_with_options(fixture("open_rw.h5"), props()).unwrap();
    assert_eq!(policy_of(&opened), SyncPolicy::OnClose, "File::open_rw");
    drop(opened);

    let created = File::create_with_options(
        dir.path().join("created.h5"),
        crate::FileCreateProperties::new(),
        props(),
    )
    .unwrap();
    assert_eq!(policy_of(&created), SyncPolicy::OnClose, "File::create");
    drop(created);

    let swmr = File::open_swmr_writer_with_options(fixture("swmr.h5"), props()).unwrap();
    assert_eq!(
        policy_of(&swmr),
        SyncPolicy::OnClose,
        "File::open_swmr_writer"
    );
    drop(swmr);
}

#[test]
fn a_page_buffer_is_rejected_where_it_cannot_be_honored() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = |name: &str, paged: bool| {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        if paged {
            b.with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(true)
                    .with_page_size(FileSpacePageSize::try_from(16 * 1024).unwrap()),
            );
        }
        b.create_dataset("d")
            .with_data::<i32>(&[1, 2, 3, 4])
            .with_shape(&[4]);
        b.write(&path).unwrap();
        path
    };
    let buffered = |bytes| {
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(bytes)
    };

    // Check file bytes and reopening after each rejected open.
    let untouched = |label: &str, path: &std::path::Path, before: &[u8]| {
        assert_eq!(
            std::fs::read(path).unwrap(),
            before,
            "{label}: a refused open changed the file"
        );
        let file = File::open(path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4],
            "{label}"
        );
    };

    // An unpaged file is a supported control.
    let unpaged = fixture("unpaged.h5", false);
    let accepted = File::open_rw_with_options(&unpaged, buffered(1 << 20)).unwrap();
    assert_eq!(
        accepted.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    accepted.close().unwrap();

    // The supported 256 KiB budget is below the session's 1 MiB gather budget.
    let small_budget = fixture("small_budget.h5", true);
    let accepted = File::open_rw_with_options(&small_budget, buffered(256 * 1024)).unwrap();
    assert_eq!(
        accepted.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    accepted.close().unwrap();

    let paged = fixture("paged.h5", true);
    let before = std::fs::read(&paged).unwrap();
    let refused = File::open_rw_with_options(&paged, buffered(8192));
    assert!(
        matches!(
            &refused,
            Err(Error::EditUnsupported(
                "a page buffer must be at least the file's file-space page size"
            ))
        ),
        "a budget below one page must be refused, got {refused:?}"
    );
    untouched("budget under one page", &paged, &before);

    // And the pairing a caller reaches by doing nothing, since Always is the
    // default: every barrier there is an fsync that flushes the buffer.
    let refused = File::open_rw_with_options(
        &paged,
        FileAccessProperties::new().with_page_buffer_size(1 << 20),
    );
    assert!(
        matches!(
            &refused,
            Err(Error::EditUnsupported(
                "a page buffer has no effect under a sync policy that flushes it at every step\nHINT: sync only on close, or turn off the page buffer"
            ))
        ),
        "a page buffer under SyncPolicy::Always must be refused, got {refused:?}"
    );
    untouched("page buffer under Always", &paged, &before);

    // A paged file with a version 2 superblock, made by rewriting the version 3 one.
    let old_format = dir.path().join("v2.h5");
    std::fs::copy(&paged, &old_format).unwrap();
    {
        let mut bytes = std::fs::read(&old_format).unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = superblock::read(bytes.as_slice()).unwrap();
        let sig = usize::try_from(address.get()).unwrap();
        assert_eq!(
            sb.version(),
            SuperblockVersion::Three,
            "the fixture must start at the newer format"
        );
        sb.set_version(SuperblockVersion::Two).unwrap();
        let rewritten = hdf5_pure_format::__private::write::Superblock::new(&sb)
            .unwrap()
            .to_bytes()
            .unwrap();
        bytes[sig..sig + rewritten.len()].copy_from_slice(&rewritten);
        std::fs::write(&old_format, &bytes).unwrap();
    }
    let before = std::fs::read(&old_format).unwrap();
    {
        let file = File::open(&old_format).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4]
        );
    }
    let refused = File::open_rw_with_options(&old_format, buffered(1 << 20));
    assert!(
        matches!(
            &refused,
            Err(Error::EditUnsupported(
                "a page buffer requires a version 3 superblock, and this file's is older\nHINT: write or repack the file in the HDF5 1.10 format, or turn off the page buffer"
            ))
        ),
        "a page buffer on a pre-v3 superblock must be refused, got {refused:?}"
    );
    untouched("version-2 superblock", &old_format, &before);

    let no_persist = dir.path().join("no_persist.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page().with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.create_dataset("d")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4]);
    b.write(&no_persist).unwrap();
    let before = std::fs::read(&no_persist).unwrap();
    let refused = File::open_rw_with_options(&no_persist, buffered(1 << 20));
    assert!(
        matches!(
            &refused,
            Err(Error::EditUnsupported(
                "a page buffer on a paged file requires persisted free space\n\
                 HINT: create the file with persisted free space, or turn off the page buffer"
            ))
        ),
        "a page buffer on a PAGE file without persisted free space must be rejected, got {refused:?}"
    );
    untouched("paged, not persisting", &no_persist, &before);

    let paged_userblock = dir.path().join("paged_userblock.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(16 * 1024).unwrap());
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(16 * 1024).unwrap()),
    );
    b.create_dataset("d")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4]);
    b.write(&paged_userblock).unwrap();
    let accepted = File::open_rw_with_options(&paged_userblock, buffered(1 << 20)).unwrap();
    assert_eq!(
        accepted.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    accepted.close().unwrap();

    let swmr = fixture("swmr.h5", false);
    let before = std::fs::read(&swmr).unwrap();
    let refused = File::open_swmr_writer_with_options(&swmr, buffered(1 << 20));
    assert!(
        matches!(
            &refused,
            Err(Error::EditUnsupported(
                "the SWMR writer cannot buffer its writes: its readers observe the order they become visible in\nHINT: turn off the page buffer"
            ))
        ),
        "the SWMR writer must refuse a page buffer, got {refused:?}"
    );
    // A rejected SWMR open must leave the write-status flags clear.
    untouched("swmr", &swmr, &before);
}

#[derive(Clone, Copy)]
enum DefaultOpen {
    Paged,
    Swmr,
    Unpaged,
}

#[rstest]
#[case::paged(DefaultOpen::Paged)]
#[case::swmr(DefaultOpen::Swmr)]
#[case::unpaged(DefaultOpen::Unpaged)]
fn default_access_properties_open_without_a_page_buffer(#[case] mode: DefaultOpen) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("default_access.h5");
    let mut builder = FileBuilder::new();
    if matches!(mode, DefaultOpen::Paged) {
        builder.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::try_from(16 * 1024).unwrap()),
        );
    }
    builder
        .create_dataset("d")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4]);
    builder.write(&path).unwrap();
    let file = match mode {
        DefaultOpen::Swmr => {
            File::open_swmr_writer_with_options(&path, FileAccessProperties::new())
        }
        DefaultOpen::Paged | DefaultOpen::Unpaged => File::open_rw(&path),
    }
    .unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    file.close().unwrap();
}

// Invalid creation/access pairs must be rejected before creating the path.
#[rstest]
#[case::page_larger_than_budget(
    paged_create_properties(FileSpacePageSize::try_from(2 << 20).unwrap()),
    1 << 20, SyncPolicy::OnClose,
    "the page buffer is smaller than the file-space page size, so the file could be created but not opened\nHINT: use a larger page buffer",
)]
#[case::v18(
    crate::FileCreateProperties::new().with_libver_bounds(LibVer::Earliest, LibVer::V18),
    1 << 20, SyncPolicy::OnClose,
    "a page buffer requires a version 3 superblock, and the library-version bounds select the 1.8 format, so the file could be created but not opened\nHINT: raise the lower version bound to HDF5 1.10, or turn off the page buffer",
)]
#[case::v18_to_latest(
    crate::FileCreateProperties::new().with_libver_bounds(LibVer::V18, LibVer::LATEST),
    1 << 20, SyncPolicy::OnClose,
    "a page buffer requires a version 3 superblock, and the library-version bounds select the 1.8 format, so the file could be created but not opened\nHINT: raise the lower version bound to HDF5 1.10, or turn off the page buffer",
)]
#[case::budget_under_one_page(
    paged_create_properties(FileSpacePageSize::try_from(16 * 1024).unwrap()),
    8192, SyncPolicy::OnClose,
    "the page buffer is smaller than the file-space page size, so the file could be created but not opened\nHINT: use a larger page buffer",
)]
#[case::unpaged_budget_under_default_page(
    crate::FileCreateProperties::new(),
    2048,
    SyncPolicy::OnClose,
    "the page buffer is smaller than the file-space page size, so the file could be created but not opened\nHINT: use a larger page buffer"
)]
#[case::default_sync_policy(
    paged_create_properties(FileSpacePageSize::try_from(16 * 1024).unwrap()),
    1 << 20, SyncPolicy::Always,
    "a page buffer has no effect under the default sync policy, which flushes it at every step, so the file could be created but not opened\nHINT: sync only on close, or turn off the page buffer",
)]
#[case::nonpersistent_page(
    crate::FileCreateProperties::new().with_file_space_settings(
        FileSpaceSettings::page().with_persistence(false).build(),
    ),
    1 << 20, SyncPolicy::OnClose,
    "a page buffer on a paged file requires persisted free space, so the file could be created but not opened\nHINT: persist the free space, or turn off the page buffer",
)]
fn create_with_options_rejects_a_page_buffer_it_could_not_reopen_with(
    #[case] create: crate::FileCreateProperties,
    #[case] budget: usize,
    #[case] policy: SyncPolicy,
    #[case] reason: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rejected.h5");
    let err = File::create_with_options(
        &path,
        create,
        FileAccessProperties::new()
            .with_sync_policy(policy)
            .with_page_buffer_size(budget),
    )
    .unwrap_err();
    let Error::EditUnsupported(message) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(message, reason);
    assert!(!path.exists(), "the rejected creation wrote a file");
}

#[rstest]
#[case::paged(paged_create_properties(FileSpacePageSize::try_from(16 * 1024).unwrap()), 1 << 20)]
#[case::unpaged(crate::FileCreateProperties::new(), 1 << 20)]
#[case::paged_small_budget(paged_create_properties(FileSpacePageSize::try_from(16 * 1024).unwrap()), 256 * 1024)]
fn create_with_options_accepts_a_supported_page_buffer(
    #[case] create: crate::FileCreateProperties,
    #[case] budget: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("accepted.h5");
    let file = File::create_with_options(
        &path,
        create,
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(budget),
    )
    .unwrap();
    assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    assert_eq!(file.root().groups().unwrap(), Vec::<String>::new());
    file.close().unwrap();
    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().datasets().unwrap(), Vec::<String>::new());
    assert_eq!(reopened.root().groups().unwrap(), Vec::<String>::new());
}

fn paged_create_properties(page_size: FileSpacePageSize) -> crate::FileCreateProperties {
    crate::FileCreateProperties::new().with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(page_size)
            .build(),
    )
}

// Count synchronization calls because a missing barrier does not change file bytes.
#[test]
fn close_and_drop_force_their_barrier_under_every_policy() {
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    use crate::edit::WriteEngine;

    let dir = tempfile::tempdir().unwrap();
    let teardown = |name: &str, swmr: bool, explicit: bool| -> u64 {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
        // The persisting fixture requires manager settlement during ordinary teardown.
        b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
        b.write(&path).unwrap();

        let syncs = Arc::new(AtomicU64::new(0));
        let session =
            WriteEngine::open_sync_counting(&path, SyncPolicy::OnClose, Arc::clone(&syncs))
                .unwrap();
        let mut inner = FileInner::from_rw_session(
            session,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        inner.swmr_write = swmr;
        let file = File {
            inner: Arc::new(inner),
        };
        if !swmr {
            // Give ordinary teardown pending append work.
            file.dataset("d")
                .unwrap()
                .append(&[8i32, 9, 10, 11])
                .unwrap();
        }
        assert_eq!(
            syncs.load(AtomicOrdering::Relaxed),
            0,
            "nothing before teardown may sync under OnClose ({name})"
        );

        if explicit {
            file.close().unwrap();
        } else {
            drop(file);
        }
        syncs.load(AtomicOrdering::Relaxed)
    };

    for (name, swmr, explicit) in [
        ("close_plain.h5", false, true),
        ("close_swmr.h5", true, true),
        ("drop_plain.h5", false, false),
        ("drop_swmr.h5", true, false),
    ] {
        assert!(
            teardown(name, swmr, explicit) > 0,
            "{name} must force its barrier: the writes it makes are past the \
             last point a caller could have ordered them"
        );
    }
}

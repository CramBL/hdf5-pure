use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FormatError;
use hdf5_pure::LibVer;
use hdf5_pure::MaxExtent;
use hdf5_pure::MetadataCacheConfig;
use hdf5_pure::SuperblockVersion;
use hdf5_pure::SyncPolicy;
use hdf5_pure::UserblockSize;
use test_util_hdf5::dataset::Unlimited;

/// Writes a latest-format file with one chunked dataset and no userblock.
fn plain_file(path: &std::path::Path) {
    Unlimited::new("d", &[1i32, 2, 3], 3).pure_create(path);
}

/// Writes the same dataset behind a 512-byte userblock.
fn userblock_file(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    Unlimited::new("d", &[1i32, 2, 3], 3).add_to(&mut b);
    b.write(path).unwrap();
}

/// Writes a non-persistent PAGE file with a single chunked dataset.
fn paged_nonpersist_file(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::new(FileSpaceStrategy::Page).with_threshold(0));
    Unlimited::new("d", &[1i32, 2, 3], 3).add_to(&mut b);
    b.write(path).unwrap();
}

#[test]
fn open_rw_appends_to_an_ordinary_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.h5");
    plain_file(&path);

    let file = File::open_rw(&path).unwrap();
    file.dataset("d").unwrap().append(&[4i32]).unwrap();
    file.close().unwrap();

    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_i32()
            .unwrap(),
        vec![1, 2, 3, 4]
    );
}

#[test]
fn open_rw_rejects_in_place_appends_and_persists_staged_appends_on_a_userblock_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub.h5");
    userblock_file(&path);

    let file = File::open_rw(&path).unwrap();

    let mut ds = file.dataset("d").unwrap();
    let err = ds
        .append(&[4i32])
        .expect_err("in-place append needs no userblock");
    test_util_hdf5::assertion::append_in_place_unsupported(
        err,
        "in-place append does not support a file with a userblock (non-zero base address); use Dataset::append_staged",
    );
    ds.append_staged(|b| {
        b.append_i32(&[4, 5]);
    })
    .unwrap();
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read_i32().unwrap(),
        vec![1, 2, 3, 4, 5]
    );
}

#[test]
fn open_rw_commits_staged_appends_to_a_userblock_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub_strict.h5");
    userblock_file(&path);

    let file = File::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    ds.append_staged(|b| {
        b.append_i32(&[4, 5]);
    })
    .unwrap();
    drop(ds);
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read_i32().unwrap(),
        vec![1, 2, 3, 4, 5]
    );
}

#[test]
fn open_rw_applies_configured_metadata_cache_and_invalidates_it_on_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain_cached.h5");
    plain_file(&path);

    let props =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024));
    let file = File::open_rw_with_options(&path, props).unwrap();
    assert!(file.metadata_cache_stats().is_some());
    let mut ds = file.dataset("d").unwrap();
    assert_eq!(ds.read_i32().unwrap(), [1, 2, 3]);
    assert!(file.metadata_cache_stats().unwrap().entries() > 0);
    ds.append(&[4i32]).unwrap();
    assert!(file.metadata_cache_stats().unwrap().invalidations() > 0);
    drop(ds);
    file.close().unwrap();

    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_i32()
            .unwrap(),
        [1, 2, 3, 4]
    );
}

#[test]
fn open_rw_commits_staged_edits_to_a_nonpersistent_page_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged.h5");
    paged_nonpersist_file(&path);
    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.dataset("d").unwrap().read_i32().unwrap(), [1, 2, 3]);
    file.root()
        .create_dataset("added", |builder| {
            builder.with_i32_data(&[7, 8]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read_i32().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        reopened.dataset("added").unwrap().read_i32().unwrap(),
        [7, 8]
    );
}

#[test]
fn open_rw_commits_staged_edits_to_a_nonpersistent_page_file_with_a_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub_paged.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(4096).unwrap());
    b.with_file_space_settings(FileSpaceSettings::new(FileSpaceStrategy::Page).with_threshold(0));
    b.create_dataset("d")
        .with_i32_data(&[1, 2, 3])
        .with_shape(&[3]);
    b.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_dataset("added", |builder| {
            builder.with_i32_data(&[4]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read_i32().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(reopened.dataset("added").unwrap().read_i32().unwrap(), [4]);
}

#[rstest::rstest]
#[case::v0(PreV2Superblock::Zero)]
#[case::v1(PreV2Superblock::One)]
fn open_rw_commits_staged_edits_to_a_pre_v2_superblock_file(#[case] fixture: PreV2Superblock) {
    let dir = tempfile::tempdir().unwrap();
    let (expected_version, path) = match fixture {
        PreV2Superblock::Zero => {
            let path = dir.path().join("v0.h5");
            std::fs::write(&path, test_util::legacy::simple_dataset()).unwrap();
            (SuperblockVersion::Zero, path)
        }
        PreV2Superblock::One => (
            SuperblockVersion::One,
            test_util::copy_data("c/1.8/v1_superblock.h5", dir.path()),
        ),
    };

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.superblock().version(), expected_version);
    file.root()
        .create_dataset("added", |builder| {
            builder.with_i32_data(&[10, 20, 30]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().version(), expected_version);
    assert_eq!(
        reopened.dataset("added").unwrap().read_i32().unwrap(),
        [10, 20, 30]
    );
}

#[test]
fn swmr_writer_appends_to_an_unlimited_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr.h5");
    plain_file(&path);

    let file = File::open_swmr_writer(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    ds.append(&[4i32, 5, 6]).unwrap();
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read_i32().unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn swmr_writer_applies_configured_metadata_cache_and_stays_coherent_across_appends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_cache.h5");
    plain_file(&path);

    let props =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024));
    let writer = File::open_swmr_writer_with_options(&path, props).unwrap();
    assert!(writer.metadata_cache_stats().is_some());

    let mut ds = writer.dataset("d").unwrap();
    assert_eq!(ds.read_i32().unwrap(), [1, 2, 3]);
    let before = writer.metadata_cache_stats().unwrap();
    assert!(before.entries() > 0);

    ds.append(&[4i32, 5, 6]).unwrap();
    assert_eq!(ds.shape().unwrap(), [6]);
    assert_eq!(ds.read_i32().unwrap(), [1, 2, 3, 4, 5, 6]);
    assert_eq!(
        writer.dataset("d").unwrap().read_i32().unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
    drop(ds);
    writer.close().unwrap();
}

#[test]
fn create_with_options_commits_to_nonpersistent_page_and_userblock_files_and_rejects_invalid_page_buffers()
 {
    let dir = tempfile::tempdir().unwrap();

    let paged = dir.path().join("paged.h5");
    let file = File::create_with_options(
        &paged,
        FileCreateProperties::new()
            .with_file_space_settings(FileSpaceSettings::new(FileSpaceStrategy::Page)),
        FileAccessProperties::new(),
    )
    .unwrap();
    file.root()
        .create_dataset("d", |builder| {
            builder.with_i32_data(&[1, 2]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_eq!(
        File::open(&paged)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_i32()
            .unwrap(),
        [1, 2]
    );

    let ub = dir.path().join("ub.h5");
    let file = File::create_with_options(
        &ub,
        FileCreateProperties::new().with_userblock(UserblockSize::MIN),
        FileAccessProperties::new(),
    )
    .unwrap();
    file.root()
        .create_dataset("d", |builder| {
            builder.with_i32_data(&[3, 4]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_eq!(
        File::open(&ub)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_i32()
            .unwrap(),
        [3, 4]
    );

    let rejected = dir.path().join("rejected_page_buffer.h5");
    let err = File::create_with_options(
        &rejected,
        FileCreateProperties::new(),
        FileAccessProperties::new().with_page_buffer_size(4096),
    )
    .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        err,
        "a page buffer does nothing under the default SyncPolicy::Always, whose every barrier is an fsync that flushes it, so creating one this way would write the file and then fail to open it; add with_sync_policy(SyncPolicy::OnClose) to the access properties, or drop the page buffer",
    );
    assert!(!rejected.exists());

    let rejected_nonpersistent = dir.path().join("rejected_nonpersistent_page_buffer.h5");
    let err = File::create_with_options(
        &rejected_nonpersistent,
        FileCreateProperties::new()
            .with_file_space_settings(FileSpaceSettings::new(FileSpaceStrategy::Page)),
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(4096),
    )
    .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        err,
        "a page buffer on a paged file requires persisted free space, so creating one this way would write the file and then fail to open it; enable with_persistence(true) on FileSpaceSettings, or drop the page buffer",
    );
    assert!(!rejected_nonpersistent.exists());
}

#[test]
fn create_with_options_writes_a_paged_file_with_a_userblock_that_reopens_read_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_userblock.h5");
    let file = File::create_with_options(
        &path,
        paged_userblock_properties(4096),
        FileAccessProperties::new(),
    )
    .unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_i32_data(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_dataset("e", |b| {
            b.with_i32_data(&[4, 5]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_i32().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(file.dataset("e").unwrap().read_i32().unwrap(), vec![4, 5]);
}

#[test]
fn create_with_options_rejects_a_paged_userblock_that_is_not_a_whole_number_of_pages() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paged_partial_userblock.h5");
    let err = File::create_with_options(
        &path,
        paged_userblock_properties(512),
        FileAccessProperties::new(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::UserblockNotPageAligned(512, 4096))
        ),
        "{err:?}"
    );
    assert!(!path.exists());
}

fn paged_userblock_properties(userblock: u64) -> FileCreateProperties {
    FileCreateProperties::new()
        .with_userblock(UserblockSize::try_from(userblock).unwrap())
        .with_file_space_settings(
            FileSpaceSettings::new(FileSpaceStrategy::Page)
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::DEFAULT),
        )
}

/// A file that persists its free-space managers under the default `FsmAggr`
/// strategy: an ordinary growing file with a version 3 superblock and no userblock.
fn fsm_persisting_file(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
            .with_persistence(true)
            .with_threshold(0),
    );
    Unlimited::new("samples", &[0u64, 1, 2, 3], 4).add_to(&mut b);
    b.write(path).unwrap();
}

#[test]
fn open_rw_edits_a_persisting_fsm_file_and_keeps_its_strategy() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fsm.h5");
    fsm_persisting_file(&path);

    let file = File::open_rw(&path).unwrap();

    let mut ds = file.dataset("samples").unwrap();
    ds.append(&[4u64, 5, 6, 7]).unwrap();
    drop(ds);
    // A staged edit as well as the immediate append, so the commit this session
    // performs writes a change.
    file.root()
        .create_dataset("second", |b| {
            b.with_u64_data(&[10, 11]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("samples").unwrap().read_u64().unwrap(),
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        reopened.dataset("second").unwrap().read_u64().unwrap(),
        vec![10, 11]
    );
    assert_eq!(
        reopened
            .file_space_settings()
            .unwrap()
            .map(|settings| settings.strategy()),
        Some(FileSpaceStrategy::FsmAggr),
        "the bounded session must leave the file's recorded strategy alone"
    );
}

/// The reporter's exact call in issue #389: create a persisting `FsmAggr` file
/// with a default access list, then append to an unlimited chunked dataset.
#[test]
fn create_with_options_of_a_persisting_fsm_file_appends_and_reopens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("created.h5");

    let file = File::create_with_options(
        &path,
        FileCreateProperties::new().with_file_space_settings(
            FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
                .with_persistence(true)
                .with_threshold(0),
        ),
        FileAccessProperties::new(),
    )
    .unwrap();

    file.root()
        .create_dataset("samples", |b| {
            b.with_u64_data(&[0u64; 256])
                .with_shape(&[256])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[256]);
        })
        .unwrap();
    file.commit().unwrap();

    let batch: Vec<u64> = (0..256).collect();
    let mut ds = file.dataset("samples").unwrap();
    for _ in 0..64 {
        ds.append(&batch).unwrap();
    }
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("samples").unwrap().read_u64().unwrap(),
        core::iter::repeat_n(0u64, 256)
            .chain(batch.iter().copied().cycle().take(64 * 256))
            .collect::<Vec<_>>()
    );
}

#[rstest::rstest]
#[case::default(FileCreateProperties::new())]
#[case::fsm_aggr_persisting(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
                    .with_persistence(true)
                    .with_threshold(0),
            ))]
#[case::fsm_aggr_transient(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_threshold(0),
            ))]
#[case::aggr_persisting(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::Aggr)
                    .with_persistence(true)
                    .with_threshold(0),
            ))]
#[case::aggr_transient(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::Aggr).with_threshold(0),
            ))]
#[case::none_persisting(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::None)
                    .with_persistence(true)
                    .with_threshold(0),
            ))]
#[case::none_transient(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::None).with_threshold(0),
            ))]
#[case::page_persisting(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::Page)
                    .with_persistence(true)
                    .with_threshold(0)
                    .with_page_size(FileSpacePageSize::DEFAULT),
            ))]
#[case::page_transient(FileCreateProperties::new().with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::Page)
                    .with_threshold(0)
                    .with_page_size(FileSpacePageSize::DEFAULT),
            ))]
#[case::userblock(FileCreateProperties::new().with_userblock(UserblockSize::MIN))]
#[case::page_persisting_userblock(FileCreateProperties::new()
                .with_userblock(UserblockSize::try_from(4096).unwrap())
                .with_file_space_settings(
                    FileSpaceSettings::new(FileSpaceStrategy::Page)
                        .with_persistence(true)
                        .with_threshold(0)
                        .with_page_size(FileSpacePageSize::DEFAULT),
                ))]
#[case::libver_1_8(FileCreateProperties::new().with_libver_bounds(LibVer::Earliest, LibVer::V18))]
fn create_with_options_reopens_read_write_for_every_creation_property_case(
    #[case] create: FileCreateProperties,
) {
    let access = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("created.h5");
    File::create_with_options(&path, create, access)
        .unwrap()
        .close()
        .unwrap();
    File::open_rw_with_options(&path, access)
        .unwrap()
        .close()
        .unwrap();
}

#[derive(Clone, Copy)]
enum PreV2Superblock {
    Zero,
    One,
}

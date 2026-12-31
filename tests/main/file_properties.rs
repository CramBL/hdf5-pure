//! One `FileAccessProperties` (`fapl`) for every open, and `FileCreateProperties`
//! (`fcpl`) as a reusable creation-property value (issues #204, #205).

use hdf5_pure::CreationOrder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::LengthWidth;
use hdf5_pure::LinkPhaseChange;
use hdf5_pure::OffsetWidth;
use hdf5_pure::SuperblockVersion;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    ChunkCacheConfig, Error, File, FileAccessProperties, FileBuilder, FileCreateProperties,
    FileLocking, FileSpaceStrategy, FormatError, LibVer,
};
use test_util::btree::v1 as btree_v1;
use test_util::image::Image;
use test_util::legacy;
use test_util::local_heap::Segment;
use test_util::object_header::{Message, MessageType, v1};
use test_util::superblock;
use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::reader::ReadBackend;
use test_util_io::{CountingSource, MemorySource, SharedSource};

fn write_chunked(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.create_dataset("data")
        .with_data::<f64>(&(0..4096).map(f64::from).collect::<Vec<_>>())
        .with_shape(&[4096])
        .with_chunks(&[256]);
    b.write(path).unwrap();
}

/// The whole point of #204: one properties value configured once, then handed to
/// both a read path and a read-write path.
#[test]
fn one_properties_value_serves_read_and_read_write_opens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared.h5");
    write_chunked(&path);

    let properties = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(1 << 20))
        .with_locking(FileLocking::Disabled);

    // Read path.
    {
        let file = File::open_with_options(&path, properties).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read::<f64>().unwrap().len(),
            4096
        );
    }
    // Read-write path — the same value, which had no spelling before #204.
    {
        let file = File::open_rw_with_options(&path, properties).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read::<f64>().unwrap().len(),
            4096
        );
    }
}

#[test]
fn open_rw_honors_the_configured_chunk_cache() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache.h5");
    write_chunked(&path);

    // Each handle holds an exclusive lock for its life, so scope them.
    {
        let enabled = FileAccessProperties::new()
            .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(1 << 20));
        let file = File::open_rw_with_options(&path, enabled).unwrap();
        let ds = file.dataset("data").unwrap();
        ds.read::<f64>().unwrap();
        let stats = ds.chunk_cache_stats();
        assert!(
            stats.cached_chunks() > 0,
            "an enabled chunk cache should retain chunks on the mirror backend, got {stats:?}"
        );
    }
    {
        let disabled = FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled());
        let file = File::open_rw_with_options(&path, disabled).unwrap();
        let ds = file.dataset("data").unwrap();
        ds.read::<f64>().unwrap();
        assert_eq!(
            ds.chunk_cache_stats().cached_chunks(),
            0,
            "a disabled chunk cache must retain nothing"
        );
    }
}

#[test]
fn open_rw_honors_the_locking_policy() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bounded_lock.h5");
    write_chunked(&path);

    let unlocked = FileAccessProperties::new().with_locking(FileLocking::Disabled);
    let _first = File::open_rw_with_options(&path, unlocked).unwrap();
    // Nothing is locked, so a second read-write open and a plain read both succeed.
    File::open_rw_with_options(&path, unlocked)
        .expect("a second Disabled bounded open should succeed: neither took a lock");
    File::open(&path).expect("a reader should succeed against a Disabled bounded writer");
}

#[test]
fn open_rw_locks_by_default() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bounded_default.h5");
    write_chunked(&path);

    let _held = File::open_rw(&path).unwrap();
    let error = File::open_rw(&path).unwrap_err();
    test_util_hdf5::assertion::file_locked(error, &path);
}

/// #205: the same creation properties, applied as a value or one at a time, must
/// produce the identical file.
#[test]
fn create_properties_match_the_individual_setters() {
    let properties = FileCreateProperties::new()
        .with_userblock(UserblockSize::MIN)
        .with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(8)
                .with_page_size(FileSpacePageSize::DEFAULT)
                .build(),
        );

    let from_value = {
        let mut b = FileBuilder::new();
        b.with_create_properties(properties);
        b.create_dataset("d").with_data::<f64>(&[1.0, 2.0]);
        b.finish().unwrap()
    };
    let from_setters = {
        let mut b = FileBuilder::new();
        b.with_userblock(UserblockSize::MIN);
        b.with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(8)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
        b.create_dataset("d").with_data::<f64>(&[1.0, 2.0]);
        b.finish().unwrap()
    };
    assert_eq!(
        from_value, from_setters,
        "applying an fcpl value must equal setting each property individually"
    );
}

/// A layout defined once in a helper and reused, which is the composition #205
/// exists to enable.
#[test]
fn create_properties_are_reusable_across_files() {
    fn shared_layout() -> FileCreateProperties {
        FileCreateProperties::new().with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(4)
                .build(),
        )
    }

    let dir = tempfile::tempdir().unwrap();
    for name in ["a.h5", "b.h5"] {
        let path = dir.path().join(name);
        let mut b = FileBuilder::new();
        b.with_create_properties(shared_layout());
        b.create_dataset("d").with_data::<f64>(&[1.0]);
        b.write(&path).unwrap();

        let file = File::open(&path).unwrap();
        let info = file
            .file_space_info()
            .unwrap()
            .expect("the strategy should be recorded in the superblock extension");
        assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
        assert!(info.persist());
        assert_eq!(info.threshold(), 4);
    }
}

/// `File::create` gained creation properties: they were previously unreachable
/// through the owned-handle path, which always got the defaults.
#[test]
fn create_with_options_records_creation_properties() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("created.h5");

    let file = File::create_with_options(
        &path,
        FileCreateProperties::new().with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(16)
                .build(),
        ),
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();
    file.root().create_group("g").unwrap();
    file.commit().unwrap();
    drop(file);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.group("g").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
    let info = file
        .file_space_info()
        .unwrap()
        .expect("strategy should be recorded");
    assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
    assert_eq!(info.threshold(), 16);
}

#[test]
fn create_with_default_options_matches_create() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.h5");
    let b = dir.path().join("b.h5");

    File::create(&a).unwrap().close().unwrap();
    File::create_with_options(&b, FileCreateProperties::new(), FileAccessProperties::new())
        .unwrap()
        .close()
        .unwrap();

    assert_eq!(
        std::fs::read(&a).unwrap(),
        std::fs::read(&b).unwrap(),
        "default properties must reproduce the plain `create` file"
    );
}

#[test]
fn const_creation_properties_distinguish_unset_and_explicit_default_page_sizes() {
    const DEFAULT: FileCreateProperties = FileCreateProperties::new();
    const WITH_PAGE: FileCreateProperties = DEFAULT.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_page_size(FileSpacePageSize::DEFAULT)
            .build(),
    );
    assert_eq!(DEFAULT.file_space_settings(), None);
    assert_eq!(
        WITH_PAGE
            .file_space_settings()
            .map(|settings| settings.page_size()),
        Some(FileSpacePageSize::DEFAULT)
    );
}

#[test]
fn creation_properties_preserve_typed_userblock_size() {
    const DEFAULT: FileCreateProperties = FileCreateProperties::new();
    const WITH_USERBLOCK: FileCreateProperties = DEFAULT.with_userblock(UserblockSize::MIN);
    assert_eq!(DEFAULT.userblock(), UserblockSize::NONE);
    assert_eq!(WITH_USERBLOCK.userblock(), UserblockSize::MIN);
    let copied = WITH_USERBLOCK;
    let mut builder = FileBuilder::new();
    builder.with_create_properties(copied);
    builder.create_dataset("d").with_data::<f64>(&[1.0]);
    let bytes = builder.finish().unwrap();
    assert_eq!(
        &bytes[512..512 + superblock::SIGNATURE.len()],
        superblock::SIGNATURE
    );
}

/// `with_create_properties` documents that it overwrites any value set
/// individually before the call. That has to include the properties the list
/// leaves *unset*, or handing over a property list defines the file only
/// partly — and for the library-version bounds, the leftover decides the on-disk
/// format of a file whose property list names no version at all.
#[test]
fn create_properties_reset_the_properties_they_do_not_carry() {
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(8)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    b.with_userblock(UserblockSize::try_from(1024).unwrap());
    b.with_create_properties(FileCreateProperties::new());
    b.create_dataset("d").with_data::<f64>(&[1.0]);
    let overwritten = b.finish().unwrap();

    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<f64>(&[1.0]);
    let pristine = b.finish().unwrap();

    assert_eq!(
        overwritten, pristine,
        "an empty property list must leave the builder at its defaults"
    );
    assert_eq!(
        overwritten[8], 3,
        "the stale 1.8 bound decided the format of a list that named no version"
    );
}

/// A refusal must not be destructive. Every library-version and userblock check
/// runs before the writer emits a byte, so `FileBuilder::write` has nothing to
/// write and must leave the destination path exactly as it found it — the
/// `File::create` it used to open up front truncates, so the caller lost the
/// file they were overwriting *and* got an error.
#[test]
fn a_refused_build_does_not_touch_the_destination_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("existing.h5");
    let previous = b"the caller's existing file";
    std::fs::write(&path, previous).unwrap();

    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("d")
        .with_data::<i32>(&(0..100).collect::<Vec<_>>())
        .with_chunks(&[10]);
    let Error::Format(actual) = b.write(&path).unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content: "a chunked, filtered, or resizable dataset",
            needs: "v1.10",
            writing: "v1.8"
        }
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        previous,
        "the refused build overwrote the destination"
    );

    // And a build refused at a path that did not exist creates nothing, rather
    // than leaving an empty file where a reader would then find a truncated one.
    let fresh = dir.path().join("fresh.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("d")
        .with_data::<i32>(&(0..100).collect::<Vec<_>>())
        .with_chunks(&[10]);
    let error = b.write(&fresh).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::LibverTooOldForContent {
                content: "a chunked, filtered, or resizable dataset",
                needs: "v1.10",
                writing: "v1.8"
            })
        ),
        "{error:?}"
    );
    assert!(!fresh.exists(), "the refused build created an empty file");

    // The same path still writes normally when the build is accepted.
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("d").with_data::<f64>(&[1.0, 2.0]);
    b.write(&path).unwrap();
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.0, 2.0]
    );
}

/// An editing session adds whatever the content needs by default, which is what
/// lets a file the C library wrote under its own bounds be edited at all — but
/// adding a chunked dataset to an HDF5 1.8 file needs the version 4 layout and a
/// 1.10 chunk index, so it makes that file need 1.10 while its superblock still
/// says 1.8. Setting the fapl's library-version bound is how a caller says the
/// file must stay loadable by the old reader it was written for.
#[test]
fn an_editing_session_honors_the_library_version_bound() {
    fn stage_chunked(session: &File) {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&(0..100).collect::<Vec<_>>())
                    .with_chunks(&[10]);
            })
            .unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    b.write(&path).unwrap();

    let bounded = FileAccessProperties::new().with_libver_bounds(LibVer::Earliest, LibVer::V18);
    {
        let session = File::open_rw_with_options(&path, bounded).unwrap();
        stage_chunked(&session);
        let err = session.commit().unwrap_err();
        let Error::Format(actual) = err else {
            panic!("expected a format error");
        };
        assert_eq!(
            actual,
            FormatError::LibverTooOldForContent {
                content: "a chunked, filtered, or resizable dataset",
                needs: "v1.10",
                writing: "v1.8"
            }
        );
    }

    // The commit is all-or-nothing: the refusal left the file as it was.
    {
        let file = File::open(&path).unwrap();
        test_util_hdf5::assertion::path_not_found(file.dataset("added").unwrap_err(), "added");
        assert_eq!(
            file.dataset("values").unwrap().read::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0]
        );
    }

    // A contiguous addition is expressible in the 1.8 format and still lands, so
    // the bound refuses the content rather than the session.
    {
        let session = File::open_rw_with_options(&path, bounded).unwrap();
        session
            .root()
            .create_dataset("plain", |b| {
                b.with_data::<f64>(&[4.0, 5.0]);
            })
            .unwrap();
        session.commit().unwrap();
    }
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("plain")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![4.0, 5.0]
    );

    // Unset, the same chunked edit is accepted — the refusal is the caller's
    // choice, not a new blanket rule, so issue #101's C-library-file edits keep
    // working.
    {
        let session = File::open_rw_with_options(&path, FileAccessProperties::new()).unwrap();
        stage_chunked(&session);
        session.commit().unwrap();
    }
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("added")
            .unwrap()
            .read::<i32>()
            .unwrap()
            .len(),
        100
    );
}

#[rstest::rstest]
#[case::no_userblock(0)]
#[case::minimum_userblock(512)]
#[case::one_kibibyte(1024)]
#[case::two_kibibytes(2048)]
fn userblock_size_sets_signature_offset_in_buffered_streamed_and_owned_output(
    #[case] raw_size: u64,
) {
    let size = UserblockSize::try_from(raw_size).unwrap();
    let properties = FileCreateProperties::new().with_userblock(size);
    let build = || {
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        if size != UserblockSize::NONE {
            builder.with_userblock_content(b"wrapper");
        }
        builder.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
        builder
    };
    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(buffered, streamed);
    let offset = usize::try_from(raw_size).unwrap();
    assert_eq!(
        &buffered[offset..offset + superblock::SIGNATURE.len()],
        superblock::SIGNATURE
    );
    if size != UserblockSize::NONE {
        assert_eq!(&buffered[..7], b"wrapper");
        assert!(buffered[7..offset].iter().all(|&byte| byte == 0));
    }
    let file = File::from_bytes(buffered).unwrap();
    assert_eq!(file.superblock().base_address().get(), size.get());
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("owned.h5");
    let file = File::create_with_options(&path, properties, FileAccessProperties::new()).unwrap();
    file.root()
        .create_dataset("data", |builder| {
            builder.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(file.superblock().base_address().get(), size.get());
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        &bytes[offset..offset + superblock::SIGNATURE.len()],
        superblock::SIGNATURE
    );
    assert!(bytes[..offset].iter().all(|&byte| byte == 0));
}

#[rstest::rstest]
#[case::unset(None, None)]
#[case::explicit_default(None, Some(FileSpacePageSize::DEFAULT))]
#[case::strategy_only(Some(FileSpaceStrategy::FsmAggr), None)]
#[case::minimum(None, Some(FileSpacePageSize::MIN))]
#[case::irregular(None, Some(FileSpacePageSize::try_from(3000).unwrap()))]
#[case::maximum(None, Some(FileSpacePageSize::MAX))]
fn creation_paths_preserve_page_size_configuration(
    #[case] strategy: Option<FileSpaceStrategy>,
    #[case] page_size: Option<FileSpacePageSize>,
) {
    let mut properties = FileCreateProperties::new();
    if strategy.is_some() || page_size.is_some() {
        let settings =
            file_space::build_settings(strategy.unwrap_or(FileSpaceStrategy::FsmAggr), |managed| {
                managed
            })
            .with_page_size(page_size.unwrap_or(FileSpacePageSize::DEFAULT));
        properties = properties.with_file_space_settings(settings);
    }
    assert_eq!(
        properties
            .file_space_settings()
            .map(|settings| settings.page_size()),
        page_size.or(strategy.map(|_| FileSpacePageSize::DEFAULT))
    );
    let build = || {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(
            FileSpaceSettings::fsm_aggr().with_page_size(FileSpacePageSize::MAX),
        );
        builder.with_create_properties(properties);
        builder
    };
    let expected = (strategy.is_some() || page_size.is_some()).then(|| {
        (
            strategy.unwrap_or(FileSpaceStrategy::FsmAggr),
            page_size.unwrap_or(FileSpacePageSize::DEFAULT),
        )
    });
    let bytes = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, bytes);
    let file = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(
        file.file_space_info()
            .unwrap()
            .map(|info| (info.strategy(), info.page_size().unwrap())),
        expected
    );

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("written.h5");
    build().write(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.file_space_info()
            .unwrap()
            .map(|info| (info.strategy(), info.page_size().unwrap())),
        expected
    );

    let owned_path = directory.path().join("owned.h5");
    let file =
        File::create_with_options(&owned_path, properties, FileAccessProperties::new()).unwrap();
    assert_eq!(
        file.file_space_info()
            .unwrap()
            .map(|info| (info.strategy(), info.page_size().unwrap())),
        expected
    );
    file.close().unwrap();
    assert_eq!(std::fs::read(&owned_path).unwrap(), bytes);
}

#[rstest::rstest]
#[case::default_untracked(LinkPhaseChange::default(), CreationOrder::Untracked)]
#[case::always_dense_tracked(LinkPhaseChange::AlwaysDense, CreationOrder::Tracked)]
#[case::custom_indexed(LinkPhaseChange::from_constants::<12, 4>(), CreationOrder::Indexed)]
#[case::one_way_tracked(LinkPhaseChange::from_constants::<6, 0>(), CreationOrder::Tracked)]
fn file_builder_root_group_link_setters_match_create_properties(
    #[case] phase_change: LinkPhaseChange,
    #[case] order: CreationOrder,
) {
    let from_setters = {
        let mut builder = FileBuilder::new();
        builder
            .with_root_group_link_phase_change(phase_change)
            .with_root_group_link_creation_order(order);
        builder.create_dataset("second").with_data::<i32>(&[2]);
        builder.create_dataset("first").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    let from_properties = {
        let mut builder = FileBuilder::new();
        builder.with_create_properties(
            FileCreateProperties::new()
                .with_root_group_link_phase_change(phase_change)
                .with_root_group_link_creation_order(order),
        );
        builder.create_dataset("second").with_data::<i32>(&[2]);
        builder.create_dataset("first").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    assert_eq!(from_setters, from_properties);

    let file = File::from_bytes(from_setters).unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), phase_change);
    assert_eq!(file.root().link_creation_order().unwrap(), order);
}

#[test]
fn file_builder_root_group_link_setters_interoperate_with_create_properties() {
    let initial_phase = LinkPhaseChange::from_constants::<10, 5>();
    let override_phase = LinkPhaseChange::from_constants::<14, 7>();

    let reset_bytes = {
        let mut builder = FileBuilder::new();
        builder
            .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_root_group_link_creation_order(CreationOrder::Indexed)
            .with_create_properties(FileCreateProperties::new());
        builder.create_dataset("d").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    let default_bytes = {
        let mut builder = FileBuilder::new();
        builder.create_dataset("d").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    assert_eq!(reset_bytes, default_bytes);

    let override_phase_only = {
        let mut builder = FileBuilder::new();
        builder
            .with_create_properties(
                FileCreateProperties::new()
                    .with_root_group_link_phase_change(initial_phase)
                    .with_root_group_link_creation_order(CreationOrder::Indexed),
            )
            .with_root_group_link_phase_change(override_phase);
        builder.create_dataset("d").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    let file = File::from_bytes(override_phase_only).unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), override_phase);
    assert_eq!(
        file.root().link_creation_order().unwrap(),
        CreationOrder::Indexed
    );

    let override_order_only = {
        let mut builder = FileBuilder::new();
        builder
            .with_create_properties(
                FileCreateProperties::new()
                    .with_root_group_link_phase_change(initial_phase)
                    .with_root_group_link_creation_order(CreationOrder::Indexed),
            )
            .with_root_group_link_creation_order(CreationOrder::Tracked);
        builder.create_dataset("d").with_data::<i32>(&[1]);
        builder.finish().unwrap()
    };
    let file = File::from_bytes(override_order_only).unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), initial_phase);
    assert_eq!(
        file.root().link_creation_order().unwrap(),
        CreationOrder::Tracked
    );
}

#[test]
fn file_create_properties_reads_default_file_and_omits_libver_bounds() {
    let default_bytes = {
        let mut builder = FileBuilder::new();
        builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
        builder.finish().unwrap()
    };
    let file = File::from_bytes(default_bytes).unwrap();
    assert_eq!(
        file.create_properties().unwrap(),
        FileCreateProperties::new()
    );

    for (low, high) in [
        (LibVer::Earliest, LibVer::V18),
        (LibVer::V110, LibVer::LATEST),
    ] {
        let mut builder = FileBuilder::new();
        builder.with_libver_bounds(low, high);
        builder.create_dataset("d").with_data::<i32>(&[1]);
        let bounded = File::from_bytes(builder.finish().unwrap()).unwrap();
        assert_eq!(bounded.create_properties().unwrap().libver_bounds(), None);
    }
}

#[rstest::rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn file_create_properties_reads_and_round_trips_widths(
    #[case] offset_width: OffsetWidth,
    #[case] length_width: LengthWidth,
) {
    let expected = FileCreateProperties::new()
        .with_offset_width(offset_width)
        .with_length_width(length_width);
    let mut builder = FileBuilder::new();
    builder.with_create_properties(expected);
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let read = file.create_properties().unwrap();
    assert_eq!(read, expected);

    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(read);
    rebuilt.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let file2 = File::from_bytes(rebuilt.finish().unwrap()).unwrap();
    assert_eq!(file2.create_properties().unwrap(), read);
}

#[rstest::rstest]
#[case::plain(0, 0)]
#[case::userblock_512(512, 512)]
#[case::userblock_4096(4096, 4096)]
#[case::relocated_jammed(0, 512)]
#[case::relocated_unjammed(512, 0)]
fn file_create_properties_reads_effective_userblock_including_relocated_images(
    #[case] stored_base: usize,
    #[case] signature_offset: usize,
) {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(stored_base as u64).unwrap());
    builder.create_dataset("d").with_data::<i32>(&[7, 8]);
    let original = builder.finish().unwrap();

    let mut image = vec![0_u8; signature_offset];
    image.extend_from_slice(&original[stored_base..]);

    let file = File::from_bytes(image).unwrap();
    let expected_userblock = UserblockSize::try_from(signature_offset as u64).unwrap();
    let read = file.create_properties().unwrap();
    assert_eq!(
        read,
        FileCreateProperties::new().with_userblock(expected_userblock)
    );

    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(read);
    rebuilt.create_dataset("d").with_data::<i32>(&[7, 8]);
    let file2 = File::from_bytes(rebuilt.finish().unwrap()).unwrap();
    assert_eq!(file2.create_properties().unwrap(), read);
}

#[rstest::rstest]
#[case::absent(None)]
#[case::none(Some(FileSpaceSettings::none()))]
#[case::aggr(Some(FileSpaceSettings::aggr()))]
#[case::fsm_aggr_default(Some(FileSpaceSettings::fsm_aggr().build()))]
#[case::fsm_aggr_persistent(Some(
    FileSpaceSettings::fsm_aggr()
        .with_persistence(true)
        .with_threshold(16)
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
        .build()
))]
#[case::page_nonpersistent(Some(
    FileSpaceSettings::page()
        .with_persistence(false)
        .with_threshold(4)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build()
))]
#[case::page_persistent(Some(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(64)
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
        .build()
))]
fn file_create_properties_reads_and_round_trips_file_space_settings(
    #[case] settings: Option<FileSpaceSettings>,
) {
    let mut expected = FileCreateProperties::new();
    if let Some(settings) = settings {
        expected = expected.with_file_space_settings(settings);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(expected);
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let read = file.create_properties().unwrap();
    assert_eq!(
        read.file_space_settings(),
        file.file_space_settings().unwrap()
    );
    assert_eq!(read, expected);

    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(read);
    rebuilt.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let file2 = File::from_bytes(rebuilt.finish().unwrap()).unwrap();
    assert_eq!(file2.create_properties().unwrap(), read);
}

#[rstest::rstest]
#[case::default_untracked(LinkPhaseChange::default(), CreationOrder::Untracked)]
#[case::always_dense_tracked(LinkPhaseChange::AlwaysDense, CreationOrder::Tracked)]
#[case::custom_indexed(LinkPhaseChange::from_constants::<12, 4>(), CreationOrder::Indexed)]
#[case::one_way_indexed(LinkPhaseChange::from_constants::<10, 0>(), CreationOrder::Indexed)]
fn file_create_properties_reads_and_round_trips_root_group_link_policies(
    #[case] phase_change: LinkPhaseChange,
    #[case] order: CreationOrder,
) {
    let expected = FileCreateProperties::new()
        .with_root_group_link_phase_change(phase_change)
        .with_root_group_link_creation_order(order);
    let mut builder = FileBuilder::new();
    builder
        .with_root_group_link_phase_change(phase_change)
        .with_root_group_link_creation_order(order);
    builder.create_dataset("b").with_data::<i32>(&[2]);
    builder.create_dataset("a").with_data::<i32>(&[1]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let read = file.create_properties().unwrap();
    assert_eq!(
        read.root_group_link_phase_change(),
        file.root().link_phase_change().unwrap()
    );
    assert_eq!(
        read.root_group_link_creation_order(),
        file.root().link_creation_order().unwrap()
    );
    assert_eq!(read, expected);

    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(read);
    rebuilt.create_dataset("b").with_data::<i32>(&[2]);
    rebuilt.create_dataset("a").with_data::<i32>(&[1]);
    let file2 = File::from_bytes(rebuilt.finish().unwrap()).unwrap();
    assert_eq!(file2.create_properties().unwrap(), read);
}

#[test]
fn file_create_properties_reads_legacy_v0_and_v1_superblocks_and_v1_root_group() {
    let v0_file = File::from_bytes(legacy::Fixture::SimpleDataset.build()).unwrap();
    assert_eq!(v0_file.superblock().version(), SuperblockVersion::Zero);
    assert_eq!(
        v0_file.create_properties().unwrap(),
        FileCreateProperties::new()
    );

    let widths = Widths::FOUR;
    let placeholder = superblock::v0::Superblock::new(widths).version_1().build();
    let mut image = Image::starting_with(&vec![0_u8; placeholder.len()]);
    let mut segment = Segment::of_names(0, &[""]);
    segment
        .bytes
        .resize(segment.bytes.len().next_multiple_of(8), 0);
    segment.at = image.append_aligned(&segment.bytes, 8) as u64;
    let heap_addr = image.append_aligned(&segment.header(widths), 8) as u64;
    let tree = btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0], &[], widths);
    let tree_addr = image.append_aligned(&tree, 8) as u64;
    let mut table = u32::try_from(tree_addr).unwrap().to_le_bytes().to_vec();
    table.extend_from_slice(&u32::try_from(heap_addr).unwrap().to_le_bytes());
    let root_addr = image.append_aligned(
        &v1::Header::new()
            .message(Message::new(MessageType::SYMBOL_TABLE, &table))
            .build(),
        8,
    ) as u64;
    let eof = image.as_bytes().len() as u64;
    image.place(
        0,
        &superblock::v0::Superblock::new(widths)
            .version_1()
            .root_group(0, root_addr)
            .eof_address(eof)
            .build(),
    );
    let v1_file = File::from_bytes(image.build()).unwrap();
    assert_eq!(v1_file.superblock().version(), SuperblockVersion::One);
    assert_eq!(
        v1_file.create_properties().unwrap(),
        FileCreateProperties::new()
            .with_offset_width(OffsetWidth::Four)
            .with_length_width(LengthWidth::Four)
    );
}

#[test]
fn file_create_properties_matches_across_all_backends_and_rejects_closed_handles() {
    let expected = FileCreateProperties::new()
        .with_offset_width(OffsetWidth::Four)
        .with_length_width(LengthWidth::Eight)
        .with_userblock(UserblockSize::try_from(4096).unwrap())
        .with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(32)
                .with_page_size(FileSpacePageSize::DEFAULT)
                .build(),
        )
        .with_root_group_link_phase_change(LinkPhaseChange::from_constants::<12, 4>())
        .with_root_group_link_creation_order(CreationOrder::Indexed);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("all-backends.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(expected);
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();

    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Buffered,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        assert_eq!(file.create_properties().unwrap(), expected);
        let closed = file.clone();
        file.close().unwrap();
        let err = closed.create_properties().unwrap_err();
        assert!(matches!(err, Error::FileClosed), "{err:?}");
    }

    let rw = File::open_rw(&path).unwrap();
    assert_eq!(rw.create_properties().unwrap(), expected);
    rw.root()
        .create_dataset("staged", |dataset| {
            dataset.with_data::<i32>(&[4, 5]);
        })
        .unwrap();
    assert_eq!(rw.create_properties().unwrap(), expected);
    rw.commit().unwrap();
    assert_eq!(rw.create_properties().unwrap(), expected);
    let closed_rw = rw.clone();
    rw.close().unwrap();
    let err = closed_rw.create_properties().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    let swmr = File::open_swmr(&path).unwrap();
    assert_eq!(swmr.create_properties().unwrap(), expected);
    let closed_swmr = swmr.clone();
    swmr.close().unwrap();
    let err = closed_swmr.create_properties().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    directory.close().unwrap();
}

#[test]
fn file_create_properties_round_trips_combined_configuration() {
    let expected = FileCreateProperties::new()
        .with_offset_width(OffsetWidth::Four)
        .with_length_width(LengthWidth::Two)
        .with_userblock(UserblockSize::try_from(4096).unwrap())
        .with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(16)
                .with_page_size(FileSpacePageSize::DEFAULT)
                .build(),
        )
        .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
        .with_root_group_link_creation_order(CreationOrder::Indexed);

    let mut first_builder = FileBuilder::new();
    first_builder.with_create_properties(expected);
    first_builder
        .create_dataset("values")
        .with_data::<i32>(&[10, 20, 30]);
    let file1 = File::from_bytes(first_builder.finish().unwrap()).unwrap();
    let props = file1.create_properties().unwrap();
    assert_eq!(props, expected);

    let mut second_builder = FileBuilder::new();
    second_builder.with_create_properties(props);
    second_builder
        .create_dataset("values")
        .with_data::<i32>(&[10, 20, 30]);
    let file2 = File::from_bytes(second_builder.finish().unwrap()).unwrap();
    assert_eq!(file2.create_properties().unwrap(), props);
}

#[rstest::rstest]
#[case::without_extension(None)]
#[case::with_extension(Some(FileSpaceSettings::fsm_aggr().with_persistence(true).build()))]
fn file_create_properties_parses_root_header_once(#[case] settings: Option<FileSpaceSettings>) {
    let mut builder = FileBuilder::new();
    builder
        .with_root_group_link_phase_change(LinkPhaseChange::from_constants::<12, 4>())
        .with_root_group_link_creation_order(CreationOrder::Indexed);
    if let Some(settings) = settings {
        builder.with_file_space_settings(settings);
    }
    builder.create_dataset("a").with_data::<i32>(&[1]);
    let bytes = builder.finish().unwrap();

    let source = SharedSource::new(CountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source(source.clone()).unwrap();

    source.reset();
    let _ = file.create_properties().unwrap();
    let combined_reads = source.read_count();
    let combined_bytes = source.bytes_read();

    source.reset();
    let _ = file.file_space_settings().unwrap();
    let fs_reads = source.read_count();
    let fs_bytes = source.bytes_read();

    source.reset();
    let _ = file.root().link_phase_change().unwrap();
    let phase_reads = source.read_count();
    let phase_bytes = source.bytes_read();

    source.reset();
    let _ = file.root().link_creation_order().unwrap();
    let order_reads = source.read_count();

    assert!(phase_reads > 0);
    assert!(order_reads > 0);
    assert_eq!(combined_reads, fs_reads + phase_reads);
    assert_eq!(combined_bytes, fs_bytes + phase_bytes);
    assert!(combined_reads < fs_reads + phase_reads + order_reads);
}

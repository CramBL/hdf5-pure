//! SWMR status flags across the writer's lifetime and recovery.

use hdf5_pure::{
    Error, File, FileAccessProperties, MetadataCacheConfig, ReadSeekSource, SuperblockStatusFlags,
};
use hdf5_pure_core::__private::SuperblockStatusFlagsExt;
use rstest::rstest;
use test_util::superblock;
use test_util_hdf5::dataset::Unlimited;

#[test]
fn swmr_flag_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    {
        let data: Vec<i32> = (0..5).collect();
        Unlimited::new("d", &data, 1).pure_create(&path);
    }
    assert_eq!(
        superblock::consistency_flags(&path),
        SuperblockStatusFlags::new().bits(),
        "freshly created file is not SWMR-flagged"
    );
    {
        let w = File::open_swmr_writer(&path).unwrap();
        assert_eq!(
            superblock::consistency_flags(&path),
            SuperblockStatusFlags::swmr_write_marked().bits(),
            "flag set while writer is open"
        );
        w.dataset("d").unwrap().append(&[5, 6, 7]).unwrap();
        assert_eq!(
            superblock::consistency_flags(&path),
            SuperblockStatusFlags::swmr_write_marked().bits(),
            "flag stays set across appends"
        );
        w.close().unwrap();
    }
    assert_eq!(
        superblock::consistency_flags(&path),
        SuperblockStatusFlags::new().bits(),
        "flag cleared on clean close"
    );

    // Simulate a crashed writer (flag left set), then recover.
    {
        let w = File::open_swmr_writer(&path).unwrap();
        w.dataset("d").unwrap().append(&[8]).unwrap();
        // Skipping Drop leaves the flag set, as a crash would.
        #[expect(clippy::mem_forget, reason = "the test models a writer that crashed")]
        std::mem::forget(w);
    }
    assert_eq!(
        superblock::consistency_flags(&path),
        SuperblockStatusFlags::swmr_write_marked().bits(),
        "flag left set after simulated crash"
    );
    File::clear_status_flags(&path).unwrap();
    assert_eq!(
        superblock::consistency_flags(&path),
        SuperblockStatusFlags::new().bits(),
        "clear_status_flags recovers the file"
    );
}

#[test]
fn open_swmr_uses_positioned_io_and_invalidates_metadata_cache_on_refresh() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr-cache.h5");
    Unlimited::new("d", &(0..10).collect::<Vec<i32>>(), 2).pure_create(&path);

    let mut uncached = File::open_swmr(&path).unwrap();
    assert_eq!(uncached.metadata_cache_stats(), None);

    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut cached = File::open_swmr_with_options(&path, properties).unwrap();
    assert!(cached.metadata_cache_stats().is_some());
    assert_eq!(
        cached.dataset("d").unwrap().read_i32().unwrap(),
        (0..10).collect::<Vec<_>>()
    );
    let warmed = cached.metadata_cache_stats().unwrap();
    assert!(warmed.entries() > 0);
    assert!(warmed.bytes() > 0);

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("d")
        .unwrap()
        .append(&(10..40).collect::<Vec<_>>())
        .unwrap();

    assert_eq!(cached.dataset("d").unwrap().shape().unwrap(), vec![10]);
    let pre_refresh = cached.metadata_cache_stats().unwrap();
    assert!(pre_refresh.hits() > warmed.hits());

    cached.refresh().unwrap();
    let post_refresh = cached.metadata_cache_stats().unwrap();
    assert_eq!(post_refresh.entries(), 0);
    assert_eq!(post_refresh.bytes(), 0);
    assert_eq!(post_refresh.invalidations(), pre_refresh.entries() as u64);

    assert_eq!(cached.dataset("d").unwrap().shape().unwrap(), vec![40]);
    assert_eq!(
        cached.dataset("d").unwrap().read_i32().unwrap(),
        (0..40).collect::<Vec<_>>()
    );
    let repopulated = cached.metadata_cache_stats().unwrap();
    assert!(repopulated.entries() > 0);
    assert_eq!(cached.dataset("d").unwrap().shape().unwrap(), vec![40]);
    assert!(cached.metadata_cache_stats().unwrap().hits() > repopulated.hits());

    uncached.refresh().unwrap();
    assert_eq!(uncached.metadata_cache_stats(), None);
    assert_eq!(
        uncached.dataset("d").unwrap().read_i32().unwrap(),
        (0..40).collect::<Vec<_>>()
    );

    cached.close().unwrap();
    uncached.close().unwrap();
    writer.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_reader_observes_concurrent_writer_appends_across_refreshes(#[case] cached: bool) {
    const INITIAL: usize = 16;
    const BATCHES: usize = 20;
    const BATCH_LEN: usize = 16;
    const FINAL_LEN: usize = INITIAL + BATCHES * BATCH_LEN;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr-concurrent.h5");
    Unlimited::new("d", &(0..INITIAL as i32).collect::<Vec<_>>(), 4).pure_create(&path);

    let writer = File::open_swmr_writer(&path).unwrap();
    let properties = if cached {
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20))
    } else {
        FileAccessProperties::new()
    };
    let mut reader = File::open_swmr_with_options(&path, properties).unwrap();

    let writer_thread = std::thread::spawn(move || {
        let mut dataset = writer.dataset("d").unwrap();
        for batch in 0..BATCHES {
            let start = (INITIAL + batch * BATCH_LEN) as i32;
            let values: Vec<i32> = (start..start + BATCH_LEN as i32).collect();
            dataset.append(&values).unwrap();
        }
        drop(dataset);
        writer.close().unwrap();
    });

    let mut observed = 0usize;
    while observed < FINAL_LEN {
        reader.refresh().unwrap();
        let values = reader.dataset("d").unwrap().read_i32().unwrap();
        assert!(values.len() >= observed);
        assert_eq!(values, (0..values.len() as i32).collect::<Vec<_>>());
        observed = values.len();
    }

    writer_thread.join().unwrap();
    reader.refresh().unwrap();
    assert_eq!(
        reader.dataset("d").unwrap().read_i32().unwrap(),
        (0..FINAL_LEN as i32).collect::<Vec<_>>()
    );
    reader.close().unwrap();
}

#[test]
fn refresh_rejects_non_swmr_opens_and_outstanding_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr-errors.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let mut opened = File::open(&path).unwrap();
    let err = opened.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    opened.close().unwrap();

    let mut from_bytes = File::from_bytes(std::fs::read(&path).unwrap()).unwrap();
    let err = from_bytes.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    from_bytes.close().unwrap();

    let source = ReadSeekSource::new(std::fs::File::open(&path).unwrap()).unwrap();
    let mut from_source = File::from_source(source).unwrap();
    let err = from_source.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    from_source.close().unwrap();

    let mut rw = File::open_rw(&path).unwrap();
    let err = rw.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    rw.close().unwrap();

    let mut writer = File::open_swmr_writer(&path).unwrap();
    let err = writer.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    writer.close().unwrap();

    let mut reader = File::open_swmr(&path).unwrap();
    let dataset = reader.dataset("d").unwrap();
    let err = reader.refresh().unwrap_err();
    assert!(matches!(err, Error::HandlesOutstanding), "{err:?}");
    drop(dataset);

    let root = reader.root();
    let err = reader.refresh().unwrap_err();
    assert!(matches!(err, Error::HandlesOutstanding), "{err:?}");
    drop(root);

    let cloned = reader.clone();
    let err = reader.refresh().unwrap_err();
    assert!(matches!(err, Error::HandlesOutstanding), "{err:?}");
    drop(cloned);

    reader.refresh().unwrap();
    reader.close().unwrap();
}

#[test]
fn uncached_swmr_reader_reads_appended_chunks_after_external_growth_before_refresh() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr-live-growth.h5");
    Unlimited::new("d", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let mut reader = File::open_swmr(&path).unwrap();
    assert!(matches!(
        reader.dataset("d").unwrap().chunk_reads(),
        Err(Error::Format(hdf5_pure::FormatError::ChunkedReadError(message)))
            if message == "deferred chunk reads require a stable read-only file"
    ));
    let initial_size = reader.file_size();
    let initial_eof = reader.superblock().eof_address();
    assert_eq!(
        reader.dataset("d").unwrap().read_i32().unwrap(),
        (0..16).collect::<Vec<_>>()
    );

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("d")
        .unwrap()
        .append(&(16..256).collect::<Vec<_>>())
        .unwrap();

    assert_eq!(reader.file_size(), initial_size);
    assert_eq!(reader.superblock().eof_address(), initial_eof);
    assert_eq!(
        reader.dataset("d").unwrap().read_i32().unwrap(),
        (0..256).collect::<Vec<_>>()
    );

    reader.refresh().unwrap();
    assert!(reader.file_size() > initial_size);
    assert!(reader.superblock().eof_address() > initial_eof);
    assert_eq!(
        reader.dataset("d").unwrap().read_i32().unwrap(),
        (0..256).collect::<Vec<_>>()
    );

    reader.close().unwrap();
    writer.close().unwrap();
}

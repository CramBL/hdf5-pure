use core::fmt::Debug;
use core::panic::AssertUnwindSafe;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;
use std::fs;
use std::panic;
use std::path::Path;
use std::sync::mpsc;
use std::thread;

use hdf5_pure::{
    AttrValue, Datatype, Error, File, FileAccessProperties, FileBuilder, FileCreateProperties,
    FileSpaceSettings, MaxExtent, MetadataCacheConfig, Object, ReadSeekSource,
    VlenStringReadOptions,
};
use rstest::rstest;
use test_util_hdf5::assertion;
use test_util_hdf5::dataset::Unlimited;

#[rstest]
#[case::open_rw(false)]
#[case::create(true)]
fn strong_close_on_writable_file_releases_exclusive_lock_and_invalidates_surviving_handles(
    #[case] use_create: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("writable.h5");
    let file = if use_create {
        open_created_fixture(&path)
    } else {
        write_editable_fixture(&path);
        File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
        )
        .unwrap()
    };

    let surviving_file = file.clone();
    let root = file.root();
    let mut series = file.dataset("series").unwrap();
    let mut borrowed_source = file.dataset("borrowed").unwrap();
    let owned_source = file.dataset("owned").unwrap();
    let attr = series.attr("unit").unwrap().unwrap();

    assert_eq!(series.shape().unwrap(), [4]);
    assert_eq!(series.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert!(series.chunk_cache_stats().cached_chunks() > 0);
    assert_eq!(root.datasets().unwrap(), ["series", "borrowed", "owned"]);
    assert_eq!(attr.value().unwrap(), AttrValue::String(String::from("s")));

    let mut borrowed_appender = borrowed_source.buffered_appender().unwrap();
    borrowed_appender.append(&[50_i32]).unwrap();
    let mut owned_appender = owned_source.into_buffered_appender().unwrap();
    owned_appender.append(&[60_i32]).unwrap();

    file.close().unwrap();

    let reopened_read = File::open(&path).unwrap();
    assert_eq!(
        reopened_read
            .dataset("series")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2, 3, 4]
    );
    reopened_read.close().unwrap();

    let reopened_rw = File::open_rw(&path).unwrap();
    reopened_rw.close().unwrap();

    assert_file_closed(surviving_file.dataset("series"));
    assert_file_closed(surviving_file.commit());
    assert_file_closed(surviving_file.sync());
    assert_file_closed(surviving_file.reusable_space_stats());
    assert_file_closed(surviving_file.reusable_free_sections());
    assert!(!surviving_file.has_staged_edits());
    assert_eq!(surviving_file.metadata_cache_stats(), None);
    assert_file_closed(surviving_file.clone().close());
    assert_file_closed(surviving_file.close_weak());

    assert_file_closed(root.datasets());
    assert_file_closed(root.create_group("after"));
    assert_file_closed(series.shape());
    assert_file_closed(series.datatype());
    assert_file_closed(series.layout());
    assert_file_closed(series.chunks());
    assert_file_closed(series.attrs());
    assert_file_closed(series.read::<i32>());
    assert_file_closed(series.append(&[5_i32]));
    assert!(!series.is_chunked());
    let stats = series.chunk_cache_stats();
    assert!(!stats.index_loaded());
    assert_eq!(stats.cached_chunks(), 0);
    assert_eq!(stats.cached_bytes(), 0);
    series.reset_chunk_cache_stats();
    assert_eq!(series.chunk_cache_stats().invalidations(), 0);
    assert_file_closed(attr.value());

    assert_file_closed(borrowed_appender.append(&[51_i32]));
    assert_file_closed(borrowed_appender.flush());
    assert_file_closed(borrowed_appender.finish());
    assert_file_closed(owned_appender.append(&[61_i32]));
    assert_file_closed(owned_appender.flush());
    assert_file_closed(owned_appender.finish());

    drop(attr);
    drop(series);
    drop(borrowed_source);
    drop(root);
}

#[test]
fn strong_close_on_read_only_file_releases_shared_lock_and_invalidates_surviving_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("readonly.h5");
    write_editable_fixture(&path);

    let file = File::open_with_options(
        &path,
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
    )
    .unwrap();
    let surviving_file = file.clone();
    let root = file.root();
    let series = file.dataset("series").unwrap();
    let attr = series.attr("unit").unwrap().unwrap();
    assert_eq!(series.shape().unwrap(), [4]);
    assert_eq!(series.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert!(file.metadata_cache_stats().is_some());
    assert!(series.chunk_cache_stats().cached_chunks() > 0);
    let expected_size = file.file_size();

    file.close().unwrap();

    let reopened_rw = File::open_rw(&path).unwrap();
    reopened_rw.close().unwrap();

    assert_eq!(surviving_file.file_size(), expected_size);
    assert_eq!(surviving_file.metadata_cache_stats(), None);
    assert_file_closed(surviving_file.dataset("series"));
    assert_file_closed(surviving_file.clone().close());
    assert_file_closed(surviving_file.close_weak());
    assert_file_closed(root.datasets());
    assert_file_closed(series.shape());
    assert_file_closed(series.datatype());
    assert_file_closed(series.layout());
    assert_file_closed(series.chunks());
    assert_file_closed(series.attrs());
    assert_file_closed(series.read::<i32>());
    assert_file_closed(attr.value());
    let cache_stats = series.chunk_cache_stats();
    assert!(!cache_stats.index_loaded());
    assert_eq!(cache_stats.cached_chunks(), 0);
    assert_eq!(cache_stats.cached_bytes(), 0);

    drop(attr);
    drop(series);
    drop(root);
}

#[test]
fn concurrent_strong_close_during_warm_reads_releases_shared_lock_and_closes_surviving_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("concurrent_strong_close.h5");
    let expected: Vec<i32> = (0..128).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[32]);
    builder.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let independent_a = file.dataset("chunks").unwrap();
    let independent_b = file.dataset("chunks").unwrap();

    for dataset in [&independent_a, &independent_b] {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        assert_eq!(dataset.datatype().unwrap(), Datatype::i32());
        assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 4);
        dataset.reset_chunk_cache_stats();
    }

    let cloned_a = independent_a.clone();
    let cloned_b = independent_a.clone();
    let datasets = [independent_a, independent_b, cloned_a, cloned_b];

    let stop = AtomicBool::new(false);
    let (ready_tx, ready_rx) = mpsc::channel();

    thread::scope(|scope| {
        let _stop_on_drop = StopOnDrop(&stop);
        let mut readers = Vec::with_capacity(datasets.len());
        for dataset in &datasets {
            let mut ready_tx = Some(ready_tx.clone());
            let expected = &expected;
            let stop = &stop;
            readers.push(scope.spawn(move || {
                let mut warm_reads = 0_usize;
                while !stop.load(Ordering::Acquire) {
                    match dataset.read::<i32>() {
                        Ok(values) => {
                            assert_eq!(values, *expected);
                            warm_reads += 1;
                        }
                        Err(Error::FileClosed) => {}
                        Err(err) => panic!("expected data or FileClosed, got {err:?}"),
                    }
                    match dataset.datatype() {
                        Ok(datatype) => assert_eq!(datatype, Datatype::i32()),
                        Err(Error::FileClosed) => {}
                        Err(err) => panic!("expected datatype or FileClosed, got {err:?}"),
                    }
                    if warm_reads >= 16
                        && let Some(tx) = ready_tx.take()
                    {
                        tx.send(()).unwrap();
                    }
                }
                assert!(warm_reads >= 16);
            }));
        }
        drop(ready_tx);

        for _ in 0..datasets.len() {
            ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        }

        file.close().unwrap();

        let reopened_rw = File::open_rw(&path).unwrap();
        reopened_rw.close().unwrap();

        stop.store(true, Ordering::Release);
        for reader in readers {
            reader.join().unwrap();
        }
    });

    for dataset in &datasets {
        assert_file_closed(dataset.read::<i32>());
        assert_file_closed(dataset.datatype());
        let stats = dataset.chunk_cache_stats();
        assert_eq!(stats.misses(), 0);
        assert!(stats.hits() >= 16 * 4);
    }

    drop(datasets);
}

#[test]
fn weak_close_on_read_only_file_holds_shared_lock_and_upgrades_to_strong_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("readonly_weak.h5");
    write_editable_fixture(&path);

    let file = File::open(&path).unwrap();
    let surviving_file = file.clone();
    let series = file.dataset("series").unwrap();

    file.close_weak().unwrap();

    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    assert_eq!(series.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert_file_closed(surviving_file.clone().close_weak());

    surviving_file.close().unwrap();

    File::open_rw(&path).unwrap().close().unwrap();
    assert_file_closed(series.read::<i32>());
    drop(series);
}

#[test]
fn weak_close_on_writable_file_rejects_double_weak_close_and_upgrades_to_strong_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("upgrade.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data(&[1_i32, 2, 3]);
    builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let surviving_file = file.clone();
    let target = file.dataset("target").unwrap();
    let Object::Dataset(ref_dataset) = file
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0)
    else {
        panic!("expected dereferenced dataset");
    };

    file.close_weak().unwrap();

    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    assert_file_closed(surviving_file.clone().close_weak());
    assert_file_closed(surviving_file.commit());
    assert_eq!(target.read::<i32>().unwrap(), [1, 2, 3]);
    let stale_err = ref_dataset.read::<i32>().unwrap_err();
    assert!(matches!(stale_err, Error::StaleHandle), "{stale_err:?}");

    surviving_file.close().unwrap();

    File::open_rw(&path).unwrap().close().unwrap();
    assert_file_closed(target.read::<i32>());
    assert_file_closed(ref_dataset.read::<i32>());
    drop(ref_dataset);
    drop(target);
}

#[test]
fn strong_and_weak_close_on_swmr_reader_preserve_refreshed_len_and_reject_refresh_after_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_reader.h5");
    Unlimited::new("values", &[1_i32, 2, 3, 4], 4).pure_create(&path);

    let reader = File::open_swmr_with_options(
        &path,
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
    )
    .unwrap();
    let refreshed_len = reader.file_size();
    let mut surviving = reader.clone();
    let dataset = reader.dataset("values").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert!(reader.metadata_cache_stats().is_some());

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("values")
        .unwrap()
        .append(&[5_i32, 6, 7, 8])
        .unwrap();
    writer.close().unwrap();
    assert!(fs::metadata(&path).unwrap().len() > refreshed_len);
    assert_eq!(surviving.file_size(), refreshed_len);

    reader.close_weak().unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert_eq!(surviving.file_size(), refreshed_len);
    assert_file_closed(surviving.clone().close_weak());

    surviving.clone().close().unwrap();
    assert_eq!(surviving.file_size(), refreshed_len);
    assert_eq!(surviving.metadata_cache_stats(), None);
    assert_file_closed(dataset.read::<i32>());
    drop(dataset);
    assert_file_closed(surviving.refresh());
}

#[rstest]
#[case::strong(false)]
#[case::weak_then_strong(true)]
fn swmr_writer_close_clears_status_flags_and_handles_surviving_handles(#[case] weak_first: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_writer.h5");
    Unlimited::new("values", &[1_i32, 2, 3, 4], 4).pure_create(&path);

    let writer = File::open_swmr_writer(&path).unwrap();
    let surviving = writer.clone();
    let mut dataset = writer.dataset("values").unwrap();
    dataset.append(&[5_i32, 6, 7, 8]).unwrap();

    if weak_first {
        writer.close_weak().unwrap();
        assert_file_closed(dataset.append(&[9_i32, 10, 11, 12]));
        assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_file_closed(surviving.clone().close_weak());
        surviving.close().unwrap();
    } else {
        writer.close().unwrap();
        assert_file_closed(surviving.close());
    }

    assert_file_closed(dataset.read::<i32>());
    assert_file_closed(dataset.append(&[9_i32, 10, 11, 12]));
    drop(dataset);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4, 5, 6, 7, 8]
    );
    reopened.close().unwrap();
}

#[test]
fn strong_close_on_from_source_and_from_bytes_invalidates_handles_and_preserves_file_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sources.h5");
    write_editable_fixture(&path);
    let raw = fs::read(&path).unwrap();

    let from_bytes = File::from_bytes(raw.clone()).unwrap();
    let bytes_clone = from_bytes.clone();
    let bytes_ds = from_bytes.dataset("series").unwrap();
    assert_eq!(bytes_ds.read::<i32>().unwrap(), [1, 2, 3, 4]);
    from_bytes.close().unwrap();
    assert_eq!(bytes_clone.file_size(), raw.len() as u64);
    assert_file_closed(bytes_ds.read::<i32>());
    assert_file_closed(bytes_clone.close());

    let source = ReadSeekSource::new(fs::File::open(&path).unwrap()).unwrap();
    let from_source = File::from_source_with_options(
        source,
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
    )
    .unwrap();
    let source_clone = from_source.clone();
    let source_ds = from_source.dataset("series").unwrap();
    assert_eq!(source_ds.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert!(from_source.metadata_cache_stats().is_some());
    from_source.close().unwrap();
    assert_eq!(source_clone.file_size(), raw.len() as u64);
    assert_eq!(source_clone.metadata_cache_stats(), None);
    assert_file_closed(source_ds.read::<i32>());
    assert_file_closed(source_clone.close());
}

#[test]
fn strong_close_captures_final_post_truncation_file_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncate_size.h5");
    let create =
        FileCreateProperties::new().with_file_space_settings(FileSpaceSettings::fsm_aggr().build());
    let file = File::create_with_options(&path, create, FileAccessProperties::new()).unwrap();
    file.root()
        .create_dataset("small", |dataset| {
            dataset.with_data(&[1_u8; 64]);
        })
        .unwrap();
    file.commit().unwrap();
    let before_close = file.file_size();
    let surviving = file.clone();

    file.close().unwrap();

    let disk_len = fs::metadata(&path).unwrap().len();
    assert!(disk_len < before_close);
    assert_eq!(surviving.file_size(), disk_len);
    drop(surviving);
}

#[rstest]
#[case::strong(false)]
#[case::weak(true)]
fn failed_commit_during_close_leaves_file_open_and_usable(#[case] weak: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("failed_close.h5");
    write_editable_fixture(&path);

    let file = File::open_rw(&path).unwrap();
    let surviving = file.clone();
    let series = file.dataset("series").unwrap();
    file.copy("missing_source", "copied").unwrap();

    let err = if weak {
        file.close_weak().unwrap_err()
    } else {
        file.close().unwrap_err()
    };
    assertion::path_not_found(err, "missing_source");

    assertion::file_locked(File::open_rw(&path).unwrap_err(), &path);
    assert_eq!(series.read::<i32>().unwrap(), [1, 2, 3, 4]);
    surviving.root().create_group("after_failure").unwrap();
    surviving.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().groups().unwrap(), ["after_failure"]);
    reopened.close().unwrap();
    drop(series);
}

#[rstest]
#[case::open(VisitMode::Open)]
#[case::from_bytes(VisitMode::FromBytes)]
#[case::open_rw(VisitMode::OpenRw)]
fn reentrant_access_inside_visit_vlen_strings_panics_without_deadlocking_concurrent_close(
    #[case] mode: VisitMode,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("labels")
        .with_vlen_strings(&["alpha", "beta"]);
    builder.write(&path).unwrap();

    let file = match mode {
        VisitMode::Open => File::open(&path).unwrap(),
        VisitMode::FromBytes => File::from_bytes(fs::read(&path).unwrap()).unwrap(),
        VisitMode::OpenRw => File::open_rw(&path).unwrap(),
    };
    let dataset = file.dataset("labels").unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let panic_payload = thread::scope(|scope| {
        let closer = scope.spawn({
            let file = file.clone();
            move || {
                entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let close_handle = thread::spawn(move || file.close());
                thread::sleep(Duration::from_millis(30));
                release_tx.send(()).unwrap();
                close_handle.join().unwrap()
            }
        });

        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            dataset
                .visit_vlen_strings(VlenStringReadOptions::default(), |_| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                    file.root().datasets().ok();
                })
                .ok();
        }));

        closer.join().unwrap().unwrap();
        result.unwrap_err()
    });

    let message = panic_payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic_payload.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(message.contains("re-entrant"), "{message:?}");
    assert_file_closed(dataset.read_vlen_strings(VlenStringReadOptions::default()));
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::open_close(ReadOnlyOpenMode::Open, ReentrantCall::Close)]
#[case::from_bytes_close(ReadOnlyOpenMode::FromBytes, ReentrantCall::Close)]
#[case::open_read(ReadOnlyOpenMode::Open, ReentrantCall::Read)]
#[case::from_bytes_read(ReadOnlyOpenMode::FromBytes, ReentrantCall::Read)]
fn reentrant_close_and_read_inside_visit_vlen_strings_panic_on_read_only_files(
    #[case] mode: ReadOnlyOpenMode,
    #[case] call: ReentrantCall,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_reentrant.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("labels")
        .with_vlen_strings(&["alpha", "beta"]);
    builder
        .create_dataset("values")
        .with_data(&[10_i32, 20, 30]);
    builder.write(&path).unwrap();

    let file = match mode {
        ReadOnlyOpenMode::FromBytes => File::from_bytes(fs::read(&path).unwrap()).unwrap(),
        ReadOnlyOpenMode::Open => File::open(&path).unwrap(),
    };
    let labels = file.dataset("labels").unwrap();
    let values = file.dataset("values").unwrap();

    let panic_payload = panic::catch_unwind(AssertUnwindSafe(|| {
        labels
            .visit_vlen_strings(VlenStringReadOptions::default(), |_| match call {
                ReentrantCall::Close => {
                    file.clone().close().ok();
                }
                ReentrantCall::Read => {
                    values.read::<i32>().ok();
                }
            })
            .ok();
    }))
    .unwrap_err();

    let message = panic_payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic_payload.downcast_ref::<&str>().copied());
    assert_eq!(
        message,
        Some(
            "re-entrant acquisition of the same ReadWriteLock on one \
             thread: a File handle cannot be re-entered from inside a visitor or Source callback"
        )
    );
    assert_eq!(
        labels
            .read_vlen_strings(VlenStringReadOptions::default())
            .unwrap(),
        ["alpha", "beta"]
    );
    assert_eq!(values.read::<i32>().unwrap(), [10, 20, 30]);
    drop(values);
    drop(labels);
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum ReadOnlyOpenMode {
    FromBytes,
    Open,
}

#[derive(Clone, Copy)]
enum ReentrantCall {
    Close,
    Read,
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
enum VisitMode {
    FromBytes,
    Open,
    OpenRw,
}

fn write_editable_fixture(path: &Path) {
    let mut builder = FileBuilder::new();
    builder.set_attr("title", AttrValue::String(String::from("fixture")));
    builder
        .create_dataset("series")
        .with_data(&[1_i32, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .set_attr("unit", AttrValue::String(String::from("s")));
    builder
        .create_dataset("borrowed")
        .with_data(&[10_i32, 20, 30, 40])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("owned")
        .with_data(&[100_i32, 200, 300, 400])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(path).unwrap();
}

fn open_created_fixture(path: &Path) -> File {
    let file = File::create(path).unwrap();
    file.root()
        .set_attr("title", AttrValue::String(String::from("fixture")))
        .unwrap();
    file.root()
        .create_dataset("series", |dataset| {
            dataset
                .with_data(&[1_i32, 2, 3, 4])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()])
                .set_attr("unit", AttrValue::String(String::from("s")));
        })
        .unwrap();
    file.root()
        .create_dataset("borrowed", |dataset| {
            dataset
                .with_data(&[10_i32, 20, 30, 40])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    file.root()
        .create_dataset("owned", |dataset| {
            dataset
                .with_data(&[100_i32, 200, 300, 400])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    file.commit().unwrap();
    file
}

fn assert_file_closed<T: Debug>(result: Result<T, Error>) {
    let err = result.unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
}

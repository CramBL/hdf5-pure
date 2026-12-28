use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Condvar, Mutex};
use std::thread;

use rstest::rstest;

use super::super::*;
use crate::FileBuilder;
use crate::edit::PersistedFreeSpacePolicy;
use crate::image::{InMemoryBackend, StorageBackend};

#[rstest]
#[case::chunked("chunked")]
#[case::contiguous("contiguous")]
fn reads_on_two_threads_access_the_storage_of_one_session_at_the_same_time(
    #[case] path: &str,
    #[values(false, true)] cloned: bool,
) {
    let pauses = Arc::new(StoragePauses::default());
    let file = open_session(Arc::clone(&pauses));
    let first = file.dataset(path).unwrap();
    let second = if cloned {
        first.clone()
    } else {
        file.dataset(path).unwrap()
    };

    pauses.two_reads_required.store(true, Ordering::Relaxed);
    let values = thread::scope(|scope| {
        [&first, &second]
            .map(|dataset| scope.spawn(|| dataset.read::<u32>().unwrap()))
            .map(|reader| reader.join().unwrap())
    });

    assert_eq!(values, [[0, 1, 2, 3], [0, 1, 2, 3]]);
}

#[rstest]
#[case::append(|file: &File| file.dataset("chunked").unwrap().append(&[4u32]).unwrap())]
#[case::commit(|file: &File| file.commit().unwrap())]
#[case::staged_deletion(|file: &File| file.root().delete("contiguous").unwrap())]
fn an_edit_finishes_only_after_a_running_read_section(#[case] edit: fn(&File)) {
    let file = open_session(Arc::default());
    let (started, edit_started) = mpsc::channel();
    let (finished, edit_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner
            .with_open_read_section(|_| {
                scope.spawn(|| {
                    started.send(()).unwrap();
                    edit(&file);
                    finished.send(()).unwrap();
                });
                edit_started.recv().unwrap();
                assert_eq!(
                    edit_finished.recv_timeout(Duration::from_millis(100)),
                    Err(RecvTimeoutError::Timeout)
                );
            })
            .unwrap();
        edit_finished.recv_timeout(DEADLINE).unwrap();
    });
}

#[rstest]
#[case::append(|_: &File, dataset: &mut Dataset| {
    let mut elements = AppendBuilder::new();
    elements.append::<u32>(&[4]);
    dataset.append_prebuilt(&elements)
})]
#[case::staged_deletion(|file: &File, _: &mut Dataset| file.root().delete("contiguous"))]
fn an_edit_that_waits_for_the_session_during_close_returns_file_closed(
    #[case] edit: fn(&File, &mut Dataset) -> Result<(), Error>,
    #[values(false, true)] weak: bool,
) {
    let pauses = Arc::new(StoragePauses::default());
    let file = open_session(Arc::clone(&pauses));
    let mut dataset = file.dataset("chunked").unwrap();
    file.root().create_group("staged").unwrap();
    let (sync_started, first_sync) = mpsc::channel();
    *pauses.sync_started.lock().unwrap() = Some(sync_started);

    let err = thread::scope(|scope| {
        let waiting_edit = scope.spawn({
            let (file, dataset) = (&file, &mut dataset);
            move || {
                first_sync.recv().unwrap();
                edit(file, dataset)
            }
        });
        if weak {
            file.clone().close_weak().unwrap();
        } else {
            file.clone().close().unwrap();
        }
        waiting_edit.join().unwrap().unwrap_err()
    });

    assert!(matches!(err, Error::FileClosed), "{err:?}");
    if weak {
        assert_eq!(dataset.read::<u32>().unwrap(), [0, 1, 2, 3]);
    } else {
        let read_err = dataset.read::<u32>().unwrap_err();
        assert!(matches!(read_err, Error::FileClosed), "{read_err:?}");
    }
    assert!(!file.has_staged_edits());
}

#[test]
fn a_read_that_waits_for_the_session_during_strong_close_returns_file_closed() {
    let pauses = Arc::new(StoragePauses::default());
    let file = open_session(Arc::clone(&pauses));
    let dataset = file.dataset("chunked").unwrap();
    file.root().create_group("staged").unwrap();
    let (sync_started, first_sync) = mpsc::channel();
    *pauses.sync_started.lock().unwrap() = Some(sync_started);

    let err = thread::scope(|scope| {
        let waiting_read = scope.spawn({
            let dataset = &dataset;
            move || {
                first_sync.recv().unwrap();
                dataset.read::<u32>()
            }
        });
        file.clone().close().unwrap();
        waiting_read.join().unwrap().unwrap_err()
    });

    assert!(matches!(err, Error::FileClosed), "{err:?}");
}

#[test]
fn an_append_to_an_unlimited_dataset_is_buffered_during_a_running_read_section() {
    let file = open_session(Arc::default());
    let mut dataset = file.dataset("chunked").unwrap();
    let mut appender = dataset.buffered_appender().unwrap();
    let (finished, append_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner
            .with_open_read_section(|_| {
                scope.spawn(|| {
                    appender.append(&[4u32]).unwrap();
                    finished.send(()).unwrap();
                });
                append_finished.recv_timeout(DEADLINE).unwrap();
            })
            .unwrap();
    });
    assert_eq!(appender.buffered_elements(), 1);
}

#[test]
fn warm_append_geometry_runs_during_a_running_read_section_and_repopulates_after_commit() {
    let file = open_finite_session();
    let dataset = file.dataset("finite").unwrap();

    let cold = dataset.append_geometry().unwrap();
    assert_eq!(cold.chunk_elems, 8);
    assert_eq!(cold.current_dim, 4);
    assert_eq!(cold.maximum, MaxExtent::fixed(16).unwrap());

    let (finished, lookup_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner
            .with_open_read_section(|_| {
                scope.spawn(|| {
                    let warm = dataset.append_geometry().unwrap();
                    finished
                        .send((warm.chunk_elems, warm.current_dim, warm.maximum))
                        .unwrap();
                });
                let (chunk_elems, current_dim, maximum) =
                    lookup_finished.recv_timeout(DEADLINE).unwrap();
                assert_eq!(chunk_elems, 8);
                assert_eq!(current_dim, 4);
                assert_eq!(maximum, MaxExtent::fixed(16).unwrap());
            })
            .unwrap();
    });

    file.root().create_group("unrelated").unwrap();
    file.commit().unwrap();

    let after_commit = dataset.append_geometry().unwrap();
    assert_eq!(after_commit.chunk_elems, 8);
    assert_eq!(after_commit.current_dim, 4);
    assert_eq!(after_commit.maximum, MaxExtent::fixed(16).unwrap());

    let (finished, lookup_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner
            .with_open_read_section(|_| {
                scope.spawn(|| {
                    let warm = dataset.append_geometry().unwrap();
                    finished.send(warm.current_dim).unwrap();
                });
                assert_eq!(lookup_finished.recv_timeout(DEADLINE).unwrap(), 4);
            })
            .unwrap();
    });
}

#[test]
fn finite_maxshape_buffered_append_and_append_raw_run_during_a_running_read_section() {
    let file = open_finite_session();
    let mut dataset = file.dataset("finite").unwrap();
    let mut appender = dataset.buffered_appender().unwrap();
    let (finished, append_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner
            .with_open_read_section(|_| {
                scope.spawn(|| {
                    appender.append(&[4u32, 5]).unwrap();
                    appender.append_raw(&6u32.to_le_bytes()).unwrap();
                    let overflow_err = appender.append(&[0u32; 10]).unwrap_err();
                    finished.send(overflow_err).unwrap();
                });
                let overflow_err = append_finished.recv_timeout(DEADLINE).unwrap();
                assert!(
                    matches!(
                        overflow_err,
                        Error::AppendInPlaceUnsupported(
                            "append exceeds the dataset's maximum first dimension"
                        )
                    ),
                    "{overflow_err:?}"
                );
            })
            .unwrap();
    });
    assert_eq!(appender.buffered_elements(), 3);
    appender.finish().unwrap();
    assert_eq!(dataset.read::<u32>().unwrap(), [0, 1, 2, 3, 4, 5, 6]);
}

#[test]
fn append_geometry_preserves_refusals_across_cold_and_warm_lookups() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("finite")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_chunks(&[8]);
    let bytes = builder.finish().unwrap();

    let readonly = File::from_bytes(bytes.clone()).unwrap();
    let err = readonly
        .dataset("finite")
        .unwrap()
        .append_geometry()
        .unwrap_err();
    assert!(matches!(err, Error::ReadOnly), "{err:?}");

    let cold_closed = open_edit_from_bytes(bytes.clone());
    let cold_dataset = cold_closed.dataset("finite").unwrap();
    cold_closed.close().unwrap();
    let err = cold_dataset.append_geometry().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    let warm_closed = open_edit_from_bytes(bytes.clone());
    let warm_dataset = warm_closed.dataset("finite").unwrap();
    assert_eq!(warm_dataset.append_geometry().unwrap().current_dim, 4);
    warm_closed.close().unwrap();
    let err = warm_dataset.append_geometry().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    let staged_session = open_edit_from_bytes(bytes.clone());
    let pending = staged_session
        .root()
        .create_dataset("pending", |d| {
            d.with_data(&[1u32]);
        })
        .unwrap();
    let err = pending.append_geometry().unwrap_err();
    assert!(
        matches!(&err, Error::NotCommitted(path) if path == "pending"),
        "{err:?}"
    );

    let conflict_session = open_edit_from_bytes(bytes);
    let mut conflict_dataset = conflict_session.dataset("finite").unwrap();
    assert_eq!(conflict_dataset.append_geometry().unwrap().current_dim, 4);
    conflict_dataset.set_attr("tag", AttrValue::I64(1)).unwrap();
    let err = conflict_dataset.append_geometry().unwrap_err();
    assert!(
        matches!(err, Error::AppendInPlaceUnsupported(msg) if msg.contains("staged edit")),
        "{err:?}"
    );
    let mut overflow_dataset = open_finite_session().dataset("finite").unwrap();
    let err = overflow_dataset.append(&[0u32; 13]).unwrap_err();
    assert!(
        matches!(
            err,
            Error::AppendInPlaceUnsupported("append exceeds the dataset's maximum first dimension")
        ),
        "{err:?}"
    );

    let mut ub_builder = FileBuilder::new();
    ub_builder.with_userblock(UserblockSize::MIN);
    ub_builder
        .create_dataset("finite")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_chunks(&[8]);
    let ub_session = open_edit_from_bytes(ub_builder.finish().unwrap());
    let err = ub_session
        .dataset("finite")
        .unwrap()
        .append_geometry()
        .unwrap_err();
    assert!(
        matches!(err, Error::AppendInPlaceUnsupported(msg) if msg.contains("userblock")),
        "{err:?}"
    );

    let mut page_builder = FileBuilder::new();
    page_builder.with_file_space_settings(FileSpaceSettings::page());
    page_builder
        .create_dataset("finite")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_chunks(&[8]);
    let page_session = open_edit_from_bytes(page_builder.finish().unwrap());
    let err = page_session
        .dataset("finite")
        .unwrap()
        .append_geometry()
        .unwrap_err();
    assert!(
        matches!(err, Error::AppendInPlaceUnsupported(msg) if msg.contains("paged")),
        "{err:?}"
    );

    let mut ref_builder = FileBuilder::new();
    ref_builder
        .create_dataset("target")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()])
        .with_chunks(&[8]);
    ref_builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    let ref_session = open_edit_from_bytes(ref_builder.finish().unwrap());
    let Object::Dataset(ref_dataset) = ref_session
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0)
    else {
        panic!("expected dereferenced dataset");
    };
    assert_eq!(ref_dataset.append_geometry().unwrap().current_dim, 4);

    ref_session.root().create_group("staged").unwrap();
    let stale_after_stage = ref_dataset.append_geometry().unwrap_err();
    assert!(
        matches!(stale_after_stage, Error::StaleHandle),
        "{stale_after_stage:?}"
    );

    let Object::Dataset(staged_ref) = ref_session
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0)
    else {
        panic!("expected dereferenced dataset while staged");
    };
    let staged_err = staged_ref.append_geometry().unwrap_err();
    assert!(
        matches!(staged_err, Error::AppendInPlaceUnsupported(msg) if msg.contains("object reference")),
        "{staged_err:?}"
    );

    ref_session.commit().unwrap();
    let stale_after_commit = staged_ref.append_geometry().unwrap_err();
    assert!(
        matches!(stale_after_commit, Error::StaleHandle),
        "{stale_after_commit:?}"
    );

    let Object::Dataset(post_commit_ref) = ref_session
        .dataset("refs")
        .unwrap()
        .dereference()
        .unwrap()
        .remove(0)
    else {
        panic!("expected dereferenced dataset after commit");
    };
    let committed_err = post_commit_ref.append_geometry().unwrap_err();
    assert!(
        matches!(committed_err, Error::AppendInPlaceUnsupported(msg) if msg.contains("object reference")),
        "{committed_err:?}"
    );
}

fn open_finite_session() -> File {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("finite")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::fixed(16).unwrap()])
        .with_chunks(&[8]);
    open_edit_from_bytes(builder.finish().unwrap())
}

fn open_edit_from_bytes(bytes: Vec<u8>) -> File {
    let engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(bytes),
        MetadataCacheConfig::disabled(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap()
}

fn open_session(pauses: Arc<StoragePauses>) -> File {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunked")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[8]);
    builder
        .create_dataset("contiguous")
        .with_data(&[0u32, 1, 2, 3]);
    let storage = PausingStorage {
        inner: InMemoryBackend::from_vec(builder.finish().unwrap()),
        pauses,
    };
    let engine = WriteEngine::open_storage(
        storage,
        MetadataCacheConfig::disabled(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap()
}

struct PausingStorage {
    inner: InMemoryBackend,
    pauses: Arc<StoragePauses>,
}

impl StorageBackend for PausingStorage {
    type Error = FormatError;

    fn len(&self) -> Result<u64, FormatError> {
        StorageBackend::len(&self.inner)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.pauses.wait_for_second_read();
        StorageBackend::read_exact_at(&self.inner, offset, buf)
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), FormatError> {
        self.inner.write_all_at(offset, bytes)
    }

    fn set_len(&mut self, len: u64) -> Result<(), FormatError> {
        self.inner.set_len(len)
    }

    fn sync_data(&mut self) -> Result<(), FormatError> {
        self.pauses.pause_first_sync();
        self.inner.sync_data()
    }

    fn sync_all(&mut self) -> Result<(), FormatError> {
        self.pauses.pause_first_sync();
        self.inner.sync_all()
    }
}

#[derive(Default)]
struct StoragePauses {
    sync_started: Mutex<Option<Sender<()>>>,
    two_reads_required: AtomicBool,
    reads: Mutex<usize>,
    read_arrived: Condvar,
}

impl StoragePauses {
    fn pause_first_sync(&self) {
        if let Some(sync_started) = self.sync_started.lock().unwrap().take() {
            sync_started.send(()).unwrap();
            // Gives the edit on the other thread time to wait for the session.
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn wait_for_second_read(&self) {
        if !self.two_reads_required.load(Ordering::Relaxed) {
            return;
        }
        let mut reads = self.reads.lock().unwrap();
        *reads += 1;
        self.read_arrived.notify_all();
        let (reads, wait) = self
            .read_arrived
            .wait_timeout_while(reads, DEADLINE, |reads| *reads < 2)
            .unwrap();
        drop(reads);
        assert!(!wait.timed_out(), "no other thread read the storage");
    }
}

const DEADLINE: Duration = Duration::from_secs(20);

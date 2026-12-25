use alloc::sync::Arc;
use core::sync::atomic::AtomicBool;
use core::time::Duration;
use std::sync::Condvar;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread;

use super::*;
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
        file.inner.with_read_section(|_| {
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
        });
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
        file.clone().close().unwrap();
        waiting_edit.join().unwrap().unwrap_err()
    });

    assert!(matches!(err, Error::FileClosed), "{err:?}");
    assert_eq!(dataset.read::<u32>().unwrap(), [0, 1, 2, 3]);
    assert!(!file.has_staged_edits());
}

#[test]
fn an_append_to_an_unlimited_dataset_is_buffered_during_a_running_read_section() {
    let file = open_session(Arc::default());
    let mut dataset = file.dataset("chunked").unwrap();
    let mut appender = dataset.buffered_appender().unwrap();
    let (finished, append_finished) = mpsc::channel();
    thread::scope(|scope| {
        file.inner.with_read_section(|_| {
            scope.spawn(|| {
                appender.append(&[4u32]).unwrap();
                finished.send(()).unwrap();
            });
            append_finished.recv_timeout(DEADLINE).unwrap();
        });
    });
    assert_eq!(appender.buffered_elements(), 1);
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

use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::Duration;

use super::*;
use crate::edit::PersistedFreeSpacePolicy;
use crate::image::{InMemoryBackend, StorageBackend};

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
}

impl StoragePauses {
    fn pause_first_sync(&self) {
        if let Some(sync_started) = self.sync_started.lock().unwrap().take() {
            sync_started.send(()).unwrap();
            // Gives the edit on the other thread time to wait for the session.
            thread::sleep(Duration::from_millis(50));
        }
    }
}

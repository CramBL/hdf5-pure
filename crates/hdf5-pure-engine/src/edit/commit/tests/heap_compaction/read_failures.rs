use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::FormatError;
use rstest::rstest;
use test_util::disk_log::{self, DiskOp, Recording};
use test_util_hdf5::global_heap_fixture::Fixture;

use super::support::{self, HEADER, HeapWrite, RECORD};
use crate::edit::WriteEngine;
use crate::image::CountingImage;
use crate::source::MetadataCacheConfig;
use crate::{Error, File, HeapCompactionState};

#[test]
fn preflight_heap_read_failure_discards_the_batch_and_allows_another() {
    let directory = tempfile::tempdir().unwrap();
    let source = HeapReadSource::prepare(directory.path());
    let (file, armed) = source.open_with_fault(|read, _| {
        !disk_log::has_written_at(0) && read.start().get() == Fixture::ROOT
    });
    let original_free = file.reusable_free_sections().unwrap();

    let (error, failed) = fail_commit_read(&file, &armed);
    assert_read_error(error);
    assert!(failed.events.is_empty());
    assert_eq!(file.disk_bytes().unwrap(), source.original);
    assert_eq!(file.reusable_free_sections().unwrap(), original_free);
    assert!(!file.has_staged_edits());
    support::assert_original_values(&file);

    support::stage(&file);
    file.commit().unwrap();
    source.assert_closed_and_reopened(file, source.parents.len());
}

#[rstest]
#[case::move_source(HeapWrite::Move)]
#[case::free_header_undo(HeapWrite::FreeHeader)]
fn postpublication_heap_read_failure_restores_the_parent(#[case] write: HeapWrite) {
    let directory = tempfile::tempdir().unwrap();
    let source = HeapReadSource::prepare(directory.path());
    let (file, armed) = source.open_with_fault(move |read, parent| {
        disk_log::has_written_at(0)
            && read.start().get() == HeapWrite::FreeHeader.offset(parent)
            && read.length() == write.length() as u64
            && disk_log::has_written_at(HeapWrite::Move.offset(parent))
                == matches!(write, HeapWrite::FreeHeader)
    });
    let first = source.parents[0];

    let (error, failed) = fail_commit_read(&file, &armed);
    let (state, error) = support::compaction_failure(error, 0);
    assert_eq!(state, HeapCompactionState::Restored);
    assert_read_error(error);

    let next = support::heap_write(&source.recording, first, write);
    assert_eq!(failed.events[..next], source.recording.events[..next]);
    if matches!(write, HeapWrite::Move) {
        assert_eq!(failed.events.len(), next);
    } else {
        let record_start = support::parent_range(first).start + HEADER;
        let record = &source.original[record_start..record_start + RECORD];
        let operation = failed.events[next].operation().unwrap();
        assert_eq!(
            failed.operations[operation],
            DiskOp::Write {
                offset: HeapWrite::Move.offset(first),
                bytes: record.to_vec(),
            }
        );
    }
    let after = file.disk_bytes().unwrap();
    assert_eq!(
        after[..Fixture::ROOT as usize],
        source.published[..Fixture::ROOT as usize]
    );
    support::assert_parents(&source.parents, &source.original, &after, 0);
    source.assert_closed_and_reopened(file, 0);
}

struct HeapReadSource {
    path: PathBuf,
    parents: [u64; 3],
    original: Vec<u8>,
    published: Vec<u8>,
    recording: Recording,
}

impl HeapReadSource {
    fn prepare(directory: &Path) -> Self {
        let path = directory.join("failure.h5");
        let control_path = directory.join("control.h5");
        let parents = support::write_source(&path);
        fs::copy(&path, &control_path).unwrap();
        let (original, published, recording) =
            support::successful_commit(&control_path, &parents, HeapWrite::Move);
        Self {
            path,
            parents,
            original,
            published,
            recording,
        }
    }

    fn open_with_fault(
        &self,
        matches: impl Fn(FileRange, u64) -> bool + Send + Sync + 'static,
    ) -> (File, Arc<Mutex<bool>>) {
        let armed = Arc::new(Mutex::new(false));
        let fault = Arc::clone(&armed);
        let first = self.parents[0];
        let file = open_read_fault(&self.path, move |read| {
            let mut fault = fault.lock().unwrap();
            if *fault && matches(read, first) {
                *fault = false;
                return Err(FormatError::Source(READ_FAILURE.into()));
            }
            Ok(())
        });
        assert_eq!(file.disk_bytes().unwrap(), self.original);
        support::assert_original_values(&file);
        (file, armed)
    }

    fn assert_closed_and_reopened(&self, file: File, completed: usize) {
        assert!(!file.has_staged_edits());
        support::assert_published_values(&file);
        support::assert_allocated(&file, &self.parents);
        file.close().unwrap();
        let after = fs::read(&self.path).unwrap();
        support::assert_parents(&self.parents, &self.original, &after, completed);
        let reopened = File::open(&self.path).unwrap();
        support::assert_published_values(&reopened);
        reopened.close().unwrap();
    }
}

fn fail_commit_read(file: &File, armed: &Mutex<bool>) -> (Error, Recording) {
    support::stage(file);
    assert!(file.has_staged_edits());
    *armed.lock().unwrap() = true;
    disk_log::start();
    let error = file.commit().unwrap_err();
    let failed = disk_log::finish();
    assert!(!*armed.lock().unwrap());
    (error, failed)
}

fn assert_read_error(error: Error) {
    let Error::Format(error) = error else {
        panic!("expected a source read failure, got {error:?}");
    };
    assert_eq!(error, FormatError::Source(READ_FAILURE.into()));
}

fn open_read_fault(
    path: &Path,
    fault: impl Fn(FileRange) -> Result<(), FormatError> + Send + Sync + 'static,
) -> File {
    support::open_unbuffered(path, |handle, len| {
        let image = WriteEngine::handle_image(handle, len, MetadataCacheConfig::disabled());
        Ok(Box::new(
            CountingImage::new(image, Arc::default(), Arc::default()).with_read_fault(fault),
        ))
    })
}

const READ_FAILURE: &str = "injected commit source read failure";

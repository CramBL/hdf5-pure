use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use hdf5_pure_core::AttrValue;
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent, IoOutcome, Recording};
use test_util_hdf5::global_heap_fixture::Fixture;

use super::support::{self, HeapWrite, PARTIAL, Prefix};
use crate::{Error, File, HeapCompactionState};

#[rstest]
#[case::move_unwritten(0, HeapWrite::Move, Prefix::Zero)]
#[case::move_partial(0, HeapWrite::Move, Prefix::Partial)]
#[case::move_complete(0, HeapWrite::Move, Prefix::Full)]
#[case::free_header_unwritten(0, HeapWrite::FreeHeader, Prefix::Zero)]
#[case::free_header_partial(0, HeapWrite::FreeHeader, Prefix::Partial)]
#[case::free_header_complete(0, HeapWrite::FreeHeader, Prefix::Full)]
#[case::gathered_move_partial(0, HeapWrite::Gathered, Prefix::Partial)]
#[case::later_parent(1, HeapWrite::Gathered, Prefix::Partial)]
fn restored_heap_compaction_failure_allows_another_edit(
    #[case] parent: usize,
    #[case] write: HeapWrite,
    #[case] prefix: Prefix,
) {
    let directory = tempfile::tempdir().unwrap();
    let commit = FaultCommit::prepare(directory.path(), parent, write);
    let written = prefix.bytes(write.length());
    commit.fail_write(written);
    let error = commit.file.commit().unwrap_err();
    disk_log::clear_failures();
    let failed = disk_log::finish();
    let (state, source) = support::compaction_failure(error, parent);
    assert_eq!(state, HeapCompactionState::Restored);
    support::assert_io(source, "injected disk write failure");

    commit.assert_published(&failed, written);
    support::assert_allocated(&commit.file, &commit.parents);
    commit
        .file
        .root()
        .set_attr("after", AttrValue::I64(31))
        .unwrap();
    commit.file.commit().unwrap();
    support::assert_parents(
        &commit.parents,
        &commit.original,
        &commit.file.disk_bytes().unwrap(),
        parent,
    );
    commit.file.close().unwrap();

    let file = File::open(&commit.path).unwrap();
    support::assert_published_values(&file);
    let attrs = file.root().attrs().unwrap();
    assert_eq!(attrs.get("after"), Some(&AttrValue::I64(31)));
    file.close().unwrap();
}

#[test]
fn unconfirmed_heap_compaction_restoration_quarantines_the_editor() {
    let directory = tempfile::tempdir().unwrap();
    let commit = FaultCommit::prepare(directory.path(), 0, HeapWrite::Gathered);
    commit.fail_write(PARTIAL);
    disk_log::fail_sync_after(
        commit.recording.events[..commit.event]
            .iter()
            .filter(|event| matches!(event, IoEvent::Synchronize { .. }))
            .count(),
        FailurePoint::Before,
    );
    let error = commit.file.commit().unwrap_err();
    disk_log::clear_failures();
    let failed = disk_log::finish();
    let (state, source) = support::compaction_failure(error, 0);
    assert_eq!(state, HeapCompactionState::Uncertain);
    let Error::CommitPartiallyApplied { refusal, restore } = source else {
        panic!("expected a restoration failure, got {source:?}");
    };
    support::assert_io(*restore, "injected disk synchronization failure");
    support::assert_io(*refusal, "injected disk write failure");
    assert!(
        matches!(
            failed.events.last(),
            Some(IoEvent::Synchronize {
                outcome: IoOutcome::Failed(ErrorKind::Other),
                ..
            })
        ),
        "{:?}",
        failed.events.last()
    );

    let after = commit.assert_published(&failed, PARTIAL);
    commit
        .file
        .root()
        .set_attr("after", AttrValue::I64(31))
        .unwrap();
    disk_log::start();
    for error in [
        commit.file.commit().unwrap_err(),
        commit.file.sync().unwrap_err(),
    ] {
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{error:?}"
        );
    }
    assert!(disk_log::finish().events.is_empty());
    assert_eq!(commit.file.disk_bytes().unwrap(), after);
    drop(commit.file);
    File::clear_status_flags(&commit.path).unwrap();

    let file = File::open(&commit.path).unwrap();
    support::assert_published_values(&file);
    assert_eq!(file.root().attrs().unwrap().get("after"), None);
    file.close().unwrap();
}

struct FaultCommit {
    path: PathBuf,
    file: File,
    parents: [u64; 3],
    original: Vec<u8>,
    published: Vec<u8>,
    recording: Recording,
    event: usize,
    parent: usize,
}

impl FaultCommit {
    fn prepare(directory: &Path, parent: usize, write: HeapWrite) -> Self {
        let path = directory.join("failure.h5");
        let control_path = directory.join("control.h5");
        let parents = support::write_source(&path);
        fs::copy(&path, &control_path).unwrap();

        let (original, published, recording) =
            support::successful_commit(&control_path, &parents, write);
        let event = support::heap_write(&recording, parents[parent], write);

        let file = support::open_editor(&path, write);
        let before = file.disk_bytes().unwrap();
        assert_eq!(before, original);
        support::assert_original_values(&file);
        support::stage(&file);
        Self {
            path,
            file,
            parents,
            original,
            published,
            recording,
            event,
            parent,
        }
    }

    fn fail_write(&self, written: usize) {
        disk_log::start();
        let prefix = &self.recording.events[..self.event];
        disk_log::fail_write_after(
            prefix
                .iter()
                .filter(|event| matches!(event, IoEvent::Write { .. }))
                .count(),
            written,
        );
    }

    fn assert_published(&self, failed: &Recording, written: usize) -> Vec<u8> {
        support::assert_failed_write(
            &self.recording,
            failed,
            self.event,
            written,
            &self.original,
            support::parent_range(self.parents[self.parent]),
        );

        let after = self.file.disk_bytes().unwrap();
        assert_eq!(
            after[..Fixture::ROOT as usize],
            self.published[..Fixture::ROOT as usize]
        );
        support::assert_parents(&self.parents, &self.original, &after, self.parent);
        support::assert_published_values(&self.file);
        let stored = File::from_bytes(after.clone()).unwrap();
        support::assert_published_values(&stored);
        stored.close().unwrap();
        assert!(!self.file.has_staged_edits());
        after
    }
}

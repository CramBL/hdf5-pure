use std::fs;
use std::io::ErrorKind;

use rstest::rstest;
use test_util::disk_log;
use test_util::disk_log::FailurePoint;
use test_util::disk_log::IoEvent;
use test_util::disk_log::IoOutcome;
use test_util::publication_order::Policy;

use crate::File;
use crate::SyncPolicy;
use crate::edit::AppendBuilder;
use crate::edit::AppendTarget;
use crate::error::Error;
use crate::object_path::ObjectPathBuf;

use super::support::{self, Buffering, Fixture, Observation, WriteFailure};

#[rstest]
#[case::allocated_content_before(false, Failure::Content(FailurePoint::Before), SyncPolicy::Always)]
#[case::allocated_content_after(false, Failure::Content(FailurePoint::After), SyncPolicy::Always)]
#[case::initial_content_before(true, Failure::Content(FailurePoint::Before), SyncPolicy::Always)]
#[case::initial_content_after(true, Failure::Content(FailurePoint::After), SyncPolicy::Always)]
#[case::allocated_publication_before(
    false,
    Failure::Publication(FailurePoint::Before),
    SyncPolicy::Always
)]
#[case::allocated_publication_after(
    false,
    Failure::Publication(FailurePoint::After),
    SyncPolicy::Always
)]
#[case::initial_publication_before(
    true,
    Failure::Publication(FailurePoint::Before),
    SyncPolicy::Always
)]
#[case::initial_publication_after(
    true,
    Failure::Publication(FailurePoint::After),
    SyncPolicy::Always
)]
#[case::allocated_write_before(false, Failure::Write(WriteFailure::Before), SyncPolicy::Always)]
#[case::allocated_write_partial(false, Failure::Write(WriteFailure::Partial), SyncPolicy::Always)]
#[case::allocated_write_after(false, Failure::Write(WriteFailure::After), SyncPolicy::Always)]
#[case::initial_write_before(true, Failure::Write(WriteFailure::Before), SyncPolicy::Always)]
#[case::initial_write_partial(true, Failure::Write(WriteFailure::Partial), SyncPolicy::Always)]
#[case::initial_write_after(true, Failure::Write(WriteFailure::After), SyncPolicy::Always)]
#[case::ordered_write_before(false, Failure::Write(WriteFailure::Before), SyncPolicy::OnClose)]
#[case::ordered_write_partial(true, Failure::Write(WriteFailure::Partial), SyncPolicy::OnClose)]
#[case::ordered_write_after(true, Failure::Write(WriteFailure::After), SyncPolicy::OnClose)]
fn actual_io_failure_prevents_dependent_reference_publication(
    #[case] deferred: bool,
    #[case] failure: Failure,
    #[case] policy: SyncPolicy,
) {
    let directory = tempfile::tempdir().unwrap();
    let control = directory.path().join("successful.h5");
    let observed = support::record(
        &control,
        Fixture::Persistent {
            paged: false,
            deferred,
            filtered: false,
        },
        policy,
        Buffering::Session,
        1,
    );
    let gate = observed.gates().into_iter().next().unwrap();
    gate.parse(&observed.trace)
        .unwrap()
        .require(support::oracle_policy(policy))
        .unwrap();
    let target = match failure {
        Failure::Content(_) => (0..gate.publication)
            .rev()
            .find(|&index| matches!(observed.trace.events[index], IoEvent::Synchronize { .. }))
            .unwrap(),
        Failure::Publication(_) => (gate.publication + 1..gate.reference)
            .find(|&index| matches!(observed.trace.events[index], IoEvent::Synchronize { .. }))
            .unwrap(),
        Failure::Write(_) => gate.publication,
    };
    let path = directory.path().join("failed.h5");
    fs::write(&path, &observed.base).unwrap();
    let mut engine = support::open(&path, policy, Buffering::Session);
    disk_log::start();
    match failure {
        Failure::Content(point) | Failure::Publication(point) => {
            let completed = observed.trace.events[..target]
                .iter()
                .filter(|event| matches!(event, IoEvent::Synchronize { .. }))
                .count();
            disk_log::fail_sync_after(completed, point);
        }
        Failure::Write(prefix) => {
            let completed = observed.trace.events[..target]
                .iter()
                .filter(|event| matches!(event, IoEvent::Write { .. }))
                .count();
            disk_log::fail_write_after(
                completed,
                match prefix {
                    WriteFailure::After => usize::MAX,
                    WriteFailure::Before => 0,
                    WriteFailure::Partial => {
                        let IoEvent::Write { requested, .. } = observed.trace.events[target] else {
                            panic!("the publication target is a write")
                        };
                        assert!(requested > 1);
                        requested / 2
                    }
                },
            );
        }
    }
    let values: Vec<_> = if deferred {
        (0..4).collect()
    } else {
        (4..8).collect()
    };
    let mut append = AppendBuilder::new();
    append.append::<i32>(&values);
    let error = engine
        .append_inplace_gathered(
            AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()),
            &append,
        )
        .unwrap_err();
    let Error::Io(error) = error else {
        panic!(
            "{deferred:?}/{policy:?}/{failure:?}, event {target}: expected storage failure, got {error:?}"
        )
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(
        error.to_string(),
        if matches!(failure, Failure::Write(_)) {
            "injected disk write failure"
        } else {
            "injected disk synchronization failure"
        }
    );
    let trace = disk_log::finish();
    disk_log::clear_failures();
    assert_eq!(
        trace.events.get(target).map(IoEvent::outcome),
        Some(IoOutcome::Failed(ErrorKind::Other)),
        "{deferred:?}/{policy:?}/{failure:?}, publication {gate:?}: {:?}",
        trace.events
    );
    assert!(
        !trace.events[target + 1..]
            .iter()
            .any(|event| matches!(event, IoEvent::Write { .. })),
        "{deferred:?}/{policy:?}/{failure:?}, event {target}: issued writes after failure: {:?}",
        trace.events
    );
    let interrupted = engine.disk_bytes().unwrap();
    let mut replay = observed.base.clone();
    for operation in trace.operations {
        operation.apply(&mut replay);
    }
    assert_eq!(
        replay, interrupted,
        "{failure:?}: failure trace does not reconstruct storage"
    );
    if !matches!(failure, Failure::Write(WriteFailure::Partial)) {
        let file = File::from_bytes(interrupted.clone()).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            if deferred {
                Vec::new()
            } else {
                vec![0, 1, 2, 3]
            },
            "{failure:?}: a completed I/O boundary changes the committed values"
        );
    }
    disk_log::start();
    if matches!(failure, Failure::Content(_)) {
        engine
            .append_inplace_gathered(
                AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()),
                &append,
            )
            .unwrap();
        let retry = disk_log::finish();
        let final_bytes = engine.disk_bytes().unwrap();
        let retry = Observation::new(
            interrupted,
            final_bytes,
            retry,
            if deferred {
                (0..4).collect()
            } else {
                (0..8).collect()
            },
        );
        for gate in retry.gates() {
            gate.parse(&retry.trace)
                .unwrap()
                .require(Policy::Always)
                .unwrap();
        }
        drop(engine);
        retry.assert_complete(&path);
    } else {
        let error = engine
            .append_inplace_gathered(
                AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()),
                &append,
            )
            .unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{failure:?}: {error:?}"
        );
        let error = engine.commit().unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{failure:?}: {error:?}"
        );
        let error = engine.finalize_persist().unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{failure:?}: {error:?}"
        );
        let error = engine.force_sync().unwrap_err();
        assert!(
            matches!(error, Error::AllocationPublicationUncertain),
            "{failure:?}: {error:?}"
        );
        drop(engine);
        assert!(
            disk_log::finish().events.is_empty(),
            "{failure:?}: an uncertain session issues more I/O"
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            interrupted,
            "{failure:?}: Drop changes uncertain storage"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Failure {
    Content(FailurePoint),
    Publication(FailurePoint),
    Write(WriteFailure),
}

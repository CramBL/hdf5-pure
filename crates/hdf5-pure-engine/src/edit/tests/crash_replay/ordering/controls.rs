use std::io::ErrorKind;

use rstest::rstest;
use test_util::disk_log::IoEvent;
use test_util::disk_log::IoOutcome;
use test_util::disk_log::Synchronization;
use test_util::publication_order::EofChange;
use test_util::publication_order::OrderError;

use crate::SyncPolicy;

use super::support::{self, Buffering, Fixture};

#[rstest]
#[case::missing_content(Control::Content, false, SyncPolicy::Always)]
#[case::missing_publication(Control::Publication, false, SyncPolicy::Always)]
#[case::weakened_metadata(Control::Metadata, false, SyncPolicy::Always)]
#[case::failed_sync(Control::Failure, false, SyncPolicy::Always)]
#[case::early_reference(Control::Reference, false, SyncPolicy::Always)]
#[case::coalesced_reference(Control::Coalesced, false, SyncPolicy::Always)]
#[case::initial_content(Control::Content, true, SyncPolicy::Always)]
#[case::initial_publication(Control::Publication, true, SyncPolicy::Always)]
#[case::initial_failed_sync(Control::Failure, true, SyncPolicy::Always)]
#[case::initial_early_reference(Control::Reference, true, SyncPolicy::Always)]
#[case::initial_coalesced_reference(Control::Coalesced, true, SyncPolicy::Always)]
#[case::ordered_early_reference(Control::Reference, false, SyncPolicy::OnClose)]
#[case::ordered_initial_reference(Control::Reference, true, SyncPolicy::OnClose)]
#[case::late_content(Control::ContentAfter, false, SyncPolicy::Always)]
#[case::late_initial_content(Control::ContentAfter, true, SyncPolicy::Always)]
#[case::ordered_late_content(Control::ContentAfter, false, SyncPolicy::OnClose)]
#[case::ordered_initial_content(Control::ContentAfter, true, SyncPolicy::OnClose)]
fn synchronization_controls_reject_readable_completed_files(
    #[case] control: Control,
    #[case] deferred: bool,
    #[case] policy: SyncPolicy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("control.h5");
    let mut observed = support::record(
        &path,
        if deferred {
            Fixture::Persistent {
                paged: false,
                deferred: true,
                filtered: false,
            }
        } else {
            Fixture::AppendOnly
        },
        policy,
        Buffering::Operation,
        2,
    );
    let ordinal = observed
        .gates()
        .iter()
        .position(|gate| deferred || gate.eof == EofChange::Extend)
        .unwrap();
    let gate = observed.gates().remove(ordinal);
    let before = observed.trace.operations.clone();
    match control {
        Control::Coalesced => observed.coalesce_reference(&gate),
        Control::ContentAfter => {
            let prepared = observed.facts[ordinal].allocation_content[0];
            let position = observed
                .trace
                .events
                .iter()
                .position(|event| event.operation() == Some(prepared))
                .unwrap();
            assert!(position < gate.publication);
            let event = observed.trace.events.remove(position);
            observed.trace.events.insert(gate.publication, event);
        }
        Control::Reference => observed.trace.events.swap(gate.publication, gate.reference),
        Control::Content | Control::Failure | Control::Metadata | Control::Publication => {
            let range = if control == Control::Content {
                gate.content.last().copied().unwrap() + 1..gate.publication
            } else {
                gate.publication + 1..gate.reference
            };
            let mut affected = 0;
            for index in range.rev() {
                if let IoEvent::Synchronize { kind, outcome } = &mut observed.trace.events[index] {
                    affected += 1;
                    match control {
                        Control::Content | Control::Publication => {
                            observed.trace.events.remove(index);
                        }
                        Control::Failure => *outcome = IoOutcome::Failed(ErrorKind::Other),
                        Control::Metadata => *kind = Synchronization::Data,
                        Control::Coalesced | Control::ContentAfter | Control::Reference => {
                            panic!("this control does not change a synchronization event")
                        }
                    }
                }
            }
            assert!(
                affected > 0,
                "{deferred:?}/{policy:?}/{control:?}: the control changes no synchronization"
            );
        }
    }
    let gate = observed.gates().remove(ordinal);
    let result = gate
        .parse(&observed.trace)
        .and_then(|publication| publication.require(support::oracle_policy(policy)));
    match (control, result.unwrap_err()) {
        (
            Control::Content,
            OrderError::ContentBarrier {
                content,
                publication,
            },
        ) => {
            assert_eq!(content, *gate.content.last().unwrap());
            assert_eq!(publication, gate.publication);
        }
        (
            Control::Metadata | Control::Publication,
            OrderError::PublicationBarrier {
                publication,
                reference,
                required,
            },
        ) => {
            assert_eq!(
                (publication, reference, required),
                (
                    gate.publication,
                    gate.reference,
                    match gate.eof {
                        EofChange::Extend => Synchronization::All,
                        EofChange::Unchanged => Synchronization::Data,
                    }
                )
            );
        }
        (Control::Failure, OrderError::FailedIo { event, outcome }) => {
            assert!(event > gate.publication && event < gate.reference);
            assert_eq!(outcome, IoOutcome::Failed(ErrorKind::Other));
        }
        (
            Control::Coalesced | Control::Reference,
            OrderError::ReferenceOrder {
                content,
                publication,
                reference,
            },
        ) => {
            assert_eq!(
                (content, publication, reference),
                (
                    *gate.content.last().unwrap(),
                    gate.publication,
                    gate.reference
                )
            );
            assert!(reference <= publication);
        }
        (
            Control::ContentAfter,
            OrderError::ReferenceOrder {
                content,
                publication,
                reference,
            },
        ) => {
            assert_eq!(
                (content, publication, reference),
                (
                    *gate.content.last().unwrap(),
                    gate.publication,
                    gate.reference
                )
            );
            assert!(content >= publication);
        }
        (_, error) => panic!(
            "{deferred:?}/{policy:?}/{control:?}, publication {gate:?}: unexpected {error:?}"
        ),
    }
    if control != Control::Coalesced {
        assert_eq!(observed.trace.operations, before);
    }
    observed.assert_complete(&path);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Control {
    Coalesced,
    Content,
    ContentAfter,
    Failure,
    Metadata,
    Publication,
    Reference,
}

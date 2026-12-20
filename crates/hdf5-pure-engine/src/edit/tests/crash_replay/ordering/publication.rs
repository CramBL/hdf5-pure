use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
use rstest::rstest;
use test_util::disk_log::DiskOp;
use test_util::disk_log::IoEvent;
use test_util::publication_order::EofChange;
use test_util::publication_order::Policy;

use super::support::{self, Buffering, Fixture};
use crate::SyncPolicy;

#[rstest]
#[case::flat_durable(false, false, false, SyncPolicy::Always, Buffering::Operation, 2)]
#[case::page_durable(true, false, false, SyncPolicy::Always, Buffering::Unbuffered, 24)]
#[case::flat_ordered(false, false, false, SyncPolicy::OnClose, Buffering::Operation, 24)]
#[case::page_ordered(true, false, false, SyncPolicy::OnClose, Buffering::Unbuffered, 2)]
#[case::flat_explicit(false, false, true, SyncPolicy::Always, Buffering::Session, 2)]
#[case::page_explicit(true, false, true, SyncPolicy::OnClose, Buffering::Session, 24)]
#[case::flat_initialization(false, true, false, SyncPolicy::Always, Buffering::Operation, 2)]
#[case::page_initialization(true, true, true, SyncPolicy::Always, Buffering::Unbuffered, 2)]
#[case::flat_initialization_explicit(false, true, true, SyncPolicy::OnClose, Buffering::Session, 2)]
#[case::page_initialization_explicit(true, true, false, SyncPolicy::Always, Buffering::Session, 2)]
fn allocation_publication_orders_actual_storage_io(
    #[case] paged: bool,
    #[case] deferred: bool,
    #[case] filtered: bool,
    #[case] policy: SyncPolicy,
    #[case] buffering: Buffering,
    #[case] rounds: i32,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ordered.h5");
    let observed = support::record(
        &path,
        Fixture::Persistent {
            paged,
            deferred,
            filtered,
        },
        policy,
        buffering,
        rounds,
    );
    let gates = observed.gates();
    assert!(!gates.is_empty(), "no ownership publications: {observed:?}");
    for gate in &gates {
        gate.parse(&observed.trace)
            .unwrap()
            .require(support::oracle_policy(policy))
            .unwrap_or_else(|error| {
                panic!(
                    "{paged:?}/{deferred:?}/{filtered:?}/{policy:?}/{buffering:?}, publication {gate:?}: {error:?}; events {:?}",
                    observed.trace.events
                )
            });
    }
    let mut managers = 0;
    let mut extensions = 0;
    for operation in &observed.trace.operations {
        if let DiskOp::Write { bytes, .. } = operation {
            for offset in
                test_util::bytes::signature_offsets(bytes, test_util::free_space::SIGNATURE)
            {
                FreeSpaceManagerHeader::parse(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    &bytes[offset..],
                )
                .unwrap();
                managers += 1;
            }
            extensions +=
                test_util::bytes::signature_offsets(bytes, test_util::object_header::v2::SIGNATURE)
                    .len();
        }
    }
    if policy == SyncPolicy::Always || paged {
        assert!(managers > 0, "no replacement manager writes: {observed:?}");
    } else {
        assert!(
            extensions > 0,
            "no replacement extension writes under OnClose flat persistence: {observed:?}"
        );
    }
    if policy == SyncPolicy::OnClose {
        assert!(
            !observed
                .trace
                .events
                .iter()
                .any(|event| matches!(event, IoEvent::Synchronize { .. })),
            "OnClose requests a durability barrier: {observed:?}"
        );
    }
}

#[rstest]
#[case::operation(Buffering::Operation)]
#[case::session(Buffering::Session)]
#[case::unbuffered(Buffering::Unbuffered)]
fn growing_eoa_requires_full_metadata_synchronization(#[case] buffering: Buffering) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("growing.h5");
    let observed = support::record(&path, Fixture::AppendOnly, SyncPolicy::Always, buffering, 2);
    let gates = observed.gates();
    assert!(
        gates.iter().any(|gate| gate.eof == EofChange::Extend),
        "no EOF change: {observed:?}"
    );
    for gate in gates {
        gate.parse(&observed.trace)
            .unwrap()
            .require(Policy::Always)
            .unwrap_or_else(|error| {
                panic!("{buffering:?}, publication {gate:?}: {error:?}; {observed:?}")
            });
    }
}

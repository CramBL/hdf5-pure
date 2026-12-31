use rstest::rstest;

use super::super::{ChildLink, ChildLinkCounts, ChildLinkOrder, CreationOrder, FormatError};

#[rstest]
#[case::datasets_only(&[AttachmentKind::Dataset, AttachmentKind::Dataset])]
#[case::committed_only(&[AttachmentKind::Committed, AttachmentKind::Committed])]
#[case::groups_only(&[AttachmentKind::Group, AttachmentKind::Group])]
#[case::symbolic_only(&[AttachmentKind::Symbolic, AttachmentKind::Symbolic])]
#[case::datasets_committed_groups_then_symbolic(&[
    AttachmentKind::Dataset,
    AttachmentKind::Dataset,
    AttachmentKind::Committed,
    AttachmentKind::Group,
    AttachmentKind::Group,
    AttachmentKind::Symbolic,
    AttachmentKind::Symbolic,
])]
fn canonical_link_attachments_leave_explicit_order_absent(#[case] sequence: &[AttachmentKind]) {
    let order = record_sequence(sequence);
    assert_eq!(order.explicit(), None);
}

#[rstest]
#[case::committed_then_dataset(
    &[AttachmentKind::Committed, AttachmentKind::Dataset],
    &[ChildLink::Committed(0), ChildLink::Dataset(0)],
)]
#[case::group_then_dataset(
    &[AttachmentKind::Group, AttachmentKind::Dataset],
    &[ChildLink::Group(0), ChildLink::Dataset(0)],
)]
#[case::symbolic_then_group(
    &[AttachmentKind::Symbolic, AttachmentKind::Group],
    &[ChildLink::Symbolic(0), ChildLink::Group(0)],
)]
#[case::symbolic_then_committed(
    &[AttachmentKind::Symbolic, AttachmentKind::Committed],
    &[ChildLink::Symbolic(0), ChildLink::Committed(0)],
)]
#[case::symbolic_then_dataset(
    &[AttachmentKind::Symbolic, AttachmentKind::Dataset],
    &[ChildLink::Symbolic(0), ChildLink::Dataset(0)],
)]
#[case::canonical_prefix_then_dataset(
    &[
        AttachmentKind::Dataset,
        AttachmentKind::Committed,
        AttachmentKind::Group,
        AttachmentKind::Symbolic,
        AttachmentKind::Dataset,
    ],
    &[
        ChildLink::Dataset(0),
        ChildLink::Committed(0),
        ChildLink::Group(0),
        ChildLink::Symbolic(0),
        ChildLink::Dataset(1),
    ],
)]
#[case::dataset_and_group_then_committed_and_group(
    &[
        AttachmentKind::Dataset,
        AttachmentKind::Group,
        AttachmentKind::Committed,
        AttachmentKind::Symbolic,
        AttachmentKind::Group,
    ],
    &[
        ChildLink::Dataset(0),
        ChildLink::Group(0),
        ChildLink::Committed(0),
        ChildLink::Symbolic(0),
        ChildLink::Group(1),
    ],
)]
fn earlier_kind_after_later_kind_materializes_explicit_order(
    #[case] sequence: &[AttachmentKind],
    #[case] expected: &[ChildLink],
) {
    let order = record_sequence(sequence);
    assert_eq!(order.explicit(), Some(expected));
}

#[test]
fn resolve_drops_explicit_order_for_untracked_policy() {
    let order = record_sequence(&[AttachmentKind::Group, AttachmentKind::Dataset]);
    let resolved = order
        .resolve(CreationOrder::Untracked, &[10], &[], &[20], 0)
        .unwrap();
    assert_eq!(resolved.explicit(), None);
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn resolve_keeps_canonical_order_for_tracked_and_indexed_policies(#[case] policy: CreationOrder) {
    let order = record_sequence(&[
        AttachmentKind::Dataset,
        AttachmentKind::Committed,
        AttachmentKind::Group,
        AttachmentKind::Symbolic,
    ]);
    let resolved = order.resolve(policy, &[10], &[30], &[20], 1).unwrap();
    assert_eq!(resolved.explicit(), None);
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn resolve_maps_explicit_local_indices_to_global_indices(#[case] policy: CreationOrder) {
    let order = record_sequence(&[
        AttachmentKind::Symbolic,
        AttachmentKind::Group,
        AttachmentKind::Dataset,
        AttachmentKind::Committed,
        AttachmentKind::Symbolic,
        AttachmentKind::Group,
    ]);
    let resolved = order.resolve(policy, &[10], &[30], &[20, 21], 2).unwrap();
    assert_eq!(
        resolved.explicit(),
        Some(
            [
                ChildLink::Symbolic(0),
                ChildLink::Group(20),
                ChildLink::Dataset(10),
                ChildLink::Committed(30),
                ChildLink::Symbolic(1),
                ChildLink::Group(21),
            ]
            .as_slice()
        )
    );
}

#[test]
fn resolve_rejects_explicit_order_with_mismatched_child_count() {
    let order = record_sequence(&[AttachmentKind::Group, AttachmentKind::Dataset]);
    let error = order
        .resolve(CreationOrder::Tracked, &[10, 11], &[], &[20], 0)
        .unwrap_err();
    assert_eq!(
        error,
        FormatError::Internal("group link call order differs from its staged children".into())
    );
}

#[test]
fn resolve_rejects_explicit_order_referencing_absent_child_index() {
    let order = record_sequence(&[AttachmentKind::Group, AttachmentKind::Dataset]);
    let error = order
        .resolve(CreationOrder::Tracked, &[], &[30], &[20], 0)
        .unwrap_err();
    assert_eq!(
        error,
        FormatError::Internal("group link call order refers to an absent child".into())
    );

    let symbolic_order = record_sequence(&[AttachmentKind::Symbolic, AttachmentKind::Dataset]);
    let symbolic_error = symbolic_order
        .resolve(CreationOrder::Tracked, &[10, 11], &[], &[], 0)
        .unwrap_err();
    assert_eq!(
        symbolic_error,
        FormatError::Internal("group link call order refers to an absent child".into())
    );
}

fn record_sequence(sequence: &[AttachmentKind]) -> ChildLinkOrder {
    let mut order = ChildLinkOrder::default();
    let mut counts = ChildLinkCounts {
        datasets: 0,
        committed: 0,
        groups: 0,
        symbolic: 0,
    };
    for &kind in sequence {
        match kind {
            AttachmentKind::Dataset => {
                order.record_dataset(counts);
                counts.datasets += 1;
            }
            AttachmentKind::Committed => {
                order.record_committed(counts);
                counts.committed += 1;
            }
            AttachmentKind::Group => {
                order.record_group(counts);
                counts.groups += 1;
            }
            AttachmentKind::Symbolic => {
                order.record_symbolic(counts.symbolic);
                counts.symbolic += 1;
            }
        }
    }
    order
}

#[derive(Clone, Copy)]
enum AttachmentKind {
    Committed,
    Dataset,
    Group,
    Symbolic,
}

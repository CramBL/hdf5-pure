use alloc::vec;

use hdf5_pure_core::__private::NonZeroByteLength;
use rstest::rstest;

use super::super::*;
use super::PAGE;

#[rstest]
#[case::empty(&[], &[], &[], false)]
#[case::partial(&[(PAGE + 10, 1)], &[(PAGE + 10, 1)], &[], false)]
#[case::adjacent(&[(PAGE + 10, 1), (PAGE + 11, 2)], &[(PAGE + 10, 3)], &[], false)]
#[case::adjacent_completing_page(&[(PAGE, PAGE / 2), (PAGE + PAGE / 2, PAGE / 2)], &[], &[(PAGE, PAGE)], true)]
#[case::whole_interior(&[(2 * PAGE - 3, PAGE + 6)], &[(2 * PAGE - 3, 3), (3 * PAGE, 3)], &[(2 * PAGE, PAGE)], true)]
fn allocation_padding_retains_small_tails_and_promotes_complete_interiors(
    #[case] padding: &[(u64, u64)],
    #[case] metadata: &[(u64, u64)],
    #[case] raw: &[(u64, u64)],
    #[case] expected_promoted: bool,
) {
    let (tail, promoted) = PagedTail {
        allocation: super::extent(PAGE, 3 * PAGE),
        post: super::paged_free_space(&[vec![], vec![], vec![]]),
        final_eoa: RelativeAddress::new(4 * PAGE),
        appended: true,
        request: ReservationRequest::new(
            NonZeroByteLength::new(3 * PAGE).unwrap(),
            AllocationClass::Metadata,
        ),
    }
    .with_metadata_padding(
        &padding
            .iter()
            .map(|&(start, len)| super::extent(start, len))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(promoted, expected_promoted);
    assert_eq!(
        tail.post.meta.extents(),
        metadata
            .iter()
            .map(|&(start, len)| super::extent(start, len))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tail.post.raw.extents(),
        raw.iter()
            .map(|&(start, len)| super::extent(start, len))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tail.post.admitted_snapshot().reusable_bytes().unwrap(),
        ByteLength::new(padding.iter().map(|&(_, len)| len).sum::<u64>())
    );
}

#[rstest]
#[case::before(PAGE - 1, "PAGE allocation padding is outside its reservation")]
#[case::after(4 * PAGE, "PAGE allocation padding is outside its reservation")]
#[case::already_free(PAGE + 1, "PAGE allocation padding overlaps free space")]
fn allocation_padding_rejects_unowned_or_already_free_bytes(
    #[case] start: u64,
    #[case] message: &str,
) {
    let tail = PagedTail {
        allocation: super::extent(PAGE, 3 * PAGE),
        post: super::paged_free_space(&[vec![(PAGE + 1, 1)], vec![], vec![]]),
        final_eoa: RelativeAddress::new(4 * PAGE),
        appended: true,
        request: ReservationRequest::new(
            NonZeroByteLength::new(3 * PAGE).unwrap(),
            AllocationClass::Metadata,
        ),
    };
    let error = tail
        .with_metadata_padding(&[super::extent(start, 1)])
        .err()
        .unwrap();
    assert_eq!(error, FormatError::Internal(message.into()));
}

#[rstest]
#[case::overlap(&[(PAGE + 10, 2), (PAGE + 11, 1)], "overlapping free extents [4106, 4108) and [4107, 4108)")]
#[case::unordered(&[(PAGE + 11, 1), (PAGE + 10, 1)], "out-of-order free extents [4107, 4108) and [4106, 4107)")]
fn allocation_padding_rejects_invalid_batches(
    #[case] padding: &[(u64, u64)],
    #[case] message: &str,
) {
    let tail = PagedTail {
        allocation: super::extent(PAGE, 3 * PAGE),
        post: super::paged_free_space(&[vec![], vec![], vec![]]),
        final_eoa: RelativeAddress::new(4 * PAGE),
        appended: true,
        request: ReservationRequest::new(
            NonZeroByteLength::new(3 * PAGE).unwrap(),
            AllocationClass::Metadata,
        ),
    };
    let error = tail
        .with_metadata_padding(
            &padding
                .iter()
                .map(|&(start, len)| super::extent(start, len))
                .collect::<Vec<_>>(),
        )
        .err()
        .unwrap();
    assert_eq!(
        error,
        FormatError::Internal(format!("invalid PAGE allocation padding: {message}"))
    );
}

#[rstest]
#[case::metadata_only(false)]
#[case::promotes_one_page(true)]
fn large_allocation_padding_batch_signals_raw_promotion(#[case] include_whole_page: bool) {
    let count = u64::try_from(SMALL_DELTA_LIMIT + 4).unwrap();
    let mut padding: Vec<_> = (0..count)
        .map(|index| super::extent((index + 1) * PAGE + 16, 64))
        .collect();
    if include_whole_page {
        padding.push(super::extent((count + 2) * PAGE, PAGE));
    }
    let span = (count + 4) * PAGE;
    let (tail, promoted) = PagedTail {
        allocation: super::extent(PAGE, span),
        post: super::paged_free_space(&[vec![], vec![], vec![]]),
        final_eoa: RelativeAddress::new(PAGE + span),
        appended: true,
        request: ReservationRequest::new(
            NonZeroByteLength::new(span).unwrap(),
            AllocationClass::Metadata,
        ),
    }
    .with_metadata_padding(&padding)
    .unwrap();
    assert_eq!(promoted, include_whole_page);
    if include_whole_page {
        assert_eq!(
            tail.post.raw.extents(),
            [super::extent((count + 2) * PAGE, PAGE)]
        );
        assert_eq!(
            tail.post.meta.extents().len(),
            usize::try_from(count).unwrap()
        );
    } else {
        assert!(tail.post.raw.is_empty());
        assert_eq!(tail.post.meta.extents(), padding);
    }
}

#[test]
fn allocation_padding_completing_existing_mixed_page_signals_raw_promotion() {
    let (tail, promoted) = PagedTail {
        allocation: super::extent(PAGE + 1_024, 1_024),
        post: super::paged_free_space(&[
            vec![(PAGE, 1_024)],
            vec![(PAGE + 2_048, 1_024)],
            vec![(PAGE + 3_072, 1_024)],
        ]),
        final_eoa: RelativeAddress::new(4 * PAGE),
        appended: false,
        request: ReservationRequest::new(
            NonZeroByteLength::new(1_024).unwrap(),
            AllocationClass::Metadata,
        ),
    }
    .with_metadata_padding(&[super::extent(PAGE + 1_024, 1_024)])
    .unwrap();
    assert!(promoted);
    assert_eq!(
        super::paged_sections(&tail.post),
        [vec![], vec![(PAGE, PAGE)], vec![]]
    );
}

#[test]
fn reusable_tail_retention_check_returns_false_for_cross_class_trailing_run() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(7 * PAGE, PAGE), Some(PageType::Meta));
    paged.seed(super::extent(8 * PAGE, PAGE), Some(PageType::Raw));
    paged.track(super::extent(9 * PAGE, PAGE), FreeClass::Dead);
    paged.finish_seed();
    assert!(!paged.retains_admitted_sections_after_reusable_tail(
        ByteLength::new(1),
        RelativeAddress::new(10 * PAGE),
        &[],
        &[],
    ));
}

#[test]
fn reusable_tail_retention_check_returns_false_for_single_admitted_extent() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(PAGE, 256), Some(PageType::Meta));
    paged.finish_seed();
    assert!(!paged.retains_admitted_sections_after_reusable_tail(
        ByteLength::new(1),
        RelativeAddress::new(100 * PAGE),
        &[],
        &[],
    ));
}

#[test]
fn reusable_tail_retention_check_tracks_sub_page_frees_on_earliest_pages() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(PAGE, 2_000), Some(PageType::Meta));
    paged.seed(super::extent(2 * PAGE, 2_000), Some(PageType::Raw));
    paged.finish_seed();
    let freed = [(super::extent(2 * PAGE + 2_000, PAGE - 2_000), super::RAW)];
    let threshold = ByteLength::new(3 * PAGE);
    let eoa = RelativeAddress::new(100 * PAGE);
    assert!(!paged.retains_admitted_sections_after_reusable_tail(threshold, eoa, &freed, &[]));
    let tail = paged
        .plan_tail(threshold, eoa, &freed, &[], ByteLength::new(2_000), false)
        .unwrap()
        .unwrap();
    assert!(tail.post.admitted_snapshot().sections().next().is_none());

    let unaffected_freed = [(super::extent(50 * PAGE, 100), super::META)];
    assert!(paged.retains_admitted_sections_after_reusable_tail(
        threshold,
        eoa,
        &unaffected_freed,
        &[],
    ));
    let tail = paged
        .plan_tail(
            threshold,
            eoa,
            &unaffected_freed,
            &[],
            ByteLength::new(2_000),
            false,
        )
        .unwrap()
        .unwrap();
    assert!(tail.post.admitted_snapshot().sections().next().is_some());
}

#[rstest]
#[case::below_page_threshold(1)]
#[case::above_page_threshold(3 * PAGE)]
fn reusable_tail_retention_check_detects_surviving_unclassified_extent(#[case] threshold: u64) {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(PAGE + 100, 128), None);
    paged.finish_seed();
    let freed = [(super::extent(PAGE + 228, 64), super::META)];
    assert!(paged.retains_admitted_sections_after_reusable_tail(
        ByteLength::new(threshold),
        RelativeAddress::new(100 * PAGE),
        &freed,
        &[],
    ));
    assert!(!paged.retains_admitted_sections_after_reusable_tail(
        ByteLength::new(threshold),
        RelativeAddress::new(PAGE + 292),
        &freed,
        &[],
    ));
}

#[test]
fn reusable_tail_retention_check_returns_true_for_balanced_fragmentation() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    for index in 0..128u64 {
        paged.seed(
            super::extent((2 * index + 1) * PAGE, 256),
            Some(PageType::Meta),
        );
        paged.seed(
            super::extent((2 * index + 2) * PAGE, 256),
            Some(PageType::Raw),
        );
    }
    paged.finish_seed();
    let eoa = RelativeAddress::new(300 * PAGE);
    assert!(
        paged.retains_admitted_sections_after_reusable_tail(ByteLength::new(1), eoa, &[], &[],)
    );
    let tail = paged
        .plan_tail(
            ByteLength::new(1),
            eoa,
            &[],
            &[],
            ByteLength::new(128),
            false,
        )
        .unwrap()
        .unwrap();
    assert!(tail.post.admitted_snapshot().sections().next().is_some());
}

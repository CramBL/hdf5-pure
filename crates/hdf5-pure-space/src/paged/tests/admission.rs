use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::RelativeAddress;
use rstest::rstest;

use super::META;
use super::PAGE;
use super::RAW;
use super::normalization;
use crate::admission::TrackedSpace as _;
use crate::extent::Extent;
use crate::list::FreeList;
use crate::paged::FreeClass;
use crate::paged::PageType;
use crate::paged::PagedEdit;
use crate::paged::PagedPostFree;

#[rstest]
#[case::high_seed(
    [vec![(4 * PAGE, PAGE)], vec![], vec![]], &[],
    &[(2 * PAGE, PAGE, RAW), (3 * PAGE, PAGE, RAW)], 3 * PAGE,
    [vec![(4 * PAGE, PAGE)], vec![(2 * PAGE, 2 * PAGE)], vec![]], &[]
)]
#[case::low_seed(
    [vec![(PAGE, PAGE)], vec![], vec![]], &[],
    &[(2 * PAGE, PAGE, RAW), (3 * PAGE, PAGE, RAW)], 3 * PAGE,
    [vec![(PAGE, PAGE)], vec![(2 * PAGE, 2 * PAGE)], vec![]], &[]
)]
#[case::seedless(
    [vec![], vec![], vec![]], &[],
    &[(2 * PAGE, PAGE, RAW), (3 * PAGE, PAGE, RAW)], 3 * PAGE,
    [vec![], vec![], vec![]], &[(2 * PAGE, PAGE, RAW), (3 * PAGE, PAGE, RAW)]
)]
#[case::within_page(
    [vec![(PAGE + 96, 32)], vec![], vec![]], &[],
    &[(PAGE + 32, 32, RAW), (PAGE + 64, 32, RAW)], 128,
    [vec![(PAGE + 96, 32)], vec![(PAGE + 32, 64)], vec![]], &[]
)]
#[case::page_boundary(
    [vec![(2 * PAGE, 32)], vec![], vec![]], &[],
    &[(2 * PAGE - 64, 32, META), (2 * PAGE - 32, 32, META)], 128,
    [vec![(2 * PAGE, 32)], vec![], vec![]],
    &[(2 * PAGE - 64, 32, META), (2 * PAGE - 32, 32, META)]
)]
#[case::dead_seed(
    [vec![], vec![], vec![(PAGE + 96, 32)]], &[],
    &[(PAGE + 32, 32, META), (PAGE + 64, 32, RAW)], 128,
    [vec![(PAGE + 32, 32)], vec![(PAGE + 64, 32)], vec![(PAGE + 96, 32)]], &[]
)]
#[case::small_returns_dropped_beside_unclassified_space(
    [vec![], vec![], vec![]], &[(PAGE + 64, 16)],
    &[(PAGE, 32, META), (PAGE + 32, 32, RAW)], 128,
    [vec![], vec![], vec![]], &[(PAGE, 32, META), (PAGE + 32, 32, RAW)]
)]
#[case::unclassified_seeds_large_returns(
    [vec![], vec![], vec![]], &[(4 * PAGE, 16)],
    &[(PAGE, PAGE, META), (2 * PAGE, 2 * PAGE, RAW)], 3 * PAGE,
    [vec![(PAGE, PAGE)], vec![(2 * PAGE, 2 * PAGE)], vec![]], &[]
)]
#[case::unaligned_large_returns(
    [vec![(4 * PAGE + 1, PAGE)], vec![], vec![]], &[],
    &[(2 * PAGE + 1, PAGE, RAW), (3 * PAGE + 1, PAGE, RAW)], 3 * PAGE,
    [vec![(4 * PAGE + 1, PAGE)], vec![], vec![]],
    &[(2 * PAGE + 1, PAGE, RAW), (3 * PAGE + 1, PAGE, RAW)]
)]
#[case::far_endpoint_becomes_eligible(
    [vec![(2 * PAGE, PAGE / 2)], vec![], vec![]], &[],
    &[(PAGE, PAGE, RAW), (2 * PAGE + PAGE / 2, PAGE / 2, META)], 3 * PAGE,
    [vec![(2 * PAGE, PAGE)], vec![(PAGE, PAGE)], vec![]], &[]
)]
#[case::eligible_high_seed(
    [vec![], vec![], vec![]], &[],
    &[(PAGE, PAGE, FreeClass::Dead), (2 * PAGE, 2 * PAGE, META)], 2 * PAGE,
    [vec![(2 * PAGE, 2 * PAGE)], vec![], vec![(PAGE, PAGE)]], &[]
)]
#[case::eligible_originals_only(
    [vec![], vec![], vec![]], &[],
    &[(PAGE, 32, META), (2 * PAGE, 32, RAW)], 0,
    [vec![(PAGE, 32)], vec![(2 * PAGE, 32)], vec![]], &[]
)]
fn page_admission_preserves_classes_and_original_dropped_allocations(
    #[case] tracked: [Vec<(u64, u64)>; 3],
    #[case] unclassified: &[(u64, u64)],
    #[case] returned: &[(u64, u64, FreeClass)],
    #[case] threshold: u64,
    #[case] expected: [Vec<(u64, u64)>; 3],
    #[case] dropped: &[(u64, u64, FreeClass)],
) {
    let mut post = super::paged_free_space(&tracked);
    post.unclassified = FreeList::from_sorted(
        unclassified
            .iter()
            .map(|&(start, len)| super::extent(start, len)),
    )
    .unwrap();
    let mut reference = post.clone();
    let returns: Vec<_> = returned
        .iter()
        .map(|&(start, len, class)| (super::extent(start, len), class))
        .collect();
    let actual = post
        .release_each(ByteLength::new(threshold), returns.clone())
        .unwrap();
    let reference_dropped =
        normalization::release_each_reference(&mut reference, threshold, returns);
    assert_eq!(super::paged_sections(&post), expected);
    assert_eq!(
        actual,
        dropped
            .iter()
            .map(|&(start, len, class)| (super::extent(start, len), class))
            .collect::<Vec<_>>()
    );
    assert_eq!(actual, reference_dropped);
    assert_post(&post, &reference);
}

#[rstest]
#[case::small_high_seed(32, 16, false, false)]
#[case::large_high_seed(1_024, 512, false, false)]
#[case::reordered_high_seed(1_024, 512, false, true)]
#[case::large_low_seed(1_024, 512, true, false)]
fn page_admission_preserves_unrelated_extents(
    #[case] count: usize,
    #[case] unrelated: usize,
    #[case] low_seed: bool,
    #[case] reverse: bool,
) {
    let count_u64 = u64::try_from(count).unwrap();
    let unrelated_u64 = u64::try_from(unrelated).unwrap();
    let first = if low_seed { 2 * PAGE } else { PAGE };
    let seed = if low_seed {
        PAGE
    } else {
        first + count_u64 * PAGE
    };
    let mut tracked = vec![(seed, PAGE)];
    tracked
        .extend((0..unrelated_u64).map(|index| (first + (count_u64 + 3 + 2 * index) * PAGE, PAGE)));
    let mut post = super::paged_free_space(&[vec![], tracked.clone(), vec![]]);
    let mut returned: Vec<_> = (0..count_u64)
        .map(|index| (super::extent(first + index * PAGE, PAGE), RAW))
        .collect();
    if reverse {
        returned.reverse();
    }
    assert!(
        post.release_each(ByteLength::new(3 * PAGE), returned.clone())
            .unwrap()
            .is_empty()
    );
    let start = first.min(seed);
    let mut expected = vec![(start, (count_u64 + 1) * PAGE)];
    expected.extend_from_slice(&tracked[1..]);
    assert_eq!(super::paged_sections(&post), [vec![], expected, vec![]]);
    assert_eq!(
        post.raw.total_bytes(),
        ByteLength::new((count_u64 + unrelated_u64 + 1) * PAGE)
    );
    if !reverse && !low_seed {
        let mut reference = super::paged_free_space(&[vec![], vec![(seed, PAGE)], vec![]]);
        assert!(
            normalization::release_each_reference(&mut reference, 3 * PAGE, returned).is_empty()
        );
        assert_eq!(reference.raw.sections(), [(start, (count_u64 + 1) * PAGE)]);
    }
}

#[rstest]
#[case::below_page(1, 4 * PAGE, [vec![], vec![(PAGE, 3 * PAGE)], vec![]])]
#[case::equal_page(PAGE, 4 * PAGE, [vec![], vec![(PAGE, 3 * PAGE)], vec![]])]
#[case::above_page(3 * PAGE, PAGE, [vec![], vec![], vec![]])]
fn complete_post_free_preserves_individual_completed_pages_and_original_classes(
    #[case] threshold: u64,
    #[case] expected_eoa: u64,
    #[case] expected: [Vec<(u64, u64)>; 3],
) {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.post.meta = FreeList::from_sorted([super::extent(PAGE, PAGE - 100)]).unwrap();
    paged.post.raw = FreeList::from_sorted([super::extent(2 * PAGE, PAGE - 100)]).unwrap();
    paged.post.dead = FreeList::from_sorted([super::extent(3 * PAGE, PAGE - 100)]).unwrap();
    let freed = [
        (super::extent(4 * PAGE - 100, 100), META),
        (super::extent(2 * PAGE - 100, 100), RAW),
    ];
    let old_blocks = [super::extent(3 * PAGE - 100, 100)];
    let mut reference = super::paged_free_space(&[
        paged.post.meta.sections(),
        paged.post.raw.sections(),
        paged.post.dead.sections(),
    ]);
    let reference_eoa = normalization::release_reference(
        &mut reference,
        threshold,
        RelativeAddress::new(4 * PAGE),
        &freed
            .into_iter()
            .chain(old_blocks.into_iter().map(|extent| (extent, META)))
            .collect::<Vec<_>>(),
    );
    normalization::normalize_reference(
        &mut reference.meta,
        &mut reference.raw,
        &mut reference.dead,
        PAGE,
    );
    let (post, eoa) = paged
        .post_free(
            ByteLength::new(threshold),
            RelativeAddress::new(4 * PAGE),
            freed,
            old_blocks,
        )
        .unwrap();
    assert_eq!(eoa, RelativeAddress::new(expected_eoa));
    assert_eq!(eoa, reference_eoa);
    assert_eq!(super::paged_sections(&post), expected);
    assert_post(&post, &reference);
}

#[rstest]
#[case::ordered(256, false)]
#[case::reordered(256, true)]
fn allocation_padding_below_the_return_threshold_is_merged_in_bulk(
    #[case] count: u64,
    #[case] reverse: bool,
) {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.post.meta =
        FreeList::from_sorted((1..=count).map(|index| super::extent(index * PAGE, 64))).unwrap();
    paged.meta_pad = (1..=count)
        .map(|index| super::extent(index * PAGE + 64, PAGE - 64))
        .collect();
    if reverse {
        paged.meta_pad.reverse();
    }
    let eoa = RelativeAddress::new((count + 2) * PAGE);
    let (post, returned_eoa) = paged
        .post_free(ByteLength::new(10 * PAGE), eoa, [], [])
        .unwrap();
    assert_eq!(returned_eoa, eoa);
    assert_eq!(
        super::paged_sections(&post),
        [vec![], vec![(PAGE, count * PAGE)], vec![]]
    );
    assert_eq!(post.raw.total_bytes(), ByteLength::new(count * PAGE));
    assert_eq!(
        paged.post.meta.extents().len(),
        usize::try_from(count).unwrap()
    );
    assert_eq!(paged.meta_pad.len(), usize::try_from(count).unwrap());
}

#[rstest]
#[case::one_page(1)]
#[case::billion_pages(1_000_000_000)]
fn whole_page_returns_are_kept_as_extents(#[case] pages: u64) {
    let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    let (post, eoa) = paged
        .post_free(
            ByteLength::new(1),
            RelativeAddress::new((pages + 10) * PAGE),
            [
                (super::extent(PAGE, pages * PAGE), META),
                (super::extent((pages + 3) * PAGE, PAGE), RAW),
            ],
            [],
        )
        .unwrap();
    assert_eq!(eoa, RelativeAddress::new((pages + 10) * PAGE));
    assert_eq!(
        super::paged_sections(&post),
        [
            vec![],
            vec![(PAGE, pages * PAGE), ((pages + 3) * PAGE, PAGE)],
            vec![]
        ]
    );
    assert_eq!(post.raw.total_bytes(), ByteLength::new((pages + 1) * PAGE));
}

fn assert_post(actual: &PagedPostFree, expected: &PagedPostFree) {
    let PagedPostFree {
        page_size,
        meta,
        raw,
        dead,
        unclassified,
    } = actual;
    let PagedPostFree {
        page_size: expected_size,
        meta: expected_meta,
        raw: expected_raw,
        dead: expected_dead,
        unclassified: expected_unclassified,
    } = expected;
    assert_eq!(
        [meta, raw, dead, unclassified].map(|list| (list.extents(), list.total_bytes())),
        [
            expected_meta,
            expected_raw,
            expected_dead,
            expected_unclassified
        ]
        .map(|list| (list.extents(), list.total_bytes()))
    );
    assert_eq!(page_size, expected_size);
    assert_eq!(
        actual.admitted_snapshot().reusable_bytes().unwrap(),
        expected.admitted_snapshot().reusable_bytes().unwrap()
    );
}

#[rstest]
#[case::empty(&[], &[(PAGE, 64)], &[])]
#[case::scalar_dropped(&[(2 * PAGE, 32, RAW)], &[(PAGE, 64)], &[(2 * PAGE, 32, RAW)])]
#[case::scalar_merged(&[(PAGE + 64, 32, RAW)], &[(PAGE, 96)], &[])]
fn empty_and_scalar_page_batches_preserve_canonical_sections(
    #[case] returned: &[(u64, u64, FreeClass)],
    #[case] expected: &[(u64, u64)],
    #[case] dropped: &[(u64, u64, FreeClass)],
) {
    let mut post = super::paged_free_space(&[vec![], vec![(PAGE, 64)], vec![]]);
    let actual = post
        .release_each(
            ByteLength::new(128),
            returned
                .iter()
                .map(|&(start, len, class)| (super::extent(start, len), class)),
        )
        .unwrap();
    assert_eq!(post.raw.sections(), expected);
    assert_eq!(
        post.raw.total_bytes(),
        ByteLength::new(expected.iter().map(|&(_, len)| len).sum::<u64>())
    );
    assert_eq!(
        actual,
        dropped
            .iter()
            .map(|&(start, len, class)| (super::extent(start, len), class))
            .collect::<Vec<_>>()
    );
}

#[test]
fn dropped_tail_preserves_its_original_partial_head_class() {
    let paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    let returned = [
        (super::extent(7 * PAGE + 100, 2 * PAGE - 100), META),
        (super::extent(9 * PAGE, PAGE), FreeClass::Dead),
    ];
    let (post, eoa) = paged
        .post_free(
            ByteLength::new(3 * PAGE),
            RelativeAddress::new(10 * PAGE),
            returned,
            [],
        )
        .unwrap();
    assert_eq!(eoa, RelativeAddress::new(8 * PAGE));
    assert_eq!(
        super::paged_sections(&post),
        [vec![(7 * PAGE + 100, PAGE - 100)], vec![], vec![]]
    );
    assert_eq!(post.meta.total_bytes(), ByteLength::new(PAGE - 100));
}

#[rstest]
#[case::below_limit(crate::paged::admission::SMALL_ADMISSION_BATCH_LIMIT - 2)]
#[case::at_limit(crate::paged::admission::SMALL_ADMISSION_BATCH_LIMIT)]
#[case::above_limit(crate::paged::admission::SMALL_ADMISSION_BATCH_LIMIT + 4)]
fn small_and_large_page_batches_match_indexed_admission(#[case] count: usize) {
    let count_u64 = u64::try_from(count).unwrap();
    let mut actual = super::paged_free_space(&[
        vec![(PAGE, 64), (100 * PAGE, PAGE)],
        vec![(2 * PAGE + 128, 64), (102 * PAGE, PAGE)],
        vec![(3 * PAGE, 64)],
    ]);
    actual.unclassified.free(super::extent(200 * PAGE, 128));
    let mut indexed = actual.clone();

    let mut returned: Vec<(Extent, FreeClass)> = Vec::new();
    returned.push((super::extent(PAGE + 64, 64), META));
    returned.push((super::extent(PAGE + 128, 64), RAW));
    returned.push((super::extent(50 * PAGE + 128, 64), META));
    returned.push((super::extent(50 * PAGE, 64), RAW));
    returned.push((super::extent(199 * PAGE, PAGE), RAW));
    for index in 5..count_u64 {
        let base = (10 + 3 * index) * PAGE;
        let class = match index % 3 {
            0 => META,
            1 => RAW,
            _ => FreeClass::Dead,
        };
        returned.push((super::extent(base, 64), class));
    }
    returned.reverse();

    let actual_dropped = actual
        .release_batch(ByteLength::new(2 * PAGE), returned.clone())
        .unwrap();
    let indexed_dropped = indexed
        .release_batch_indexed(ByteLength::new(2 * PAGE), returned)
        .unwrap();

    assert_eq!(actual_dropped, indexed_dropped);
    assert!(
        actual_dropped
            .windows(2)
            .all(|pair| pair[0].0.start() < pair[1].0.start())
    );
    assert_post(&actual, &indexed);
}

#[test]
#[should_panic(expected = "returned allocations do not overlap")]
fn small_page_batch_rejects_overlapping_returned_allocations() {
    let mut post = super::paged_free_space(&[vec![], vec![], vec![]]);
    post.release_batch(
        ByteLength::new(1),
        [
            (super::extent(PAGE, 128), META),
            (super::extent(PAGE + 64, 128), RAW),
        ],
    )
    .unwrap();
}

#[test]
#[should_panic(expected = "returned allocation overlaps tracked space")]
fn small_page_batch_rejects_return_overlapping_tracked_space() {
    let mut post = super::paged_free_space(&[vec![(PAGE, 128)], vec![], vec![]]);
    post.release_batch(
        ByteLength::new(1),
        [
            (super::extent(PAGE + 64, 128), META),
            (super::extent(2 * PAGE, 128), RAW),
        ],
    )
    .unwrap();
}

#[test]
fn give_back_prefix_promotes_completed_page_under_localized_promotion() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(7 * PAGE, 100), Some(PageType::Meta));
    paged.finish_seed().unwrap();
    assert!(!paged.needs_full_promotion);

    let (post, eoa) = paged
        .post_free(
            ByteLength::new(3 * PAGE),
            RelativeAddress::new(10 * PAGE),
            [(
                super::extent(7 * PAGE + 100, 3 * PAGE - 100),
                FreeClass::Dead,
            )],
            [],
        )
        .unwrap();
    assert_eq!(eoa, RelativeAddress::new(8 * PAGE));
    assert_eq!(
        super::paged_sections(&post),
        [vec![], vec![(7 * PAGE, PAGE)], vec![]]
    );
}

#[rstest]
#[case::completes_trailing_raw_page(
    &[(PAGE, PAGE - 100, PageType::Raw)],
    2 * PAGE,
    (2 * PAGE - 100, 100, RAW),
    [vec![], vec![(PAGE, PAGE)], vec![]]
)]
#[case::completes_trailing_metadata_page(
    &[(PAGE, PAGE - 100, PageType::Meta)],
    2 * PAGE,
    (2 * PAGE - 100, 100, META),
    [vec![], vec![(PAGE, PAGE)], vec![]]
)]
#[case::whole_trailing_page(
    &[],
    2 * PAGE,
    (PAGE, PAGE, RAW),
    [vec![], vec![(PAGE, PAGE)], vec![]]
)]
#[case::partial_prefix_and_trailing_page(
    &[],
    3 * PAGE,
    (PAGE + 100, 2 * PAGE - 100, META),
    [vec![(PAGE + 100, PAGE - 100)], vec![(2 * PAGE, PAGE)], vec![]]
)]
#[case::unaligned_eoa_restores_aligned_trailing_pages(
    &[],
    2 * PAGE + 256,
    (PAGE, PAGE + 256, RAW),
    [vec![], vec![(PAGE, PAGE)], vec![]]
)]
fn record_freed_and_record_freed_batch_restore_trailing_pages_above_page_threshold(
    #[case] seeded: &[(u64, u64, PageType)],
    #[case] eoa: u64,
    #[case] freed: (u64, u64, FreeClass),
    #[case] expected: [Vec<(u64, u64)>; 3],
) {
    let mut single = PagedEdit::new(FileSpacePageSize::DEFAULT);
    for &(start, len, ty) in seeded {
        single.seed(super::extent(start, len), Some(ty));
    }
    single.finish_seed().unwrap();
    let mut batch = single.clone();
    let freed_extent = super::extent(freed.0, freed.1);
    single
        .record_freed(
            ByteLength::new(3 * PAGE),
            RelativeAddress::new(eoa),
            freed_extent,
            freed.2,
        )
        .unwrap();
    batch
        .record_freed_batch(
            ByteLength::new(3 * PAGE),
            RelativeAddress::new(eoa),
            [(freed_extent, freed.2)],
        )
        .unwrap();
    assert_eq!(super::paged_sections(&single.post), expected);
    assert_post(&single.post, &batch.post);
}

#[test]
fn unfinished_seed_promotes_preexisting_whole_pages_on_record_freed() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(PAGE, PAGE / 2), Some(PageType::Meta));
    paged.seed(
        super::extent(PAGE + PAGE / 2, PAGE / 2),
        Some(PageType::Raw),
    );
    assert!(paged.needs_full_promotion);

    paged
        .record_freed(
            ByteLength::new(1),
            RelativeAddress::new(4 * PAGE),
            super::extent(3 * PAGE, 64),
            META,
        )
        .unwrap();
    assert!(!paged.needs_full_promotion);
    assert_eq!(
        super::paged_sections(&paged.post),
        [vec![(3 * PAGE, 64)], vec![(PAGE, PAGE)], vec![]]
    );
}

#[test]
fn return_allocation_and_allocation_snapshot_preserve_promotion_state() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    paged.seed(super::extent(PAGE, PAGE / 2), Some(PageType::Meta));
    paged.finish_seed().unwrap();
    assert!(!paged.needs_full_promotion);

    paged.return_allocation(super::extent(2 * PAGE, 128), PageType::Meta);
    assert!(!paged.needs_full_promotion);
    assert_eq!(
        paged.sections().unwrap().metadata(),
        [super::extent(PAGE, PAGE / 2), super::extent(2 * PAGE, 128)]
    );

    paged.return_allocation(super::extent(3 * PAGE, PAGE), PageType::Meta);
    assert!(paged.needs_full_promotion);
    assert_eq!(
        paged.sections().unwrap().metadata(),
        [
            super::extent(PAGE, PAGE / 2),
            super::extent(2 * PAGE, 128),
            super::extent(3 * PAGE, PAGE),
        ]
    );

    let snapshot = paged.allocation_snapshot().unwrap();
    paged.finish_seed().unwrap();
    assert!(!paged.needs_full_promotion);
    assert_eq!(
        paged.sections().unwrap().raw(),
        [super::extent(3 * PAGE, PAGE)]
    );

    paged.restore_allocation(snapshot);
    assert!(paged.needs_full_promotion);
    assert_eq!(paged.sections().unwrap().raw(), []);

    paged
        .record_freed(
            ByteLength::new(1),
            RelativeAddress::new(6 * PAGE),
            super::extent(5 * PAGE, 64),
            RAW,
        )
        .unwrap();
    assert!(!paged.needs_full_promotion);
    assert_eq!(
        paged.sections().unwrap().raw(),
        [super::extent(3 * PAGE, PAGE), super::extent(5 * PAGE, 64)]
    );
}

#[test]
fn adopt_post_free_marks_full_promotion_only_when_appended_tail_completes_a_page() {
    let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
    let (post, _) = paged
        .post_free(ByteLength::new(1), RelativeAddress::new(4 * PAGE), [], [])
        .unwrap();
    paged.adopt_post_free(post, true, Some(super::extent(2 * PAGE + 256, PAGE - 256)));
    assert!(!paged.needs_full_promotion);

    let (post, _) = paged
        .post_free(ByteLength::new(1), RelativeAddress::new(4 * PAGE), [], [])
        .unwrap();
    paged.adopt_post_free(post, true, Some(super::extent(2 * PAGE, 256)));
    assert!(paged.needs_full_promotion);

    let (promoted, _) = paged
        .post_free(ByteLength::new(1), RelativeAddress::new(4 * PAGE), [], [])
        .unwrap();
    assert_eq!(
        super::paged_sections(&promoted),
        [vec![], vec![(2 * PAGE, PAGE)], vec![]]
    );
}

#[test]
fn small_batch_reserve_counts_distinguish_threshold_and_adjoining_returns() {
    let post =
        super::paged_free_space(&[vec![(PAGE, 64)], vec![(2 * PAGE, 64)], vec![(3 * PAGE, 64)]]);
    let returned = [
        (super::extent(PAGE + 64, 32), META),
        (super::extent(PAGE + 256, 64), META),
        (super::extent(PAGE + 512, 128), META),
        (super::extent(2 * PAGE + 64, 32), RAW),
        (super::extent(2 * PAGE + 256, 64), RAW),
        (super::extent(2 * PAGE + 512, 128), RAW),
        (super::extent(3 * PAGE + 64, 32), FreeClass::Dead),
        (super::extent(3 * PAGE + 256, 64), FreeClass::Dead),
        (super::extent(3 * PAGE + 512, 128), FreeClass::Dead),
    ];
    assert_eq!(
        post.small_batch_reserve_counts(ByteLength::new(64), &returned),
        (3, 2, 2, 2)
    );
}

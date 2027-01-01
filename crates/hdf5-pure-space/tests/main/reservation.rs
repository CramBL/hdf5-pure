use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{
    BaseAddress, FileSpacePageSize, FileSpaceStrategy, FormatError, RelativeAddress,
};
use hdf5_pure_space::__private::{
    AllocationClass, Extent, FreeClass, ManagerKind, ManagerSections, PageTransition, PageType,
    ReservationRequest, RetainedKind, ReusableReservation, SessionSpace,
};
use proptest::prelude::*;
use proptest::test_runner::FileFailurePersistence;
use rstest::rstest;

#[rstest]
#[case::indexed(8)]
#[case::scalar(1)]
fn batch_preserves_flat_best_fit_ties_and_successful_prefix(#[case] count: usize) {
    let mut space = flat(&[(10, 40), (80, 20), (120, 20)]);
    let mut batch = space.reservation_batch(count);
    let first = batch
        .reserve(ReservationRequest::new(
            NonZeroByteLength::new(15).unwrap(),
            AllocationClass::Raw,
        ))
        .unwrap();
    assert_eq!(first.extent(), extent(80, 15));
    assert_eq!(first.class(), AllocationClass::Raw);
    assert_eq!(first.page_type(), PageType::Raw);
    assert_eq!(batch.reserve(request(41, PageType::Meta)), None);
    let second = batch.reserve(request(20, PageType::Meta)).unwrap();
    assert_eq!(second.extent(), extent(120, 20));
    let third = batch.reserve(request(40, PageType::Raw)).unwrap();
    assert_eq!(third.extent(), extent(10, 40));
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(95, 5)]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(5));
    let (returned, class, page_type) = first.into_parts();
    space.return_allocation_with_page_type(returned, class, page_type);
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(80, 20)]
    );
    assert_eq!(second.extent(), extent(120, 20));
    assert_eq!(third.extent(), extent(10, 40));
}

#[rstest]
#[case::metadata(PageType::Meta, AllocationClass::Raw)]
#[case::raw(PageType::Raw, AllocationClass::Metadata)]
fn batch_preserves_effective_page_type_and_claimed_page_remainders(
    #[case] page_type: PageType,
    #[case] class: AllocationClass,
) {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(64),
        FileSpacePageSize::DEFAULT,
        [(Some(ManagerKind::PagedLargeGeneric), extent(8192, 8192))],
    )
    .unwrap();
    let mut batch = space.reservation_batch(3);
    let first = batch
        .reserve(ReservationRequest::with_page_type(
            NonZeroByteLength::new(17).unwrap(),
            class,
            page_type,
        ))
        .unwrap();
    assert_eq!(first.extent(), extent(8192, 17));
    assert_eq!(first.class(), class);
    assert_eq!(first.page_type(), page_type);
    let second = batch.reserve(request(4079, page_type)).unwrap();
    assert_eq!(second.extent(), extent(8209, 4079));
    drop(batch);
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(12288, 4096)]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(4096));
}

#[test]
fn batch_whole_page_best_fit_uses_aligned_interiors_and_original_address_ties() {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedSmallRaw), extent(4097, 12286)),
            (Some(ManagerKind::PagedSmallRaw), extent(20480, 4096)),
        ],
    )
    .unwrap();
    let mut batch = space.reservation_batch(2);
    assert_eq!(
        batch
            .reserve(request(4096, PageType::Meta))
            .unwrap()
            .extent(),
        extent(8192, 4096)
    );
    assert_eq!(
        batch
            .reserve(request(4096, PageType::Meta))
            .unwrap()
            .extent(),
        extent(20480, 4096)
    );
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [
            (extent(4097, 4095), FreeClass::Page(PageType::Raw)),
            (extent(12288, 4095), FreeClass::Page(PageType::Raw)),
        ]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(8190));
}

#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr, 4096)]
#[case::paged(FileSpaceStrategy::Page, 4096)]
#[case::non_power_of_two_pages(FileSpaceStrategy::Page, 1536)]
fn indexed_batch_matches_scalar_reservations_and_restoration(
    #[case] strategy: FileSpaceStrategy,
    #[case] page: u64,
) {
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let entries = [
        (
            Some(ManagerKind::PagedSmallMetadata),
            extent(page * 2 + 13, page - 13),
        ),
        (
            Some(ManagerKind::PagedSmallRaw),
            extent(page * 4 + 17, page * 5 - 34),
        ),
        (
            Some(ManagerKind::PagedSmallMetadata),
            extent(page * 12, page * 3),
        ),
        (None, extent(page * 20 + 11, 37)),
    ];
    let mut scalar =
        SessionSpace::from_persisted(Some(strategy), ByteLength::new(32), page_size, entries)
            .unwrap();
    let mut indexed =
        SessionSpace::from_persisted(Some(strategy), ByteLength::new(32), page_size, entries)
            .unwrap();
    let requests = [
        request(19, PageType::Meta),
        request(page + 1, PageType::Raw),
        request(page / 2, PageType::Meta),
        request(page * 2, PageType::Meta),
        request(u64::MAX, PageType::Raw),
        request(1, PageType::Raw),
        request(page * 3, PageType::Raw),
        request(64, PageType::Meta),
    ];
    let mut batch = indexed.reservation_batch(requests.len());
    let mut successes = Vec::new();
    for request in requests {
        let expected = scalar.allocate_with_page_type(
            request.size().length(),
            request.class(),
            request.page_type(),
        );
        let actual = batch.reserve(request);
        assert_eq!(actual.as_ref().map(ReusableReservation::extent), expected);
        if let Some(allocation) = actual {
            successes.push(allocation);
        }
    }
    batch.finish();
    assert_eq!(
        indexed.admitted_snapshot().sections().collect::<Vec<_>>(),
        scalar.admitted_snapshot().sections().collect::<Vec<_>>()
    );
    assert_eq!(
        indexed.reusable_bytes().unwrap(),
        scalar.reusable_bytes().unwrap()
    );
    for allocation in successes {
        let (extent, class, page_type) = allocation.into_parts();
        indexed.return_allocation_with_page_type(extent, class, page_type);
        scalar.return_allocation_with_page_type(extent, class, page_type);
    }
    assert_eq!(
        indexed.admitted_snapshot().sections().collect::<Vec<_>>(),
        scalar.admitted_snapshot().sections().collect::<Vec<_>>()
    );
}

#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr)]
#[case::paged(FileSpaceStrategy::Page)]
fn failed_later_request_and_batch_drop_preserve_successful_reservations(
    #[case] strategy: FileSpaceStrategy,
) {
    let mut space = SessionSpace::from_persisted(
        Some(strategy),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedSmallRaw), extent(8192, 100)),
            (Some(ManagerKind::PagedSmallRaw), extent(12288, 200)),
        ],
    )
    .unwrap();
    let mut batch = space.reservation_batch(3);
    let first = batch.reserve(request(60, PageType::Raw)).unwrap();
    assert_eq!(first.extent(), extent(8192, 60));
    assert_eq!(batch.reserve(request(u64::MAX, PageType::Meta)), None);
    let second = batch.reserve(request(40, PageType::Raw)).unwrap();
    assert_eq!(second.extent(), extent(8252, 40));
    drop(batch);
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(12288, 200)]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(200));
    assert_eq!(first.extent(), extent(8192, 60));
    assert_eq!(second.extent(), extent(8252, 40));
}

#[rstest]
#[case::empty(&[])]
#[case::contiguous(&[(100, 100)])]
fn contiguous_batches_preserve_the_scalar_fast_path(#[case] initial: &[(u64, u64)]) {
    let mut space = flat(initial);
    let mut batch = space.reservation_batch(100);
    let allocation = batch.reserve(request(10, PageType::Raw));
    assert_eq!(
        allocation.as_ref().map(ReusableReservation::extent),
        initial.first().map(|_| extent(100, 10))
    );
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        if initial.is_empty() {
            Vec::new()
        } else {
            vec![extent(110, 90)]
        }
    );
}

#[test]
fn disabled_batch_preserves_the_empty_fast_path() {
    let mut space = SessionSpace::Disabled;
    let mut batch = space.reservation_batch(10);
    assert_eq!(batch.reserve(request(1, PageType::Raw)), None);
    batch.finish();
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
}

#[rstest]
#[case::equal_sizes(128, 8)]
#[case::fragmented(4096, 16)]
fn batch_restores_only_unallocated_extents(#[case] count: u64, #[case] size: u64) {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        (0..count).map(|i| (None, extent(i * 128, 64))),
    )
    .unwrap();
    let mut batch = space.reservation_batch(128);
    for i in 0..128 {
        let allocation = batch.reserve(request(size, PageType::Raw)).unwrap();
        assert_eq!(
            allocation.extent(),
            extent((i / (64 / size)) * 128 + (i % (64 / size)) * size, size)
        );
    }
    batch.finish();
    assert_eq!(
        space.reusable_bytes().unwrap(),
        ByteLength::new(count * 64 - 128 * size)
    );
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        (128 / (64 / size)..count)
            .map(|i| extent(i * 128, 64))
            .collect::<Vec<_>>()
    );
}

#[test]
fn batch_preserves_the_maximum_checked_extent() {
    let mut space = flat(&[(0, 1), (2, u64::MAX - 2)]);
    let mut batch = space.reservation_batch(2);
    assert_eq!(
        batch
            .reserve(request(u64::MAX - 2, PageType::Raw))
            .unwrap()
            .extent(),
        extent(2, u64::MAX - 2)
    );
    assert_eq!(
        batch.reserve(request(1, PageType::Raw)).unwrap().extent(),
        extent(0, 1)
    );
    batch.finish();
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(0));
    assert_eq!(space.reusable_sections().collect::<Vec<_>>(), []);
}

#[test]
fn page_batch_indexes_a_large_run_without_expanding_pages() {
    let capacity = 1_u64 << 40;
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [(Some(ManagerKind::PagedLargeGeneric), extent(8192, capacity))],
    )
    .unwrap();
    let mut batch = space.reservation_batch(2);
    assert_eq!(
        batch.reserve(request(1, PageType::Meta)).unwrap().extent(),
        extent(8192, 1)
    );
    assert_eq!(
        batch.reserve(request(1, PageType::Raw)).unwrap().extent(),
        extent(12288, 1)
    );
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [
            (extent(8193, 4095), FreeClass::Page(PageType::Meta)),
            (
                extent(12289, capacity - 4097),
                FreeClass::Page(PageType::Raw)
            ),
        ]
    );
    assert_eq!(
        space.reusable_bytes().unwrap(),
        ByteLength::new(capacity - 2)
    );
}

#[test]
fn batch_coalesces_claimed_page_remainders_before_later_reservations() {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(128),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedSmallRaw), extent(8192, 4096)),
            (Some(ManagerKind::PagedSmallMetadata), extent(12288, 64)),
        ],
    )
    .unwrap();
    let mut batch = space.reservation_batch(2);
    assert_eq!(
        batch
            .reserve(request(100, PageType::Meta))
            .unwrap()
            .extent(),
        extent(8192, 100)
    );
    assert_eq!(
        batch
            .reserve(request(4000, PageType::Meta))
            .unwrap()
            .extent(),
        extent(8292, 4000)
    );
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [(extent(12292, 60), FreeClass::Page(PageType::Meta)),]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(60));
}

#[rstest]
#[case::adjacent(164, 32, Some((100, 96)), &[(300, 64)])]
#[case::seedless(200, 32, None, &[(100, 64), (300, 64)])]
#[case::eligible(500, 100, Some((500, 96)), &[(100, 64), (300, 64), (596, 4)])]
fn aggregate_returns_keep_current_threshold_admission_inside_a_batch(
    #[case] start: u64,
    #[case] length: u64,
    #[case] chosen: Option<(u64, u64)>,
    #[case] remaining: &[(u64, u64)],
    #[values(1, 4)] count: usize,
) {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(100),
        FileSpacePageSize::DEFAULT,
        [(None, extent(100, 64)), (None, extent(300, 64))],
    )
    .unwrap();
    let mut batch = space.reservation_batch(count);
    assert!(
        batch
            .release_aggregate(RelativeAddress::new(1000), extent(start, length))
            .unwrap()
    );
    assert_eq!(
        batch
            .reserve(request(96, PageType::Raw))
            .map(|reservation| reservation.extent()),
        chosen.map(|(start, length)| extent(start, length))
    );
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        remaining
            .iter()
            .map(|&(start, length)| extent(start, length))
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[case::empty(&[])]
#[case::single(&[(10, 8)])]
fn returning_batches_preserve_added_space_and_allocation_remainders(
    #[case] initial: &[(u64, u64)],
) {
    let mut space = flat(initial);
    let mut batch = space.reservation_batch_with_returns(3);
    assert!(
        batch
            .release_aggregate(RelativeAddress::new(1000), extent(100, 32))
            .unwrap()
    );
    assert!(
        batch
            .release_aggregate(RelativeAddress::new(1000), extent(200, 64))
            .unwrap()
    );
    assert_eq!(
        batch.reserve(request(16, PageType::Raw)).unwrap().extent(),
        extent(100, 16)
    );
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        initial
            .iter()
            .map(|&(start, length)| extent(start, length))
            .chain([extent(116, 16), extent(200, 64)])
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[case::aligned_small(0, 4095, 0)]
#[case::ending_at_boundary(4000, 96, 4000)]
#[case::crossing_boundary(4000, 97, 4096)]
#[case::exact_page(4000, 4096, 4096)]
#[case::aligned_page(4096, 4096, 4096)]
#[case::large(3, 8193, 4096)]
#[case::last_page(u64::MAX - 100, 50, u64::MAX - 100)]
fn block_placement_uses_complete_page_geometry(
    #[case] start: u64,
    #[case] size: u64,
    #[case] expected: u64,
) {
    let block = request(size, PageType::Meta).for_block();
    let placement = block
        .place_after(
            RelativeAddress::new(start),
            Some(FileSpacePageSize::DEFAULT),
        )
        .unwrap();
    assert_eq!(placement.extent(), extent(expected, size));
    assert_eq!(placement.request(), block);
    assert!(placement.request().is_block());
    assert_eq!(
        block
            .place_after(RelativeAddress::new(start), None)
            .unwrap()
            .extent(),
        extent(start, size)
    );
    assert_eq!(
        request(size, PageType::Meta)
            .place_after(
                RelativeAddress::new(start),
                Some(FileSpacePageSize::DEFAULT)
            )
            .unwrap()
            .extent(),
        extent(start, size)
    );
}

#[rstest]
#[case::minimum(FileSpacePageSize::MIN)]
#[case::odd(FileSpacePageSize::try_from(513).unwrap())]
#[case::default(FileSpacePageSize::DEFAULT)]
#[case::maximum(FileSpacePageSize::MAX)]
fn block_geometry_uses_the_configured_page_size(#[case] page_size: FileSpacePageSize) {
    let page = page_size.get();
    let small = request(100, PageType::Meta).for_block();
    assert_eq!(
        small
            .place_after(RelativeAddress::new(page - 99), Some(page_size))
            .unwrap()
            .extent(),
        extent(page, 100)
    );
    let large = request(page + 1, PageType::Meta).for_block();
    assert_eq!(
        large
            .place_after(RelativeAddress::new(page + 1), Some(page_size))
            .unwrap()
            .extent(),
        extent(2 * page, page + 1)
    );
}

#[rstest]
#[case::alignment(u64::MAX - 100, 102, u64::MAX - 100, 101)]
#[case::allocation(u64::MAX - 4095, 4096, u64::MAX - 4095, 4096)]
fn block_placement_rejects_unrepresentable_geometry(
    #[case] start: u64,
    #[case] size: u64,
    #[case] offset: u64,
    #[case] length: u64,
) {
    assert_eq!(
        request(size, PageType::Meta)
            .for_block()
            .place_after(
                RelativeAddress::new(start),
                Some(FileSpacePageSize::DEFAULT)
            )
            .unwrap_err(),
        FormatError::OffsetOverflow { offset, length }
    );
}

#[rstest]
#[case::small(4000, 200, 100, Some(4096), &[(4000, 96), (4196, 4)])]
#[case::page(4000, 5000, 4096, Some(4096), &[(4000, 96), (8192, 808)])]
#[case::large(4000, 5000, 4097, Some(4096), &[(4000, 96), (8193, 807)])]
#[case::crossing_only(4000, 100, 100, None, &[(4000, 100)])]
#[case::compact_run(4096, 40_960_000, 4097, Some(4096), &[(8193, 40_955_903)])]
#[case::last_page(u64::MAX - 100, 100, 100, Some(u64::MAX - 100), &[])]
fn block_reservations_keep_alignment_remainders_and_compact_runs(
    #[case] start: u64,
    #[case] available: u64,
    #[case] size: u64,
    #[case] expected: Option<u64>,
    #[case] remaining: &[(u64, u64)],
    #[values(1, 2)] count: usize,
    #[values(PageType::Meta, PageType::Raw)] page_type: PageType,
) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    space.return_allocation_with_page_type(
        extent(start, available),
        AllocationClass::Metadata,
        page_type,
    );
    let request = ReservationRequest::with_page_type(
        NonZeroByteLength::new(size).unwrap(),
        AllocationClass::Metadata,
        page_type,
    )
    .for_block();
    let mut batch = space.reservation_batch(count);
    let reservation = batch.reserve(request);
    assert_eq!(
        reservation.as_ref().map(ReusableReservation::extent),
        expected.map(|start| extent(start, size))
    );
    if let Some(reservation) = reservation {
        assert_eq!(reservation.placement().request(), request);
        assert_eq!(reservation.class(), AllocationClass::Metadata);
        assert_eq!(reservation.page_type(), page_type);
    }
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        remaining
            .iter()
            .map(|&(start, length)| extent(start, length))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        space.reusable_bytes().unwrap(),
        ByteLength::new(available - expected.map_or(0, |_| size))
    );
}

#[rstest]
fn block_reservations_claim_only_complete_pages_from_the_other_type(#[values(1, 2)] count: usize) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    space.return_allocation(extent(4000, 8292), AllocationClass::Raw);
    let mut batch = space.reservation_batch(count);
    let allocation = batch
        .reserve(request(4097, PageType::Meta).for_block())
        .unwrap();
    assert_eq!(allocation.extent(), extent(4096, 4097));
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [
            (extent(4000, 96), FreeClass::Page(PageType::Raw)),
            (extent(8193, 4095), FreeClass::Page(PageType::Meta)),
            (extent(12288, 4), FreeClass::Page(PageType::Raw)),
        ]
    );
}

#[rstest]
fn mixed_reservations_update_block_indexes_after_each_split(#[values(1, 3)] count: usize) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    space.return_allocation(extent(4000, 200), AllocationClass::Metadata);
    let mut batch = space.reservation_batch(count);
    assert_eq!(
        batch.reserve(request(16, PageType::Meta)).unwrap().extent(),
        extent(4000, 16)
    );
    assert_eq!(
        batch
            .reserve(request(100, PageType::Meta).for_block())
            .unwrap()
            .extent(),
        extent(4096, 100)
    );
    assert_eq!(
        batch.reserve(request(4, PageType::Meta)).unwrap().extent(),
        extent(4196, 4)
    );
    assert_eq!(
        batch
            .reserve(request(80, PageType::Meta).for_block())
            .unwrap()
            .extent(),
        extent(4016, 80)
    );
    assert_eq!(batch.reserve(request(1, PageType::Meta).for_block()), None);
    batch.finish();
    assert_eq!(space.reusable_sections().collect::<Vec<_>>(), []);
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/reservations.txt"
        )))),
        ..ProptestConfig::with_cases(64)
    })]

    #[test]
    fn mixed_batch_reservations_match_scalar_policy(
        initial in prop::collection::vec((0u64..4096, 1u64..8192, any::<bool>()), 0..24),
        requests in prop::collection::vec((1u64..16384, any::<bool>(), any::<bool>()), 0..64),
        paged in any::<bool>(),
    ) {
        let strategy = if paged { FileSpaceStrategy::Page } else { FileSpaceStrategy::FsmAggr };
        let entries: Vec<_> = initial.iter().enumerate().map(|(i, &(offset, length, metadata))| {
            (Some(if metadata { ManagerKind::PagedSmallMetadata } else { ManagerKind::PagedSmallRaw }),
             extent(8192 + u64::try_from(i).unwrap() * 16384 + offset, length))
        }).collect();
        let mut scalar = SessionSpace::from_persisted(Some(strategy), ByteLength::new(1), FileSpacePageSize::DEFAULT, entries.iter().copied()).unwrap();
        let mut indexed = SessionSpace::from_persisted(Some(strategy), ByteLength::new(1), FileSpacePageSize::DEFAULT, entries).unwrap();
        let mut batch = indexed.reservation_batch(requests.len().max(2));
        for (size, metadata, block) in requests {
            let request = request(size, if metadata { PageType::Meta } else { PageType::Raw });
            let request = if block { request.for_block() } else { request };
            let expected = scalar.reservation_batch(1).reserve(request).map(|allocation| allocation.extent());
            let allocation = batch.reserve(request).map(|allocation| allocation.extent());
            prop_assert_eq!(allocation, expected);
            if paged && block && let Some(allocation) = allocation {
                let offset = allocation.start().get() % FileSpacePageSize::DEFAULT.get();
                if size < FileSpacePageSize::DEFAULT.get() {
                    prop_assert!(offset + size <= FileSpacePageSize::DEFAULT.get());
                } else {
                    prop_assert_eq!(offset, 0);
                }
            }
        }
        batch.finish();
        prop_assert_eq!(indexed.admitted_snapshot().sections().collect::<Vec<_>>(), scalar.admitted_snapshot().sections().collect::<Vec<_>>());
        prop_assert_eq!(indexed.reusable_bytes().unwrap(), scalar.reusable_bytes().unwrap());
    }
}

fn flat(extents: &[(u64, u64)]) -> SessionSpace {
    SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        extents
            .iter()
            .map(|&(start, len)| (None, extent(start, len))),
    )
    .unwrap()
}

fn request(size: u64, page_type: PageType) -> ReservationRequest {
    ReservationRequest::with_page_type(
        NonZeroByteLength::new(size).unwrap(),
        match page_type {
            PageType::Meta => AllocationClass::Metadata,
            PageType::Raw => AllocationClass::Raw,
        },
        page_type,
    )
}

fn extent(start: u64, length: u64) -> Extent {
    Extent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap()
}

#[rstest]
#[case::fits_zero_base(0, 100, 412, 100)]
#[case::advances_zero_base(0, 100, 413, 512)]
#[case::fits_unaligned_base(100, 0, 412, 0)]
#[case::advances_unaligned_base(100, 0, 413, 412)]
#[case::userblock_plus_37_straddles(512 + 37, 450, 64, 475)]
#[case::full_sector_unaligned_base(512 + 37, 0, 512, 475)]
fn single_sector_place_after_without_page_aligns_to_physical_sector(
    #[case] base: u64,
    #[case] start: u64,
    #[case] size: u64,
    #[case] expected: u64,
) {
    let base_addr = BaseAddress::new(base);
    let req = request(size, PageType::Meta)
        .for_block()
        .within_physical_sector(base_addr);
    assert!(req.is_single_sector());
    let placement = req.place_after(RelativeAddress::new(start), None).unwrap();
    assert_eq!(placement.request(), req);
    assert_eq!(placement.extent(), extent(expected, size));
    let physical = FileRange::from_relative(base_addr, placement.extent().start(), size).unwrap();
    assert!(physical.within_single_physical_sector());
}

#[rstest]
#[case::unpaged(None, 500, 513, 500)]
#[case::paged_default(Some(4096), 4000, 513, 4096)]
#[case::paged_aligned(Some(4096), 4096, 513, 4096)]
fn single_sector_request_exceeding_sector_size_falls_back_to_ordinary_placement(
    #[case] page: Option<u64>,
    #[case] start: u64,
    #[case] size: u64,
    #[case] expected: u64,
) {
    let page_size = page.map(|p| FileSpacePageSize::try_from(p).unwrap());
    let base = BaseAddress::new(100);
    let req = request(size, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    assert!(!req.is_single_sector());
    assert!(size > PHYSICAL_SECTOR_SIZE);
    let placement = req
        .place_after(RelativeAddress::new(start), page_size)
        .unwrap();
    assert_eq!(placement.extent(), extent(expected, size));
}

#[rstest]
#[case::page_512_zero_base(512, 0, 100, 412, 100, true)]
#[case::page_512_zero_base_advances_page(512, 0, 100, 413, 512, true)]
#[case::page_4096_zero_base(4096, 0, 500, 100, 512, true)]
#[case::page_8192_unaligned_base(8192, 100, 0, 512, 412, true)]
#[case::page_4096_unaligned_base_at_page_start(4096, 100, 4096, 512, 4508, true)]
#[case::page_700_unaligned_base_same_page(700, 37, 400, 200, 475, true)]
#[case::page_1000_unaligned_base_next_page(1000, 37, 1000, 512, 2011, true)]
#[case::page_600_zero_base_fits_first_page(600, 0, 0, 512, 0, true)]
#[case::page_600_zero_base_bounded_fallback(600, 0, 600, 512, 600, false)]
#[case::page_512_unaligned_base_impossible_fallback(512, 100, 0, 450, 0, false)]
#[case::page_512_unaligned_base_fits_tail_piece(512, 100, 400, 100, 412, true)]
#[case::page_512_unaligned_base_advances_to_next_page_head(512, 100, 400, 101, 512, true)]
fn single_sector_place_after_composes_with_page_size_and_caps_search(
    #[case] page: u64,
    #[case] base: u64,
    #[case] start: u64,
    #[case] size: u64,
    #[case] expected: u64,
    #[case] expects_single_sector: bool,
) {
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let base_addr = BaseAddress::new(base);
    let req = request(size, PageType::Meta)
        .for_block()
        .within_physical_sector(base_addr);
    let placement = req
        .place_after(RelativeAddress::new(start), Some(page_size))
        .unwrap();
    assert_eq!(placement.extent(), extent(expected, size));
    assert_eq!(expected / page, (expected + size - 1) / page);
    let physical = FileRange::from_relative(base_addr, placement.extent().start(), size).unwrap();
    assert_eq!(
        physical.within_single_physical_sector(),
        expects_single_sector
    );
}

#[test]
fn within_physical_sector_implies_block_geometry_and_preserves_phase_across_for_block() {
    let base = BaseAddress::new(100);
    let direct = request(200, PageType::Meta).within_physical_sector(base);
    assert!(direct.is_block());
    assert!(direct.is_single_sector());
    assert_eq!(direct.for_block(), direct);
    assert_eq!(
        request(200, PageType::Meta)
            .for_block()
            .within_physical_sector(base),
        direct
    );
    let placement = direct
        .place_after(RelativeAddress::new(4000), Some(FileSpacePageSize::DEFAULT))
        .unwrap();
    assert_eq!(placement.extent(), extent(4096, 200));
    assert!(
        FileRange::from_relative(base, placement.extent().start(), 200)
            .unwrap()
            .within_single_physical_sector()
    );

    let oversized = request(600, PageType::Meta).within_physical_sector(base);
    assert!(oversized.is_block());
    assert!(!oversized.is_single_sector());
    let oversized_placement = oversized
        .place_after(RelativeAddress::new(4000), Some(FileSpacePageSize::DEFAULT))
        .unwrap();
    assert_eq!(oversized_placement.extent(), extent(4096, 600));
}

#[test]
fn flat_eof_placement_aligns_to_sector_and_accounts_for_gap_with_threshold() {
    let base = BaseAddress::new(100);
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(64),
        FileSpacePageSize::DEFAULT,
    );
    let req = request(200, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let first = space
        .plan_eof_placement(RelativeAddress::new(300), req)
        .unwrap();
    assert_eq!(first.extent(), extent(412, 200));
    assert_eq!(first.transition(), None);
    assert_eq!(first.alignment_gap(), Some(extent(300, 112)));
    assert!(
        FileRange::from_relative(base, first.extent().start(), first.extent().len().get())
            .unwrap()
            .within_single_physical_sector()
    );
    space.record_eof_placement(first).unwrap();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(300, 112)]
    );

    let sub_threshold_req = request(200, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let second = space
        .plan_eof_placement(RelativeAddress::new(900), sub_threshold_req)
        .unwrap();
    assert_eq!(second.extent(), extent(924, 200));
    assert_eq!(second.alignment_gap(), Some(extent(900, 24)));
    space.record_eof_placement(second).unwrap();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(300, 112)]
    );
}

#[test]
fn paged_eof_placement_separates_old_tail_type_from_new_page_alignment_gap() {
    let base = BaseAddress::new(37);
    let page_size = FileSpacePageSize::try_from(1000).unwrap();
    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page_size);
    space
        .record_transition(PageType::Raw, PageTransition::Unchanged)
        .unwrap();

    let req = request(512, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let eof = space
        .plan_eof_placement(RelativeAddress::new(500), req)
        .unwrap();
    assert_eq!(eof.extent(), extent(2011, 512));
    assert_eq!(
        eof.transition(),
        Some(PageTransition::Pad {
            extent: extent(500, 500),
            track_as: Some(PageType::Raw),
        })
    );
    assert_eq!(eof.alignment_gap(), Some(extent(1000, 1011)));
    assert!(
        FileRange::from_relative(base, eof.extent().start(), eof.extent().len().get())
            .unwrap()
            .within_single_physical_sector()
    );
    space.record_eof_placement(eof).unwrap();
    assert_eq!(space.paged_tail_type(), Some(Some(PageType::Meta)));
    assert_eq!(
        space
            .retained_extents()
            .map(|entry| (entry.extent(), entry.kind()))
            .collect::<Vec<_>>(),
        [
            (extent(1000, 1011), RetainedKind::Padding(PageType::Meta)),
            (extent(500, 500), RetainedKind::Padding(PageType::Raw)),
        ]
    );

    let (post, released_eoa) = space
        .paged_post_free(RelativeAddress::new(3000), [], [])
        .unwrap()
        .unwrap();
    assert_eq!(released_eoa, RelativeAddress::new(3000));
    let sections = post.sections().unwrap();
    assert_eq!(sections.metadata(), [extent(2000, 11)]);
    assert_eq!(sections.raw(), [extent(500, 1500)]);
    let managers = ManagerSections::paged(&sections, page_size).unwrap();
    assert_eq!(managers.len(), 3);
    assert_eq!(managers[0].kind(), ManagerKind::PagedSmallMetadata);
    assert_eq!(managers[0].sections(), [extent(2000, 11)]);
    assert_eq!(managers[1].kind(), ManagerKind::PagedSmallRaw);
    assert_eq!(managers[1].sections(), [extent(500, 500)]);
    assert_eq!(managers[2].kind(), ManagerKind::PagedLargeGeneric);
    assert_eq!(managers[2].sections(), [extent(1000, 1000)]);
}

#[rstest]
#[case::zero_base_splits_both_edges(0, 480, 200, 100, Some(512), &[(480, 32), (612, 68)])]
#[case::unaligned_base_fits_without_split(100, 300, 200, 100, Some(300), &[(400, 100)])]
#[case::unaligned_base_splits_at_physical_boundary(100, 350, 200, 100, Some(412), &[(350, 62), (512, 38)])]
#[case::userblock_plus_37_splits_at_475(512 + 37, 450, 100, 64, Some(475), &[(450, 25), (539, 11)])]
#[case::straddling_extent_too_small_on_both_sides(0, 460, 100, 60, None, &[(460, 100)])]
#[case::oversized_falls_back_to_ordinary_flat(100, 350, 600, 513, Some(350), &[(863, 87)])]
fn flat_single_sector_reservations_split_remainders_and_respect_base_phase(
    #[case] base: u64,
    #[case] start: u64,
    #[case] available: u64,
    #[case] size: u64,
    #[case] expected: Option<u64>,
    #[case] remaining: &[(u64, u64)],
    #[values(1, 4)] count: usize,
) {
    let base_addr = BaseAddress::new(base);
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(128),
        FileSpacePageSize::DEFAULT,
        [(None, extent(start, available)), (None, extent(10_000, 10))],
    )
    .unwrap();
    let req = request(size, PageType::Meta)
        .for_block()
        .within_physical_sector(base_addr);
    let mut batch = space.reservation_batch(count);
    let reserved = batch.reserve(req);
    assert_eq!(
        reserved.as_ref().map(ReusableReservation::extent),
        expected.map(|addr| extent(addr, size))
    );
    if let Some(reserved) = reserved
        && size <= PHYSICAL_SECTOR_SIZE
    {
        let physical = FileRange::from_relative(
            base_addr,
            reserved.extent().start(),
            reserved.extent().len().get(),
        )
        .unwrap();
        assert!(physical.within_single_physical_sector());
    }
    batch.finish();
    let mut expected_sections: Vec<_> = remaining
        .iter()
        .map(|&(addr, len)| extent(addr, len))
        .collect();
    expected_sections.push(extent(10_000, 10));
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        expected_sections
    );
    assert_eq!(
        space.reusable_bytes().unwrap(),
        ByteLength::new(available + 10 - expected.map_or(0, |_| size))
    );
}

#[rstest]
#[case::scalar(1)]
#[case::indexed(4)]
fn paged_single_sector_cross_type_claim_splits_both_edges_under_unaligned_base(
    #[case] count: usize,
    #[values(4096, 8192)] page: u64,
) {
    let base = BaseAddress::new(100);
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page_size,
        [(Some(ManagerKind::PagedSmallRaw), extent(page, page))],
    )
    .unwrap();
    let req = request(512, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let mut batch = space.reservation_batch(count);
    let reserved = batch.reserve(req).unwrap();
    assert_eq!(reserved.extent(), extent(page + 412, 512));
    assert!(
        FileRange::from_relative(base, reserved.extent().start(), 512)
            .unwrap()
            .within_single_physical_sector()
    );
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [
            (extent(page, 412), FreeClass::Page(PageType::Meta)),
            (
                extent(page + 924, page - 924),
                FreeClass::Page(PageType::Meta),
            ),
        ]
    );
    assert_eq!(space.reusable_bytes().unwrap(), ByteLength::new(page - 512));
}

#[rstest]
#[case::scalar(1)]
#[case::indexed(4)]
fn paged_non_multiple_page_claims_only_a_page_with_a_sector_slot(#[case] count: usize) {
    let base = BaseAddress::new(37);
    let page_size = FileSpacePageSize::try_from(1000).unwrap();
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page_size,
        [(Some(ManagerKind::PagedSmallRaw), extent(1000, 2000))],
    )
    .unwrap();
    let req = request(512, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let mut batch = space.reservation_batch(count);
    let reserved = batch.reserve(req).unwrap();
    assert_eq!(reserved.extent(), extent(2011, 512));
    assert!(
        FileRange::from_relative(base, reserved.extent().start(), 512)
            .unwrap()
            .within_single_physical_sector()
    );
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [
            (extent(1000, 1000), FreeClass::Page(PageType::Raw)),
            (extent(2000, 11), FreeClass::Page(PageType::Meta)),
            (extent(2523, 477), FreeClass::Page(PageType::Meta)),
        ]
    );
}

#[rstest]
#[case::scalar(1)]
#[case::indexed(4)]
fn paged_impossible_512_byte_page_phase_falls_back_to_page_aligned_reuse(#[case] count: usize) {
    let base = BaseAddress::new(100);
    let page_size = FileSpacePageSize::MIN;
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page_size,
        [(Some(ManagerKind::PagedSmallMetadata), extent(512, 512))],
    )
    .unwrap();
    let req = request(450, PageType::Meta)
        .for_block()
        .within_physical_sector(base);
    let mut batch = space.reservation_batch(count);
    let reserved = batch.reserve(req).unwrap();
    assert_eq!(reserved.extent(), extent(512, 450));
    batch.finish();
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        [(extent(962, 62), FreeClass::Page(PageType::Meta))]
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/sector_reservations.txt"
        )))),
        ..ProptestConfig::with_cases(64)
    })]

    #[test]
    fn single_sector_indexed_batch_matches_scalar_across_strategies_and_bases(
        initial in prop::collection::vec((0u64..1024, 1u64..4096, any::<bool>()), 0..20),
        requests in prop::collection::vec((1u64..700, any::<bool>(), any::<bool>(), any::<bool>()), 0..48),
        paged in any::<bool>(),
        page_choice in 0usize..5,
        base_offset in 0u64..1024,
    ) {
        let page_sizes = [512, 600, 700, 1000, 4096];
        let page = page_sizes[page_choice];
        let page_size = FileSpacePageSize::try_from(page).unwrap();
        let strategy = if paged { FileSpaceStrategy::Page } else { FileSpaceStrategy::FsmAggr };
        let base = BaseAddress::new(base_offset);
        let stride = page.max(2048) * 3;
        let entries: Vec<_> = initial.iter().enumerate().map(|(i, &(offset, length, metadata))| {
            (
                Some(if metadata { ManagerKind::PagedSmallMetadata } else { ManagerKind::PagedSmallRaw }),
                extent(stride + u64::try_from(i).unwrap() * stride + offset, length),
            )
        }).collect();
        let mut scalar = SessionSpace::from_persisted(Some(strategy), ByteLength::new(1), page_size, entries.iter().copied()).unwrap();
        let mut indexed = SessionSpace::from_persisted(Some(strategy), ByteLength::new(1), page_size, entries).unwrap();
        let mut batch = indexed.reservation_batch(requests.len().max(2));
        for (size, metadata, block, sector) in requests {
            let mut req = request(size, if metadata { PageType::Meta } else { PageType::Raw });
            if block {
                req = req.for_block();
            }
            if sector {
                req = req.within_physical_sector(base);
            }
            let expected = scalar.reservation_batch(1).reserve(req).map(|a| a.extent());
            let actual = batch.reserve(req).map(|a| a.extent());
            prop_assert_eq!(actual, expected);
            if let Some(alloc) = actual {
                if paged && req.is_block() {
                    let offset = alloc.start().get() % page;
                    if size < page {
                        prop_assert!(offset + size <= page);
                    } else {
                        prop_assert_eq!(offset, 0);
                    }
                }
                if sector && size <= PHYSICAL_SECTOR_SIZE {
                    let phase = base_offset % PHYSICAL_SECTOR_SIZE;
                    let impossible_512 = paged
                        && page == PHYSICAL_SECTOR_SIZE
                        && phase != 0
                        && size > phase.max(PHYSICAL_SECTOR_SIZE - phase);
                    if !impossible_512 {
                        let physical = FileRange::from_relative(base, alloc.start(), size).unwrap();
                        prop_assert!(physical.within_single_physical_sector());
                    }
                }
            }
        }
        batch.finish();
        prop_assert_eq!(
            indexed.admitted_snapshot().sections().collect::<Vec<_>>(),
            scalar.admitted_snapshot().sections().collect::<Vec<_>>()
        );
        prop_assert_eq!(indexed.reusable_bytes().unwrap(), scalar.reusable_bytes().unwrap());
    }
}

#[rstest]
#[case::aligned_cursor_mismatched_tail(
    4096,
    4096,
    None,
    Some(PageType::Raw),
    64,
    4096,
    PageTransition::Unchanged,
    None
)]
#[case::mid_page_mismatched_tail(
    4196,
    4096,
    None,
    Some(PageType::Raw),
    64,
    8192,
    PageTransition::Pad {
        extent: extent(4196, 3996),
        track_as: Some(PageType::Raw),
    },
    None
)]
#[case::mid_page_matching_tail_same_page(
    4196,
    4096,
    None,
    Some(PageType::Meta),
    64,
    4196,
    PageTransition::Unchanged,
    None
)]
#[case::aligned_cursor_advances_page_for_sector_phase(
    600,
    600,
    Some(262),
    Some(PageType::Raw),
    512,
    1274,
    PageTransition::Unchanged,
    Some((600, 674))
)]
fn paged_eof_placement_handles_page_boundaries_tail_types_and_sector_gaps(
    #[case] cursor: u64,
    #[case] page: u64,
    #[case] base: Option<u64>,
    #[case] tail_type: Option<PageType>,
    #[case] size: u64,
    #[case] expected_start: u64,
    #[case] expected_transition: PageTransition,
    #[case] expected_gap: Option<(u64, u64)>,
) {
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let mut req = request(size, PageType::Meta).for_block();
    if let Some(base) = base {
        req = req.within_physical_sector(BaseAddress::new(base));
    }
    let placement = req
        .place_at_eof(RelativeAddress::new(cursor), Some(page_size), tail_type)
        .unwrap();
    assert_eq!(placement.extent(), extent(expected_start, size));
    assert_eq!(placement.transition(), Some(expected_transition));
    assert_eq!(
        placement.alignment_gap(),
        expected_gap.map(|(start, len)| extent(start, len))
    );
}

#[rstest]
#[case::disabled(FileSpaceStrategy::None, false)]
#[case::flat(FileSpaceStrategy::FsmAggr, true)]
#[case::paged(FileSpaceStrategy::Page, false)]
fn scalar_batch_release_aggregate_admits_only_for_flat_sessions(
    #[case] strategy: FileSpaceStrategy,
    #[case] expected: bool,
) {
    let mut space = SessionSpace::from_strategy(
        Some(strategy),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let spare = extent(4096, 128);
    let mut batch = space.reservation_batch(1);
    assert_eq!(
        batch
            .release_aggregate(RelativeAddress::new(8192), spare)
            .unwrap(),
        expected
    );
    batch.finish();
    let expected_sections = if expected { vec![spare] } else { Vec::new() };
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        expected_sections
    );
    assert!(space.retained_extents().next().is_none());
}

#[test]
fn indexed_batch_rebuilds_sector_index_when_base_phase_changes() {
    let mut space = flat(&[(0, 512), (1436, 512), (3000, 10)]);
    let mut batch = space.reservation_batch(2);
    let zero_phase = request(512, PageType::Meta).within_physical_sector(BaseAddress::ZERO);
    let shifted_phase = request(512, PageType::Meta).within_physical_sector(BaseAddress::new(100));
    assert_eq!(batch.reserve(zero_phase).unwrap().extent(), extent(0, 512));
    assert_eq!(
        batch.reserve(shifted_phase).unwrap().extent(),
        extent(1436, 512)
    );
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(3000, 10)]
    );
}

#[test]
fn indexed_paged_block_batch_uses_large_index_for_exact_page_size_request() {
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedLargeGeneric), extent(4096, 8192)),
            (Some(ManagerKind::PagedLargeGeneric), extent(16384, 4096)),
        ],
    )
    .unwrap();
    let mut batch = space.reservation_batch(2);
    let reserved = batch
        .reserve(request(4096, PageType::Raw).for_block())
        .unwrap();
    assert_eq!(reserved.extent(), extent(16384, 4096));
    batch.finish();
    assert_eq!(
        space.reusable_sections().collect::<Vec<_>>(),
        [extent(4096, 8192)]
    );
}

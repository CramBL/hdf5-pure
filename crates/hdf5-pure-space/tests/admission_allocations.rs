//! Allocation bounds for returning fragmented free space.

#![cfg(test)]
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use core::hint::black_box;
use core::mem::size_of;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::{FileSpacePageSize, FileSpaceStrategy, RelativeAddress};
use hdf5_pure_space::__private as free_space;
use hdf5_pure_space::__private::{
    Extent, FreeClass, FreeList, ManagerKind, ManagerSections, PageTransition, PageType,
    PagedPostFree, SessionSpace, TrackedSpace as _,
};
use rstest::rstest;
use test_util::allocation::{Measured, measure};

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

const PAGE: u64 = FileSpacePageSize::DEFAULT.get();
const RAW: FreeClass = FreeClass::Page(PageType::Raw);

#[rstest]
#[case::sorted(64, false)]
#[case::large(1_024, false)]
#[case::reversed(1_024, true)]
fn flat_return_allocations_scale_with_fragmented_extents(
    #[case] count: u64,
    #[case] reverse: bool,
) {
    let FragmentedReturns {
        tracked,
        mut returned,
        expected,
    } = fragmented_returns(count, 8);
    if reverse {
        returned.reverse();
    }
    let mut list = FreeList::from_sorted(tracked).unwrap();
    let region = format!("flat_fragmented_{count}_{reverse}");
    let limit = 2_048 + 176 * count;
    let (dropped, usage) = measure(&region, || {
        list.release_each(
            ByteLength::new(16),
            returned.iter().map(|&extent| (extent, ())),
        )
        .unwrap()
    });
    assert!(dropped.is_empty());
    assert_eq!(list.extents(), expected);
    assert_eq!(list.total_bytes(), total(&expected));
    assert_allocations(usage, expected.len(), limit, 48);
    if count == 1_024 && !reverse {
        assert_rebuilding_pending_exceeds_bounds(&region, &returned, limit, 48);
    }
}

#[rstest]
#[case::sorted(32, false)]
#[case::large(1_024, false)]
#[case::reversed(1_024, true)]
fn page_return_allocations_scale_with_fragmented_extents(
    #[case] count: u64,
    #[case] reverse: bool,
) {
    let FragmentedReturns {
        tracked,
        mut returned,
        expected,
    } = fragmented_returns(count, PAGE);
    if reverse {
        returned.reverse();
    }
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(3 * PAGE),
        FileSpacePageSize::DEFAULT,
        tracked
            .iter()
            .map(|&extent| (Some(ManagerKind::PagedLargeGeneric), extent)),
    )
    .unwrap();
    let eoa = RelativeAddress::new((2 * count + 6) * PAGE);
    let region = format!("paged_fragmented_{count}_{reverse}");
    let limit = 4_096 + 512 * count;
    let (result, usage) = measure(&region, || {
        space
            .paged_post_free(eoa, returned.iter().map(|&extent| (extent, RAW)), [])
            .unwrap()
    });
    assert_page_sections(result, eoa, &expected);
    assert_allocations(usage, expected.len(), limit, 72 + count / 8);
    if count == 1_024 && !reverse {
        assert_rebuilding_pending_exceeds_bounds(&region, &returned, limit, 72 + count / 8);
    }
}

#[rstest]
#[case::one_page(1)]
#[case::billion_pages(1_000_000_000)]
fn whole_page_returns_do_not_allocate_by_page_count(#[case] pages: u64) {
    let space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let run = extent(PAGE, pages * PAGE);
    let isolated = extent((pages + 3) * PAGE, PAGE);
    let eoa = RelativeAddress::new((pages + 10) * PAGE);
    let (result, usage) = measure(&format!("paged_run_{pages}"), || {
        space
            .paged_post_free(eoa, [(run, PageType::Meta.into()), (isolated, RAW)], [])
            .unwrap()
    });
    assert_page_sections(result, eoa, &[run, isolated]);
    assert_allocations(usage, 2, 4_096, 24);
}

#[rstest]
#[case::single_record_freed(false)]
#[case::small_record_freed_batch(true)]
fn paged_in_place_frees_do_not_allocate_by_tracked_section_count(#[case] batch: bool) {
    let section_count = 3_840u64;
    let tracked: Vec<_> = (0..section_count)
        .map(|index| extent((index * 2 + 1) * PAGE + 64, 256))
        .collect();
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        tracked
            .iter()
            .map(|&extent| (Some(ManagerKind::PagedSmallRaw), extent)),
    )
    .unwrap();
    let eoa = RelativeAddress::new((section_count * 2 + 20) * PAGE);
    let freed_one = extent((section_count * 2 + 4) * PAGE + 64, 128);
    let freed_two = extent((section_count * 2 + 6) * PAGE + 64, 128);
    let freed_three = extent((section_count * 2 + 8) * PAGE + 64, 128);
    let list_copy_bytes = (tracked.len() * size_of::<Extent>()) as u64;
    let ((), usage) = measure(&format!("paged_in_place_free_{batch}"), || {
        if batch {
            space
                .record_freed_batch(
                    eoa,
                    [
                        (freed_one, PageType::Meta.into()),
                        (freed_two, RAW),
                        (freed_three, PageType::Meta.into()),
                    ],
                )
                .unwrap();
        } else {
            space
                .record_freed(eoa, freed_one, PageType::Meta.into())
                .unwrap();
        }
    });
    assert!(usage.bytes < list_copy_bytes / 16, "{usage}");
    assert!(usage.blocks <= 8, "{usage}");
    let sections = space.paged_sections().unwrap().unwrap();
    if batch {
        assert_eq!(sections.metadata(), [freed_one, freed_three]);
        assert_eq!(sections.raw().len(), tracked.len() + 1);
        assert_eq!(sections.raw().last(), Some(&freed_two));
    } else {
        assert_eq!(sections.metadata(), [freed_one]);
        assert_eq!(sections.raw(), tracked);
    }
}

#[test]
fn paged_small_batch_with_multiple_pending_pads_does_not_allocate_by_tracked_section_count() {
    let section_count = 3_840u64;
    let tracked: Vec<_> = (0..section_count)
        .map(|index| extent((index * 2 + 1) * PAGE + 64, 256))
        .collect();
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        tracked
            .iter()
            .map(|&extent| (Some(ManagerKind::PagedSmallRaw), extent)),
    )
    .unwrap();
    let base_page = section_count * 2 + 4;
    let meta_pads = [
        extent(base_page * PAGE + 128, 256),
        extent((base_page + 2) * PAGE + 128, 256),
        extent((base_page + 4) * PAGE + 128, 256),
    ];
    let raw_pads = [
        extent((base_page + 6) * PAGE + 128, 256),
        extent((base_page + 8) * PAGE + 128, 256),
    ];
    for pad in meta_pads {
        space
            .record_page_padding(PageTransition::Pad {
                extent: pad,
                track_as: Some(PageType::Meta),
            })
            .unwrap();
    }
    for pad in raw_pads {
        space
            .record_page_padding(PageTransition::Pad {
                extent: pad,
                track_as: Some(PageType::Raw),
            })
            .unwrap();
    }
    let freed_meta = [
        extent((base_page + 10) * PAGE + 64, 128),
        extent((base_page + 12) * PAGE + 64, 128),
        extent((base_page + 14) * PAGE + 64, 128),
        extent((base_page + 16) * PAGE + 64, 128),
    ];
    let freed_raw = [
        extent((base_page + 18) * PAGE + 64, 128),
        extent((base_page + 20) * PAGE + 64, 128),
        extent((base_page + 22) * PAGE + 64, 128),
        extent((base_page + 24) * PAGE + 64, 128),
    ];
    let eoa = RelativeAddress::new((base_page + 30) * PAGE);
    let list_copy_bytes = (tracked.len() * size_of::<Extent>()) as u64;
    let batch = [
        (freed_meta[0], PageType::Meta.into()),
        (freed_raw[0], RAW),
        (freed_meta[1], PageType::Meta.into()),
        (freed_raw[1], RAW),
        (freed_meta[2], PageType::Meta.into()),
        (freed_raw[2], RAW),
        (freed_meta[3], PageType::Meta.into()),
        (freed_raw[3], RAW),
    ];
    let ((), usage) = measure("paged_in_place_multi_pad_small_batch", || {
        space.record_freed_batch(eoa, batch).unwrap();
    });
    assert!(usage.bytes < list_copy_bytes / 16, "{usage}");
    assert!(usage.blocks <= 8, "{usage}");
    assert_eq!(space.pending_padding(PageType::Meta), Some([].as_slice()));
    assert_eq!(space.pending_padding(PageType::Raw), Some([].as_slice()));
    let sections = space.paged_sections().unwrap().unwrap();
    let expected_meta: Vec<_> = meta_pads.into_iter().chain(freed_meta).collect();
    let expected_raw_tail: Vec<_> = raw_pads.into_iter().chain(freed_raw).collect();
    assert_eq!(sections.metadata(), expected_meta);
    assert_eq!(
        sections.raw().len(),
        tracked.len() + expected_raw_tail.len()
    );
    assert_eq!(
        &sections.raw()[tracked.len()..],
        expected_raw_tail.as_slice()
    );
}

#[test]
fn paged_tail_retention_check_and_unfit_reusable_tail_allocate_nothing() {
    let section_count = 3_840u64;
    let tracked: Vec<_> = (0..section_count)
        .map(|index| extent((index * 2 + 1) * PAGE + 64, 256))
        .collect();
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        tracked
            .iter()
            .map(|&extent| (Some(ManagerKind::PagedSmallRaw), extent)),
    )
    .unwrap();
    let eoa = RelativeAddress::new((section_count * 2 + 20) * PAGE);
    let (retains, screen_usage) = measure("paged_tail_retention_check", || {
        space.paged_tail_retains_admitted_sections(eoa, &[], &[])
    });
    assert!(retains);
    assert_eq!(screen_usage.blocks, 0, "{screen_usage}");
    assert_eq!(screen_usage.bytes, 0, "{screen_usage}");

    let (tail, tail_usage) = measure("paged_unfit_reusable_tail", || {
        space
            .plan_paged_tail(eoa, &[], &[], ByteLength::new(1_024), false)
            .unwrap()
    });
    assert!(tail.is_none());
    assert_eq!(tail_usage.blocks, 0, "{tail_usage}");
    assert_eq!(tail_usage.bytes, 0, "{tail_usage}");

    let (block_tail, block_usage) = measure("paged_unfit_reusable_block_tail", || {
        space
            .plan_paged_block_tail(eoa, &[], &[], NonZeroByteLength::new(1_024).unwrap())
            .unwrap()
    });
    assert!(block_tail.is_none());
    assert_eq!(block_usage.blocks, 0, "{block_usage}");
    assert_eq!(block_usage.bytes, 0, "{block_usage}");
}

#[test]
fn paged_small_metadata_padding_does_not_allocate_by_tracked_section_count() {
    let section_count = 3_840u64;
    let tracked: Vec<_> = (0..section_count)
        .map(|index| extent((index * 2 + 1) * PAGE + 64, 256))
        .collect();
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        tracked
            .iter()
            .map(|&extent| (Some(ManagerKind::PagedSmallMetadata), extent)),
    )
    .unwrap();
    let eoa = RelativeAddress::new((section_count * 2 + 20) * PAGE);
    let tail = space
        .plan_paged_append(eoa, &[], &[])
        .unwrap()
        .reserve(ByteLength::new(2 * PAGE + 256))
        .unwrap();
    let gap = extent(eoa.get() + 256, 64);
    let ((updated, promoted), usage) = measure("paged_small_metadata_padding", || {
        tail.with_metadata_padding(&[gap]).unwrap()
    });
    assert!(!promoted);
    assert_eq!(
        updated.post.sections().unwrap().metadata()[tracked.len()],
        gap
    );
    assert_eq!(usage.bytes, 0, "{usage}");
    assert_eq!(usage.blocks, 0, "{usage}");
}

#[test]
fn paged_single_kind_metadata_extraction_does_not_allocate_by_raw_section_count() {
    let raw_count = 3_840u64;
    let mut persisted: Vec<_> = (0..raw_count)
        .map(|index| {
            (
                Some(ManagerKind::PagedSmallRaw),
                extent((index * 2 + 1) * PAGE + 64, 256),
            )
        })
        .collect();
    let meta_extent = extent((raw_count * 2 + 4) * PAGE + 64, 128);
    persisted.push((Some(ManagerKind::PagedSmallMetadata), meta_extent));
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        persisted,
    )
    .unwrap();
    let snapshot = space.admitted_snapshot();
    let (metadata, usage) = measure("paged_for_kind_metadata", || {
        ManagerSections::for_kind(snapshot, ManagerKind::PagedSmallMetadata)
            .unwrap()
            .unwrap()
    });
    assert_eq!(metadata.kind(), ManagerKind::PagedSmallMetadata);
    assert_eq!(metadata.sections(), [meta_extent]);
    assert!(usage.bytes <= 256, "{usage}");
    assert!(usage.blocks <= 2, "{usage}");
}

#[rstest]
#[case::trailing_run(true)]
#[case::live_gap_at_eof(false)]
fn trailing_run_start_allocates_nothing_across_large_free_lists(#[case] reaches_eof: bool) {
    let per_list = 960u64;
    let mut lists = [(); 4].map(|()| FreeList::new());
    for index in 0..per_list {
        for (list_index, list) in (0u64..).zip(&mut lists) {
            let slot = index * 4 + list_index;
            list.free(extent((slot * 2 + 1) * PAGE, 256));
        }
    }
    let tail_start = (per_list * 8 + 4) * PAGE;
    for round in 0..2u64 {
        for (list_index, list) in (0u64..).zip(&mut lists) {
            let step = round * 4 + list_index;
            list.free(extent(tail_start + step * PAGE, PAGE));
        }
    }
    let tail_end = tail_start + 8 * PAGE;
    let (eof, expected) = if reaches_eof {
        (
            RelativeAddress::new(tail_end),
            RelativeAddress::new(tail_start),
        )
    } else {
        (
            RelativeAddress::new(tail_end + PAGE),
            RelativeAddress::new(tail_end + PAGE),
        )
    };
    let (start, usage) = measure(&format!("trailing_run_start_{reaches_eof}"), || {
        free_space::trailing_run_start([&lists[0], &lists[1], &lists[2], &lists[3]], eof)
    });
    assert_eq!(start, expected);
    assert_eq!(usage.blocks, 0, "{usage}");
    assert_eq!(usage.bytes, 0, "{usage}");
}

struct FragmentedReturns {
    tracked: Vec<Extent>,
    returned: Vec<Extent>,
    expected: Vec<Extent>,
}

fn fragmented_returns(count: u64, size: u64) -> FragmentedReturns {
    let seed = (count + 1) * size;
    let tracked: Vec<_> = core::iter::once(extent(seed, size))
        .chain((0..count / 2).map(|index| extent(seed + (3 + 2 * index) * size, size)))
        .collect();
    let returned = (1..=count)
        .map(|index| extent(index * size, size))
        .collect();
    let mut expected = tracked.clone();
    expected[0] = extent(size, (count + 1) * size);
    FragmentedReturns {
        tracked,
        returned,
        expected,
    }
}

fn assert_page_sections(
    result: Option<(PagedPostFree, RelativeAddress)>,
    eoa: RelativeAddress,
    expected: &[Extent],
) {
    let (post, result_eoa) = result.unwrap();
    assert_eq!(result_eoa, eoa);
    let sections = post.sections().unwrap();
    assert!(sections.metadata().is_empty());
    assert_eq!(sections.raw(), expected);
    assert!(sections.unclassified().is_empty());
    assert_eq!(
        post.admitted_snapshot().reusable_bytes().unwrap(),
        total(expected)
    );
}

fn assert_allocations(usage: Measured, retained_extents: usize, byte_limit: u64, count_limit: u64) {
    let output_bytes = (retained_extents * size_of::<Extent>()) as u64;
    assert!(usage.live_bytes >= output_bytes, "{usage}");
    assert!(usage.bytes <= byte_limit, "{usage}");
    assert!(usage.blocks <= count_limit, "{usage}");
}

fn assert_rebuilding_pending_exceeds_bounds(
    region: &str,
    returned: &[Extent],
    byte_limit: u64,
    count_limit: u64,
) {
    // A low-to-high scan admits one high-end neighbor per pass in this fixture.
    let ((), usage) = measure(&format!("{region}_rebuild"), || {
        for pending in (1..=returned.len()).rev() {
            black_box(returned[..pending].to_vec());
        }
    });
    assert!(
        usage.bytes > byte_limit && usage.blocks > count_limit,
        "{usage}"
    );
}

fn total(extents: &[Extent]) -> ByteLength {
    ByteLength::new(extents.iter().map(|extent| extent.len().get()).sum())
}

fn extent(start: u64, len: u64) -> Extent {
    Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
}

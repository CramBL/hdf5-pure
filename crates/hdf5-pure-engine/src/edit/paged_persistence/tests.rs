use std::panic;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_space::__private::AdmittedFreeSnapshot;
use hdf5_pure_space::__private::FreeList;
use hdf5_pure_space::__private::{ManagerKind, ManagerSections, PageType};
use rstest::rstest;
use test_util::range;
use test_util::snapshot::text::{Report, Value};

use super::*;
use crate::edit::test_util as edit_test_util;
use crate::edit::test_util::decode_manager_sections;
use crate::file_space_info::{FileSpacePageSize, FileSpaceStrategy};
use crate::free_space_manager;

#[rstest]
#[case::empty(&[], &[], &[(100, 100)])]
#[case::whole(&[(100, 100)], &[(100, 100)], &[])]
#[case::middle(&[(120, 40)], &[(120, 40)], &[(100, 20), (160, 40)])]
#[case::adjacent(&[(100, 20), (120, 80)], &[(100, 20), (120, 80)], &[])]
#[case::unordered(&[(170, 30), (100, 20), (120, 30)], &[(100, 20), (120, 30), (170, 30)], &[(150, 20)])]
#[case::several_gaps(&[(170, 20), (120, 30)], &[(120, 30), (170, 20)], &[(100, 20), (150, 20), (190, 10)])]
fn partitions_preserve_complete_allocations_and_exact_gaps(
    #[case] allocations: &[(u64, u64)],
    #[case] expected_occupied: &[(u64, u64)],
    #[case] expected_gaps: &[(u64, u64)],
) {
    let reservation = extent(100, 100);
    let partition = ReservationPartition::new(
        reservation,
        allocations
            .iter()
            .map(|&(start, length)| extent(start, length)),
    )
    .unwrap();
    assert_eq!(partition.reservation, reservation);
    assert_eq!(
        partition.occupied,
        expected_occupied
            .iter()
            .map(|&(start, length)| extent(start, length))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        partition.gaps,
        expected_gaps
            .iter()
            .map(|&(start, length)| extent(start, length))
            .collect::<Vec<_>>()
    );
    let pieces = partition
        .occupied
        .iter()
        .chain(&partition.gaps)
        .map(|allocation| (allocation.start().get(), allocation.len().get()))
        .collect::<Vec<_>>();
    assert_eq!(range::covered_len(&pieces, &(100..200)), 100);
    assert_eq!(pieces.iter().map(|&(_, length)| length).sum::<u64>(), 100);
    if expected_gaps.is_empty() {
        let covered = partition.into_occupied().unwrap();
        assert_eq!(covered.reservation(), reservation);
        assert_eq!(covered.into_retirement(), [reservation]);
    } else {
        assert_eq!(
            partition.into_occupied().unwrap_err(),
            FormatError::Internal("a PAGE reservation has unoccupied bytes".into())
        );
    }
}

#[rstest]
#[case::before(&[(99, 10)], "a PAGE block is outside its reservation")]
#[case::after(&[(195, 6)], "a PAGE block is outside its reservation")]
#[case::enclosing(&[(99, 102)], "a PAGE block is outside its reservation")]
#[case::duplicate(&[(100, 20), (100, 20)], "PAGE block allocations overlap")]
#[case::overlap(&[(100, 51), (150, 50)], "PAGE block allocations overlap")]
#[case::nested(&[(100, 100), (120, 20)], "PAGE block allocations overlap")]
fn partition_construction_rejects_invalid_occupied_ranges(
    #[case] allocations: &[(u64, u64)],
    #[case] reason: &str,
) {
    let error = ReservationPartition::new(
        extent(100, 100),
        allocations
            .iter()
            .map(|&(start, length)| extent(start, length)),
    )
    .unwrap_err();
    assert_eq!(error, FormatError::Internal(reason.into()));
}

#[rstest]
#[case::wide(1 << 35, 1 << 33)]
#[case::maximum_end(u64::MAX - 100, 100)]
fn reservation_partitions_preserve_u64_geometry(#[case] start: u64, #[case] length: u64) {
    let reservation = extent(start, length);
    let partition = ReservationPartition::new(
        reservation,
        [extent(start, 20), extent(start + 40, length - 40)],
    )
    .unwrap();
    assert_eq!(partition.reservation, reservation);
    assert_eq!(
        partition.occupied,
        [extent(start, 20), extent(start + 40, length - 40)]
    );
    assert_eq!(partition.gaps, [extent(start + 20, 20)]);
}

#[test]
fn partitions_include_complete_manager_capacity() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let free = FreeList::from_sorted([extent(4096, 4096)]).unwrap();
    let projection = ManagerProjection::new(AdmittedFreeSnapshot::flat(&free), widths).unwrap();
    assert_eq!(projection.block_lengths().collect::<Vec<_>>(), [[82, 35]]);
    let managers = projection
        .place(|[header, list]| Ok([extent(1100, header), extent(1182, list + 32)]))
        .unwrap();
    assert_eq!(
        managers.allocations().collect::<Vec<_>>(),
        [extent(1100, 82), extent(1182, 67)]
    );
    let partition = ReservationPartition::new(
        extent(1000, 249),
        core::iter::once(extent(1000, 100)).chain(managers.allocations()),
    )
    .unwrap();
    assert_eq!(
        partition.occupied,
        [extent(1000, 100), extent(1100, 82), extent(1182, 67)]
    );
    assert!(partition.gaps.is_empty());
    assert_eq!(
        partition.into_occupied().unwrap().into_retirement(),
        [extent(1000, 249)]
    );
}

#[rstest]
#[case::extension_only(160, 0)]
#[case::with_manager(4096, 1)]
fn paged_plans_retain_one_fully_occupied_reservation(#[case] hole: u64, #[case] managers: usize) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), extent(4096, hole));
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(12288),
        &[],
        &[],
        160,
        FormatWidths::from_sizes(8, 8).unwrap(),
        true,
    )
    .unwrap()
    .unwrap();
    let reservation = plan.tail.allocation;
    assert!(!plan.tail.appended);
    assert_eq!(plan.coverage.reservation(), reservation);
    assert_eq!(plan.blocks.len(), managers);
    assert_eq!(plan.extension.first().unwrap().start(), reservation.start());
    let expected_free = plan.tail.post.admitted_snapshot().reusable_bytes().unwrap();
    assert_eq!(expected_free.get() + reservation.len().get(), hole);
    let (tail, extension, slots, blocks, coverage) = plan.into_parts();
    assert_eq!(tail.allocation, reservation);
    assert_eq!(extension.first().unwrap().start(), reservation.start());
    assert_eq!(blocks.len(), managers);
    if managers == 0 {
        assert_eq!(extension, [reservation]);
        assert!(
            slots.iter().all(
                |address| address.is_undefined(FormatWidths::from_sizes(8, 8).unwrap().offsets)
            )
        );
    } else {
        assert_eq!(slots[0], blocks[0].header_address);
        assert!(
            slots[1..].iter().all(
                |address| address.is_undefined(FormatWidths::from_sizes(8, 8).unwrap().offsets)
            )
        );
    }
    assert_eq!(coverage.into_retirement(), [reservation]);
    space.adopt_paged_post_free(tail.post, false, None);
    assert_eq!(
        space.admitted_snapshot().reusable_bytes().unwrap(),
        expected_free
    );
}

#[test]
fn exact_manager_sizes_can_oscillate_while_owned_capacity_terminates() {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let freed = [(
        Extent::new(RelativeAddress::new(100), ByteLength::new(3_801)).unwrap(),
        FreeClass::Page(PageType::Meta),
    )];
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let measure = |capacity| {
        let tail = space
            .plan_paged_tail(RelativeAddress::new(8_192), &freed, &[], capacity, true)
            .unwrap()
            .unwrap();
        let managers =
            ManagerSections::paged(&tail.post.sections().unwrap(), FileSpacePageSize::DEFAULT)
                .unwrap();
        160 + free_space_manager::manager_blocks_len(&managers, widths).unwrap()
    };
    assert_eq!(
        (measure(ByteLength::new(286)), measure(ByteLength::new(295))),
        (295, 286)
    );
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(8_192),
        &freed,
        &[],
        160,
        widths,
        false,
    )
    .unwrap()
    .unwrap();
    assert!(plan.tail.appended);
    assert_eq!(plan.tail.post.sections().unwrap().metadata().len(), 2);
    assert_complete_capacity(&plan, widths, 160);
    space.adopt_paged_post_free(plan.tail.post, true, None);
    assert_eq!(space.paged_sections().unwrap().unwrap().metadata().len(), 2);
}

#[test]
fn a_paged_tail_takes_exactly_the_space_it_fills() {
    for hole in 120..=600 {
        assert!(
            panic::catch_unwind(|| assert_tail_reuses_hole_from_470_bytes(hole)).is_ok(),
            "the paged tail over a hole of {hole} bytes fails its checks"
        );
    }
}

fn assert_tail_reuses_hole_from_470_bytes(hole: u64) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(0),
        FileSpacePageSize::DEFAULT,
    );
    space.seed_persisted(
        Some(ManagerKind::PagedSmallMetadata),
        Extent::new(RelativeAddress::new(4_096), ByteLength::new(hole)).unwrap(),
    );
    let before = space.paged_sections().unwrap().unwrap().metadata().to_vec();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(12_288),
        &[],
        &[],
        100,
        widths,
        true,
    )
    .unwrap();
    assert_eq!(space.paged_sections().unwrap().unwrap().metadata(), before);
    assert_eq!(plan.is_some(), hole >= 470);
    if let Some(plan) = plan {
        assert!(!plan.tail.appended);
        assert_eq!(plan.tail.allocation.start(), RelativeAddress::new(4_096));
        assert_complete_capacity(&plan, widths, 100);
        let sections = plan.tail.post.sections().unwrap();
        assert_eq!(
            plan.tail.allocation.len().get()
                + sections
                    .metadata()
                    .iter()
                    .map(|extent| extent.len().get())
                    .sum::<u64>(),
            hole
        );
        assert!(sections.raw().is_empty());
        assert!(sections.unclassified().is_empty());
        assert!(
            sections
                .metadata()
                .iter()
                .all(|extent| extent.start() >= plan.tail.allocation.end())
        );
    }
}

#[rstest]
#[case::small_hole(64, false)]
#[case::reusable(1_000, true)]
#[case::whole_page(4_096, true)]
fn pure_reuse_planning_keeps_all_capacity_owned(#[case] hole: u64, #[case] fits: bool) {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    space.seed_persisted(
        Some(ManagerKind::PagedSmallMetadata),
        Extent::new(RelativeAddress::new(4_096), ByteLength::new(hole)).unwrap(),
    );
    let before = space.paged_sections().unwrap().unwrap().metadata().to_vec();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(12_288),
        &[],
        &[],
        160,
        widths,
        true,
    )
    .unwrap();
    assert_eq!(plan.is_some(), fits);
    assert_eq!(space.paged_sections().unwrap().unwrap().metadata(), before);
    if let Some(plan) = plan {
        assert!(!plan.tail.appended);
        assert_complete_capacity(&plan, widths, 160);
        assert_eq!(plan.tail.allocation.start(), RelativeAddress::new(4_096));
    }
}

#[rstest]
#[case::one_byte_tail(160, 512)]
#[case::exact_capacity_fill(161, 512)]
#[case::large_page(160, 8_192)]
fn appended_capacity_preserves_even_the_smallest_known_tail(
    #[case] extension: u64,
    #[case] page: u64,
) {
    let page = FileSpacePageSize::try_from(page).unwrap();
    let space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(page.get() * 2),
        page,
    );
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(page.get() * 2),
        &[],
        &[],
        extension,
        widths,
        false,
    )
    .unwrap()
    .unwrap();
    assert_complete_capacity(&plan, widths, extension);
    let tail = plan.tail.post.sections().unwrap();
    assert_eq!(tail.metadata().len(), 1);
    assert_eq!(tail.metadata()[0].start(), plan.tail.allocation.end());
    assert_eq!(tail.metadata()[0].end(), plan.tail.final_eoa);
}

#[test]
fn an_exact_extension_reservation_can_publish_without_managers() {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    space.seed_persisted(
        Some(ManagerKind::PagedSmallMetadata),
        Extent::new(RelativeAddress::new(4_096), ByteLength::new(160)).unwrap(),
    );
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(8_192),
        &[],
        &[],
        160,
        widths,
        true,
    )
    .unwrap()
    .unwrap();
    assert!(plan.blocks.is_empty());
    assert_eq!(plan.tail.allocation.len(), ByteLength::new(160));
    assert!(
        plan.slots
            .iter()
            .all(|address| address.is_undefined(widths.offsets))
    );
}

#[test]
fn padded_managers_preserve_unclassified_generic_fragments() {
    let mut space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let fragment = Extent::new(RelativeAddress::new(5_694), ByteLength::new(450)).unwrap();
    space.seed_persisted(Some(ManagerKind::PagedLargeGeneric), fragment);
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(8_192),
        &[],
        &[],
        160,
        widths,
        false,
    )
    .unwrap()
    .unwrap();
    assert!(plan.tail.appended);
    assert_eq!(
        plan.tail.post.sections().unwrap().unclassified(),
        [fragment]
    );
    assert_complete_capacity(&plan, widths, 160);
}

#[rstest]
#[case::two_pages(2)]
#[case::hole(256)]
#[case::many_pages(1 << 32)]
fn compact_runs_keep_projection_and_capacity_independent_of_page_count(#[case] pages: u64) {
    let page = FileSpacePageSize::DEFAULT.get();
    let durable = extent(100, 2_048);
    let run = extent(4 * page, pages * page);
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedSmallMetadata), durable),
            (Some(ManagerKind::PagedLargeGeneric), run),
        ],
    )
    .unwrap();
    let before: Vec<_> = space.admitted_snapshot().sections().collect();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let eoa = RelativeAddress::new((pages + 5) * page);
    let admitted = ManagerProjection::new(space.admitted_snapshot(), widths)
        .unwrap()
        .into_plan(eoa)
        .unwrap();
    let admitted_end = admitted.end();
    let admitted = admitted
        .encode(admitted_end)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let (admitted_sections, admitted_bytes) = decode_manager_sections(&admitted, widths);
    let semantic = space.paged_tail_section_limit([]).unwrap();
    assert_eq!(semantic, 2);
    assert_eq!(admitted.len(), 2);
    assert_eq!(admitted_sections, [durable, run]);
    let records = extension_records(160);
    let header = ObjectHeaderAllocationGeometry::new(
        format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &records,
    )
    .unwrap();
    let plan = measure_manager_plan(
        &format!("compact_manager_plan_{pages}"),
        8 * 1024,
        4 * 1024,
        || {
            PagedPersistencePlan::new(&space, eoa, &[], &[], &header, true)
                .unwrap()
                .unwrap()
        },
    );
    assert!(!plan.tail.appended);
    assert_eq!(plan.tail.post.sections().unwrap().raw(), [run]);
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        before
    );
    assert_eq!(
        plan.tail
            .post
            .admitted_snapshot()
            .reusable_bytes()
            .unwrap()
            .get()
            + plan.tail.allocation.len().get(),
        durable.len().get() + run.len().get()
    );
    assert!(plan.tail.allocation.len() < ByteLength::new(page));
    assert_complete_capacity(&plan, widths, 160);
    let (reserved_sections, reserved_bytes) = assert_emitted_manager_sections(&plan, widths);
    assert_eq!((plan.blocks.len(), reserved_sections), (2, 2));
    let mut report = Report::new();
    report.table(
        "manager encoding",
        ["phase", "managers", "records", "encoded bytes"],
        [
            [
                Value::text("admitted"),
                Value::Number(admitted.len() as u64),
                Value::Number(admitted_sections.len() as u64),
                Value::Number(admitted_bytes),
            ],
            [
                Value::text("reserved"),
                Value::Number(plan.blocks.len() as u64),
                Value::Number(reserved_sections as u64),
                Value::Number(reserved_bytes),
            ],
        ],
    );
    report.metrics(
        "capacity contributions",
        "records",
        [
            ("semantic extents", semantic as u64),
            ("reservation effects", RESERVATION_SECTION_LIMIT as u64),
            ("total bound", (semantic + RESERVATION_SECTION_LIMIT) as u64),
        ],
    );
    report.metrics(
        "owned storage",
        "bytes",
        [
            ("extension encoding", 160),
            (
                "extension allocation",
                plan.extension
                    .iter()
                    .map(|allocation| allocation.len().get())
                    .sum::<u64>(),
            ),
            ("manager encoding", reserved_bytes),
            (
                "manager allocations",
                plan.tail.allocation.len().get()
                    - plan
                        .extension
                        .iter()
                        .map(|allocation| allocation.len().get())
                        .sum::<u64>(),
            ),
            ("complete reservation", plan.tail.allocation.len().get()),
        ],
    );
    insta::assert_snapshot!("compact_page_capacity", report.finish());
}

#[rstest]
#[case::metadata(Managers::Metadata, 1)]
#[case::all_managers(Managers::All, 8)]
#[case::raw_count_one_byte(Managers::All, 255)]
#[case::raw_count_two_bytes(Managers::All, 256)]
fn compact_capacity_contains_size_groups_and_reservation_effects(
    #[case] managers: Managers,
    #[case] count: u64,
    #[values(4, 8)] width: u8,
) {
    let page = FileSpacePageSize::DEFAULT.get();
    let mut sections = Vec::new();
    for index in 0..count {
        sections.push((
            Some(ManagerKind::PagedSmallMetadata),
            extent((2 * index + 1) * page + 128, index + 1),
        ));
        if matches!(managers, Managers::All) {
            sections.push((
                Some(ManagerKind::PagedSmallRaw),
                extent((2 * index + 2) * page + 128, index + 1),
            ));
        }
    }
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        sections,
    )
    .unwrap();
    let before: Vec<_> = space.admitted_snapshot().sections().collect();
    let mut freed = vec![(
        extent((2 * count + 21) * page + 4_000, 200),
        FreeClass::Page(PageType::Meta),
    )];
    if matches!(managers, Managers::All) {
        freed.push((extent((2 * count + 3) * page, 16 * page), FreeClass::Dead));
    }
    let old_blocks = [extent((2 * count + 20) * page + 128, 64)];
    let limit = space
        .paged_tail_section_limit(freed.iter().map(|&(extent, _)| extent).chain(old_blocks))
        .unwrap();
    let widths = FormatWidths::from_sizes(width, width).unwrap();
    let records = extension_records(160);
    let header = ObjectHeaderAllocationGeometry::new(
        format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        widths,
        &records,
    )
    .unwrap();
    let plan = measure_manager_plan(
        &format!("fragmented_manager_plan_{count}_{width}"),
        16 * 1024 + 600 * count,
        8 * 1024 + 240 * count,
        || {
            PagedPersistencePlan::new(
                &space,
                RelativeAddress::new((2 * count + 24) * page),
                &freed,
                &old_blocks,
                &header,
                false,
            )
            .unwrap()
            .unwrap()
        },
    );
    assert!(plan.tail.appended);
    assert_complete_capacity(&plan, widths, 160);
    let (sections, _) = assert_emitted_manager_sections(&plan, widths);
    assert!(sections <= limit + RESERVATION_SECTION_LIMIT);
    assert_eq!(
        plan.blocks.len(),
        match managers {
            Managers::Metadata => 1,
            Managers::All => 3,
        }
    );
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        before
    );
}

#[rstest]
#[case::two_pages(2)]
#[case::hole(256)]
fn a_reservation_preserves_a_compact_remaining_run(#[case] pages: u64) {
    let page = FileSpacePageSize::DEFAULT.get();
    let run = extent(page, pages * page);
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [(Some(ManagerKind::PagedLargeGeneric), run)],
    )
    .unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let semantic = space.paged_tail_section_limit([]).unwrap();
    assert_eq!(semantic, 1);
    let plan = plan_persistence(
        &space,
        RelativeAddress::new((pages + 2) * page),
        &[],
        &[],
        160,
        widths,
        true,
    )
    .unwrap()
    .unwrap();
    assert!(!plan.tail.appended);
    assert_eq!(plan.tail.allocation.start(), run.start());
    assert_complete_capacity(&plan, widths, 160);
    let post = plan.tail.post.admitted_snapshot();
    assert_eq!(
        post.reusable_bytes().unwrap().get() + plan.tail.allocation.len().get(),
        run.len().get()
    );
    let managers = ManagerSections::from_snapshot(post).unwrap();
    let generic = managers
        .iter()
        .find(|manager| manager.kind() == ManagerKind::PagedLargeGeneric)
        .unwrap();
    assert_eq!(generic.sections(), [extent(2 * page, (pages - 1) * page)]);
    assert!(
        managers
            .iter()
            .map(|manager| manager.sections().len())
            .sum::<usize>()
            <= semantic + RESERVATION_SECTION_LIMIT
    );
    assert_eq!(
        space
            .admitted_snapshot()
            .reusable_sections()
            .collect::<Vec<_>>(),
        [run]
    );
}

#[test]
fn legacy_per_page_input_is_persisted_as_a_complete_run() {
    let page = FileSpacePageSize::DEFAULT.get();
    let space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
        [
            (Some(ManagerKind::PagedSmallMetadata), extent(100, 2_048)),
            (Some(ManagerKind::PagedLargeGeneric), extent(4 * page, page)),
            (Some(ManagerKind::PagedLargeGeneric), extent(5 * page, page)),
            (Some(ManagerKind::PagedLargeGeneric), extent(6 * page, page)),
        ],
    )
    .unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let plan = plan_persistence(
        &space,
        RelativeAddress::new(8 * page),
        &[],
        &[],
        160,
        widths,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        plan.tail.post.sections().unwrap().raw(),
        [extent(4 * page, 3 * page)]
    );
    let (slot, _) = free_space_manager::manager_wire(ManagerKind::PagedLargeGeneric);
    let generic = plan
        .blocks
        .iter()
        .find(|block| block.header_address == plan.slots[slot])
        .unwrap();
    let header = format::FreeSpaceManagerHeader::parse(widths, generic.header()).unwrap();
    let sections = format::parse_section_info(
        widths,
        generic.section_list(),
        generic.header_address,
        &header,
    )
    .unwrap();
    assert_eq!(
        sections,
        [format::FreeSection {
            addr: RelativeAddress::new(4 * page),
            size: 3 * page
        }]
    );
    assert_complete_capacity(&plan, widths, 160);
}

#[test]
fn a_capacity_rejects_overflowing_combined_section_counts() {
    let error = ManagerCapacity::new(
        usize::MAX,
        RESERVATION_SECTION_LIMIT,
        160,
        FormatWidths::from_sizes(8, 8).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::ValueTooLargeForPlatform {
            value: (usize::MAX as u64).saturating_add(RESERVATION_SECTION_LIMIT as u64),
            target: "PAGE persistence section count",
        }
    );
}

#[test]
fn reused_tail_keeps_exact_minimum_terminal_chunk_boundary() {
    let page = FileSpacePageSize::DEFAULT;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let prefix = format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let records = extension_records(160);
    let geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, &records).unwrap();
    let min_terminal = *geometry.continuation_chunk_lengths(false).start();
    let extension_len = geometry
        .root_chunk_lengths(false)
        .map(|range| *range.start())
        .min()
        .unwrap();
    let capacity =
        ManagerCapacity::new(3, RESERVATION_SECTION_LIMIT, extension_len, widths).unwrap();
    assert!(capacity.bytes.get() < page.get());

    let hole_start = 2 * page.get() - (capacity.bytes.get() - min_terminal);
    let hole = extent(hole_start, capacity.bytes.get());
    assert_eq!(hole.end().get() % page.get(), min_terminal);

    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), hole);
    space.seed_persisted(
        Some(ManagerKind::PagedSmallRaw),
        extent(4 * page.get() + 64, 64),
    );
    space.finish_seed().unwrap();
    assert_eq!(space.paged_tail_section_limit([]).unwrap(), 3);

    let plan = PagedPersistencePlan::new(
        &space,
        RelativeAddress::new(8 * page.get()),
        &[],
        &[],
        &geometry,
        true,
    )
    .unwrap()
    .unwrap();
    assert!(!plan.tail.appended);
    assert_eq!(plan.tail.allocation, hole);
    assert_eq!(plan.extension.last().unwrap().end(), hole.end());
    let trailing_gap = extent(hole.end().get() - min_terminal, min_terminal);
    assert!(
        !plan
            .tail
            .post
            .sections()
            .unwrap()
            .metadata()
            .contains(&trailing_gap)
    );
    assert_complete_capacity(&plan, widths, extension_len);
    assert_emitted_manager_sections(&plan, widths);
}

enum Managers {
    All,
    Metadata,
}

fn extent(start: u64, length: u64) -> Extent {
    Extent::new(RelativeAddress::new(start), ByteLength::new(length)).unwrap()
}

fn plan_persistence(
    space: &SessionSpace,
    eoa: RelativeAddress,
    freed: &[(Extent, FreeClass)],
    old_blocks: &[Extent],
    extension: u64,
    widths: FormatWidths,
    reuse_only: bool,
) -> Result<Option<PagedPersistencePlan>, FormatError> {
    let prefix = format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let records = extension_records(extension);
    let geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, &records)?;
    PagedPersistencePlan::new(space, eoa, freed, old_blocks, &geometry, reuse_only)
}

fn extension_records(extension: u64) -> Vec<u8> {
    edit_test_util::fixture_message(
        format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.layout,
        MessageType::DATATYPE,
        &vec![0; usize::try_from(extension - 15).unwrap()],
    )
}

fn assert_emitted_manager_sections(
    plan: &PagedPersistencePlan,
    widths: FormatWidths,
) -> (usize, u64) {
    let (sections, used) = decode_manager_sections(&plan.blocks, widths);
    let actual = FreeList::from_sorted(sections.iter().copied()).unwrap();
    let expected = FreeList::from_sorted(
        plan.tail
            .post
            .admitted_snapshot()
            .sections()
            .map(|(extent, _)| extent),
    )
    .unwrap();
    assert_eq!(actual.extents(), expected.extents());
    assert_eq!(actual.total_bytes(), expected.total_bytes());
    (sections.len(), used)
}

fn measure_manager_plan(
    region: &str,
    cumulative_limit: u64,
    peak_limit: u64,
    plan: impl FnOnce() -> PagedPersistencePlan,
) -> PagedPersistencePlan {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (plan, work) = test_util::allocation::measure(region, plan);
        let emitted = plan
            .blocks
            .iter()
            .map(|block| (block.header().len() + block.section_list().len()) as u64)
            .sum::<u64>();
        assert_ne!(emitted, 0);
        // The retained encodings give a positive allocation floor for the call.
        assert!((emitted..=peak_limit).contains(&work.peak_bytes), "{work}");
        assert!(work.bytes <= cumulative_limit, "{work}");
        plan
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (region, cumulative_limit, peak_limit);
        plan()
    }
}

fn assert_complete_capacity(plan: &PagedPersistencePlan, widths: FormatWidths, extension: u64) {
    assert!(
        plan.extension
            .iter()
            .map(|allocation| allocation.len().get())
            .sum::<u64>()
            >= extension
    );
    let mut allocations = plan.extension.clone();
    for block in &plan.blocks {
        allocations.push(extent(
            block.header_address.get(),
            block.header().len() as u64,
        ));
        allocations.push(extent(
            block.section_list_address.get(),
            block.section_list().len() as u64,
        ));
    }
    let page = plan
        .tail
        .post
        .admitted_snapshot()
        .page_size()
        .unwrap()
        .get();
    for allocation in &allocations {
        if allocation.len() < ByteLength::new(page) {
            assert_eq!(
                allocation.start().get() / page,
                (allocation.end().get() - 1) / page,
                "{allocation:?}"
            );
        } else {
            assert_eq!(allocation.start().get() % page, 0, "{allocation:?}");
        }
    }
    for block in &plan.blocks {
        let header = format::FreeSpaceManagerHeader::parse(widths, block.header()).unwrap();
        assert_eq!(
            header.section_list_allocated(),
            block.section_list().len() as u64
        );
        assert_eq!(header.section_list_used(), header.section_list_allocated());
        let sections =
            format::parse_section_info(widths, block.section_list(), block.header_address, &header)
                .unwrap();
        assert_eq!(
            format::free_space_manager_len(widths, &sections),
            (block.header().len() + block.section_list().len()) as u64
        );
        assert!(
            sections.iter().all(
                |section| allocations.iter().all(|allocation| !AddressRange::new(
                    section.addr,
                    section.size
                )
                .unwrap()
                .overlaps(allocation.range()))
            )
        );
    }
    let partition = ReservationPartition::new(plan.tail.allocation, allocations).unwrap();
    let free = plan
        .tail
        .post
        .admitted_snapshot()
        .sections()
        .map(|(range, _)| range)
        .collect::<Vec<_>>();
    for gap in partition.gaps {
        assert_eq!(
            range::covered_len(
                &free
                    .iter()
                    .map(|allocation| (allocation.start().get(), allocation.len().get()))
                    .collect::<Vec<_>>(),
                &(gap.start().get()..gap.end().get())
            ),
            gap.len().get()
        );
    }
}

#[rstest]
#[case::ordinary(4_096)]
#[case::large(1 << 30)]
fn planning_reuses_an_aligned_block_after_rejecting_a_crossing_reservation(
    #[case] page: u64,
    #[values(false, true)] reuse_only: bool,
) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let crossing = extent(61 * page - 1_697, 2_489);
    let generic = extent(33 * page, 17 * page);
    let mut space = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page_size,
        [
            (Some(ManagerKind::PagedLargeGeneric), generic),
            (Some(ManagerKind::PagedSmallMetadata), crossing),
        ]
        .into_iter()
        .chain((0..108).map(|index| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                extent((70 + index) * page, index + 1),
            )
        })),
    )
    .unwrap();
    let eoa = RelativeAddress::new(200 * page);
    let semantic = space.paged_tail_section_limit([]).unwrap();
    let capacity = ManagerCapacity::new(semantic, RESERVATION_SECTION_LIMIT, 140, widths).unwrap();
    assert_eq!(semantic, 111);
    assert_eq!(capacity.bytes.length(), ByteLength::new(2_489));
    let first = space
        .plan_paged_tail(eoa, &[], &[], capacity.bytes.length(), false)
        .unwrap()
        .unwrap();
    assert_eq!(first.allocation, crossing);
    let before = space.admitted_snapshot().reusable_bytes().unwrap();
    let plan = plan_persistence(&space, eoa, &[], &[], 140, widths, reuse_only)
        .unwrap()
        .unwrap();
    assert!(!plan.tail.appended);
    assert_eq!(plan.tail.allocation, extent(generic.start().get(), 2_489));
    assert_eq!(plan.tail.final_eoa, eoa);
    assert_eq!(
        plan.tail.post.admitted_snapshot().reusable_bytes().unwrap(),
        ByteLength::new(before.get() - 2_489)
    );
    assert_eq!(space.admitted_snapshot().reusable_bytes().unwrap(), before);
    assert_complete_capacity(&plan, widths, 140);
    assert!(plan.tail.reservation_request().is_block());
    assert_eq!(plan.tail.reservation_request().size().get(), 2_489);
    let reserved = space
        .reservation_batch(1)
        .reserve(plan.tail.reservation_request())
        .unwrap();
    assert_eq!(reserved.extent(), plan.tail.allocation);
    assert_eq!(
        space.admitted_snapshot().sections().collect::<Vec<_>>(),
        plan.tail
            .post
            .admitted_snapshot()
            .sections()
            .collect::<Vec<_>>()
    );
}

#[test]
fn append_with_empty_base_and_page_aligned_capacity_uses_spare_byte_and_layout_fallback() {
    let page = FileSpacePageSize::try_from(512).unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    let eoa = RelativeAddress::new(page.get() * 2);
    let base_capacity = ManagerCapacity::new(0, RESERVATION_SECTION_LIMIT, 0, widths).unwrap();
    let extension = page.get() - (base_capacity.bytes.get() % page.get());
    let capacity = ManagerCapacity::new(0, RESERVATION_SECTION_LIMIT, extension, widths).unwrap();
    assert!(capacity.bytes.get().is_multiple_of(page.get()));

    let plan = plan_persistence(&space, eoa, &[], &[], extension, widths, false)
        .unwrap()
        .unwrap();
    assert!(plan.tail.appended);
    assert_ne!(plan.tail.allocation.len(), capacity.bytes.length());
    assert!(matches!(plan.coverage, PublicationReservation::Occupied(_)));
    assert_eq!(plan.blocks.len(), 1);
    assert_eq!(plan.tail.post.sections().unwrap().metadata().len(), 1);
    assert_complete_capacity(&plan, widths, extension);
    assert_emitted_manager_sections(&plan, widths);
}

#[rstest]
#[case::without_existing_metadata(None, false)]
#[case::with_existing_metadata_new_size(Some(128), false)]
#[case::with_existing_metadata_matching_tail_size(Some(0), false)]
#[case::non_empty_base_page_aligned_without_tail(Some(128), true)]
fn contiguous_append_matches_full_projection_with_and_without_metadata_tail(
    #[case] existing_meta_len: Option<u64>,
    #[case] align_capacity_to_page: bool,
) {
    let page = FileSpacePageSize::DEFAULT;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    space.seed_persisted(Some(ManagerKind::PagedSmallRaw), extent(4_096 + 64, 96));
    space.seed_persisted(
        Some(ManagerKind::PagedLargeGeneric),
        extent(8_192 + 64, 120),
    );
    let eoa = RelativeAddress::new(16_384);
    let initial_sections = 2 + usize::from(existing_meta_len.is_some());
    let base_capacity =
        ManagerCapacity::new(initial_sections, RESERVATION_SECTION_LIMIT, 0, widths).unwrap();
    let target_extension = if align_capacity_to_page {
        page.get() - (base_capacity.bytes.get() % page.get())
    } else if existing_meta_len == Some(0) {
        3_000
    } else {
        160
    };
    let mut records = extension_records(target_extension);
    let prefix = format::ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let initial_geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, &records).unwrap();
    let initial_extension_len = initial_geometry
        .root_chunk_lengths(false)
        .map(|range| *range.start())
        .min()
        .unwrap();
    if align_capacity_to_page && initial_extension_len > target_extension {
        records = extension_records(target_extension - (initial_extension_len - target_extension));
    }
    let geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, &records).unwrap();
    let extension_len = geometry
        .root_chunk_lengths(false)
        .map(|range| *range.start())
        .min()
        .unwrap();
    let capacity = ManagerCapacity::new(
        initial_sections,
        RESERVATION_SECTION_LIMIT,
        extension_len,
        widths,
    )
    .unwrap();
    if let Some(meta_len) = existing_meta_len {
        let len = if meta_len == 0 {
            page.get() - (capacity.bytes.get() % page.get())
        } else {
            meta_len
        };
        space.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            extent(12_288 + 64, len),
        );
    }
    space.finish_seed().unwrap();
    assert_eq!(
        capacity.bytes.get().is_multiple_of(page.get()),
        align_capacity_to_page
    );

    let plan = PagedPersistencePlan::new(&space, eoa, &[], &[], &geometry, false)
        .unwrap()
        .unwrap();
    assert!(plan.tail.appended);
    assert_eq!(
        plan.tail.allocation,
        extent(eoa.get(), capacity.bytes.get())
    );
    assert!(matches!(plan.coverage, PublicationReservation::Occupied(_)));
    if align_capacity_to_page {
        assert_eq!(plan.tail.final_eoa, plan.tail.allocation.end());
    } else {
        assert!(plan.tail.final_eoa > plan.tail.allocation.end());
    }
    assert_complete_capacity(&plan, widths, extension_len);
    assert_emitted_manager_sections(&plan, widths);
}

#[rstest]
#[case::empty_internal_gaps(false)]
#[case::nonempty_internal_gaps(true)]
fn appended_page_layout_fallback_covers_empty_and_nonempty_internal_gaps(
    #[case] expect_internal_gaps: bool,
) {
    let page = FileSpacePageSize::try_from(512).unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    let extension = if expect_internal_gaps {
        space.seed_persisted(Some(ManagerKind::PagedSmallRaw), extent(512 + 32, 48));
        space.seed_persisted(Some(ManagerKind::PagedLargeGeneric), extent(1_024 + 32, 64));
        space.finish_seed().unwrap();
        200
    } else {
        let base_capacity = ManagerCapacity::new(0, RESERVATION_SECTION_LIMIT, 0, widths).unwrap();
        page.get() - (base_capacity.bytes.get() % page.get())
    };
    let eoa = RelativeAddress::new(page.get() * 4);
    let plan = plan_persistence(&space, eoa, &[], &[], extension, widths, false)
        .unwrap()
        .unwrap();
    assert!(plan.tail.appended);
    match &plan.coverage {
        PublicationReservation::Occupied(_) => assert!(!expect_internal_gaps),
        PublicationReservation::Partitioned(partition) => {
            assert!(expect_internal_gaps);
            assert!(!partition.gaps.is_empty());
        }
    }
    assert_complete_capacity(&plan, widths, extension);
    assert_emitted_manager_sections(&plan, widths);
}

#[test]
fn reused_boundary_padding_refreshes_raw_and_generic_managers_after_page_promotion() {
    let page = FileSpacePageSize::DEFAULT;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), extent(8_172, 2_000));
    space.seed_persisted(Some(ManagerKind::PagedSmallRaw), extent(16_384 + 128, 64));
    space.finish_seed().unwrap();
    let freed = [(extent(4_096, 4_076), FreeClass::Page(PageType::Raw))];

    let plan = plan_persistence(
        &space,
        RelativeAddress::new(24_576),
        &freed,
        &[],
        160,
        widths,
        true,
    )
    .unwrap()
    .unwrap();
    assert!(!plan.tail.appended);
    assert_eq!(plan.tail.allocation.start(), RelativeAddress::new(8_172));
    assert_eq!(plan.extension[0].start(), RelativeAddress::new(8_192));
    assert_eq!(
        plan.tail.post.sections().unwrap().raw(),
        [extent(4_096, 4_096), extent(16_384 + 128, 64)]
    );
    let (generic_slot, _) = free_space_manager::manager_wire(ManagerKind::PagedLargeGeneric);
    assert!(!plan.slots[generic_slot].is_undefined(widths.offsets));
    assert_complete_capacity(&plan, widths, 160);
    assert_emitted_manager_sections(&plan, widths);
}

#[test]
fn placed_internal_padding_refreshes_raw_and_generic_managers_after_page_promotion() {
    let page = FileSpacePageSize::DEFAULT;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    space.seed_persisted(Some(ManagerKind::PagedSmallMetadata), extent(8_000, 4_000));
    space.finish_seed().unwrap();
    let freed = [(extent(4_096, 3_904), FreeClass::Page(PageType::Raw))];
    let tail = space
        .plan_paged_tail(
            RelativeAddress::new(16_384),
            &freed,
            &[],
            ByteLength::new(4_000),
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(tail.allocation, extent(8_000, 4_000));
    let base = ManagerProjection::new(tail.post.admitted_snapshot(), widths).unwrap();
    assert_eq!(
        base.measurements().collect::<Vec<_>>(),
        [(ManagerKind::PagedSmallRaw, [82, 35])]
    );
    let layout = PageLayout {
        extension: vec![extent(8_192, 3_691)],
        managers: vec![(
            ManagerKind::PagedLargeGeneric,
            [extent(8_192 + 3_691, 82), extent(8_192 + 3_691 + 82, 35)],
        )],
        gaps: vec![extent(8_000, 192)],
        end: RelativeAddress::new(12_000),
        metadata_counts: (0, 0),
    };

    let plan = PagedPersistencePlan::placed(tail, layout, &[], base).unwrap();
    assert_eq!(
        plan.tail.post.sections().unwrap().raw(),
        [extent(4_096, 4_096)]
    );
    assert_eq!(plan.blocks.len(), 1);
    let (raw_slot, _) = free_space_manager::manager_wire(ManagerKind::PagedSmallRaw);
    let (generic_slot, _) = free_space_manager::manager_wire(ManagerKind::PagedLargeGeneric);
    assert!(plan.slots[raw_slot].is_undefined(widths.offsets));
    assert_eq!(
        plan.slots[generic_slot],
        RelativeAddress::new(8_192 + 3_691)
    );
    assert_complete_capacity(&plan, widths, 3_691);
    assert_emitted_manager_sections(&plan, widths);
}

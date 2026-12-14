use alloc::borrow::ToOwned;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use core::mem;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::free_space;

use super::support::{self, ManagerSource};
use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::free_space_manager;
use crate::view::PhysicalView;

#[rstest]
#[case::tight(0, 35)]
#[case::padded(0, 51)]
#[case::userblock(512, 51)]
#[case::large_capacity(0, 1 << 33)]
fn allocation_only_recovery_preserves_reads_and_complete_ranges(
    #[case] base: u64,
    #[case] allocated: u64,
) {
    let source = support::manager_source(base, allocated, base + 701 + allocated);
    let ranges = free_space_manager::read_persisted_allocations(
        PhysicalView::with_format(
            &source,
            ImageFormat::new(
                FormatWidths::from_sizes(8, 8).unwrap(),
                AddressMap::from_effective_base(BaseAddress::new(base)),
            ),
        ),
        &[DecodedRelativeAddress::Defined(RelativeAddress::new(619))],
    )
    .unwrap();
    assert_eq!(
        ranges,
        vec![
            FileRange::new(PhysicalAddress::new(base + 619), 82).unwrap(),
            FileRange::new(PhysicalAddress::new(base + 701), allocated).unwrap(),
        ]
    );
    assert_eq!(
        *source.reads.borrow(),
        vec![(base + 619, 82), (base + 701, 35)]
    );
}

#[test]
fn allocation_only_recovery_retains_the_full_allocation_source_policy() {
    let source = support::manager_source(0, 51, 736);
    let error = free_space_manager::read_persisted_allocations(
        PhysicalView::with_format(
            &source,
            ImageFormat::new(
                FormatWidths::from_sizes(8, 8).unwrap(),
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        ),
        &[DecodedRelativeAddress::Defined(RelativeAddress::new(619))],
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::InvalidFreeSpaceManager(
            "the section list allocation at 701, 51 bytes long, runs past the end of the file, 736 bytes long"
                .to_owned()
        )
    );
    assert_eq!(*source.reads.borrow(), vec![(619, 82)]);
}

#[test]
fn collecting_and_visiting_source_sections_report_incomplete_record_groups() {
    let (header, sections) = free_space::raw_manager_two(
        619,
        701,
        3,
        302,
        &[1, 100, 0, 16, 0, 0, 2, 101, 0, 32, 0, 3, 48, 0],
    );
    let source = ManagerSource {
        base: 0,
        file_len: 726,
        header,
        sections,
        reads: RefCell::new(Vec::new()),
    };
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let managers = [DecodedRelativeAddress::Defined(RelativeAddress::new(619))];
    let expected = FormatError::UnexpectedEof {
        expected: 22,
        available: 21,
    };

    let view = PhysicalView::with_format(
        &source,
        ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );
    assert_eq!(
        free_space_manager::read_persisted_sections(view, &managers),
        Err(expected.clone())
    );
    assert_eq!(
        free_space_manager::read_persisted_allocations(view, &managers),
        Err(expected)
    );
    assert_eq!(
        *source.reads.borrow(),
        vec![(619, 34), (701, 25), (619, 34), (701, 25)]
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::one(1)]
#[case::wide_count(4_096)]
fn semantic_visiting_avoids_owned_records_and_preserves_sparse_addresses(#[case] count: usize) {
    let records = (0..count)
        .map(|index| (u64::try_from(index).unwrap() * (1 << 32), 7))
        .collect::<Vec<_>>();
    let (header, list) = free_space::raw_manager_eight(619, 701, &records);
    let header =
        FreeSpaceManagerHeader::parse(FormatWidths::from_sizes(8, 8).unwrap(), &header).unwrap();
    let (owned, owned_cost) = allocation::measure(&format!("manager_owned_{count}"), || {
        hdf5_pure_format::__private::parse_section_info(
            FormatWidths::from_sizes(8, 8).unwrap(),
            &list,
            RelativeAddress::new(619),
            &header,
        )
        .unwrap()
    });
    assert_eq!(owned.len(), count);
    assert_eq!(owned.capacity(), count);
    assert!(owned_cost.live_bytes >= u64::try_from(count * mem::size_of::<FreeSection>()).unwrap());
    let mut visited = 0;
    let ((), visitor_cost) = allocation::measure(&format!("manager_visitor_{count}"), || {
        hdf5_pure_format::__private::visit_section_info(
            FormatWidths::from_sizes(8, 8).unwrap(),
            &list,
            RelativeAddress::new(619),
            &header,
            |section| {
                assert_eq!(
                    section,
                    FreeSection {
                        addr: RelativeAddress::new(records[visited].0),
                        size: 7,
                    }
                );
                visited += 1;
            },
        )
        .unwrap();
    });
    assert_eq!(visited, count);
    assert_eq!(visitor_cost.blocks, 0, "{visitor_cost}");
    assert_eq!(visitor_cost.bytes, 0, "{visitor_cost}");
    assert_eq!(
        owned,
        records
            .iter()
            .map(|&(address, size)| FreeSection {
                addr: RelativeAddress::new(address),
                size,
            })
            .collect::<Vec<_>>()
    );
    let source = ManagerSource {
        base: 0,
        file_len: 701 + u64::try_from(list.len()).unwrap(),
        header: free_space::raw_manager_eight(619, 701, &records).0,
        sections: list,
        reads: RefCell::new(Vec::with_capacity(2)),
    };
    let managers = [DecodedRelativeAddress::Defined(RelativeAddress::new(619))];
    let (ranges, source_cost) = allocation::measure(&format!("manager_source_{count}"), || {
        free_space_manager::read_persisted_allocations(
            PhysicalView::with_format(
                &source,
                ImageFormat::new(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    AddressMap::from_effective_base(BaseAddress::ZERO),
                ),
            ),
            &managers,
        )
        .unwrap()
    });
    assert_eq!(
        ranges,
        vec![
            FileRange::new(PhysicalAddress::new(619), 82).unwrap(),
            FileRange::new(
                PhysicalAddress::new(701),
                u64::try_from(source.sections.len()).unwrap()
            )
            .unwrap(),
        ]
    );
    assert_eq!(
        *source.reads.borrow(),
        vec![(619, 82), (701, source.sections.len())]
    );
    assert!(
        source_cost.bytes >= u64::try_from(source.sections.len()).unwrap(),
        "{source_cost}"
    );
    assert!(
        source_cost.bytes < u64::try_from(source.sections.len() + 1_024).unwrap(),
        "{source_cost}"
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn absent_manager_allocations_need_no_source_reads_or_record_storage() {
    let source = support::manager_source(0, 35, 736);
    let (ranges, cost) = allocation::measure("manager_source_empty", || {
        free_space_manager::read_persisted_allocations(
            PhysicalView::with_format(
                &source,
                ImageFormat::new(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    AddressMap::from_effective_base(BaseAddress::ZERO),
                ),
            ),
            &[DecodedRelativeAddress::Undefined],
        )
        .unwrap()
    });
    assert!(ranges.is_empty());
    assert!(source.reads.borrow().is_empty());
    assert_eq!(cost.blocks, 0, "{cost}");
}

#[rstest]
#[case::eight(
    8,
    8,
    619,
    free_space::single_section_header(),
    free_space::single_section_info(),
    2848
)]
#[case::four(
    4,
    4,
    535,
    free_space::four_byte_widths_header(),
    free_space::four_byte_widths_section_info(),
    3648
)]
#[case::mixed(
    8,
    4,
    627,
    free_space::four_byte_lengths_header(),
    free_space::four_byte_lengths_section_info(),
    3648
)]
#[case::two(
    2,
    2,
    485,
    free_space::two_byte_widths_header(),
    free_space::two_byte_widths_section_info(),
    3648
)]
fn visiting_preserves_native_field_geometry(
    #[case] offsets: u8,
    #[case] lengths: u8,
    #[case] address: u64,
    #[case] header: Vec<u8>,
    #[case] list: Vec<u8>,
    #[case] section_address: u64,
) {
    let widths = FormatWidths::from_sizes(offsets, lengths).unwrap();
    let header = FreeSpaceManagerHeader::parse(widths, &header).unwrap();
    let mut visited = Vec::new();
    hdf5_pure_format::__private::visit_section_info(
        widths,
        &list,
        RelativeAddress::new(address),
        &header,
        |section| visited.push(section),
    )
    .unwrap();
    assert_eq!(
        visited,
        vec![FreeSection {
            addr: RelativeAddress::new(section_address),
            size: 1600,
        }]
    );
    assert_eq!(
        hdf5_pure_format::__private::parse_section_info(
            widths,
            &list,
            RelativeAddress::new(address),
            &header,
        )
        .unwrap(),
        visited
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, Debug)]
enum SectionFailure {
    Class,
    Prefix,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::prefix(SectionFailure::Prefix)]
#[case::late_class(SectionFailure::Class)]
fn owned_records_are_allocated_after_the_prefix_and_dropped_on_late_failure(
    #[case] failure: SectionFailure,
) {
    let count = 4_096;
    let records = (0..count)
        .map(|address| (address * 32, 7))
        .collect::<Vec<_>>();
    let (header, mut list) = free_space::raw_manager_eight(619, 701, &records);
    let header =
        FreeSpaceManagerHeader::parse(FormatWidths::from_sizes(8, 8).unwrap(), &header).unwrap();
    let (expected, prefix) = match failure {
        SectionFailure::Prefix => {
            list[4] = 1;
            (FormatError::UnsupportedVersion(1), 0)
        }
        SectionFailure::Class => {
            let class = list.len() - 5;
            list[class] = 3;
            (
                FormatError::InvalidFreeSpaceSectionClass {
                    offset: class - 8,
                    class_id: 3,
                },
                usize::try_from(count - 1).unwrap(),
            )
        }
    };
    let length = list.len();
    test_util::checksum::restamp(&mut list, 0, length);
    let (owned_error, owned) =
        allocation::measure(&format!("manager_owned_failure_{failure:?}"), || {
            hdf5_pure_format::__private::parse_section_info(
                FormatWidths::from_sizes(8, 8).unwrap(),
                &list,
                RelativeAddress::new(619),
                &header,
            )
            .unwrap_err()
        });
    assert_eq!(owned_error, expected);
    let mut visited = 0;
    let (visitor_error, visitor) =
        allocation::measure(&format!("manager_visit_failure_{failure:?}"), || {
            hdf5_pure_format::__private::visit_section_info(
                FormatWidths::from_sizes(8, 8).unwrap(),
                &list,
                RelativeAddress::new(619),
                &header,
                |_| visited += 1,
            )
            .unwrap_err()
        });
    assert_eq!(visitor_error, expected);
    assert_eq!(visited, prefix);
    assert_eq!(owned.live_bytes, visitor.live_bytes);
    let record_bytes = match failure {
        SectionFailure::Class => count * u64::try_from(mem::size_of::<FreeSection>()).unwrap(),
        SectionFailure::Prefix => 0,
    };
    assert_eq!(owned.bytes, visitor.bytes + record_bytes);
    assert!(visitor.bytes < 1_024, "{visitor}");
}

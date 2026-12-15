use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::convert;

use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSection as StoredSection;
use rstest::rstest;

use super::persisted;
use super::{FreeSectionsError, PersistedManager, PersistedManagerRole, PersistedManagers};
use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::view::PhysicalView;

fn read_persisted(
    view: PhysicalView<&[u8]>,
    stored_eof: u64,
    info: &FileSpaceInfo,
) -> Result<PersistedManagers<PersistedManager<NonEmptyRange<RelativeAddress>>>, FreeSectionsError>
{
    PersistedManagers::read_with(
        view.reader(),
        view.format(),
        stored_eof,
        info,
        convert::identity,
        convert::identity,
        Clone::clone,
    )
}

#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr, 0, PersistedManagerRole::FsmAggr)]
#[case::flat_other_slot(FileSpaceStrategy::FsmAggr, 5, PersistedManagerRole::FsmAggr)]
#[case::unsupported_flat_slot(FileSpaceStrategy::FsmAggr, 6, PersistedManagerRole::Unknown)]
#[case::small_metadata(FileSpaceStrategy::Page, 0, PersistedManagerRole::PageSmallMetadata)]
#[case::small_raw(FileSpaceStrategy::Page, 2, PersistedManagerRole::PageSmallRawData)]
#[case::large_mixed(FileSpaceStrategy::Page, 6, PersistedManagerRole::PageLargeGeneric)]
#[case::unknown(FileSpaceStrategy::Page, 7, PersistedManagerRole::Unknown)]
fn manager_attribution_preserves_the_recorded_slot(
    #[case] strategy: FileSpaceStrategy,
    #[case] slot: usize,
    #[case] role: PersistedManagerRole,
    #[values(0, 512)] base: u64,
    #[values(2, 4, 8)] offset_width: u8,
    #[values(2, 4, 8)] length_width: u8,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let (bytes, info) = manager_file(widths, base, 256, 32);
    let mut fields = FileSpaceInfoFields::from(info);
    fields.strategy = strategy;
    fields.manager_addrs.swap(0, slot);
    let info = fields.build();
    let report = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(
                widths,
                AddressMap::from_effective_base(BaseAddress::new(base)),
            ),
        ),
        1024,
        &info,
    )
    .unwrap();
    assert_eq!(report.managers.len(), 1);
    let manager = &report.managers[0];
    assert_eq!(
        (manager.slot, manager.address.get(), manager.role),
        (slot, 64, role)
    );
    let header_bytes = 4
        + 1
        + 1
        + 4 * u64::from(length_width)
        + 4 * 2
        + u64::from(length_width)
        + u64::from(offset_width)
        + 2 * u64::from(length_width)
        + 4;
    let list_bytes = 4
        + 1
        + u64::from(offset_width)
        + 1
        + u64::from(length_width)
        + u64::from(offset_width)
        + 1
        + 4;
    assert_eq!(manager.metadata_bytes, header_bytes + list_bytes);
    assert_eq!(report.manager_metadata_bytes, header_bytes + list_bytes);
    assert_eq!(manager.free_bytes, report.free_bytes);
    assert_eq!(report.free_bytes, 32);
    assert_eq!(
        manager.sections,
        [persisted::check_free_section_range(RelativeAddress::new(256), 32).unwrap()]
    );
}

#[rstest]
#[case::past_allocation(1000, 32)]
#[case::overflow(u64::MAX - 15, 32)]
fn persisted_sections_reject_invalid_ends(#[case] address: u64, #[case] length: u64) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (bytes, info) = manager_file(widths, 0, address, length);
    let error = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap_err();
    if address == 1000 {
        let FreeSectionsError::Format(FormatError::InvalidFreeSpaceManager(reason)) = error else {
            panic!("{error:?}");
        };
        assert_eq!(
            reason,
            "the free section at 1000, 32 bytes long, exceeds the file allocation"
        );
    } else {
        assert!(
            matches!(error, FreeSectionsError::Format(FormatError::OffsetOverflow { offset, length: 32 }) if offset == u64::MAX - 15),
            "{error:?}"
        );
    }
}

#[rstest]
#[case::header(70)]
#[case::section_allocation(160)]
fn truncated_manager_structures_return_errors(#[case] length: usize) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    bytes.truncate(length);
    let error = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap_err();
    if length == 70 {
        assert!(
            matches!(
                error,
                FreeSectionsError::Format(FormatError::UnexpectedSourceEof {
                    expected: 146,
                    available: 70
                })
            ),
            "{error:?}"
        );
    } else {
        assert_eq!(
            error,
            FreeSectionsError::Format(FormatError::UnexpectedSourceEof {
                expected: 181,
                available: 160
            })
        );
    }
}

#[rstest]
#[case::used_length(false)]
#[case::list_address(true)]
fn malformed_manager_fields_return_the_decode_error(#[case] address: bool) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let header_length = usize::try_from(format::free_space_manager_header_len(widths)).unwrap();
    let header_end = 64 + header_length;
    let length_bytes = usize::from(widths.lengths.get());
    let used_at = header_end - size_of::<u32>() - 2 * length_bytes;
    let used = u64::from_le_bytes(bytes[used_at..used_at + length_bytes].try_into().unwrap());
    let expected = if address {
        let offset_at = used_at - usize::from(widths.offsets.get());
        bytes[offset_at..offset_at + usize::from(widths.offsets.get())]
            .copy_from_slice(&(u64::MAX - 1).to_le_bytes());
        FormatError::OffsetOverflow {
            offset: u64::MAX - 1,
            length: used,
        }
    } else {
        bytes[used_at..used_at + length_bytes].copy_from_slice(&(used + 1).to_le_bytes());
        FormatError::InvalidFreeSpaceManager(format!(
            "the section list uses {} bytes, more than the {used} bytes allocated to it",
            used + 1
        ))
    };
    test_util::checksum::restamp(&mut bytes, 64, header_length);
    assert_eq!(
        read_persisted(
            PhysicalView::with_format(
                bytes.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO))
            ),
            1024,
            &info,
        )
        .unwrap_err(),
        FreeSectionsError::Format(expected)
    );
}

#[rstest]
fn an_empty_manager_remains_present_in_the_breakdown(
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let mut fields = FileSpaceInfoFields::from(info);
    fields.strategy = strategy;
    let info = fields.build();
    let header_address = RelativeAddress::new(64);
    let list_address = RelativeAddress::new(64 + format::free_space_manager_header_len(widths));
    let (header, list) = format::serialize_free_space_manager(
        widths,
        &[],
        header_address,
        list_address,
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    bytes[64..64 + header.len()].copy_from_slice(&header);
    bytes[64 + header.len()..64 + header.len() + list.len()].copy_from_slice(&list);
    let report = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap();
    assert_eq!(report.managers.len(), 1);
    assert_eq!(report.managers[0].slot, 0);
    assert_eq!(report.managers[0].sections.len(), 0);
    assert_eq!(report.managers[0].free_bytes, 0);
    assert_eq!(report.managers[0].free_bytes, report.free_bytes);
    assert_eq!(report.managers[0].metadata_bytes, 82 + 17);
    assert_eq!(report.manager_metadata_bytes, 82 + 17);
}

#[rstest]
fn a_header_without_a_section_list_counts_its_allocation(
    #[values(2, 4, 8)] offset_width: u8,
    #[values(2, 4, 8)] length_width: u8,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let (mut header, _) = format::serialize_free_space_manager(
        widths,
        &[],
        RelativeAddress::new(64),
        RelativeAddress::undefined(widths.offsets),
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    let length_bytes = usize::from(length_width);
    let used_at = header.len() - 4 - 2 * length_bytes;
    header[used_at..used_at + 2 * length_bytes].fill(0);
    let header_len = header.len();
    test_util::checksum::restamp(&mut header, 0, header_len);
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    bytes[64..64 + header_len].copy_from_slice(&header);
    let report = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap();
    let expected = 18 + u64::from(offset_width) + 7 * u64::from(length_width);
    assert_eq!(report.managers[0].metadata_bytes, expected);
    assert_eq!(report.manager_metadata_bytes, expected);
    assert_eq!(report.free_bytes, 0);
}

#[rstest]
fn section_list_capacity_counts_beyond_the_used_bytes(
    #[values(2, 4, 8)] offset_width: u8,
    #[values(2, 4, 8)] length_width: u8,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let header_len = usize::try_from(format::free_space_manager_header_len(widths)).unwrap();
    let length_bytes = usize::from(length_width);
    let allocated_at = 64 + header_len - 4 - length_bytes;
    let mut encoded = [0u8; 8];
    encoded[..length_bytes].copy_from_slice(&bytes[allocated_at..allocated_at + length_bytes]);
    let used = u64::from_le_bytes(encoded);
    let allocated = used + 47;
    bytes[allocated_at..allocated_at + length_bytes]
        .copy_from_slice(&allocated.to_le_bytes()[..length_bytes]);
    test_util::checksum::restamp(&mut bytes, 64, header_len);
    let report = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap();
    assert_eq!(
        report.managers[0].metadata_bytes,
        u64::try_from(header_len).unwrap() + allocated
    );
    assert_eq!(
        report.manager_metadata_bytes,
        u64::try_from(header_len).unwrap() + allocated
    );
    assert_eq!(report.free_bytes, 32);
}

#[rstest]
#[case::overlaps_header(
    400,
    Some(
        "the manager allocation at 512, 82 bytes long, overlaps the manager allocation at 146, 400 bytes long"
    )
)]
#[case::overlaps_section_list(
    548,
    Some(
        "the manager allocation at 0, 548 bytes long, overlaps the manager allocation at 64, 82 bytes long"
    )
)]
#[case::adjacent(366, None)]
fn manager_allocations_reject_overlaps(#[case] capacity: u64, #[case] reason: Option<&str>) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let (header, list) = format::serialize_free_space_manager(
        widths,
        &[StoredSection {
            addr: RelativeAddress::new(320),
            size: 16,
        }],
        RelativeAddress::new(512),
        RelativeAddress::new(594),
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    bytes[512..594].copy_from_slice(&header);
    bytes[594..594 + list.len()].copy_from_slice(&list);
    let mut fields = FileSpaceInfoFields::from(info);
    fields.manager_addrs[1] = DecodedRelativeAddress::Defined(RelativeAddress::new(512));
    let info = fields.build();
    if capacity == 548 {
        bytes.copy_within(146..181, 0);
        bytes[118..126].copy_from_slice(&0u64.to_le_bytes());
    }
    bytes[134..142].copy_from_slice(&capacity.to_le_bytes());
    test_util::checksum::restamp(&mut bytes, 64, 82);
    let result = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    );
    if let Some(reason) = reason {
        assert_eq!(
            result.unwrap_err(),
            FreeSectionsError::Format(FormatError::InvalidFreeSpaceManager(reason.into()))
        );
    } else {
        let report = result.unwrap();
        assert_eq!(report.manager_metadata_bytes, 82 + capacity + 82 + 35);
    }
}

#[test]
fn manager_allocations_cannot_extend_into_trailing_source_bytes() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (bytes, info) = manager_file(widths, 0, 0, 1);
    let error = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        100,
        &info,
    )
    .unwrap_err();
    let FreeSectionsError::Format(FormatError::InvalidFreeSpaceManager(reason)) = error else {
        panic!("{error:?}");
    };
    assert_eq!(
        reason,
        "the manager allocation at 64, 82 bytes long, exceeds the file allocation"
    );
}

#[rstest]
#[case::known_slot(
    1,
    "the free-space manager at stored address 64 is recorded in slots 0 and 1"
)]
#[case::unknown_slot(
    7,
    "the free-space manager at stored address 64 is recorded in slots 0 and 7"
)]
fn repeated_manager_addresses_are_rejected(#[case] slot: usize, #[case] reason: &str) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (bytes, info) = manager_file(widths, 0, 256, 32);
    let mut fields = FileSpaceInfoFields::from(info);
    fields.manager_addrs[slot] = fields.manager_addrs[0];
    let info = fields.build();
    assert_eq!(
        read_persisted(
            PhysicalView::with_format(
                bytes.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO))
            ),
            1_024,
            &info,
        )
        .unwrap_err(),
        FreeSectionsError::Format(FormatError::InvalidFreeSpaceManager(reason.into())),
    );
}

#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr, 1, PersistedManagerRole::FsmAggr)]
#[case::page_raw(FileSpaceStrategy::Page, 2, PersistedManagerRole::PageSmallRawData)]
#[case::page_large(FileSpaceStrategy::Page, 6, PersistedManagerRole::PageLargeGeneric)]
#[case::unknown(FileSpaceStrategy::Page, 7, PersistedManagerRole::Unknown)]
fn distinct_managers_combine_their_sections(
    #[case] strategy: FileSpaceStrategy,
    #[case] slot: usize,
    #[case] role: PersistedManagerRole,
) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let header_address = RelativeAddress::new(512);
    let (header, list) = format::serialize_free_space_manager(
        widths,
        &[StoredSection {
            addr: RelativeAddress::new(320),
            size: 16,
        }],
        header_address,
        RelativeAddress::new(512 + format::free_space_manager_header_len(widths)),
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    bytes[512..512 + header.len()].copy_from_slice(&header);
    bytes[512 + header.len()..512 + header.len() + list.len()].copy_from_slice(&list);
    let mut fields = FileSpaceInfoFields::from(info);
    fields.strategy = strategy;
    fields.manager_addrs[slot] = DecodedRelativeAddress::Defined(header_address);
    let info = fields.build();
    let report = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1_024,
        &info,
    )
    .unwrap();
    let first = persisted::check_free_section_range(RelativeAddress::new(256), 32).unwrap();
    let second = persisted::check_free_section_range(RelativeAddress::new(320), 16).unwrap();
    assert_eq!(report.free_bytes, 48);
    assert_eq!(report.managers.len(), 2);
    assert_eq!(report.managers[0].metadata_bytes, 117);
    assert_eq!(report.managers[1].metadata_bytes, 117);
    assert_eq!(report.manager_metadata_bytes, 234);
    assert_eq!(report.managers[1].role, role);
    assert_eq!(report.managers[0].sections, [first]);
    assert_eq!(report.managers[1].sections, [second]);
    assert_eq!(
        (report.managers[0].slot, report.managers[0].address.get()),
        (0, 64)
    );
    assert_eq!(
        (report.managers[1].slot, report.managers[1].address.get()),
        (slot, 512)
    );
}

#[rstest]
#[case::header(64)]
#[case::section_list(146)]
fn checked_manager_parsing_requires_checksums(#[case] address: usize) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let checksum_at = if address == 64 { 142 } else { 177 };
    bytes[checksum_at] ^= 1;
    let error = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    )
    .unwrap_err();
    let FreeSectionsError::Format(FormatError::ChecksumMismatch { expected, computed }) = error
    else {
        panic!("{error:?}");
    };
    assert_eq!(expected ^ computed, 1);
}

#[rstest]
#[case::overlap(272, false)]
#[case::duplicate(256, false)]
#[case::adjacent(288, true)]
fn free_sections_reject_overlaps_within_and_across_managers(
    #[case] address: u64,
    #[case] valid: bool,
    #[values(false, true)] separate: bool,
) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    let sections = if separate {
        vec![StoredSection {
            addr: RelativeAddress::new(address),
            size: 32,
        }]
    } else {
        vec![
            StoredSection {
                addr: RelativeAddress::new(256),
                size: 32,
            },
            StoredSection {
                addr: RelativeAddress::new(address),
                size: 32,
            },
        ]
    };
    let header_address = if separate { 512 } else { 64 };
    let list_address = header_address + format::free_space_manager_header_len(widths);
    let (header, list) = format::serialize_free_space_manager(
        widths,
        &sections,
        RelativeAddress::new(header_address),
        RelativeAddress::new(list_address),
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    let at = usize::try_from(header_address).unwrap();
    let list_at = usize::try_from(list_address).unwrap();
    bytes[at..at + header.len()].copy_from_slice(&header);
    bytes[list_at..list_at + list.len()].copy_from_slice(&list);
    let info = if separate {
        let mut fields = FileSpaceInfoFields::from(info);
        fields.manager_addrs[7] =
            DecodedRelativeAddress::Defined(RelativeAddress::new(header_address));
        fields.build()
    } else {
        info
    };
    let result = read_persisted(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        1024,
        &info,
    );
    if valid {
        let report = result.unwrap();
        assert_eq!(report.free_bytes, 64);
        assert_eq!(
            report
                .managers
                .iter()
                .map(|manager| manager.sections.len())
                .sum::<usize>(),
            2
        );
    } else {
        assert_eq!(
            result.unwrap_err(),
            FreeSectionsError::Overlap {
                address,
                length: 32,
                previous_address: 256,
                previous_length: 32,
            }
        );
    }
}

#[rstest]
#[case::zero_size(
    160,
    0,
    FormatError::InvalidFreeSpaceSectionGroupSize { offset: 13 }
)]
#[case::invalid_class(
    176,
    3,
    FormatError::InvalidFreeSpaceSectionClass { offset: 22, class_id: 3 }
)]
fn framed_lists_require_file_client_records(
    #[case] at: usize,
    #[case] value: u8,
    #[case] error: FormatError,
) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (mut bytes, info) = manager_file(widths, 0, 256, 32);
    bytes[at] = value;
    test_util::checksum::restamp(&mut bytes, 146, 35);
    assert_eq!(
        read_persisted(
            PhysicalView::with_format(
                bytes.as_slice(),
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO))
            ),
            1024,
            &info,
        )
        .unwrap_err(),
        FreeSectionsError::Format(error)
    );
}

fn manager_file(
    widths: FormatWidths,
    base: u64,
    address: u64,
    length: u64,
) -> (Vec<u8>, FileSpaceInfo) {
    let header_address = RelativeAddress::new(64);
    let list_address = RelativeAddress::new(64 + format::free_space_manager_header_len(widths));
    let (header, list) = if widths.offsets.get() == 8 && widths.lengths.get() == 8 {
        test_util::free_space::raw_manager_eight(
            header_address.get(),
            list_address.get(),
            &[(address, length)],
        )
    } else {
        format::serialize_free_space_manager(
            widths,
            &[StoredSection {
                addr: RelativeAddress::new(address),
                size: length,
            }],
            header_address,
            list_address,
            format::SECTION_CLASS_SIMPLE,
        )
        .unwrap()
    };
    let mut bytes = vec![0; usize::try_from(base + 1024).unwrap()];
    let at = usize::try_from(base + 64).unwrap();
    bytes[at..at + header.len()].copy_from_slice(&header);
    bytes[at + header.len()..at + header.len() + list.len()].copy_from_slice(&list);
    let mut manager_addrs = vec![DecodedRelativeAddress::Undefined; format::NUM_FILE_FSM_MANAGERS];
    manager_addrs[0] = DecodedRelativeAddress::Defined(header_address);
    let info = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        version_1: None,
        manager_addrs,
    }
    .build();
    (bytes, info)
}

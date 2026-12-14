use alloc::borrow::ToOwned;
use alloc::format;
use alloc::vec;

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
use hdf5_pure_format::__private::{SECTION_CLASS_LARGE, SECTION_CLASS_SIMPLE, SECTION_CLASS_SMALL};
use rstest::rstest;
use test_util::free_space;

use super::support;
use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::free_space_manager::read;
use crate::view::PhysicalView;

#[rstest]
#[case::header(
    736,
    1000,
    "the header at 1000 is past the end of the file, 736 bytes long"
)]
#[case::section_list(
    735,
    619,
    "the section list allocation at 701, 35 bytes long, runs past the end of the file, 735 bytes long"
)]
fn a_manager_past_the_end_of_the_file_fails_to_read(
    #[case] file_len: usize,
    #[case] manager_addr: u64,
    #[case] reason: &str,
) {
    // The header is at 619 and its 35-byte section list at 701, so the file ends at 736.
    let fshd = free_space::single_section_header();
    let fsse = free_space::single_section_info();
    let mut buf = vec![0u8; 736];
    buf[619..619 + fshd.len()].copy_from_slice(&fshd);
    buf[701..701 + fsse.len()].copy_from_slice(&fsse);
    buf.truncate(file_len);

    assert_eq!(
        read::read_persisted_sections_from_slice(
            &buf,
            FormatWidths::from_sizes(8, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(
                manager_addr
            ))],
        ),
        Err(FormatError::InvalidFreeSpaceManager(reason.to_owned()))
    );
}

#[rstest]
#[case::tight(0, 35)]
#[case::spare_capacity(0, 51)]
#[case::userblock(512, 51)]
#[case::large_capacity(0, 1 << 33)]
fn source_recovery_reads_used_bytes_and_records_allocated_bytes(
    #[case] base: u64,
    #[case] allocated: u64,
) {
    let source = support::manager_source(base, allocated, base + 701 + allocated);
    let (sections, blocks) = read::read_persisted_sections(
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
        sections,
        vec![FreeSection {
            addr: RelativeAddress::new(2848),
            size: 1600,
        }]
    );
    assert_eq!(
        blocks,
        vec![
            FileRange::new(PhysicalAddress::new(base + 619), 82).unwrap(),
            FileRange::new(PhysicalAddress::new(base + 701), allocated).unwrap()
        ]
    );
    assert_eq!(
        *source.reads.borrow(),
        vec![(base + 619, 82), (base + 701, 35)]
    );
}

#[rstest]
#[case::past_source(
    0,
    51,
    751,
    FormatError::InvalidFreeSpaceManager(
        "the section list allocation at 701, 51 bytes long, runs past the end of the file, 751 bytes long".to_owned()
    )
)]
#[case::allocation_overflow(
    u64::MAX - 1000,
    300,
    u64::MAX,
    FormatError::OffsetOverflow { offset: u64::MAX - 299, length: 300 }
)]
fn source_recovery_rejects_invalid_allocation_geometry(
    #[case] base: u64,
    #[case] allocated: u64,
    #[case] file_len: u64,
    #[case] expected: FormatError,
) {
    let source = support::manager_source(base, allocated, file_len);
    assert_eq!(
        read::read_persisted_sections(
            PhysicalView::with_format(
                &source,
                ImageFormat::new(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    AddressMap::from_effective_base(BaseAddress::new(base)),
                )
            ),
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(619))],
        )
        .unwrap_err(),
        expected
    );
    assert_eq!(*source.reads.borrow(), vec![(base + 619, 82)]);
}

#[test]
fn both_read_paths_accept_checksummed_unused_section_list_bytes() {
    let header = free_space::oversized_section_list_header();
    let mut list = free_space::oversized_section_list();
    list[185] = 0xd0;
    let len = list.len();
    test_util::checksum::restamp(&mut list, 0, len);
    let mut file = vec![0; 645 + list.len()];
    file[48..48 + header.len()].copy_from_slice(&header);
    file[645..].copy_from_slice(&list);
    let managers = [DecodedRelativeAddress::Defined(RelativeAddress::new(48))];
    let expected = vec![
        FreeSection {
            addr: RelativeAddress::new(842),
            size: 10,
        },
        FreeSection {
            addr: RelativeAddress::new(5375),
            size: 10,
        },
        FreeSection {
            addr: RelativeAddress::new(474),
            size: 24,
        },
        FreeSection {
            addr: RelativeAddress::new(2444),
            size: 27,
        },
        FreeSection {
            addr: RelativeAddress::new(1595),
            size: 47,
        },
        FreeSection {
            addr: RelativeAddress::new(130),
            size: 74,
        },
        FreeSection {
            addr: RelativeAddress::new(2618),
            size: 194,
        },
        FreeSection {
            addr: RelativeAddress::new(3793),
            size: 254,
        },
        FreeSection {
            addr: RelativeAddress::new(1122),
            size: 326,
        },
        FreeSection {
            addr: RelativeAddress::new(4385),
            size: 393,
        },
    ];

    assert_eq!(
        read::read_persisted_sections_from_slice(
            &file,
            FormatWidths::from_sizes(8, 8).unwrap(),
            BaseAddress::ZERO,
            &managers
        ),
        Ok(expected.clone()),
    );
    assert_eq!(
        read::read_persisted_sections(
            PhysicalView::with_format(
                file.as_slice(),
                ImageFormat::new(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    AddressMap::from_effective_base(BaseAddress::ZERO),
                )
            ),
            &managers,
        ),
        Ok((
            expected,
            vec![
                FileRange::new(PhysicalAddress::new(48), 82).unwrap(),
                FileRange::new(PhysicalAddress::new(645), 197).unwrap()
            ]
        )),
    );
}

#[test]
fn read_persisted_sections_follows_managers() {
    // Place the single-section FSHD@619 + FSSE@701 fixtures in a buffer at
    // their real offsets and read them through the manager-address indirection.
    let fshd = free_space::single_section_header();
    let fsse = free_space::single_section_info();
    let mut buf = vec![0u8; 701 + fsse.len()];
    buf[619..619 + fshd.len()].copy_from_slice(&fshd);
    buf[701..701 + fsse.len()].copy_from_slice(&fsse);

    let got = read::read_persisted_sections_from_slice(
        &buf,
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        &[
            DecodedRelativeAddress::Defined(RelativeAddress::new(619)),
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
        ],
    )
    .unwrap();
    assert_eq!(
        got,
        vec![FreeSection {
            addr: RelativeAddress::new(2848),
            size: 1600,
        }]
    );
    // No defined managers -> no sections.
    assert!(
        read::read_persisted_sections_from_slice(
            &buf,
            FormatWidths::from_sizes(8, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Undefined]
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn an_undefined_manager_slot_is_skipped_in_a_four_byte_offset_file() {
    assert!(
        read::read_persisted_sections_from_slice(
            &[],
            FormatWidths::from_sizes(4, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Undefined]
        )
        .unwrap()
        .is_empty(),
        "an all-0xFF manager address is the sentinel for an unused slot"
    );
}

#[test]
fn a_manager_with_no_section_info_is_skipped_in_a_four_byte_offset_file() {
    let (fshd, _fsse) = hdf5_pure_format::__private::serialize_free_space_manager(
        FormatWidths::from_sizes(4, 8).unwrap(),
        &[],
        RelativeAddress::new(0),
        RelativeAddress::new(0xFFFF_FFFF),
        SECTION_CLASS_SIMPLE,
    )
    .unwrap();

    assert!(
        read::read_persisted_sections_from_slice(
            &fshd,
            FormatWidths::from_sizes(4, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(0))]
        )
        .unwrap()
        .is_empty(),
        "a manager tracking nothing records no section info"
    );

    let (sections, blocks) = read::read_persisted_sections(
        PhysicalView::with_format(
            fshd.as_slice(),
            ImageFormat::new(
                FormatWidths::from_sizes(4, 8).unwrap(),
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        ),
        &[DecodedRelativeAddress::Defined(RelativeAddress::new(0))],
    )
    .unwrap();
    assert!(sections.is_empty());
    assert_eq!(
        blocks,
        vec![
            FileRange::new(
                PhysicalAddress::new(0),
                hdf5_pure_format::__private::free_space_manager_header_len(
                    FormatWidths::from_sizes(4, 8).unwrap()
                )
            )
            .unwrap()
        ],
        "only the header block was read"
    );
}

#[test]
fn serialize_roundtrips_through_parse() {
    let sections = [
        FreeSection {
            addr: RelativeAddress::new(4096),
            size: 512,
        },
        FreeSection {
            addr: RelativeAddress::new(9000),
            size: 512,
        },
        FreeSection {
            addr: RelativeAddress::new(20000),
            size: 70000,
        },
    ];
    let (fshd, _fsse) = hdf5_pure_format::__private::serialize_free_space_manager(
        FormatWidths::from_sizes(8, 8).unwrap(),
        &sections,
        RelativeAddress::new(1000),
        RelativeAddress::new(1100),
        SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    let header =
        FreeSpaceManagerHeader::parse(FormatWidths::from_sizes(8, 8).unwrap(), &fshd).unwrap();
    assert_eq!(header.total_sections(), 3);
    assert_eq!(header.total_space(), 512 + 512 + 70000);
    assert_eq!(header.section_list_addr(), RelativeAddress::new(1100));

    // Place both blocks in a buffer and read them back through the manager
    // indirection. The recovered sections match (order-independent).
    let (fshd, fsse) = hdf5_pure_format::__private::serialize_free_space_manager(
        FormatWidths::from_sizes(8, 8).unwrap(),
        &sections,
        RelativeAddress::new(1000),
        RelativeAddress::new(1100),
        SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    let mut buf = vec![0u8; 1100 + fsse.len()];
    buf[1000..1000 + fshd.len()].copy_from_slice(&fshd);
    buf[1100..1100 + fsse.len()].copy_from_slice(&fsse);
    let mut got = read::read_persisted_sections_from_slice(
        &buf,
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        &[DecodedRelativeAddress::Defined(RelativeAddress::new(1000))],
    )
    .unwrap();
    got.sort_by_key(|s| s.addr);
    let mut want = sections.to_vec();
    want.sort_by_key(|s| s.addr);
    assert_eq!(got, want);
}

#[test]
fn an_allocated_section_list_past_eof_is_rejected_by_both_read_paths() {
    let allocated = 44;
    let source = support::manager_source(0, allocated, 736);
    let mut buf = vec![0u8; 736];
    buf[619..701].copy_from_slice(&source.header);
    buf[701..].copy_from_slice(&source.sections);
    let expected = FormatError::InvalidFreeSpaceManager(format!(
        "the section list allocation at 701, {allocated} bytes long, runs past the \
         end of the file, {} bytes long",
        buf.len()
    ));

    assert_eq!(
        read::read_persisted_sections_from_slice(
            &buf,
            FormatWidths::from_sizes(8, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(619))],
        )
        .unwrap_err(),
        expected
    );
    assert_eq!(
        read::read_persisted_sections(
            PhysicalView::with_format(
                &source,
                ImageFormat::new(
                    FormatWidths::from_sizes(8, 8).unwrap(),
                    AddressMap::from_effective_base(BaseAddress::ZERO),
                )
            ),
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(619))],
        )
        .unwrap_err(),
        expected
    );
}

#[test]
fn class_id_is_emitted_and_ignored_on_read() {
    // The class-id byte is written per section and round-trips (the reader
    // ignores its value, recovering the same offsets/sizes for any class).
    let sections = [FreeSection {
        addr: RelativeAddress::new(2000),
        size: 12768,
    }];
    for class in [
        SECTION_CLASS_SIMPLE,
        SECTION_CLASS_SMALL,
        SECTION_CLASS_LARGE,
    ] {
        let (fshd, fsse) = hdf5_pure_format::__private::serialize_free_space_manager(
            FormatWidths::from_sizes(8, 8).unwrap(),
            &sections,
            RelativeAddress::new(1000),
            RelativeAddress::new(1100),
            class,
        )
        .unwrap();
        // The last section record's class byte precedes the 4-byte checksum.
        assert_eq!(fsse[fsse.len() - 5], class, "class byte written");
        let mut buf = vec![0u8; 1100 + fsse.len()];
        buf[1000..1000 + fshd.len()].copy_from_slice(&fshd);
        buf[1100..1100 + fsse.len()].copy_from_slice(&fsse);
        let got = read::read_persisted_sections_from_slice(
            &buf,
            FormatWidths::from_sizes(8, 8).unwrap(),
            BaseAddress::ZERO,
            &[DecodedRelativeAddress::Defined(RelativeAddress::new(1000))],
        )
        .unwrap();
        assert_eq!(got, sections, "class {class} round-trips");
    }
}

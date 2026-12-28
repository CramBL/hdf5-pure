use core::ops::Range;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FormatError;
use hdf5_pure::FreeSpaceManagerRole;
use hdf5_pure::PersistedFreeSections;
use hdf5_pure::PersistedFreeSpacePolicy;
use hdf5_pure::PhysicalAddress;
use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
use hdf5_pure_format::__private::SECTION_CLASS_SIMPLE;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::plist::file_create::SizeofInfo;
use rstest::rstest;

use test_util::free_space;
use test_util::range;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::oracle;
use test_util_hdf5::session;

use super::support::{self, Driver};
use crate::test_util::file_space as oracle_test_util;

#[rstest]
fn the_serializer_writes_the_message_libhdf5_writes_at_the_widths_of_its_file(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_addr: Sizeof,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_widths.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.sizes(SizeofInfo {
                    sizeof_addr,
                    sizeof_size,
                })
                .file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: true,
                    threshold: 1,
                })
            })
            .create(&path)
            .unwrap();
        for name in ["a", "b"] {
            file.new_dataset::<i32>()
                .shape((400,))
                .create(name)
                .unwrap()
                .write(&vec![1i32; 400])
                .unwrap();
        }
        file.unlink("a").unwrap();
        file.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    let superblock = file.superblock();
    assert_eq!(
        usize::from(superblock.offset_size().get()),
        usize::from(sizeof_addr)
    );
    assert_eq!(
        usize::from(superblock.length_size().get()),
        usize::from(sizeof_size)
    );
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(
        (
            info.strategy(),
            info.persist(),
            info.threshold(),
            info.page_size(),
            info.page_end_meta_threshold(),
            info.manager_addrs().len(),
        ),
        (
            FileSpaceStrategy::FsmAggr,
            true,
            1,
            Some(FileSpacePageSize::DEFAULT),
            Some(0),
            12
        )
    );
    assert!(
        info.manager_addrs()
            .iter()
            .any(|&addr| matches!(addr, hdf5_pure::DecodedRelativeAddress::Defined(_))),
        "libhdf5 records a manager for the deleted dataset's space"
    );
    let encoded = hdf5_pure_format::__private::write::FileSpaceInfo::new(widths, &info)
        .unwrap()
        .to_bytes()
        .unwrap();
    // The version, strategy and persist bytes, the 2-byte page-end threshold, two lengths, the end
    // of allocation, and twelve manager addresses.
    assert_eq!(
        encoded.len(),
        5 + 2 * usize::from(superblock.length_size().get())
            + 13 * usize::from(superblock.offset_size().get())
    );

    let written = std::fs::read(&path).unwrap();
    assert!(
        written
            .windows(encoded.len())
            .any(|window| window == encoded),
        "libhdf5 writes the message the serializer produces, {encoded:02x?}"
    );
}

// TODO: Report to HDF Group
// Below 8-byte lengths, libhdf5 writes the maximum address of its file driver into the "Maximum
// Section Size" of a free-space manager header truncated to the length width
// (`H5FS__cache_hdr_serialize` in `H5FScache.c`), and writes each section size in the bytes the
// whole address takes (`H5FS__sinfo_new` in `H5FSsection.c`), HDF5 1.10.11 to 2.2.0. A section
// offset takes as many bytes, since libhdf5 sets the "Size of Address Space" to the number of bits
// of the whole address (`H5MF__create_fstype` in `H5MF.c`): 8 under the sec2 driver, and under the
// core driver, whose maximum address is `SIZE_MAX - 1`, the width of a `size_t` on the host.
// "Free-space Index" of the format specification, version 4.0, defines a section size field as the
// fewest bytes that hold the stored maximum. The truncated address is all ones under the sec2
// driver and all ones less one under the core driver. On reopen libhdf5 sizes the section size
// fields from the truncated value, and misreads its own section list where the truncated value
// takes fewer bytes than the whole address. When it reopens such a file read-write, 1.10.11 calls a
// null function pointer and 1.14.6 ends the process with SIGSEGV. At 2-byte offsets 1.14.6 loads
// the misread list without an error.
#[rstest]
#[case::default_driver(Driver::Sec2, 0, 63)]
#[case::core_driver(Driver::Core, 1, usize::BITS)]
fn libhdf5_truncates_the_maximum_section_size_and_writes_section_sizes_as_wide_as_its_address_space(
    #[case] driver: Driver,
    #[case] below_all_ones: u64,
    #[case] addr_space_bits: u32,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_addr: Sizeof,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4)] sizeof_size: Sizeof,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_truncated_maximum.h5");
    let freed = support::write_c_persisted_with_a_hole(&path, driver, sizeof_addr, sizeof_size, 0);
    let file = File::open(&path).unwrap();
    let (offset_size, length_size) = (
        file.superblock().offset_size(),
        file.superblock().length_size(),
    );
    let manager_addrs = file
        .file_space_info()
        .unwrap()
        .unwrap()
        .manager_addrs()
        .to_vec();
    drop(file);
    let widths = FormatWidths {
        offsets: offset_size,
        lengths: length_size,
    };
    let bytes = std::fs::read(&path).unwrap();
    let headers: Vec<FreeSpaceManagerHeader> = manager_addrs
        .into_iter()
        .filter_map(|addr| match addr {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .map(|stored| {
            FreeSpaceManagerHeader::parse(widths, &bytes[usize::try_from(stored.get()).unwrap()..])
                .unwrap()
        })
        .collect();

    let truncated = u64::MAX >> (64 - 8 * u32::from(length_size.get()));
    for header in &headers {
        assert_eq!(
            (
                header.max_section_size(),
                u32::from(header.addr_space_bits())
            ),
            (truncated - below_all_ones, addr_space_bits)
        );
    }
    let width = usize::try_from(addr_space_bits.div_ceil(8)).unwrap();
    let header = headers
        .iter()
        .find(|header| (header.total_space(), header.total_sections()) == (1600, 1))
        .expect("libhdf5 records the deleted dataset's storage in a manager of its own");
    let fsse_at = usize::try_from(header.section_list_addr().get()).unwrap();
    let fsse = &bytes[fsse_at..fsse_at + usize::try_from(header.section_list_used()).unwrap()];
    assert_eq!(
        fsse[4 + 1 + usize::from(offset_size.get())..fsse.len() - 4],
        [
            &[1][..],
            &1600u64.to_le_bytes()[..width],
            &freed.to_le_bytes()[..width],
            &[SECTION_CLASS_SIMPLE],
        ]
        .concat()
    );
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(4096)]
fn strict_persisted_open_recovers_libhdf5_managers(
    #[case] userblock: u64,
    #[values(false, true)] paged: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strict.h5");
    let tolerant_path = directory.path().join("tolerant.h5");
    let native = libhdf5::FileBuilder::new()
        .with_fapl(|properties| properties.libver_v110())
        .with_fcpl(|properties| {
            properties
                .userblock(userblock)
                .file_space_strategy(CStrategy::FreeSpaceManager {
                    paged,
                    persist: true,
                    threshold: 1,
                })
        })
        .create(&path)
        .unwrap();
    native
        .new_dataset_builder()
        .with_data(&[1i32; 100])
        .create("a")
        .unwrap();
    native
        .new_dataset_builder()
        .with_data(&[2i32; 400])
        .create("b")
        .unwrap();
    native
        .new_dataset_builder()
        .with_data(&[3i32; 100])
        .create("c")
        .unwrap();
    let hole = native.dataset("b").unwrap().offset().unwrap();
    native.unlink("b").unwrap();
    native.close().unwrap();
    std::fs::copy(&path, &tolerant_path).unwrap();
    let tolerant = File::open_rw(&tolerant_path).unwrap();
    let strict = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
    )
    .unwrap();
    let reusable = strict.reusable_free_sections().unwrap();
    assert_eq!(reusable, tolerant.reusable_free_sections().unwrap());
    assert_eq!(
        test_util_hdf5::covered_free_bytes!(&reusable, &(hole..hole + 1600), PhysicalAddress),
        1600
    );
    strict
        .root()
        .create_dataset("d", |builder| {
            builder.with_data::<i32>(&[9; 300]);
        })
        .unwrap();
    strict.commit().unwrap();
    strict.close().unwrap();
    tolerant.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [9; 300]
    );
    assert_eq!(
        native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        [1; 100]
    );
}

#[rstest]
fn supported_free_sections_match_libhdf5(
    #[values(false, true)] paged: bool,
    #[values(0, 4096)] userblock_size: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("supported-free-sections.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|properties| properties.libver_v110())
            .with_fcpl(|properties| {
                properties.userblock(userblock_size).file_space_strategy(
                    CStrategy::FreeSpaceManager {
                        paged,
                        persist: true,
                        threshold: 1,
                    },
                )
            })
            .create(&path)
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[1i32; 100])
            .create("a")
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[2i32; 400])
            .create("b")
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[3i32; 100])
            .create("c")
            .unwrap();
        file.unlink("b").unwrap();
        file.close().unwrap();
    }
    let native = libhdf5::File::open(&path).unwrap();
    let mut expected = file_space::libhdf5_free_sections(&native).unwrap();
    expected.sort_unstable();
    let free_bytes = native.free_space();
    let boundary = native.size() - userblock_size;
    drop(native);
    let report = support::assert_supported_free_sections(&path);
    support::assert_section_map(&report, &expected, boundary);
    assert_eq!(report.free_bytes(), free_bytes);
    if paged {
        assert!(
            report
                .managers()
                .iter()
                .all(|manager| match manager.slot() {
                    0 => manager.role() == FreeSpaceManagerRole::PageSmallMetadata,
                    2 => manager.role() == FreeSpaceManagerRole::PageSmallRawData,
                    6 => manager.role() == FreeSpaceManagerRole::PageLargeGeneric,
                    _ => manager.role() == FreeSpaceManagerRole::Unknown,
                })
        );
    } else {
        assert!(
            report
                .managers()
                .iter()
                .all(|manager| manager.role() == FreeSpaceManagerRole::FsmAggr)
        );
    }
}

#[rstest]
fn the_free_sections_libhdf5_persists_are_read_at_the_widths_of_its_file(
    #[values(Driver::Sec2, Driver::Core)] driver: Driver,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_addr: Sizeof,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_sections.h5");
    let freed = support::write_c_persisted_with_a_hole(&path, driver, sizeof_addr, sizeof_size, 0);
    let free_c = libhdf5::File::open(&path).unwrap().free_space();

    let free = support::assert_supported_free_sections(&path);
    let reader = File::open(&path).unwrap();
    let width = reader.superblock().offset_size();
    let undefined = RelativeAddress::undefined(width);
    let expected = FormatError::DefinedAddressIsUndefined {
        address: undefined.get(),
        offset_size: width.get(),
    };
    assert_eq!(reader.resolve_address(undefined).unwrap_err(), expected);
    assert_eq!(
        reader
            .relative_address(PhysicalAddress::new(undefined.get()))
            .unwrap_err(),
        expected
    );
    let stored = reader.superblock().root_group_address();
    assert_eq!(
        reader.resolve_address(stored).unwrap(),
        PhysicalAddress::new(stored.get())
    );
    assert_eq!(
        reader
            .relative_address(PhysicalAddress::new(stored.get()))
            .unwrap(),
        stored
    );
    reader.close().unwrap();

    assert!(
        free.sections()
            .any(|section| { section.address().get() == freed && section.length().get() == 1600 }),
        "the deleted dataset's storage at {freed} is a free section, {free:?}"
    );
    assert_eq!(free.free_bytes(), free_c);
    // `H5FS__cache_sinfo_deserialize` in H5FScache.c, HDF5 2.2.0, asserts on these fixtures
    // when their length width is smaller than eight bytes.
    if sizeof_size == Sizeof::Bytes8 {
        // libhdf5 sizes Core section addresses and lengths from the host `size_t` width
        // (`CORE_MAXADDR` in H5FDcore.c and `H5FS__sinfo_new` in H5FSsection.c, HDF5 2.2.0).
        let width_suffix = if matches!(driver, Driver::Core) && cfg!(target_pointer_width = "32") {
            "-32bit"
        } else {
            ""
        };
        oracle_test_util::checkpoint(
            &path,
            &format!("widths-{driver:?}-{sizeof_addr:?}-{sizeof_size:?}{width_suffix}"),
            "persisted",
        );
    }
}

// libhdf5 writes one 197-byte section list with 9 unused bytes before its checksum.
#[cfg(feature = "__libhdf5-1.12")]
#[test]
fn the_sections_libhdf5_persists_in_an_oversized_section_list_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_oversized_section_list.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: true,
                    threshold: 1,
                })
            })
            .create(&path)
            .unwrap();
        for i in 0..16 {
            let group = file.create_group(&format!("g{i}")).unwrap();
            for j in 0..i % 7 {
                let len = 1 + (i + j) % 5;
                group
                    .new_attr::<i32>()
                    .shape(len)
                    .create(format!("attr{j}").as_str())
                    .unwrap()
                    .write(&vec![0; len])
                    .unwrap();
            }
        }
        for i in (0..16).step_by(2) {
            file.unlink(&format!("g{i}")).unwrap();
        }
        file.close().unwrap();
    }
    let free_c = libhdf5::File::open(&path).unwrap().free_space();

    let file = File::open(&path).unwrap();
    let superblock = file.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let bytes = std::fs::read(&path).unwrap();
    let padded: Vec<(u64, u64)> = file
        .file_space_info()
        .unwrap()
        .unwrap()
        .manager_addrs()
        .iter()
        .filter_map(|&addr| match addr {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .map(|stored| {
            let header = FreeSpaceManagerHeader::parse(
                widths,
                &bytes[usize::try_from(stored.get()).unwrap()..],
            )
            .unwrap();
            let fsse_at = usize::try_from(header.section_list_addr().get()).unwrap();
            let sizes: Vec<u64> = hdf5_pure_format::__private::parse_section_info(
                widths,
                &bytes[fsse_at..],
                stored,
                &header,
            )
            .unwrap()
            .iter()
            .map(|section| section.size)
            .collect();
            (
                header.section_list_used(),
                hdf5_pure_format::__private::section_info_len(widths, &sizes),
            )
        })
        .filter(|&(used, len)| used > len)
        .collect();

    assert_eq!(padded, vec![(197, 188)]);
    assert_eq!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .free_bytes(),
        free_c
    );
}

// The serializer rewrites each manager libhdf5 wrote in place, and libhdf5 then edits the file.
#[rstest]
fn libhdf5_loads_the_managers_the_serializer_writes_at_the_widths_of_its_file(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_addr: Sizeof,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_persisted_sections.h5");
    let freed =
        support::write_c_persisted_with_a_hole(&path, Driver::Sec2, sizeof_addr, sizeof_size, 0);
    let file = File::open(&path).unwrap();
    let superblock = file.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let managers: Vec<u64> = file
        .file_space_info()
        .unwrap()
        .unwrap()
        .manager_addrs()
        .iter()
        .filter_map(|&addr| match addr {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored.get()),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .collect();
    drop(file);

    let mut bytes = std::fs::read(&path).unwrap();
    let mut sections = Vec::new();
    for addr in managers {
        let fshd_at = usize::try_from(addr).unwrap();
        let header = FreeSpaceManagerHeader::parse(widths, &bytes[fshd_at..]).unwrap();
        let fsse_at = usize::try_from(header.section_list_addr().get()).unwrap();
        let fsse_used = usize::try_from(header.section_list_used()).unwrap();
        let manager_sections = hdf5_pure_format::__private::parse_section_info(
            widths,
            &bytes[fsse_at..fsse_at + fsse_used],
            RelativeAddress::new(addr),
            &header,
        )
        .unwrap();
        let (fshd, fsse) = hdf5_pure_format::__private::serialize_free_space_manager(
            widths,
            &manager_sections,
            RelativeAddress::new(addr),
            header.section_list_addr(),
            SECTION_CLASS_SIMPLE,
        )
        .unwrap();
        assert!(fsse.len() <= fsse_used, "{} > {fsse_used}", fsse.len());
        bytes[fshd_at..fshd_at + fshd.len()].copy_from_slice(&fshd);
        bytes[fsse_at..fsse_at + fsse.len()].copy_from_slice(&fsse);
        sections.extend(manager_sections);
    }
    std::fs::write(&path, &bytes).unwrap();
    assert!(
        sections
            .iter()
            .any(|section| (section.addr.get(), section.size) == (freed, 1600)),
        "the deleted dataset's storage at {freed} is a free section, {sections:?}"
    );

    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.free_space(),
        sections.iter().map(|section| section.size).sum::<u64>()
    );
    drop(file);
    {
        let file = libhdf5::File::open_rw(&path).unwrap();
        file.new_dataset::<i32>()
            .shape((30,))
            .create("added")
            .unwrap()
            .write(&(0..30).collect::<Vec<i32>>())
            .unwrap();
        file.unlink("big").unwrap();
        file.close().unwrap();
    }
    let file = libhdf5::File::open(&path).unwrap();
    for (name, value) in [("a", 1), ("c", 3)] {
        assert_eq!(
            file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            vec![value; 400]
        );
    }
    assert_eq!(
        file.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        (0..30).collect::<Vec<i32>>()
    );
    let free_c = file.free_space();
    drop(file);
    let free = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert_eq!(free.free_bytes(), free_c);
}

#[rstest]
#[case::plain(0)]
#[case::userblock(512)]
fn libhdf5_reads_a_section_list_whose_allocation_the_test_enlarges(#[case] userblock: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("enlarged_section_list.h5");
    let (free, _) = enlarged_section_list_file(&path, userblock);
    let manager = free
        .managers()
        .iter()
        .find(|manager| {
            manager.free_sections().free_bytes() == 1600
                && manager.free_sections().section_count() == 1
        })
        .unwrap();
    assert_eq!(manager.metadata_bytes(), 82 + 35);
    // Enumeration of this enlarged list reaches `H5FS__sinfo_unlock`'s used/allocated-length
    // assertion (`H5FSsection.c`, HDF5 2.2.0). A fresh `H5Fget_info2` query uses allocated capacity.
    assert_eq!(
        oracle::assert_manager_metadata_bytes(&path),
        free.manager_metadata_bytes() + 16,
    );
    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(file.free_space(), free.free_bytes());
    assert_eq!(
        file.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 400]
    );
    file.close().unwrap();
    assert_eq!(
        File::open(&path)
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .copied()
            .collect::<Vec<_>>(),
        free.sections().copied().collect::<Vec<_>>()
    );
}

#[test]
fn an_editor_reclaims_the_complete_section_list_allocation_the_test_enlarges() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reclaimed_section_list.h5");
    let (_, allocation) = enlarged_section_list_file(&path, 0);
    let session = File::open_rw(&path).unwrap();
    session
        .root()
        .set_attr("changed", AttrValue::I64(7))
        .unwrap();
    session.commit().unwrap();
    let free = session.reusable_free_sections().unwrap();
    session.close().unwrap();
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert_eq!(
        test_util_hdf5::covered_free_bytes!(&free, &allocation, PhysicalAddress)
            + range::covered_len(&[(file_len, u64::MAX - file_len)], &allocation),
        allocation.end - allocation.start
    );
    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 400]
    );
    assert_eq!(
        file.attr("changed").unwrap().read_scalar::<i64>().unwrap(),
        7
    );
}

fn enlarged_section_list_file(path: &Path, userblock: u64) -> (PersistedFreeSections, Range<u64>) {
    support::write_c_persisted_with_a_hole(
        path,
        Driver::Sec2,
        Sizeof::Bytes8,
        Sizeof::Bytes8,
        userblock,
    );
    let file = File::open(path).unwrap();
    let mut superblock = file.superblock().clone();
    let free = file.persisted_free_sections().unwrap().unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let base = superblock.base_address();
    let mut bytes = std::fs::read(path).unwrap();
    let (header_at, header) = file
        .file_space_info()
        .unwrap()
        .unwrap()
        .manager_addrs()
        .iter()
        .filter_map(|&addr| match addr {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .map(|stored| {
            let at = usize::try_from(base.resolve(stored).unwrap().get()).unwrap();
            (
                at,
                FreeSpaceManagerHeader::parse(widths, &bytes[at..]).unwrap(),
            )
        })
        .find(|(_, header)| (header.total_space(), header.total_sections()) == (1600, 1))
        .unwrap();
    drop(file);
    let used = usize::try_from(header.section_list_used()).unwrap();
    let list_at = usize::try_from(base.resolve(header.section_list_addr()).unwrap().get()).unwrap();
    let list = bytes[list_at..list_at + used].to_vec();
    let new_addr = base
        .relative(PhysicalAddress::new(u64::try_from(bytes.len()).unwrap()))
        .unwrap();
    bytes.extend_from_slice(&list);
    bytes.extend_from_slice(&[0xA5; 16]);
    let allocated = header.section_list_used() + 16;
    test_util::bytes::set_slice_at(
        &mut bytes,
        header_at + SECTION_LIST_ADDR_AT,
        &new_addr.get().to_le_bytes(),
    );
    test_util::bytes::set_slice_at(
        &mut bytes,
        header_at + SECTION_LIST_ALLOCATED_AT,
        &allocated.to_le_bytes(),
    );
    let header_len = usize::try_from(hdf5_pure_format::__private::free_space_manager_header_len(
        widths,
    ))
    .unwrap();
    test_util::checksum::restamp(&mut bytes, header_at, header_len);
    superblock.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let encoded = hdf5_pure_format::__private::write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    let at = usize::try_from(userblock).unwrap();
    bytes[at..at + encoded.len()].copy_from_slice(&encoded);
    std::fs::write(path, &bytes).unwrap();

    let header = FreeSpaceManagerHeader::parse(widths, &bytes[header_at..]).unwrap();
    assert_eq!(
        (header.section_list_used(), header.section_list_allocated()),
        (u64::try_from(list.len()).unwrap(), allocated)
    );
    let start = base.resolve(new_addr).unwrap().get();
    (free, start..start + allocated)
}

#[rstest]
#[case::header_version(ManagerBlock::Header, 4, vec![1], "the header version is 1, not 0")]
#[case::header_section_count(
    ManagerBlock::Header,
    14,
    vec![0xFF; 8],
    "the header's section count is 18446744073709551615, its serialized section count 1 and its \
     unserialized section count 0, and the file client serializes every section"
)]
#[case::section_list_version(
    ManagerBlock::SectionList,
    4,
    vec![1],
    "the section list version is 1, not 0"
)]
fn a_libhdf5_manager_with_an_invalid_field_is_reported_and_seeds_no_free_space(
    #[case] block: ManagerBlock,
    #[case] at: usize,
    #[case] value: Vec<u8>,
    #[case] reason: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_invalid_manager.h5");
    let freed = support::write_c_persisted_with_a_hole(
        &path,
        Driver::Sec2,
        Sizeof::Bytes8,
        Sizeof::Bytes8,
        0,
    );
    assert!(
        reusable_free_space(&path)
            .iter()
            .any(|&(addr, len)| addr <= freed && freed + 1600 <= addr + len),
        "the premise: an editable open seeds the deleted dataset's storage at {freed}"
    );
    let range = deleted_dataset_manager_block(&path, block);
    let mut bytes = std::fs::read(&path).unwrap();
    test_util::bytes::set_slice_at(&mut bytes, range.start + at, &value);
    test_util::checksum::restamp(&mut bytes, range.start, range.len());
    std::fs::write(&path, &bytes).unwrap();

    let err = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap_err();
    if at == 4 {
        assert!(
            matches!(err, Error::Format(FormatError::UnsupportedVersion(1))),
            "{err:?}"
        );
    } else {
        let Error::Format(FormatError::InvalidFreeSpaceManager(message)) = &err else {
            panic!("expected InvalidFreeSpaceManager, got {err:?}");
        };
        assert_eq!(message, reason);
    }
    assert_eq!(reusable_free_space(&path), Vec::new());
}

#[test]
fn a_libhdf5_section_list_whose_checksum_does_not_match_is_reported_and_seeds_no_free_space() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_section_list_checksum.h5");
    support::write_c_persisted_with_a_hole(&path, Driver::Sec2, Sizeof::Bytes8, Sizeof::Bytes8, 0);
    let range = deleted_dataset_manager_block(&path, ManagerBlock::SectionList);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = range.end - 4;
    let stored = u32::from_le_bytes(bytes[at..range.end].try_into().unwrap());
    test_util::bytes::set_slice_at(&mut bytes, at, &(!stored).to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    let err = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap_err();
    let Error::Format(FormatError::ChecksumMismatch { expected, computed }) = err else {
        panic!("expected ChecksumMismatch, got {err:?}");
    };
    assert_eq!((expected, computed), (!stored, stored));
    assert_eq!(reusable_free_space(&path), Vec::new());
}

#[test]
fn an_editor_never_frees_the_live_bytes_a_libhdf5_header_points_to_as_its_section_list() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_header_into_live_data.h5");
    support::write_c_persisted_with_a_hole(&path, Driver::Sec2, Sizeof::Bytes8, Sizeof::Bytes8, 0);
    let live = libhdf5::File::open(&path)
        .unwrap()
        .dataset("a")
        .unwrap()
        .offset()
        .unwrap();
    let pointed_to = live + 16..live + 80;
    let header = deleted_dataset_manager_block(&path, ManagerBlock::Header);
    let mut bytes = std::fs::read(&path).unwrap();
    for (at, value) in [
        (SECTION_LIST_ADDR_AT, pointed_to.start),
        (SECTION_LIST_USED_AT, pointed_to.end - pointed_to.start),
        (SECTION_LIST_ALLOCATED_AT, pointed_to.end - pointed_to.start),
    ] {
        test_util::bytes::set_slice_at(&mut bytes, header.start + at, &value.to_le_bytes());
    }
    test_util::checksum::restamp(&mut bytes, header.start, header.len());
    std::fs::write(&path, &bytes).unwrap();

    let err = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap_err();
    let Error::Format(FormatError::InvalidFreeSpaceManager(message)) = &err else {
        panic!("expected InvalidFreeSpaceManager, got {err:?}");
    };
    assert_eq!(
        *message,
        format!(
            "the section list signature is \"{}\", not \"FSSE\"",
            1i32.to_ne_bytes().escape_ascii()
        )
    );
    let session = File::open_rw(&path).unwrap();
    session.root().delete("big").unwrap();
    for round in 0..3 {
        session
            .root()
            .create_dataset(&format!("added{round}"), |b| {
                b.with_data::<i32>(&[round; 16]);
            })
            .unwrap();
        session.commit().unwrap();
        let free = session.reusable_free_sections().unwrap();
        assert!(
            !free
                .sections()
                .iter()
                .any(|section| section.address().get() < pointed_to.end
                    && pointed_to.start < section.end_address().get()),
            "after commit {round}, the free regions {free:?} reach the {pointed_to:?} the header points to"
        );
    }
    session.close().unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    for (name, value) in [("a", 1), ("c", 3)] {
        assert_eq!(
            file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            vec![value; 400]
        );
    }
}

#[test]
fn a_libhdf5_section_list_of_another_header_is_reported_and_neither_seeded_nor_reclaimed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_section_list_of_another_header.h5");
    support::write_c_persisted_with_a_hole(&path, Driver::Sec2, Sizeof::Bytes8, Sizeof::Bytes8, 0);
    let header = deleted_dataset_manager_block(&path, ManagerBlock::Header);
    let list = deleted_dataset_manager_block(&path, ManagerBlock::SectionList);
    let mut bytes = std::fs::read(&path).unwrap();
    test_util::bytes::set_slice_at(
        &mut bytes,
        list.start + SECTION_LIST_HEADER_ADDR_AT,
        &0u64.to_le_bytes(),
    );
    test_util::checksum::restamp(&mut bytes, list.start, list.len());
    std::fs::write(&path, &bytes).unwrap();

    let err = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap_err();
    let Error::Format(FormatError::InvalidFreeSpaceManager(message)) = &err else {
        panic!("expected InvalidFreeSpaceManager, got {err:?}");
    };
    assert_eq!(
        *message,
        format!(
            "the section list belongs to the header at 0, not to the header at {}",
            header.start
        )
    );
    assert_eq!(reusable_free_space(&path), Vec::new());
    let session = File::open_rw(&path).unwrap();
    session
        .root()
        .create_dataset("added", |b| {
            b.with_data::<i32>(&[7; 16]);
        })
        .unwrap();
    session.commit().unwrap();
    let free = session.reusable_free_sections().unwrap();
    session.close().unwrap();
    let list_addr = u64::try_from(list.start).unwrap();
    let list_end = u64::try_from(list.end).unwrap();
    assert!(
        !free
            .sections()
            .iter()
            .any(|section| section.address().get() < list_end
                && list_addr < section.end_address().get()),
        "the free regions {free:?} reach the section list at {list:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap()[list.clone()], bytes[list]);
}

/// A block of a free-space manager.
#[derive(Clone, Copy, Debug)]
enum ManagerBlock {
    Header,
    SectionList,
}

/// Returns the range of the file at `path` that `block` takes, of the manager libhdf5 wrote at
/// 8-byte widths for the 1600 bytes of the deleted dataset.
fn deleted_dataset_manager_block(path: &Path, block: ManagerBlock) -> Range<usize> {
    let manager_addrs = File::open(path)
        .unwrap()
        .file_space_info()
        .unwrap()
        .unwrap()
        .manager_addrs()
        .to_vec();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let (fshd_at, header) = manager_addrs
        .into_iter()
        .filter_map(|addr| match addr {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .map(|stored| {
            let at = usize::try_from(stored.get()).unwrap();
            (
                at,
                FreeSpaceManagerHeader::parse(widths, &bytes[at..]).unwrap(),
            )
        })
        .find(|(_, header)| (header.total_space(), header.total_sections()) == (1600, 1))
        .expect("libhdf5 records the deleted dataset's storage in a manager of its own");
    let (at, len) = match block {
        ManagerBlock::Header => (
            fshd_at,
            hdf5_pure_format::__private::free_space_manager_header_len(widths),
        ),
        ManagerBlock::SectionList => (
            usize::try_from(header.section_list_addr().get()).unwrap(),
            header.section_list_used(),
        ),
    };
    at..at + usize::try_from(len).unwrap()
}

/// Returns the free regions an editable open of the file at `path` seeds its session with.
fn reusable_free_space(path: &Path) -> Vec<(u64, u64)> {
    session::open_rw(path)
        .unwrap()
        .reusable_free_sections()
        .unwrap()
        .sections()
        .iter()
        .map(|section| {
            let address: PhysicalAddress = section.address();
            (address.get(), section.length().get())
        })
        .collect()
}

/// The offset of the "Address of Serialized Section List" field in a manager header with 8-byte
/// addresses and lengths.
const SECTION_LIST_ADDR_AT: usize = free_space::SIGNATURE.len() + 1 + 1 + 4 * 8 + 4 * 2 + 8;
/// The offset of the "Size of Serialized Section List Used" field in a manager header with 8-byte
/// addresses and lengths.
const SECTION_LIST_USED_AT: usize = SECTION_LIST_ADDR_AT + 8;
/// The offset of the "Allocated Size of Serialized Section List" field in a manager header with
/// 8-byte addresses and lengths.
const SECTION_LIST_ALLOCATED_AT: usize = SECTION_LIST_USED_AT + 8;
/// The offset of the "Free-space Manager Header Address" field in a section list.
const SECTION_LIST_HEADER_ADDR_AT: usize = free_space::SECTIONS_SIGNATURE.len() + 1;

//! Persisted free-space section and manager metadata checks against libhdf5.

use std::fs;
use std::path::Path;

use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FreeSection;
use hdf5_pure_engine::FreeSpaceManagerRole;
use hdf5_pure_engine::PersistedFreeSections;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
use libhdf5_sys::h5f::{self, H5F_info2_t};

use super::section_map::{self, OracleError, SectionMap};
use crate::file_space;

/// Asserts persisted manager allocation sizes against file headers and a fresh C handle.
///
/// Returns the independently calculated on-disk total. Opens `path` read-only in each library
/// and checks that the file bytes remain unchanged.
///
/// The version 0 `FSHD` header has 18 fixed bytes, one address, and seven lengths, as defined
/// in "Free-space Index" of the [format specification, version 4.0][spec].
///
/// # Panics
///
/// Panics if file inspection fails, either library's count differs from the allocation sizes,
/// or the file bytes change during inspection.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
pub fn assert_manager_metadata_bytes(path: &Path) -> u64 {
    let bytes = fs::read(path).unwrap();
    let reader = File::open(path).unwrap();
    let report = reader.persisted_free_sections().unwrap();
    let widths = FormatWidths {
        offsets: reader.superblock().offset_size(),
        lengths: reader.superblock().length_size(),
    };
    let header_bytes = 18 + u64::from(widths.offsets.get()) + 7 * u64::from(widths.lengths.get());
    let expected = report.as_ref().map_or(0, |report| {
        let expected = report
            .managers()
            .iter()
            .map(|manager| {
                let address =
                    usize::try_from(reader.resolve_address(manager.address()).unwrap().get())
                        .unwrap();
                let header = FreeSpaceManagerHeader::parse(widths, &bytes[address..]).unwrap();
                let allocated = if header.section_list_addr().is_undefined(widths.offsets) {
                    0
                } else {
                    header.section_list_allocated()
                };
                assert_eq!(
                    manager.metadata_bytes(),
                    header_bytes + allocated,
                    "{path:?}"
                );
                header_bytes + allocated
            })
            .sum::<u64>();
        assert_eq!(report.manager_metadata_bytes(), expected, "{path:?}");
        expected
    });
    reader.close().unwrap();
    let file = libhdf5::File::open(path).unwrap();
    // `H5MF_get_freespace` opens and closes managers started for its query (`H5MF.c`, HDF5 1.14.6).
    // `H5FS_size` uses allocated bytes with the section list unloaded (`H5FS.c`, HDF5 1.14.6).
    assert_eq!(
        c_manager_metadata_bytes(&file).unwrap(),
        expected,
        "fresh handle; {path:?}"
    );
    file.close().unwrap();
    assert_eq!(
        fs::read(path).unwrap(),
        bytes,
        "metadata inspection; {path:?}"
    );
    expected
}

/// Checks supported persisted free-section inspection against libhdf5 for a closed file.
///
/// The caller closes every writing session before calling this function. Compares buffered
/// and streaming [`File::persisted_free_sections`] reports with `H5Fget_free_sections` and
/// `H5Fget_freespace`. Checks each manager against its recorded slot and encoded contents,
/// verifies combined and per-manager totals, and compares the complete file bytes before
/// and after observation. Runs without collecting ownership accounting.
///
/// # Panics
///
/// Panics if either library reports an error, metadata cannot be read or parsed, reports or
/// manager records disagree, or observation changes the file bytes.
#[track_caller]
pub fn assert_persisted_sections(path: &Path) {
    let bytes = fs::read(path).unwrap();
    let reader = File::from_bytes(bytes.clone()).unwrap();
    let report = reader.persisted_free_sections().unwrap();
    let streamed = File::open(path).unwrap().persisted_free_sections().unwrap();
    assert_eq!(report, streamed, "buffered/streamed sections; {path:?}");
    let configured = reader
        .file_space_info()
        .unwrap()
        .is_some_and(|info| info.persist());
    assert_eq!(report.is_some(), configured, "persistence; {path:?}");
    let boundary =
        reader.superblock().eof_address().get() - reader.superblock().base_address().get();
    let rust = report
        .as_ref()
        .map(|report| section_pairs(report.sections()))
        .unwrap_or_default();
    if let Some(report) = &report {
        assert_manager_sections(&reader, report, &bytes);
    }
    reader.close().unwrap();
    let file = libhdf5::File::open(path).unwrap();
    let c = SectionMap::new(
        "libhdf5",
        file_space::libhdf5_free_sections(&file).unwrap(),
        boundary,
    )
    .unwrap();
    let rust = SectionMap::new("supported API", rust, boundary).unwrap();
    rust.compare(&c)
        .unwrap_or_else(|error| panic!("supported all-manager sections; {path:?}: {error:?}"));
    let (c_bytes, _) = c_sizes(&file).unwrap();
    assert_eq!(rust.bytes(), c_bytes, "H5Fget_freespace; {path:?}");
    if let Some(report) = report {
        assert_eq!(
            report.section_count(),
            c.sections().len(),
            "count; {path:?}"
        );
        assert_eq!(report.free_bytes(), c.bytes(), "section bytes; {path:?}");
        assert_eq!(
            report.section_count(),
            report
                .managers()
                .iter()
                .map(|manager| manager.free_sections().section_count())
                .sum::<usize>(),
            "manager section counts; {path:?}"
        );
        assert_eq!(
            report.free_bytes(),
            report
                .managers()
                .iter()
                .map(|manager| manager.free_sections().free_bytes())
                .sum::<u64>(),
            "manager byte totals; {path:?}"
        );
    }
    file.close().unwrap();
    assert!(
        bytes == fs::read(path).unwrap(),
        "observation changed bytes; {path:?}"
    );
}

/// Checks stored coordinates and returns address-length pairs for comparison.
pub(super) fn section_pairs<'a>(
    sections: impl IntoIterator<Item = &'a FreeSection<RelativeAddress>>,
) -> Vec<(u64, u64)> {
    sections
        .into_iter()
        .map(|section| {
            let _: RelativeAddress = section.address();
            (section.address().get(), section.length().get())
        })
        .collect()
}

/// Returns the C free-space total followed by the physical file length, in bytes.
///
/// Calls `H5Fget_freespace` and `H5Fget_filesize` independently of section enumeration.
///
/// # Errors
///
/// Returns [`OracleError::C`] if either C call fails.
pub(super) fn c_sizes(file: &libhdf5::File) -> Result<(u64, u64), OracleError> {
    libhdf5::sync::sync(|| {
        // SAFETY: The library lock serializes access and `file` retains a live file identifier.
        let free = unsafe { h5f::H5Fget_freespace(file.id()) };
        let free =
            u64::try_from(free).map_err(|_error| section_map::c_error("H5Fget_freespace"))?;
        let mut size = 0;
        // SAFETY: The library lock serializes access, the file is live and `size` is writable.
        if unsafe { h5f::H5Fget_filesize(file.id(), &mut size) } < 0 {
            return Err(section_map::c_error("H5Fget_filesize"));
        }
        Ok((free, size))
    })
}

fn c_manager_metadata_bytes(file: &libhdf5::File) -> libhdf5::Result<u64> {
    libhdf5::sync::sync(|| {
        let mut info = H5F_info2_t::default();
        // SAFETY: The library lock serializes access. The file owns a valid identifier, and info
        // is writable storage of the type `H5Fget_info2` requires for the duration of the call.
        libhdf5::h5check(unsafe { h5f::H5Fget_info2(file.id(), &mut info) })?;
        Ok(info.free.meta_size)
    })
}

/// Checks reported manager slots, roles, counts, bytes, and sections against encoded metadata.
fn assert_manager_sections(file: &File, report: &PersistedFreeSections, bytes: &[u8]) {
    let info = file.file_space_info().unwrap().unwrap();
    let defined = info
        .manager_addrs()
        .iter()
        .enumerate()
        .filter_map(|(slot, &address)| match address {
            DecodedRelativeAddress::Defined(address) => Some((slot, address)),
            DecodedRelativeAddress::Undefined => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        report
            .managers()
            .iter()
            .map(|manager| (manager.slot(), manager.address()))
            .collect::<Vec<_>>(),
        defined
    );
    let widths = FormatWidths {
        offsets: file.superblock().offset_size(),
        lengths: file.superblock().length_size(),
    };
    for manager in report.managers() {
        let expected_role = match info.strategy() {
            FileSpaceStrategy::FsmAggr => FSM_AGGR_ROLES.get(manager.slot()),
            FileSpaceStrategy::Page => PAGE_ROLES.get(manager.slot()),
            FileSpaceStrategy::Aggr | FileSpaceStrategy::None => None,
        }
        .copied()
        .unwrap_or(FreeSpaceManagerRole::Unknown);
        assert_eq!(manager.role(), expected_role, "slot {}", manager.slot());
        let address =
            usize::try_from(file.resolve_address(manager.address()).unwrap().get()).unwrap();
        let header = FreeSpaceManagerHeader::parse(widths, &bytes[address..]).unwrap();
        let sections = manager.free_sections();
        assert_eq!(
            u64::try_from(sections.section_count()).unwrap(),
            header.total_sections()
        );
        assert_eq!(sections.free_bytes(), header.total_space());
        if header.total_sections() == 0 {
            assert_eq!(sections.sections(), []);
            continue;
        }
        let start = usize::try_from(
            file.resolve_address(header.section_list_addr())
                .unwrap()
                .get(),
        )
        .unwrap();
        let used = usize::try_from(header.section_list_used()).unwrap();
        let encoded = format::parse_section_info(
            widths,
            &bytes[start..start + used],
            manager.address(),
            &header,
        )
        .unwrap();
        let mut encoded = encoded
            .iter()
            .map(|section| (section.addr.get(), section.size))
            .collect::<Vec<_>>();
        encoded.sort_unstable();
        assert_eq!(
            section_pairs(sections),
            encoded,
            "encoded manager slot {}",
            manager.slot()
        );
    }
}

// `H5O__fsinfo_decode` in `H5Ofsinfo.c`, HDF5 2.2.0, maps version 0 slots to managers
// without paging.
const FSM_AGGR_ROLES: [FreeSpaceManagerRole; 6] = [FreeSpaceManagerRole::FsmAggr; 6];
// `H5F_mem_page_t` in `H5Fprivate.h`, HDF5 2.2.0, assigns metadata, raw, and generic indices
// 1, 3, and 7.
// `H5O__fsinfo_encode` in `H5Ofsinfo.c`, HDF5 2.2.0, stores each index minus one.
const PAGE_ROLES: [FreeSpaceManagerRole; 12] = [
    FreeSpaceManagerRole::PageSmallMetadata,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::PageSmallRawData,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::PageLargeGeneric,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
    FreeSpaceManagerRole::Unknown,
];

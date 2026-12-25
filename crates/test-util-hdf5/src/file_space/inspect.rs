//! File-space inspection helpers for pure-Rust and libhdf5 files.

#[cfg(feature = "__libhdf5-1.10")]
use core::ffi::c_int;
use core::ops::Range;
use std::path::Path;

use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_engine::{ContiguousStorage, File, Layout};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
#[cfg(feature = "libhdf5")]
use libhdf5::Dataset as Hdf5Dataset;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::File as Hdf5File;

#[cfg(feature = "__libhdf5-1.10")]
use crate::file_space_oracle::OracleError;

/// Returns the total zero-padding length of the persisted free-space section lists.
///
/// Requires equal used and allocated lengths for each list.
/// Compares the section records with their shortest serialization and checks the padding bytes.
///
/// # Panics
///
/// Panics if reading or parsing fails, a requirement is unmet, or padding contains a nonzero byte.
pub fn serialized_manager_padding(path: &Path) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let superblock = file.superblock();
    let info = file.file_space_info().unwrap().unwrap();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    info.manager_addrs()
        .iter()
        .enumerate()
        .filter_map(|(slot, &addr)| match addr {
            hdf5_pure_core::DecodedRelativeAddress::Defined(stored) => Some((slot, stored)),
            hdf5_pure_core::DecodedRelativeAddress::Undefined => None,
        })
        .map(|(slot, stored)| {
            let at = usize::try_from(file.resolve_address(stored).unwrap().get()).unwrap();
            let header = FreeSpaceManagerHeader::parse(widths, &bytes[at..]).unwrap();
            let list_addr = header.section_list_addr();
            let start = usize::try_from(file.resolve_address(list_addr).unwrap().get()).unwrap();
            let used = usize::try_from(header.section_list_used()).unwrap();
            let list = &bytes[start..start + used];
            let sections = format::parse_section_info(widths, list, stored, &header).unwrap();
            let class = match (info.strategy(), slot) {
                (FileSpaceStrategy::Page, PAGE_SMALL_METADATA_SLOT | PAGE_SMALL_RAW_SLOT) => {
                    format::SECTION_CLASS_SMALL
                }
                (FileSpaceStrategy::Page, PAGE_GENERIC_LARGE_SLOT) => format::SECTION_CLASS_LARGE,
                _ => format::SECTION_CLASS_SIMPLE,
            };
            let (_, minimal) =
                format::serialize_free_space_manager(widths, &sections, stored, list_addr, class)
                    .unwrap();
            assert_eq!(header.section_list_used(), header.section_list_allocated());
            let records_end = minimal.len() - SECTION_LIST_CHECKSUM_LEN;
            assert_eq!(&list[..records_end], &minimal[..records_end]);
            assert!(
                list[records_end..used - SECTION_LIST_CHECKSUM_LEN]
                    .iter()
                    .all(|&byte| byte == 0)
            );
            u64::try_from(list.len() - minimal.len()).unwrap()
        })
        .sum()
}

/// Asserts that the HDF5 logical end-of-file equals the physical file length.
///
/// # Panics
///
/// Panics if opening `path` or reading its metadata fails, or if the superblock EOF differs
/// from the physical file length.
#[track_caller]
pub fn assert_eof_matches_physical_size(path: &Path) {
    let file = File::open(path).unwrap();
    let eof = file.superblock().eof_address().get();
    let actual = std::fs::metadata(path).unwrap().len();
    assert_eq!(
        eof, actual,
        "superblock EOF must match the physical file size"
    );
}

/// Returns the external raw-data extents physically stored for a dataset.
///
/// Returns an empty vector for compact and unallocated datasets. Returns one extent for a
/// contiguous dataset, and one extent per stored chunk for a chunked dataset using each
/// chunk's stored size.
///
/// # Panics
///
/// Panics if opening `dataset` or reading its layout or chunk extents fails.
pub fn raw_extents(file: &File, dataset: &str) -> Vec<Range<u64>> {
    let dataset = file.dataset(dataset).unwrap();
    match dataset.layout().unwrap() {
        Layout::Contiguous {
            storage: ContiguousStorage::Allocated(address),
            size,
        } => core::iter::once(address.get()..address.get() + size).collect(),
        Layout::Chunked { .. } => dataset
            .chunks()
            .unwrap()
            .into_iter()
            .map(|chunk| chunk.address().get()..chunk.address().get() + chunk.storage_size())
            .collect(),
        Layout::Compact { .. } | Layout::Contiguous { .. } | Layout::Virtual | _ => Vec::new(),
    }
}

/// Returns the allocated byte range of a contiguous dataset.
///
/// # Panics
///
/// Panics if opening `path` or reading its layout fails, or if the dataset does not use
/// allocated contiguous storage.
pub fn contiguous_extent(file: &File, path: &str) -> Range<u64> {
    let layout = file.dataset(path).unwrap().layout().unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = layout
    else {
        panic!("expected allocated contiguous storage, got {layout:?}");
    };
    address.get()..address.get() + size
}

/// Returns the allocated byte range of a contiguous dataset opened by the C library.
///
/// # Panics
///
/// Panics if `dataset` does not have an allocated contiguous offset.
#[cfg(feature = "libhdf5")]
pub fn libhdf5_contiguous_extent(dataset: &Hdf5Dataset) -> Range<u64> {
    let address = dataset.offset().unwrap();
    address..address + dataset.storage_size()
}

/// Enumerates free-space-manager sections through `H5Fget_free_sections`.
///
/// Returns `(stored_address, length)` pairs with base-relative addresses. The call uses
/// `H5FD_MEM_DEFAULT` to query all managers and preserves the C enumeration order. The caller can
/// construct a [`crate::file_space_oracle::SectionMap`] to sort and validate the records.
///
/// # Errors
///
/// Returns [`OracleError::C`] if a C call fails, [`OracleError::Allocation`] if the section
/// buffer cannot be allocated, or [`OracleError::Enumeration`] if the two calls report different
/// section counts.
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_free_sections(file: &Hdf5File) -> Result<Vec<(u64, u64)>, OracleError> {
    libhdf5::sync::sync(|| {
        // SAFETY: The library lock serializes access and `file` keeps the file open. With a null
        // buffer and a count of zero the call writes nothing and returns the number of sections.
        let count =
            unsafe { H5Fget_free_sections(file.id(), H5FD_MEM_DEFAULT, 0, core::ptr::null_mut()) };
        let count = crate::file_space_oracle::enumeration_count(count)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut sections = Vec::new();
        sections
            .try_reserve_exact(count)
            .map_err(|_error| OracleError::Allocation { count })?;
        sections.resize(count, SectionInfo { addr: 0, size: 0 });
        // SAFETY: The library lock serializes access, `file` keeps the file open, and
        // `sections` holds `count` writable records of the layout `H5F_sect_info_t` has.
        let written = unsafe {
            H5Fget_free_sections(file.id(), H5FD_MEM_DEFAULT, count, sections.as_mut_ptr())
        };
        crate::file_space_oracle::enumeration_complete(count, written)?;
        Ok(sections
            .into_iter()
            .map(|section| (section.addr, section.size))
            .collect())
    })
}

// `H5F_sect_info_t` in `H5Fpublic.h`, HDF5 1.14.6: a `haddr_t` address and an `hsize_t` size,
// both 64-bit.
#[cfg(feature = "__libhdf5-1.10")]
#[derive(Clone, Copy)]
#[repr(C)]
struct SectionInfo {
    addr: u64,
    size: u64,
}

// `H5O__fsinfo_encode` in `H5Ofsinfo.c`, HDF5 2.2.0, writes the `H5F_MEM_PAGE_META` address first.
const PAGE_SMALL_METADATA_SLOT: usize = 0;
// `H5O__fsinfo_encode` in `H5Ofsinfo.c`, HDF5 2.2.0, writes the `H5F_MEM_PAGE_DRAW` address third.
const PAGE_SMALL_RAW_SLOT: usize = 2;
// `H5O__fsinfo_encode` in `H5Ofsinfo.c`, HDF5 2.2.0, writes the `H5F_MEM_PAGE_GENERIC` address seventh.
const PAGE_GENERIC_LARGE_SLOT: usize = 6;

/// The checksum length of a version 0 section list, defined in "Free-space Index" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
const SECTION_LIST_CHECKSUM_LEN: usize = 4;

// `H5FD_MEM_DEFAULT` of the `H5F_mem_t` enumeration in `H5Fpublic.h`, HDF5 1.14.6, which selects
// the sections of every allocation type.
#[cfg(feature = "__libhdf5-1.10")]
const H5FD_MEM_DEFAULT: c_int = 0;

// `H5Fget_free_sections` in `H5F.c`, HDF5 1.14.6, takes a 64-bit file ID, an `H5F_mem_t`
// enumeration, a `size_t` count and a section buffer, and returns an `ssize_t`.
#[cfg(feature = "__libhdf5-1.10")]
unsafe extern "C" {
    fn H5Fget_free_sections(
        file_id: i64,
        mem_type: c_int,
        nsects: usize,
        sect_info: *mut SectionInfo,
    ) -> isize;
}

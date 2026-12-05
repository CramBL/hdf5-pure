//! Reads persisted free-space manager headers and section lists into decoded sections and
//! checked physical ranges.

#[cfg(not(feature = "std"))]
use alloc::format;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;

#[cfg(test)]
use crate::address::BaseAddress;
#[cfg(test)]
use crate::address::BaseAddressExt;
use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::source::PhysicalView;
#[cfg(test)]
use crate::width::FormatWidths;

/// Reads the free sections of the managers at `manager_addrs` from the file `data`.
///
/// Adds `base`, the file's base address, to every address the file stores. Skips an undefined
/// manager address, and a manager whose section list address is undefined.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `base` and a stored address sum past `u64::MAX`,
/// [`FormatError::ValueTooLargeForPlatform`] if a position in the file or the length of a section
/// list does not fit a `usize`, [`FormatError::InvalidFreeSpaceManager`] if a header or any part
/// of a section list's allocation is past the end of `data`, and the errors of
/// [`FreeSpaceManagerHeader::parse`] and
/// [`parse_section_info`](hdf5_pure_format::__private::parse_section_info) for each block it reads.
#[cfg(test)]
pub(super) fn read_persisted_sections_from_slice(
    data: &[u8],
    widths: FormatWidths,
    base: BaseAddress,
    manager_addrs: &[DecodedStoredAddress],
) -> Result<Vec<FreeSection>, FormatError> {
    let mut sections = Vec::new();
    for &addr in manager_addrs {
        let DecodedStoredAddress::Defined(addr) = addr else {
            continue;
        };
        let a = base.resolve(addr)?.get().to_usize()?;
        let header = FreeSpaceManagerHeader::parse(
            widths,
            data.get(a..).ok_or_else(|| {
                FormatError::InvalidFreeSpaceManager(format!(
                    "the header at {a} is past the end of the file, {} bytes long",
                    data.len()
                ))
            })?,
        )?;
        if header.section_list_addr().is_undefined(widths.offsets) {
            continue;
        }
        let fa = base.resolve(header.section_list_addr())?.get().to_usize()?;
        let used = header.section_list_used().to_usize()?;
        let allocated = header.section_list_allocated().to_usize()?;
        fa.checked_add(allocated)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| {
                FormatError::InvalidFreeSpaceManager(format!(
                    "the section list allocation at {fa}, {allocated} bytes long, runs past the \
                     end of the file, {} bytes long",
                    data.len()
                ))
            })?;
        let block = fa
            .checked_add(used)
            .and_then(|end| data.get(fa..end))
            .ok_or_else(|| {
                FormatError::InvalidFreeSpaceManager(format!(
                    "the section list at {fa}, {used} bytes long, runs past the end of the file, \
                     {} bytes long",
                    data.len()
                ))
            })?;
        sections.extend(hdf5_pure_format::__private::parse_section_info(
            widths, block, addr, &header,
        )?);
    }
    Ok(sections)
}

/// Recovered free sections and checked physical ranges of their manager header and section-list
/// allocations.
pub(crate) type PersistedSections = (Vec<FreeSection>, Vec<FileRange>);

/// Recovers free sections and complete manager allocations through a [`PhysicalView`].
///
/// Resolves stored addresses using the view's address map and skips undefined manager or
/// section-list addresses. Reads each section list's used bytes and records its allocated
/// length for reclamation.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if an address conversion or allocation end overflows,
/// [`FormatError::InvalidFreeSpaceManager`] if a section list allocation exceeds the source
/// length, and [`FormatError::ValueTooLargeForPlatform`] if a required read length exceeds
/// [`usize::MAX`]. Returns source read errors and the errors of [`FreeSpaceManagerHeader::parse`]
/// and [`parse_section_info`](hdf5_pure_format::__private::parse_section_info) for each block.
pub(crate) fn read_persisted_sections(
    view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    manager_addrs: &[DecodedStoredAddress],
) -> Result<PersistedSections, FormatError> {
    let widths = view.widths();
    let mut sections = Vec::new();
    let blocks = read_persisted_with_sections(view, manager_addrs, |address, header, bytes| {
        sections.extend(hdf5_pure_format::__private::parse_section_info(
            widths, bytes, address, header,
        )?);
        Ok(())
    })?;
    Ok((sections, blocks))
}

/// Recovers complete physical manager allocations without retaining free-section records.
///
/// Skips undefined manager addresses. Includes each manager header even when its section-list
/// address is undefined. Checks each section list's complete allocation against the source length,
/// reads its used bytes, and checks its free-section records.
///
/// # Errors
///
/// Returns the address-conversion, source-read, and parsing errors of
/// [`read_persisted_sections`].
pub(crate) fn read_persisted_allocations(
    view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    manager_addrs: &[DecodedStoredAddress],
) -> Result<Vec<FileRange>, FormatError> {
    let widths = view.widths();
    read_persisted_with_sections(view, manager_addrs, |address, header, bytes| {
        hdf5_pure_format::__private::visit_section_info(
            widths,
            bytes,
            address,
            header,
            |_section| {},
        )
    })
}

/// Reads manager headers and used section-list bytes while recording complete physical ranges.
///
/// Calls `read_sections` with each defined section list's stored header address, parsed header,
/// and used bytes. Checks the full allocation against the source length before reading the list.
///
/// # Errors
///
/// Returns the callback's error or the address-conversion, source-read, and header-parsing errors
/// of [`read_persisted_sections`].
fn read_persisted_with_sections(
    view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    manager_addrs: &[DecodedStoredAddress],
    mut read_sections: impl FnMut(
        StoredAddress,
        &FreeSpaceManagerHeader,
        &[u8],
    ) -> Result<(), FormatError>,
) -> Result<Vec<FileRange>, FormatError> {
    let widths = view.widths();
    let context = view.format();
    let src = view.reader();
    let mut blocks = Vec::new();
    let hdr_len = hdf5_pure_format::__private::free_space_manager_header_len(widths);
    for &addr in manager_addrs {
        let DecodedStoredAddress::Defined(addr) = addr else {
            continue;
        };
        let a = context.to_physical(addr)?;
        let fshd = src.read_bytes(a, hdr_len.to_usize()?)?;
        let header = FreeSpaceManagerHeader::parse(widths, &fshd)?;
        blocks.push(FileRange::new(a, hdr_len)?);
        if header.section_list_addr().is_undefined(widths.offsets) {
            continue;
        }
        let fa = context.to_physical(header.section_list_addr())?;
        let used = header.section_list_used();
        let allocated = header.section_list_allocated();
        let range = FileRange::new(fa, allocated)?;
        if range.end().get() > src.len() {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the section list allocation at {}, {allocated} bytes long, runs past the end of \
                 the file, {} bytes long",
                fa.get(),
                src.len()
            )));
        }
        let block = src.read_bytes(fa, used.to_usize()?)?;
        read_sections(addr, &header, &block)?;
        blocks.push(range);
    }
    Ok(blocks)
}

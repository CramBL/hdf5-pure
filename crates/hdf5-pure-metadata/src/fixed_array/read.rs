//! Fixed Array traversal through checked stored-coordinate range reads.
//!
//! [`read_chunks`] reads unpaged entry windows or initialized pages. With the `checksum` feature,
//! the reader verifies the entire unpaged block in bounded reads before visiting any records.

use alloc::vec::Vec;
use core::iter;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion, ReadAt};
use hdf5_pure_core::{AddressRange, BaseAddress, FormatError, MetadataBytes, StoredAddress};
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::FixedArrayDataBlock;
use hdf5_pure_format::__private::FixedArrayElements;
use hdf5_pure_format::__private::FixedArrayHeader;
use hdf5_pure_format::__private::FixedArrayHeaderLocator;
use hdf5_pure_format::__private::FixedArrayUnpaged;
use hdf5_pure_format::__private::FormatWidths;
#[cfg(feature = "checksum")]
use hdf5_pure_format::__private::JenkinsLookup3;
use hdf5_pure_format::__private::Narrow;

use crate::address::AddressMap;

/// Reads the Fixed Array at `address` and calls `visit` with the slot and the record of each
/// element that stores a chunk address.
///
/// A record of an unfiltered chunk has `chunk_byte_size` as its stored size. An array whose header
/// stores the undefined data block address has no chunks, and this function reads only its
/// header. With the `checksum` feature, the reader verifies the entire unpaged block before
/// calling `visit`, then reads its entries in bounded windows.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`],
/// [`FormatError::UnexpectedSourceEof`] if the file ends inside the header, the data block, or a
/// page, [`FormatError::ValueTooLargeForPlatform`] if a read length does not fit in a `usize`,
/// and, with the `checksum` feature, [`FormatError::ChecksumMismatch`] if the unpaged block's
/// checksum does not match. Returns read errors from [`ReadAt`], the errors
/// [`FixedArrayHeaderLocator::parse`],
/// [`FixedArrayDataBlockRef::parse`](hdf5_pure_format::__private::FixedArrayDataBlockRef::parse),
/// [`FixedArrayDataBlockRef::parse_unpaged_prefix`][unpaged],
/// and [`FixedArrayPageRef::parse`](hdf5_pure_format::__private::FixedArrayPageRef::parse)
/// return, and the error `visit` returns.
///
/// [unpaged]: hdf5_pure_format::__private::FixedArrayDataBlockRef::parse_unpaged_prefix
pub fn read_chunks(
    file: &(impl ReadAt<StoredAddress> + ?Sized),
    widths: FormatWidths,
    address: StoredAddress,
    chunk_byte_size: u64,
    mut visit: impl FnMut(u64, ChunkRecord) -> Result<(), FormatError>,
) -> Result<(), FormatError> {
    let Some(block) = read_header(file, widths, address)?.data_block() else {
        return Ok(());
    };
    let mut visit_elements = |elements: FixedArrayElements<'_>| {
        elements.records(chunk_byte_size).try_for_each(|record| {
            let (slot, record) = record?;
            visit(slot, record)
        })
    };
    if let Some(range) = block.unpaged_prefix_range()? {
        let bytes = read_stored_range(file, range)?;
        let unpaged = block.parse_unpaged_prefix(FileRegion::new(range, &bytes)?)?;
        verify_unpaged(file, unpaged)?;
        let mut first_slot = 0;
        while let Some(window) = unpaged.window(first_slot, ENTRY_WINDOW_ENTRIES)? {
            let range = window.parse_range();
            let bytes = read_stored_range(file, range)?;
            visit_elements(window.parse(FileRegion::new(range, &bytes)?)?)?;
            first_slot = window.end_slot();
        }
        return Ok(());
    }
    let range = block.parse_range()?;
    let bytes = read_stored_range(file, range)?;
    match block.parse(FileRegion::new(range, &bytes)?)? {
        FixedArrayDataBlock::Elements(elements) => visit_elements(elements),
        FixedArrayDataBlock::PageBitmap(bitmap) => bitmap.pages().try_for_each(|page| {
            let page = page?;
            let range = page.parse_range();
            let bytes = read_stored_range(file, range)?;
            visit_elements(page.parse(FileRegion::new(range, &bytes)?)?)
        }),
    }
}

/// Returns the stored-coordinate ranges of the header and data block of the Fixed Array at
/// `address`.
///
/// The spans cover the index, without the chunks it points at, and this function reads only the
/// header. An array whose header stores the undefined data block address has the header's span
/// only.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`],
/// [`FormatError::UnexpectedSourceEof`] if the file ends inside the header,
/// [`FormatError::ValueTooLargeForPlatform`] if the header length does not fit in a `usize`, read
/// errors from [`ReadAt`], and the errors [`FixedArrayHeaderLocator::parse`] returns.
pub fn index_spans(
    file: &(impl ReadAt<StoredAddress> + ?Sized),
    widths: FormatWidths,
    address: StoredAddress,
) -> Result<Vec<AddressRange<StoredAddress>>, FormatError> {
    let header = read_header(file, widths, address)?;
    iter::once(header.range())
        .chain(header.data_block().map(|block| block.range()))
        .map(stored_range)
        .collect()
}

/// Reads and parses the header of the Fixed Array at `address`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`],
/// [`FormatError::UnexpectedSourceEof`] if the file ends inside the header,
/// [`FormatError::ValueTooLargeForPlatform`] if the header length does not fit in a `usize`, read
/// errors from [`ReadAt`], and the errors [`FixedArrayHeaderLocator::parse`] returns.
pub fn read_header(
    file: &(impl ReadAt<StoredAddress> + ?Sized),
    widths: FormatWidths,
    address: StoredAddress,
) -> Result<FixedArrayHeader, FormatError> {
    let locator = FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, address);
    let range = locator.parse_range()?;
    locator.parse(FileRegion::new(range, &read_stored_range(file, range)?)?)
}

/// Reads the trailing checksum and, with the `checksum` feature, verifies the prefix and entries.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`],
/// [`FormatError::UnexpectedSourceEof`] if the file ends inside the block,
/// [`FormatError::ValueTooLargeForPlatform`] if a read length does not fit in a `usize`, read
/// errors from [`ReadAt`], and, with the `checksum` feature, [`FormatError::ChecksumMismatch`] if
/// the checksum does not match.
fn verify_unpaged(
    file: &(impl ReadAt<StoredAddress> + ?Sized),
    unpaged: FixedArrayUnpaged,
) -> Result<(), FormatError> {
    let range = unpaged.checksum_range()?;
    let bytes = read_stored_range(file, range)?;
    #[cfg(feature = "checksum")]
    {
        let expected = u32::from_le_bytes(bytes.as_ref().try_into().map_err(|_error| {
            FormatError::Internal("a Fixed Array checksum does not have four bytes".into())
        })?);
        let range = unpaged.checksummed_range()?;
        let mut checksum = JenkinsLookup3::new(range.length());
        let mut start = range.start();
        while let Some(remaining) = range.end().checked_distance_from(start).filter(|&n| n > 0) {
            let window = FileRange::new(start, remaining.min(CHECKSUM_WINDOW_BYTES))?;
            checksum.update(&read_stored_range(file, window)?)?;
            start = window.end();
        }
        let computed = checksum.finish()?;
        if computed != expected {
            return Err(FormatError::ChecksumMismatch { expected, computed });
        }
    }
    #[cfg(not(feature = "checksum"))]
    drop(bytes);
    Ok(())
}

fn read_stored_range<'a>(
    file: &'a (impl ReadAt<StoredAddress> + ?Sized),
    range: FileRange,
) -> Result<MetadataBytes<'a>, FormatError> {
    let range = stored_range(range)?;
    file.read_metadata(range.start(), range.length().to_usize()?)
}

fn stored_range(range: FileRange) -> Result<AddressRange<StoredAddress>, FormatError> {
    AddressMap::from_effective_base(BaseAddress::ZERO).to_stored_range(range)
}

// The entry count is a nonzero constant.
pub(super) const ENTRY_WINDOW_ENTRIES: NonZeroUsize = NonZeroUsize::new(256).unwrap();
#[cfg(feature = "checksum")]
const CHECKSUM_WINDOW_BYTES: u64 = 4_096;

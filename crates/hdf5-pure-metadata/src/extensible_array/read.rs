//! Extensible Array traversal through checked stored-coordinate range reads.
//!
//! [`read_chunks`] reads the header and the index block, then each super block and each data block
//! that holds a slot below the header's "Max Index Set". Of a paged data block it reads the prefix
//! and the initialized pages, each run of adjacent ones in one read.

use alloc::vec;
use alloc::vec::Vec;
use core::iter::Peekable;

use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion, ReadAt};
use hdf5_pure_core::{AddressRange, BaseAddress, FormatError, MetadataBytes, RelativeAddress};
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::ExtensibleArray;
use hdf5_pure_format::__private::ExtensibleArrayDataBlock;
use hdf5_pure_format::__private::ExtensibleArrayDataBlockRef;
use hdf5_pure_format::__private::ExtensibleArrayElements;
use hdf5_pure_format::__private::ExtensibleArrayHeaderLocator;
use hdf5_pure_format::__private::ExtensibleArrayPageRef;
use hdf5_pure_format::__private::ExtensibleArrayPages;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow;

use crate::address::AddressMap;

/// Reads the Extensible Array at `address` and calls `visit` with the slot and the record of each
/// element that stores a chunk address.
///
/// A record of an unfiltered chunk has `chunk_byte_size` as its stored size. An array whose header
/// stores the undefined index block address has no chunks, and this function reads only its
/// header. Of the other blocks and pages, it reads the allocated blocks and the initialized pages
/// whose first slot is below the header's "Max Index Set".
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`].
/// Returns [`FormatError::UnexpectedSourceEof`] if the file ends inside a block or a page,
/// [`FormatError::ValueTooLargeForPlatform`] if a block does not fit a `usize`, and the error of a
/// failed read from [`ReadAt`]. Returns the errors [`ExtensibleArrayHeaderLocator::parse`],
/// [`ExtensibleArrayIndexBlockRef::parse`](hdf5_pure_format::__private::ExtensibleArrayIndexBlockRef::parse),
/// [`ExtensibleArraySuperBlockRef::parse`](hdf5_pure_format::__private::ExtensibleArraySuperBlockRef::parse),
/// [`ExtensibleArrayDataBlockRef::parse`], and [`ExtensibleArrayPageRef::parse`] return, and the
/// error `visit` returns.
pub fn read_chunks(
    file: &(impl ReadAt<RelativeAddress> + ?Sized),
    widths: FormatWidths,
    address: RelativeAddress,
    chunk_byte_size: u64,
    mut visit: impl FnMut(u64, ChunkRecord) -> Result<(), FormatError>,
) -> Result<(), FormatError> {
    let Some(index_block) = read_header(file, widths, address)?.index_block() else {
        return Ok(());
    };
    let mut visit_elements = |elements: ExtensibleArrayElements<'_>| {
        elements.records(chunk_byte_size).try_for_each(|record| {
            let (slot, record) = record?;
            visit(slot, record)
        })
    };
    let range = index_block.parse_range();
    let bytes = read_stored_range(file, range)?;
    let index_block = index_block.parse(FileRegion::new(range, &bytes)?)?;
    visit_elements(index_block.elements())?;
    for block in index_block.data_blocks() {
        let block = block?;
        if block.holds_set_slots() {
            read_data_block(file, block, &mut visit_elements)?;
        }
    }
    for super_block in index_block.super_blocks() {
        let super_block = super_block?;
        if !super_block.holds_set_slots() {
            continue;
        }
        let range = super_block.parse_range();
        let bytes = read_stored_range(file, range)?;
        for block in super_block
            .parse(FileRegion::new(range, &bytes)?)?
            .data_blocks()
        {
            let block = block?;
            if block.holds_set_slots() {
                read_data_block(file, block, &mut visit_elements)?;
            }
        }
    }
    Ok(())
}

/// Returns the stored-coordinate ranges of the header and every allocated block of the
/// Extensible Array at `address`.
///
/// The spans cover the index, without the chunks it points at, whatever the header's "Max Index
/// Set". This function reads the header, the index block, and each super block, and no data block.
/// An array whose header stores the undefined index block address has the header's span only.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`].
/// Returns [`FormatError::UnexpectedSourceEof`] if the file ends inside the header, the index block,
/// or a super block, [`FormatError::ValueTooLargeForPlatform`] if the index block or a super block
/// does not fit a `usize`, and read errors from [`ReadAt`]. Returns the errors
/// [`ExtensibleArrayHeaderLocator::parse`],
/// [`ExtensibleArrayIndexBlockRef::parse`](hdf5_pure_format::__private::ExtensibleArrayIndexBlockRef::parse),
/// and
/// [`ExtensibleArraySuperBlockRef::parse`](hdf5_pure_format::__private::ExtensibleArraySuperBlockRef::parse)
/// return.
pub fn index_spans(
    file: &(impl ReadAt<RelativeAddress> + ?Sized),
    widths: FormatWidths,
    address: RelativeAddress,
) -> Result<Vec<AddressRange<RelativeAddress>>, FormatError> {
    let header = read_header(file, widths, address)?;
    let mut spans = vec![stored_range(header.range())?];
    let Some(index_block) = header.index_block() else {
        return Ok(spans);
    };
    let range = index_block.parse_range();
    spans.push(stored_range(range)?);
    let bytes = read_stored_range(file, range)?;
    let index_block = index_block.parse(FileRegion::new(range, &bytes)?)?;
    for block in index_block.data_blocks() {
        spans.push(stored_range(block?.range())?);
    }
    for super_block in index_block.super_blocks() {
        let super_block = super_block?;
        let range = super_block.parse_range();
        spans.push(stored_range(range)?);
        let bytes = read_stored_range(file, range)?;
        for block in super_block
            .parse(FileRegion::new(range, &bytes)?)?
            .data_blocks()
        {
            spans.push(stored_range(block?.range())?);
        }
    }
    Ok(spans)
}

/// Reads and parses the header of the Extensible Array at `address`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if resolving a stored position exceeds [`u64::MAX`],
/// [`FormatError::UnexpectedSourceEof`] if the file ends inside the header,
/// [`FormatError::ValueTooLargeForPlatform`] if the header length does not fit in a `usize`, read
/// errors from [`ReadAt`], and the errors [`ExtensibleArrayHeaderLocator::parse`] returns.
pub fn read_header(
    file: &(impl ReadAt<RelativeAddress> + ?Sized),
    widths: FormatWidths,
    address: RelativeAddress,
) -> Result<ExtensibleArray, FormatError> {
    let locator = ExtensibleArrayHeaderLocator::new(widths, BaseAddress::ZERO, address);
    let range = locator.parse_range()?;
    locator.parse(FileRegion::new(range, &read_stored_range(file, range)?)?)
}

// Reads the prefix of a paged data block with the initialized pages that directly follow it, and
// each later run of adjacent initialized pages, with one read each, while the length of a read
// fits a `usize`. No uninitialized page is read.
fn read_data_block(
    file: &(impl ReadAt<RelativeAddress> + ?Sized),
    block: ExtensibleArrayDataBlockRef<'_>,
    visit_elements: &mut impl FnMut(ExtensibleArrayElements<'_>) -> Result<(), FormatError>,
) -> Result<(), FormatError> {
    let planned = block.pages()?;
    let (range, len) = extend_run(
        block.parse_range(),
        &mut planned
            .iter()
            .flat_map(ExtensibleArrayPages::pages)
            .peekable(),
    );
    let bytes = read_stored_range(file, range)?;
    let region = FileRegion::new(range, &bytes)?;
    let pages = match block.parse(region)? {
        ExtensibleArrayDataBlock::Elements(elements) => return visit_elements(elements),
        ExtensibleArrayDataBlock::Pages(pages) => pages,
    };
    let mut pending = pages.pages().peekable();
    visit_pages(region, pending.by_ref().take(len), visit_elements)?;
    loop {
        let run = pending.clone();
        let Some(first) = pending.next().transpose()? else {
            return Ok(());
        };
        let (range, len) = extend_run(first.parse_range(), &mut pending);
        let bytes = read_stored_range(file, range)?;
        visit_pages(
            FileRegion::new(range, &bytes)?,
            run.take(len + 1),
            visit_elements,
        )?;
    }
}

// Returns `run` extended by each next page that starts where it ends, and the number of pages it
// takes from `pending`.
fn extend_run(
    mut run: FileRange,
    pending: &mut Peekable<impl Iterator<Item = Result<ExtensibleArrayPageRef, FormatError>>>,
) -> (FileRange, usize) {
    let mut len = 0;
    while let Some(extended) = pending
        .peek()
        .and_then(|page| page.as_ref().ok())
        .and_then(|page| joined(run, page.parse_range()))
    {
        pending.next();
        run = extended;
        len += 1;
    }
    (run, len)
}

// Returns `run` with `page` appended, or `None` if `page` does not start where `run` ends or the
// joined length does not fit a `usize`.
pub(super) fn joined(run: FileRange, page: FileRange) -> Option<FileRange> {
    let len = run.length().checked_add(page.length())?;
    if page.start() != run.end() || len.to_usize().is_err() {
        return None;
    }
    FileRange::new(run.start(), len).ok()
}

/// Calls `visit_elements` with the elements of each page in `pages`, parsed from `region`.
fn visit_pages(
    region: FileRegion<'_>,
    mut pages: impl Iterator<Item = Result<ExtensibleArrayPageRef, FormatError>>,
    visit_elements: &mut impl FnMut(ExtensibleArrayElements<'_>) -> Result<(), FormatError>,
) -> Result<(), FormatError> {
    pages.try_for_each(|page| visit_elements(page?.parse(region)?))
}

fn read_stored_range<'a>(
    file: &'a (impl ReadAt<RelativeAddress> + ?Sized),
    range: FileRange,
) -> Result<MetadataBytes<'a>, FormatError> {
    let range = stored_range(range)?;
    file.read_metadata(range.start(), range.length().to_usize()?)
}

fn stored_range(range: FileRange) -> Result<AddressRange<RelativeAddress>, FormatError> {
    AddressMap::from_effective_base(BaseAddress::ZERO).to_stored_range(range)
}

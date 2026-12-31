//! Reads fractal heaps through stored sources and resident file bytes.

use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::__private::MetadataBytesExt as _;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::FractalHeapHeaderLocator;
use hdf5_pure_format::__private::FractalHeapIdView;
use hdf5_pure_format::__private::Narrow as _;

use crate::view::StoredBytes;

use super::decode::HeapObjectState;
use super::decode::HugeObjectReadLimits;

/// A source for heap metadata and separately allocated huge-object bytes.
///
/// The reader preserves physical ranges, borrows resident bytes, and retains any shared ownership
/// returned by [`ReadAt::read_metadata`].
#[derive(Debug)]
pub struct HeapSource<'a> {
    backing: Backing<'a>,
}

impl<'a> HeapSource<'a> {
    /// Borrows a stored view and preserves its metadata read operations.
    pub fn new(source: &'a dyn ReadAt<RelativeAddress>) -> Self {
        Self {
            backing: Backing::Stored(source),
        }
    }

    /// Creates a heap source that borrows resident file bytes.
    pub fn resident(source: StoredBytes<'a>) -> Self {
        Self {
            backing: Backing::Resident(source),
        }
    }

    pub(super) fn origin(&self) -> Result<PhysicalAddress, FormatError> {
        match self.backing {
            Backing::Resident(source) => source.metadata_origin(),
            Backing::Stored(source) => source.metadata_origin(),
        }
    }

    /// Reads heap metadata at physical file positions.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if a resident region is incomplete,
    /// [`FormatError::AddressBelowBase`] if a source range starts below its metadata origin,
    /// and errors from [`ReadAt::metadata_origin`] or [`ReadAt::read_metadata`].
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if a source read exceeds [`usize::MAX`].
    pub fn read_range(&self, range: FileRange) -> Result<MetadataBytes<'_>, FormatError> {
        match self.backing {
            Backing::Resident(source) => {
                let frame = source.metadata_frame();
                let region = FileRegion::new(frame.range(), frame.bytes())?.subregion(range)?;
                MetadataBytes::borrowed(region.range(), region.bytes())
            }
            Backing::Stored(source) => {
                let address =
                    BaseAddress::new(source.metadata_origin()?.get()).relative(range.start())?;
                source.read_metadata(address, range.length().to_usize()?)
            }
        }
    }

    /// Reads a huge-object allocation at physical file positions.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if a resident allocation is incomplete,
    /// and address and source errors from [`Self::read_range`].
    pub(super) fn read_huge_range(
        &self,
        range: FileRange,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        match self.backing {
            Backing::Resident(source) => {
                let address =
                    BaseAddress::new(source.metadata_origin()?.get()).relative(range.start())?;
                MetadataBytes::borrowed(
                    range,
                    source.borrow_range(AddressRange::new(address, range.length())?)?,
                )
            }
            Backing::Stored(_) => self.read_range(range),
        }
    }

    pub(super) fn is_resident(&self) -> bool {
        matches!(self.backing, Backing::Resident(_))
    }
}

enum Backing<'a> {
    Resident(StoredBytes<'a>),
    Stored(&'a dyn ReadAt<RelativeAddress>),
}

impl fmt::Debug for Backing<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Resident(_) => "Resident(..)",
            Self::Stored(_) => "Stored(..)",
        })
    }
}

/// Reads a heap header and returns the physical range of its encoded bytes.
///
/// Resolves `address` against the source's metadata origin. The encoded range includes any
/// filter fields stored in the header.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if an address or range end exceeds [`u64::MAX`],
/// [`FormatError::InsufficientRegion`] if a resident region is incomplete, and errors from
/// [`FractalHeapHeaderLocator::parse`],
/// [`FractalHeapHeaderRef::parse`](hdf5_pure_format::__private::FractalHeapHeaderRef::parse),
/// or a source metadata read.
pub fn read_header_and_range_from_source(
    source: &HeapSource<'_>,
    address: RelativeAddress,
    widths: FormatWidths,
) -> Result<(FractalHeapHeader, FileRange), FormatError> {
    let origin = source.origin()?;
    let locator = FractalHeapHeaderLocator::new(
        BaseAddress::new(origin.get()).resolve(address)?,
        widths.offsets,
        widths.lengths,
    );
    let prefix = source.read_range(locator.parse_range()?)?;
    let reference = locator.parse(prefix.region())?;
    let bytes = source.read_range(reference.parse_range())?;
    Ok((reference.parse(bytes.region())?, reference.range()))
}

/// Reads objects from one heap through a fixed source.
///
/// The caller parses each [`FractalHeapIdView`] using the decoding parameters of the heap passed
/// to [`Self::new`]. The source must stay unchanged for the reader's lifetime. The reader caches
/// huge-object index records, successful direct-block checksum validation, the most recently
/// decoded filtered direct block, and unfiltered direct-block metadata with retained bytes for
/// in-budget blocks read in full.
///
/// For unfiltered managed objects, the reader reads only the block prefix and object bytes unless
/// checksum validation is required or [`Self::with_direct_block_cache`] is enabled for a block
/// within the cache budget. When [`Self::with_direct_block_cache`] is enabled without required
/// checksum validation, the reader falls back to prefix and object reads if a block's tail is
/// truncated. Read-write lookups require complete validation of checksummed direct blocks,
/// reading resident or in-budget blocks in full and streaming oversize non-resident blocks in
/// bounded windows. For filtered objects, the reader decodes the complete direct block or
/// huge-object allocation before returning its bytes. Tiny-object bytes are copied from the
/// parsed ID.
#[derive(Debug)]
pub struct HeapObjectReader<'a> {
    source: HeapSource<'a>,
    reader: HeapObjectState,
}

impl<'a> HeapObjectReader<'a> {
    /// Binds the heap's object reader to one source.
    ///
    /// `owner` is the header's stored address. `access_mode` selects read-only lookup or
    /// read-write checksum validation. Huge-object reads have [`HugeObjectReadLimits::UNLIMITED`].
    pub fn new(
        source: HeapSource<'a>,
        header: FractalHeapHeader,
        owner: RelativeAddress,
        access_mode: AccessMode,
        widths: FormatWidths,
    ) -> Self {
        Self::with_huge_limits(
            source,
            header,
            owner,
            access_mode,
            widths,
            HugeObjectReadLimits::UNLIMITED,
        )
    }

    /// Creates a reader with caller-imposed huge-object payload and tracker limits.
    ///
    /// The source and access requirements are those of [`Self::new`]. The reader checks payload
    /// sizes before reading their bytes and tracker limits during index traversal.
    pub fn with_huge_limits(
        source: HeapSource<'a>,
        header: FractalHeapHeader,
        owner: RelativeAddress,
        access_mode: AccessMode,
        widths: FormatWidths,
        limits: HugeObjectReadLimits,
    ) -> Self {
        let reader = HeapObjectState::with_huge_limits(header, owner, access_mode, widths, limits);
        Self { source, reader }
    }

    /// Enables full-block reads and caching for unfiltered direct blocks within the cache budget.
    #[must_use]
    pub fn with_direct_block_cache(mut self) -> Self {
        self.reader = self.reader.with_direct_block_cache();
        self
    }

    /// Returns the object's bytes, resolving managed and huge objects through the bound source.
    ///
    /// Tiny objects require only the bytes in `id`, including when the source's physical origin
    /// cannot be represented.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::MissingFractalHeapBlock`] for an unallocated managed block,
    /// [`FormatError::HugeObjectNotFound`] for an absent huge-object key, and
    /// [`FormatError::ChunkedReadError`] if managed-block traversal exceeds its depth limit.
    ///
    /// Returns [`FormatError::InsufficientRegion`] if required resident managed-block bytes are
    /// missing, and [`FormatError::UnexpectedSourceEof`] if a resident huge-object read is
    /// incomplete. Propagates source errors for stored reads.
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a physical address or range end exceeds
    /// [`u64::MAX`], and [`FormatError::ValueTooLargeForPlatform`] if a size or position cannot be
    /// represented on the platform. Returns [`FormatError::ResourceLimit`] if a huge-object
    /// payload or tracker limit is exceeded.
    ///
    /// Returns [`FormatError::DecodedSizeMismatch`] if a filtered huge object has the wrong
    /// decoded size, and [`FormatError::DecodedSizeLimitExceeded`] if decoding exceeds its
    /// output bound. Returns heap, B-tree, or filter errors if parsing or decoding fails.
    pub fn read(&mut self, id: FractalHeapIdView<'_>) -> Result<Vec<u8>, FormatError> {
        self.reader.read(&self.source, id)
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::{LengthWidth, OffsetWidth};
    use rstest::rstest;
    use test_util_io::{NonResidentBytes, OriginReadAt};

    use super::*;
    use crate::address::{AddressMap, ImageFormat};
    use crate::view::PhysicalView;

    #[rstest]
    #[case::effective_origin(u64::MAX, 1, 0, FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
    #[case::header_address(37, 512, u64::MAX, FormatError::OffsetOverflow { offset: u64::MAX, length: 549 })]
    #[case::prefix_end(u64::MAX - 5, 0, 0, FormatError::OffsetOverflow { offset: u64::MAX - 5, length: 9 })]
    fn header_reads_report_physical_origin_and_locator_overflows(
        #[case] origin: u64,
        #[case] base: u64,
        #[case] address: u64,
        #[case] error: FormatError,
    ) {
        let source = OriginReadAt::new(
            NonResidentBytes::new(&[]).with_owned_metadata(),
            Ok(PhysicalAddress::new(origin)),
        );
        let stored = PhysicalView::with_format(
            &source,
            ImageFormat::new(
                WIDTHS,
                AddressMap::from_effective_base(BaseAddress::new(base)),
            ),
        )
        .stored();
        assert_eq!(
            read_header_and_range_from_source(
                &HeapSource::new(&stored),
                RelativeAddress::new(address),
                WIDTHS,
            )
            .unwrap_err(),
            error,
        );
    }

    const WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
}

use core::ops::Range;

use hdf5_pure_core::__private::{FileRange, FileRegion};
use hdf5_pure_core::PhysicalAddress;

use super::block::{self, Owner};
use super::elements::ExtensibleArrayElements;
use super::geometry::DataBlock;
use crate::checksum;
use crate::chunk_record::{self, ChunkRecord};
use crate::codec::{DecodeFrame, Sealed};
use crate::error::FormatError;

/// The pages of a paged Extensible Array data block, and the bits of its super block's page-init
/// bitmap that mark them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExtensibleArrayPages<'a> {
    owner: Owner,
    /// The address of the first page.
    first_page: PhysicalAddress,
    /// The slot of the first element of the first page.
    first_slot: u64,
    bitmap: PageBitmap<'a>,
}

impl<'a> ExtensibleArrayPages<'a> {
    pub(super) fn new(
        owner: Owner,
        range: FileRange,
        block: DataBlock,
        bitmap: PageBitmap<'a>,
    ) -> Result<Self, FormatError> {
        Ok(Self {
            owner,
            first_page: range.start().checked_add(owner.layout().pages_offset())?,
            first_slot: owner.layout().first_slot(block.offset())?,
            bitmap,
        })
    }

    /// Returns the initialized pages whose first slot is below the header's "Max Index Set",
    /// in page order.
    pub fn pages(
        &self,
    ) -> impl Iterator<Item = Result<ExtensibleArrayPageRef, FormatError>> + Clone + 'a {
        let Self {
            owner,
            first_page,
            first_slot,
            bitmap,
        } = *self;
        let layout = owner.layout();
        let page_elements = layout.page_nelmts().get();
        (0..bitmap.pages)
            .take_while(move |&page| {
                page.checked_mul(page_elements)
                    .and_then(|offset| offset.checked_add(first_slot))
                    .is_some_and(|slot| slot < owner.max_index_set())
            })
            .filter(move |&page| bitmap.initialized(page))
            .map(move |page| {
                let page_len = layout.page_len()?;
                Ok(ExtensibleArrayPageRef {
                    owner,
                    range: FileRange::new(
                        first_page.checked_add(super::geometry::product(page, page_len)?)?,
                        page_len,
                    )?,
                    first_slot: super::geometry::sum([
                        first_slot,
                        super::geometry::product(page, page_elements)?,
                    ])?,
                })
            })
    }
}

/// The position of one page of a paged Extensible Array data block, from
/// [`ExtensibleArrayPages::pages`].
///
/// A caller reads the bytes of [`parse_range`](Self::parse_range) and passes them to
/// [`parse`](Self::parse).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExtensibleArrayPageRef {
    owner: Owner,
    range: FileRange,
    first_slot: u64,
}

impl ExtensibleArrayPageRef {
    /// Parses the page in `region` and returns its elements.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range), and, under the `checksum` feature,
    /// [`FormatError::ChecksumMismatch`] if the checksum does not match the page's bytes.
    pub fn parse<'a>(
        &self,
        region: FileRegion<'a>,
    ) -> Result<ExtensibleArrayElements<'a>, FormatError> {
        Ok(
            ExtensibleArrayPage::decode_frame(region.subregion(self.range)?.bytes(), *self)?
                .elements(),
        )
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the page's elements and its
    /// checksum.
    pub const fn parse_range(&self) -> FileRange {
        self.range
    }

    /// Returns the slots of the page.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidExtensibleArrayGeometry`] if the range ends past
    /// [`u64::MAX`].
    pub fn slots(&self) -> Result<Range<u64>, FormatError> {
        let elements = self.owner.layout().page_nelmts().get();
        let end = super::geometry::sum([self.first_slot, elements])?;
        Ok(self.first_slot..end)
    }
}

/// A parsed page of a paged Extensible Array data block.
///
/// Callers decode a page through [`DecodeFrame::decode_frame`] with an [`ExtensibleArrayPageRef`]
/// context. The page contains the borrowed element bytes for slots below the header's
/// "Max Index Set".
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExtensibleArrayPage<'a> {
    elements: ExtensibleArrayElements<'a>,
}

impl<'a> ExtensibleArrayPage<'a> {
    /// Returns a view of the page's borrowed element bytes below the header's "Max Index Set".
    pub const fn elements(&self) -> ExtensibleArrayElements<'a> {
        self.elements
    }

    /// Returns the slot and the record of each element in the page that stores a chunk address.
    ///
    /// Delegates to [`ExtensibleArrayElements::records`].
    pub fn records(
        &self,
        chunk_byte_size: u64,
    ) -> impl Iterator<Item = Result<(u64, ChunkRecord), FormatError>> + 'a {
        self.elements.records(chunk_byte_size)
    }
}

impl<'a> DecodeFrame<'a> for ExtensibleArrayPage<'a> {
    type Context = ExtensibleArrayPageRef;
    type Error = FormatError;

    /// Decodes an Extensible Array page from an exact-length `frame`.
    ///
    /// `frame` must match [`ExtensibleArrayPageRef::parse_range`], covering all physical element
    /// slots of the page and its four-byte trailing checksum. With the `checksum` feature,
    /// verifies the trailing checksum over the entire page before borrowing the element slice
    /// trimmed to slots below the header's "Max Index Set". Individual chunk records are decoded
    /// by [`Self::records`] or [`ExtensibleArrayElements::records`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the page length exceeds
    /// [`usize::MAX`], [`FormatError::UnexpectedEof`] if `frame` is shorter than
    /// [`ExtensibleArrayPageRef::parse_range`], or [`FormatError::TrailingMetadataBytes`] if
    /// bytes follow the four-byte checksum in `frame`. With the `checksum` feature, returns
    /// [`FormatError::ChecksumMismatch`] if verification fails.
    fn decode_frame(frame: &'a [u8], page: ExtensibleArrayPageRef) -> Result<Self, FormatError> {
        let ExtensibleArrayPageRef {
            owner,
            range,
            first_slot,
        } = page;
        block::require_frame_len(frame, range.length())?;
        checksum::verify_trailing(frame)?;
        Ok(Self {
            elements: ExtensibleArrayElements::below_max_index_set(
                owner,
                block::body(frame, 0)?,
                first_slot,
            ),
        })
    }
}

impl Sealed for ExtensibleArrayPage<'_> {}

// The bits of the data blocks of a super block form one sequence, and page `p` of data block `k`
// is bit `k * pages + p`, as `H5EA__lookup_elmt` indexes it (`H5EA.c`, HDF5 2.2.0).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PageBitmap<'a> {
    bitmap: &'a [u8],
    /// The bit of the first page of the data block.
    first_page: u64,
    /// The number of pages in the data block.
    pages: u64,
}

impl<'a> PageBitmap<'a> {
    pub(super) fn for_block(bitmap: &'a [u8], local: u64, pages: u64) -> Result<Self, FormatError> {
        Ok(Self {
            bitmap,
            first_page: super::geometry::product(local, pages)?,
            pages,
        })
    }

    fn initialized(self, page: u64) -> bool {
        self.first_page
            .checked_add(page)
            .is_some_and(|bit| chunk_record::page_initialized(self.bitmap, bit))
    }
}

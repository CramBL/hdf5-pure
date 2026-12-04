use core::num::NonZeroU16;

use hdf5_pure_core::__private::{FileRange, FileRegion};
use hdf5_pure_core::PhysicalAddress;

use super::collection::{self, ALIGNMENT, GlobalHeapCollection};
use crate::bytes;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;

/// The next parsing position within a collection's declared extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GlobalHeapSpan {
    End,
    Header(GlobalHeapMemberHeaderContext),
    ImpliedFree(FileRange),
}

impl GlobalHeapSpan {
    pub(super) const fn range(self) -> Option<FileRange> {
        match self {
            Self::End => None,
            Self::Header(context) => Some(context.range),
            Self::ImpliedFree(range) => Some(range),
        }
    }
}

/// The collection and byte range of a global heap member header.
///
/// Passed as the context to [`GlobalHeapMemberHeader`]'s [`DecodePrefix`] and [`DecodeFrame`]
/// implementations. [`GlobalHeapMemberHeaderContext::new`] checks that the address lies within
/// the collection's member area with room for a complete padded header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalHeapMemberHeaderContext {
    collection: GlobalHeapCollection,
    range: FileRange,
}

impl GlobalHeapMemberHeaderContext {
    /// Creates a decoding context for a member header at `address` within `collection`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::GlobalHeapObjectOutsideCollection`] if `address` is before
    /// [`GlobalHeapCollection::members_start`] or if fewer bytes remain before the end of
    /// `collection` than a padded member header requires.
    pub fn new(
        collection: GlobalHeapCollection,
        address: PhysicalAddress,
    ) -> Result<Self, FormatError> {
        let header_len = collection::header_len(collection.lengths());
        let collection_end = collection.range().end().get();
        let remaining = collection_end
            .checked_sub(address.get())
            .filter(|&remaining| address >= collection.members_start() && remaining >= header_len)
            .ok_or(FormatError::GlobalHeapObjectOutsideCollection {
                address: address.get(),
                index: 0,
                collection_end,
            })?;
        debug_assert!(remaining >= header_len);
        Ok(Self {
            collection,
            range: FileRange::new(address, header_len)?,
        })
    }

    /// Returns the collection that contains this member header.
    pub const fn collection(&self) -> GlobalHeapCollection {
        self.collection
    }

    /// Returns the byte range of the padded member header.
    pub const fn range(&self) -> FileRange {
        self.range
    }

    pub(super) const fn from_checked(collection: GlobalHeapCollection, range: FileRange) -> Self {
        Self { collection, range }
    }
}

/// A decoded global heap member header: an explicit free-space object or a live object.
///
/// In "Global Heap" of the [format specification, version 4.0][spec], index 0 denotes the
/// collection's free-space object and nonzero indices denote heap objects.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_globalheap
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlobalHeapMemberHeader {
    /// An explicit free-space object (index 0), spanning from its header to the end of the
    /// collection.
    FreeSpace(FileRange),
    /// A live object at a nonzero index.
    Object(GlobalHeapObject),
}

impl GlobalHeapMemberHeader {
    /// Returns the byte range of the member within its collection: the free-space tail for
    /// [`Self::FreeSpace`], or the header and padded data for [`Self::Object`].
    pub const fn range(&self) -> FileRange {
        match *self {
            Self::FreeSpace(range) => range,
            Self::Object(object) => object.range(),
        }
    }
}

impl DecodePrefix<'_> for GlobalHeapMemberHeader {
    type Context = GlobalHeapMemberHeaderContext;
    type Error = FormatError;

    /// Decodes a global heap member header at the start of `input`.
    ///
    /// Reads the object index, reference count, four ignored reserved bytes, and object size at
    /// the collection's length width, padded to a multiple of 8 bytes, and ignores trailing bytes.
    /// The decoder does not read the object's payload bytes or check for duplicate indices across
    /// the collection.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the padded member header,
    /// [`FormatError::MisplacedGlobalHeapFreeSpace`] if a header with index 0 stores a size
    /// different from the remaining bytes in the collection, and
    /// [`FormatError::GlobalHeapObjectOutsideCollection`] if a nonzero-index object's header and
    /// 8-byte-padded data extend past the end of the collection.
    fn decode_prefix(
        input: &[u8],
        context: GlobalHeapMemberHeaderContext,
    ) -> Result<Parsed<Self>, Self::Error> {
        let GlobalHeapMemberHeaderContext { collection, range } = context;
        let lengths = collection.lengths();
        let header = bytes::ByteCursor::new(input).take(collection::header_len_usize(lengths))?;
        let header_len = collection::header_len(lengths);
        let collection_end = collection.range().end().get();
        let mut cursor = bytes::ByteCursor::new(header);
        let index = cursor.u16()?;
        let reference_count = cursor.u16()?;
        cursor.array::<OBJECT_RESERVED_LEN>()?;
        let size = cursor.length(lengths)?;
        let remaining = collection.remaining(range.start())?;
        let Some(index) = NonZeroU16::new(index) else {
            if size != remaining {
                return Err(FormatError::MisplacedGlobalHeapFreeSpace {
                    address: range.start().get(),
                    size,
                    collection_end,
                });
            }
            return Ok(Parsed::from_prefix(
                Self::FreeSpace(FileRange::new(range.start(), remaining)?),
                header,
            ));
        };
        let extent = size
            .checked_next_multiple_of(ALIGNMENT as u64)
            .and_then(|padded| padded.checked_add(header_len))
            .filter(|&extent| extent <= remaining)
            .ok_or(FormatError::GlobalHeapObjectOutsideCollection {
                address: range.start().get(),
                index: index.get(),
                collection_end,
            })?;
        Ok(Parsed::from_prefix(
            Self::Object(GlobalHeapObject {
                index,
                reference_count,
                range: FileRange::new(range.start(), extent)?,
                payload: GlobalHeapPayloadRef {
                    range: FileRange::new(range.end(), size)?,
                },
            }),
            header,
        ))
    }
}

impl DecodeFrame<'_> for GlobalHeapMemberHeader {
    type Context = GlobalHeapMemberHeaderContext;
    type Error = FormatError;

    /// Decodes a global heap member header that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the padded member header in `frame`.
    fn decode_frame(
        frame: &[u8],
        context: GlobalHeapMemberHeaderContext,
    ) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, context)?)
    }
}

impl Sealed for GlobalHeapMemberHeader {}

/// An object of a global heap collection, parsed from its object header.
///
/// The object is defined in "Global Heap" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_globalheap
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalHeapObject {
    index: NonZeroU16,
    reference_count: u16,
    range: FileRange,
    payload: GlobalHeapPayloadRef,
}

impl GlobalHeapObject {
    /// Returns the index of the object in its collection, the index a global heap ID stores.
    pub const fn index(&self) -> NonZeroU16 {
        self.index
    }

    /// Returns the "Reference Count" field of the object header.
    pub const fn reference_count(&self) -> u16 {
        self.reference_count
    }

    /// Returns the range of the object: its header and its data, padded to a multiple of 8 bytes.
    pub const fn range(&self) -> FileRange {
        self.range
    }

    /// Returns the reference to the object's data, which [`GlobalHeapPayloadRef::parse`] borrows
    /// from a region the caller reads.
    pub const fn payload(&self) -> GlobalHeapPayloadRef {
        self.payload
    }
}

/// The range of the data of a global heap object, the "Object Size" bytes after its object header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalHeapPayloadRef {
    range: FileRange,
}

impl GlobalHeapPayloadRef {
    /// Borrows the object's data from `region`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain the range
    /// [`range`](Self::range) returns.
    pub fn parse<'a>(&self, region: FileRegion<'a>) -> Result<&'a [u8], FormatError> {
        Ok(region.subregion(self.range)?.bytes())
    }

    /// Returns the range of the object's data, without its padding.
    pub const fn range(&self) -> FileRange {
        self.range
    }
}

/// The number of reserved bytes between the reference count and the object size of an object
/// header.
pub(super) const OBJECT_RESERVED_LEN: usize = 4;

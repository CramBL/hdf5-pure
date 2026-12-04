//! Preparation and encoding of version 1 global heap collections.

use alloc::vec::Vec;
use core::num::NonZeroU16;

use super::collection::{
    self, ALIGNMENT, GCOL_RESERVED_LEN, GCOL_SIGNATURE, GCOL_VERSION,
    GLOBAL_HEAP_MIN_COLLECTION_SIZE,
};
use super::error::GlobalHeapCollectionError;
use super::index::{GLOBAL_HEAP_MAX_OBJECTS, IndexSet};
use super::object::OBJECT_RESERVED_LEN;
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width;
use crate::width::LengthWidth;

/// Encodes a global heap collection that holds `objects` at the indices 1, 2, and so on, in order.
///
/// Every length field is `length_width` bytes wide. The collection header, each object header and
/// each object's data are padded to a multiple of 8 bytes, and a free space object at index 0
/// spans the rest of the collection. A collection smaller than 4096 bytes, the minimum collection
/// size the specification defines, is padded to 4096. Each object stores a reference count of 1.
/// The collection is defined in "Global Heap" of the [format specification, version 4.0][spec].
///
/// libhdf5 pads a header to a multiple of 8 bytes at every length width (`H5HG_SIZEOF_HDR`
/// and `H5HG_SIZEOF_OBJHDR` in `H5HGpkg.h`, HDF5 2.2.0).
///
/// # Errors
///
/// Returns [`GlobalHeapCollectionError::TooManyObjects`] if `objects` has more than
/// [`GLOBAL_HEAP_MAX_OBJECTS`] objects, and [`GlobalHeapCollectionError::TooLarge`] if the size of
/// the collection does not fit a length field of `length_width` bytes. Returns
/// [`GlobalHeapCollectionError::Format`] for arithmetic overflow, a collection larger than the
/// target's [`usize`] range, or failure to reserve the collection buffer.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_globalheap
pub fn encode_global_heap_collection(
    length_width: LengthWidth,
    objects: &[&[u8]],
) -> Result<Vec<u8>, GlobalHeapCollectionError> {
    GlobalHeapCollection::from_objects(length_width, objects)?
        .serialize()
        .map_err(GlobalHeapCollectionError::from)
}

/// A nonzero member index, reference count, and borrowed payload for a version 1 collection.
///
/// The index identifies the member within a collection. [`GlobalHeapCollection::new`]
/// checks that the supplied indices are unique. The encoder preserves the supplied count and
/// payload, including a zero count or an empty payload.
///
/// # Reference counts
///
/// "Global Heap" of the [format specification, version 4.0][spec] describes positive counts for
/// referenced objects and deletion when a count reaches zero. `H5HG_insert` initializes counts
/// to zero, and `H5HG_link` requires an explicit `H5HG_remove` call to delete an object
/// (`H5HG.c`, HDF5 2.0.0). The encoder retains counts as stored metadata. The caller establishes
/// whether a member is referenced or eligible for removal independently of its count.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_globalheap
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalHeapMember<'a> {
    index: NonZeroU16,
    reference_count: u16,
    payload: &'a [u8],
}

impl<'a> GlobalHeapMember<'a> {
    /// Creates a member with the supplied stored fields and borrowed payload.
    pub const fn new(index: NonZeroU16, reference_count: u16, payload: &'a [u8]) -> Self {
        Self {
            index,
            reference_count,
            payload,
        }
    }

    /// Returns the member's nonzero collection index.
    pub const fn index(&self) -> NonZeroU16 {
        self.index
    }

    /// Returns the stored reference count without inferring whether the member is referenced.
    pub const fn reference_count(&self) -> u16 {
        self.reference_count
    }

    /// Returns the borrowed payload without its alignment padding.
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }
}

/// A version 1 collection prepared for encoding at a checked capacity and length width.
///
/// Preparation checks unique indices, complete member containment, and the capacity's minimum,
/// alignment, length-field bound, and host-size bound. Members are borrowed in their supplied
/// physical order. The capacity includes the collection header, member headers, padded payloads,
/// and terminal free space.
///
/// The encoder writes an index-zero free-space header when the remaining extent can hold it,
/// including that header in the stored free-space size. A shorter terminal span has an implied
/// header, and a full collection has no free-space record. Padding and terminal free bytes are
/// zeroed. Use [`Encode::encode_into`] to write into an existing slice or [`Self::serialize`] to
/// allocate an owned buffer. The collection is defined in "Global Heap" of the [format
/// specification, version 4.0][spec].
///
/// # Examples
///
/// The encoder preserves sparse indices, supplied order, and counts:
///
/// ```
/// use core::num::NonZeroU16;
/// use hdf5_pure_format::__private::{Encode, GlobalHeapMember, write};
/// use hdf5_pure_format::{FormatError, LengthWidth};
///
/// let members = [
///     GlobalHeapMember::new(NonZeroU16::new(400).unwrap(), 0, b"alpha"),
///     GlobalHeapMember::new(NonZeroU16::new(7).unwrap(), 9, b""),
/// ];
/// let collection = write::GlobalHeapCollection::new(LengthWidth::Two, 4096, &members)?;
/// assert_eq!(collection.member_count(), 2);
/// assert_eq!(collection.length_width(), LengthWidth::Two);
/// assert_eq!(collection.encoded_len(), 4096);
/// let mut bytes = vec![0; collection.encoded_len()];
/// assert_eq!(collection.encode_into(&mut bytes)?, 4096);
/// assert_eq!(&bytes[16..20], &[0x90, 1, 0, 0]);
/// assert_eq!(&bytes[32..37], b"alpha");
/// assert_eq!(&bytes[40..44], &[7, 0, 9, 0]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_globalheap
#[derive(Debug)]
pub struct GlobalHeapCollection<'a> {
    lengths: LengthWidth,
    capacity: usize,
    header_size: usize,
    members: Members<'a>,
    free: FreeTail,
}

impl<'a> GlobalHeapCollection<'a> {
    /// Prepares members in supplied order within an exact `capacity` in bytes.
    ///
    /// `capacity` must be at least 4096, a multiple of eight, and representable both as a length
    /// field of `lengths` bytes and as [`usize`]. All member headers and padded payloads must fit
    /// after the collection header. Preparation checks the members without allocating output.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DuplicateGlobalHeapMemberIndex`] for a repeated index,
    /// [`FormatError::ValueTooLargeForRepresentation`] for more than [`u16::MAX`] members,
    /// [`FormatError::GlobalHeapCapacityTooSmall`] for a capacity below the minimum,
    /// [`FormatError::UnalignedGlobalHeapCapacity`] for a capacity not divisible by eight,
    /// [`FormatError::LengthTooLarge`] for a capacity outside `lengths`, or
    /// [`FormatError::GlobalHeapCapacityExceeded`] if the members require more space.
    /// Returns [`FormatError::OffsetOverflow`] for size arithmetic overflow, or
    /// [`FormatError::ValueTooLargeForPlatform`] if the capacity does not fit [`usize`].
    ///
    /// # Examples
    ///
    /// Duplicate indices are rejected even when their counts are zero:
    ///
    /// ```
    /// use core::num::NonZeroU16;
    /// use hdf5_pure_format::__private::GlobalHeapMember;
    /// use hdf5_pure_format::__private::write;
    /// use hdf5_pure_format::{FormatError, LengthWidth};
    ///
    /// let member = GlobalHeapMember::new(NonZeroU16::MIN, 0, b"alpha");
    /// assert_eq!(
    ///     write::GlobalHeapCollection::new(LengthWidth::Eight, 4096, &[member, member])
    ///         .unwrap_err(),
    ///     FormatError::DuplicateGlobalHeapMemberIndex { index: 1 },
    /// );
    /// ```
    pub fn new(
        lengths: LengthWidth,
        capacity: u64,
        members: &'a [GlobalHeapMember<'a>],
    ) -> Result<Self, FormatError> {
        Self::from_members(
            lengths,
            Members::supplied(members)?,
            Capacity::Exact(capacity),
        )
    }

    /// Prepares consecutive indices, count one, and capacity for an explicit free-space header.
    ///
    /// Borrows the payload slice directly. The caller's convenience API does not require a
    /// temporary array of [`GlobalHeapMember`] values or a uniqueness check.
    ///
    /// # Errors
    ///
    /// Returns [`GlobalHeapCollectionError::TooManyObjects`] for an excessive member count and
    /// [`GlobalHeapCollectionError::TooLarge`] if the derived capacity exceeds `lengths`.
    /// Returns [`GlobalHeapCollectionError::Format`] for arithmetic or host-size overflow.
    pub(super) fn from_objects(
        lengths: LengthWidth,
        objects: &'a [&'a [u8]],
    ) -> Result<Self, GlobalHeapCollectionError> {
        if objects.len() > GLOBAL_HEAP_MAX_OBJECTS {
            return Err(GlobalHeapCollectionError::TooManyObjects {
                count: objects.len(),
            });
        }
        Self::from_members(lengths, Members::Consecutive(objects), Capacity::Derived).map_err(
            |error| match error {
                FormatError::LengthTooLarge { length, .. } => GlobalHeapCollectionError::TooLarge {
                    size: length,
                    length_width: lengths,
                },
                error => GlobalHeapCollectionError::Format(error),
            },
        )
    }

    /// Encodes the complete collection into one owned buffer.
    ///
    /// Writes the supplied indices, counts, and payloads in physical order at the prepared length
    /// width. The returned buffer has [`Encode::encoded_len`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output buffer fails.
    ///
    /// # Examples
    ///
    /// A 4096-byte allocation can end immediately after a member, in an implied free span, or
    /// after an explicit free-space header:
    ///
    /// ```
    /// use core::num::NonZeroU16;
    /// use hdf5_pure_format::__private::GlobalHeapMember;
    /// use hdf5_pure_format::__private::write;
    /// use hdf5_pure_format::{FormatError, LengthWidth};
    ///
    /// for payload_size in [4064, 4056, 4048] {
    ///     let payload = vec![0xAB; payload_size];
    ///     let members = [GlobalHeapMember::new(NonZeroU16::MIN, 0, &payload)];
    ///     let bytes = write::GlobalHeapCollection::new(LengthWidth::Eight, 4096, &members)?
    ///         .serialize()?;
    ///     let end = 32 + payload_size;
    ///     assert_eq!(bytes.len(), 4096);
    ///     assert_eq!(&bytes[32..end], payload);
    ///     if payload_size == 4048 {
    ///         assert_eq!(&bytes[end..end + 8], &[0; 8]);
    ///         assert_eq!(&bytes[end + 8..], &16u64.to_le_bytes());
    ///     } else {
    ///         assert!(bytes[end..].iter().all(|byte| *byte == 0));
    ///     }
    /// }
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn serialize(&self) -> Result<Vec<u8>, FormatError> {
        let len = self.encoded_len();
        let mut output = Vec::new();
        output
            .try_reserve_exact(len)
            .map_err(|source| FormatError::AllocationFailed {
                values: len,
                source,
            })?;
        output.resize(len, 0);
        let written = self.encode_into(&mut output)?;
        debug_assert_eq!(written, len);
        Ok(output)
    }

    /// Returns the width used for collection and object sizes.
    pub const fn length_width(&self) -> LengthWidth {
        self.lengths
    }

    /// Returns the checked allocation size, including headers, padding, and free space.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Returns the number of supplied members, excluding the terminal free-space record.
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    fn from_members(
        lengths: LengthWidth,
        members: Members<'a>,
        capacity: Capacity,
    ) -> Result<Self, FormatError> {
        let header = collection::header_len(lengths);
        let used = members.iter().try_fold(header, |used, member| {
            collection::add_collection_size(
                collection::add_collection_size(used, header)?,
                collection::aligned_collection_size(member.payload.len().to_u64())?,
            )
        })?;
        let capacity = match capacity {
            Capacity::Derived => collection::aligned_collection_size(
                collection::add_collection_size(used, header)?
                    .max(GLOBAL_HEAP_MIN_COLLECTION_SIZE.to_u64()),
            )?,
            Capacity::Exact(capacity) => capacity,
        };
        if capacity < GLOBAL_HEAP_MIN_COLLECTION_SIZE.to_u64() {
            return Err(FormatError::GlobalHeapCapacityTooSmall {
                capacity,
                minimum: GLOBAL_HEAP_MIN_COLLECTION_SIZE.to_u64(),
            });
        }
        if !capacity.is_multiple_of(ALIGNMENT.to_u64()) {
            return Err(FormatError::UnalignedGlobalHeapCapacity {
                capacity,
                alignment: ALIGNMENT.to_u64(),
            });
        }
        if !width::length_width_holds(lengths, capacity) {
            return Err(FormatError::LengthTooLarge {
                length: capacity,
                length_size: lengths.get(),
            });
        }
        if used > capacity {
            return Err(FormatError::GlobalHeapCapacityExceeded {
                capacity,
                required: used,
            });
        }
        let capacity_size = capacity.to_usize()?;
        let remaining = capacity - used;
        let free = if remaining == 0 {
            FreeTail::Full
        } else if remaining < header {
            FreeTail::Implied(remaining.to_usize()?)
        } else {
            FreeTail::Explicit(remaining.to_usize()?)
        };
        Ok(Self {
            lengths,
            capacity: capacity_size,
            header_size: header.to_usize()?,
            members,
            free,
        })
    }
}

impl Encode for GlobalHeapCollection<'_> {
    type Error = UnexpectedEof;

    /// Returns the checked collection capacity in bytes, including headers, padding, and free
    /// space.
    fn encoded_len(&self) -> usize {
        self.capacity
    }

    /// Writes the collection header, members, padding, and terminal free space at the start of
    /// `output`.
    ///
    /// Returns [`Self::encoded_len`] and preserves any bytes after the collection.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let Self {
            lengths,
            capacity,
            header_size,
            members,
            free,
        } = self;
        let available = output.len();
        let mut remaining = output
            .get_mut(..*capacity)
            .ok_or_else(|| UnexpectedEof::new(*capacity, available))?;

        let (header, rest) = remaining.split_at_mut(*header_size);
        write_collection_header(header, *capacity, *lengths);
        remaining = rest;

        for GlobalHeapMember {
            index,
            reference_count,
            payload,
        } in members.iter()
        {
            let (member_header, rest) = remaining.split_at_mut(*header_size);
            write_object_header(
                member_header,
                index.get(),
                reference_count,
                payload.len(),
                *lengths,
            );
            let (payload_slot, rest) = rest.split_at_mut(payload.len());
            payload_slot.copy_from_slice(payload);
            let padding_len = payload.len().next_multiple_of(ALIGNMENT) - payload.len();
            let (padding, rest) = rest.split_at_mut(padding_len);
            padding.fill(0);
            remaining = rest;
        }

        debug_assert_eq!(remaining.len(), free.size());
        match free {
            FreeTail::Explicit(size) => {
                let (free_header, tail) = remaining.split_at_mut(*header_size);
                write_object_header(
                    free_header,
                    FREE_SPACE_INDEX,
                    FREE_SPACE_REFERENCE_COUNT,
                    *size,
                    *lengths,
                );
                tail.fill(0);
            }
            FreeTail::Implied(_) => remaining.fill(0),
            FreeTail::Full => {}
        }

        Ok(*capacity)
    }
}

impl Sealed for GlobalHeapCollection<'_> {}

fn write_collection_header(header: &mut [u8], capacity: usize, lengths: LengthWidth) {
    let (signature, rest) = header.split_at_mut(GCOL_SIGNATURE.len());
    let (version, rest) = rest.split_at_mut(1);
    let (reserved, length_slot) = rest.split_at_mut(GCOL_RESERVED_LEN);
    signature.copy_from_slice(&GCOL_SIGNATURE);
    version.copy_from_slice(&[GCOL_VERSION]);
    reserved.fill(0);
    write_length_padded(length_slot, capacity.to_u64(), lengths);
}

fn write_object_header(
    header: &mut [u8],
    index: u16,
    reference_count: u16,
    size: usize,
    lengths: LengthWidth,
) {
    let (index_slot, rest) = header.split_at_mut(2);
    let (count_slot, rest) = rest.split_at_mut(2);
    let (reserved, length_slot) = rest.split_at_mut(OBJECT_RESERVED_LEN);
    index_slot.copy_from_slice(&index.to_le_bytes());
    count_slot.copy_from_slice(&reference_count.to_le_bytes());
    reserved.fill(0);
    write_length_padded(length_slot, size.to_u64(), lengths);
}

fn write_length_padded(slot: &mut [u8], value: u64, width: LengthWidth) {
    debug_assert!(width::length_width_holds(width, value));
    let length_bytes = usize::from(width.get());
    let (field, padding) = slot.split_at_mut(length_bytes);
    field.copy_from_slice(&value.to_le_bytes()[..length_bytes]);
    padding.fill(0);
}

/// Borrowed input with either checked supplied indices or bounded consecutive indices.
#[derive(Debug)]
enum Members<'a> {
    Consecutive(&'a [&'a [u8]]),
    Supplied(&'a [GlobalHeapMember<'a>]),
}

impl<'a> Members<'a> {
    fn supplied(members: &'a [GlobalHeapMember<'a>]) -> Result<Self, FormatError> {
        if members.len() > GLOBAL_HEAP_MAX_OBJECTS {
            return Err(FormatError::ValueTooLargeForRepresentation {
                value: members.len().to_u64(),
                target: "u16",
            });
        }
        if members.len() > 1 {
            let mut indices = IndexSet::new();
            for member in members {
                if !indices.insert(member.index) {
                    return Err(FormatError::DuplicateGlobalHeapMemberIndex {
                        index: member.index.get(),
                    });
                }
            }
        }
        Ok(Self::Supplied(members))
    }

    fn len(&self) -> usize {
        match self {
            Self::Consecutive(objects) => objects.len(),
            Self::Supplied(members) => members.len(),
        }
    }

    /// Yields the supplied members or assigns consecutive indices to the object slices.
    fn iter(&self) -> impl Iterator<Item = GlobalHeapMember<'a>> + '_ {
        let (objects, supplied): (&[_], &[_]) = match self {
            Self::Consecutive(objects) => (objects, &[]),
            Self::Supplied(members) => (&[], members),
        };
        let indices = core::iter::successors(Some(NonZeroU16::MIN), |index| index.checked_add(1));
        indices
            .zip(objects)
            .map(|(index, object)| GlobalHeapMember::new(index, 1, object))
            .chain(supplied.iter().copied())
    }
}

/// An exact allocation size or a derived size with room for an explicit free-space header.
enum Capacity {
    Derived,
    Exact(u64),
}

/// The terminal extent established from the checked capacity and complete member spans.
#[derive(Debug)]
enum FreeTail {
    /// Free bytes including a complete index-zero header.
    Explicit(usize),
    /// No bytes after the final member.
    Full,
    /// Positive free bytes too short for an object header.
    Implied(usize),
}

impl FreeTail {
    fn size(&self) -> usize {
        match self {
            Self::Explicit(size) | Self::Implied(size) => *size,
            Self::Full => 0,
        }
    }
}

// Version 1 free-space objects use zero ("Global Heap", format specification, version 4.0).
const FREE_SPACE_INDEX: u16 = 0;

// Version 1 free-space objects use zero ("Global Heap", format specification, version 4.0).
const FREE_SPACE_REFERENCE_COUNT: u16 = 0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_members_include_every_positive_index() {
        let objects = alloc::vec![&[][..]; GLOBAL_HEAP_MAX_OBJECTS];
        let members = Members::Consecutive(&objects);
        assert!(
            members
                .iter()
                .map(|member| member.index.get())
                .eq(1..=u16::MAX)
        );
    }
}

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::iter;

use hdf5_pure_core::AddressRange;

use crate::address::RelativeAddress;
use crate::codec::Encode;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::object_header::v2::MAX_OBJECT_HEADER_V2_CONTINUATIONS;
use crate::object_header::v2::ObjectHeaderPrefix;
use crate::width::{self, FormatWidths, UintWidth};

use super::chunk::ChunkSpace;
use super::encode::{ContinuationTarget, ObjectHeaderChunkEncoding};
use super::geometry::ObjectHeaderAllocationGeometry;

/// Holds checked chunk geometry and stored addresses for a version 2 object header.
///
/// The plan borrows the source message records and retains their ranges and the complete chunk
/// geometry. Non-NIL records remain in chunk 0. Additional chunks contain padding, continuation
/// records, or both. The chunks are disjoint and ordered by their continuation links.
///
/// [`Self::chunk_encodings`] yields a bounded encoder for each chunk in continuation order.
/// [`Self::encode_chunks`] serializes one complete chunk per iteration, and [`Self::encode`]
/// concatenates those encodings in continuation order.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::RelativeAddressExt;
/// use hdf5_pure_core::RelativeAddress;
/// use hdf5_pure_format::__private::{
///     FormatWidths, ObjectHeaderAllocation, ObjectHeaderPrefix,
/// };
///
/// let address = RelativeAddress::new(128);
/// let plan = ObjectHeaderAllocation::new(
///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
///     FormatWidths::from_sizes(8, 8)?,
///     address,
///     512,
///     &[],
/// )?;
/// assert_eq!(plan.chunks().collect::<Vec<_>>(), [(address, 512)]);
/// assert_eq!(plan.encode()?.len(), 512);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Debug)]
pub struct ObjectHeaderAllocation<'a> {
    geometry: ObjectHeaderAllocationGeometry<'a>,
    root_width: UintWidth,
    chunks: Vec<Chunk>,
    allocation_len: usize,
}

impl<'a> ObjectHeaderAllocation<'a> {
    /// Plans chunks that cover exactly `allocation_len` bytes beginning at `address`.
    ///
    /// The caller establishes ownership and availability of the allocation and passes a stored,
    /// base-relative address. `messages` contains records in `prefix.layout`, with source
    /// continuations already flattened. Discards source NIL records and trailing bytes shorter
    /// than a record prefix. Retains the other records, including their flags and creation indices.
    ///
    /// Empty input may require a wider Size of Chunk #0 field with a zero-byte body. With
    /// [`ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS`], the three smallest supported
    /// allocation lengths are 11, 12, and 14 bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the allocation cannot be materialized
    /// on this host, [`FormatError::OffsetOverflow`] if its exclusive end exceeds [`u64::MAX`],
    /// [`FormatError::AddressTooLarge`] or [`FormatError::DefinedAddressIsUndefined`] if either
    /// endpoint is not a defined address at the output width, and [`FormatError::UnexpectedEof`]
    /// if a message body extends beyond `messages`.
    ///
    /// Returns [`FormatError::Internal`] if `messages` contains a continuation record or the
    /// allocation cannot represent the header, and [`FormatError::NestingDepthExceeded`] if more
    /// than 256 chunks, including chunk 0, are required.
    pub fn new(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        address: RelativeAddress,
        allocation_len: u64,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let allocation_len =
            ObjectHeaderAllocationGeometry::allocation_len(widths, address, allocation_len)?;
        ObjectHeaderAllocationGeometry::new(prefix, widths, messages)?
            .plan_allocation(address, allocation_len)
    }

    /// Returns the complete chunk encodings concatenated in continuation order.
    ///
    /// The buffer length is the sum of the complete chunk lengths. Use [`Self::encode_chunks`]
    /// to write chunks at their independently assigned addresses.
    ///
    /// Each chunk contains at most one NIL record. Nonempty padding shorter than a record prefix
    /// is a trailing gap.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output buffer fails.
    pub fn encode(&self) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.allocation_len)
            .map_err(|source| FormatError::AllocationFailed {
                values: self.allocation_len,
                source,
            })?;
        out.resize(self.allocation_len, 0);
        let mut remaining = out.as_mut_slice();
        for (_, encoding) in self.chunk_encodings() {
            let len = encoding.encoded_len();
            let available = remaining.len();
            let (chunk, rest) =
                remaining
                    .split_at_mut_checked(len)
                    .ok_or(FormatError::UnexpectedEof {
                        expected: len,
                        available,
                    })?;
            encoding.encode_into(chunk)?;
            remaining = rest;
        }
        if !remaining.is_empty() {
            return Err(FormatError::Internal(format!(
                "header chunks wrote {} bytes of {}-byte allocation",
                self.allocation_len - remaining.len(),
                self.allocation_len,
            )));
        }
        Ok(out)
    }

    /// Returns each stored chunk address with its complete encoding.
    ///
    /// Serializes chunks in continuation order, beginning with chunk 0. Each iteration
    /// materializes one complete chunk, including padding and a checksum. The caller writes each
    /// buffer at its returned stored address.
    pub fn encode_chunks(&self) -> impl ExactSizeIterator<Item = (RelativeAddress, Vec<u8>)> + '_ {
        self.chunk_encodings().map(|(address, encoding)| {
            let mut out = vec![0; encoding.encoded_len()];
            encoding.write_into_exact(&mut out);
            (address, out)
        })
    }

    /// Returns each stored chunk address with a bounded encoder for its complete chunk.
    ///
    /// Yields chunks in continuation order, beginning with chunk 0. Each
    /// [`ObjectHeaderChunkEncoding`] implements [`Encode`] and writes one complete chunk,
    /// including its prefix or `OCHK` signature, padding, continuation record, and checksum.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::RelativeAddressExt;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::{
    ///     Encode, FormatWidths, ObjectHeaderAllocation, ObjectHeaderPrefix,
    /// };
    ///
    /// let address = RelativeAddress::new(128);
    /// let plan = ObjectHeaderAllocation::new(
    ///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    ///     FormatWidths::from_sizes(8, 8)?,
    ///     address,
    ///     64,
    ///     &[],
    /// )?;
    /// for (chunk_address, encoding) in plan.chunk_encodings() {
    ///     let mut bytes = vec![0; encoding.encoded_len()];
    ///     assert_eq!(encoding.encode_into(&mut bytes)?, 64);
    ///     assert_eq!(chunk_address, address);
    /// }
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn chunk_encodings(
        &self,
    ) -> impl ExactSizeIterator<Item = (RelativeAddress, ObjectHeaderChunkEncoding<'_>)> + '_ {
        self.chunks.iter().enumerate().map(|(index, chunk)| {
            let next = chunk.next.map(|(address, len)| ContinuationTarget {
                address,
                len,
                widths: self.geometry.widths(),
            });
            let encoding = if index == 0 {
                ObjectHeaderChunkEncoding::allocation_root(
                    &self.geometry,
                    self.root_width,
                    chunk.len(),
                    chunk.space.padding(),
                    next,
                )
            } else {
                ObjectHeaderChunkEncoding::continuation(
                    self.geometry.prefix().layout,
                    chunk.len(),
                    chunk.space.padding(),
                    next,
                )
            };
            (chunk.address, encoding)
        })
    }

    /// Returns chunk addresses and complete lengths in continuation order, beginning with chunk 0.
    ///
    /// Addresses are stored and base-relative. Lengths include signatures, record prefixes, and
    /// checksums.
    pub fn chunks(&self) -> impl ExactSizeIterator<Item = (RelativeAddress, u64)> + '_ {
        self.chunks
            .iter()
            .map(|chunk| (chunk.address, chunk.len().to_u64()))
    }
}

impl<'a> ObjectHeaderAllocationGeometry<'a> {
    /// Plans contiguous chunks that cover the complete supplied allocation.
    ///
    /// The caller establishes ownership and availability of the allocation and passes a stored,
    /// base-relative `address`. Equivalent to [`ObjectHeaderAllocation::new`] with the records
    /// parsed by [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the allocation cannot be materialized
    /// on this host, [`FormatError::OffsetOverflow`] if its exclusive end exceeds [`u64::MAX`],
    /// and [`FormatError::AddressTooLarge`] or [`FormatError::DefinedAddressIsUndefined`] if either
    /// endpoint is not a defined address at the output width.
    ///
    /// Returns [`FormatError::Internal`] if the allocation cannot represent the header, and
    /// [`FormatError::NestingDepthExceeded`] if more than 256 chunks, including chunk 0, are required.
    pub fn into_allocation(
        self,
        address: RelativeAddress,
        allocation_len: u64,
    ) -> Result<ObjectHeaderAllocation<'a>, FormatError> {
        let allocation_len = Self::allocation_len(self.widths(), address, allocation_len)?;
        self.plan_allocation(address, allocation_len)
    }

    /// Plans contiguous chunks using the caller's complete chunk lengths.
    ///
    /// `lengths` begins with chunk 0 and includes every signature, prefix, record, and checksum.
    /// Its sum must equal `allocation_len`. The caller establishes ownership and availability of
    /// the allocation and passes a stored, base-relative `address`. All retained records remain
    /// in chunk 0. Additional chunks contain padding, a continuation record, or both.
    ///
    /// Choose lengths from [`Self::root_chunk_lengths`] and [`Self::continuation_chunk_lengths`].
    /// The caller chooses any page alignment or placement policy.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the allocation cannot be materialized
    /// on this host, [`FormatError::OffsetOverflow`] if its exclusive end or the sum of `lengths`
    /// exceeds [`u64::MAX`], and [`FormatError::AddressTooLarge`] or
    /// [`FormatError::DefinedAddressIsUndefined`] if either endpoint is not a defined address at
    /// the output width.
    ///
    /// Returns [`FormatError::NestingDepthExceeded`] if `lengths` contains more than 256 chunks,
    /// [`FormatError::ObjectHeaderAllocationLengthMismatch`] if its sum differs from
    /// `allocation_len`, and [`FormatError::InvalidObjectHeaderChunkLength`] if `lengths` is empty
    /// or a chunk cannot represent its records in the supplied length.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::RelativeAddressExt;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::{
    ///     FormatWidths, ObjectHeaderAllocationGeometry, ObjectHeaderPrefix,
    /// };
    ///
    /// let geometry = ObjectHeaderAllocationGeometry::new(
    ///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    ///     FormatWidths::from_sizes(8, 8)?,
    ///     &[],
    /// )?;
    /// let lengths = [3_968, 128];
    /// assert!(geometry.root_chunk_lengths(true).any(|range| range.contains(&lengths[0])));
    /// assert!(geometry.continuation_chunk_lengths(false).contains(&lengths[1]));
    /// let plan = geometry.into_chunked_allocation(RelativeAddress::new(128), 4_096, &lengths)?;
    /// assert_eq!(plan.chunks().collect::<Vec<_>>(), [
    ///     (RelativeAddress::new(128), 3_968),
    ///     (RelativeAddress::new(4_096), 128),
    /// ]);
    /// assert_eq!(plan.encode()?.len(), 4_096);
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn into_chunked_allocation(
        self,
        mut address: RelativeAddress,
        allocation_len: u64,
        lengths: &[u64],
    ) -> Result<ObjectHeaderAllocation<'a>, FormatError> {
        let allocation_len = Self::allocation_len(self.widths(), address, allocation_len)?;
        if lengths.len() > MAX_OBJECT_HEADER_V2_CONTINUATIONS {
            return Err(FormatError::NestingDepthExceeded);
        }
        let actual = lengths.iter().try_fold(0_u64, |total, &length| {
            total
                .checked_add(length)
                .ok_or(FormatError::OffsetOverflow {
                    offset: total,
                    length,
                })
        })?;
        if actual != allocation_len.to_u64() {
            return Err(FormatError::ObjectHeaderAllocationLengthMismatch {
                expected: allocation_len.to_u64(),
                actual,
            });
        }
        let Some((&root_len, children)) = lengths.split_first() else {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: 0,
            });
        };
        let (root_width, root) = ChunkSpace::placed_root(&self, root_len, !children.is_empty())?;
        let mut chunks = Vec::with_capacity(lengths.len());
        let spaces =
            iter::once(Ok(root)).chain(children.iter().enumerate().map(|(index, &length)| {
                ChunkSpace::placed_continuation(
                    &self,
                    index + 1,
                    length,
                    index + 1 < children.len(),
                )
            }));
        for (index, space) in spaces.enumerate() {
            let space = space?;
            let next_address = address.checked_add(space.len().to_u64())?;
            let next = lengths
                .get(index + 1)
                .map(|length| length.to_usize().map(|len| (next_address, len)))
                .transpose()?;
            chunks.push(Chunk {
                address,
                space,
                next,
            });
            address = next_address;
        }
        Ok(ObjectHeaderAllocation {
            geometry: self,
            root_width,
            chunks,
            allocation_len,
        })
    }

    /// Plans complete chunks at the caller's stored allocation ranges.
    ///
    /// `allocations` begins with chunk 0, followed by continuation chunks in link order. The
    /// ranges may be physically separated or in decreasing address order. Each range includes
    /// all signatures, prefixes, records, padding, and checksums for its chunk. Retained records
    /// remain in chunk 0, in source order, with their flags and creation indices.
    ///
    /// Choose lengths from [`Self::root_chunk_lengths`] and [`Self::continuation_chunk_lengths`].
    /// The caller establishes allocation ownership, availability, and any PAGE placement policy.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NestingDepthExceeded`] if more than 256 chunks are supplied, and
    /// [`FormatError::InvalidObjectHeaderChunkLength`] if `allocations` is empty or a chunk
    /// cannot represent its records in the supplied length.
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the combined encoding length cannot
    /// be materialized on this host, [`FormatError::AddressTooLarge`] or
    /// [`FormatError::DefinedAddressIsUndefined`] if an endpoint is not a defined address at the
    /// output width, and [`FormatError::ObjectHeaderChunkOverlap`] if complete chunk ranges
    /// overlap.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::RelativeAddressExt;
    /// use hdf5_pure_core::AddressRange;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::FormatWidths;
    /// use hdf5_pure_format::__private::ObjectHeaderAllocationGeometry;
    /// use hdf5_pure_format::__private::ObjectHeaderPrefix;
    ///
    /// let geometry = ObjectHeaderAllocationGeometry::new(
    ///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    ///     FormatWidths::from_sizes(8, 8)?,
    ///     &[],
    /// )?;
    /// let allocations = [
    ///     AddressRange::new(RelativeAddress::new(128), 64)?,
    ///     AddressRange::new(RelativeAddress::new(4_096), 32)?,
    ///     AddressRange::new(RelativeAddress::new(2_048), 16)?,
    /// ];
    /// let plan = geometry.into_placed_allocation(allocations.iter().copied())?;
    /// for (allocation, (address, bytes)) in allocations.into_iter().zip(plan.encode_chunks()) {
    ///     assert_eq!(address, allocation.start());
    ///     assert_eq!(bytes.len() as u64, allocation.length());
    /// }
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn into_placed_allocation(
        self,
        mut allocations: impl ExactSizeIterator<Item = AddressRange<RelativeAddress>>,
    ) -> Result<ObjectHeaderAllocation<'a>, FormatError> {
        let count = allocations.len();
        if count > MAX_OBJECT_HEADER_V2_CONTINUATIONS {
            return Err(FormatError::NestingDepthExceeded);
        }
        let first = allocations
            .next()
            .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: 0,
            })?;
        let (root_width, root) = ChunkSpace::placed_root(&self, first.length(), count > 1)?;
        let mut ranges = iter::once((first, Some(root)))
            .chain(allocations.map(|range| (range, None)))
            .peekable();
        let mut chunks = Vec::with_capacity(count);
        let mut allocation_len = 0_usize;
        while let Some((range, root)) = ranges.next() {
            let len = Self::allocation_len(self.widths(), range.start(), range.length())?;
            allocation_len = allocation_len
                .checked_add(len)
                .filter(|&len| isize::try_from(len).is_ok())
                .ok_or(FormatError::ValueTooLargeForPlatform {
                    value: allocation_len.to_u64().saturating_add(range.length()),
                    target: "object header allocation",
                })?;
            let next = ranges
                .peek()
                .map(|(range, _)| range.length().to_usize().map(|len| (range.start(), len)))
                .transpose()?;
            let space = match root {
                Some(space) => space,
                None => ChunkSpace::placed_continuation(
                    &self,
                    chunks.len(),
                    range.length(),
                    next.is_some(),
                )?,
            };
            chunks.push(Chunk {
                address: range.start(),
                space,
                next,
            });
        }
        let mut order = (0..chunks.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&index| (chunks[index].address, index));
        for pair in order.windows(2) {
            let first = pair[0];
            let second = pair[1];
            if chunks[first]
                .address
                .checked_add(chunks[first].len().to_u64())?
                > chunks[second].address
            {
                return Err(FormatError::ObjectHeaderChunkOverlap { first, second });
            }
        }
        Ok(ObjectHeaderAllocation {
            geometry: self,
            root_width,
            chunks,
            allocation_len,
        })
    }

    /// Returns complete contiguous chunk ranges without consuming the parsed records.
    ///
    /// The ranges cover `allocation_len` bytes beginning at the stored, base-relative `address`.
    /// Uses the same chunk geometry as [`Self::into_allocation`]. The caller establishes
    /// allocation ownership, availability, and any PAGE placement policy.
    ///
    /// # Errors
    ///
    /// Returns the allocation-planning errors described by [`Self::into_allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::RelativeAddressExt;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::{
    ///     FormatWidths, ObjectHeaderAllocationGeometry, ObjectHeaderPrefix,
    /// };
    ///
    /// let geometry = ObjectHeaderAllocationGeometry::new(
    ///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    ///     FormatWidths::from_sizes(8, 8)?,
    ///     &[],
    /// )?;
    /// let address = RelativeAddress::new(128);
    /// let ranges = geometry.contiguous_allocations(address, 512)?;
    /// let plan = geometry.into_allocation(address, 512)?;
    /// assert_eq!(
    ///     ranges.iter().map(|range| (range.start(), range.length())).collect::<Vec<_>>(),
    ///     plan.chunks().collect::<Vec<_>>(),
    /// );
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn contiguous_allocations(
        &self,
        address: RelativeAddress,
        allocation_len: u64,
    ) -> Result<Vec<AddressRange<RelativeAddress>>, FormatError> {
        let allocation_len = Self::allocation_len(self.widths(), address, allocation_len)?;
        let (_, chunks) = self.plan_chunks(address, allocation_len)?;
        chunks
            .into_iter()
            .map(|chunk| AddressRange::new(chunk.address, chunk.len().to_u64()))
            .collect()
    }

    fn plan_allocation(
        self,
        address: RelativeAddress,
        allocation_len: usize,
    ) -> Result<ObjectHeaderAllocation<'a>, FormatError> {
        let (root_width, chunks) = self.plan_chunks(address, allocation_len)?;
        Ok(ObjectHeaderAllocation {
            geometry: self,
            root_width,
            chunks,
            allocation_len,
        })
    }

    fn plan_chunks(
        &self,
        address: RelativeAddress,
        allocation_len: usize,
    ) -> Result<(UintWidth, Vec<Chunk>), FormatError> {
        for root_width in [
            UintWidth::One,
            UintWidth::Two,
            UintWidth::Four,
            UintWidth::Eight,
        ] {
            let Some(space) = ChunkSpace::root(self, root_width, allocation_len)? else {
                continue;
            };
            let mut chunks = Vec::new();
            let mut chunk = Chunk {
                address,
                space,
                next: None,
            };
            while let Some(remaining) = chunk.space.remaining() {
                if chunks.len() + 1 >= MAX_OBJECT_HEADER_V2_CONTINUATIONS {
                    return Err(FormatError::NestingDepthExceeded);
                }
                let next_address = chunk.address.checked_add(chunk.len().to_u64())?;
                let next = Chunk {
                    address: next_address,
                    next: None,
                    space: remaining.continuation(self)?,
                };
                chunk.next = Some((next.address, next.len()));
                chunks.push(chunk);
                chunk = next;
            }
            chunks.push(chunk);
            return Ok((root_width, chunks));
        }
        Err(FormatError::Internal(format!(
            "a {allocation_len}-byte allocation cannot represent an object header with {} message bytes",
            self.records_len()
        )))
    }

    fn allocation_len(
        widths: FormatWidths,
        address: RelativeAddress,
        allocation_len: u64,
    ) -> Result<usize, FormatError> {
        if allocation_len > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: allocation_len,
                target: "object header allocation",
            });
        }
        let end = address.checked_add(allocation_len)?;
        Self::require_address(widths, address)?;
        Self::require_address(widths, end)?;
        allocation_len.to_usize()
    }

    fn require_address(widths: FormatWidths, address: RelativeAddress) -> Result<(), FormatError> {
        if address.get() > width::offset_width_max(widths.offsets) {
            return Err(FormatError::AddressTooLarge {
                address: address.get(),
                offset_size: widths.offsets.get(),
            });
        }
        if address.is_undefined(widths.offsets) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: address.get(),
                offset_size: widths.offsets.get(),
            });
        }
        Ok(())
    }
}

/// Complete chunk geometry and its planned continuation target.
#[derive(Debug)]
struct Chunk {
    address: RelativeAddress,
    space: ChunkSpace,
    /// The address and complete length of the next chunk, once planned.
    next: Option<(RelativeAddress, usize)>,
}

impl Chunk {
    fn len(&self) -> usize {
        self.space.len()
    }
}

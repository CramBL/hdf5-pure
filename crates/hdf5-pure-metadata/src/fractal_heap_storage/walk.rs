use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::DecodedStoredAddress;
use hdf5_pure_core::__private::MetadataBytesExt;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapBlock;
use hdf5_pure_format::__private::FractalHeapBlockFilters;
use hdf5_pure_format::__private::FractalHeapBlockLayout;
use hdf5_pure_format::__private::FractalHeapDirectBlock;
use hdf5_pure_format::__private::FractalHeapDirectBlockRef;
use hdf5_pure_format::__private::FractalHeapFreeSpaceManager;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::FractalHeapLayoutError;
use hdf5_pure_format::__private::FreeSpaceManagerHeaderRef;
use hdf5_pure_format::__private::HugeObjectRecordContext;
use hdf5_pure_format::__private::HugeObjectRecordDecoder;
use hdf5_pure_format::__private::HugeObjectTrackerRecord;
use hdf5_pure_format::__private::Narrow;

use crate::fractal_heap;
use crate::fractal_heap::HeapSource;

/// Describes a failure to prove complete ownership of a fractal heap's file storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FractalHeapStorageError {
    /// A lower-level HDF5 parser or source read failed.
    Format(FormatError),
    /// The heap's ownership graph or structural metadata is inconsistent.
    InvalidStorage,
    /// The heap header does not define valid doubling-table geometry.
    Layout(FractalHeapLayoutError),
    /// A direct block's filter pipeline has an active filter, identified by its filter ID, that
    /// this crate does not decode.
    UnsupportedFilter(u16),
}

impl From<FormatError> for FractalHeapStorageError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<FractalHeapLayoutError> for FractalHeapStorageError {
    fn from(error: FractalHeapLayoutError) -> Self {
        Self::Layout(error)
    }
}

/// Represents the complete set of file allocations owned by one supported fractal heap.
///
/// The set contains the `FRHP` header, every allocated managed direct and indirect block, the
/// huge-object version 2 B-tree when present, and every separately allocated huge-object payload.
/// When a managed-space manager is present, the set contains its header and any allocated section
/// list, including reserved capacity. Logical heap sections are excluded from the allocation set.
/// Tiny objects are stored entirely in heap IDs, so the set omits them.
///
/// The walker returns this type only after it has accounted for every supported allocation and
/// proven the allocations pairwise disjoint. Unsupported heap features prevent construction.
/// The heap structures are defined in "Fractal Heap" of the [format specification, version
/// 4.0][heap]. The manager structures are defined in "Free-space Index" of the same
/// [specification][manager].
///
/// [heap]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
/// [manager]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FractalHeapStorage {
    allocations: Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
}

impl FractalHeapStorage {
    /// Returns the proven owned allocations, each with its kind, in file-address order.
    pub fn allocations(&self) -> &[(NonEmptyRange<StoredAddress>, FractalHeapAllocation)] {
        &self.allocations
    }
}

/// The structure a fractal heap allocation holds.
///
/// The heap structures are defined in "Fractal Heap" of the [format specification, version
/// 4.0][heap]. The manager structures are defined in "Free-space Index" of the same
/// [specification][manager].
///
/// [heap]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
/// [manager]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FractalHeapAllocation {
    /// A managed direct block, `FHDB`.
    DirectBlock,
    /// The `FRHP` heap header.
    Header,
    /// The separately allocated payload of a huge object.
    HugeObject,
    /// The header or a node of the version 2 B-tree that indexes the huge objects.
    HugeObjectIndex,
    /// A managed indirect block, `FHIB`.
    IndirectBlock,
    /// The `FSHD` header of the managed-space free-space manager.
    ManagedFsmHeader,
    /// The complete `FSSE` allocation, including reserved capacity.
    ManagedFsmSectionList,
}

/// Returns the complete allocation set for the heap at `heap_header_address`.
///
/// The walker resolves stored addresses against [`ReadAt::metadata_origin`] for parsing.
/// It preserves metadata borrowing, shared ownership, and physical ranges. Owned extents use
/// stored coordinates. The walker bounds every allocation and parses managed blocks through
/// [`FractalHeapBlockLayout`]. Checksummed direct blocks are read and validated in full,
/// regardless of the `checksum` feature. Direct blocks without checksums require only their prefix.
/// A filtered direct block is read at its filtered size and decoded, and its decoded bytes are
/// validated in full.
/// Managed-space manager headers and section lists also require checksum validation, regardless
/// of the `checksum` feature. The walker reads only the used section-list bytes and accounts for
/// the complete allocation. Huge-object payload contents are omitted from the reads.
/// The walker decodes huge-object tracker types 1 through 4 and records payload extents at their
/// encoded lengths. It checks the header's huge-object size total against the sum of decoded
/// lengths.
///
/// # Errors
///
/// Returns [`FractalHeapStorageError::UnsupportedFilter`] if a filtered direct block has an active
/// filter this crate does not decode. Returns [`FractalHeapStorageError::InvalidStorage`]
/// for duplicate blocks, contradictory allocation accounting, an unexpected huge-object index
/// layout, or overlapping allocations. Returns [`FractalHeapStorageError::Layout`] for invalid
/// layout calculations and [`FractalHeapStorageError::Format`] for parser or source errors,
/// including malformed block geometry, incorrect heap-header owner addresses, truncated
/// allocations, invalid checksums, filtered blocks that do not decode, and unsupported serialized
/// manager section classes.
pub fn collect_fractal_heap_storage_from_source(
    source: &dyn ReadAt<StoredAddress>,
    heap_header_address: StoredAddress,
    widths: FormatWidths,
) -> Result<FractalHeapStorage, FractalHeapStorageError> {
    let (header, header_range) = fractal_heap::read_header_and_range_from_source(
        &HeapSource::new(source),
        heap_header_address,
        widths,
    )?;
    let blocks =
        FractalHeapBlockLayout::new(&header, widths.offsets, widths.lengths, heap_header_address)?;

    let mut allocations = vec![(
        extent_in_source(source, heap_header_address, header_range.length())?,
        FractalHeapAllocation::Header,
    )];

    let mut managed = ManagedStorageWalk::new(source, &header, &blocks, &mut allocations);
    managed.collect()?;

    collect_huge_storage(source, &header, widths, &mut allocations)?;

    collect_managed_fsm_storage(source, &header, widths, &mut allocations)?;

    allocations.sort_unstable_by_key(|&(extent, _)| extent);
    if allocations
        .windows(2)
        .any(|pair| pair[0].0.end() > pair[1].0.start())
    {
        return Err(FractalHeapStorageError::InvalidStorage);
    }
    Ok(FractalHeapStorage { allocations })
}

struct ManagedStorageWalk<'a, 'e> {
    source: &'a dyn ReadAt<StoredAddress>,
    header: &'a FractalHeapHeader,
    blocks: &'a FractalHeapBlockLayout,
    visited: BTreeSet<StoredAddress>,
    allocations: &'e mut Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
    allocated_direct_space: u64,
}

impl<'a, 'e> ManagedStorageWalk<'a, 'e> {
    fn new(
        source: &'a dyn ReadAt<StoredAddress>,
        header: &'a FractalHeapHeader,
        blocks: &'a FractalHeapBlockLayout,
        allocations: &'e mut Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
    ) -> Self {
        Self {
            source,
            header,
            blocks,
            allocations,
            visited: BTreeSet::new(),
            allocated_direct_space: 0,
        }
    }

    fn collect(&mut self) -> Result<(), FractalHeapStorageError> {
        let Some(first) = self.blocks.root()? else {
            if self.header.current_rows_in_root_indirect_block != 0
                || self.header.free_space_in_managed_blocks != 0
                || self.header.managed_space != 0
                || self.header.allocated_managed_space != 0
                || self.header.direct_block_allocation_iterator_offset != 0
                || self.header.managed_objects_count != 0
            {
                return Err(FractalHeapStorageError::InvalidStorage);
            }
            return Ok(());
        };
        let span = match first {
            FractalHeapBlock::Direct(block) => block.decoded_size(),
            FractalHeapBlock::Indirect(block) => {
                self.blocks.layout().indirect_heap_size(block.rows())?
            }
        };
        if self.header.managed_space != span {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        let mut pending = vec![first];
        while let Some(block) = pending.pop() {
            let address = match block {
                FractalHeapBlock::Direct(block) => block.address(),
                FractalHeapBlock::Indirect(block) => block.address(),
            };
            if !self.visited.insert(address) {
                return Err(FractalHeapStorageError::InvalidStorage);
            }
            match block {
                FractalHeapBlock::Direct(block) => {
                    let reference = block
                        .at(BaseAddress::new(self.source.metadata_origin()?.get())
                            .resolve(address)?)?;
                    let extent =
                        extent_in_source(self.source, address, reference.range().length())?;
                    match block.filters() {
                        Some(filters) => self.check_filtered_direct(block, reference, filters)?,
                        None => self.check_direct(reference)?,
                    }
                    self.allocations
                        .push((extent, FractalHeapAllocation::DirectBlock));
                    self.allocated_direct_space = self
                        .allocated_direct_space
                        .checked_add(block.decoded_size())
                        .ok_or(FractalHeapStorageError::InvalidStorage)?;
                }
                FractalHeapBlock::Indirect(block) => {
                    let reference = block
                        .at(BaseAddress::new(self.source.metadata_origin()?.get())
                            .resolve(address)?)?;
                    let range = reference.parse_range();
                    let extent = extent_in_source(self.source, address, range.length())?;
                    let heap_source = HeapSource::new(self.source);
                    let bytes = heap_source.read_range(range)?;
                    let view = reference.parse(bytes.region())?;
                    self.allocations
                        .push((extent, FractalHeapAllocation::IndirectBlock));
                    for child in view.children() {
                        pending.push(child?);
                    }
                }
            }
        }
        if self.allocated_direct_space != self.header.allocated_managed_space {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        Ok(())
    }

    /// Validates an unfiltered direct block: in full if the heap header requires checksums, and
    /// its prefix otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`FractalHeapStorageError::Format`] if the read or the validation fails.
    fn check_direct(
        &self,
        reference: FractalHeapDirectBlockRef<'_>,
    ) -> Result<(), FractalHeapStorageError> {
        let checksummed = self.header.flags
            & hdf5_pure_format::__private::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED
            != 0;
        let range = if checksummed {
            reference.parse_range()
        } else {
            reference.prefix_range()?
        };
        let heap_source = HeapSource::new(self.source);
        let bytes = heap_source.read_range(range)?;
        let region = bytes.region();
        if checksummed {
            reference.parse_checked(region)?;
        } else {
            reference.parse_prefix(region)?;
        }
        Ok(())
    }

    /// Decodes a filtered direct block and validates its decoded bytes in full.
    ///
    /// # Errors
    ///
    /// Returns [`FractalHeapStorageError::UnsupportedFilter`] if an active filter has no decoder
    /// or an active shuffle filter has an element width other than one byte, and
    /// [`FractalHeapStorageError::Format`] if the read, the decoding, or the validation of the
    /// decoded bytes fails otherwise.
    fn check_filtered_direct(
        &self,
        block: FractalHeapDirectBlock<'_>,
        reference: FractalHeapDirectBlockRef<'_>,
        filters: FractalHeapBlockFilters<'_>,
    ) -> Result<(), FractalHeapStorageError> {
        let heap_source = HeapSource::new(self.source);
        let encoded = heap_source.read_range(reference.range())?;
        let decoded =
            crate::fractal_heap::decode_direct_block(&encoded, filters, block.decoded_size())
                .map_err(|error| {
                    #[expect(
                        clippy::wildcard_enum_match_arm,
                        reason = "FormatError is non_exhaustive and only UnsupportedFilter maps to a dedicated variant"
                    )]
                    match error {
                        FormatError::UnsupportedFilter(filter_id) => {
                            FractalHeapStorageError::UnsupportedFilter(filter_id)
                        }
                        error => FractalHeapStorageError::Format(error),
                    }
                })?;
        reference.parse_decoded_checked(&decoded)?;
        Ok(())
    }
}

/// Records the manager header and complete section-list allocation after client-0 validation.
///
/// Section records describe logical heap space and are excluded from the owned file extents.
///
/// # Errors
///
/// Returns [`FractalHeapStorageError::InvalidStorage`] if the section-list address is undefined
/// with nonzero size or space totals. Returns [`FractalHeapStorageError::Format`] for parser,
/// source, or range failures, including unsupported serialized section classes.
fn collect_managed_fsm_storage(
    source: &dyn ReadAt<StoredAddress>,
    heap: &FractalHeapHeader,
    widths: FormatWidths,
    allocations: &mut Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
) -> Result<(), FractalHeapStorageError> {
    let address = heap.managed_block_free_space_manager_address;
    if address.is_undefined(widths.offsets) {
        return Ok(());
    }
    let origin = BaseAddress::new(source.metadata_origin()?.get());
    let heap_source = HeapSource::new(source);
    let reference = FreeSpaceManagerHeaderRef::new(widths, origin.resolve(address)?)?;
    let extent = extent_in_source(source, address, reference.range().length())?;
    let range = reference.parse_range();
    let bytes = heap_source.read_range(range)?;
    let frame = reference.parse_checked(bytes.region())?;
    let manager = FractalHeapFreeSpaceManager::from_frame(frame, heap)?;
    let frame = manager.header();
    allocations.push((extent, FractalHeapAllocation::ManagedFsmHeader));
    let DecodedStoredAddress::Defined(list_address) = frame.section_list_addr() else {
        if frame.section_list_used() != 0
            || frame.section_list_allocated() != 0
            || frame.total_space() != 0
        {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        return Ok(());
    };
    let reference = manager.section_list_ref(address, origin.resolve(list_address)?)?;
    let extent = extent_in_source(source, list_address, reference.range().length())?;
    let range = reference.parse_range();
    let bytes = heap_source.read_range(range)?;
    reference.parse_checked(bytes.region())?;
    allocations.push((extent, FractalHeapAllocation::ManagedFsmSectionList));
    Ok(())
}

/// Records the huge-object tracker allocations and encoded payload extents.
///
/// # Errors
///
/// Returns [`FractalHeapStorageError::InvalidStorage`] if record counts or decoded-size totals
/// disagree, numeric keys repeat, or the tracker encoding differs from the heap's parameters.
/// Returns [`FractalHeapStorageError::Format`] for parser, source, or extent errors.
fn collect_huge_storage(
    source: &dyn ReadAt<StoredAddress>,
    heap: &FractalHeapHeader,
    widths: FormatWidths,
    allocations: &mut Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
) -> Result<(), FractalHeapStorageError> {
    let tree_address = heap.btree_huge_objects_address;
    if tree_address.is_undefined(widths.offsets) {
        if heap.huge_objects_count != 0 || heap.huge_objects_size != 0 {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        return Ok(());
    }
    let header = BTreeV2Header::parse_from_source(source, tree_address, widths)?;
    let decoder = HugeObjectRecordContext::new(heap, widths)?
        .resolve(&header)
        .map_err(|_error| FractalHeapStorageError::InvalidStorage)?;

    if header.total_records != heap.huge_objects_count {
        return Err(FractalHeapStorageError::InvalidStorage);
    }
    let nodes = BTreeV2Layout::new(&header, widths.offsets)?;
    allocations.push((
        extent_in_source(
            source,
            tree_address,
            hdf5_pure_format::__private::btree_v2_header_size(widths.offsets, widths.lengths)
                .to_u64(),
        )?,
        FractalHeapAllocation::HugeObjectIndex,
    ));
    HugeStorageWalk {
        source,
        decoder,
        allocations,
        keys: BTreeSet::new(),
        payload_bytes: 0,
        count: 0,
    }
    .collect(&header, &nodes, heap.huge_objects_size)
}

/// Accumulates huge-object allocations, numeric keys, and decoded-size totals.
struct HugeStorageWalk<'a, 'e> {
    source: &'a dyn ReadAt<StoredAddress>,
    decoder: HugeObjectRecordDecoder,
    allocations: &'e mut Vec<(NonEmptyRange<StoredAddress>, FractalHeapAllocation)>,
    keys: BTreeSet<u64>,
    /// The sum of decoded object sizes from the tracker records.
    payload_bytes: u64,
    count: u64,
}

impl HugeStorageWalk<'_, '_> {
    /// Collects complete index allocations and checks record and decoded-size totals.
    ///
    /// # Errors
    ///
    /// Returns [`FractalHeapStorageError::InvalidStorage`] if subtree counts or final totals
    /// disagree, and the errors of [`record`](Self::record) or parsing a tracker node otherwise.
    fn collect(
        mut self,
        header: &BTreeV2Header,
        nodes: &BTreeV2Layout,
        decoded_size: u64,
    ) -> Result<(), FractalHeapStorageError> {
        let mut pending: Vec<_> = nodes.root().into_iter().collect();
        let mut visited = BTreeSet::new();
        while let Some(node) = pending.pop() {
            if !visited.insert(node.address()) {
                return Err(FormatError::InvalidBTreeV2Signature.into());
            }
            let Self {
                source,
                decoder: _,
                allocations,
                keys: _,
                payload_bytes: _,
                count,
            } = &mut self;
            let allocation =
                extent_in_source(*source, node.address(), u64::from(header.node_size))?;
            let bytes =
                source.read_metadata(allocation.start(), allocation.length().get().to_usize()?)?;
            let view = node.parse(&bytes)?;
            allocations.push((allocation, FractalHeapAllocation::HugeObjectIndex));
            *count = count
                .checked_add(view.record_count().to_u64())
                .ok_or(FractalHeapStorageError::InvalidStorage)?;
            for index in 0..view.record_count() {
                self.record(view.record(index)?)?;
            }
            let mut total = view.record_count().to_u64();
            for index in 0..=view.record_count() {
                if let Some(child) = view.child(index)? {
                    total = total
                        .checked_add(child.total_records())
                        .ok_or(FractalHeapStorageError::InvalidStorage)?;
                    pending.push(child);
                }
            }
            if total != node.total_records() {
                return Err(FractalHeapStorageError::InvalidStorage);
            }
        }
        if self.count != header.total_records || self.payload_bytes != decoded_size {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        Ok(())
    }

    /// Records one encoded payload extent and adds its decoded size to the total.
    ///
    /// # Errors
    ///
    /// Returns [`FractalHeapStorageError::InvalidStorage`] if a numeric key repeats or the
    /// decoded-size sum overflows. Returns [`FractalHeapStorageError::Format`] if parsing the
    /// record or bounding its complete encoded allocation fails.
    fn record(&mut self, bytes: &[u8]) -> Result<(), FractalHeapStorageError> {
        let Self {
            source,
            decoder,
            allocations,
            keys,
            payload_bytes,
            count: _,
        } = self;
        let (key, address, encoded_size, decoded_size) = match decoder.parse(bytes)? {
            HugeObjectTrackerRecord::Indirect(record) => (
                Some(record.id),
                record.address,
                record.length,
                record.length,
            ),
            HugeObjectTrackerRecord::FilteredIndirect(record) => {
                let location = record.location();
                (
                    Some(record.id()),
                    location.address(),
                    location.encoded_size(),
                    location.decoded_size(),
                )
            }
            HugeObjectTrackerRecord::Direct(record) => {
                (None, record.address, record.length, record.length)
            }
            HugeObjectTrackerRecord::FilteredDirect(record) => {
                let location = record.location();
                (
                    None,
                    location.address(),
                    location.encoded_size(),
                    location.decoded_size(),
                )
            }
        };
        if key.is_some_and(|key| !keys.insert(key)) {
            return Err(FractalHeapStorageError::InvalidStorage);
        }
        *payload_bytes = payload_bytes
            .checked_add(decoded_size)
            .ok_or(FractalHeapStorageError::InvalidStorage)?;
        allocations.push((
            extent_in_source(*source, address, encoded_size)?,
            FractalHeapAllocation::HugeObject,
        ));
        Ok(())
    }
}

/// Bounds a nonempty allocation in stored coordinates.
///
/// # Errors
///
/// Returns [`FractalHeapStorageError::Format`] with [`FormatError::OffsetOverflow`] if `length`
/// is zero or the end exceeds [`u64::MAX`], or [`FormatError::UnexpectedSourceEof`] if the
/// allocation exceeds [`ReadAt::len`]. Both errors report stored coordinates.
fn extent_in_source(
    source: &dyn ReadAt<StoredAddress>,
    address: StoredAddress,
    length: u64,
) -> Result<NonEmptyRange<StoredAddress>, FractalHeapStorageError> {
    let positive_length = NonZeroU64::new(length).ok_or(FormatError::OffsetOverflow {
        offset: address.get(),
        length,
    })?;
    let extent = NonEmptyRange::new(address, positive_length)?;
    if extent.end().get() > source.len() {
        return Err(FormatError::UnexpectedSourceEof {
            expected: extent.end().get(),
            available: source.len(),
        }
        .into());
    }
    Ok(extent)
}

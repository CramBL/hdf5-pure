//! Stored-address layout planning for file creation.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::SectionInfoCounts;
use hdf5_pure_format::__private::write;
use hdf5_pure_io::__private::Reservation;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::ManagerKind;

pub(super) use crate::chunked_write::ArrayMeasure;
use crate::chunked_write::ChunkArrayGeometry;
use crate::chunked_write::EmptyChunkIndex;
use crate::error::FormatError;
use crate::file_allocation::FileAllocation;
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::NUM_FILE_FSM_MANAGERS;
use crate::free_space_manager::{self, EncodedManager};

/// A stored file address and the byte length reserved there.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Allocation {
    pub(super) address: RelativeAddress,
    pub(super) length: ByteLength,
}

impl Allocation {
    /// Reserves a region for the supplied allocation class.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`FileAllocation::reserve`].
    fn reserve(
        allocation: &mut FileAllocation,
        length: ByteLength,
        class: AllocationClass,
    ) -> Result<Self, FormatError> {
        let address = allocation.reserve(length, class)?;
        Ok(Self { address, length })
    }

    /// Reserves a region within one 512-byte physical sector when `length` fits, falling back to
    /// single-page placement when neither the current nor the next page holds a single-sector slot.
    fn reserve_in_physical_sector(
        allocation: &mut FileAllocation,
        length: ByteLength,
        class: AllocationClass,
    ) -> Result<Self, FormatError> {
        let address = allocation.reserve_in_physical_sector(length, class)?;
        Ok(Self { address, length })
    }

    /// Resolves the complete allocation to a physical output range.
    ///
    /// # Errors
    ///
    /// Returns the address errors of [`Reservation::new`].
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "reached by `file_writer::source` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    pub(super) fn reservation<T>(
        &self,
        base: BaseAddress,
        value: T,
    ) -> Result<Reservation<T>, FormatError> {
        let Self { address, length } = self;
        Reservation::new(base, *address, *length, value)
    }
}

/// The byte lengths of an object's header and optional dense storage.
///
/// Dense attribute and link storage include their heaps and indexes.
pub(super) struct ObjectMeasure {
    pub(super) header: ByteLength,
    pub(super) header_tail: Option<HeaderTailSectorPlan>,
    pub(super) attributes: Option<ByteLength>,
    pub(super) links: Option<ByteLength>,
}

impl ObjectMeasure {
    /// Reserves the header, dense attributes, and dense links in that order.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`FileAllocation::reserve_in_physical_sector`] and [`FileAllocation::reserve`].
    pub(super) fn reserve(
        self,
        allocation: &mut FileAllocation,
    ) -> Result<ObjectAllocation, FormatError> {
        let Self {
            header,
            header_tail,
            attributes,
            links,
        } = self;
        let (header, header_nil_padding) = match header_tail {
            Some(tail) => {
                let (address, nil_padding, length) =
                    allocation.reserve_header_with_sector_tail(tail)?;
                (Allocation { address, length }, nil_padding)
            }
            None => (
                Allocation::reserve_in_physical_sector(
                    allocation,
                    header,
                    AllocationClass::Metadata,
                )?,
                0,
            ),
        };
        let attributes = attributes
            .map(|length| Allocation::reserve(allocation, length, AllocationClass::Metadata))
            .transpose()?;
        let links = links
            .map(|length| Allocation::reserve(allocation, length, AllocationClass::Metadata))
            .transpose()?;
        Ok(ObjectAllocation {
            header,
            header_nil_padding,
            attributes,
            links,
        })
    }
}

/// Stored reservations for one object's header and optional dense storage.
pub(super) struct ObjectAllocation {
    pub(super) header: Allocation,
    pub(super) header_nil_padding: usize,
    pub(super) attributes: Option<Allocation>,
    pub(super) links: Option<Allocation>,
}

/// A dataset's payload length, storage kind, and optional array geometry.
///
/// The writer retains array block lengths separately from the chunk payload length.
pub(super) struct DataMeasure {
    /// The payload length, excluding the index when `array` is present.
    raw_length: ByteLength,
    kind: DataKind,
    /// Address-independent geometry for an allocated chunk array.
    pub(super) array: Option<ArrayMeasure>,
}

impl DataMeasure {
    /// Records a complete data-region length.
    pub(super) fn new(raw_length: ByteLength, kind: DataKind) -> Self {
        Self {
            raw_length,
            kind,
            array: None,
        }
    }

    /// Measures chunked storage from its payload length and optional array geometry.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the combined payload and index length exceeds
    /// [`u64::MAX`]. Propagates array planning and length errors.
    pub(super) fn chunked(
        raw_length: ByteLength,
        geometry: Option<ChunkArrayGeometry<'_>>,
    ) -> Result<Self, FormatError> {
        let measure = Self {
            raw_length,
            kind: DataKind::Chunked,
            array: geometry.map(ArrayMeasure::new).transpose()?,
        };
        measure.length()?;
        Ok(measure)
    }

    /// Returns whether the region uses a chunked layout.
    pub(super) fn is_chunked(&self) -> bool {
        matches!(self.kind, DataKind::Chunked)
    }

    /// Returns scalar geometry for an allocated array with no stored chunks.
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "reached by `file_writer::source` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    pub(super) fn empty_index(&self) -> Option<EmptyChunkIndex> {
        match &self.array {
            Some(ArrayMeasure::Empty(index)) => Some(*index),
            _ => None,
        }
    }

    /// Returns the combined payload and index length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the combined length exceeds [`u64::MAX`].
    /// Propagates errors from [`EmptyChunkIndex::length`].
    pub(super) fn length(&self) -> Result<ByteLength, FormatError> {
        let Self {
            raw_length,
            kind: _,
            array,
        } = self;
        checked_length(
            *raw_length,
            array.as_ref().map_or(Ok(ByteLength::new(0)), |array| {
                array.length().map(ByteLength::new)
            })?,
        )
    }

    /// Returns the array address after the payload, or [`None`] for storage without an array.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the payload end exceeds [`u64::MAX`].
    pub(super) fn array_address(
        &self,
        payload: RelativeAddress,
    ) -> Result<Option<RelativeAddress>, FormatError> {
        let Self {
            raw_length,
            kind: _,
            array,
        } = self;
        array
            .as_ref()
            .map(|_| payload.checked_add(raw_length.get()))
            .transpose()
    }

    /// Returns the recorded payload length, excluding separately measured array metadata.
    pub(super) fn payload_length(&self) -> ByteLength {
        self.raw_length
    }

    /// Reserves raw storage, returning [`None`] for an empty contiguous region.
    ///
    /// A zero-length chunked region has a reservation at the current end of allocation.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::length`] and [`FileAllocation::reserve`].
    pub(super) fn reserve(
        &self,
        allocation: &mut FileAllocation,
    ) -> Result<Option<Allocation>, FormatError> {
        if self.empty_contiguous() {
            Ok(None)
        } else {
            Allocation::reserve(allocation, self.length()?, AllocationClass::Raw).map(Some)
        }
    }

    fn empty_contiguous(&self) -> bool {
        let Self {
            raw_length,
            kind,
            array: _,
        } = self;
        raw_length.is_zero() && matches!(kind, DataKind::Contiguous)
    }
}

/// The storage layout used to interpret a dataset region's length.
#[derive(Clone, Copy)]
pub(super) enum DataKind {
    Chunked,
    Contiguous,
}

/// The superblock extension, final allocation end, and optional manager for a classic strategy.
pub(super) struct ClassicLayout {
    pub(super) extension: Option<Allocation>,
    pub(super) end: RelativeAddress,
    pub(super) manager: Option<EncodedManager>,
}

impl ClassicLayout {
    /// Places the optional extension and releases unused aggregate tails.
    ///
    /// With `persist`, serializes remaining reusable space into a manager at the file's tail.
    ///
    /// # Errors
    ///
    /// Propagates reservation and cleanup errors from [`FileAllocation::reserve`],
    /// [`FileAllocation::finish`], and [`FileAllocation::finish_persisted`].
    pub(super) fn finish(
        mut allocation: FileAllocation,
        extension_len: Option<ByteLength>,
        persist: bool,
    ) -> Result<Self, FormatError> {
        let extension = extension_len
            .map(|length| Allocation::reserve(&mut allocation, length, AllocationClass::Metadata))
            .transpose()?;
        let (end, manager) = if persist {
            allocation.finish_persisted()?
        } else {
            (allocation.finish()?, None)
        };
        Ok(Self {
            extension,
            end,
            manager,
        })
    }
}

/// Free page tails around global-heap collections, grouped by manager kind.
#[derive(Default)]
pub(super) struct CollectionSections {
    pub(super) metadata: Vec<FreeSection>,
    pub(super) raw: Vec<FreeSection>,
    pub(super) large: Vec<FreeSection>,
}

/// Page-aligned global-heap reservations and the free space around them.
pub(super) struct PagedCollections {
    page: FileSpacePageSize,
    /// The first stored address available for following object metadata.
    pub(super) end: RelativeAddress,
    pub(super) sections: CollectionSections,
}

impl PagedCollections {
    /// Creates an empty collection layout with its cursor at `start`.
    ///
    /// The first reservation is aligned to `page`.
    pub(super) fn new(start: RelativeAddress, page: FileSpacePageSize) -> Self {
        Self {
            page,
            end: start,
            sections: CollectionSections::default(),
        }
    }

    /// Reserves a collection on a fresh page run and records the surrounding free space.
    ///
    /// Classifies the final page tail as small raw or generic large according to `length`.
    /// Free space before the collection belongs to the metadata manager.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the region or page padding exceeds [`u64::MAX`].
    pub(super) fn reserve(&mut self, length: ByteLength) -> Result<Allocation, FormatError> {
        let Self {
            page,
            end: cursor,
            sections,
        } = self;
        let CollectionSections {
            metadata,
            raw,
            large,
        } = sections;
        let start = align(*cursor, *page)?;
        metadata.extend(section_between(*cursor, start));
        let end = start.checked_add(length.get())?;
        *cursor = align(end, *page)?;
        if let Some(section) = section_between(end, *cursor) {
            if length >= ByteLength::new(page.get()) {
                large.push(section);
            } else {
                raw.push(section);
            }
        }
        Ok(Allocation {
            address: start,
            length,
        })
    }
}

/// Dataset placements, serialized managers, and region boundaries for PAGE output.
///
/// Addresses and boundaries are stored file coordinates. The caller supplies each dataset's
/// retained value through the placement callback.
pub(super) struct PagedLayout<T> {
    pub(super) extension: Allocation,
    /// Callback results in dataset measurement order.
    pub(super) data: Vec<T>,
    /// Array block placements paired with dataset indices, in measurement order.
    pub(super) arrays: Vec<(usize, ArrayAllocation)>,
    /// Dataset indices in the shared small-raw page run.
    pub(super) small: Vec<usize>,
    /// Dataset indices with separate page-aligned runs.
    pub(super) large: Vec<usize>,
    /// Manager header addresses in File Space Info slot order, undefined for inactive slots.
    pub(super) slots: [DecodedRelativeAddress; NUM_FILE_FSM_MANAGERS],
    /// Metadata, small-raw, and generic-large managers in emission order.
    pub(super) managers: [Option<EncodedManager>; 3],
    /// The stored address after the extension and manager blocks, before page padding.
    pub(super) metadata_end: RelativeAddress,
    /// The first stored address of the raw-data region.
    pub(super) raw_start: RelativeAddress,
    /// The stored address after the small raw regions, before page padding.
    pub(super) small_end: RelativeAddress,
    /// The page-aligned end of allocation.
    pub(super) end: RelativeAddress,
}

impl<T> PagedLayout<T> {
    /// Plans array blocks, the extension, managers, and payloads after object metadata.
    ///
    /// `metadata_end` is the stored address before array placement. `sections` contains free
    /// page tails from collection placement. Reserves each complete array, extension, and manager
    /// block in metadata pages. Small blocks stay within one page, and blocks at least one page
    /// long start at page boundaries. With `persist`, serializes the active managers with capacity
    /// for the placement gaps.
    ///
    /// Calls `bind` once per dataset in measurement order with its index, payload allocation, and
    /// optional array placement. Passes [`None`] for an empty contiguous region's allocation.
    /// Small payloads share a page run, and each large payload starts on a page boundary.
    /// Stores callback results in [`Self::data`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a region or its padding exceeds [`u64::MAX`],
    /// or [`FormatError::Internal`] if manager capacity exceeds its section bound or serialized
    /// lengths differ from their reservations. Returns [`FormatError::AllocationFailed`] if
    /// reserving array address storage fails. Propagates array planning, `bind`, and manager
    /// serialization errors.
    ///
    /// # Performance
    ///
    /// Retains one address per complete array block. Measures the supplied section sizes before
    /// retrying tail placement. Retries use retained counts and size groups, without calling
    /// `bind` or serializing managers. Serializes each
    /// active manager after placement.
    pub(super) fn new<'a>(
        widths: FormatWidths,
        page: FileSpacePageSize,
        persist: bool,
        metadata_end: RelativeAddress,
        extension_length: ByteLength,
        measurements: impl ExactSizeIterator<Item = &'a DataMeasure> + Clone,
        sections: CollectionSections,
        mut bind: impl FnMut(
            usize,
            Option<Allocation>,
            Option<&ArrayAllocation>,
        ) -> Result<T, FormatError>,
    ) -> Result<Self, FormatError> {
        let CollectionSections {
            metadata: mut meta_sections,
            raw: mut raw_sections,
            large: mut large_sections,
        } = sections;
        let mut array_arena = MetadataArena::new(page, metadata_end);
        let mut arrays = Vec::new();
        for (index, measure) in measurements.clone().enumerate() {
            if let Some(array) = &measure.array {
                arrays
                    .try_reserve(1)
                    .map_err(|source| FormatError::AllocationFailed {
                        values: arrays.len() + 1,
                        source,
                    })?;
                arrays.push((index, ArrayAllocation::new(&mut array_arena, array)?));
            }
        }
        let MetadataArena {
            page: _,
            cursor: array_end,
            occupied_end: _,
            metadata,
            large: padding,
        } = array_arena;
        meta_sections.extend(metadata);
        large_sections.extend(padding);
        let mut small = Vec::new();
        let mut large = Vec::new();
        let mut small_total = ByteLength::new(0);
        let mut large_sizes = Vec::new();
        for (index, measure) in measurements.clone().enumerate() {
            if measure.empty_contiguous() {
                continue;
            }
            let length = measure.payload_length();
            if length < ByteLength::new(page.get()) {
                small.push(index);
                small_total = checked_length(small_total, length)?;
            } else {
                large.push(index);
                let padding =
                    ByteLength::new((page.get() - length.get() % page.get()) % page.get());
                checked_length(length, padding)?;
                if !padding.is_zero() {
                    large_sizes.push(padding);
                }
            }
        }
        large_sizes.extend(
            large_sections
                .iter()
                .map(|section| ByteLength::new(section.size)),
        );
        let mut raw_sizes: Vec<_> = raw_sections
            .iter()
            .map(|section| ByteLength::new(section.size))
            .collect();
        let raw_tail = ByteLength::new((page.get() - small_total.get() % page.get()) % page.get());
        if !raw_tail.is_zero() {
            raw_sizes.push(raw_tail);
        }
        let TailLayout {
            extension,
            locations,
            arena,
        } = TailLayout::new(
            widths,
            page,
            persist,
            array_end,
            extension_length,
            &meta_sections,
            &raw_sizes,
            &large_sizes,
        )?;
        let MetadataArena {
            page: _,
            cursor: raw_start,
            occupied_end: metadata_end,
            metadata,
            large: padding,
        } = arena;
        meta_sections.extend(metadata);
        large_sections.extend(padding);
        let mut slots = [DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS];
        for location in locations.iter().flatten() {
            let (slot, _) = free_space_manager::manager_wire(location.kind);
            slots[slot] = DecodedRelativeAddress::Defined(location.header);
        }
        let small_end = raw_start.checked_add(small_total.get())?;
        let mut small_cursor = raw_start;
        let mut cursor = align(small_end, page)?;
        if !small_total.is_zero() {
            raw_sections.extend(section_between(small_end, cursor));
        }
        let mut data = Vec::with_capacity(measurements.len());
        let mut array_placements = arrays.iter().peekable();
        for (index, measure) in measurements.enumerate() {
            let length = measure.payload_length();
            let placed = if measure.empty_contiguous() {
                None
            } else if length < ByteLength::new(page.get()) {
                let address = small_cursor;
                small_cursor = small_cursor.checked_add(length.get())?;
                Some(Allocation { address, length })
            } else {
                let start = align(cursor, page)?;
                let end = start.checked_add(length.get())?;
                cursor = align(end, page)?;
                large_sections.extend(section_between(end, cursor));
                Some(Allocation {
                    address: start,
                    length,
                })
            };
            let array = array_placements
                .next_if(|(placed_index, _)| *placed_index == index)
                .map(|(_, array)| array);
            data.push(bind(index, placed, array)?);
        }
        let mut managers = [None, None, None];
        for ((target, location), sections) in
            locations
                .into_iter()
                .enumerate()
                .zip([meta_sections, raw_sections, large_sections])
        {
            if let Some(location) = location {
                managers[target] = Some(location.serialize(widths, sections)?);
            }
        }
        Ok(Self {
            extension,
            data,
            arrays,
            small,
            large,
            slots,
            managers,
            metadata_end,
            raw_start,
            small_end,
            end: cursor,
        })
    }
}

/// Stored placements for an array's complete metadata blocks.
///
/// Block lengths are supplied separately through [`ArrayMeasure`]. Placement gaps are free space,
/// classified by the metadata arena. The output range includes those gaps between blocks.
pub(super) struct ArrayAllocation {
    /// Stored block addresses in [`ArrayMeasure::visit_blocks`] order.
    pub(super) addresses: Vec<RelativeAddress>,
    /// The exclusive end of the last complete block, before any trailing page padding.
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "read by `ArrayAllocation::reservation` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    end: RelativeAddress,
}

impl ArrayAllocation {
    /// Reserves each measured block through the shared metadata arena.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving address storage fails, or
    /// [`FormatError::Internal`] if the measurement has no blocks. Propagates array planning
    /// and placement errors from [`ArrayMeasure::visit_blocks`] and [`MetadataArena::reserve`].
    fn new(arena: &mut MetadataArena, measure: &ArrayMeasure) -> Result<Self, FormatError> {
        let mut addresses = Vec::new();
        let mut end = arena.cursor;
        measure.visit_blocks(|length| {
            addresses
                .try_reserve(1)
                .map_err(|source| FormatError::AllocationFailed {
                    values: addresses.len() + 1,
                    source,
                })?;
            let allocation = arena.reserve(ByteLength::new(length))?;
            addresses.push(allocation.address);
            end = allocation.address.checked_add(allocation.length.get())?;
            Ok(())
        })?;
        let allocation = Self { addresses, end };
        allocation.address()?;
        Ok(allocation)
    }

    /// Returns the stored address of the array header.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the array has no block placements.
    pub(super) fn address(&self) -> Result<RelativeAddress, FormatError> {
        self.addresses
            .first()
            .copied()
            .ok_or_else(|| FormatError::Internal("an array has no block allocations".into()))
    }

    /// Resolves the physical output range from the first block through the last block's end.
    ///
    /// Includes gaps between blocks for ordered emission. Allocation ownership is established
    /// for each complete block separately.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if placements are empty or the end precedes the first
    /// block. Propagates physical address errors from [`Reservation::new`].
    #[cfg_attr(
        not(any(feature = "std", test)),
        expect(
            dead_code,
            reason = "reached by `file_writer::source` for `repack_into`, `repack::fs`, and portable tests"
        )
    )]
    pub(super) fn reservation<T>(
        &self,
        base: BaseAddress,
        value: T,
    ) -> Result<Reservation<T>, FormatError> {
        let Self { addresses: _, end } = self;
        let address = self.address()?;
        let length = end
            .checked_distance_from(address)
            .ok_or_else(|| FormatError::Internal("an array ends before its first block".into()))?;
        Reservation::new(base, address, ByteLength::new(length), value)
    }
}

/// Complete extension and manager reservations with their classified placement gaps.
struct TailLayout {
    extension: Allocation,
    locations: [Option<ManagerLocation>; 3],
    arena: MetadataArena,
}

impl TailLayout {
    /// Places complete blocks and reserves sufficient manager capacity for their free gaps.
    ///
    /// With `persist`, activates a metadata manager immediately for supplied metadata sections
    /// or gaps before the extension. Resolves required generic-manager capacity before activation
    /// for gaps introduced by manager placement. Capacity grows within bounds on counts and
    /// distinct sizes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if an address, length, or count overflows.
    /// Returns [`FormatError::Internal`] if a manager exceeds its section bound or a generic
    /// section has no active manager. Propagates section measurement errors.
    fn new(
        widths: FormatWidths,
        page: FileSpacePageSize,
        persist: bool,
        start: RelativeAddress,
        extension_length: ByteLength,
        metadata: &[FreeSection],
        raw_sizes: &[ByteLength],
        large_sizes: &[ByteLength],
    ) -> Result<Self, FormatError> {
        let mut arena = MetadataArena::new(page, start);
        let extension = arena.reserve(extension_length)?;
        if !persist {
            arena.finish()?;
            return Ok(Self {
                extension,
                locations: [None, None, None],
                arena,
            });
        }
        let metadata_measure =
            SectionMeasure::new(metadata.iter().map(|section| ByteLength::new(section.size)))?;
        let large_measure = SectionMeasure::new(large_sizes.iter().copied())?;
        let mut metadata_active = !metadata.is_empty() || !arena.metadata.is_empty();
        let raw_length = (!raw_sizes.is_empty())
            .then(|| SectionMeasure::measure(widths, raw_sizes))
            .transpose()?;
        let mut metadata_capacity =
            metadata_measure.encoded_len(widths, core::iter::once(ByteLength::new(0)))?;
        let mut large_capacity = large_measure.encoded_len(widths, core::iter::empty())?;
        let metadata_limit = checked_length(
            metadata_measure.capacity(widths, TAIL_GAP_LIMIT)?,
            ByteLength::new(1),
        )?;
        let large_limit = large_measure.capacity(widths, TAIL_BLOCK_LIMIT)?;
        let header_length = ByteLength::new(
            hdf5_pure_format::__private::free_space_manager_header_len(widths),
        );
        let after_extension = arena;
        loop {
            let large_active = !large_sizes.is_empty()
                || !after_extension.large.is_empty()
                || [metadata_active.then_some(metadata_capacity), raw_length]
                    .into_iter()
                    .flatten()
                    .chain(metadata_active.then_some(header_length))
                    .any(|length| {
                        length >= ByteLength::new(page.get()) && length.get() % page.get() != 0
                    });
            let mut arena = after_extension.clone();
            let locations = arena.managers(
                widths,
                [
                    metadata_active.then_some(metadata_capacity),
                    raw_length,
                    large_active.then_some(large_capacity),
                ],
            )?;
            arena.finish()?;
            let large_length = large_measure.encoded_len(
                widths,
                arena
                    .large
                    .iter()
                    .map(|section| ByteLength::new(section.size)),
            )?;
            if large_length > large_limit {
                return Err(FormatError::Internal(
                    "PAGE large manager length exceeds its section bound".into(),
                ));
            }
            if !large_active && !arena.large.is_empty() {
                return Err(FormatError::Internal(
                    "PAGE placement introduces an unplanned large section".into(),
                ));
            }
            if large_active && large_length > large_capacity {
                large_capacity = large_length;
                continue;
            }
            if !metadata_active && !arena.metadata.is_empty() {
                metadata_active = true;
                continue;
            }
            if metadata_active && metadata.is_empty() && arena.metadata.is_empty() {
                metadata_capacity = checked_length(metadata_capacity, ByteLength::new(1))?;
                if metadata_capacity > metadata_limit {
                    return Err(FormatError::Internal(
                        "PAGE metadata capacity exceeds its section bound".into(),
                    ));
                }
                continue;
            }
            let metadata_length = metadata_measure.encoded_len(
                widths,
                arena
                    .metadata
                    .iter()
                    .map(|section| ByteLength::new(section.size)),
            )?;
            if metadata_length > metadata_limit {
                return Err(FormatError::Internal(
                    "PAGE metadata manager length exceeds its section bound".into(),
                ));
            }
            if metadata_active && metadata_length > metadata_capacity {
                metadata_capacity = metadata_length;
                continue;
            }
            return Ok(Self {
                extension,
                locations,
                arena,
            });
        }
    }
}

/// A stored-address cursor with free gaps classified by complete allocation length.
///
/// The occupied end excludes page padding after the last reserved block.
#[derive(Clone)]
struct MetadataArena {
    page: FileSpacePageSize,
    cursor: RelativeAddress,
    occupied_end: RelativeAddress,
    metadata: Vec<FreeSection>,
    large: Vec<FreeSection>,
}

impl MetadataArena {
    /// Starts placement at `start` with no allocations or gaps.
    fn new(page: FileSpacePageSize, start: RelativeAddress) -> Self {
        Self {
            page,
            cursor: start,
            occupied_end: start,
            metadata: Vec::new(),
            large: Vec::new(),
        }
    }

    /// Places a small block within one page or a large block on a page boundary.
    ///
    /// Records skipped small-page space as metadata and the final page suffix of a large
    /// allocation as generic large space. The returned length excludes both kinds of gap.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the allocation or its page padding overflows.
    /// Returns [`FormatError::Internal`] if a padding endpoint precedes its cursor.
    fn reserve(&mut self, length: ByteLength) -> Result<Allocation, FormatError> {
        let remaining = self.page.get() - self.cursor.get() % self.page.get();
        if length >= ByteLength::new(self.page.get()) || length > ByteLength::new(remaining) {
            self.gap_to(align(self.cursor, self.page)?)?;
        }
        let address = self.cursor;
        let end = address.checked_add(length.get())?;
        self.occupied_end = end;
        self.cursor = end;
        if length >= ByteLength::new(self.page.get()) {
            self.cursor = align(end, self.page)?;
            self.large.extend(section_between(end, self.cursor));
        }
        Ok(Allocation { address, length })
    }

    /// Reserves each active manager's header and allocated section list separately.
    ///
    /// Uses metadata, small raw, and generic large order. Each optional length is the complete
    /// section-list allocation length.
    ///
    /// # Errors
    ///
    /// Propagates placement errors from [`Self::reserve`].
    fn managers(
        &mut self,
        widths: FormatWidths,
        lengths: [Option<ByteLength>; 3],
    ) -> Result<[Option<ManagerLocation>; 3], FormatError> {
        let mut locations = [None, None, None];
        for ((target, length), kind) in lengths.into_iter().enumerate().zip([
            ManagerKind::PagedSmallMetadata,
            ManagerKind::PagedSmallRaw,
            ManagerKind::PagedLargeGeneric,
        ]) {
            if let Some(length) = length {
                let header = self.reserve(ByteLength::new(
                    hdf5_pure_format::__private::free_space_manager_header_len(widths),
                ))?;
                let list = self.reserve(length)?;
                locations[target] = Some(ManagerLocation {
                    header: header.address,
                    section_list: list.address,
                    length,
                    kind,
                });
            }
        }
        Ok(locations)
    }

    /// Records the remaining small metadata tail and advances to a page boundary.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if page alignment overflows.
    /// Propagates padding errors from [`Self::gap_to`].
    fn finish(&mut self) -> Result<(), FormatError> {
        self.gap_to(align(self.cursor, self.page)?)
    }

    /// Records a nonempty metadata gap from the cursor to `end` and advances the cursor.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `end` precedes the cursor.
    fn gap_to(&mut self, end: RelativeAddress) -> Result<(), FormatError> {
        let length = end.checked_distance_from(self.cursor).ok_or_else(|| {
            FormatError::Internal("PAGE metadata padding ends before its cursor".into())
        })?;
        if length == 0 {
            return Ok(());
        }
        let section = FreeSection {
            addr: self.cursor,
            size: length,
        };
        self.metadata.push(section);
        self.cursor = end;
        Ok(())
    }
}

/// A retained section count and the distinct sizes needed to measure a section list.
struct SectionMeasure {
    count: u64,
    sizes: BTreeSet<ByteLength>,
}

impl SectionMeasure {
    /// Measures the encoded section list from its section sizes.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`SectionInfoCounts::new`] and [`SectionInfoCounts::encoded_len`].
    fn measure(widths: FormatWidths, sizes: &[ByteLength]) -> Result<ByteLength, FormatError> {
        SectionInfoCounts::new(
            sizes.len().to_u64(),
            sizes.iter().collect::<BTreeSet<_>>().len().to_u64(),
        )?
        .encoded_len(widths)
        .map(ByteLength::new)
    }

    /// Counts the supplied sections and retains their distinct sizes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the section count overflows.
    fn new(sizes: impl Iterator<Item = ByteLength>) -> Result<Self, FormatError> {
        let mut result = Self {
            count: 0,
            sizes: BTreeSet::new(),
        };
        for size in sizes {
            result.count = checked_count(result.count, 1)?;
            result.sizes.insert(size);
        }
        Ok(result)
    }

    /// Measures the section list with the supplied additional sizes.
    ///
    /// Includes every additional section in the record count, grouping equal sizes together.
    /// Keeps the original measurement unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a count or encoded length overflows.
    /// Propagates inconsistent-count errors from [`SectionInfoCounts::new`].
    fn encoded_len(
        &self,
        widths: FormatWidths,
        additional: impl Iterator<Item = ByteLength>,
    ) -> Result<ByteLength, FormatError> {
        let Self { count, sizes } = self;
        let mut count = *count;
        let mut extra = BTreeSet::new();
        for size in additional {
            count = checked_count(count, 1)?;
            if !sizes.contains(&size) {
                extra.insert(size);
            }
        }
        SectionInfoCounts::new(
            count,
            checked_count(sizes.len().to_u64(), extra.len().to_u64())?,
        )?
        .encoded_len(widths)
        .map(ByteLength::new)
    }

    /// Bounds encoded capacity when every additional section has a distinct size.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a count or encoded length overflows.
    /// Propagates inconsistent-count errors from [`SectionInfoCounts::new`].
    fn capacity(&self, widths: FormatWidths, additional: u64) -> Result<ByteLength, FormatError> {
        let Self { count, sizes } = self;
        SectionInfoCounts::new(
            checked_count(*count, additional)?,
            checked_count(sizes.len().to_u64(), additional)?,
        )?
        .encoded_len(widths)
        .map(ByteLength::new)
    }
}

/// The extension and the header and section list of each of the three managers.
const TAIL_BLOCK_LIMIT: u64 = 7;
/// The maximum number of small metadata gaps, including the final page tail.
const TAIL_GAP_LIMIT: u64 = TAIL_BLOCK_LIMIT + 1;

/// Stored reservations for a manager's header and section list.
struct ManagerLocation {
    header: RelativeAddress,
    section_list: RelativeAddress,
    length: ByteLength,
    kind: ManagerKind,
}

impl ManagerLocation {
    /// Serializes the manager at its reserved addresses, padding its section list to the reservation.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`write::FreeSpaceManager::new`] and [`EncodedManager::new`].
    fn serialize(
        self,
        widths: FormatWidths,
        sections: Vec<FreeSection>,
    ) -> Result<EncodedManager, FormatError> {
        let Self {
            header,
            section_list,
            length,
            kind,
        } = self;
        let (_, class) = free_space_manager::manager_wire(kind);
        let prepared = write::FreeSpaceManager::new(widths, sections, class)?;
        EncodedManager::new(&prepared, header, section_list, Some(length.get()))
    }
}

fn checked_length(length: ByteLength, additional: ByteLength) -> Result<ByteLength, FormatError> {
    length
        .checked_add(additional)
        .ok_or(FormatError::OffsetOverflow {
            offset: length.get(),
            length: additional.get(),
        })
}

fn checked_count(count: u64, additional: u64) -> Result<u64, FormatError> {
    count
        .checked_add(additional)
        .ok_or(FormatError::OffsetOverflow {
            offset: count,
            length: additional,
        })
}

fn section_between(start: RelativeAddress, end: RelativeAddress) -> Option<FreeSection> {
    Some(FreeSection {
        addr: start,
        size: end.checked_distance_from(start).filter(|&size| size > 0)?,
    })
}

fn align(offset: RelativeAddress, page: FileSpacePageSize) -> Result<RelativeAddress, FormatError> {
    offset.checked_add((page.get() - offset.get() % page.get()) % page.get())
}

#[cfg(test)]
mod tests {
    use alloc::borrow::Cow;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::DecodedRelativeAddress;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private as format;
    use hdf5_pure_format::__private::FreeSection;
    use hdf5_pure_format::__private::FreeSpaceManagerHeader;
    use rstest::rstest;

    use super::Allocation;
    use super::ArrayMeasure;
    use super::CollectionSections;
    use super::DataKind;
    use super::DataMeasure;
    use super::ObjectMeasure;
    use super::PagedCollections;
    use super::PagedLayout;
    use crate::chunked_write::ChunkArrayGeometry;
    use crate::chunked_write::ChunkArrayKind;
    use crate::error::FormatError;
    use crate::file_allocation::FileAllocation;
    use crate::file_space_info::FileSpacePageSize;
    use crate::file_writer::WIDTHS;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use crate::free_space_manager::EncodedManager;

    #[rstest]
    #[case::fixed(ChunkArrayKind::FixedArray, &[0, 1024], 1025, &[28, 8227])]
    #[case::extensible(ChunkArrayKind::ExtensibleArray, &[4], 5, &[72, 298, 150])]
    fn chunked_measurements_retain_complete_array_blocks(
        #[case] kind: ChunkArrayKind,
        #[case] occupied: &[u64],
        #[case] slots: u64,
        #[case] expected: &[u64],
    ) {
        let measurement = DataMeasure::chunked(
            ByteLength::new(16),
            Some(ChunkArrayGeometry {
                widths: WIDTHS,
                kind,
                occupied: Cow::Borrowed(occupied),
                slots,
                chunk_bytes: 8,
                filtered: false,
            }),
        )
        .unwrap();
        let lengths = match measurement.array.as_ref().unwrap() {
            ArrayMeasure::Fixed(plan) => plan.block_lengths().collect::<Vec<_>>(),
            ArrayMeasure::Extensible(plan) => plan.block_lengths().collect::<Vec<_>>(),
            ArrayMeasure::Empty(_) => panic!("expected occupied array blocks"),
        };
        assert_eq!(lengths, expected);
        assert_eq!(measurement.raw_length, ByteLength::new(16));
        assert_eq!(
            measurement.length().unwrap(),
            ByteLength::new(16 + expected.iter().sum::<u64>())
        );
        assert!(measurement.is_chunked());
        assert!(measurement.empty_index().is_none());
        let mut allocation = FileAllocation::new(RelativeAddress::new(48), false, None);
        assert_eq!(
            measurement.reserve(&mut allocation).unwrap(),
            Some(span(48, 16 + expected.iter().sum::<u64>()))
        );
    }

    #[rstest]
    #[case::fixed(u64::MAX, ChunkArrayKind::FixedArray, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 54 })]
    #[case::extensible(u64::MAX, ChunkArrayKind::ExtensibleArray, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 370 })]
    #[case::fixed_slots(
        0,
        ChunkArrayKind::FixedArray,
        u64::MAX,
        if usize::BITS < u64::BITS {
            FormatError::ValueTooLargeForPlatform {
                value: u64::MAX,
                target: "usize",
            }
        } else {
            FormatError::InvalidFixedArrayGeometry
        }
    )]
    fn chunked_measurements_reject_unrepresentable_regions(
        #[case] raw_length: u64,
        #[case] kind: ChunkArrayKind,
        #[case] slots: u64,
        #[case] expected: FormatError,
    ) {
        let error = DataMeasure::chunked(
            ByteLength::new(raw_length),
            Some(ChunkArrayGeometry {
                widths: WIDTHS,
                kind,
                occupied: Cow::Borrowed(&[]),
                slots,
                chunk_bytes: 8,
                filtered: false,
            }),
        )
        .err()
        .unwrap();
        assert_eq!(error, expected);
    }

    #[rstest]
    #[case::header(u64::MAX - 1, 2, u64::MAX - 1, 2)]
    #[case::child(u64::MAX - 32, 2, u64::MAX - 4, 5)]
    #[case::large_child(u64::MAX - 40, 65, u64::MAX - 12, 13)]
    fn array_placement_rejects_overflow_before_binding_payloads(
        #[case] start: u64,
        #[case] slots: u64,
        #[case] offset: u64,
        #[case] length: u64,
    ) {
        let measured = DataMeasure::chunked(
            ByteLength::new(0),
            Some(ChunkArrayGeometry {
                widths: WIDTHS,
                kind: ChunkArrayKind::FixedArray,
                occupied: Cow::Borrowed(&[]),
                slots,
                chunk_bytes: 8,
                filtered: false,
            }),
        )
        .unwrap();
        let mut calls = 0;
        let error = PagedLayout::new(
            WIDTHS,
            FileSpacePageSize::try_from(512).unwrap(),
            true,
            RelativeAddress::new(start),
            ByteLength::new(20),
            core::iter::once(&measured),
            CollectionSections::default(),
            |_, _, _| {
                calls += 1;
                Ok(())
            },
        )
        .err()
        .unwrap();
        assert_eq!(error, FormatError::OffsetOverflow { offset, length });
        assert_eq!(calls, 0);
    }

    #[rstest]
    #[case::direct(false)]
    #[case::aggregated(true)]
    fn object_metadata_reservations_keep_header_attribute_and_link_order(#[case] aggregated: bool) {
        let mut allocation = FileAllocation::new(RelativeAddress::new(48), aggregated, None);
        let placed = ObjectMeasure {
            header: ByteLength::new(80),
            header_tail: None,
            attributes: Some(ByteLength::new(24)),
            links: Some(ByteLength::new(64)),
        }
        .reserve(&mut allocation)
        .unwrap();
        let super::ObjectAllocation {
            header,
            header_nil_padding,
            attributes,
            links,
        } = placed;
        assert_eq!(header, span(48, 80));
        assert_eq!(header_nil_padding, 0);
        assert_eq!(attributes, Some(span(128, 24)));
        assert_eq!(links, Some(span(152, 64)));
    }

    #[rstest]
    #[case::empty_contiguous(DataKind::Contiguous, 0, None, 48)]
    #[case::empty_chunked(DataKind::Chunked, 0, Some((48, 0)), 48)]
    #[case::contiguous(DataKind::Contiguous, 7, Some((48, 7)), 55)]
    #[case::chunked(DataKind::Chunked, 7, Some((48, 7)), 55)]
    fn data_reservations_distinguish_empty_contiguous_storage(
        #[case] kind: DataKind,
        #[case] length: u64,
        #[case] expected: Option<(u64, u64)>,
        #[case] end: u64,
    ) {
        let mut allocation = FileAllocation::new(RelativeAddress::new(48), false, None);
        let placed = DataMeasure::new(ByteLength::new(length), kind)
            .reserve(&mut allocation)
            .unwrap();
        assert_eq!(
            placed,
            expected.map(|(address, length)| span(address, length))
        );
        assert_eq!(allocation.end(), RelativeAddress::new(end));
    }

    #[rstest]
    #[case::minimum_page(512, 0)]
    #[case::non_power_of_two(3000, 0)]
    #[case::above_four_gibibytes(512, 5_120_000_000)]
    fn paged_layout_records_small_large_and_empty_data(#[case] page: u64, #[case] offset: u64) {
        let measurements = [
            DataMeasure::new(ByteLength::new(0), DataKind::Contiguous),
            DataMeasure::new(ByteLength::new(7), DataKind::Contiguous),
            DataMeasure::new(ByteLength::new(0), DataKind::Chunked),
            DataMeasure::new(ByteLength::new(page + 188), DataKind::Contiguous),
        ];
        let plan = PagedLayout::new(
            WIDTHS,
            FileSpacePageSize::try_from(page).unwrap(),
            false,
            RelativeAddress::new(offset + 200),
            ByteLength::new(20),
            measurements.iter(),
            CollectionSections::default(),
            |_, allocation, _| Ok(allocation),
        )
        .unwrap();
        let PagedLayout {
            extension,
            data,
            arrays: _,
            small,
            large,
            slots,
            managers,
            metadata_end,
            raw_start,
            small_end,
            end,
        } = plan;
        assert_eq!(extension, span(offset + 200, 20));
        assert_eq!(metadata_end, RelativeAddress::new(offset + 220));
        assert_eq!(raw_start, RelativeAddress::new(offset + page));
        assert_eq!(small_end, RelativeAddress::new(offset + page + 7));
        assert_eq!(end, RelativeAddress::new(offset + 4 * page));
        assert_eq!(small, [1, 2]);
        assert_eq!(large, [3]);
        assert_eq!(
            data,
            [
                None,
                Some(span(offset + page, 7)),
                Some(span(offset + page + 7, 0)),
                Some(span(offset + 2 * page, page + 188))
            ]
        );
        assert_eq!(
            slots,
            [DecodedRelativeAddress::Undefined; super::NUM_FILE_FSM_MANAGERS]
        );
        assert_eq!(managers.map(|manager| manager.is_some()), [false; 3]);
    }

    #[rstest]
    #[case::metadata(PageTail::Metadata, 0, 0)]
    #[case::small_raw(PageTail::Raw, 1, 2)]
    #[case::large(PageTail::Large, 2, 6)]
    fn paged_managers_describe_the_planned_page_tails(
        #[case] kind: PageTail,
        #[case] manager_index: usize,
        #[case] slot: usize,
    ) {
        let page = FileSpacePageSize::try_from(512).unwrap();
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            RelativeAddress::new(200),
            ByteLength::new(20),
            [
                DataMeasure::new(ByteLength::new(7), DataKind::Contiguous),
                DataMeasure::new(ByteLength::new(700), DataKind::Chunked),
            ]
            .iter(),
            CollectionSections::default(),
            |_, allocation, _| Ok(allocation),
        )
        .unwrap();
        let PagedLayout {
            data,
            arrays: _,
            slots,
            managers,
            metadata_end,
            raw_start,
            small_end,
            end,
            extension: _,
            small: _,
            large: _,
        } = plan;
        let manager = managers[manager_index].as_ref().unwrap();
        assert_eq!(
            slots[slot],
            DecodedRelativeAddress::Defined(manager.header_address)
        );
        let header = FreeSpaceManagerHeader::parse(WIDTHS, manager.header()).unwrap();
        let sections = format::parse_section_info(
            WIDTHS,
            manager.section_list(),
            manager.header_address,
            &header,
        )
        .unwrap();
        let expected = match kind {
            PageTail::Metadata => FreeSection {
                addr: metadata_end,
                size: raw_start.checked_distance_from(metadata_end).unwrap(),
            },
            PageTail::Raw => FreeSection {
                addr: small_end,
                size: 505,
            },
            PageTail::Large => FreeSection {
                addr: data[1].unwrap().address.checked_add(700).unwrap(),
                size: 324,
            },
        };
        if matches!(kind, PageTail::Metadata) {
            assert_eq!(
                sections,
                [
                    FreeSection {
                        addr: RelativeAddress::new(472),
                        size: 40
                    },
                    expected
                ]
            );
        } else {
            assert_eq!(sections, [expected]);
        }
        assert_eq!(end.get() % page.get(), 0);
    }

    #[test]
    fn paged_collections_keep_metadata_and_raw_page_tails_separate() {
        let mut collections = PagedCollections::new(
            RelativeAddress::new(48),
            FileSpacePageSize::try_from(512).unwrap(),
        );
        assert_eq!(collections.end, RelativeAddress::new(48));
        assert_eq!(
            collections.reserve(ByteLength::new(3)).unwrap(),
            span(512, 3)
        );
        assert_eq!(
            collections.reserve(ByteLength::new(700)).unwrap(),
            span(1024, 700)
        );
        assert_eq!(
            collections.reserve(ByteLength::new(512)).unwrap(),
            span(2048, 512)
        );
        let PagedCollections {
            end,
            sections:
                CollectionSections {
                    metadata,
                    raw,
                    large,
                },
            page: _,
        } = collections;
        assert_eq!(end, RelativeAddress::new(2560));
        assert_eq!(
            metadata,
            [FreeSection {
                addr: RelativeAddress::new(48),
                size: 464
            }]
        );
        assert_eq!(
            raw,
            [FreeSection {
                addr: RelativeAddress::new(515),
                size: 509
            }]
        );
        assert_eq!(
            large,
            [FreeSection {
                addr: RelativeAddress::new(1724),
                size: 324
            }]
        );
    }

    #[rstest]
    #[case::crossing(20, false)]
    #[case::one_page(512, false)]
    #[case::large(600, true)]
    fn tail_extension_blocks_partition_page_storage(
        #[case] extension: u64,
        #[case] large_manager: bool,
    ) {
        let start = RelativeAddress::new(500);
        let page = FileSpacePageSize::try_from(512).unwrap();
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            start,
            ByteLength::new(extension),
            core::iter::empty(),
            CollectionSections::default(),
            |_, placed, _| Ok(placed),
        )
        .unwrap();
        assert_paged_tail_partition(&plan, start, page, &[], &[], &[]);
        assert_eq!(plan.managers[2].is_some(), large_manager);
    }

    #[rstest]
    #[case::large(64)]
    #[case::count_width_before(246)]
    #[case::count_width_after(247)]
    fn tail_metadata_section_lists_partition_page_storage(#[case] metadata_count: usize) {
        let start = RelativeAddress::new(1_048_576);
        let page = FileSpacePageSize::try_from(512).unwrap();
        let metadata: Vec<_> = (0..metadata_count)
            .map(|index| FreeSection {
                addr: RelativeAddress::new(u64::try_from(index).unwrap() * 512 + 48),
                size: u64::try_from(index % 127 + 1).unwrap(),
            })
            .collect();
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            start,
            ByteLength::new(20),
            core::iter::empty(),
            CollectionSections {
                metadata: metadata.clone(),
                raw: Vec::new(),
                large: Vec::new(),
            },
            |_, placed, _| Ok(placed),
        )
        .unwrap();
        assert_paged_tail_partition(&plan, start, page, &[], &metadata, &[]);
        assert!(plan.managers[2].is_some());
    }

    #[rstest]
    #[case::one_page(54, 512, false)]
    #[case::large(100, 926, true)]
    fn tail_raw_section_lists_partition_page_storage(
        #[case] raw_count: usize,
        #[case] raw_list_len: usize,
        #[case] large_manager: bool,
    ) {
        let start = RelativeAddress::new(1_048_576);
        let page = FileSpacePageSize::try_from(512).unwrap();
        let raw: Vec<_> = (0..raw_count)
            .map(|index| FreeSection {
                addr: RelativeAddress::new(u64::try_from(index).unwrap() * 512 + 256),
                size: 1,
            })
            .collect();
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            start,
            ByteLength::new(20),
            core::iter::empty(),
            CollectionSections {
                metadata: Vec::new(),
                raw: raw.clone(),
                large: Vec::new(),
            },
            |_, placed, _| Ok(placed),
        )
        .unwrap();
        assert_paged_tail_partition(&plan, start, page, &[], &[], &raw);
        assert_eq!(
            plan.managers[1].as_ref().unwrap().section_list().len(),
            raw_list_len
        );
        assert_eq!(plan.managers[2].is_some(), large_manager);
    }

    #[rstest]
    #[case::fixed_small(462, ChunkArrayKind::FixedArray, 4, &[0, 1])]
    #[case::fixed_large(510, ChunkArrayKind::FixedArray, 65, &[0, 1])]
    #[case::fixed_paged(510, ChunkArrayKind::FixedArray, 1_025, &[0, 1])]
    #[case::extensible(462, ChunkArrayKind::ExtensibleArray, 2, &[0, 1])]
    #[case::sparse_extensible(510, ChunkArrayKind::ExtensibleArray, 2_000_000, &[0, 1_000_000])]
    #[case::empty(510, ChunkArrayKind::ExtensibleArray, 0, &[])]
    fn tail_chunk_arrays_partition_page_storage(
        #[case] start: u64,
        #[case] kind: ChunkArrayKind,
        #[case] slots: u64,
        #[case] occupied: &[u64],
    ) {
        let start = RelativeAddress::new(start);
        let page = FileSpacePageSize::try_from(512).unwrap();
        let measurements = [DataMeasure::chunked(
            ByteLength::new(0),
            Some(ChunkArrayGeometry {
                widths: WIDTHS,
                kind,
                occupied: Cow::Borrowed(occupied),
                slots,
                chunk_bytes: 8,
                filtered: false,
            }),
        )
        .unwrap()];
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            start,
            ByteLength::new(20),
            measurements.iter(),
            CollectionSections::default(),
            |_, placed, _| Ok(placed),
        )
        .unwrap();
        assert_paged_tail_partition(&plan, start, page, &measurements, &[], &[]);
        assert_eq!(plan.arrays.len(), 1);
        let allocation = &plan.arrays[0].1;
        if matches!(kind, ChunkArrayKind::FixedArray) {
            assert_eq!(allocation.addresses.len(), 2);
        }
        assert!(allocation.addresses.len() < 32);
    }

    #[rstest]
    #[case::empty(512, 492, 20, &[], false, (512, 512), None)]
    #[case::alignment_feedback(512, 375, 20, &[], true, (1_024, 1_024), None)]
    #[case::raw_manager(512, 375, 20, &[511], false, (512, 1_024), None)]
    #[case::large_manager(512, 375, 20, &[513], false, (512, 1_536), Some(35))]
    #[case::raw_and_large_managers(512, 258, 20, &[511, 513], false, (512, 2_048), Some(35))]
    #[case::generic_capacity_feedback(
        540,
        5_400,
        1_079,
        &[1_079; 47],
        false,
        (7_020, 57_780),
        Some(458)
    )]
    fn metadata_manager_terminates_when_its_blocks_fill_the_page(
        #[case] page: u64,
        #[case] start: u64,
        #[case] length: u64,
        #[case] data_lengths: &[u64],
        #[case] active: bool,
        #[case] boundaries: (u64, u64),
        #[case] large_list_length: Option<usize>,
    ) {
        let page = FileSpacePageSize::try_from(page).unwrap();
        let (raw_start, end) = boundaries;
        let measurements: Vec<_> = data_lengths
            .iter()
            .map(|&length| DataMeasure::new(ByteLength::new(length), DataKind::Contiguous))
            .collect();
        let plan = PagedLayout::new(
            WIDTHS,
            page,
            true,
            RelativeAddress::new(start),
            ByteLength::new(length),
            measurements.iter(),
            CollectionSections::default(),
            |_, placed, _| Ok(placed),
        )
        .unwrap();
        assert_eq!(plan.managers[0].is_some(), active);
        assert_eq!(
            plan.managers[1].is_some(),
            data_lengths.iter().any(|&length| length < page.get())
        );
        assert_eq!(
            plan.managers[2].is_some(),
            data_lengths.iter().any(|&length| length >= page.get())
        );
        assert_eq!(
            plan.managers[2]
                .as_ref()
                .map(|manager| manager.section_list().len()),
            large_list_length
        );
        assert_eq!(plan.raw_start.get(), raw_start);
        assert_eq!(plan.end.get(), end);
        if let Some(manager) = &plan.managers[0] {
            let header = FreeSpaceManagerHeader::parse(WIDTHS, manager.header()).unwrap();
            let mut sections = format::parse_section_info(
                WIDTHS,
                manager.section_list(),
                manager.header_address,
                &header,
            )
            .unwrap();
            sections.sort_by_key(|section| section.addr);
            assert_eq!(
                sections,
                [
                    FreeSection {
                        addr: RelativeAddress::new(477),
                        size: 35
                    },
                    FreeSection {
                        addr: RelativeAddress::new(565),
                        size: 459
                    }
                ]
            );
            assert_eq!(header.section_list_allocated(), 53);
        }
    }

    #[rstest]
    #[case::extension(u64::MAX, 1, u64::MAX, 1)]
    #[case::header_alignment(u64::MAX - 10, 0, u64::MAX - 10, 11)]
    #[case::list_alignment(u64::MAX - 82, 0, u64::MAX, 1)]
    fn tail_placement_rejects_address_overflow(
        #[case] start: u64,
        #[case] extension: u64,
        #[case] offset: u64,
        #[case] length: u64,
    ) {
        let error = PagedLayout::new(
            WIDTHS,
            FileSpacePageSize::try_from(512).unwrap(),
            true,
            RelativeAddress::new(start),
            ByteLength::new(extension),
            core::iter::once(&DataMeasure::new(ByteLength::new(7), DataKind::Contiguous)),
            CollectionSections::default(),
            |_, placed, _| Ok(placed),
        )
        .err()
        .unwrap();
        assert_eq!(error, FormatError::OffsetOverflow { offset, length });
    }

    #[rstest]
    #[case::extension(u64::MAX, 1, None, u64::MAX, 1)]
    #[case::metadata_padding(u64::MAX - 1, 0, None, u64::MAX - 1, 2)]
    #[case::large_extent_padding(200, 20, Some(u64::MAX), u64::MAX, 1)]
    fn paged_layout_rejects_overflow_before_emission(
        #[case] metadata_end: u64,
        #[case] extension: u64,
        #[case] data_length: Option<u64>,
        #[case] offset: u64,
        #[case] length: u64,
    ) {
        let measurements: Vec<_> = data_length
            .into_iter()
            .map(|length| DataMeasure::new(ByteLength::new(length), DataKind::Chunked))
            .collect();
        let error = PagedLayout::new(
            WIDTHS,
            FileSpacePageSize::try_from(512).unwrap(),
            false,
            RelativeAddress::new(metadata_end),
            ByteLength::new(extension),
            measurements.iter(),
            CollectionSections::default(),
            |_, allocation, _| Ok(allocation),
        )
        .map(|_| ())
        .unwrap_err();
        assert_eq!(error, FormatError::OffsetOverflow { offset, length });
    }

    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[rstest]
    #[case::sparse(2_000_000, "page_sparse_array", "page_sparse_array_control")]
    #[case::larger_span(
        20_000_000,
        "page_larger_sparse_array",
        "page_larger_sparse_array_control"
    )]
    fn paged_array_planning_retains_complete_block_addresses(
        #[case] slots: u64,
        #[case] region: &'static str,
        #[case] control_region: &'static str,
    ) {
        use test_util::allocation;

        let measurement = DataMeasure::chunked(
            ByteLength::new(16),
            Some(ChunkArrayGeometry {
                widths: WIDTHS,
                kind: ChunkArrayKind::ExtensibleArray,
                occupied: Cow::Borrowed(&[0, 1_000_000]),
                slots,
                chunk_bytes: 8,
                filtered: false,
            }),
        )
        .unwrap();
        let mut blocks = 0;
        let mut large_blocks = 0;
        measurement
            .array
            .as_ref()
            .unwrap()
            .visit_blocks(|length| {
                blocks += 1;
                large_blocks += usize::from(length > 512);
                Ok(())
            })
            .unwrap();
        assert!(large_blocks > 0);
        assert!(blocks < 32);
        allocation::assert_profiler_active(control_region, 1024);
        let (plan, measured) = allocation::measure(region, || {
            PagedLayout::new(
                WIDTHS,
                FileSpacePageSize::try_from(512).unwrap(),
                true,
                RelativeAddress::new(500),
                ByteLength::new(20),
                core::iter::once(&measurement),
                CollectionSections::default(),
                |_, allocation, _| Ok(allocation),
            )
            .unwrap()
        });
        let PagedLayout {
            extension: _,
            data,
            arrays,
            small,
            large,
            slots: _,
            managers,
            metadata_end: _,
            raw_start,
            small_end: _,
            end,
        } = plan;
        let retained = data.capacity() * size_of_val(data.first().unwrap())
            + arrays.capacity() * size_of_val(arrays.first().unwrap())
            + arrays
                .iter()
                .map(|(_, array)| array.addresses.capacity() * size_of::<RelativeAddress>())
                .sum::<usize>()
            + (small.capacity() + large.capacity()) * size_of::<usize>()
            + managers
                .iter()
                .flatten()
                .map(EncodedManager::section_list_capacity)
                .sum::<usize>();
        assert_eq!(arrays.len(), 1);
        assert_eq!(arrays[0].1.addresses.len(), blocks);
        assert_eq!(
            data,
            [Some(Allocation {
                address: raw_start,
                length: ByteLength::new(16)
            })]
        );
        assert_eq!(end.checked_distance_from(raw_start), Some(512));
        assert_eq!(measured.live_bytes, retained as u64, "{measured}");
        assert!(
            measured.live_bytes >= (blocks * size_of::<RelativeAddress>()) as u64,
            "{measured}"
        );
        assert!(
            measured.peak_bytes <= measured.live_bytes + 65_536,
            "{measured}"
        );
    }

    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[rstest]
    #[case::small(128, 512, false, "page_bound_records", "page_bound_records_control")]
    #[case::large(
        512,
        512,
        false,
        "page_many_bound_records",
        "page_many_bound_records_control"
    )]
    #[case::persistent(
        512,
        512,
        true,
        "persistent_page_records",
        "persistent_page_records_control"
    )]
    #[case::persistent_large_page(
        512,
        1_073_741_824,
        true,
        "persistent_large_page_records",
        "persistent_large_page_records_control"
    )]
    fn paged_planning_retains_one_record_table(
        #[case] count: usize,
        #[case] page: u64,
        #[case] persistent: bool,
        #[case] region: &'static str,
        #[case] control_region: &'static str,
    ) {
        use test_util::allocation;

        allocation::assert_profiler_active(control_region, 1024);
        let measurements: Vec<_> = (0..count)
            .map(|_| DataMeasure::new(ByteLength::new(16), DataKind::Contiguous))
            .collect();
        let mut calls = 0;
        let (plan, measured) = allocation::measure(region, || {
            PagedLayout::new(
                WIDTHS,
                FileSpacePageSize::try_from(page).unwrap(),
                persistent,
                RelativeAddress::new(200),
                ByteLength::new(20),
                measurements.iter(),
                CollectionSections::default(),
                |index, allocation, _| {
                    calls += 1;
                    Ok((index, allocation, [0xa5_u8; 256]))
                },
            )
            .unwrap()
        });
        let PagedLayout {
            data,
            arrays: _,
            small,
            large,
            raw_start,
            extension: _,
            slots: _,
            managers,
            metadata_end: _,
            small_end: _,
            end: _,
        } = plan;
        let retained = data.capacity() * size_of_val(data.first().unwrap())
            + (small.capacity() + large.capacity()) * size_of::<usize>()
            + managers
                .iter()
                .flatten()
                .map(EncodedManager::section_list_capacity)
                .sum::<usize>();
        assert_eq!(calls, count);
        assert_eq!(data.len(), count);
        assert_eq!(small, (0..count).collect::<Vec<_>>());
        assert!(large.is_empty());
        for (index, (actual, allocation, bytes)) in data.iter().enumerate() {
            assert_eq!(*actual, index);
            assert_eq!(
                *allocation,
                Some(Allocation {
                    address: raw_start.checked_add(index as u64 * 16).unwrap(),
                    length: ByteLength::new(16)
                })
            );
            assert_eq!(*bytes, [0xa5; 256]);
        }
        assert_eq!(measured.live_bytes, retained as u64, "{measured}");
        assert!(measured.peak_bytes >= retained as u64, "{measured}");
        assert!(measured.peak_bytes <= retained as u64 + 1024, "{measured}");
    }

    enum PageTail {
        Large,
        Metadata,
        Raw,
    }

    fn assert_paged_tail_partition(
        plan: &PagedLayout<Option<Allocation>>,
        start: RelativeAddress,
        page: FileSpacePageSize,
        measurements: &[DataMeasure],
        metadata: &[FreeSection],
        raw: &[FreeSection],
    ) {
        let mut occupied = vec![plan.extension];
        for (index, allocation) in &plan.arrays {
            let mut addresses = allocation.addresses.iter();
            measurements[*index]
                .array
                .as_ref()
                .unwrap()
                .visit_blocks(|length| {
                    occupied.push(Allocation {
                        address: *addresses.next().unwrap(),
                        length: ByteLength::new(length),
                    });
                    Ok(())
                })
                .unwrap();
            assert!(addresses.next().is_none());
            assert!(allocation.address().unwrap() < plan.raw_start);
        }

        let mut actual = [Vec::new(), Vec::new(), Vec::new()];
        for (target, manager) in plan.managers.iter().enumerate() {
            let Some(manager) = manager else {
                continue;
            };
            let header = FreeSpaceManagerHeader::parse(WIDTHS, manager.header()).unwrap();
            assert_eq!(
                header.section_list_used(),
                u64::try_from(manager.section_list().len()).unwrap()
            );
            assert_eq!(header.section_list_allocated(), header.section_list_used());
            assert_eq!(header.section_list_addr(), manager.section_list_address);
            occupied.extend([
                span(
                    manager.header_address.get(),
                    u64::try_from(manager.header().len()).unwrap(),
                ),
                span(
                    manager.section_list_address.get(),
                    header.section_list_allocated(),
                ),
            ]);
            actual[target] = format::parse_section_info(
                WIDTHS,
                manager.section_list(),
                manager.header_address,
                &header,
            )
            .unwrap();
        }
        occupied.sort_by_key(|block| block.address);
        let mut expected = [metadata.to_vec(), raw.to_vec(), Vec::new()];
        let mut cursor = start;
        let mut previous_large = false;
        let page_bytes = page.get();
        for block in occupied
            .iter()
            .chain(core::iter::once(&span(plan.raw_start.get(), 0)))
        {
            let boundary = if previous_large {
                super::align(cursor, page).unwrap().min(block.address)
            } else {
                cursor
            };
            if boundary > cursor {
                expected[2].push(FreeSection {
                    addr: cursor,
                    size: boundary.checked_distance_from(cursor).unwrap(),
                });
                cursor = boundary;
            }
            assert!(block.address >= cursor);
            if block.address > cursor {
                expected[0].push(FreeSection {
                    addr: cursor,
                    size: block.address.checked_distance_from(cursor).unwrap(),
                });
            }
            if block.length >= ByteLength::new(page_bytes) {
                assert_eq!(block.address.get() % page_bytes, 0);
            } else if !block.length.is_zero() {
                assert_eq!(
                    block.address.get() / page_bytes,
                    (block.address.get() + block.length.get() - 1) / page_bytes
                );
            }
            cursor = block.address.checked_add(block.length.get()).unwrap();
            previous_large = block.length >= ByteLength::new(page_bytes);
        }
        for (actual, expected) in actual.iter_mut().zip(&mut expected) {
            actual.sort_by_key(|section| section.addr);
            expected.sort_by_key(|section| section.addr);
            assert_eq!(actual, expected);
        }
        assert_eq!(plan.end, plan.raw_start);
    }

    fn span(address: u64, length: u64) -> Allocation {
        Allocation {
            address: RelativeAddress::new(address),
            length: ByteLength::new(length),
        }
    }
}

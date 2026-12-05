//! Projects, places, and encodes persistent free-space managers from semantic manager sets.

#[cfg(not(feature = "std"))]
use alloc::collections::BTreeSet;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::borrow::Borrow;
#[cfg(feature = "std")]
use std::collections::BTreeSet;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FreeSection;
use hdf5_pure_format::__private::FreeSpaceManagerHeaderEncoding;
use hdf5_pure_format::__private::SECTION_CLASS_LARGE;
use hdf5_pure_format::__private::SECTION_CLASS_SIMPLE;
use hdf5_pure_format::__private::SECTION_CLASS_SMALL;
use hdf5_pure_format::__private::SectionInfoCounts;
use hdf5_pure_format::__private::write;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::{AdmittedFreeSnapshot, ManagerKind, ManagerSections};

use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::file_space_info::FileSpaceStrategy;
use crate::file_space_info::NUM_FILE_FSM_MANAGERS;
use crate::width::FormatWidths;

/// Returns the semantic kind represented by File Space Info manager `slot` for `strategy`.
pub(crate) fn manager_kind(strategy: FileSpaceStrategy, slot: usize) -> Option<ManagerKind> {
    match strategy {
        FileSpaceStrategy::FsmAggr => Some(ManagerKind::Flat),
        FileSpaceStrategy::Page => match slot {
            0 => Some(ManagerKind::PagedSmallMetadata),
            2 => Some(ManagerKind::PagedSmallRaw),
            6 => Some(ManagerKind::PagedLargeGeneric),
            _ => None,
        },
        FileSpaceStrategy::Aggr | FileSpaceStrategy::None => None,
    }
}

/// A manager's checked section groups and complete allocations in stored coordinates.
pub(crate) struct ManagerBlock {
    pub(super) kind: ManagerKind,
    pub(super) header: Extent,
    pub(super) section_list: Extent,
    pub(super) manager: write::FreeSpaceManager,
}

impl ManagerBlock {
    /// Returns the semantic kind used to assign the File Space Info slot.
    pub(crate) fn kind(&self) -> ManagerKind {
        self.kind
    }

    /// Returns the complete header allocation in stored coordinates.
    pub(crate) fn header(&self) -> Extent {
        self.header
    }
}

/// A checked manager layout in stored coordinates.
///
/// Header allocations have their measured encoding lengths. Section-list allocations include
/// their encodings and any supplied surplus capacity. All allocations are disjoint from each other
/// and from the projected free sections. Allocation ownership and PAGE placement remain the
/// caller's responsibility.
pub(crate) struct ManagerPlan {
    widths: FormatWidths,
    /// Manager address per File Space Info slot, the undefined address at the file's offset width
    /// where inactive.
    pub(super) slots: [StoredAddress; NUM_FILE_FSM_MANAGERS],
    /// The active managers in ascending File Space Info slot order.
    pub(super) blocks: Vec<ManagerBlock>,
    /// The largest exclusive allocation end, or the supplied start for an empty contiguous plan.
    pub(super) end_of_managers: StoredAddress,
}

impl ManagerPlan {
    /// Checks complete manager allocations against their encodings and projected free sections.
    ///
    /// Uses `empty_end` as the end address when `blocks` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a header length differs from its measured length,
    /// a section list is too short, or allocations overlap each other or projected free sections.
    /// Returns [`FormatError::DefinedAddressIsUndefined`], [`FormatError::AddressTooLarge`], or
    /// [`FormatError::LengthTooLarge`] if an allocation cannot be encoded at `widths`.
    fn new(
        widths: FormatWidths,
        blocks: Vec<ManagerBlock>,
        empty_end: StoredAddress,
    ) -> Result<Self, FormatError> {
        let mut slots = [StoredAddress::undefined(widths.offsets); NUM_FILE_FSM_MANAGERS];
        let mut end_of_managers = empty_end;
        let max_length = u64::MAX >> (u64::BITS - u32::from(widths.lengths.get()) * u8::BITS);
        for (index, block) in blocks.iter().enumerate() {
            let ManagerBlock {
                kind,
                header,
                section_list,
                manager,
            } = block;
            if header.len() != ByteLength::new(manager.header_len().to_u64())
                || section_list.len() < ByteLength::new(manager.section_list_len().to_u64())
            {
                return Err(FormatError::Internal(
                    "manager allocations differ from their measured lengths".into(),
                ));
            }
            if section_list.len() > ByteLength::new(max_length) {
                return Err(FormatError::LengthTooLarge {
                    length: section_list.len().get(),
                    length_size: widths.lengths.get(),
                });
            }
            for extent in [*header, *section_list] {
                if extent.start().is_undefined(widths.offsets) {
                    return Err(FormatError::DefinedAddressIsUndefined {
                        address: extent.start().get(),
                        offset_size: widths.offsets.get(),
                    });
                }
                if extent.end().get() > StoredAddress::undefined(widths.offsets).get() {
                    return Err(FormatError::AddressTooLarge {
                        address: extent.end().get(),
                        offset_size: widths.offsets.get(),
                    });
                }
                if blocks.iter().any(|block| {
                    block.manager.sections().any(|section| {
                        extent.start().get() < section.addr.get().saturating_add(section.size)
                            && section.addr < extent.end()
                    })
                }) {
                    return Err(FormatError::Internal(
                        "a manager allocation overlaps a projected free section".into(),
                    ));
                }
                if blocks[..index].iter().any(|other| {
                    [other.header, other.section_list]
                        .iter()
                        .any(|other| extent.range().overlaps(other.range()))
                }) {
                    return Err(FormatError::Internal("manager allocations overlap".into()));
                }
            }
            if header.range().overlaps(section_list.range()) {
                return Err(FormatError::Internal("manager allocations overlap".into()));
            }
            slots[manager_wire(*kind).0] = header.start();
            end_of_managers = end_of_managers.max(header.end()).max(section_list.end());
        }
        Ok(Self {
            widths,
            slots,
            blocks,
            end_of_managers,
        })
    }

    /// Serializes managers with surplus allocation capacity assigned to the final section list.
    ///
    /// The caller supplies the complete stored allocation end, including any owned padding.
    /// Extends the final section list only when it ends at the plan's largest allocation end.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `allocation_end` precedes the planned end, the final
    /// section list cannot be extended, or the added capacity overlaps a projected free section.
    /// Returns [`FormatError::OffsetOverflow`] if padded section-list arithmetic overflows, or
    /// [`FormatError::AddressTooLarge`] or [`FormatError::LengthTooLarge`] if the padded allocation
    /// cannot be encoded at the file's widths. Each iterator item can return an error from
    /// [`EncodedManager::new`].
    pub(crate) fn encode(
        self,
        allocation_end: StoredAddress,
    ) -> Result<impl Iterator<Item = Result<EncodedManager, FormatError>>, FormatError> {
        let padding = allocation_end
            .checked_distance_from(self.end())
            .ok_or_else(|| {
                FormatError::Internal("the manager allocation does not contain its encoding".into())
            })?;
        if padding == 0 {
            return Ok(self.encode_allocations());
        }
        let Self {
            widths,
            slots: _,
            mut blocks,
            end_of_managers,
        } = self;
        if let Some(block) = blocks.last_mut() {
            if block.section_list.end() != end_of_managers {
                return Err(FormatError::Internal(
                    "the final manager section list does not end its allocation".into(),
                ));
            }
            block.section_list = manager_extent(
                block.section_list.start(),
                block
                    .section_list
                    .len()
                    .checked_add(ByteLength::new(padding))
                    .ok_or(FormatError::OffsetOverflow {
                        offset: block.section_list.len().get(),
                        length: padding,
                    })?
                    .get(),
            )?;
        }
        Ok(Self::new(widths, blocks, allocation_end)?.encode_allocations())
    }

    /// Returns header addresses by File Space Info slot, with undefined inactive slots.
    pub(crate) fn slots(&self) -> [StoredAddress; NUM_FILE_FSM_MANAGERS] {
        self.slots
    }

    /// Returns active managers in File Space Info slot order.
    pub(crate) fn blocks(&self) -> &[ManagerBlock] {
        &self.blocks
    }

    /// Returns complete stored allocations in File Space Info slot order.
    ///
    /// For each manager, yields the header allocation and then the section-list allocation,
    /// including any surplus capacity.
    pub(crate) fn allocations(&self) -> impl Iterator<Item = Extent> + '_ {
        self.blocks
            .iter()
            .flat_map(|block| [block.header, block.section_list])
    }

    /// Returns the largest exclusive allocation end.
    ///
    /// For an empty contiguous plan, returns the start passed to [`ManagerProjection::into_plan`].
    /// For an empty plan from [`ManagerProjection::place`], returns zero.
    pub(crate) fn end(&self) -> StoredAddress {
        self.end_of_managers
    }

    /// Serializes managers using their complete planned allocations.
    ///
    /// Returns one header and section-list pair per manager, in File Space Info slot order.
    /// Each section-list buffer includes its complete allocated capacity.
    ///
    /// # Errors
    ///
    /// Each iterator item can return an error from [`EncodedManager::new`].
    pub(crate) fn encode_allocations(
        self,
    ) -> impl Iterator<Item = Result<EncodedManager, FormatError>> {
        self.blocks.into_iter().map(|block| {
            let ManagerBlock {
                kind: _,
                header,
                section_list,
                manager,
            } = block;
            EncodedManager::new(
                &manager,
                header.start(),
                section_list.start(),
                Some(section_list.len().get()),
            )
        })
    }
}

/// Serialized manager metadata and its stored emission addresses.
///
/// The header occupies an inline buffer. The section-list buffer includes the padding and
/// checksum for its complete planned allocation.
#[derive(Debug)]
pub(crate) struct EncodedManager {
    pub(crate) header_address: StoredAddress,
    pub(crate) section_list_address: StoredAddress,
    header_len: usize,
    header: [u8; FreeSpaceManagerHeaderEncoding::MAX_ENCODED_SIZE],
    section_list: Vec<u8>,
}

impl EncodedManager {
    /// Serializes both blocks of `manager` at their stored addresses.
    ///
    /// Pass `None` for the shortest section list. Pass `Some` with the complete section-list length
    /// in bytes, including any padding and the checksum.
    ///
    /// # Errors
    ///
    /// Returns the placement errors of [`write::FreeSpaceManager::place`] or
    /// [`FormatError::AllocationFailed`] if the section-list buffer cannot be allocated.
    pub(crate) fn new(
        manager: &write::FreeSpaceManager,
        header_address: StoredAddress,
        section_list_address: StoredAddress,
        section_list_allocation: Option<u64>,
    ) -> Result<Self, FormatError> {
        let encoding = manager.place(
            header_address,
            section_list_address,
            section_list_allocation,
        )?;
        let header = encoding.header();
        let section_list = encoding.section_list();
        let mut header_bytes = [0; FreeSpaceManagerHeaderEncoding::MAX_ENCODED_SIZE];
        let header_len = header.encode_into(&mut header_bytes)?;
        let mut section_list_bytes = Vec::new();
        crate::bytes::resize_buffer(&mut section_list_bytes, section_list.encoded_len())?;
        section_list.encode_into(&mut section_list_bytes)?;
        Ok(Self {
            header_address,
            section_list_address,
            header_len,
            header: header_bytes,
            section_list: section_list_bytes,
        })
    }

    /// Returns the written header bytes, including the checksum.
    pub(crate) fn header(&self) -> &[u8] {
        &self.header[..self.header_len]
    }

    /// Returns the entire allocated section list, including padding and the checksum.
    pub(crate) fn section_list(&self) -> &[u8] {
        &self.section_list
    }

    /// Returns the stored addresses and bytes, with the header first.
    pub(crate) fn blocks(&self) -> [(StoredAddress, &[u8]); 2] {
        [
            (self.header_address, self.header()),
            (self.section_list_address, self.section_list()),
        ]
    }

    /// Returns the capacity in bytes of the section-list buffer.
    #[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) fn section_list_capacity(&self) -> usize {
        self.section_list.capacity()
    }
}

/// The measured manager lengths and section groups before address assignment.
pub(crate) struct ManagerProjection {
    blocks: Vec<ProjectedManager>,
    widths: FormatWidths,
    encoded_len: u64,
}

impl ManagerProjection {
    /// Projects admitted sections and measures their manager encodings at `widths`.
    ///
    /// Retains checked section groups for placement and encoding. If a manager's sections cannot
    /// be encoded at `widths`, retains the error and measures the section list from counts. The
    /// caller can use that measurement to select a reservation that changes the available sections
    /// before the final projection.
    ///
    /// # Errors
    ///
    /// Returns the measurement errors of [`SectionInfoCounts::encoded_len`] or
    /// [`FormatError::OffsetOverflow`] if the combined length exceeds [`u64::MAX`].
    pub(crate) fn new(
        snapshot: AdmittedFreeSnapshot<'_>,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        Self::from_managers(widths, ManagerSections::from_snapshot(snapshot))
    }

    /// Borrows the distinct sizes for `kind`, with an empty view for an absent manager.
    pub(crate) fn section_sizes(&self, kind: ManagerKind) -> ManagerSectionSizes<'_> {
        ManagerSectionSizes(
            self.blocks
                .iter()
                .find(|block| block.kind == kind)
                .map(|block| &block.encoding),
        )
    }

    /// Returns zero for an absent manager.
    pub(crate) fn section_count(&self, kind: ManagerKind) -> u64 {
        self.blocks
            .iter()
            .find(|block| block.kind == kind)
            .map_or(0, |block| block.section_count)
    }

    /// Returns manager kinds and measured header/list lengths in File Space Info slot order.
    pub(crate) fn measurements(&self) -> impl Iterator<Item = (ManagerKind, [u64; 2])> + '_ {
        self.blocks.iter().map(|block| (block.kind, block.lengths))
    }

    /// Retains the managers in File Space Info slot order and sums their measured lengths.
    ///
    /// # Errors
    ///
    /// Returns the measurement errors of [`ProjectedManager::new`] or
    /// [`FormatError::OffsetOverflow`] if the combined length exceeds [`u64::MAX`].
    ///
    /// # Panics
    ///
    /// Panics in debug builds if two managers use the same File Space Info slot.
    fn from_managers(
        widths: FormatWidths,
        managers: impl IntoIterator<Item = impl Borrow<ManagerSections>>,
    ) -> Result<Self, FormatError> {
        let mut blocks = managers
            .into_iter()
            .map(|manager| ProjectedManager::new(manager.borrow(), widths))
            .collect::<Result<Vec<_>, _>>()?;
        blocks.sort_unstable_by_key(|block| block.slot);
        debug_assert!(
            blocks.windows(2).all(|pair| pair[0].slot != pair[1].slot),
            "two semantic free-space managers map to the same File Space Info slot"
        );
        let mut projection = Self {
            blocks,
            widths,
            encoded_len: 0,
        };
        let encoded_len =
            projection
                .block_lengths()
                .try_fold(0_u64, |length, [header, section_list]| {
                    length
                        .checked_add(header)
                        .and_then(|sum| sum.checked_add(section_list))
                        .ok_or(FormatError::OffsetOverflow {
                            offset: length,
                            length: header.saturating_add(section_list),
                        })
                })?;
        projection.encoded_len = encoded_len;
        Ok(projection)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the combined header and section-list length before allocation padding.
    pub(crate) fn encoded_len(&self) -> u64 {
        self.encoded_len
    }

    /// Places managers contiguously from `start`, in ascending File Space Info slot order.
    ///
    /// All block addresses use stored coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a manager's exclusive end exceeds [`u64::MAX`],
    /// or the placement errors described by [`Self::place`].
    pub(crate) fn into_plan(self, start: StoredAddress) -> Result<ManagerPlan, FormatError> {
        let mut cursor = start;
        let mut plan = self.place(|[header_len, section_list_len]| {
            let header = manager_extent(cursor, header_len)?;
            let section_list = manager_extent(header.end(), section_list_len)?;
            cursor = section_list.end();
            Ok([header, section_list])
        })?;
        if plan.blocks.is_empty() {
            plan.end_of_managers = start;
        }
        Ok(plan)
    }

    /// Returns measured header and section-list lengths for each active manager.
    ///
    /// Pairs are in File Space Info slot order. Lengths are in bytes and exclude surplus capacity.
    pub(crate) fn block_lengths(&self) -> impl ExactSizeIterator<Item = [u64; 2]> + '_ {
        self.blocks.iter().map(|block| block.lengths)
    }

    /// Constructs a checked manager layout from the caller's allocations.
    ///
    /// Passes the measured header and section-list lengths to `place` in File Space Info slot
    /// order. The caller returns their complete allocations.
    /// Header lengths must match exactly, and section lists may include surplus capacity.
    /// Allocation ownership and PAGE placement remain the caller's responsibility.
    ///
    /// # Errors
    ///
    /// Returns the caller's error, [`FormatError::Internal`] if a header length differs, a section
    /// list is too short, or allocations overlap each other or projected free sections, or
    /// [`FormatError::DefinedAddressIsUndefined`], [`FormatError::AddressTooLarge`], or
    /// [`FormatError::LengthTooLarge`] if an allocation cannot be encoded at the file's widths.
    /// Returns a retained error from [`write::FreeSpaceManager::new`] before calling `place` for
    /// the affected manager.
    pub(crate) fn place(
        self,
        mut place: impl FnMut([u64; 2]) -> Result<[Extent; 2], FormatError>,
    ) -> Result<ManagerPlan, FormatError> {
        self.place_with_kind(|_, lengths| place(lengths))
    }

    /// Constructs a checked layout with manager identity passed to the placement callback.
    ///
    /// Uses the same allocation requirements and checks as [`Self::place`].
    ///
    /// # Errors
    ///
    /// Returns the placement and encoding errors described by [`Self::place`].
    pub(crate) fn place_with_kind(
        self,
        mut place: impl FnMut(ManagerKind, [u64; 2]) -> Result<[Extent; 2], FormatError>,
    ) -> Result<ManagerPlan, FormatError> {
        let Self {
            blocks,
            widths,
            encoded_len: _,
        } = self;
        let blocks = blocks
            .into_iter()
            .map(|block| {
                let manager = match block.encoding {
                    ProjectedEncoding::Encodable(manager) => manager,
                    ProjectedEncoding::Unencodable { error, .. } => return Err(error),
                };
                let [header, section_list] = place(block.kind, block.lengths)?;
                Ok(ManagerBlock {
                    kind: block.kind,
                    header,
                    section_list,
                    manager,
                })
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        ManagerPlan::new(widths, blocks, StoredAddress::ZERO)
    }
}

/// Constructs a nonempty stored allocation with a checked exclusive end.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `length` is zero or the exclusive end overflows.
fn manager_extent(start: StoredAddress, length: u64) -> Result<Extent, FormatError> {
    Extent::new(start, ByteLength::new(length)).ok_or(FormatError::OffsetOverflow {
        offset: start.get(),
        length,
    })
}

/// The slot, measured lengths, and encoding state for one manager.
struct ProjectedManager {
    kind: ManagerKind,
    slot: usize,
    section_count: u64,
    lengths: [u64; 2],
    encoding: ProjectedEncoding,
}

impl ProjectedManager {
    /// Measures one manager at `widths` and records its File Space Info slot.
    ///
    /// Checks the sections with [`write::FreeSpaceManager::new`]. If that check fails, retains the
    /// error and measures the section-list length from the section count and the number of
    /// distinct sizes.
    ///
    /// # Errors
    ///
    /// Returns errors from [`SectionInfoCounts::new`] or [`SectionInfoCounts::encoded_len`] when
    /// measuring the section list of a manager that fails [`write::FreeSpaceManager::new`].
    fn new(manager: &ManagerSections, widths: FormatWidths) -> Result<Self, FormatError> {
        let kind = manager.kind();
        let (slot, class) = manager_wire(kind);
        let section_count = manager.sections().len().to_u64();
        let checked_manager = write::FreeSpaceManager::new(
            widths,
            manager.sections().iter().map(|extent| FreeSection {
                addr: extent.start(),
                size: extent.len().get(),
            }),
            class,
        );
        let (encoding, list_len) = match checked_manager {
            Ok(manager) => {
                let length = manager.section_list_len().to_u64();
                (ProjectedEncoding::Encodable(manager), length)
            }
            Err(error) => {
                // A reservation can consume part of a section before the final projection.
                let sizes = manager
                    .sections()
                    .iter()
                    .map(|section| section.len().get())
                    .collect::<BTreeSet<_>>();
                let length = SectionInfoCounts::new(section_count, sizes.len().to_u64())?
                    .encoded_len(widths)?;
                (ProjectedEncoding::Unencodable { sizes, error }, length)
            }
        };
        Ok(Self {
            kind,
            slot,
            section_count,
            lengths: [
                hdf5_pure_format::__private::free_space_manager_header_len(widths),
                list_len,
            ],
            encoding,
        })
    }
}

/// The encoding state of a projected manager, with size-group information for measurement.
enum ProjectedEncoding {
    Encodable(write::FreeSpaceManager),
    Unencodable {
        sizes: BTreeSet<u64>,
        error: FormatError,
    },
}

/// The distinct section sizes in a projected manager, in bytes.
pub(crate) struct ManagerSectionSizes<'a>(Option<&'a ProjectedEncoding>);

impl ManagerSectionSizes<'_> {
    /// Returns the number of groups the section list needs.
    pub(crate) fn count(&self) -> u64 {
        match self.0 {
            None => 0,
            Some(ProjectedEncoding::Encodable(manager)) => manager.distinct_size_count().to_u64(),
            Some(ProjectedEncoding::Unencodable { sizes, .. }) => sizes.len().to_u64(),
        }
    }

    /// Returns whether any projected section has a length of `size` bytes.
    pub(crate) fn contains(&self, size: u64) -> bool {
        match self.0 {
            None => false,
            Some(ProjectedEncoding::Encodable(manager)) => manager.contains_section_size(size),
            Some(ProjectedEncoding::Unencodable { sizes, .. }) => sizes.contains(&size),
        }
    }
}

/// Returns the encoded length of `managers` without assigning them file positions.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if the combined length exceeds [`u64::MAX`].
#[cfg(test)]
pub(crate) fn manager_blocks_len(
    managers: &[ManagerSections],
    widths: FormatWidths,
) -> Result<u64, FormatError> {
    Ok(ManagerProjection::from_managers(widths, managers)?.encoded_len())
}

/// Returns the File Space Info slot and section class for `kind`.
// The writer writes flat sections in DRAW to preserve unused space through native raw appends.
// The C library persists non-self-referential managers in `H5MF_settle_raw_data_fsm`
// (`H5MF.c`, HDF5 2.2.0).
pub(crate) fn manager_wire(kind: ManagerKind) -> (usize, u8) {
    match kind {
        ManagerKind::Flat => (DRAW_MANAGER_SLOT, SECTION_CLASS_SIMPLE),
        ManagerKind::PagedLargeGeneric => (6, SECTION_CLASS_LARGE),
        ManagerKind::PagedSmallMetadata => (0, SECTION_CLASS_SMALL),
        ManagerKind::PagedSmallRaw => (DRAW_MANAGER_SLOT, SECTION_CLASS_SMALL),
    }
}

/// The zero-based slot for the small DRAW manager in a version 1 File Space Info message.
///
/// Defined in "The File Space Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const DRAW_MANAGER_SLOT: usize = 2;

/// Places `managers` contiguously from `start` using their HDF5 wire slots and section classes.
///
/// Uses each manager's kind to select its File Space Info slot and `FSSE` section class.
/// The caller passes stored-coordinate extents, and the returned block addresses use the same
/// coordinate system.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a manager's exclusive end exceeds [`u64::MAX`],
/// or the placement errors described by [`ManagerProjection::place`].
#[cfg(test)]
pub(crate) fn plan_managers(
    managers: &[ManagerSections],
    start: StoredAddress,
    widths: FormatWidths,
) -> Result<ManagerPlan, FormatError> {
    ManagerProjection::from_managers(widths, managers)?.into_plan(start)
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_format::__private::FreeSpaceManagerHeader;
    use hdf5_pure_space::__private::{Extent, FreeList, SessionSpace};
    use rstest::rstest;
    use test_util::free_space;

    use super::*;
    use crate::address::StoredAddressExt;
    use crate::file_space_info::FileSpacePageSize;
    use crate::width::OffsetWidth;

    #[rstest]
    #[case::exact(0)]
    #[case::padded(16)]
    fn projected_manager_retains_measured_geometry_through_encoding(#[case] padding: u64) {
        let free =
            FreeList::from_sorted([
                Extent::new(StoredAddress::new(2848), ByteLength::new(1600)).unwrap()
            ])
            .unwrap();
        let projection = ManagerProjection::new(
            AdmittedFreeSnapshot::flat(&free),
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap();
        let expected_length = u64::try_from(
            free_space::single_section_header().len() + free_space::single_section_info().len(),
        )
        .unwrap();
        assert_eq!(projection.encoded_len(), expected_length);
        let plan = projection.into_plan(StoredAddress::new(619)).unwrap();
        assert_eq!(plan.end_of_managers, StoredAddress::new(736));
        assert_eq!(plan.slots[2], StoredAddress::new(619));
        let encoded = plan
            .encode(StoredAddress::new(736 + padding))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(encoded.len(), 1);
        assert_eq!(encoded[0].header_address, StoredAddress::new(619));
        assert_eq!(encoded[0].section_list_address, StoredAddress::new(701));
        assert_eq!(encoded[0].header().len(), 82);
        assert_eq!(
            u64::try_from(encoded[0].section_list().len()).unwrap(),
            35 + padding
        );
        let header = FreeSpaceManagerHeader::parse(
            FormatWidths::from_sizes(8, 8).unwrap(),
            encoded[0].header(),
        )
        .unwrap();
        assert_eq!(header.section_list_used(), 35 + padding);
        assert_eq!(header.section_list_allocated(), 35 + padding);
        assert_eq!(header.total_space(), 1600);
        assert_eq!(header.total_sections(), 1);
        assert_eq!(
            hdf5_pure_format::__private::parse_section_info(
                FormatWidths::from_sizes(8, 8).unwrap(),
                encoded[0].section_list(),
                StoredAddress::new(619),
                &header,
            )
            .unwrap(),
            [FreeSection {
                addr: StoredAddress::new(2848),
                size: 1600,
            }]
        );
    }

    #[test]
    fn manager_encoding_rejects_capacity_shorter_than_its_projection() {
        let free =
            FreeList::from_sorted([
                Extent::new(StoredAddress::new(2848), ByteLength::new(1600)).unwrap()
            ])
            .unwrap();
        let projection = ManagerProjection::new(
            AdmittedFreeSnapshot::flat(&free),
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap();
        let plan = projection.into_plan(StoredAddress::new(619)).unwrap();
        let Err(error) = plan.encode(StoredAddress::new(735)) else {
            panic!("expected insufficient manager capacity");
        };
        assert_eq!(
            error,
            FormatError::Internal("the manager allocation does not contain its encoding".into())
        );
    }

    #[test]
    fn semantic_paged_managers_keep_the_existing_wire_slots_and_classes() {
        let page_size = FileSpacePageSize::DEFAULT;
        let mut space = SessionSpace::from_strategy(
            Some(FileSpaceStrategy::Page),
            ByteLength::new(0),
            page_size,
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallMetadata),
            Extent::new(StoredAddress::new(100), ByteLength::new(200)).unwrap(),
        );
        space.seed_persisted(
            Some(ManagerKind::PagedSmallRaw),
            Extent::new(StoredAddress::new(5000), ByteLength::new(200)).unwrap(),
        );
        space.seed_persisted(
            Some(ManagerKind::PagedLargeGeneric),
            Extent::new(StoredAddress::new(8192), ByteLength::new(page_size.get())).unwrap(),
        );
        let managers = ManagerSections::paged(
            &space.paged_sections().expect("the strategy is PAGE"),
            page_size,
        );
        let plan = plan_managers(
            &managers,
            StoredAddress::new(1000),
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap();

        assert_eq!(plan.blocks.len(), 3);
        assert_eq!(plan.slots[0], plan.blocks[0].header.start());
        assert_eq!(plan.slots[2], plan.blocks[1].header.start());
        assert_eq!(plan.slots[6], plan.blocks[2].header.start());
        assert_eq!(plan.blocks[0].kind, ManagerKind::PagedSmallMetadata);
        assert_eq!(plan.blocks[1].kind, ManagerKind::PagedSmallRaw);
        assert_eq!(plan.blocks[2].kind, ManagerKind::PagedLargeGeneric);
        assert_eq!(
            plan.blocks[0].manager.sections().collect::<Vec<_>>(),
            [FreeSection {
                addr: StoredAddress::new(100),
                size: 200,
            }]
        );
        assert_eq!(
            plan.blocks[1].manager.sections().collect::<Vec<_>>(),
            [FreeSection {
                addr: StoredAddress::new(5000),
                size: 200,
            }]
        );
        assert_eq!(
            plan.blocks[2].manager.sections().collect::<Vec<_>>(),
            [FreeSection {
                addr: StoredAddress::new(8192),
                size: page_size.get(),
            }]
        );
        assert!(
            plan.slots
                .iter()
                .enumerate()
                .all(|(slot, addr)| [0, 2, 6].contains(&slot)
                    || addr.is_undefined(OffsetWidth::Eight))
        );

        let end = plan.end();
        let mut managers = plan.encode_allocations().peekable();
        for class in [
            SECTION_CLASS_SMALL,
            SECTION_CLASS_SMALL,
            SECTION_CLASS_LARGE,
        ] {
            let block = managers.next().unwrap().unwrap();
            let fshd = block.header();
            let fsse = block.section_list();
            assert_eq!(fsse[fsse.len() - size_of::<u32>() - size_of::<u8>()], class);
            assert_eq!(
                block.section_list_address,
                block.header_address.checked_add(fshd.len() as u64).unwrap(),
            );
            assert_eq!(
                block
                    .section_list_address
                    .checked_add(fsse.len() as u64)
                    .unwrap(),
                if let Some(next) = managers.peek() {
                    next.as_ref().unwrap().header_address
                } else {
                    end
                },
            );
        }
        assert!(managers.next().is_none());
    }

    #[test]
    fn manager_slots_translate_to_semantic_kinds_only_at_the_storage_boundary() {
        assert_eq!(
            manager_kind(FileSpaceStrategy::FsmAggr, 7),
            Some(ManagerKind::Flat)
        );
        assert_eq!(
            manager_kind(FileSpaceStrategy::Page, 0),
            Some(ManagerKind::PagedSmallMetadata)
        );
        assert_eq!(
            manager_kind(FileSpaceStrategy::Page, 2),
            Some(ManagerKind::PagedSmallRaw)
        );
        assert_eq!(
            manager_kind(FileSpaceStrategy::Page, 6),
            Some(ManagerKind::PagedLargeGeneric)
        );
        assert_eq!(manager_kind(FileSpaceStrategy::Page, 7), None);
    }

    #[rstest]
    #[case::header(u64::MAX, 82, u64::MAX)]
    #[case::section_list(u64::MAX - 82, 35, u64::MAX)]
    fn manager_placement_rejects_overflow(
        #[case] start: u64,
        #[case] length: u64,
        #[case] offset: u64,
    ) {
        let managers =
            ManagerSections::flat([
                Extent::new(StoredAddress::new(16), ByteLength::new(8)).unwrap()
            ]);
        let error = plan_managers(
            &managers,
            StoredAddress::new(start),
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .map(|_| ())
        .unwrap_err();
        assert_eq!(error, FormatError::OffsetOverflow { offset, length });
    }

    #[test]
    fn manager_placement_preserves_the_maximum_exclusive_end() {
        let managers =
            ManagerSections::flat([
                Extent::new(StoredAddress::new(16), ByteLength::new(8)).unwrap()
            ]);
        let length =
            manager_blocks_len(&managers, FormatWidths::from_sizes(8, 8).unwrap()).unwrap();
        let start = StoredAddress::new(u64::MAX - length);
        let plan =
            plan_managers(&managers, start, FormatWidths::from_sizes(8, 8).unwrap()).unwrap();
        assert_eq!(plan.blocks[0].header.start(), start);
        assert_eq!(
            plan.blocks[0].section_list.start(),
            start.checked_add(82).unwrap()
        );
        assert_eq!(plan.end_of_managers, StoredAddress::new(u64::MAX));
    }
}

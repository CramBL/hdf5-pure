use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::Address;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::{self as format, FreeSpaceManagerHeaderRef, Narrow};

use crate::address::ImageFormat;

/// A persisted manager category recognized from the file space strategy and slot index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistedManagerRole {
    /// A manager in one of the six slots used without pages under [`FileSpaceStrategy::FsmAggr`].
    FsmAggr,
    /// The generic manager for large sections under [`FileSpaceStrategy::Page`].
    PageLargeGeneric,
    /// The manager for small metadata sections under [`FileSpaceStrategy::Page`].
    PageSmallMetadata,
    /// The manager for small raw-data sections under [`FileSpaceStrategy::Page`].
    PageSmallRawData,
    /// A slot whose role is unrecognized for the recorded strategy.
    Unknown,
}

/// The checked sections and byte totals decoded from one persisted manager slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PersistedManager<S> {
    /// Zero-based index in the File Space Info manager-address array.
    pub slot: usize,
    /// Manager header address relative to the HDF5 base address.
    pub address: RelativeAddress,
    /// Manager category recognized from the file strategy and slot.
    pub role: PersistedManagerRole,
    /// Checked free sections in ascending address order.
    pub sections: Vec<S>,
    /// Checked sum of section lengths in bytes.
    pub free_bytes: u64,
    /// File bytes allocated to this manager's header and section list.
    pub metadata_bytes: u64,
}

/// The complete set of persisted managers, combined sections, and physical allocations.
#[derive(Debug)]
pub struct PersistedManagers<M, S> {
    /// Defined managers in ascending slot order.
    pub managers: Vec<M>,
    /// Combined disjoint free sections across all managers in ascending address order.
    pub sections: Vec<S>,
    /// Checked sum of all section lengths in bytes.
    pub free_bytes: u64,
    /// Checked sum of manager header and section-list allocation lengths in bytes.
    pub manager_metadata_bytes: u64,
    /// Checked physical ranges of manager header and section-list allocations.
    pub allocations: Vec<FileRange>,
}

impl<M, S> PersistedManagers<M, S> {
    /// Reads all defined slots before returning the completed manager set.
    ///
    /// # Errors
    ///
    /// Returns an error if a manager cannot be read or parsed, manager addresses repeat,
    /// sections or metadata allocations overlap, or an extent exceeds the logical end of file
    /// or the available source. An address, end, or byte total above [`u64::MAX`] is also an error.
    pub fn read_with<Src: PersistedManagerSource + ?Sized>(
        source: &Src,
        context: ImageFormat,
        stored_eof: u64,
        info: &FileSpaceInfo,
        map_manager: impl Fn(PersistedManager<S>) -> M,
        map_section: impl Fn(NonEmptyRange<RelativeAddress>) -> S,
        range_of: impl Fn(&S) -> NonEmptyRange<RelativeAddress>,
    ) -> Result<Self, Src::Error> {
        let logical_eof = context.to_physical(RelativeAddress::new(stored_eof))?;
        let reader = PersistedManagerReader {
            source,
            context,
            stored_eof,
            logical_eof: logical_eof.get(),
        };
        let mut managers = Vec::new();
        let mut manager_metadata_bytes = 0u64;
        let mut allocations = Vec::new();
        let mut tagged = Vec::new();
        for (slot, &address) in info.manager_addrs.iter().enumerate() {
            let DecodedRelativeAddress::Defined(address) = address else {
                continue;
            };
            let mut location = ManagerLocation {
                slot,
                header_address: address,
                section_list_address: None,
                section: None,
            };
            if let Some(previous) = info
                .manager_addrs
                .iter()
                .take(slot)
                .position(|&other| other == DecodedRelativeAddress::Defined(address))
            {
                return Err(Src::contextual_error(
                    location,
                    FormatError::InvalidFreeSpaceManager(format!(
                        "the free-space manager at stored address {} is recorded in slots {previous} and {slot}",
                        address.get()
                    ))
                    .into(),
                ));
            }
            let manager = reader
                .read(
                    &mut location,
                    &mut allocations,
                    &mut tagged,
                    info,
                    &map_section,
                    &range_of,
                )
                .map_err(|error| Src::contextual_error(location, error))?;
            manager_metadata_bytes = manager_metadata_bytes
                .checked_add(manager.metadata_bytes)
                .ok_or(FormatError::OffsetOverflow {
                    offset: manager_metadata_bytes,
                    length: manager.metadata_bytes,
                })?;
            managers.push(map_manager(manager));
        }
        tagged.sort_unstable_by_key(|&(range, _)| range.start());
        for pair in tagged.windows(2) {
            let [(previous, _), (range, location)] = pair else {
                continue;
            };
            if range.range().overlaps(previous.range()) {
                return Err(Src::contextual_error(
                    *location,
                    FreeSectionsError::Overlap {
                        address: range.start().get(),
                        length: range.length().get(),
                        previous_address: previous.start().get(),
                        previous_length: previous.length().get(),
                    }
                    .into(),
                ));
            }
        }
        let free_bytes = tagged.iter().try_fold(0u64, |sum, (range, _)| {
            sum.checked_add(range.length().get())
                .ok_or(FormatError::OffsetOverflow {
                    offset: sum,
                    length: range.length().get(),
                })
        })?;
        let sections = tagged
            .into_iter()
            .map(|(range, _)| map_section(range))
            .collect();
        Ok(Self {
            managers,
            sections,
            free_bytes,
            manager_metadata_bytes,
            allocations,
        })
    }

    fn admit_allocation(
        range: FileRange,
        logical_eof: u64,
        allocations: &mut Vec<FileRange>,
    ) -> Result<(), FormatError> {
        let address = range.start().get();
        let length = range.length();
        if range.end().get() > logical_eof {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the manager allocation at {address}, {length} bytes long, exceeds the file allocation"
            )));
        }
        if let Some(previous) = allocations
            .iter()
            .find(|previous| range.overlaps(**previous))
        {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the manager allocation at {address}, {length} bytes long, overlaps the manager allocation at {}, {} bytes long",
                previous.start().get(),
                previous.length()
            )));
        }
        allocations.push(range);
        Ok(())
    }
}

struct PersistedManagerReader<'a, S: ?Sized> {
    source: &'a S,
    context: ImageFormat,
    stored_eof: u64,
    logical_eof: u64,
}

impl<S: PersistedManagerSource + ?Sized> PersistedManagerReader<'_, S> {
    fn read<T>(
        &self,
        context: &mut ManagerLocation,
        allocations: &mut Vec<FileRange>,
        tagged: &mut Vec<(NonEmptyRange<RelativeAddress>, ManagerLocation)>,
        info: &FileSpaceInfo,
        map_section: &impl Fn(NonEmptyRange<RelativeAddress>) -> T,
        range_of: &impl Fn(&T) -> NonEmptyRange<RelativeAddress>,
    ) -> Result<PersistedManager<T>, S::Error> {
        let Self {
            source,
            context: metadata,
            stored_eof,
            logical_eof,
        } = *self;
        let widths = metadata.widths();
        let addresses = metadata.address_map();
        let slot = context.slot;
        let address = context.header_address;
        let header_ref = FreeSpaceManagerHeaderRef::new(widths, addresses.to_physical(address)?)?;
        PersistedManagers::<(), T>::admit_allocation(header_ref.range(), logical_eof, allocations)?;
        let bytes = source.read(header_ref.parse_range())?;
        let frame = header_ref.parse(FileRegion::new(header_ref.parse_range(), &bytes)?)?;
        context.section_list_address = match frame.section_list_addr() {
            DecodedRelativeAddress::Defined(address) => Some(address),
            DecodedRelativeAddress::Undefined => None,
        };
        let header = format::FreeSpaceManagerHeader::from_frame(&frame)?;
        let mut metadata_bytes = header_ref.range().length();
        let sections = if let Some(list_address) = context.section_list_address {
            let list_ref = frame.section_list_ref(address, addresses.to_physical(list_address)?)?;
            PersistedManagers::<(), T>::admit_allocation(
                list_ref.range(),
                logical_eof,
                allocations,
            )?;
            if list_ref.range().end().get() > source.len() {
                return Err(FormatError::UnexpectedSourceEof {
                    expected: list_ref.range().end().get(),
                    available: source.len(),
                }
                .into());
            }
            let bytes = source.read(list_ref.parse_range())?;
            list_ref.parse(FileRegion::new(list_ref.parse_range(), &bytes)?)?;
            metadata_bytes = metadata_bytes
                .checked_add(list_ref.range().length())
                .ok_or(FormatError::OffsetOverflow {
                    offset: metadata_bytes,
                    length: list_ref.range().length(),
                })?;
            format::parse_section_info(widths, &bytes, address, &header)?
        } else {
            Vec::new()
        };
        let mut sections = sections
            .into_iter()
            .map(|section| {
                context.section = Some((section.addr, section.size));
                let checked = check_free_section_range(section.addr, section.size)?;
                if checked.end().get() > stored_eof {
                    return Err(FormatError::InvalidFreeSpaceManager(format!(
                        "the free section at {}, {} bytes long, exceeds the file allocation",
                        checked.start().get(),
                        checked.length()
                    ))
                    .into());
                }
                let end = addresses.to_physical(checked.end())?;
                if end.get() > source.len() {
                    return Err(FormatError::UnexpectedSourceEof {
                        expected: end.get(),
                        available: source.len(),
                    }
                    .into());
                }
                tagged.push((checked, *context));
                Ok(map_section(checked))
            })
            .collect::<Result<Vec<_>, S::Error>>()?;
        let free_bytes = sort_and_check_sections(&mut sections, range_of).map_err(|error| {
            if let FreeSectionsError::Overlap {
                address, length, ..
            } = error
            {
                context.section = Some((RelativeAddress::new(address), length));
            }
            error
        })?;
        context.section = None;
        let role = match (info.strategy, slot) {
            (FileSpaceStrategy::FsmAggr, slot) if slot < NONPAGED_MANAGER_SLOTS => {
                PersistedManagerRole::FsmAggr
            }
            (FileSpaceStrategy::Page, PAGE_SMALL_METADATA_SLOT) => {
                PersistedManagerRole::PageSmallMetadata
            }
            (FileSpaceStrategy::Page, PAGE_SMALL_RAW_DATA_SLOT) => {
                PersistedManagerRole::PageSmallRawData
            }
            (FileSpaceStrategy::Page, PAGE_LARGE_GENERIC_SLOT) => {
                PersistedManagerRole::PageLargeGeneric
            }
            _ => PersistedManagerRole::Unknown,
        };
        Ok(PersistedManager {
            slot,
            address,
            role,
            sections,
            free_bytes,
            metadata_bytes,
        })
    }
}

/// Constructs a checked range with a positive length and a representable exclusive end.
///
/// # Errors
///
/// Returns [`FormatError::InvalidFreeSpaceManager`] if `length` is zero, or
/// [`FormatError::OffsetOverflow`] if the end address exceeds [`u64::MAX`].
pub fn check_free_section_range<A: Address>(
    address: A,
    length: u64,
) -> Result<NonEmptyRange<A>, FormatError> {
    let length = NonZeroU64::new(length).ok_or_else(|| {
        FormatError::InvalidFreeSpaceManager("a free section has zero length".into())
    })?;
    NonEmptyRange::new(address, length)
}

/// Sorts disjoint sections by address and computes their total length.
///
/// # Errors
///
/// Returns [`FreeSectionsError::Overlap`] if two sections overlap, including duplicates.
/// Returns [`FreeSectionsError::Format`] with [`FormatError::OffsetOverflow`] if the sum
/// of section lengths exceeds [`u64::MAX`].
pub fn sort_and_check_sections<A: Address, S>(
    sections: &mut [S],
    range_of: impl Fn(&S) -> NonEmptyRange<A>,
) -> Result<u64, FreeSectionsError> {
    sections.sort_unstable_by_key(|section| range_of(section).start());
    let free_bytes = sections.iter().try_fold(0u64, |sum, section| {
        let length = range_of(section).length().get();
        sum.checked_add(length).ok_or(FormatError::OffsetOverflow {
            offset: sum,
            length,
        })
    })?;
    for pair in sections.windows(2) {
        let [previous, section] = pair else { continue };
        let previous = range_of(previous);
        let section = range_of(section);
        if section.range().overlaps(previous.range()) {
            return Err(FreeSectionsError::Overlap {
                address: section.start().get(),
                length: section.length().get(),
                previous_address: previous.start().get(),
                previous_length: previous.length().get(),
            });
        }
    }
    Ok(free_bytes)
}

/// The decoded manager identity and section associated with a parsing failure.
#[derive(Clone, Copy, Debug)]
pub struct ManagerLocation {
    /// Zero-based index in the File Space Info manager-address array.
    pub slot: usize,
    /// Manager header address relative to the HDF5 base address.
    pub header_address: RelativeAddress,
    /// Section-list address once decoded from the manager header.
    pub section_list_address: Option<RelativeAddress>,
    /// Stored address and length of the free section being checked, if any.
    pub section: Option<(RelativeAddress, u64)>,
}

/// A source of physical manager bytes with an error type chosen by the caller.
///
/// Implementations can retain read causes and attach decoded manager context.
#[expect(
    clippy::len_without_is_empty,
    reason = "PersistedManagerSource::len reports the readable byte extent of the source, and \
              manager readers do not query emptiness separately"
)]
pub trait PersistedManagerSource {
    /// Error type returned by source reads and parsing checks.
    type Error: From<FormatError> + From<FreeSectionsError>;

    /// Returns the readable byte length of the source.
    fn len(&self) -> u64;
    /// Reads all bytes in `range`.
    ///
    /// # Errors
    ///
    /// Returns a read error if the range is unavailable or the source read fails.
    fn read(&self, range: FileRange) -> Result<Vec<u8>, Self::Error>;
    /// Attaches available manager context to the read or parsing failure.
    fn contextual_error(context: ManagerLocation, error: Self::Error) -> Self::Error;
}

impl<A: ReadAt<PhysicalAddress> + ?Sized> PersistedManagerSource for A {
    type Error = FreeSectionsError;

    fn len(&self) -> u64 {
        ReadAt::len(self)
    }

    fn read(&self, range: FileRange) -> Result<Vec<u8>, Self::Error> {
        Ok(self.read_bytes(range.start(), range.length().to_usize()?)?)
    }

    fn contextual_error(_context: ManagerLocation, error: Self::Error) -> Self::Error {
        error
    }
}

/// An error returned while reading or checking free sections.
#[derive(Debug, Eq, PartialEq)]
pub enum FreeSectionsError {
    /// A format, source-read, or arithmetic error.
    Format(FormatError),
    /// Two free sections overlap or duplicate each other.
    Overlap {
        /// Start address of the overlapping section.
        address: u64,
        /// Length in bytes of the overlapping section.
        length: u64,
        /// Start address of the preceding section it overlaps.
        previous_address: u64,
        /// Length in bytes of the preceding section.
        previous_length: u64,
    },
}

impl From<FormatError> for FreeSectionsError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

/// The number of manager slots used without paged aggregation.
///
/// Both message versions store these slots first, as defined in "The File Space Info Message"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const NONPAGED_MANAGER_SLOTS: usize = 6;

/// The zero-based File Space Info slot for the small `H5FD_MEM_SUPER` manager, used for small
/// metadata under [`FileSpaceStrategy::Page`].
///
/// Defined for version 1 in "The File Space Info Message" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const PAGE_SMALL_METADATA_SLOT: usize = 0;

/// The zero-based File Space Info slot for the small `H5FD_MEM_DRAW` manager, used for small raw
/// data under [`FileSpaceStrategy::Page`].
///
/// Defined for version 1 in "The File Space Info Message" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const PAGE_SMALL_RAW_DATA_SLOT: usize = 2;

/// The zero-based File Space Info slot for the large `H5FD_MEM_SUPER` manager, used for large
/// generic sections under [`FileSpaceStrategy::Page`].
///
/// Defined for version 1 in "The File Space Info Message" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const PAGE_LARGE_GENERIC_SLOT: usize = 6;

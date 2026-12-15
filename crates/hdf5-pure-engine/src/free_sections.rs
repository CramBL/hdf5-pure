//! Checked free sections and reports of persisted manager contents or session reuse.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::mem;
use core::num::NonZeroU64;
use core::slice;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::Address;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::FileSpaceInfo;
#[cfg(doc)]
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
#[cfg(doc)]
use hdf5_pure_core::Superblock;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::PhysicalView;
use hdf5_pure_metadata::__private::free_sections as persisted_free_sections;
pub use hdf5_pure_metadata::__private::free_sections::FreeSectionsError;
pub use hdf5_pure_metadata::__private::free_sections::ManagerLocation;
use hdf5_pure_metadata::__private::free_sections::PersistedManagerRole;
pub use hdf5_pure_metadata::__private::free_sections::PersistedManagerSource;
use hdf5_pure_metadata::__private::free_sections::PersistedManagers;

/// A snapshot of a writable session's logical size and reusable free bytes.
///
/// `File::reusable_space_stats` reads both values under
/// the session lock. They include committed changes and immediate appends. Staged edits affect
/// these values when applied by a commit.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct ReusableSpaceStats {
    logical_size: ByteLength,
    reusable_free_bytes: ByteLength,
}

impl ReusableSpaceStats {
    /// Returns the session's file-image length in bytes at the time of the snapshot.
    ///
    /// Includes the userblock prefix and any trailing bytes. This equals
    /// `File::file_size` for the same session state, and can decrease
    /// when a commit truncates free space at the end of the file.
    ///
    /// Opening a file preserves its recorded end-of-file address. Unaccounted trailing bytes
    /// can therefore make this length exceed
    /// [`Superblock::eof_address`].
    #[must_use]
    pub const fn logical_size(&self) -> u64 {
        self.logical_size.get()
    }

    /// Returns the free bytes tracked as reusable when the snapshot was taken.
    ///
    /// Includes tracked regions freed by committed edits and regions recovered from persisted
    /// managers on open. A fresh nonpersistent session does not recover holes from earlier
    /// sessions. Under [`FileSpaceStrategy::None`], the total is zero.
    /// On paged files, includes the reusable metadata and raw-data lists and excludes dead or
    /// unclassified space.
    ///
    /// Under [`FileSpaceStrategy::Aggr`] and [`FileSpaceStrategy::FsmAggr`], includes unused
    /// metadata and raw aggregate reservations, even when the spare is shorter than the
    /// free-section threshold. During persistent appends, the editor releases unused aggregate
    /// spare through manager publication and allocates exact extents.
    ///
    /// Under [`FileSpaceStrategy::FsmAggr`], the editor admits abandoned interior spare under the
    /// threshold and adjacency rules for freed extents. A shorter region is tracked only when it
    /// adjoins tracked free space. Under [`FileSpaceStrategy::Aggr`], the editor discards
    /// abandoned interior spare.
    ///
    /// The total does not guarantee that a particular write fits or predict its growth. A tracked
    /// range can be truncated away when a commit releases free space at the end of the file.
    ///
    /// # Reservations
    ///
    /// Includes unused aggregate spare held by the session. The editor excludes this spare from
    /// persisted managers, so this total can exceed the persisted section-byte total reported
    /// through `File::persisted_free_sections`. Provisional
    /// allocations are excluded from the session's reusable total before ownership publication
    /// removes them from the persisted managers.
    #[must_use]
    pub const fn reusable_free_bytes(&self) -> u64 {
        self.reusable_free_bytes.get()
    }
}

impl fmt::Debug for ReusableSpaceStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            logical_size,
            reusable_free_bytes,
        } = self;
        f.debug_struct("ReusableSpaceStats")
            .field("logical_size", &logical_size.get())
            .field("reusable_free_bytes", &reusable_free_bytes.get())
            .finish()
    }
}

/// Internal constructors of [`ReusableSpaceStats`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait ReusableSpaceStatsExt {
    /// Constructs a snapshot from a session's logical size and reusable free byte total.
    fn new(logical_size: ByteLength, reusable_free_bytes: ByteLength) -> Self;
}

impl ReusableSpaceStatsExt for ReusableSpaceStats {
    fn new(logical_size: ByteLength, reusable_free_bytes: ByteLength) -> Self {
        Self {
            logical_size,
            reusable_free_bytes,
        }
    }
}

/// The free sections recorded in a file's persisted managers.
///
/// `File::persisted_free_sections` returns this report
/// when persistence is configured, including when every manager is empty or undefined. Section
/// and manager addresses are relative to the HDF5 base address. [`sections`](Self::sections)
/// yields every section from the defined managers in ascending slot order, including managers
/// with an unknown role. [`manager_metadata_bytes`](Self::manager_metadata_bytes) measures the
/// file storage allocated to the managers themselves.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PersistedFreeSections {
    managers: Vec<FreeSpaceManagerSections>,
    manager_metadata_bytes: u64,
}

impl PersistedFreeSections {
    /// Returns the defined managers in ascending slot order.
    ///
    /// Includes defined managers with zero sections and omits undefined manager slots.
    #[must_use]
    pub fn managers(&self) -> &[FreeSpaceManagerSections] {
        &self.managers
    }

    /// Returns an iterator over every section across all defined managers.
    ///
    /// Visits managers in ascending slot order and each manager's sections in ascending address
    /// order, including managers with an unknown role.
    pub fn sections(&self) -> impl Iterator<Item = &FreeSection<RelativeAddress>> + Clone {
        self.managers
            .iter()
            .flat_map(|manager| manager.free_sections().iter())
    }

    /// Returns the total number of sections across all defined managers, including managers with an
    /// unknown role.
    #[must_use]
    pub fn section_count(&self) -> usize {
        self.managers
            .iter()
            .map(|manager| manager.free_sections().section_count())
            .sum()
    }

    /// Returns `true` if no defined manager records any free section.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.managers
            .iter()
            .all(|manager| manager.free_sections().is_empty())
    }

    /// Returns the sum of all section lengths in bytes across all defined managers.
    #[must_use]
    pub fn free_bytes(&self) -> u64 {
        self.managers
            .iter()
            .map(|manager| manager.free_sections().free_bytes())
            .sum()
    }

    /// Returns the file bytes allocated to persisted manager headers and section lists.
    ///
    /// This is the checked sum of [`FreeSpaceManagerSections::metadata_bytes`] for every
    /// defined manager, including managers with an unknown role. It includes unused section-list
    /// capacity and is zero when every manager slot is undefined.
    ///
    /// Excludes the free sections themselves, the File Space Info message and its object header,
    /// userblocks, dataset storage and other metadata, aggregate reservations, dead
    /// or unclassified storage, and trailing file slack. It measures persisted manager storage only.
    ///
    /// libhdf5's `H5Fget_info2` reports free-space-manager metadata for an open handle.
    /// `H5FS_size` can use an in-memory section-list size (`H5FS.c`, HDF5 1.14.6), so that
    /// statistic can differ from this allocation count.
    #[must_use]
    pub const fn manager_metadata_bytes(&self) -> u64 {
        self.manager_metadata_bytes
    }
}

/// Internal readers of [`PersistedFreeSections`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait PersistedFreeSectionsExt: Sized {
    /// Reads every defined manager and checks the combined sections and metadata allocations.
    ///
    /// Verifies header and section-list checksums.
    ///
    /// # Errors
    ///
    /// Returns [`FreeSectionsError::Overlap`] if free sections overlap within or across managers.
    /// Returns [`FreeSectionsError::Format`] for malformed or unsupported metadata, source read
    /// failures, duplicate manager addresses, overlapping metadata allocations, sections beyond
    /// the logical end of file, or arithmetic overflow.
    fn read(
        view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        stored_eof: u64,
        info: &FileSpaceInfo,
    ) -> Result<Self, FreeSectionsError>;
}

impl PersistedFreeSectionsExt for PersistedFreeSections {
    fn read(
        view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        stored_eof: u64,
        info: &FileSpaceInfo,
    ) -> Result<Self, FreeSectionsError> {
        Ok(
            PersistedManagerSet::read(view.reader(), view.format(), stored_eof, info)?
                .into_report(),
        )
    }
}

/// A complete parsed manager set with checked sections and metadata allocations.
///
/// Free sections are disjoint, and metadata allocations are checked separately for overlaps.
/// Sections have positive lengths and checked ends within the logical end of file. Metadata
/// allocations include unused section-list capacity and fit within both the logical end of
/// file and the source. Report addresses are base-relative, and allocation ranges are physical.
#[derive(Debug)]
pub struct PersistedManagerSet {
    report: PersistedFreeSections,
    allocations: Vec<FileRange>,
}

impl PersistedManagerSet {
    /// Reads all defined slots before returning the completed manager set.
    ///
    /// Verifies both checksums, decodes file-client records, and checks their combined geometry.
    /// Callers choose error conversions through the source implementation.
    ///
    /// # Errors
    ///
    /// Returns an error if a manager cannot be read or parsed, manager addresses repeat,
    /// sections or metadata allocations overlap, or an extent exceeds the logical end of file
    /// or the available source. An address, end, or byte total above [`u64::MAX`] is also an error.
    pub fn read<S: PersistedManagerSource + ?Sized>(
        source: &S,
        context: ImageFormat,
        stored_eof: u64,
        info: &FileSpaceInfo,
    ) -> Result<Self, S::Error> {
        let PersistedManagers {
            managers,
            free_bytes: _,
            manager_metadata_bytes,
            allocations,
        } = PersistedManagers::read_with(
            source,
            context,
            stored_eof,
            info,
            |manager| FreeSpaceManagerSections {
                slot: manager.slot,
                address: manager.address,
                role: manager.role.into(),
                free_sections: FreeSections::from_checked(manager.sections, manager.free_bytes),
                metadata_bytes: manager.metadata_bytes,
            },
            FreeSection::from_range,
            FreeSection::non_empty_range,
        )?;
        Ok(Self {
            report: PersistedFreeSections {
                managers,
                manager_metadata_bytes,
            },
            allocations,
        })
    }

    /// Returns the base-relative report and complete physical manager allocations.
    pub fn into_parts(self) -> (PersistedFreeSections, Vec<FileRange>) {
        let Self {
            report,
            allocations,
        } = self;
        (report, allocations)
    }

    fn into_report(self) -> PersistedFreeSections {
        let Self {
            report,
            allocations,
        } = self;
        drop(allocations);
        report
    }
}

/// The sections recorded in one defined File Space Info manager slot.
///
/// The slot and header address identify the manager recorded in the file. Its
/// [`role`](Self::role) describes the recognized manager category, which can differ from an
/// allocation-request type passed to the C library's `H5Fget_free_sections`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FreeSpaceManagerSections {
    slot: usize,
    address: RelativeAddress,
    role: FreeSpaceManagerRole,
    free_sections: FreeSections<RelativeAddress>,
    metadata_bytes: u64,
}

impl FreeSpaceManagerSections {
    /// Returns the zero-based index in the File Space Info manager-address array.
    ///
    /// Version 0 of the message stores six slots, and version 1 stores twelve, as defined in
    /// "The File Space Info Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
    #[must_use]
    pub const fn slot(&self) -> usize {
        self.slot
    }

    /// Returns the manager header address relative to the HDF5 base address.
    #[must_use]
    pub const fn address(&self) -> RelativeAddress {
        self.address
    }

    /// Returns the manager category recognized from the file strategy and recorded slot.
    #[must_use]
    pub const fn role(&self) -> FreeSpaceManagerRole {
        self.role
    }

    /// Returns this manager's sections in base-relative coordinates.
    #[must_use]
    pub const fn free_sections(&self) -> &FreeSections<RelativeAddress> {
        &self.free_sections
    }

    /// Returns the file bytes allocated to this manager's header and section list.
    ///
    /// Includes the width-dependent `FSHD` header size and the allocated `FSSE` section-list
    /// size, including unused capacity. A manager without a section-list allocation occupies
    /// its header size. The reader checks allocation bounds, overlaps, and arithmetic before
    /// constructing the report.
    ///
    /// The version 0 header and section list are defined in "Free-space Index" of the
    /// [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
    #[must_use]
    pub const fn metadata_bytes(&self) -> u64 {
        self.metadata_bytes
    }
}

/// A manager category recognized from the file strategy and recorded manager slot.
///
/// These categories describe persisted managers. Several allocation-request types can share
/// a manager, so a category does not identify every allocation type whose space it contains.
///
/// [`Display`](fmt::Display) formats each role as a lowercase hyphenated name (`fsm-aggr`,
/// `page-large-generic`, `page-small-metadata`, `page-small-raw-data`, or `unknown`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FreeSpaceManagerRole {
    /// A manager in one of the six slots used without pages under [`FileSpaceStrategy::FsmAggr`].
    FsmAggr,
    /// The generic manager for large sections under [`FileSpaceStrategy::Page`].
    ///
    /// This manager can contain space from both metadata and raw-data allocations.
    PageLargeGeneric,
    /// The manager for small metadata sections under [`FileSpaceStrategy::Page`].
    PageSmallMetadata,
    /// The manager for small raw-data sections under [`FileSpaceStrategy::Page`].
    PageSmallRawData,
    /// A slot whose role is unrecognized for the recorded strategy.
    ///
    /// The report retains the slot, header address, and sections.
    Unknown,
}

impl fmt::Display for FreeSpaceManagerRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::FsmAggr => "fsm-aggr",
            Self::PageLargeGeneric => "page-large-generic",
            Self::PageSmallMetadata => "page-small-metadata",
            Self::PageSmallRawData => "page-small-raw-data",
            Self::Unknown => "unknown",
        })
    }
}

impl From<PersistedManagerRole> for FreeSpaceManagerRole {
    fn from(role: PersistedManagerRole) -> Self {
        match role {
            PersistedManagerRole::FsmAggr => Self::FsmAggr,
            PersistedManagerRole::PageLargeGeneric => Self::PageLargeGeneric,
            PersistedManagerRole::PageSmallMetadata => Self::PageSmallMetadata,
            PersistedManagerRole::PageSmallRawData => Self::PageSmallRawData,
            PersistedManagerRole::Unknown => Self::Unknown,
        }
    }
}

/// Checked free sections in ascending address order, with their count and total length.
///
/// `File::reusable_free_sections` returns sections with
/// [`PhysicalAddress`] offsets for an editing session. [`PersistedFreeSections`] contains
/// base-relative [`RelativeAddress`] sections read from storage.
/// Sections are disjoint, and adjacent sections are permitted. The byte total is the checked
/// sum of the section lengths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FreeSections<A: Address> {
    sections: Vec<FreeSection<A>>,
    free_bytes: u64,
}

impl<A: Address> FreeSections<A> {
    const fn from_checked(sections: Vec<FreeSection<A>>, free_bytes: u64) -> Self {
        Self {
            sections,
            free_bytes,
        }
    }

    /// Returns the sections in ascending address order.
    #[must_use]
    pub fn sections(&self) -> &[FreeSection<A>] {
        &self.sections
    }

    /// Returns the number of sections.
    #[must_use]
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// Returns `true` if there are no sections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    /// Returns the sum of all section lengths in bytes.
    #[must_use]
    pub const fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// Returns an iterator over the sections in ascending address order.
    pub fn iter(&self) -> slice::Iter<'_, FreeSection<A>> {
        self.sections.iter()
    }
}

impl<'a, A: Address> IntoIterator for &'a FreeSections<A> {
    type Item = &'a FreeSection<A>;
    type IntoIter = slice::Iter<'a, FreeSection<A>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<A: Address> IntoIterator for FreeSections<A> {
    type Item = FreeSection<A>;
    type IntoIter = vec::IntoIter<FreeSection<A>>;

    fn into_iter(self) -> Self::IntoIter {
        self.sections.into_iter()
    }
}

/// Internal constructors of [`FreeSections`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait FreeSectionsExt<A: Address>: Sized {
    /// Sorts disjoint sections by address and computes their total length.
    ///
    /// # Errors
    ///
    /// Returns [`FreeSectionsError::Overlap`] if two sections overlap, including duplicates.
    /// Returns [`FreeSectionsError::Format`] with [`FormatError::OffsetOverflow`] if the sum of
    /// section lengths exceeds [`u64::MAX`].
    fn new(sections: Vec<FreeSection<A>>) -> Result<Self, FreeSectionsError>;
}

impl<A: Address> FreeSectionsExt<A> for FreeSections<A> {
    fn new(mut sections: Vec<FreeSection<A>>) -> Result<Self, FreeSectionsError> {
        let free_bytes = persisted_free_sections::sort_and_check_sections(
            &mut sections,
            FreeSection::non_empty_range,
        )?;
        Ok(Self {
            sections,
            free_bytes,
        })
    }
}

/// A free byte range with a positive length and a representable exclusive end address.
///
/// Persisted sections use [`RelativeAddress`], relative to the opened image's effective base.
/// Session-reusable sections use [`PhysicalAddress`], measured from the beginning of the source.
/// Both ends retain the address type of the section.
///
/// # Examples
///
/// Passing a relative address as a physical address is a type error:
///
/// ```compile_fail,E0308
/// use hdf5_pure_core::{PhysicalAddress, RelativeAddress};
/// use hdf5_pure_engine::FreeSection;
///
/// fn expects_physical(_: PhysicalAddress) {}
///
/// fn invalid(section: &FreeSection<RelativeAddress>) {
///     expects_physical(section.address());
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FreeSection<A: Address> {
    range: NonEmptyRange<A>,
}

impl<A: Address> FreeSection<A> {
    const fn from_range(range: NonEmptyRange<A>) -> Self {
        Self { range }
    }

    const fn non_empty_range(&self) -> NonEmptyRange<A> {
        self.range
    }

    /// Returns the start address in the section's coordinate system.
    #[must_use]
    pub const fn address(&self) -> A {
        self.range.start()
    }

    /// Returns the positive length in bytes.
    #[must_use]
    pub const fn length(&self) -> NonZeroU64 {
        self.range.length()
    }

    /// Returns the exclusive end address in the section's coordinate system.
    #[must_use]
    pub fn end_address(&self) -> A {
        self.range.end()
    }

    /// Returns the checked interval in the section's coordinate system.
    ///
    /// The interval has the section's positive length and the same start and end addresses.
    #[must_use]
    pub fn range(&self) -> AddressRange<A> {
        self.range.range()
    }
}

/// Internal constructors of [`FreeSection`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait FreeSectionExt<A: Address>: Sized {
    /// Constructs a section with a positive length and a representable exclusive end.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFreeSpaceManager`] if `length` is zero, or
    /// [`FormatError::OffsetOverflow`] if the end address exceeds [`u64::MAX`].
    fn new(address: A, length: u64) -> Result<Self, FormatError>;
}

impl<A: Address> FreeSectionExt<A> for FreeSection<A> {
    fn new(address: A, length: u64) -> Result<Self, FormatError> {
        Ok(Self::from_range(
            persisted_free_sections::check_free_section_range(address, length)?,
        ))
    }
}

const _: () = {
    assert!(mem::size_of::<FreeSection<RelativeAddress>>() == 16);
    assert!(mem::size_of::<FreeSection<PhysicalAddress>>() == 16);
    assert!(mem::size_of::<Option<FreeSection<RelativeAddress>>>() == 16);
    assert!(mem::size_of::<Option<FreeSection<PhysicalAddress>>>() == 16);
};

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use core::fmt::Debug;

    #[cfg(feature = "std")]
    use hdf5_pure_core::__private::FileSpaceInfoFields;
    #[cfg(feature = "std")]
    use hdf5_pure_core::BaseAddress;
    #[cfg(feature = "std")]
    use hdf5_pure_core::DecodedRelativeAddress;
    #[cfg(feature = "std")]
    use hdf5_pure_core::FileSpacePageSize;
    #[cfg(feature = "std")]
    use hdf5_pure_core::FileSpaceStrategy;
    #[cfg(feature = "std")]
    use hdf5_pure_format::__private as format;
    #[cfg(feature = "std")]
    use hdf5_pure_format::__private::FormatWidths;
    #[cfg(feature = "std")]
    use hdf5_pure_format::__private::FreeSection as StoredSection;
    #[cfg(feature = "std")]
    use hdf5_pure_format::__private::Narrow;
    #[cfg(feature = "std")]
    use hdf5_pure_metadata::__private::AddressMap;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::empty(0, 0, "ReusableSpaceStats { logical_size: 0, reusable_free_bytes: 0 }")]
    #[case::ordinary(
        8_192,
        128,
        "ReusableSpaceStats { logical_size: 8192, reusable_free_bytes: 128 }"
    )]
    #[case::maximum(
        u64::MAX,
        u64::MAX,
        concat!(
            "ReusableSpaceStats { logical_size: 18446744073709551615, ",
            "reusable_free_bytes: 18446744073709551615 }"
        )
    )]
    fn reusable_stats_keep_scalar_getters_and_debug(
        #[case] logical: u64,
        #[case] reusable: u64,
        #[case] expected: &str,
    ) {
        let stats = ReusableSpaceStats::new(ByteLength::new(logical), ByteLength::new(reusable));
        assert_eq!(stats.logical_size(), logical);
        assert_eq!(stats.reusable_free_bytes(), reusable);
        assert_eq!(format!("{stats:?}"), expected);
    }

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn section_lengths_and_ends_are_checked<A: Address + Debug>(#[case] address: fn(u64) -> A) {
        assert_eq!(
            FreeSection::new(address(10), 0).unwrap_err(),
            FormatError::InvalidFreeSpaceManager("a free section has zero length".into())
        );
        assert_eq!(
            FreeSection::new(address(u64::MAX), 1).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        );
        let section = FreeSection::new(address(u64::MAX - 1), 1).unwrap();
        assert_eq!(section.address(), address(u64::MAX - 1));
        assert_eq!(section.length().get(), 1);
    }

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn collection_totals_are_checked_before_overlaps<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
    ) {
        let sections = vec![
            FreeSection::new(address(0), u64::MAX).unwrap(),
            FreeSection::new(address(0), 1).unwrap(),
        ];
        assert_eq!(
            FreeSections::new(sections).unwrap_err(),
            FreeSectionsError::Format(FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            })
        );
    }

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn collections_sort_sections_and_permit_adjacency<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
    ) {
        let first = FreeSection::new(address(10), 20).unwrap();
        let second = FreeSection::new(address(30), 5).unwrap();
        let third = FreeSection::new(address(40), 2).unwrap();
        let report = FreeSections::new(vec![third, second, first]).unwrap();
        assert_eq!(report.sections(), &[first, second, third]);
        assert_eq!(report.section_count(), 3);
        assert!(!report.is_empty());
        assert_eq!(report.free_bytes(), 27);
        assert_eq!(
            report.iter().copied().collect::<Vec<_>>(),
            vec![first, second, third]
        );
        assert_eq!(
            (&report).into_iter().copied().collect::<Vec<_>>(),
            vec![first, second, third]
        );
        assert_eq!(
            report.into_iter().collect::<Vec<_>>(),
            vec![first, second, third]
        );
        let empty = FreeSections::<A>::new(Vec::new()).unwrap();
        assert_eq!(empty.sections(), &[]);
        assert_eq!(empty.section_count(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.free_bytes(), 0);
        assert_eq!(empty.iter().count(), 0);
        assert_eq!((&empty).into_iter().count(), 0);
        assert_eq!(empty.into_iter().count(), 0);
    }

    #[rstest]
    #[case::fsm_aggr(FreeSpaceManagerRole::FsmAggr, "fsm-aggr")]
    #[case::page_large_generic(FreeSpaceManagerRole::PageLargeGeneric, "page-large-generic")]
    #[case::page_small_metadata(FreeSpaceManagerRole::PageSmallMetadata, "page-small-metadata")]
    #[case::page_small_raw_data(FreeSpaceManagerRole::PageSmallRawData, "page-small-raw-data")]
    #[case::unknown(FreeSpaceManagerRole::Unknown, "unknown")]
    fn free_space_manager_role_display_formats_each_variant(
        #[case] role: FreeSpaceManagerRole,
        #[case] expected: &str,
    ) {
        assert_eq!(format!("{role}"), expected);
        assert_eq!(format!("{role:>20}"), format!("{expected:>20}"));
    }

    #[test]
    fn persisted_free_sections_combines_totals_and_iteration_across_managers() {
        let first = FreeSection::new(RelativeAddress::new(100), 20).unwrap();
        let second = FreeSection::new(RelativeAddress::new(200), 40).unwrap();
        let third = FreeSection::new(RelativeAddress::new(150), 10).unwrap();
        let report = PersistedFreeSections {
            managers: vec![
                FreeSpaceManagerSections {
                    slot: 0,
                    address: RelativeAddress::new(64),
                    role: FreeSpaceManagerRole::PageSmallMetadata,
                    free_sections: FreeSections::new(vec![first, second]).unwrap(),
                    metadata_bytes: 120,
                },
                FreeSpaceManagerSections {
                    slot: 2,
                    address: RelativeAddress::new(300),
                    role: FreeSpaceManagerRole::PageSmallRawData,
                    free_sections: FreeSections::new(Vec::new()).unwrap(),
                    metadata_bytes: 82,
                },
                FreeSpaceManagerSections {
                    slot: 6,
                    address: RelativeAddress::new(400),
                    role: FreeSpaceManagerRole::PageLargeGeneric,
                    free_sections: FreeSections::new(vec![third]).unwrap(),
                    metadata_bytes: 120,
                },
            ],
            manager_metadata_bytes: 322,
        };
        assert_eq!(report.free_bytes(), 70);
        assert_eq!(report.section_count(), 3);
        assert!(!report.is_empty());
        assert_eq!(
            report.sections().copied().collect::<Vec<_>>(),
            vec![first, second, third]
        );
        assert_eq!(
            report.free_bytes(),
            report
                .managers()
                .iter()
                .map(|manager| manager.free_sections().free_bytes())
                .sum::<u64>()
        );
        assert_eq!(
            report.section_count(),
            report
                .managers()
                .iter()
                .map(|manager| manager.free_sections().section_count())
                .sum::<usize>()
        );

        let empty = PersistedFreeSections {
            managers: vec![FreeSpaceManagerSections {
                slot: 0,
                address: RelativeAddress::new(64),
                role: FreeSpaceManagerRole::FsmAggr,
                free_sections: FreeSections::new(Vec::new()).unwrap(),
                metadata_bytes: 82,
            }],
            manager_metadata_bytes: 82,
        };
        assert_eq!(empty.free_bytes(), 0);
        assert_eq!(empty.section_count(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.sections().count(), 0);
    }

    #[rstest]
    #[case::stored_overlap(RelativeAddress::new, 20, 5)]
    #[case::stored_duplicate(RelativeAddress::new, 10, 20)]
    #[case::physical_overlap(PhysicalAddress::new, 20, 5)]
    #[case::physical_duplicate(PhysicalAddress::new, 10, 20)]
    fn collections_reject_overlaps<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
        #[case] start: u64,
        #[case] length: u64,
    ) {
        let first = FreeSection::new(address(10), 20).unwrap();
        let second = FreeSection::new(address(start), length).unwrap();
        assert_eq!(
            FreeSections::new(vec![second, first]).unwrap_err(),
            FreeSectionsError::Overlap {
                address: start,
                length,
                previous_address: 10,
                previous_length: 20,
            }
        );
    }

    #[test]
    fn section_accessors_preserve_address_types() {
        let stored = FreeSection::new(RelativeAddress::new(10), 20).unwrap();
        let stored_start: RelativeAddress = stored.address();
        let stored_end: RelativeAddress = stored.end_address();
        assert_eq!(
            (stored_start, stored.length().get(), stored_end),
            (RelativeAddress::new(10), 20, RelativeAddress::new(30))
        );
        let physical = FreeSection::new(PhysicalAddress::new(u64::MAX - 20), 20).unwrap();
        let physical_start: PhysicalAddress = physical.address();
        let physical_end: PhysicalAddress = physical.end_address();
        assert_eq!(
            (physical_start, physical.length().get(), physical_end),
            (
                PhysicalAddress::new(u64::MAX - 20),
                20,
                PhysicalAddress::new(u64::MAX)
            )
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::header(AcquisitionFailure::Header)]
    #[case::section_list(AcquisitionFailure::SectionList)]
    #[case::section_extent(AcquisitionFailure::Extent)]
    fn acquisition_preserves_causes_and_manager_context(#[case] failure: AcquisitionFailure) {
        use std::error::Error as StdError;
        use std::io;

        use crate::error::Error;

        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let (fail_at, address) = match failure {
            AcquisitionFailure::Header => (Some(64), 256),
            AcquisitionFailure::SectionList => (Some(146), 256),
            AcquisitionFailure::Extent => (None, 1000),
        };
        let (bytes, info) = manager_file(widths, 0, address, 32);
        let error = PersistedManagerSet::read(
            &Acquisition { bytes, fail_at },
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            1024,
            &info,
        )
        .unwrap_err();
        let Error::PersistedFreeSpace {
            manager_slot,
            header_address,
            section_list_address,
            section,
            source,
        } = &error
        else {
            panic!("{error:?}");
        };
        assert_eq!((*manager_slot, header_address.get()), (0, 64));
        assert_eq!(
            *section_list_address,
            (fail_at != Some(64)).then_some(RelativeAddress::new(146))
        );
        if matches!(failure, AcquisitionFailure::Extent) {
            assert_eq!(*section, Some((RelativeAddress::new(1000), 32)));
            let Error::Format(FormatError::InvalidFreeSpaceManager(reason)) = &**source else {
                panic!("{source:?}");
            };
            assert_eq!(
                reason,
                "the free section at 1000, 32 bytes long, exceeds the file allocation"
            );
        } else {
            assert_eq!(*section, None);
            let cause = error
                .source()
                .unwrap()
                .source()
                .unwrap()
                .downcast_ref::<io::Error>()
                .unwrap();
            assert_eq!(cause.kind(), io::ErrorKind::PermissionDenied);
            assert_eq!(cause.to_string(), "manager read denied");
        }
    }

    #[cfg(feature = "std")]
    enum AcquisitionFailure {
        Extent,
        Header,
        SectionList,
    }

    #[cfg(feature = "std")]
    struct Acquisition {
        bytes: Vec<u8>,
        fail_at: Option<u64>,
    }

    #[cfg(feature = "std")]
    impl PersistedManagerSource for Acquisition {
        type Error = crate::error::Error;
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }
        fn read(&self, range: FileRange) -> Result<Vec<u8>, Self::Error> {
            if Some(range.start().get()) == self.fail_at {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "manager read denied",
                )
                .into());
            }
            Ok(self
                .bytes
                .as_slice()
                .read_bytes(range.start(), range.length().to_usize()?)?)
        }
        fn contextual_error(context: ManagerLocation, error: Self::Error) -> Self::Error {
            crate::error::Error::PersistedFreeSpace {
                manager_slot: context.slot,
                header_address: context.header_address,
                section_list_address: context.section_list_address,
                section: context.section,
                source: Box::new(error),
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_invalid_later_manager_prevents_a_completed_set() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let (mut bytes, mut info) = manager_file(widths, 0, 256, 32);
        let (header, list) = format::serialize_free_space_manager(
            widths,
            &[StoredSection {
                addr: RelativeAddress::new(1000),
                size: 32,
            }],
            RelativeAddress::new(512),
            RelativeAddress::new(594),
            format::SECTION_CLASS_SIMPLE,
        )
        .unwrap();
        bytes[512..594].copy_from_slice(&header);
        bytes[594..594 + list.len()].copy_from_slice(&list);
        info.manager_addrs[7] = DecodedRelativeAddress::Defined(RelativeAddress::new(512));
        let error = PersistedManagerSet::read(
            &Acquisition {
                bytes,
                fail_at: None,
            },
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            1024,
            &info,
        )
        .unwrap_err();
        let crate::error::Error::PersistedFreeSpace {
            manager_slot,
            header_address,
            section_list_address,
            section,
            source,
        } = error
        else {
            panic!("{error:?}");
        };
        assert_eq!(
            (
                manager_slot,
                header_address.get(),
                section_list_address,
                section
            ),
            (
                7,
                512,
                Some(RelativeAddress::new(594)),
                Some((RelativeAddress::new(1000), 32))
            )
        );
        let crate::error::Error::Format(FormatError::InvalidFreeSpaceManager(reason)) = *source
        else {
            panic!("{source:?}");
        };
        assert_eq!(
            reason,
            "the free section at 1000, 32 bytes long, exceeds the file allocation"
        );
    }

    #[cfg(feature = "std")]
    fn manager_file(
        widths: FormatWidths,
        base: u64,
        address: u64,
        length: u64,
    ) -> (Vec<u8>, FileSpaceInfo) {
        let header_address = RelativeAddress::new(64);
        let list_address = RelativeAddress::new(64 + format::free_space_manager_header_len(widths));
        let (header, list) = if widths.offsets.get() == 8 && widths.lengths.get() == 8 {
            test_util::free_space::raw_manager_eight(
                header_address.get(),
                list_address.get(),
                &[(address, length)],
            )
        } else {
            format::serialize_free_space_manager(
                widths,
                &[StoredSection {
                    addr: RelativeAddress::new(address),
                    size: length,
                }],
                header_address,
                list_address,
                format::SECTION_CLASS_SIMPLE,
            )
            .unwrap()
        };
        let mut bytes = vec![0; usize::try_from(base + 1024).unwrap()];
        let at = usize::try_from(base + 64).unwrap();
        bytes[at..at + header.len()].copy_from_slice(&header);
        bytes[at + header.len()..at + header.len() + list.len()].copy_from_slice(&list);
        let mut manager_addrs =
            vec![DecodedRelativeAddress::Undefined; format::NUM_FILE_FSM_MANAGERS];
        manager_addrs[0] = DecodedRelativeAddress::Defined(header_address);
        let info = FileSpaceInfoFields {
            strategy: FileSpaceStrategy::FsmAggr,
            persist: true,
            threshold: 1,
            page_size: FileSpacePageSize::default(),
            page_end_meta_threshold: 0,
            eoa_pre_fsm: None,
            manager_addrs,
        }
        .build();
        (bytes, info)
    }
}

use alloc::vec::Vec;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FormatError;

use super::extent::Extent;
use super::paged::PagedSections;
use super::snapshot::AdmittedFreeSnapshot;

/// Identifies the free-space manager semantics the writer persists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ManagerKind {
    /// The generic manager of an unpaged `FSM_AGGR` file.
    Flat,
    /// The generic-large manager of a paged file.
    PagedLargeGeneric,
    /// The small metadata manager of a paged file.
    PagedSmallMetadata,
    /// The small raw-data manager of a paged file.
    PagedSmallRaw,
}

/// Holds the free regions assigned to one persistence manager.
#[derive(Debug)]
pub struct ManagerSections {
    kind: ManagerKind,
    sections: Vec<Extent>,
}

impl ManagerSections {
    /// Returns one flat manager when `sections` is non-empty.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn flat(sections: impl IntoIterator<Item = Extent>) -> Result<Vec<Self>, FormatError> {
        let iter = sections.into_iter();
        let mut collected = core_private::vec_with_exact_capacity(iter.size_hint().0)?;
        for extent in iter {
            core_private::push_vec(&mut collected, extent)?;
        }
        if collected.is_empty() {
            Ok(Vec::new())
        } else {
            core_private::vec_from_array([Self {
                kind: ManagerKind::Flat,
                sections: collected,
            }])
        }
    }

    /// Classifies PAGE sections into the managers this writer emits.
    ///
    /// Stores each aligned whole-page interior as one generic-large section. Partial edges remain
    /// within their pages in the typed small manager. Unclassified sections are stored unchanged
    /// in the generic-large manager.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn paged(
        sections: &PagedSections,
        page_size: FileSpacePageSize,
    ) -> Result<Vec<Self>, FormatError> {
        Self::paged_lists(
            sections.metadata(),
            sections.raw(),
            sections.unclassified(),
            page_size,
        )
    }

    /// Groups the snapshot's free regions by the manager that stores them.
    ///
    /// Uses the snapshot's page size and section classes for PAGE classification. Returns one generic
    /// manager for a nonempty flat snapshot, and no managers for disabled allocation.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::ByteLength;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{
    ///     AdmittedFreeSnapshot, Extent, FreeList, ManagerKind, ManagerSections,
    /// };
    ///
    /// let extent = Extent::new(RelativeAddress::new(100), ByteLength::new(32)).unwrap();
    /// let free = FreeList::from_sorted([extent])?;
    /// let managers = ManagerSections::from_snapshot(AdmittedFreeSnapshot::flat(&free))?;
    /// assert_eq!(managers.len(), 1);
    /// assert_eq!(managers[0].kind(), ManagerKind::Flat);
    /// assert_eq!(managers[0].sections(), [extent]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn from_snapshot(snapshot: AdmittedFreeSnapshot<'_>) -> Result<Vec<Self>, FormatError> {
        let (metadata, raw, unclassified) = snapshot.lists();
        match snapshot.page_size() {
            Some(page_size) => Self::paged_lists(metadata, raw, unclassified, page_size),
            None => Self::flat(metadata.iter().copied()),
        }
    }

    /// Extracts the sections for `kind` from `snapshot`, returning `None` if that manager is
    /// empty or absent.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn for_kind(
        snapshot: AdmittedFreeSnapshot<'_>,
        kind: ManagerKind,
    ) -> Result<Option<Self>, FormatError> {
        let (metadata, raw, unclassified) = snapshot.lists();
        match (snapshot.page_size(), kind) {
            (None, ManagerKind::Flat) => {
                if metadata.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(Self {
                        kind,
                        sections: core_private::copy_slice(metadata)?,
                    }))
                }
            }
            (Some(page_size), ManagerKind::PagedSmallMetadata) => {
                Self::paged_small_sections(metadata, page_size, kind)
            }
            (Some(page_size), ManagerKind::PagedSmallRaw) => {
                Self::paged_small_sections(raw, page_size, kind)
            }
            (Some(page_size), ManagerKind::PagedLargeGeneric) => {
                Self::paged_large_sections(metadata, raw, unclassified, page_size)
            }
            (
                None,
                ManagerKind::PagedSmallMetadata
                | ManagerKind::PagedSmallRaw
                | ManagerKind::PagedLargeGeneric,
            )
            | (Some(_), ManagerKind::Flat) => Ok(None),
        }
    }

    /// Returns the semantic kind of this manager.
    pub fn kind(&self) -> ManagerKind {
        self.kind
    }

    /// Returns the sections this manager should persist.
    pub fn sections(&self) -> &[Extent] {
        &self.sections
    }

    fn paged_small_sections(
        extents: &[Extent],
        page_size: FileSpacePageSize,
        kind: ManagerKind,
    ) -> Result<Option<Self>, FormatError> {
        let mut sections = Vec::new();
        for &extent in extents {
            for edge in PageParts::new(extent, page_size).edges() {
                core_private::push_vec(&mut sections, edge)?;
            }
        }
        Ok((!sections.is_empty()).then_some(Self { kind, sections }))
    }

    fn paged_large_sections(
        metadata_extents: &[Extent],
        raw_extents: &[Extent],
        unclassified: &[Extent],
        page_size: FileSpacePageSize,
    ) -> Result<Option<Self>, FormatError> {
        let mut sections = Vec::new();
        for &extent in metadata_extents.iter().chain(raw_extents) {
            if let Some(interior) = PageParts::new(extent, page_size).interior() {
                core_private::push_vec(&mut sections, interior)?;
            }
        }
        core_private::extend_vec_from_slice(&mut sections, unclassified)?;
        sections.sort_unstable_by_key(|extent| extent.start());
        debug_assert!(
            sections.windows(2).all(|w| w[0].start() < w[1].start()),
            "one address is free in more than one of the metadata, raw, and unclassified lists, \
             so they have stopped being disjoint"
        );
        Ok((!sections.is_empty()).then_some(Self {
            kind: ManagerKind::PagedLargeGeneric,
            sections,
        }))
    }

    fn paged_lists(
        metadata_extents: &[Extent],
        raw_extents: &[Extent],
        unclassified: &[Extent],
        page_size: FileSpacePageSize,
    ) -> Result<Vec<Self>, FormatError> {
        let mut metadata = Vec::new();
        let mut raw = Vec::new();
        let mut generic = Vec::new();
        Self::split_typed(metadata_extents, page_size, &mut metadata, &mut generic)?;
        Self::split_typed(raw_extents, page_size, &mut raw, &mut generic)?;
        core_private::extend_vec_from_slice(&mut generic, unclassified)?;
        generic.sort_unstable_by_key(|extent| extent.start());
        debug_assert!(
            generic.windows(2).all(|w| w[0].start() < w[1].start()),
            "one address is free in more than one of the metadata, raw, and unclassified lists, \
             so they have stopped being disjoint"
        );

        let mut managers = Vec::new();
        for (kind, sections) in [
            (ManagerKind::PagedSmallMetadata, metadata),
            (ManagerKind::PagedSmallRaw, raw),
            (ManagerKind::PagedLargeGeneric, generic),
        ] {
            if !sections.is_empty() {
                core_private::push_vec(&mut managers, Self { kind, sections })?;
            }
        }
        Ok(managers)
    }

    fn split_typed(
        sections: &[Extent],
        page_size: FileSpacePageSize,
        small: &mut Vec<Extent>,
        generic: &mut Vec<Extent>,
    ) -> Result<(), FormatError> {
        for &extent in sections {
            let PageParts {
                leading,
                interior,
                trailing,
            } = PageParts::new(extent, page_size);
            if let Some(leading) = leading {
                core_private::push_vec(small, leading)?;
            }
            if let Some(interior) = interior {
                core_private::push_vec(generic, interior)?;
            }
            if let Some(trailing) = trailing {
                core_private::push_vec(small, trailing)?;
            }
        }
        Ok(())
    }
}

/// Holds an extent's within-page edges and aligned whole-page interior.
///
/// The nonempty pieces are ordered, disjoint, and cover the original extent. Each edge is
/// contained in one page, and the interior is page aligned at both ends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageParts {
    leading: Option<Extent>,
    interior: Option<Extent>,
    trailing: Option<Extent>,
}

impl PageParts {
    /// Splits `extent` into at most two partial edges and one complete aligned interior.
    pub fn new(extent: Extent, page_size: FileSpacePageSize) -> Self {
        if let Some(interior) = extent.aligned_interior(ByteLength::new(page_size.get())) {
            return Self {
                leading: Extent::between(extent.start(), interior.start()),
                interior: Some(interior),
                trailing: Extent::between(interior.end(), extent.end()),
            };
        }
        let boundary = extent
            .start()
            .checked_add(page_size.get() - extent.start().get() % page_size.get())
            .unwrap_or(extent.end())
            .min(extent.end());
        Self {
            leading: Extent::between(extent.start(), boundary),
            interior: None,
            trailing: Extent::between(boundary, extent.end()),
        }
    }

    /// Returns the leading partial-page extent, if any.
    pub fn leading(self) -> Option<Extent> {
        self.leading
    }

    /// Returns the page-aligned whole-page interior, if any.
    pub fn interior(self) -> Option<Extent> {
        self.interior
    }

    /// Returns the trailing partial-page extent, if any.
    pub fn trailing(self) -> Option<Extent> {
        self.trailing
    }

    /// Returns the nonempty partial edges in stored-address order.
    pub fn edges(self) -> impl Iterator<Item = Extent> {
        let Self {
            leading,
            interior: _,
            trailing,
        } = self;
        [leading, trailing].into_iter().flatten()
    }

    /// Returns the number of nonempty pieces.
    pub(super) fn count(&self) -> usize {
        usize::from(self.leading.is_some())
            + usize::from(self.interior.is_some())
            + usize::from(self.trailing.is_some())
    }
}

/// Specifies the manager-tail lengths retained when releasing trailing free space.
pub const TRAILING_RESERVE_TAILS: u64 = 4;

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;

    use rstest::rstest;

    use super::*;
    use crate::paged::{PageType, PagedEdit};

    fn extent(addr: u64, len: u64) -> Extent {
        Extent::new(RelativeAddress::new(addr), ByteLength::new(len)).unwrap()
    }

    #[test]
    fn flat_sections_make_one_generic_manager() {
        let managers = ManagerSections::flat(vec![extent(100, 20), extent(500, 30)]).unwrap();
        assert_eq!(managers.len(), 1);
        assert_eq!(managers[0].kind(), ManagerKind::Flat);
        assert_eq!(managers[0].sections(), [extent(100, 20), extent(500, 30)]);
    }

    #[test]
    fn empty_flat_sections_make_no_manager() {
        assert!(ManagerSections::flat(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn paged_sections_keep_checked_extents_through_manager_classification() {
        let page_size = FileSpacePageSize::DEFAULT;
        let mut paged = PagedEdit::new(page_size);
        paged.seed(extent(3740, 4452), Some(PageType::Meta));
        paged.seed(extent(100, 200), Some(PageType::Meta));
        paged.seed(extent(9000, 200), Some(PageType::Raw));
        paged.seed(extent(13_000, 300), None);
        let sections = paged.sections().unwrap();
        assert_eq!(sections.metadata(), [extent(100, 200), extent(3740, 4452)]);
        assert_eq!(sections.raw(), [extent(9000, 200)]);
        assert_eq!(sections.unclassified(), [extent(13_000, 300)]);

        let managers = ManagerSections::paged(&sections, page_size).unwrap();
        assert_eq!(managers.len(), 3);
        assert_eq!(managers[0].kind(), ManagerKind::PagedSmallMetadata);
        assert_eq!(
            managers[0].sections(),
            [extent(100, 200), extent(3740, 356)]
        );
        assert_eq!(managers[1].kind(), ManagerKind::PagedSmallRaw);
        assert_eq!(managers[1].sections(), [extent(9000, 200)]);
        assert_eq!(managers[2].kind(), ManagerKind::PagedLargeGeneric);
        assert_eq!(
            managers[2].sections(),
            [extent(4096, 4096), extent(13_000, 300)]
        );
    }

    #[rstest]
    #[case::one_page(1)]
    #[case::three_pages(3)]
    #[case::many_pages(1 << 32)]
    fn paged_multi_page_runs_remain_one_generic_record(#[case] pages: u64) {
        let page_size = FileSpacePageSize::DEFAULT;
        let run = extent(0, pages * page_size.get());
        let mut paged = PagedEdit::new(page_size);
        paged.seed(run, Some(PageType::Raw));
        let sections = paged.sections().unwrap();

        let managers = ManagerSections::paged(&sections, page_size).unwrap();
        assert_eq!(managers.len(), 1);
        assert_eq!(managers[0].kind(), ManagerKind::PagedLargeGeneric);
        assert_eq!(managers[0].sections(), [run]);
    }

    #[rstest]
    #[case::aligned(4_096, 12_288, None, Some((4_096, 12_288)), None)]
    #[case::both_edges(4_000, 8_400, Some((4_000, 96)), Some((4_096, 8_192)), Some((12_288, 112)))]
    #[case::leading_edge(4_000, 8_288, Some((4_000, 96)), Some((4_096, 8_192)), None)]
    #[case::trailing_edge(4_096, 8_304, None, Some((4_096, 8_192)), Some((12_288, 112)))]
    #[case::one_partial_page(100, 100, Some((100, 100)), None, None)]
    #[case::aligned_partial_page(4_096, 100, Some((4_096, 100)), None, None)]
    #[case::crossing_partial_pages(4_000, 200, Some((4_000, 96)), None, Some((4_096, 104)))]
    #[case::last_partial_page(u64::MAX - 4_095, 4_095, Some((u64::MAX - 4_095, 4_095)), None, None)]
    #[case::last_two_partial_pages(u64::MAX - 4_100, 4_100, Some((u64::MAX - 4_100, 5)), None, Some((u64::MAX - 4_095, 4_095)))]
    fn page_parts_preserve_exact_ordered_coverage(
        #[case] start: u64,
        #[case] length: u64,
        #[case] leading: Option<(u64, u64)>,
        #[case] interior: Option<(u64, u64)>,
        #[case] trailing: Option<(u64, u64)>,
    ) {
        let original = extent(start, length);
        let parts = PageParts::new(original, FileSpacePageSize::DEFAULT);
        assert_eq!(
            parts.leading,
            leading.map(|(start, length)| extent(start, length))
        );
        assert_eq!(
            parts.interior,
            interior.map(|(start, length)| extent(start, length))
        );
        assert_eq!(
            parts.trailing,
            trailing.map(|(start, length)| extent(start, length))
        );
        let pieces: Vec<_> = [parts.leading, parts.interior, parts.trailing]
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(parts.count(), pieces.len());
        assert_eq!(pieces.first().unwrap().start(), original.start());
        assert_eq!(pieces.last().unwrap().end(), original.end());
        assert!(
            pieces
                .windows(2)
                .all(|pair| pair[0].end() == pair[1].start())
        );
        assert_eq!(
            pieces.iter().map(|piece| piece.len().get()).sum::<u64>(),
            length
        );
        for partial in [parts.leading, parts.trailing].into_iter().flatten() {
            assert_eq!(
                partial.start().get() / 4_096,
                (partial.end().get() - 1) / 4_096
            );
        }
    }

    #[rstest]
    #[case::metadata(PageType::Meta, ManagerKind::PagedSmallMetadata)]
    #[case::raw(PageType::Raw, ManagerKind::PagedSmallRaw)]
    fn typed_edges_remain_separate_from_the_generic_interior(
        #[case] ty: PageType,
        #[case] kind: ManagerKind,
    ) {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(4_000, 8_400), Some(ty));
        let managers = ManagerSections::from_snapshot(paged.admitted_snapshot()).unwrap();
        assert_eq!(managers.len(), 2);
        assert_eq!(managers[0].kind(), kind);
        assert_eq!(
            managers[0].sections(),
            [extent(4_000, 96), extent(12_288, 112)]
        );
        assert_eq!(managers[1].kind(), ManagerKind::PagedLargeGeneric);
        assert_eq!(managers[1].sections(), [extent(4_096, 8_192)]);
    }

    #[rstest]
    #[case::minimum(FileSpacePageSize::MIN)]
    #[case::non_power_of_two(FileSpacePageSize::try_from(1_000).unwrap())]
    #[case::default(FileSpacePageSize::DEFAULT)]
    #[case::maximum(FileSpacePageSize::MAX)]
    fn typed_extent_geometry_preserves_arbitrary_supported_page_sizes(
        #[case] page_size: FileSpacePageSize,
    ) {
        let page = page_size.get();
        let mut paged = PagedEdit::new(page_size);
        paged.seed(extent(page - 1, 3 * page + 2), Some(PageType::Raw));
        let managers = ManagerSections::from_snapshot(paged.admitted_snapshot()).unwrap();
        assert_eq!(managers.len(), 2);
        assert_eq!(managers[0].kind(), ManagerKind::PagedSmallRaw);
        assert_eq!(
            managers[0].sections(),
            [extent(page - 1, 1), extent(4 * page, 1)]
        );
        assert_eq!(managers[1].kind(), ManagerKind::PagedLargeGeneric);
        assert_eq!(managers[1].sections(), [extent(page, 3 * page)]);
    }

    #[test]
    fn generic_runs_preserve_live_gaps_and_unclassified_edges() {
        let mut paged = PagedEdit::new(FileSpacePageSize::DEFAULT);
        paged.seed(extent(0, 8_192), Some(PageType::Meta));
        paged.seed(extent(8_192, 200), None);
        paged.seed(extent(8_400, 100), None);
        paged.seed(extent(12_288, 8_192), Some(PageType::Raw));
        let managers = ManagerSections::from_snapshot(paged.admitted_snapshot()).unwrap();
        assert_eq!(managers.len(), 1);
        assert_eq!(managers[0].kind(), ManagerKind::PagedLargeGeneric);
        assert_eq!(
            managers[0].sections(),
            [
                extent(0, 8_192),
                extent(8_192, 200),
                extent(8_400, 100),
                extent(12_288, 8_192)
            ]
        );
    }

    #[test]
    fn for_kind_matches_from_snapshot_for_disabled_flat_and_paged_snapshots() {
        let all_kinds = [
            ManagerKind::Flat,
            ManagerKind::PagedSmallMetadata,
            ManagerKind::PagedSmallRaw,
            ManagerKind::PagedLargeGeneric,
        ];

        let disabled = AdmittedFreeSnapshot::disabled();
        assert!(ManagerSections::from_snapshot(disabled).unwrap().is_empty());
        for kind in all_kinds {
            assert!(ManagerSections::for_kind(disabled, kind).unwrap().is_none());
        }

        let empty_flat = crate::list::FreeList::new();
        let empty_flat_snapshot = AdmittedFreeSnapshot::flat(&empty_flat);
        assert!(
            ManagerSections::from_snapshot(empty_flat_snapshot)
                .unwrap()
                .is_empty()
        );
        for kind in all_kinds {
            assert!(
                ManagerSections::for_kind(empty_flat_snapshot, kind)
                    .unwrap()
                    .is_none()
            );
        }

        let flat_list =
            crate::list::FreeList::from_sorted([extent(100, 40), extent(500, 80)]).unwrap();
        let flat_snapshot = AdmittedFreeSnapshot::flat(&flat_list);
        assert_for_kind_matches_from_snapshot(flat_snapshot, &all_kinds);

        for page_size in [
            FileSpacePageSize::MIN,
            FileSpacePageSize::try_from(1_000).unwrap(),
            FileSpacePageSize::DEFAULT,
        ] {
            let page = page_size.get();
            let mut paged = PagedEdit::new(page_size);
            paged.seed(extent(100, 120), Some(PageType::Meta));
            paged.seed(extent(page - 50, page + 120), Some(PageType::Meta));
            paged.seed(extent(4 * page + 30, 80), Some(PageType::Raw));
            paged.seed(extent(6 * page - 20, 2 * page + 50), Some(PageType::Raw));
            paged.seed(extent(10 * page + 10, 90), None);
            paged.finish_seed().unwrap();
            assert_for_kind_matches_from_snapshot(paged.admitted_snapshot(), &all_kinds);

            let mut meta_only = PagedEdit::new(page_size);
            meta_only.seed(extent(100, 64), Some(PageType::Meta));
            meta_only.finish_seed().unwrap();
            assert_for_kind_matches_from_snapshot(meta_only.admitted_snapshot(), &all_kinds);
        }
    }

    fn assert_for_kind_matches_from_snapshot(
        snapshot: AdmittedFreeSnapshot<'_>,
        kinds: &[ManagerKind],
    ) {
        let from_snapshot: Vec<_> = ManagerSections::from_snapshot(snapshot)
            .unwrap()
            .into_iter()
            .map(|manager| (manager.kind(), manager.sections().to_vec()))
            .collect();
        let per_kind: Vec<_> = kinds
            .iter()
            .filter_map(|&kind| {
                let manager = ManagerSections::for_kind(snapshot, kind).unwrap()?;
                Some((manager.kind(), manager.sections().to_vec()))
            })
            .collect();
        assert_eq!(per_kind, from_snapshot);
    }
}

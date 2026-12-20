//! Allocation ownership and retirement through replacement publication.

use alloc::string::ToString;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
use hdf5_pure_space::__private::{Extent, FreeClass, PageType, ReturnedExtents};

use crate::error::FormatError;

/// A complete, nonempty chunk allocation captured from its index metadata.
///
/// The editor retains its physical range, stored-address extent, and raw-page class through the
/// replacement's publication. Reuse requires separate publication evidence.
#[derive(Debug)]
pub(crate) struct ChunkAllocation {
    range: FileRange,
    extent: Extent,
    class: FreeClass,
}

impl ChunkAllocation {
    /// Resolves the chunk record's address and retains its complete stored allocation.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the physical address or allocation end exceeds
    /// [`u64::MAX`], or [`FormatError::InvalidChunkGeometry`] if the allocation is empty.
    pub(crate) fn capture(addresses: AddressMap, chunk: &ChunkInfo) -> Result<Self, FormatError> {
        let range = FileRange::new(
            addresses.to_physical(chunk.address)?,
            chunk.chunk_size.get(),
        )?;
        let extent = Extent::new(chunk.address, ByteLength::new(range.length())).ok_or(
            FormatError::InvalidChunkGeometry("chunk allocation is empty"),
        )?;
        Ok(Self {
            range,
            extent,
            class: FreeClass::Page(PageType::Raw),
        })
    }

    /// Returns the complete physical range for ownership comparisons.
    pub(crate) fn range(&self) -> FileRange {
        self.range
    }

    /// Consumes allocation metadata into its stored-address extent and free-space class.
    pub(crate) fn into_extent(self) -> (Extent, FreeClass) {
        let Self {
            range: _,
            extent,
            class,
        } = self;
        (extent, class)
    }
}

/// Superseded chunk allocations associated with a replacement root.
///
/// The publisher consumes these allocations into pending free spans before root publication.
pub(super) struct RootRetirement {
    root: PhysicalAddress,
    chunks: Vec<ChunkAllocation>,
}

impl RootRetirement {
    /// Associates captured predecessor allocations with the replacement root.
    pub(super) fn new(root: PhysicalAddress, chunks: Vec<ChunkAllocation>) -> Self {
        Self { root, chunks }
    }

    /// Returns the replacement root associated with these predecessor allocations.
    pub(super) fn root(&self) -> PhysicalAddress {
        self.root
    }

    /// Consumes predecessor ownership into the associated root's pending free spans.
    ///
    /// Combines the chunk allocations with `spans`, excluding empty or overlapping ranges and
    /// ranges beyond `eof`. The publisher must preserve the prior ownership until root publication
    /// succeeds.
    pub(super) fn into_pending_frees(
        self,
        mut spans: Vec<(FileRange, FreeClass)>,
        eof: u64,
    ) -> PendingRootFrees {
        let Self { root, chunks } = self;
        spans.extend(chunks.into_iter().map(
            |ChunkAllocation {
                 range,
                 extent: _,
                 class,
             }| { (range, class) },
        ));
        super::retain_disjoint_in_bounds(&mut spans, eof);
        PendingRootFrees {
            root,
            batch: ProvenRetirementBatch { spans },
        }
    }
}

/// A replacement root and the physical spans awaiting its publication.
pub(super) struct PendingRootFrees {
    pub(super) root: PhysicalAddress,
    pub(super) batch: ProvenRetirementBatch,
}

/// Nonempty, disjoint physical allocations selected for retirement.
///
/// The editor proves ownership and eligibility for retirement before constructing the batch.
/// The editor retains each complete allocation length and class until threshold admission.
pub(super) struct ProvenRetirementBatch {
    spans: Vec<(FileRange, FreeClass)>,
}

impl ProvenRetirementBatch {
    /// Builds a new batch including complete `parents` allocations within `end`.
    ///
    /// The caller establishes ownership and retirement eligibility for added allocations. Sorts
    /// ranges by physical start and removes exact range/class duplicates, preserving adjacent
    /// allocation boundaries. The original batch remains unchanged on success or error.
    ///
    /// # Errors
    ///
    /// Returns [`RetirementMergeError::Empty`] for a zero-length allocation,
    /// [`RetirementMergeError::Bounds`] for an allocation beyond `end`,
    /// [`RetirementMergeError::Class`] for identical ranges with different classes, or
    /// [`RetirementMergeError::Overlap`] for distinct overlapping ranges.
    pub(super) fn including(
        &self,
        parents: &[(FileRange, FreeClass)],
        end: PhysicalAddress,
    ) -> Result<Self, RetirementMergeError> {
        let mut spans = self.spans.clone();
        spans.extend_from_slice(parents);
        for &(range, _) in &spans {
            if range.length() == 0 {
                return Err(RetirementMergeError::Empty(range.start()));
            }
            if range.end() > end {
                return Err(RetirementMergeError::Bounds { range, end });
            }
        }
        spans.sort_unstable_by_key(|(range, _)| range.start());
        let mut previous = None;
        for &(second, second_class) in &spans {
            let Some((first, first_class)) = previous.replace((second, second_class)) else {
                continue;
            };
            if first == second {
                if first_class != second_class {
                    return Err(RetirementMergeError::Class {
                        range: first,
                        first: first_class,
                        second: second_class,
                    });
                }
            } else if first.overlaps(second) {
                return Err(RetirementMergeError::Overlap { first, second });
            }
        }
        spans.dedup();
        Ok(Self { spans })
    }

    /// Borrows complete physical allocation ranges with their original free-space classes.
    ///
    /// Preserves each allocation boundary without conversion or coalescing.
    pub(super) fn entries(&self) -> &[(FileRange, FreeClass)] {
        &self.spans
    }

    /// Converts physical allocations to stored extents, preserving boundaries and classes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if an allocation starts below the effective base,
    /// or [`FormatError::Internal`] if a batch invariant is violated.
    pub(super) fn into_stored(self, addresses: AddressMap) -> Result<ReturnedExtents, FormatError> {
        let entries = self
            .spans
            .into_iter()
            .map(|(range, class)| {
                let start = addresses.to_stored(range.start())?;
                let extent =
                    Extent::new(start, ByteLength::new(range.length())).ok_or_else(|| {
                        FormatError::Internal(
                            "a proven retirement allocation is empty or overflowing".into(),
                        )
                    })?;
                Ok((extent, class))
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        ReturnedExtents::from_sorted(entries)
            .map_err(|error| FormatError::Internal(error.to_string()))
    }
}

/// An invalid complete-allocation boundary or class in a merged retirement batch.
#[derive(Debug, Eq, PartialEq)]
pub(super) enum RetirementMergeError {
    /// An allocation extends beyond the permitted physical end.
    Bounds {
        /// The complete allocation range.
        range: FileRange,
        /// The maximum permitted physical end.
        end: PhysicalAddress,
    },
    /// Identical allocation ranges have different free-space classes.
    Class {
        /// The range assigned conflicting classes.
        range: FileRange,
        /// One class assigned to the range.
        first: FreeClass,
        /// The other class assigned to the range.
        second: FreeClass,
    },
    /// An allocation has zero length at this physical address.
    Empty(PhysicalAddress),
    /// Distinct allocation ranges overlap.
    Overlap {
        /// The earlier range in the address-sorted scan.
        first: FileRange,
        /// The next overlapping range in the scan.
        second: FileRange,
    },
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use std::io::ErrorKind;
    use std::path::Path;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::DeflateLevel;
    use hdf5_pure_core::FileSpaceSettings;
    use hdf5_pure_core::FileSpaceStrategy;
    use hdf5_pure_core::MaxExtent;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::AccessMode;
    use hdf5_pure_metadata::__private::AddressMap;
    use hdf5_pure_metadata::__private::ObjectId;
    use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
    use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
    use hdf5_pure_metadata::__private::group::v2 as group_v2;
    use hdf5_pure_metadata::__private::superblock;
    use hdf5_pure_space::__private::{Extent, FreeClass, PageType};
    use rstest::rstest;
    use test_util::disk_log;
    use test_util_hdf5::file_space;

    use super::ChunkAllocation;
    use super::ProvenRetirementBatch;
    use super::RetirementMergeError;
    use super::RootRetirement;
    use crate::edit::dataset::MovingWrite;
    use crate::edit::test_util as edit_test_util;
    use crate::edit::{AppendTarget, WriteEngine};
    use crate::error::{Error, FormatError};
    use crate::image::WriteBuffering;
    use crate::object_path::{ObjectPath, ObjectPathBuf};
    use crate::source::{OriginalSource, SourceReader};
    use crate::{AppendBuilder, File, FileBuilder};

    #[rstest]
    #[case::adjacent(120, 20, FreeClass::Page(PageType::Raw), None)]
    #[case::duplicate(100, 20, FreeClass::Page(PageType::Meta), None)]
    #[case::empty(
        120,
        0,
        FreeClass::Page(PageType::Raw),
        Some(RetirementMergeError::Empty(PhysicalAddress::new(120)))
    )]
    #[case::bounds(190, 20, FreeClass::Page(PageType::Raw), Some(RetirementMergeError::Bounds { range: FileRange::new(PhysicalAddress::new(190), 20).unwrap(), end: PhysicalAddress::new(200) }))]
    #[case::overlap(110, 20, FreeClass::Page(PageType::Raw), Some(RetirementMergeError::Overlap { first: FileRange::new(PhysicalAddress::new(100), 20).unwrap(), second: FileRange::new(PhysicalAddress::new(110), 20).unwrap() }))]
    #[case::class(100, 20, FreeClass::Page(PageType::Raw), Some(RetirementMergeError::Class { range: FileRange::new(PhysicalAddress::new(100), 20).unwrap(), first: FreeClass::Page(PageType::Meta), second: FreeClass::Page(PageType::Raw) }))]
    fn additional_retirements_preserve_complete_disjoint_allocations(
        #[case] start: u64,
        #[case] length: u64,
        #[case] class: FreeClass,
        #[case] expected: Option<RetirementMergeError>,
    ) {
        let original = (
            FileRange::new(PhysicalAddress::new(100), 20).unwrap(),
            FreeClass::Page(PageType::Meta),
        );
        let batch = ProvenRetirementBatch {
            spans: vec![original],
        };
        let added = (
            FileRange::new(PhysicalAddress::new(start), length).unwrap(),
            class,
        );
        match (
            batch.including(&[added], PhysicalAddress::new(200)),
            expected,
        ) {
            (Ok(result), None) => {
                let expected = if added == original {
                    vec![original]
                } else {
                    vec![original, added]
                };
                assert_eq!(result.entries(), expected);
            }
            (Err(actual), Some(expected)) => assert_eq!(actual, expected),
            (Err(error), None) => panic!("unexpected merge error: {error:?}"),
            (Ok(_), Some(expected)) => panic!("expected merge error: {expected:?}"),
        }
        assert_eq!(batch.entries(), [original]);
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::userblock(512)]
    #[case::high_base(u64::from(u32::MAX) + 512)]
    fn retirement_conversion_preserves_complete_allocations(#[case] base: u64) {
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let spans = vec![
            (
                FileRange::new(PhysicalAddress::new(base + 120), 30).unwrap(),
                FreeClass::Page(PageType::Raw),
            ),
            (
                FileRange::new(PhysicalAddress::new(base + 100), 20).unwrap(),
                FreeClass::Page(PageType::Meta),
            ),
        ];
        let pending = RootRetirement::new(PhysicalAddress::new(base + 8), Vec::new())
            .into_pending_frees(spans, base + 150);
        assert_eq!(pending.root, PhysicalAddress::new(base + 8));
        let batch = pending.batch.into_stored(addresses).unwrap();
        assert_eq!(
            batch.entries(),
            [
                (
                    Extent::new(RelativeAddress::new(100), ByteLength::new(20)).unwrap(),
                    FreeClass::Page(PageType::Meta)
                ),
                (
                    Extent::new(RelativeAddress::new(120), ByteLength::new(30)).unwrap(),
                    FreeClass::Page(PageType::Raw)
                ),
            ]
        );
    }

    #[test]
    fn retirement_conversion_rejects_physical_addresses_below_the_base() {
        let addresses = AddressMap::from_effective_base(BaseAddress::new(512));
        let pending = RootRetirement::new(PhysicalAddress::new(520), Vec::new())
            .into_pending_frees(
                vec![(
                    FileRange::new(PhysicalAddress::new(511), 1).unwrap(),
                    FreeClass::Dead,
                )],
                600,
            );
        assert_eq!(
            pending.batch.into_stored(addresses).unwrap_err(),
            FormatError::AddressBelowBase {
                address: 511,
                base: 512
            }
        );
    }

    #[test]
    fn retirement_batch_retains_disjoint_nonempty_ranges_within_eof() {
        let pending = RootRetirement::new(PhysicalAddress::new(8), Vec::new()).into_pending_frees(
            vec![
                (
                    FileRange::new(PhysicalAddress::new(100), 20).unwrap(),
                    FreeClass::Dead,
                ),
                (
                    FileRange::new(PhysicalAddress::new(110), 20).unwrap(),
                    FreeClass::Dead,
                ),
                (
                    FileRange::new(PhysicalAddress::new(120), 0).unwrap(),
                    FreeClass::Dead,
                ),
                (
                    FileRange::new(PhysicalAddress::new(120), 20).unwrap(),
                    FreeClass::Page(PageType::Raw),
                ),
                (
                    FileRange::new(PhysicalAddress::new(140), 21).unwrap(),
                    FreeClass::Dead,
                ),
            ],
            160,
        );
        assert_eq!(
            pending
                .batch
                .into_stored(AddressMap::from_effective_base(BaseAddress::new(0)))
                .unwrap()
                .entries(),
            [
                (
                    Extent::new(RelativeAddress::new(100), ByteLength::new(20)).unwrap(),
                    FreeClass::Dead
                ),
                (
                    Extent::new(RelativeAddress::new(120), ByteLength::new(20)).unwrap(),
                    FreeClass::Page(PageType::Raw)
                ),
            ]
        );
    }

    #[rstest]
    #[case::unfiltered(512, 4096, 0)]
    #[case::filtered(0, 31, 0)]
    #[case::exempt_filtered_record(512, 4096, u32::MAX)]
    #[case::large(0, u64::from(u32::MAX) + 1, 0)]
    fn root_retirement_preserves_the_complete_raw_allocation(
        #[case] base: u64,
        #[case] stored_size: u64,
        #[case] filter_mask: u32,
    ) {
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let chunk = ChunkInfo {
            address: RelativeAddress::new(64),
            chunk_size: StoredChunkSize::v4(stored_size),
            filter_mask,
            offsets: vec![0],
        };
        let allocation = ChunkAllocation::capture(addresses, &chunk).unwrap();
        assert_eq!(allocation.range().start().get(), base + 64);
        assert_eq!(allocation.range().length(), stored_size);
        let root = PhysicalAddress::new(base + 8);
        let range = allocation.range();
        let retirement = RootRetirement::new(root, vec![allocation]);
        let pending = retirement.into_pending_frees(Vec::new(), base + 64 + stored_size);
        assert_eq!(pending.root, root);
        assert_eq!(
            pending.batch.spans,
            vec![(range, FreeClass::Page(PageType::Raw))]
        );
    }

    #[rstest]
    #[case::empty(64, 0, FormatError::InvalidChunkGeometry("chunk allocation is empty"))]
    #[case::overflow(u64::MAX - 7, 8, FormatError::OffsetOverflow { offset: u64::MAX - 7, length: 8 })]
    fn chunk_allocation_rejects_invalid_geometry(
        #[case] address: u64,
        #[case] size: u64,
        #[case] expected: FormatError,
    ) {
        let chunk = ChunkInfo {
            address: RelativeAddress::new(address),
            chunk_size: StoredChunkSize::v4(size),
            filter_mask: 0,
            offsets: vec![0],
        };
        let addresses = AddressMap::from_effective_base(BaseAddress::new(0));
        assert_eq!(
            ChunkAllocation::capture(addresses, &chunk).unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::unfiltered(false)]
    #[case::deflate(true)]
    fn staged_tail_retirement_preserves_storage_accounting(#[case] filtered: bool) {
        let path = test_util::temp::temp_path("staged-retirement.h5");
        create_partial_tail(&path, filtered, true);
        let mut engine = edit_test_util::open_engine(&path);
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[3]);
        engine
            .stage_dataset_append_pending(&ObjectPathBuf::parse("d"), append)
            .unwrap();
        engine.commit().unwrap();
        engine.storage_snapshot().assert_exact();
        engine.finalize_persist().unwrap();
        drop(engine);
        let engine = edit_test_util::open_engine(&path);
        engine.storage_snapshot().assert_exact();
        drop(engine);
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            vec![0, 1, 2, 3]
        );
    }

    #[rstest]
    #[case::payload(false)]
    #[case::root(true)]
    fn failed_staged_tail_publication_keeps_the_predecessor_unavailable(
        #[case] root: bool,
        #[values(false, true)] persistent: bool,
    ) {
        let path = test_util::temp::temp_path("failed-retirement.h5");
        create_partial_tail(&path, false, persistent);
        let mut engine = if root {
            WriteEngine::open_torn_writes(&path, 0..48).unwrap()
        } else {
            edit_test_util::open_engine(&path)
        };
        engine
            .set_write_buffering(WriteBuffering::Unbuffered)
            .unwrap();
        let dataset_path = ObjectPathBuf::parse("d");
        let address = group_v2::resolve_path_any(
            engine.opened_source().physical_view(),
            AccessMode::ReadWrite,
            engine.superblock(),
            &ObjectPath::parse("d"),
        )
        .unwrap();
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[3]);
        let write = WriteEngine::prepare_append(
            &engine.opened_source(),
            ObjectId::new(PhysicalAddress::new(address)),
            &append,
            engine.widths(),
        )
        .unwrap();
        let MovingWrite::AppendedChunks {
            old_tail_allocation: Some(allocation),
            ..
        } = write
        else {
            panic!("expected a partial tail replacement");
        };
        let predecessor = allocation.range();
        engine
            .stage_dataset_append_pending(&dataset_path, append)
            .unwrap();
        if !root {
            disk_log::fail_write_after(0, 0);
        }
        let error = engine.commit().unwrap_err();
        let error = if root {
            let Error::CommitInterrupted { source } = error else {
                panic!("expected CommitInterrupted after superblock write failure, got {error:?}");
            };
            let Error::Io(error) = *source else {
                panic!("expected inner Error::Io, got {source:?}");
            };
            error
        } else {
            let Error::Io(error) = error else {
                panic!("expected the injected write error, got {error:?}");
            };
            error
        };
        assert_eq!(error.kind(), ErrorKind::Other);
        assert_eq!(
            error.to_string(),
            if root {
                "simulated device write failure"
            } else {
                "injected disk write failure"
            }
        );
        assert_eq!(engine.publication.attempted(), root);
        let published = superblock::read(&SourceReader::new(&engine.image())).unwrap();
        let published_dataset = group_v2::resolve_path_any(
            engine.opened_source().physical_view(),
            AccessMode::ReadWrite,
            &published.superblock,
            &ObjectPath::parse("d"),
        )
        .unwrap();
        let mut protected = vec![predecessor];
        protected.extend(
            engine
                .chunked_storage_spans(ObjectId::new(PhysicalAddress::new(published_dataset)))
                .unwrap()
                .into_iter()
                .map(|(range, _)| range),
        );
        protected.extend(
            engine
                .oh_chunk_spans(PhysicalAddress::new(published_dataset))
                .unwrap(),
        );
        protected.extend(
            engine
                .oh_chunk_spans(
                    engine
                        .address_map()
                        .to_physical(published.superblock.root_group_address())
                        .unwrap(),
                )
                .unwrap(),
        );
        for range in engine.reusable_ranges() {
            let range = range.unwrap();
            for &protected in &protected {
                assert!(!range.overlaps(protected));
            }
        }
        drop(engine);
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            vec![0, 1, 2]
        );
    }

    #[rstest]
    #[case::flat(FileSpaceStrategy::FsmAggr)]
    #[case::page(FileSpaceStrategy::Page)]
    fn reused_tail_replacements_persist_ownership_without_growing_eof(
        #[case] strategy: FileSpaceStrategy,
    ) {
        let path = test_util::temp::temp_path("reused.h5");
        create_reuse_source(&path, strategy);
        let mut engine = edit_test_util::open_engine(&path);
        engine.delete(&ObjectPathBuf::parse("spare")).unwrap();
        engine.commit().unwrap();
        append_one(&mut engine, 3);
        let eof = engine.image.len();
        append_one(&mut engine, 4);
        assert_eq!(engine.image.len(), eof);
        assert!(engine.fsm_dirty);
        engine.storage_snapshot().assert_exact();
        engine.commit().unwrap();
        assert!(!engine.fsm_dirty);
        engine.finalize_persist().unwrap();
        drop(engine);
        let engine = edit_test_util::open_engine(&path);
        engine.storage_snapshot().assert_exact();
        drop(engine);
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            [0, 1, 2, 3, 4]
        );
    }

    #[rstest]
    #[case::first_write(0, 0)]
    #[case::second_write(1, 0)]
    #[case::torn_second_write(1, 17)]
    fn failed_manager_cleanup_retains_confirmed_retirements(
        #[case] completed: usize,
        #[case] prefix: usize,
    ) {
        let path = test_util::temp::temp_path("cleanup.h5");
        create_reuse_source(&path, FileSpaceStrategy::FsmAggr);
        let file = File::open(&path).unwrap();
        let predecessor = file.dataset("d").unwrap().chunks().unwrap().remove(0);
        drop(file);
        let mut engine = edit_test_util::open_engine(&path);
        engine.delete(&ObjectPathBuf::parse("spare")).unwrap();
        engine.commit().unwrap();
        append_one(&mut engine, 3);
        let before = engine.reusable_free_sections().unwrap();
        assert!(engine.fsm_dirty);
        disk_log::fail_write_after(completed, prefix);
        let error = engine.finalize_persist().unwrap_err();
        let Error::Io(error) = error else {
            panic!("expected the injected write failure, got {error:?}");
        };
        assert_eq!(error.kind(), ErrorKind::Other);
        assert_eq!(error.to_string(), "injected disk write failure");
        assert!(engine.fsm_dirty);
        let retained = engine.reusable_free_sections().unwrap();
        assert!(
            retained
                .sections()
                .iter()
                .any(
                    |section| section.address().get() <= predecessor.address().get()
                        && predecessor.address().get() + predecessor.storage_size()
                            <= section.end_address().get()
                )
        );
        if completed == 0 {
            assert_eq!(retained, before);
        }
        if completed == 0 {
            engine.finalize_persist().unwrap();
        } else {
            let issued = engine.disk_bytes().unwrap();
            assert!(matches!(
                engine.finalize_persist(),
                Err(Error::AllocationPublicationUncertain)
            ));
            assert_eq!(engine.disk_bytes().unwrap(), issued);
        }
        assert_eq!(engine.fsm_dirty, completed != 0);
        if completed == 0 {
            drop(engine);
            let engine = edit_test_util::open_engine(&path);
            engine.storage_snapshot().assert_exact();
        } else {
            assert!(engine.publication.attempted());
            assert_eq!(engine.reusable_free_sections().unwrap(), retained);
            let ownership = engine.storage_snapshot();
            for &(start, len) in &ownership.reusable_free_space {
                for &(live, size) in ownership
                    .live_raw_space
                    .iter()
                    .chain(&ownership.live_metadata_space)
                {
                    assert!(start + len <= live || live + size <= start);
                }
            }
        }
    }

    #[test]
    fn nonpersistent_tail_retirement_is_reused_during_the_session() {
        let path = test_util::temp::temp_path("nonpersistent.h5");
        create_partial_tail(&path, false, false);
        let mut engine = edit_test_util::open_engine(&path);
        append_one(&mut engine, 3);
        let eof = engine.image.len();
        append_one(&mut engine, 4);
        assert_eq!(engine.image.len(), eof);
        assert!(!engine.fsm_dirty);
        assert!(engine.space.reusable_bytes().unwrap() >= ByteLength::new(2048));
        engine.finalize_persist().unwrap();
        drop(engine);
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read::<i32>().unwrap(),
            [0, 1, 2, 3, 4]
        );
    }

    fn append_one(engine: &mut WriteEngine, value: i32) {
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[value]);
        engine
            .append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d")), &append)
            .unwrap();
    }

    fn create_reuse_source(path: &Path, strategy: FileSpaceStrategy) {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true)
        }));
        builder
            .create_dataset("d")
            .with_data::<i32>(&[0, 1, 2])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[512]);
        builder
            .create_dataset("spare")
            .with_data::<u8>(&vec![0; 131_072]);
        builder.create_dataset("ceiling").with_data::<i32>(&[99]);
        builder.write(path).unwrap();
    }

    fn create_partial_tail(path: &Path, filtered: bool, persistent: bool) {
        let mut builder = FileBuilder::new();
        builder
            .with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(persistent));
        let dataset = builder.create_dataset("d");
        dataset
            .with_data::<i32>(&[0, 1, 2])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[512]);
        if filtered {
            dataset.with_deflate(DeflateLevel::Six);
        }
        builder.write(path).unwrap();
    }
}

use alloc::boxed::Box;
use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{DecodedRelativeAddress, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    AccessMode, AttributeCreationOrderIndex, AttributeInfoMessage, ChunkRecord, ChunkedLayoutFlags,
    FormatWidths, LayoutVersion, MessageFlags, OwnedLinkTarget, SymbolTableEntry, write,
};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
use hdf5_pure_metadata::__private::group::v1::{self as group_v1, LocatedSymbolTableEntry};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::{AllocationClass, FreeClass, PageType};

#[cfg(test)]
pub(in crate::edit) use self::creations::ReferenceTarget;
use self::creations::{
    ChildLink, CopyId, CopyPayloads, CreationPlanInputs, DatasetPayloads, PlannedCopy,
    PlannedCreations, PlannedGroupSpec, PlannedLink, ResolvedDatasetCommittedTargets,
    StagedChildLink,
};
use self::deletions::PlannedDeletions;
use super::fixed_header::{FixedHeaderPhaseOne, FixedHeaderSwitches, LiveWrite, SwitchStage};
use crate::chunked_write::ChunkedLayout;
use crate::dataset_request::ValueOverwrite;
use crate::edit::attributes::{self, AttrEdits, AttrOp, EditedAttrs};
use crate::edit::committed_datatypes::{AttrOwner, CommittedDatatypeRegistry};
use crate::edit::copy::{self, CopyTree, SharedCopyMode};
use crate::edit::dataset::{
    self, AppendHeaderInspection, AppendIndex, ChunkedAppendEncoder, ChunkedOverwrite,
    OverwriteBytes, OverwriteHeaderInspection, OverwriteLayout,
};
use crate::edit::group::{
    self, ConvertedSymbolTableGroup, GroupInfo, LinkCreationOrder, LinkPatches, PreparedLinkRecord,
};
use crate::edit::group_links;
use crate::edit::object_header::fixed_v1::{
    PreparedV1ObjectRevision, V1ObjectRevisionPlan, V1ObjectRevisionSpec,
};
use crate::edit::object_header::fixed_v2::{
    ChunkZeroRetention, PreparedV2HeaderUpdate, V2HeaderUpdatePlan,
};
use crate::edit::object_header::fixed_v2_counts::{
    PreparedV2ObjectRevision, V2ObjectRevisionPlan, V2ObjectRevisionSpec, V2ReferenceCountError,
};
use crate::edit::object_header::{self, ObjectHeaderChunks, OhRegion, TimestampUpdate};
use crate::edit::reclaim;
use crate::edit::staging::{
    StagedCopy, StagedCrossCopy, StagedDataset, StagedEdits, StagedFixedPayloads,
};
use crate::edit::{
    AppendBuilder, REFERENCE_INTO_RECLAIMED_SPACE, REFERENCE_TO_A_MOVED_OBJECT, UNDEF, WriteEngine,
};
use crate::error::{Error, FormatError};
use crate::object_path::{ObjectPathBuf, PathComponentBuf};
use crate::source::{OpenedSource, OriginalSource as _, Source as _};

#[cfg(test)]
pub(in crate::edit) mod creations;
#[cfg(not(test))]
mod creations;
#[cfg(test)]
pub(in crate::edit) mod deletions;
#[cfg(not(test))]
mod deletions;
mod replacement;

pub(in crate::edit) struct OverwritePayloads {
    writes: Vec<(ObjectPathBuf, ValueOverwrite)>,
}

impl OverwritePayloads {
    pub(super) fn new(writes: Vec<(ObjectPathBuf, ValueOverwrite)>) -> Self {
        Self { writes }
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "`take` consumes the ID, so its payload is taken once"
    )]
    pub(in crate::edit) fn take(&mut self, id: OverwriteId) -> OverwriteBytes {
        let (_, values) = &mut self.writes[id.index];
        let (raw, staging) = values.take_payload();
        OverwriteBytes::new(raw, staging)
    }
}

pub(in crate::edit) struct OverwriteId {
    index: usize,
}

impl OverwriteId {
    pub(super) const fn new(index: usize) -> Self {
        Self { index }
    }
}

pub(in crate::edit) struct InvalidatedAddresses {
    pub(in crate::edit) removed: Vec<FileRange>,
    pub(in crate::edit) moved: Vec<PhysicalAddress>,
    pub(in crate::edit) base: AddressMap,
}

impl InvalidatedAddresses {
    pub(in crate::edit) fn is_empty(&self) -> bool {
        self.removed.is_empty() && self.moved.is_empty()
    }

    pub(in crate::edit) fn refusal(&self, stored: RelativeAddress) -> Option<&'static str> {
        if stored.get() == 0 || stored.get() == UNDEF {
            return None;
        }
        let abs = self.base.to_physical(stored).ok()?;
        if self
            .removed
            .iter()
            .any(|range| range.start() <= abs && abs < range.end())
        {
            return Some(REFERENCE_INTO_RECLAIMED_SPACE);
        }
        if self.moved.contains(&abs) {
            return Some(REFERENCE_TO_A_MOVED_OBJECT);
        }
        None
    }
}

pub(super) struct FixedHeaderEditPlan {
    timestamp_update: TimestampUpdate,
    invalidates_heap_provenance: bool,
    retired_vl_addresses: Vec<PhysicalAddress>,
    scratch_pad_clears: Vec<ScratchPadClear>,
    creations: PlannedCreations,
    same_file_copies: Vec<CopyTree>,
    non_group_objects: Vec<PlannedObjectUpdate>,
    existing_groups: Vec<PlannedExistingGroup>,
    dying_spans: Vec<(FileRange, FreeClass)>,
}

enum ScratchPadClear {
    SingleSector(LiveWrite),
    Split {
        cache_type: LiveWrite,
        payload: LiveWrite,
    },
}

impl ScratchPadClear {
    fn from_tail_bytes(
        tail_range: FileRange,
        tail_bytes: &[u8],
    ) -> Result<Option<Self>, FormatError> {
        if tail_bytes.len() != SymbolTableEntry::TAIL_LEN {
            return Err(FormatError::Internal(
                "symbol-table entry tail slice does not match its 24-byte length".into(),
            ));
        }
        let cache_type =
            u32::from_le_bytes([tail_bytes[0], tail_bytes[1], tail_bytes[2], tail_bytes[3]]);
        let mut scratch_pad = [0u8; SymbolTableEntry::SCRATCH_PAD_LEN];
        scratch_pad.copy_from_slice(&tail_bytes[SymbolTableEntry::SCRATCH_PAD_OFFSET_IN_TAIL..]);
        Self::from_fields(tail_range, cache_type, scratch_pad)
    }

    fn from_fields(
        tail_range: FileRange,
        cache_type: u32,
        scratch_pad: [u8; SymbolTableEntry::SCRATCH_PAD_LEN],
    ) -> Result<Option<Self>, FormatError> {
        if cache_type == 0 && scratch_pad == [0u8; SymbolTableEntry::SCRATCH_PAD_LEN] {
            return Ok(None);
        }
        if tail_range.within_single_physical_sector() {
            return Ok(Some(Self::SingleSector(LiveWrite::new(
                tail_range.start(),
                vec![0u8; SymbolTableEntry::TAIL_LEN],
            )?)));
        }
        let payload_start = tail_range
            .start()
            .checked_add(SymbolTableEntry::SCRATCH_PAD_OFFSET_IN_TAIL as u64)?;
        Ok(Some(Self::Split {
            cache_type: LiveWrite::new(
                tail_range.start(),
                vec![0u8; SymbolTableEntry::CACHE_TYPE_LEN],
            )?,
            payload: LiveWrite::new(payload_start, vec![0u8; SymbolTableEntry::SCRATCH_PAD_LEN])?,
        }))
    }

    fn extend_switches(self, switches: &mut FixedHeaderSwitches) {
        match self {
            Self::SingleSector(write) => {
                switches.scratch_pad_cache_type_clears.push(write);
            }
            Self::Split {
                cache_type,
                payload,
            } => {
                switches.scratch_pad_cache_type_clears.push(cache_type);
                switches.scratch_pad_payload_clears.push(payload);
            }
        }
    }
}

#[derive(Default)]
struct StagedObjectOps<'a> {
    paths: BTreeSet<ObjectPathBuf>,
    attr_ops: Vec<&'a AttrOp>,
    dataset_ops: Vec<StagedDatasetOp<'a>>,
    increment: u32,
    decrement: u32,
    cached_chunks: Option<ObjectHeaderChunks>,
}

#[derive(Default)]
struct StagedGroupOps<'a> {
    paths: BTreeSet<ObjectPathBuf>,
    attr_ops: Vec<&'a AttrOp>,
    deleted_leaves: Vec<(ObjectPathBuf, PathComponentBuf)>,
    has_unreplaced_deletes: bool,
    added_links: Vec<StagedChildLink<'a>>,
    repoints: Vec<(PathComponentBuf, ObjectPathBuf)>,
    increment: u32,
    decrement: u32,
    cached_chunks: Option<ObjectHeaderChunks>,
    cached_group: Option<GroupInfo>,
    cached_symbol_table_storage: Option<Vec<FileRange>>,
}

impl StagedGroupOps<'_> {
    fn has_link_changes(&self) -> bool {
        !self.deleted_leaves.is_empty() || !self.added_links.is_empty() || !self.repoints.is_empty()
    }

    fn switch_stage(&self) -> SwitchStage {
        if self.has_unreplaced_deletes {
            SwitchStage::Unlink
        } else {
            SwitchStage::ObjectAndLink
        }
    }

    fn max_path_len(&self) -> usize {
        self.paths.iter().map(ObjectPathBuf::len).max().unwrap_or(0)
    }
}

enum StagedDatasetOp<'a> {
    Append {
        id: AppendId,
        builder: &'a AppendBuilder,
        order: u64,
    },
    Write {
        id: OverwriteId,
        values: &'a ValueOverwrite,
        order: u64,
    },
}

impl StagedDatasetOp<'_> {
    fn order(&self) -> u64 {
        match *self {
            Self::Append { order, .. } | Self::Write { order, .. } => order,
        }
    }
}

#[derive(Clone, Copy)]
struct AppendId {
    index: usize,
}

impl AppendId {
    const fn new(index: usize) -> Self {
        Self { index }
    }
}

struct AppendPayloads {
    appends: Vec<AppendBuilder>,
}

impl AppendPayloads {
    fn new(appends: Vec<AppendBuilder>) -> Self {
        Self { appends }
    }

    fn take_raw(&mut self, id: AppendId) -> Vec<u8> {
        core::mem::take(self.appends[id.index].raw_mut())
    }

    fn take_concatenated(&mut self, ids: &[AppendId]) -> Vec<u8> {
        let mut iter = ids.iter().copied();
        let Some(first) = iter.next() else {
            return Vec::new();
        };
        let mut raw = self.take_raw(first);
        let extra: usize = ids[1..]
            .iter()
            .map(|id| self.appends[id.index].raw().len())
            .sum();
        raw.reserve(extra);
        for id in iter {
            let part = self.take_raw(id);
            raw.extend_from_slice(&part);
        }
        raw
    }
}

struct BaseOverwriteSource {
    source: OverwriteId,
    deferred: bool,
}

struct PlannedChunkedAppend {
    encoder: ChunkedAppendEncoder,
    index: AppendIndex,
    chunk_dims_u32: Vec<u32>,
    flags: ChunkedLayoutFlags,
    element_size: NonZeroUsize,
    raw_size: u64,
    has_filters: bool,
    new_dataspace_body: Option<Vec<u8>>,
    base_write: Option<BaseOverwriteSource>,
    append_ids: Vec<AppendId>,
    kept_chunks: Vec<ChunkRecord>,
    partial_tail: Option<ChunkInfo>,
    current_dim: u64,
    new_dim: u64,
    old_storage_spans: Vec<(FileRange, FreeClass)>,
}

struct PlannedChunkedWrite {
    overwrite: ChunkedOverwrite,
    pipeline_message: Option<Vec<u8>>,
    source: OverwriteId,
    deferred: bool,
    old_chunk_spans: Vec<(FileRange, FreeClass)>,
}

enum PreparedHeaderRevision {
    V1(PreparedV1ObjectRevision),
    V2Multi(PreparedV2ObjectRevision),
    V2Single {
        stage: SwitchStage,
        prepared: PreparedV2HeaderUpdate,
    },
}

impl PreparedHeaderRevision {
    fn plan(
        chunks: &ObjectHeaderChunks,
        region: &OhRegion,
        stage: SwitchStage,
        increment: u32,
        decrement: u32,
        retention: ChunkZeroRetention,
        timestamp_update: TimestampUpdate,
    ) -> Result<Option<Self>, Error> {
        match chunks {
            ObjectHeaderChunks::V1(v1_chunks) => {
                let spec = match stage {
                    SwitchStage::ObjectAndLink => V1ObjectRevisionSpec::default()
                        .with_increment(increment)
                        .with_stage_3b(region.clone())
                        .with_decrement(decrement),
                    SwitchStage::Unlink => V1ObjectRevisionSpec::default()
                        .with_increment(increment)
                        .with_stage_3c(region.clone())
                        .with_decrement(decrement),
                    SwitchStage::ReferenceCountIncrement | SwitchStage::ReferenceCountDecrement => {
                        return Err(FormatError::Internal(
                            "a header revision was planned for a reference-count stage".into(),
                        )
                        .into());
                    }
                };
                match V1ObjectRevisionPlan::plan(
                    v1_chunks.clone(),
                    region.widths(),
                    spec,
                    retention,
                )? {
                    V1ObjectRevisionPlan::Ready(revision) => Ok(Some(Self::V1(revision))),
                    V1ObjectRevisionPlan::UndersizedFirstBlock { .. } => Ok(None),
                }
            }
            ObjectHeaderChunks::V2(v2_chunks) => {
                if increment == 0 && decrement == 0 {
                    return match V2HeaderUpdatePlan::plan(
                        v2_chunks,
                        region,
                        retention,
                        timestamp_update,
                    )? {
                        V2HeaderUpdatePlan::Ready(prepared) => {
                            Ok(Some(Self::V2Single { stage, prepared }))
                        }
                        V2HeaderUpdatePlan::UndersizedFirstBlock { .. } => Ok(None),
                    };
                }
                let spec = match stage {
                    SwitchStage::ObjectAndLink => V2ObjectRevisionSpec::default()
                        .with_increment(increment)
                        .with_stage_3b(region.clone())
                        .with_decrement(decrement),
                    SwitchStage::Unlink => V2ObjectRevisionSpec::default()
                        .with_increment(increment)
                        .with_stage_3c(region.clone())
                        .with_decrement(decrement),
                    SwitchStage::ReferenceCountIncrement | SwitchStage::ReferenceCountDecrement => {
                        return Err(FormatError::Internal(
                            "a header revision was planned for a reference-count stage".into(),
                        )
                        .into());
                    }
                };
                match V2ObjectRevisionPlan::plan(
                    v2_chunks.clone(),
                    region.widths(),
                    spec,
                    retention,
                    timestamp_update,
                )? {
                    V2ObjectRevisionPlan::Ready(revision) => Ok(Some(Self::V2Multi(revision))),
                    V2ObjectRevisionPlan::UndersizedFirstBlock { .. } => Ok(None),
                }
            }
        }
    }

    fn plan_count_only(
        chunks: &ObjectHeaderChunks,
        widths: FormatWidths,
        increment: u32,
        decrement: u32,
        retention: ChunkZeroRetention,
        timestamp_update: TimestampUpdate,
    ) -> Result<Option<Self>, Error> {
        match chunks {
            ObjectHeaderChunks::V1(v1_chunks) => match V1ObjectRevisionPlan::plan(
                v1_chunks.clone(),
                widths,
                V1ObjectRevisionSpec::default()
                    .with_increment(increment)
                    .with_decrement(decrement),
                retention,
            )? {
                V1ObjectRevisionPlan::Ready(revision) => Ok(Some(Self::V1(revision))),
                V1ObjectRevisionPlan::UndersizedFirstBlock { .. } => Ok(None),
            },
            ObjectHeaderChunks::V2(v2_chunks) => match V2ObjectRevisionPlan::plan(
                v2_chunks.clone(),
                widths,
                V2ObjectRevisionSpec::default()
                    .with_increment(increment)
                    .with_decrement(decrement),
                retention,
                timestamp_update,
            )? {
                V2ObjectRevisionPlan::Ready(revision) => Ok(Some(Self::V2Multi(revision))),
                V2ObjectRevisionPlan::UndersizedFirstBlock { .. } => Ok(None),
            },
        }
    }

    fn extend_superseded_header_spans(&self, out: &mut Vec<FileRange>) {
        match self {
            Self::V1(revision) => out.extend(revision.superseded_header_spans()),
            Self::V2Single {
                prepared: PreparedV2HeaderUpdate::ContinuationSwitch(plan),
                ..
            } => {
                out.extend(plan.superseded_continuations().iter().copied());
                out.extend(plan.reclaimed_tail());
            }
            Self::V2Single { .. } => {}
            Self::V2Multi(revision) => out.extend(revision.superseded_header_spans()),
        }
    }

    fn write_phase_one(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
        switches: &mut FixedHeaderSwitches,
    ) -> Result<(), Error> {
        match self {
            Self::V1(revision) => revision.write_phase_one(phase_one, switches),
            Self::V2Single { stage, prepared } => {
                prepared
                    .write_phase_one(phase_one)?
                    .extend_switches(stage, switches);
                Ok(())
            }
            Self::V2Multi(revision) => revision.write_phase_one(phase_one, switches),
        }
    }
}

enum PlannedObjectUpdate {
    DataOnly {
        write: ContiguousInPlaceWrite,
        decrement_revision: Option<PreparedHeaderRevision>,
    },
    NeedsPlacement(Box<NeedsPlacementUpdate>),
    ReadyHeader {
        revision: PreparedHeaderRevision,
        contiguous_write: Option<ContiguousInPlaceWrite>,
        old_dense_spans: Vec<(FileRange, FreeClass)>,
    },
    RelocateReady(Box<RelocateReadyObject>),
}

struct RelocateReadyObject {
    old_addr: PhysicalAddress,
    path: ObjectPathBuf,
    region: OhRegion,
    old_header_spans: Vec<FileRange>,
    contiguous_write: Option<ContiguousInPlaceWrite>,
    old_dense_spans: Vec<(FileRange, FreeClass)>,
}

struct NeedsPlacementUpdate {
    header_addr: PhysicalAddress,
    chunks: ObjectHeaderChunks,
    base_region: OhRegion,
    attrs: Option<EditedAttrs>,
    ensure_attr_info: bool,
    write: DeferredHeaderWrite,
    retention: ChunkZeroRetention,
    increment: u32,
    decrement: u32,
    relocate_path: Option<ObjectPathBuf>,
    old_dense_spans: Vec<(FileRange, FreeClass)>,
}

#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::large_enum_variant,
        reason = "boxing FixedReady would add an allocation to single-sector Option A group commits"
    )
)]
enum PlannedExistingGroup {
    FixedPlacement(Box<ExistingGroupPlacement>),
    FixedReady {
        revision: PreparedHeaderRevision,
        old_storage_spans: Vec<(FileRange, FreeClass)>,
    },
    RelocateNonRoot {
        path: ObjectPathBuf,
        placement: Box<ExistingGroupPlacement>,
    },
    RelocateRoot {
        placement: Box<ExistingGroupPlacement>,
    },
}

struct ExistingGroupPlacement {
    chunks: ObjectHeaderChunks,
    region: OhRegion,
    switch_stage: SwitchStage,
    additions: Vec<PlannedLink>,
    repoints: Vec<(PathComponentBuf, ObjectPathBuf)>,
    link_order: Option<LinkCreationOrder>,
    dense_links: bool,
    attrs: Option<EditedAttrs>,
    ensure_attr_info: bool,
    increment: u32,
    decrement: u32,
    old_storage_spans: Vec<(FileRange, FreeClass)>,
}

struct FinalizedExistingGroup {
    chunks: ObjectHeaderChunks,
    region: OhRegion,
    switch_stage: SwitchStage,
    increment: u32,
    decrement: u32,
    old_storage_spans: Vec<(FileRange, FreeClass)>,
}

struct ContiguousInPlaceWrite {
    header_addr: PhysicalAddress,
    data_addr: PhysicalAddress,
    size: u64,
    source: OverwriteId,
    deferred: bool,
}

enum PlannedDatasetWrite<'a> {
    Chunked {
        write: Box<PlannedChunkedWrite>,
        placeholder: Box<ChunkedLayout<'static>>,
    },
    ChunkedAppend {
        append: Box<PlannedChunkedAppend>,
        placeholder: Box<ChunkedLayout<'static>>,
    },
    CompactDeferred {
        source: OverwriteId,
        dry_run_raw: &'a [u8],
    },
    CompactReady(&'a [u8]),
    ContiguousAllocate {
        version: LayoutVersion,
        source: OverwriteId,
        raw_len: u64,
        old_extent: Option<FileRange>,
    },
    ContiguousInPlace(ContiguousInPlaceWrite),
    None,
}

enum DeferredHeaderWrite {
    Chunked(Box<PlannedChunkedWrite>),
    ChunkedAppend(Box<PlannedChunkedAppend>),
    CompactDeferred {
        source: OverwriteId,
    },
    ContiguousAllocate {
        version: LayoutVersion,
        source: OverwriteId,
        old_extent: Option<FileRange>,
    },
    ContiguousInPlace(ContiguousInPlaceWrite),
    None,
}

enum DryRunLayout<'a> {
    Chunked(Box<ChunkedLayout<'static>>),
    ChunkedAppend {
        new_dataspace_body: Option<Vec<u8>>,
        placeholder: Box<ChunkedLayout<'static>>,
    },
    Compact(&'a [u8]),
    Contiguous {
        version: LayoutVersion,
        raw_len: u64,
    },
}

struct PreplannedAttrEdits {
    edits: AttrEdits,
    existing_attr_spans: Option<Vec<(FileRange, FreeClass)>>,
}

struct GroupedStagedOps<'a> {
    new_groups: BTreeMap<ObjectPathBuf, PlannedGroupSpec>,
    new_group_attrs: BTreeMap<ObjectPathBuf, Vec<&'a AttrOp>>,
    same_file_copies: Vec<CopyTree>,
    planned_copies: Vec<PlannedCopy>,
    stage_3a_increments: BTreeMap<PhysicalAddress, u32>,
    add_targets: Vec<ObjectPathBuf>,
    write_targets: BTreeSet<ObjectPathBuf>,
    existing_groups: BTreeMap<PhysicalAddress, StagedGroupOps<'a>>,
    existing_non_groups: BTreeMap<PhysicalAddress, StagedObjectOps<'a>>,
    path_addresses: BTreeMap<ObjectPathBuf, PhysicalAddress>,
}

impl WriteEngine {
    pub(super) fn plan_fixed_header_edits(&self) -> Result<FixedHeaderEditPlan, Error> {
        self.check_libver_admits(
            self.staged.datasets().iter().map(|staged| &staged.dataset),
            self.staged
                .committed_datatypes()
                .iter()
                .map(|staged| &staged.datatype),
        )?;

        let widths = self.context.widths();
        let base = self.context.address_map();
        let opened = self.opened_source();
        let root_addr = base.to_physical(self.context.superblock().root_group_address())?;
        let timestamp_update = TimestampUpdate::resolved_now();
        let invalidates_heap_provenance =
            !self.vl_overwrite_heaps.is_empty() && self.staged.shares_heap_references();

        let GroupedStagedOps {
            new_groups,
            new_group_attrs,
            same_file_copies,
            planned_copies,
            mut stage_3a_increments,
            add_targets,
            write_targets,
            mut existing_groups,
            mut existing_non_groups,
            mut path_addresses,
        } = self.group_fixed_header_ops(&opened)?;

        let mut committed_registry = CommittedDatatypeRegistry::new(
            &opened,
            self.context.superblock(),
            widths,
            &self.staged,
        );

        let mut dataset_committed_targets: BTreeMap<usize, ResolvedDatasetCommittedTargets> =
            BTreeMap::new();
        for (index, staged) in self.staged.datasets().iter().enumerate() {
            let fd = &staged.dataset;
            if fd.dt_target().is_none() && fd.attr_targets().is_empty() {
                continue;
            }
            let dataset_path = staged.parent.join(&fd.name);
            let dt_location = match fd.dt_target() {
                Some(target) => {
                    let resolved = committed_registry.resolve(target, &fd.dt, || {
                        format!("dataset {:?}", dataset_path.to_string())
                    })?;
                    committed_registry.register_use(&resolved.use_ref)?;
                    Some(resolved.into_target()?)
                }
                None => None,
            };
            let mut attr_locations = Vec::with_capacity(fd.attr_targets().len());
            for &(attr_index, ref target) in fd.attr_targets() {
                let attr = fd.attrs.get(attr_index).ok_or_else(|| {
                    FormatError::Internal(
                        "a staged dataset committed-datatype attribute index is out of bounds"
                            .into(),
                    )
                })?;
                let resolved = committed_registry.resolve(target, &attr.datatype, || {
                    AttrOwner::Dataset(&dataset_path).mismatch_user(&attr.name)
                })?;
                committed_registry.register_use(&resolved.use_ref)?;
                attr_locations.push((attr_index, resolved.into_target()?));
            }
            dataset_committed_targets.insert(
                index,
                ResolvedDatasetCommittedTargets {
                    dt_location,
                    attr_locations,
                },
            );
        }

        let mut preplanned_new_group_attrs: BTreeMap<ObjectPathBuf, (OhRegion, EditedAttrs)> =
            BTreeMap::new();
        for (path, ops) in &new_group_attrs {
            let staged_group = new_groups.get(path).ok_or_else(|| {
                FormatError::Internal("new group attributes have no staged group spec".into())
            })?;
            let region = group::fresh_group_region_with_properties(
                widths,
                staged_group.link_phase_change,
                staged_group.link_creation_order,
            )?;
            let edits = attributes::plan_attr_ops_with_committed(
                &opened,
                &region,
                ops,
                self.libver_target,
                &mut committed_registry,
                AttrOwner::Group(path),
            )?;
            debug_assert!(
                edits.released_committed_datatypes.is_empty(),
                "a newly staged group has no pre-commit committed-datatype attributes"
            );
            preplanned_new_group_attrs.insert(path.clone(), (edits.region, edits.attrs));
        }

        let mut initial_decrement_targets: Vec<PhysicalAddress> = Vec::new();
        let mut preplanned_attrs: BTreeMap<PhysicalAddress, PreplannedAttrEdits> = BTreeMap::new();
        let root_path = ObjectPathBuf::root();

        for (&addr, group_ops) in &mut existing_groups {
            if group_ops.attr_ops.is_empty() {
                continue;
            }
            let chunks = match group_ops.cached_chunks.take() {
                Some(chunks) => chunks,
                None => self.read_fixed_header_chunks(addr)?,
            };
            let raw_region = chunks.to_region(widths)?;
            let header_spans = chunks.spans();
            let existing_attr_spans =
                self.dense_attribute_storage_spans(&raw_region, &header_spans);
            let owner_path = group_ops.paths.iter().next().unwrap_or(&root_path);
            let mut edits = attributes::plan_attr_ops_with_committed(
                &opened,
                &raw_region,
                &group_ops.attr_ops,
                self.libver_target,
                &mut committed_registry,
                AttrOwner::Group(owner_path),
            )?;
            for rel_addr in edits.released_committed_datatypes.drain(..) {
                initial_decrement_targets.push(base.to_physical(rel_addr)?);
            }
            group_ops.cached_chunks = Some(chunks);
            preplanned_attrs.insert(
                addr,
                PreplannedAttrEdits {
                    edits,
                    existing_attr_spans,
                },
            );
        }

        for (&addr, non_group_ops) in &mut existing_non_groups {
            if non_group_ops.attr_ops.is_empty() {
                continue;
            }
            let chunks = match non_group_ops.cached_chunks.take() {
                Some(chunks) => chunks,
                None => self.read_fixed_header_chunks(addr)?,
            };
            let raw_region = chunks.to_region(widths)?;
            let header_spans = chunks.spans();
            let existing_attr_spans =
                self.dense_attribute_storage_spans(&raw_region, &header_spans);
            let owner_path = non_group_ops.paths.iter().next().unwrap_or(&root_path);
            let owner = if non_group_ops.dataset_ops.is_empty() && chunks.describes_group()? {
                AttrOwner::Group(owner_path)
            } else {
                AttrOwner::Dataset(owner_path)
            };
            let mut edits = attributes::plan_attr_ops_with_committed(
                &opened,
                &raw_region,
                &non_group_ops.attr_ops,
                self.libver_target,
                &mut committed_registry,
                owner,
            )?;
            for rel_addr in edits.released_committed_datatypes.drain(..) {
                initial_decrement_targets.push(base.to_physical(rel_addr)?);
            }
            non_group_ops.cached_chunks = Some(chunks);
            preplanned_attrs.insert(
                addr,
                PreplannedAttrEdits {
                    edits,
                    existing_attr_spans,
                },
            );
        }

        committed_registry.merge_increments(&mut stage_3a_increments)?;

        let mut removed = Vec::new();
        let mut relocated_and_dying_addresses = Vec::new();
        let mut edited_fixed_addresses = Vec::new();
        let mut dying_spans = Vec::new();
        let mut retired_vl_addresses: Vec<PhysicalAddress> = Vec::new();

        if !self.staged.deletes().is_empty() {
            for (&group_addr, group_ops) in &mut existing_groups {
                if group_ops.deleted_leaves.is_empty() {
                    continue;
                }
                let chunks = match group_ops.cached_chunks.take() {
                    Some(chunks) => chunks,
                    None => self.read_fixed_header_chunks(group_addr)?,
                };
                let raw_region = match preplanned_attrs.get(&group_addr) {
                    Some(preplanned) => preplanned.edits.region.clone(),
                    None => chunks.to_region(widths)?,
                };
                let (region, links, symbol_table_storage) = if chunks.has_symbol_table()? {
                    require_single_link_for_symbol_table_conversion(
                        &chunks,
                        &group_ops.paths,
                        group_ops.increment,
                        group_ops.decrement,
                    )?;
                    let ConvertedSymbolTableGroup {
                        info: GroupInfo { region, links },
                        storage_ranges,
                    } = self.convert_symbol_table_region(&raw_region)?;
                    (region, links, Some(storage_ranges))
                } else {
                    let mut region = raw_region;
                    let links = group_links::inspect(&opened, widths, &region)?;
                    group::ensure_group_info(&mut region)?;
                    (region, links, None)
                };
                let mut seen_leaves: BTreeSet<&str> = BTreeSet::new();
                for (deleted_path, leaf) in &group_ops.deleted_leaves {
                    if !seen_leaves.insert(leaf.as_str()) {
                        return Err(Error::EditUnsupported(
                            "overlapping deletions in one commit\n\
                             HINT: delete the common parent only",
                        ));
                    }
                    let Some(link) = links
                        .links()
                        .iter()
                        .find(|entry| entry.name() == leaf.as_str().as_bytes())
                    else {
                        return Err(FormatError::PathNotFound(deleted_path.to_string()).into());
                    };
                    if let OwnedLinkTarget::Hard {
                        object_header_address,
                    } = link.target()
                    {
                        initial_decrement_targets.push(base.to_physical(*object_header_address)?);
                    }
                }
                group_ops.cached_chunks = Some(chunks);
                group_ops.cached_group = Some(GroupInfo { region, links });
                group_ops.cached_symbol_table_storage = symbol_table_storage;
            }
        }

        if !initial_decrement_targets.is_empty() {
            let PlannedDeletions {
                dying_objects,
                dying_spans: mut dying_spans_for_deletes,
                surviving_decrements,
            } = deletions::plan_deleted_subtrees(
                self,
                root_addr,
                &initial_decrement_targets,
                &stage_3a_increments,
                |addr| {
                    existing_groups.contains_key(&addr)
                        || existing_non_groups.contains_key(&addr)
                        || stage_3a_increments.contains_key(&addr)
                },
                |addr| {
                    existing_groups
                        .get(&addr)
                        .and_then(|ops| ops.cached_chunks.as_ref())
                        .or_else(|| {
                            existing_non_groups
                                .get(&addr)
                                .and_then(|ops| ops.cached_chunks.as_ref())
                        })
                },
            )?;

            if !invalidates_heap_provenance
                && !self.vl_overwrite_heaps.is_empty()
                && !dying_objects.is_empty()
            {
                for &addr in &dying_objects {
                    if let Some(ranges) = self.vl_overwrite_heaps.get(&addr) {
                        retired_vl_addresses.push(addr);
                        dying_spans_for_deletes.extend(
                            ranges
                                .iter()
                                .map(|&range| (range, FreeClass::Page(PageType::Raw))),
                        );
                    }
                }
            }

            removed.extend(dying_spans_for_deletes.iter().map(|&(range, _)| range));
            relocated_and_dying_addresses.extend(dying_objects);
            dying_spans.extend(dying_spans_for_deletes);

            for (target_addr, decrement, chunks) in surviving_decrements {
                if let Some(group_ops) = existing_groups.get_mut(&target_addr) {
                    group_ops.decrement =
                        group_ops.decrement.checked_add(decrement).ok_or_else(|| {
                            FormatError::Internal(
                                "merged group reference count decrement overflowed u32".into(),
                            )
                        })?;
                    if group_ops.cached_chunks.is_none() {
                        group_ops.cached_chunks = Some(chunks);
                    }
                } else if let Some(non_group_ops) = existing_non_groups.get_mut(&target_addr) {
                    non_group_ops.decrement = non_group_ops
                        .decrement
                        .checked_add(decrement)
                        .ok_or_else(|| {
                            FormatError::Internal(
                                "merged object reference count decrement overflowed u32".into(),
                            )
                        })?;
                    if non_group_ops.cached_chunks.is_none() {
                        non_group_ops.cached_chunks = Some(chunks);
                    }
                } else if chunks.describes_group()? {
                    let group_ops = existing_groups.entry(target_addr).or_default();
                    group_ops.decrement =
                        group_ops.decrement.checked_add(decrement).ok_or_else(|| {
                            FormatError::Internal(
                                "merged group reference count decrement overflowed u32".into(),
                            )
                        })?;
                    group_ops.cached_chunks = Some(chunks);
                } else {
                    let entry = existing_non_groups.entry(target_addr).or_default();
                    entry.decrement = entry.decrement.checked_add(decrement).ok_or_else(|| {
                        FormatError::Internal(
                            "merged object reference count decrement overflowed u32".into(),
                        )
                    })?;
                    entry.cached_chunks = Some(chunks);
                }
            }
        }

        for (target_addr, increment) in stage_3a_increments {
            if let Some(group_ops) = existing_groups.get_mut(&target_addr) {
                add_reference_increment(&mut group_ops.increment, increment)?;
            } else if let Some(non_group_ops) = existing_non_groups.get_mut(&target_addr) {
                add_reference_increment(&mut non_group_ops.increment, increment)?;
            } else {
                let chunks = self.read_fixed_header_chunks(target_addr)?;
                if chunks.describes_group()? {
                    let group_ops = existing_groups.entry(target_addr).or_default();
                    add_reference_increment(&mut group_ops.increment, increment)?;
                    group_ops.cached_chunks = Some(chunks);
                } else {
                    let entry = existing_non_groups.entry(target_addr).or_default();
                    add_reference_increment(&mut entry.increment, increment)?;
                    entry.cached_chunks = Some(chunks);
                }
            }
        }

        let mut modified_existing_paths: BTreeSet<ObjectPathBuf> = BTreeSet::new();
        let mut non_group_objects = Vec::with_capacity(existing_non_groups.len());
        let mut superseded_heaps: Vec<FileRange> = Vec::new();
        let mut relocation_state = GroupRelocationState::default();

        for (addr, mut ops) in existing_non_groups {
            let chunks = match ops.cached_chunks.take() {
                Some(chunks) => chunks,
                None => self.read_fixed_header_chunks(addr)?,
            };
            if ops.dataset_ops.is_empty() && chunks.describes_group()? {
                let group_ops = existing_groups.entry(addr).or_default();
                group_ops.paths.extend(ops.paths);
                group_ops.attr_ops.extend(ops.attr_ops);
                add_reference_increment(&mut group_ops.increment, ops.increment)?;
                group_ops.decrement =
                    group_ops
                        .decrement
                        .checked_add(ops.decrement)
                        .ok_or(FormatError::Internal(
                            "merged group reference count decrement overflowed u32".into(),
                        ))?;
                if group_ops.cached_chunks.is_none() {
                    group_ops.cached_chunks = Some(chunks);
                }
                continue;
            }
            modified_existing_paths.extend(ops.paths.iter().cloned());
            relocation_state.planned_objects.insert(addr);
            if !invalidates_heap_provenance
                && !ops.dataset_ops.is_empty()
                && let Some(heaps) = self.vl_overwrite_heaps.get(&addr)
            {
                superseded_heaps.extend(heaps);
            }
            if let Some(update) = self.plan_existing_non_group(
                addr,
                chunks,
                ops,
                preplanned_attrs.remove(&addr),
                &opened,
                timestamp_update,
                &mut existing_groups,
                &mut path_addresses,
                &mut relocation_state,
                &mut removed,
                &mut relocated_and_dying_addresses,
                &mut edited_fixed_addresses,
            )? {
                non_group_objects.push(update);
            }
        }

        let relocation_ranks = self.discover_undersized_group_relocation_ranks(
            root_addr,
            &opened,
            &mut existing_groups,
            &mut path_addresses,
            &mut relocation_state,
        )?;

        let mut planned_existing_groups = Vec::with_capacity(existing_groups.len());
        let mut scratch_pad_clears = Vec::new();
        while let Some((next_addr, mut group_ops)) = existing_groups
            .iter()
            .min_by_key(|&(&addr, ops)| {
                (
                    relocation_ranks.get(&addr).copied().unwrap_or(usize::MAX),
                    Reverse(ops.max_path_len()),
                    Reverse(addr),
                )
            })
            .map(|(&addr, _)| addr)
            .and_then(|addr| existing_groups.remove_entry(&addr))
        {
            relocation_state.planned_objects.insert(next_addr);
            modified_existing_paths.extend(group_ops.paths.iter().cloned());
            let chunks = match group_ops.cached_chunks.take() {
                Some(chunks) => chunks,
                None => match relocation_state.discovered_chunks.remove(&next_addr) {
                    Some(chunks) => chunks,
                    None => self.read_fixed_header_chunks(next_addr)?,
                },
            };
            if let Some(planned_group) = self.plan_existing_group(
                next_addr,
                root_addr,
                chunks,
                group_ops,
                preplanned_attrs.remove(&next_addr),
                &opened,
                timestamp_update,
                &mut existing_groups,
                &mut path_addresses,
                &mut relocation_state,
                &mut scratch_pad_clears,
                &mut removed,
                &mut relocated_and_dying_addresses,
                &mut edited_fixed_addresses,
            )? {
                planned_existing_groups.push(planned_group);
            }
        }

        self.require_disjoint_allocations(removed.iter().copied().chain(superseded_heaps))?;

        let mut invalidated = InvalidatedAddresses {
            removed,
            moved: relocated_and_dying_addresses,
            base,
        };

        let mut relocating_existing_paths: BTreeSet<ObjectPathBuf> = BTreeSet::new();
        for group in &planned_existing_groups {
            match group {
                PlannedExistingGroup::RelocateNonRoot { path, .. } => {
                    relocating_existing_paths.insert(path.clone());
                }
                PlannedExistingGroup::RelocateRoot { .. } => {
                    relocating_existing_paths.insert(ObjectPathBuf::root());
                }
                PlannedExistingGroup::FixedPlacement(_)
                | PlannedExistingGroup::FixedReady { .. } => {}
            }
        }
        for object in &non_group_objects {
            match object {
                PlannedObjectUpdate::RelocateReady(relocate) => {
                    relocating_existing_paths.insert(relocate.path.clone());
                }
                PlannedObjectUpdate::NeedsPlacement(update) => {
                    if let Some(path) = &update.relocate_path {
                        relocating_existing_paths.insert(path.clone());
                    }
                }
                PlannedObjectUpdate::DataOnly { .. } | PlannedObjectUpdate::ReadyHeader { .. } => {}
            }
        }

        let planned_committed_datatypes = committed_registry.into_planned_staged()?;
        let creations = PlannedCreations::plan(
            self,
            &CreationPlanInputs {
                new_groups: &new_groups,
                datasets: self.staged.datasets(),
                symbolic_links: self.staged.symbolic_links(),
                staged_committed_datatypes: self.staged.committed_datatypes(),
                copies: &planned_copies,
                modified_existing_paths: &modified_existing_paths,
                relocating_existing_paths: &relocating_existing_paths,
                add_targets: &add_targets,
                write_targets: &write_targets,
                delete_targets: self.staged.deletes(),
                invalidated: &invalidated,
            },
            preplanned_new_group_attrs,
            planned_committed_datatypes,
            dataset_committed_targets,
        )?;

        if !same_file_copies.is_empty() {
            let copy_invalidated = InvalidatedAddresses {
                removed: dying_spans.iter().map(|&(range, _)| range).collect(),
                moved: invalidated.moved.clone(),
                base,
            };
            for tree in &same_file_copies {
                copy::screen_copied_references(tree, widths, &copy_invalidated, &opened)?;
            }
        }

        for StagedDataset { dataset: fd, .. } in self.staged.datasets() {
            crate::edit::screen_resolved_references(&fd.dt, fd.storage.raw(), &invalidated)?;
        }
        for entry in self.staged.writes() {
            crate::edit::screen_resolved_references(&entry.op.dt, entry.op.raw(), &invalidated)?;
        }
        invalidated.moved.extend(edited_fixed_addresses);
        self.screen_shared_message_index(&invalidated)?;

        Ok(FixedHeaderEditPlan {
            timestamp_update,
            invalidates_heap_provenance,
            retired_vl_addresses,
            scratch_pad_clears,
            creations,
            same_file_copies,
            non_group_objects,
            existing_groups: planned_existing_groups,
            dying_spans,
        })
    }

    /// Applies a planned fixed-header commit in ordered phases.
    pub(super) fn commit_fixed_header_edits(
        &mut self,
        plan: FixedHeaderEditPlan,
        staged: StagedEdits,
    ) -> Result<(), Error> {
        let FixedHeaderEditPlan {
            timestamp_update,
            invalidates_heap_provenance,
            retired_vl_addresses,
            scratch_pad_clears,
            creations,
            same_file_copies,
            non_group_objects,
            existing_groups,
            dying_spans,
        } = plan;
        let StagedFixedPayloads {
            datasets,
            writes,
            appends,
            cross_copies,
        } = staged.into_fixed_header_payloads();
        let mut dataset_payloads = DatasetPayloads::new(datasets);
        let mut copy_payloads = CopyPayloads::new(same_file_copies, cross_copies);
        let mut overwrites = OverwritePayloads::new(writes);
        let mut append_payloads = AppendPayloads::new(appends);

        self.execute_fixed_header_commit_prepared(|phase_one| {
            if invalidates_heap_provenance {
                phase_one.engine_mut()?.vl_overwrite_heaps.clear();
            } else if !retired_vl_addresses.is_empty()
                && !phase_one.engine().vl_overwrite_heaps.is_empty()
            {
                let engine = phase_one.engine_mut()?;
                for addr in &retired_vl_addresses {
                    engine.vl_overwrite_heaps.remove(addr);
                }
            }

            let mut switches = FixedHeaderSwitches::default();
            for clear in scratch_pad_clears {
                clear.extend_switches(&mut switches);
            }
            let placed_paths = if !creations.is_empty() {
                creations.place(
                    phase_one.engine_mut()?,
                    &mut dataset_payloads,
                    &mut copy_payloads,
                    timestamp_update,
                )?
            } else {
                BTreeMap::new()
            };

            let mut relocated_paths: BTreeMap<ObjectPathBuf, ObjectId> = BTreeMap::new();

            for object in non_group_objects {
                apply_non_group_object(
                    phase_one,
                    object,
                    timestamp_update,
                    &placed_paths,
                    &mut overwrites,
                    &mut append_payloads,
                    &mut relocated_paths,
                    &mut switches,
                )?;
            }

            for existing_group in existing_groups {
                apply_existing_group(
                    phase_one,
                    existing_group,
                    timestamp_update,
                    &placed_paths,
                    &mut relocated_paths,
                    &mut switches,
                )?;
            }

            switches.freed.extend(dying_spans);
            if !phase_one.engine().superseded_heaps.is_empty() {
                let engine = phase_one.engine_mut()?;
                switches.freed.extend(
                    engine
                        .superseded_heaps
                        .drain(..)
                        .map(|range| (range, FreeClass::Page(PageType::Raw))),
                );
            }
            let phase_one_len = phase_one.engine().image.len();
            crate::edit::retain_disjoint_in_bounds(&mut switches.freed, phase_one_len);
            Ok(switches)
        })
    }

    fn read_fixed_header_chunks(&self, addr: PhysicalAddress) -> Result<ObjectHeaderChunks, Error> {
        object_header::read_header_chunks(
            &self.image(),
            addr,
            self.context.address_map(),
            self.context.widths(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "collects Phase 0 outputs and cascading parent repoints across independent \
                  buffers without intermediate wrapper allocations"
    )]
    fn plan_existing_non_group<'a>(
        &self,
        addr: PhysicalAddress,
        chunks: ObjectHeaderChunks,
        ops: StagedObjectOps<'a>,
        preplanned: Option<PreplannedAttrEdits>,
        opened: &OpenedSource<'_>,
        timestamp_update: TimestampUpdate,
        existing_groups: &mut BTreeMap<PhysicalAddress, StagedGroupOps<'a>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
        removed: &mut Vec<FileRange>,
        relocated_and_dying_addresses: &mut Vec<PhysicalAddress>,
        edited_fixed_addresses: &mut Vec<PhysicalAddress>,
    ) -> Result<Option<PlannedObjectUpdate>, Error> {
        let widths = self.context.widths();
        let (mut base_region, mut edited_attrs, old_dense_spans) = match preplanned {
            Some(PreplannedAttrEdits {
                edits,
                existing_attr_spans,
            }) => {
                let old_dense_spans = if edits.replaces_dense_storage {
                    existing_attr_spans.unwrap_or_default()
                } else {
                    Vec::new()
                };
                removed.extend(old_dense_spans.iter().map(|&(range, _)| range));
                (edits.region, Some(edits.attrs), old_dense_spans)
            }
            None => (chunks.to_region(widths)?, None, Vec::new()),
        };
        let retention = chunk_zero_retention_for_region(&base_region, widths);
        let planned_write =
            self.plan_dataset_ops_for_object(addr, &chunks, &base_region, ops.dataset_ops)?;

        let timestamps_change = matches!(planned_write, PlannedDatasetWrite::ContiguousInPlace(_))
            && chunks
                .v2_prefix()
                .is_some_and(|prefix| timestamp_update.update_prefix(prefix) != prefix);
        let layout_changes = matches!(
            planned_write,
            PlannedDatasetWrite::CompactReady(_)
                | PlannedDatasetWrite::CompactDeferred { .. }
                | PlannedDatasetWrite::ContiguousAllocate { .. }
                | PlannedDatasetWrite::Chunked { .. }
                | PlannedDatasetWrite::ChunkedAppend { .. }
        );
        let needs_stage_3b_header = edited_attrs.is_some() || layout_changes || timestamps_change;

        if !needs_stage_3b_header && ops.increment == 0 && ops.decrement == 0 {
            return Ok(match planned_write {
                PlannedDatasetWrite::ContiguousInPlace(write) => {
                    Some(PlannedObjectUpdate::DataOnly {
                        write,
                        decrement_revision: None,
                    })
                }
                PlannedDatasetWrite::Chunked { .. }
                | PlannedDatasetWrite::ChunkedAppend { .. }
                | PlannedDatasetWrite::CompactDeferred { .. }
                | PlannedDatasetWrite::CompactReady(_)
                | PlannedDatasetWrite::ContiguousAllocate { .. }
                | PlannedDatasetWrite::None => None,
            });
        }

        if !needs_stage_3b_header && (ops.increment > 0 || ops.decrement > 0) {
            let Some(revision) = PreparedHeaderRevision::plan_count_only(
                &chunks,
                widths,
                ops.increment,
                ops.decrement,
                retention,
                timestamp_update,
            )?
            else {
                if ops.increment > 0 {
                    return Err(Error::EditUnsupported(
                        "cannot relocate an undersized object header with multiple hard links",
                    ));
                }
                replacement::require_single_link_for_relocation(&chunks)?;
                return Err(FormatError::Internal(
                    "surviving decremented header unexpectedly had reference count 1".into(),
                )
                .into());
            };
            revision.extend_superseded_header_spans(removed);
            edited_fixed_addresses.push(addr);
            return Ok(Some(match planned_write {
                PlannedDatasetWrite::ContiguousInPlace(write) => PlannedObjectUpdate::DataOnly {
                    write,
                    decrement_revision: Some(revision),
                },
                PlannedDatasetWrite::Chunked { .. }
                | PlannedDatasetWrite::ChunkedAppend { .. }
                | PlannedDatasetWrite::CompactDeferred { .. }
                | PlannedDatasetWrite::CompactReady(_)
                | PlannedDatasetWrite::ContiguousAllocate { .. }
                | PlannedDatasetWrite::None => PlannedObjectUpdate::ReadyHeader {
                    revision,
                    contiguous_write: None,
                    old_dense_spans: Vec::new(),
                },
            }));
        }

        let mut ready_contiguous = None;
        let mut dry_run_placeholder: Option<DryRunLayout<'_>> = None;
        let deferred_write = match planned_write {
            PlannedDatasetWrite::None => DeferredHeaderWrite::None,
            PlannedDatasetWrite::CompactReady(raw) => {
                base_region = object_header::rebuild_compact_layout_region(&base_region, raw)?;
                DeferredHeaderWrite::None
            }
            PlannedDatasetWrite::CompactDeferred {
                source,
                dry_run_raw,
            } => {
                object_header::rebuild_compact_layout_region(&base_region, dry_run_raw)?;
                dry_run_placeholder = Some(DryRunLayout::Compact(dry_run_raw));
                DeferredHeaderWrite::CompactDeferred { source }
            }
            PlannedDatasetWrite::ContiguousInPlace(write) => {
                ready_contiguous = Some(write);
                DeferredHeaderWrite::None
            }
            PlannedDatasetWrite::ContiguousAllocate {
                version,
                source,
                raw_len,
                old_extent,
            } => {
                removed.extend(old_extent);
                dry_run_placeholder = Some(DryRunLayout::Contiguous { version, raw_len });
                DeferredHeaderWrite::ContiguousAllocate {
                    version,
                    source,
                    old_extent,
                }
            }
            PlannedDatasetWrite::Chunked { write, placeholder } => {
                removed.extend(write.old_chunk_spans.iter().map(|&(range, _)| range));
                dry_run_placeholder = Some(DryRunLayout::Chunked(placeholder));
                DeferredHeaderWrite::Chunked(write)
            }
            PlannedDatasetWrite::ChunkedAppend {
                append,
                placeholder,
            } => {
                removed.extend(append.old_storage_spans.iter().map(|&(range, _)| range));
                dry_run_placeholder = Some(DryRunLayout::ChunkedAppend {
                    new_dataspace_body: append.new_dataspace_body.clone(),
                    placeholder,
                });
                DeferredHeaderWrite::ChunkedAppend(append)
            }
        };

        let has_attr_edits = edited_attrs.is_some();
        let attrs_need_placement = match edited_attrs.take() {
            None | Some(EditedAttrs::Compact) => None,
            Some(EditedAttrs::RebuildCompact(compact)) => match compact.into_ready_records() {
                Ok(records) => {
                    base_region.push_bytes(&records);
                    None
                }
                Err(compact) => Some(EditedAttrs::RebuildCompact(compact)),
            },
            Some(EditedAttrs::Dense(dense)) => Some(EditedAttrs::Dense(dense)),
        };

        let write_needs_placement = !matches!(deferred_write, DeferredHeaderWrite::None);
        if !write_needs_placement && attrs_need_placement.is_none() {
            if has_attr_edits {
                attributes::ensure_attribute_info(&mut base_region)?;
            }
            match PreparedHeaderRevision::plan(
                &chunks,
                &base_region,
                SwitchStage::ObjectAndLink,
                ops.increment,
                ops.decrement,
                retention,
                timestamp_update,
            )? {
                Some(revision) => {
                    revision.extend_superseded_header_spans(removed);
                    edited_fixed_addresses.push(addr);
                    Ok(Some(PlannedObjectUpdate::ReadyHeader {
                        revision,
                        contiguous_write: ready_contiguous,
                        old_dense_spans,
                    }))
                }
                None => {
                    let path = self.register_undersized_non_root_relocation(
                        addr,
                        &chunks,
                        &ops.paths,
                        ops.increment,
                        ops.decrement,
                        opened,
                        existing_groups,
                        path_addresses,
                        relocation_state,
                        removed,
                        relocated_and_dying_addresses,
                    )?;
                    let old_header_spans = chunks.spans();
                    Ok(Some(PlannedObjectUpdate::RelocateReady(Box::new(
                        RelocateReadyObject {
                            old_addr: addr,
                            path,
                            region: base_region,
                            old_header_spans,
                            contiguous_write: ready_contiguous,
                            old_dense_spans,
                        },
                    ))))
                }
            }
        } else {
            let mut dry_run = base_region.clone();
            match dry_run_placeholder {
                Some(DryRunLayout::Compact(raw)) => {
                    dry_run = object_header::rebuild_compact_layout_region(&dry_run, raw)?;
                }
                Some(DryRunLayout::Contiguous { version, raw_len }) => {
                    let stored = (raw_len > 0).then_some(RelativeAddress::ZERO);
                    let layout = write::DataLayout::contiguous(version, stored, raw_len, widths)?;
                    let splice = dry_run.splice_first(MessageType::DATA_LAYOUT)?.ok_or(
                        Error::EditUnsupported("contiguous dataset header has no data layout"),
                    )?;
                    dry_run = dry_run.with_bytes(splice.replace_typed_body(layout)?);
                }
                Some(DryRunLayout::Chunked(placeholder)) => {
                    dry_run = dataset::replace_layout_message(&dry_run, placeholder.as_prepared())?;
                }
                Some(DryRunLayout::ChunkedAppend {
                    new_dataspace_body,
                    placeholder,
                }) => {
                    if let Some(ds_body) = &new_dataspace_body {
                        dry_run = dataset::replace_dataspace_message(&dry_run, ds_body)?;
                    }
                    dry_run = dataset::replace_layout_message(&dry_run, placeholder.as_prepared())?;
                }
                None => {}
            }
            match &attrs_need_placement {
                Some(EditedAttrs::RebuildCompact(compact)) => {
                    dry_run.push_bytes(compact.records());
                }
                Some(EditedAttrs::Dense(_)) => {
                    dry_run.push_message(
                        placeholder_dense_attribute_info(&dry_run)?,
                        MessageFlags::NONE,
                        0,
                    )?;
                }
                Some(EditedAttrs::Compact) | None => {}
            }
            if has_attr_edits {
                attributes::ensure_attribute_info(&mut dry_run)?;
            }

            let relocate_path = match PreparedHeaderRevision::plan(
                &chunks,
                &dry_run,
                SwitchStage::ObjectAndLink,
                ops.increment,
                ops.decrement,
                retention,
                timestamp_update,
            )? {
                Some(revision) => {
                    revision.extend_superseded_header_spans(removed);
                    edited_fixed_addresses.push(addr);
                    None
                }
                None => Some(self.register_undersized_non_root_relocation(
                    addr,
                    &chunks,
                    &ops.paths,
                    ops.increment,
                    ops.decrement,
                    opened,
                    existing_groups,
                    path_addresses,
                    relocation_state,
                    removed,
                    relocated_and_dying_addresses,
                )?),
            };

            let final_write = match (deferred_write, ready_contiguous) {
                (DeferredHeaderWrite::None, Some(contiguous)) => {
                    DeferredHeaderWrite::ContiguousInPlace(contiguous)
                }
                (deferred, _) => deferred,
            };
            Ok(Some(PlannedObjectUpdate::NeedsPlacement(Box::new(
                NeedsPlacementUpdate {
                    header_addr: addr,
                    chunks,
                    base_region,
                    attrs: attrs_need_placement,
                    ensure_attr_info: has_attr_edits,
                    write: final_write,
                    retention,
                    increment: ops.increment,
                    decrement: ops.decrement,
                    relocate_path,
                    old_dense_spans,
                },
            ))))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "collects Phase 0 outputs and cascading parent repoints across independent \
                  buffers without intermediate wrapper allocations"
    )]
    fn plan_existing_group<'a>(
        &self,
        addr: PhysicalAddress,
        root_addr: PhysicalAddress,
        chunks: ObjectHeaderChunks,
        mut group_ops: StagedGroupOps<'a>,
        preplanned: Option<PreplannedAttrEdits>,
        opened: &OpenedSource<'_>,
        timestamp_update: TimestampUpdate,
        existing_groups: &mut BTreeMap<PhysicalAddress, StagedGroupOps<'a>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
        scratch_pad_clears: &mut Vec<ScratchPadClear>,
        removed: &mut Vec<FileRange>,
        relocated_and_dying_addresses: &mut Vec<PhysicalAddress>,
        edited_fixed_addresses: &mut Vec<PhysicalAddress>,
    ) -> Result<Option<PlannedExistingGroup>, Error> {
        let has_link_changes = group_ops.has_link_changes();
        let converting_symbol_table = has_link_changes && chunks.has_symbol_table()?;
        if converting_symbol_table {
            require_single_link_for_symbol_table_conversion(
                &chunks,
                &group_ops.paths,
                group_ops.increment,
                group_ops.decrement,
            )?;
        }
        let widths = self.context.widths();
        let switch_stage = group_ops.switch_stage();
        let header_spans = chunks.spans();
        let mut old_storage_spans = Vec::new();
        let (preplanned_region, preplanned_attrs, preplanned_attr_spans, replaces_dense_storage) =
            match preplanned {
                Some(PreplannedAttrEdits {
                    edits,
                    existing_attr_spans,
                }) => (
                    Some(edits.region),
                    Some(edits.attrs),
                    existing_attr_spans,
                    edits.replaces_dense_storage,
                ),
                None => (None, None, None, false),
            };

        let (mut base_region, existing_names, was_dense, old_link_info, sym_storage_ranges) =
            if has_link_changes {
                let (inspected, sym_storage_ranges) = match group_ops.cached_group.take() {
                    Some(inspected) => (inspected, group_ops.cached_symbol_table_storage.take()),
                    None if converting_symbol_table => {
                        let region = match preplanned_region {
                            Some(region) => region,
                            None => chunks.to_region(widths)?,
                        };
                        let ConvertedSymbolTableGroup {
                            info,
                            storage_ranges,
                        } = self.convert_symbol_table_region(&region)?;
                        (info, Some(storage_ranges))
                    }
                    None => {
                        let mut region = match preplanned_region {
                            Some(region) => region,
                            None => chunks.to_region(widths)?,
                        };
                        let links = group_links::inspect(opened, widths, &region)?;
                        group::ensure_group_info(&mut region)?;
                        (GroupInfo { region, links }, None)
                    }
                };
                let was_dense = inspected.links.info().fractal_heap_address().is_some();
                let old_link_info = was_dense.then(|| inspected.links.info());
                let (compact_region, names) = inspected.into_compact()?;
                (
                    compact_region,
                    names,
                    was_dense,
                    old_link_info,
                    sym_storage_ranges,
                )
            } else {
                let region = match preplanned_region {
                    Some(region) => region,
                    None => chunks.to_region(widths)?,
                };
                (region, Vec::new(), false, None, None)
            };

        let existing_attr_spans = if preplanned_attrs.is_some() {
            preplanned_attr_spans
        } else if old_link_info.is_some() || sym_storage_ranges.is_some() {
            self.dense_attribute_storage_spans(&base_region, &header_spans)
        } else {
            None
        };
        if let Some(info) = &old_link_info
            && let Some(link_spans) =
                self.dense_group_storage_spans(&header_spans, existing_attr_spans.as_deref(), info)
        {
            removed.extend(link_spans.iter().map(|&(range, _)| range));
            old_storage_spans.extend(link_spans);
        }
        if let Some(sym_ranges) = sym_storage_ranges
            && let Some(sym_spans) = self.symbol_table_storage_spans(
                &header_spans,
                existing_attr_spans.as_deref(),
                &sym_ranges,
            )
        {
            removed.extend(sym_spans.iter().map(|&(range, _)| range));
            old_storage_spans.extend(sym_spans);
        }

        if replaces_dense_storage && let Some(attr_spans) = existing_attr_spans {
            removed.extend(attr_spans.iter().map(|&(range, _)| range));
            old_storage_spans.extend(attr_spans);
        }
        let mut edited_attrs = preplanned_attrs;

        let has_attr_edits = edited_attrs.is_some();
        let attrs_need_placement = match edited_attrs.take() {
            None | Some(EditedAttrs::Compact) => None,
            Some(EditedAttrs::RebuildCompact(compact)) => match compact.into_ready_records() {
                Ok(records) => {
                    base_region.push_bytes(&records);
                    None
                }
                Err(compact) => Some(EditedAttrs::RebuildCompact(compact)),
            },
            Some(EditedAttrs::Dense(dense)) => Some(EditedAttrs::Dense(dense)),
        };

        let needs_link_or_attr_switch = has_link_changes || has_attr_edits;

        if !needs_link_or_attr_switch && group_ops.increment == 0 && group_ops.decrement == 0 {
            return Ok(None);
        }

        if !has_link_changes && attrs_need_placement.is_none() {
            if has_attr_edits {
                attributes::ensure_attribute_info(&mut base_region)?;
            }
            let planned_revision = if needs_link_or_attr_switch {
                PreparedHeaderRevision::plan(
                    &chunks,
                    &base_region,
                    switch_stage,
                    group_ops.increment,
                    group_ops.decrement,
                    ChunkZeroRetention::None,
                    timestamp_update,
                )?
            } else {
                PreparedHeaderRevision::plan_count_only(
                    &chunks,
                    widths,
                    group_ops.increment,
                    group_ops.decrement,
                    ChunkZeroRetention::None,
                    timestamp_update,
                )?
            };
            return match planned_revision {
                Some(revision) => {
                    revision.extend_superseded_header_spans(removed);
                    edited_fixed_addresses.push(addr);
                    Ok(Some(PlannedExistingGroup::FixedReady {
                        revision,
                        old_storage_spans,
                    }))
                }
                None => {
                    let placement = Box::new(ExistingGroupPlacement {
                        chunks: chunks.clone(),
                        region: base_region,
                        switch_stage,
                        additions: Vec::new(),
                        repoints: Vec::new(),
                        link_order: None,
                        dense_links: false,
                        attrs: None,
                        ensure_attr_info: has_attr_edits,
                        increment: 0,
                        decrement: 0,
                        old_storage_spans,
                    });
                    self.plan_undersized_group_relocation(
                        addr,
                        root_addr,
                        &chunks,
                        &group_ops.paths,
                        group_ops.increment,
                        group_ops.decrement,
                        placement,
                        opened,
                        existing_groups,
                        path_addresses,
                        relocation_state,
                        removed,
                        relocated_and_dying_addresses,
                    )
                    .map(Some)
                }
            };
        }

        let (additions, link_order, dense_links, repoints) = if has_link_changes {
            if !group_ops.deleted_leaves.is_empty() {
                base_region = group::remove_links_from_region(
                    &base_region,
                    group_ops.deleted_leaves.iter().map(|(_, leaf)| leaf),
                )?;
            }

            if !group_ops.added_links.is_empty() {
                let deleted: BTreeSet<&str> = group_ops
                    .deleted_leaves
                    .iter()
                    .map(|(_, leaf)| leaf.as_str())
                    .collect();
                let mut names: BTreeSet<&str> = existing_names
                    .iter()
                    .map(String::as_str)
                    .filter(|name| !deleted.contains(name))
                    .collect();
                for added in &group_ops.added_links {
                    if !names.insert(added.link.leaf_name()) {
                        return Err(Error::EditUnsupported(
                            "a link with this name already exists in the target group",
                        ));
                    }
                }
            }

            let mut order = LinkCreationOrder::for_region(&base_region)?;
            if order.is_tracked() {
                group_ops.added_links.sort_by_key(|link| link.order);
            }
            let mut records = Vec::with_capacity(group_ops.added_links.len());
            let record_format = base_region.record_format();
            let offset_width = base_region.widths().offsets;
            for added in group_ops.added_links {
                let planned = match added.link {
                    ChildLink::Hard { path, leaf } => PlannedLink::Hard {
                        child_path: path,
                        record: PreparedLinkRecord::hard(
                            offset_width,
                            record_format,
                            &leaf,
                            order.take()?,
                        )?,
                    },
                    ChildLink::Symbolic { leaf, target } => PlannedLink::Symbolic(
                        PreparedLinkRecord::symbolic(record_format, leaf, target, order.take()?)?,
                    ),
                };
                records.push(planned);
            }
            let mut dry_run_links = base_region.clone();
            for planned in &records {
                dry_run_links.push_bytes(planned.as_bytes());
            }
            if !group_ops.repoints.is_empty() {
                let mut patches = LinkPatches::new(
                    &mut dry_run_links,
                    group_ops.repoints.iter().map(|(leaf, _)| leaf.as_str()),
                );
                for _ in &group_ops.repoints {
                    patches.patch_next(RelativeAddress::ZERO)?;
                }
            }
            order.record(&mut dry_run_links)?;
            let dense_links = self.plan_group_links(&dry_run_links, was_dense)?;
            (records, Some(order), dense_links, group_ops.repoints)
        } else {
            (Vec::new(), None, false, Vec::new())
        };

        let mut dry_run = base_region.clone();
        for planned in &additions {
            dry_run.push_bytes(planned.as_bytes());
        }
        if let Some(order) = &link_order {
            order.record(&mut dry_run)?;
        }
        let dry_run = finalize_dry_run_group_region(
            dry_run,
            dense_links,
            attrs_need_placement.as_ref(),
            has_attr_edits,
        )?;
        let needs_phase_one_placement = additions
            .iter()
            .any(|link| matches!(link, PlannedLink::Hard { .. }))
            || !repoints.is_empty()
            || dense_links
            || attrs_need_placement.is_some();

        match PreparedHeaderRevision::plan(
            &chunks,
            &dry_run,
            switch_stage,
            group_ops.increment,
            group_ops.decrement,
            ChunkZeroRetention::None,
            timestamp_update,
        )? {
            Some(revision) => {
                if converting_symbol_table
                    && let Some(clear) = self.plan_symbol_table_parent_scratch_pad_clear(
                        addr,
                        root_addr,
                        &group_ops.paths,
                        opened,
                        existing_groups,
                        path_addresses,
                        relocation_state,
                    )?
                {
                    scratch_pad_clears.push(clear);
                }
                revision.extend_superseded_header_spans(removed);
                edited_fixed_addresses.push(addr);
                if !needs_phase_one_placement {
                    Ok(Some(PlannedExistingGroup::FixedReady {
                        revision,
                        old_storage_spans,
                    }))
                } else {
                    Ok(Some(PlannedExistingGroup::FixedPlacement(Box::new(
                        ExistingGroupPlacement {
                            chunks,
                            region: base_region,
                            switch_stage,
                            additions,
                            repoints,
                            link_order,
                            dense_links,
                            attrs: attrs_need_placement,
                            ensure_attr_info: has_attr_edits,
                            increment: group_ops.increment,
                            decrement: group_ops.decrement,
                            old_storage_spans,
                        },
                    ))))
                }
            }
            None => {
                let placement = Box::new(ExistingGroupPlacement {
                    chunks: chunks.clone(),
                    region: base_region,
                    switch_stage,
                    additions,
                    repoints,
                    link_order,
                    dense_links,
                    attrs: attrs_need_placement,
                    ensure_attr_info: has_attr_edits,
                    increment: 0,
                    decrement: 0,
                    old_storage_spans,
                });
                self.plan_undersized_group_relocation(
                    addr,
                    root_addr,
                    &chunks,
                    &group_ops.paths,
                    group_ops.increment,
                    group_ops.decrement,
                    placement,
                    opened,
                    existing_groups,
                    path_addresses,
                    relocation_state,
                    removed,
                    relocated_and_dying_addresses,
                )
                .map(Some)
            }
        }
    }

    fn plan_symbol_table_parent_scratch_pad_clear(
        &self,
        addr: PhysicalAddress,
        root_addr: PhysicalAddress,
        paths: &BTreeSet<ObjectPathBuf>,
        opened: &OpenedSource<'_>,
        existing_groups: &BTreeMap<PhysicalAddress, StagedGroupOps<'_>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
    ) -> Result<Option<ScratchPadClear>, Error> {
        if addr == root_addr {
            let Some(tail_range) = self.v0v1_root_entry_tail_range()? else {
                return Ok(None);
            };
            let tail_bytes = self
                .image()
                .read_metadata_at(tail_range.start().get(), SymbolTableEntry::TAIL_LEN)?;
            return ScratchPadClear::from_tail_bytes(tail_range, &tail_bytes).map_err(Error::from);
        }

        let path = paths.iter().next().ok_or_else(|| {
            FormatError::Internal("converting symbol-table group has no path".into())
        })?;
        let Some((parent_path, leaf)) = path.split_leaf() else {
            return Err(FormatError::Internal(
                "non-root symbol-table group path has no parent".into(),
            )
            .into());
        };
        let widths = self.context.widths();
        let base = self.context.address_map();
        let parent_addr = resolve_cached_path(
            path_addresses,
            &parent_path,
            opened,
            self.context.superblock(),
            widths,
        )?;
        let parent_chunks: &ObjectHeaderChunks = if let Some(chunks) = existing_groups
            .get(&parent_addr)
            .and_then(|ops| ops.cached_chunks.as_ref())
        {
            chunks
        } else {
            match relocation_state.discovered_chunks.entry(parent_addr) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let chunks = self.read_fixed_header_chunks(parent_addr)?;
                    entry.insert(chunks)
                }
            }
        };

        if !parent_chunks.has_symbol_table()? {
            return Ok(None);
        }

        let k = group_v1::group_leaf_node_k(self.context.superblock());
        let physical = opened.physical_view();
        let parent_region = parent_chunks.to_region(widths)?;
        let sym_table =
            group::symbol_table_message_in_region(&parent_region)?.ok_or_else(|| {
                FormatError::Internal(
                    "symbol-table parent header lost its symbol-table message".into(),
                )
            })?;
        let located = match physical.resident() {
            Some(bytes) => group_v1::locate_v1_group_entry_from_bytes(
                bytes,
                &sym_table,
                widths,
                k,
                leaf.as_component(),
            )?,
            None => group_v1::locate_v1_group_entry(physical, &sym_table, k, leaf.as_component())?,
        };
        let Some(LocatedSymbolTableEntry::Hard(location)) = located else {
            return Err(FormatError::Internal(
                "resolved symbol-table child link is missing from its parent SNOD".into(),
            )
            .into());
        };
        if location.object_header_address.is_undefined(widths.offsets)
            || base.to_physical(location.object_header_address)? != addr
        {
            return Err(FormatError::Internal(
                "resolved symbol-table child link points to a different header in its parent SNOD"
                    .into(),
            )
            .into());
        }
        ScratchPadClear::from_fields(
            location.tail_range,
            location.cache_type,
            location.scratch_pad,
        )
        .map_err(Error::from)
    }

    fn discover_undersized_group_relocation_ranks(
        &self,
        root_addr: PhysicalAddress,
        opened: &OpenedSource<'_>,
        existing_groups: &mut BTreeMap<PhysicalAddress, StagedGroupOps<'_>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
    ) -> Result<BTreeMap<PhysicalAddress, usize>, Error> {
        let widths = self.context.widths();
        let existing_addrs: Vec<PhysicalAddress> = existing_groups.keys().copied().collect();
        for addr in existing_addrs {
            let needs_chunks = existing_groups
                .get(&addr)
                .is_some_and(|ops| ops.cached_chunks.is_none());
            if needs_chunks {
                let chunks = self.read_fixed_header_chunks(addr)?;
                if let Some(ops) = existing_groups.get_mut(&addr) {
                    ops.cached_chunks = Some(chunks);
                }
            }
        }

        let mut initial_candidates: Vec<(PhysicalAddress, ObjectPathBuf)> = Vec::new();
        for (&addr, ops) in existing_groups.iter() {
            if addr == root_addr || ops.increment > 0 || ops.decrement > 0 || ops.paths.len() != 1 {
                continue;
            }
            let Some(chunks) = ops.cached_chunks.as_ref() else {
                continue;
            };
            if !chunks.is_undersized_chunk0(widths)? {
                continue;
            }
            if matches!(chunks.reference_count(), Ok(1))
                && let Some(path) = ops.paths.iter().next()
            {
                initial_candidates.push((addr, path.clone()));
            }
        }

        if initial_candidates.is_empty() {
            return Ok(BTreeMap::new());
        }

        let mut edges: BTreeMap<PhysicalAddress, BTreeSet<PhysicalAddress>> = BTreeMap::new();
        let mut visited: BTreeSet<(PhysicalAddress, ObjectPathBuf)> = BTreeSet::new();

        for (start_addr, start_path) in initial_candidates {
            let mut current_addr = start_addr;
            let mut current_path = start_path;
            let mut active_chain: BTreeSet<PhysicalAddress> = BTreeSet::new();

            loop {
                if !active_chain.insert(current_addr) {
                    return Err(Error::EditUnsupported(
                        "cannot relocate undersized object headers in a hard-link cycle",
                    ));
                }
                if !visited.insert((current_addr, current_path.clone())) {
                    break;
                }
                let Some((parent_path, _)) = current_path.split_leaf() else {
                    break;
                };
                let parent_addr = resolve_cached_path(
                    path_addresses,
                    &parent_path,
                    opened,
                    self.context.superblock(),
                    widths,
                )?;
                if parent_addr == current_addr || active_chain.contains(&parent_addr) {
                    return Err(Error::EditUnsupported(
                        "cannot relocate undersized object headers in a hard-link cycle",
                    ));
                }
                edges.entry(current_addr).or_default().insert(parent_addr);

                let parent_chunks: &ObjectHeaderChunks =
                    if let Some(ops) = existing_groups.get(&parent_addr) {
                        match ops.cached_chunks.as_ref() {
                            Some(chunks) => chunks,
                            None => break,
                        }
                    } else {
                        match relocation_state.discovered_chunks.entry(parent_addr) {
                            Entry::Occupied(entry) => entry.into_mut(),
                            Entry::Vacant(entry) => {
                                let chunks = self.read_fixed_header_chunks(parent_addr)?;
                                entry.insert(chunks)
                            }
                        }
                    };
                if parent_addr == root_addr {
                    break;
                }
                if let Some(ops) = existing_groups.get(&parent_addr)
                    && (ops.increment > 0
                        || ops.decrement > 0
                        || ops.paths.len() > 1
                        || (ops.paths.len() == 1 && !ops.paths.contains(&parent_path)))
                {
                    break;
                }

                if !parent_chunks.is_undersized_chunk0(widths)?
                    || !matches!(parent_chunks.reference_count(), Ok(1))
                {
                    break;
                }
                current_addr = parent_addr;
                current_path = parent_path;
            }
        }

        topological_relocation_ranks(&edges)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates relocation eligibility and records cascading parent repoints in Phase 0"
    )]
    fn plan_undersized_group_relocation(
        &self,
        addr: PhysicalAddress,
        root_addr: PhysicalAddress,
        chunks: &ObjectHeaderChunks,
        paths: &BTreeSet<ObjectPathBuf>,
        increment: u32,
        decrement: u32,
        placement: Box<ExistingGroupPlacement>,
        opened: &OpenedSource<'_>,
        existing_groups: &mut BTreeMap<PhysicalAddress, StagedGroupOps<'_>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
        removed: &mut Vec<FileRange>,
        relocated_and_dying_addresses: &mut Vec<PhysicalAddress>,
    ) -> Result<PlannedExistingGroup, Error> {
        if addr == root_addr {
            if increment > 0 || decrement > 0 {
                return Err(Error::EditUnsupported(
                    "cannot relocate an undersized object header with multiple hard links",
                ));
            }
            replacement::require_single_link_for_relocation(chunks)?;
            removed.extend(chunks.spans());
            relocated_and_dying_addresses.push(addr);
            return Ok(PlannedExistingGroup::RelocateRoot { placement });
        }

        let path = self.register_undersized_non_root_relocation(
            addr,
            chunks,
            paths,
            increment,
            decrement,
            opened,
            existing_groups,
            path_addresses,
            relocation_state,
            removed,
            relocated_and_dying_addresses,
        )?;
        Ok(PlannedExistingGroup::RelocateNonRoot { path, placement })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "registers a non-root relocation and cascades to its parent group in Phase 0"
    )]
    fn register_undersized_non_root_relocation(
        &self,
        addr: PhysicalAddress,
        chunks: &ObjectHeaderChunks,
        paths: &BTreeSet<ObjectPathBuf>,
        increment: u32,
        decrement: u32,
        opened: &OpenedSource<'_>,
        existing_groups: &mut BTreeMap<PhysicalAddress, StagedGroupOps<'_>>,
        path_addresses: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
        relocation_state: &mut GroupRelocationState,
        removed: &mut Vec<FileRange>,
        relocated_and_dying_addresses: &mut Vec<PhysicalAddress>,
    ) -> Result<ObjectPathBuf, Error> {
        if increment > 0 || decrement > 0 || paths.len() > 1 {
            return Err(Error::EditUnsupported(
                "cannot relocate an undersized object header with multiple hard links",
            ));
        }
        replacement::require_single_link_for_relocation(chunks)?;
        let path = paths
            .iter()
            .next()
            .cloned()
            .ok_or_else(|| FormatError::Internal("relocating object has no path".into()))?;
        let Some((parent_path, leaf)) = path.split_leaf() else {
            return Err(FormatError::Internal(
                "non-root undersized relocation unexpectedly targeted root".into(),
            )
            .into());
        };
        let parent_addr = resolve_cached_path(
            path_addresses,
            &parent_path,
            opened,
            self.context.superblock(),
            self.context.widths(),
        )?;
        if parent_addr == addr {
            return Err(Error::EditUnsupported(
                "cannot relocate an undersized object header that links to itself",
            ));
        }
        if relocation_state.planned_objects.contains(&parent_addr) {
            return Err(FormatError::Internal(
                "undersized relocation targeted an object that was already planned".into(),
            )
            .into());
        }
        let cached_parent_chunks = if existing_groups
            .get(&parent_addr)
            .and_then(|ops| ops.cached_chunks.as_ref())
            .is_some()
        {
            None
        } else if let Some(parent_chunks) = relocation_state.discovered_chunks.remove(&parent_addr)
        {
            Some(parent_chunks)
        } else {
            Some(self.read_fixed_header_chunks(parent_addr)?)
        };
        let parent_entry = existing_groups.entry(parent_addr).or_default();
        parent_entry.paths.insert(parent_path);
        parent_entry.repoints.push((leaf, path.clone()));
        if parent_entry.cached_chunks.is_none() {
            parent_entry.cached_chunks = cached_parent_chunks;
        }
        removed.extend(chunks.spans());
        relocated_and_dying_addresses.push(addr);
        Ok(path)
    }

    fn plan_dataset_ops_for_object<'a>(
        &self,
        header_addr: PhysicalAddress,
        chunks: &ObjectHeaderChunks,
        original_region: &OhRegion,
        dataset_ops: Vec<StagedDatasetOp<'a>>,
    ) -> Result<PlannedDatasetWrite<'a>, Error> {
        if dataset_ops.is_empty() {
            return Ok(PlannedDatasetWrite::None);
        }
        let has_writes = dataset_ops
            .iter()
            .any(|op| matches!(op, StagedDatasetOp::Write { .. }));
        let has_appends = dataset_ops
            .iter()
            .any(|op| matches!(op, StagedDatasetOp::Append { .. }));
        match (has_writes, has_appends) {
            (true, false) => {
                let writes = dataset_ops
                    .into_iter()
                    .filter_map(|op| match op {
                        StagedDatasetOp::Write { id, values, .. } => Some((id, values)),
                        StagedDatasetOp::Append { .. } => None,
                    })
                    .collect();
                self.plan_dataset_write_for_object(header_addr, chunks, original_region, writes)
            }
            (false, true) => {
                let appends = dataset_ops
                    .into_iter()
                    .filter_map(|op| match op {
                        StagedDatasetOp::Append { id, builder, .. } => Some((id, builder)),
                        StagedDatasetOp::Write { .. } => None,
                    })
                    .collect();
                self.plan_chunked_append_for_object(chunks, original_region, appends)
            }
            (true, true) => {
                self.plan_mixed_dataset_ops_for_object(chunks, original_region, dataset_ops)
            }
            (false, false) => Ok(PlannedDatasetWrite::None),
        }
    }

    fn plan_chunked_append_for_object<'a>(
        &self,
        chunks: &ObjectHeaderChunks,
        original_region: &OhRegion,
        appends: Vec<(AppendId, &'a AppendBuilder)>,
    ) -> Result<PlannedDatasetWrite<'a>, Error> {
        let widths = self.context.widths();
        let base = self.context.address_map();
        let opened = self.opened_source();
        let inspection = AppendHeaderInspection::parse(original_region, widths)?;
        inspection.require_partial_tail_index()?;
        let committed_dim0 = inspection.current_dim0();
        let mut current_dim = committed_dim0;
        let mut append_ids = Vec::with_capacity(appends.len());
        let mut first_options = None;

        for (id, builder) in appends {
            let new_elems = inspection.validate_builder(builder)?;
            current_dim = inspection.checked_grown_dim(current_dim, new_elems)?;
            if first_options.is_none() {
                first_options = Some(builder.options());
            }
            append_ids.push(id);
        }

        let new_dim = current_dim;
        if let Some(target) = self.libver_target
            && inspection.uses_v1_btree()
        {
            target.require_chunked_storage()?;
        }
        if let Some(options) = first_options {
            inspection.require_partial_tail_allowed(committed_dim0, options)?;
        }
        inspection.require_consistent_index(&opened, widths)?;
        let (kept_chunks, partial_tail) = inspection.plan_dense_existing_chunks(&opened, widths)?;
        if new_dim % inspection.chunk_elems() != 0 && inspection.padding_is_unknown() {
            return Err(FormatError::UnreadableFillValue.into());
        }

        let index = inspection.plan_index(widths, new_dim)?;
        let chunk_dims_u32 = inspection.chunk_dims_u32()?;
        let new_dataspace_body = inspection.new_dataspace_body(widths, new_dim)?;
        let placeholder = inspection.placeholder_layout(widths, &index)?;

        let kept_ranges = kept_chunks
            .iter()
            .map(|chunk| {
                FileRange::new(base.to_physical(chunk.address).ok()?, chunk.stored_size).ok()
            })
            .collect::<Option<Vec<_>>>();
        let mut old_storage_spans = Vec::new();
        if let Some(kept_ranges) = kept_ranges {
            let old_tail_range = partial_tail.as_ref().and_then(|tail| {
                let range = tail.allocation.range();
                (range.end().get() <= self.image.len()
                    && !chunks.any_span_overlaps(range)
                    && !kept_ranges.iter().any(|kept| kept.overlaps(range)))
                .then_some(range)
            });
            if let Some(index_spans) = self.chunked_index_spans_for_layout(inspection.layout())
                && index_spans
                    .iter()
                    .all(|range| !chunks.any_span_overlaps(*range))
                && !kept_ranges
                    .iter()
                    .any(|kept| reclaim::any_sorted_range_overlaps(&index_spans, *kept))
                && old_tail_range
                    .is_none_or(|tail| !reclaim::any_sorted_range_overlaps(&index_spans, tail))
            {
                let mut data_ranges = kept_ranges;
                if let Some(tail) = old_tail_range {
                    data_ranges.push(tail);
                }
                self.collect_chunk_index_free_spans(
                    &data_ranges,
                    index_spans,
                    FreeClass::Dead,
                    &mut old_storage_spans,
                );
            }
            if let Some(tail) = old_tail_range {
                old_storage_spans.push((tail, FreeClass::Page(PageType::Raw)));
            }
        }

        let flags = inspection.flags();
        let element_size = inspection.element_size();
        let raw_size = inspection.raw_size();
        let has_filters = inspection.has_filters();
        let encoder = inspection.into_encoder();

        Ok(PlannedDatasetWrite::ChunkedAppend {
            append: Box::new(PlannedChunkedAppend {
                encoder,
                index,
                chunk_dims_u32,
                flags,
                element_size,
                raw_size,
                has_filters,
                new_dataspace_body: Some(new_dataspace_body),
                base_write: None,
                append_ids,
                kept_chunks,
                partial_tail: partial_tail.map(|tail| tail.chunk),
                current_dim: committed_dim0,
                new_dim,
                old_storage_spans,
            }),
            placeholder: Box::new(placeholder),
        })
    }

    fn plan_mixed_dataset_ops_for_object<'a>(
        &self,
        chunks: &ObjectHeaderChunks,
        original_region: &OhRegion,
        dataset_ops: Vec<StagedDatasetOp<'a>>,
    ) -> Result<PlannedDatasetWrite<'a>, Error> {
        let widths = self.context.widths();
        let opened = self.opened_source();
        let mut overwrite_inspection: Option<OverwriteHeaderInspection> = None;
        let mut append_inspection: Option<AppendHeaderInspection<'_>> = None;
        let mut active_write: Option<(OverwriteId, &'a ValueOverwrite)> = None;
        let mut trailing_appends: Vec<AppendId> = Vec::new();
        let mut checked_existing_grid = false;
        let mut grown_dim: Option<u64> = None;

        for op in dataset_ops {
            match op {
                StagedDatasetOp::Write { id, values, .. } => {
                    let insp = match &overwrite_inspection {
                        Some(insp) => insp,
                        None => overwrite_inspection
                            .insert(OverwriteHeaderInspection::parse(original_region, widths)?),
                    };
                    if let Some(current) = grown_dim {
                        insp.require_compatible_with_dim(values, current)?;
                    } else {
                        insp.require_compatible(values)?;
                    }
                    active_write = Some((id, values));
                    trailing_appends.clear();
                }
                StagedDatasetOp::Append { id, builder, .. } => {
                    let insp = match &append_inspection {
                        Some(insp) => insp,
                        None => {
                            let parsed = AppendHeaderInspection::parse(original_region, widths)?;
                            parsed.require_consistent_index(&opened, widths)?;
                            append_inspection.insert(parsed)
                        }
                    };
                    let current = grown_dim.unwrap_or_else(|| insp.current_dim0());
                    if active_write.is_none() && !checked_existing_grid {
                        insp.require_partial_tail_allowed(current, builder.options())?;
                        insp.plan_dense_existing_chunks(&opened, widths)?;
                        checked_existing_grid = true;
                    }
                    let new_elems = insp.validate_builder(builder)?;
                    grown_dim = Some(insp.checked_grown_dim(current, new_elems)?);
                    trailing_appends.push(id);
                }
            }
        }

        let Some(inspection) = append_inspection else {
            return Err(FormatError::Internal(
                "mixed dataset operations contained no append inspection".into(),
            )
            .into());
        };
        let Some((write_id, write_values)) = active_write else {
            return Err(FormatError::Internal(
                "mixed dataset operations contained no overwrite".into(),
            )
            .into());
        };

        let committed_dim0 = inspection.current_dim0();
        if let Some(target) = self.libver_target
            && inspection.uses_v1_btree()
        {
            target.require_chunked_storage()?;
        }
        let new_dim = grown_dim.unwrap_or(committed_dim0);
        if !new_dim.is_multiple_of(inspection.chunk_elems()) && inspection.padding_is_unknown() {
            return Err(FormatError::UnreadableFillValue.into());
        }

        let index = inspection.plan_index(widths, new_dim)?;
        let chunk_dims_u32 = inspection.chunk_dims_u32()?;
        let new_dataspace_body = (new_dim != committed_dim0)
            .then(|| inspection.new_dataspace_body(widths, new_dim))
            .transpose()?;
        let placeholder = inspection.placeholder_layout(widths, &index)?;
        let old_storage_spans = self
            .chunked_storage_spans_for_layout(inspection.layout(), inspection.dataspace())
            .filter(|spans| {
                spans
                    .iter()
                    .all(|(range, _)| !chunks.any_span_overlaps(*range))
            })
            .unwrap_or_default();

        let flags = inspection.flags();
        let element_size = inspection.element_size();
        let raw_size = inspection.raw_size();
        let has_filters = inspection.has_filters();
        let encoder = inspection.into_encoder();

        Ok(PlannedDatasetWrite::ChunkedAppend {
            append: Box::new(PlannedChunkedAppend {
                encoder,
                index,
                chunk_dims_u32,
                flags,
                element_size,
                raw_size,
                has_filters,
                new_dataspace_body,
                base_write: Some(BaseOverwriteSource {
                    source: write_id,
                    deferred: !write_values.elements_resolved(),
                }),
                append_ids: trailing_appends,
                kept_chunks: Vec::new(),
                partial_tail: None,
                current_dim: 0,
                new_dim,
                old_storage_spans,
            }),
            placeholder: Box::new(placeholder),
        })
    }

    fn plan_dataset_write_for_object<'a>(
        &self,
        header_addr: PhysicalAddress,
        chunks: &ObjectHeaderChunks,
        original_region: &OhRegion,
        mut writes: Vec<(OverwriteId, &'a ValueOverwrite)>,
    ) -> Result<PlannedDatasetWrite<'a>, Error> {
        let Some((last_id, last_values)) = writes.pop() else {
            return Ok(PlannedDatasetWrite::None);
        };
        let widths = self.context.widths();
        let base = self.context.address_map();
        let inspection = OverwriteHeaderInspection::parse(original_region, widths)?;
        for (_, values) in &writes {
            inspection.require_compatible(values)?;
        }
        inspection.require_compatible(last_values)?;

        let (version, decoded_layout) = inspection.decode_layout(original_region, widths)?;
        match decoded_layout {
            OverwriteLayout::Compact => {
                if last_values.elements_resolved() {
                    Ok(PlannedDatasetWrite::CompactReady(last_values.raw()))
                } else {
                    Ok(PlannedDatasetWrite::CompactDeferred {
                        source: last_id,
                        dry_run_raw: last_values.raw(),
                    })
                }
            }
            OverwriteLayout::Contiguous {
                address: data_addr,
                size: data_size,
            } => {
                let same_length_addr = data_addr.and_then(|stored| {
                    if data_size != last_values.raw().len() as u64 {
                        return None;
                    }
                    let start = base.to_physical(stored).ok()?;
                    start
                        .checked_add(data_size)
                        .is_ok_and(|end| end.get() <= self.image.len())
                        .then_some(start)
                });
                if let Some(data_addr) = same_length_addr {
                    return Ok(PlannedDatasetWrite::ContiguousInPlace(
                        ContiguousInPlaceWrite {
                            header_addr,
                            data_addr,
                            size: data_size,
                            source: last_id,
                            deferred: !last_values.elements_resolved(),
                        },
                    ));
                }

                let old_extent = data_addr
                    .filter(|_| data_size > 0)
                    .map(|address| FileRange::new(base.to_physical(address)?, data_size))
                    .transpose()?
                    .filter(|extent| {
                        extent.end().get() <= self.image.len() && !chunks.any_span_overlaps(*extent)
                    });
                Ok(PlannedDatasetWrite::ContiguousAllocate {
                    version,
                    source: last_id,
                    raw_len: last_values.raw().len() as u64,
                    old_extent,
                })
            }
            OverwriteLayout::Chunked(dl) => {
                let (overwrite, pipeline_message) =
                    inspection.prepare_chunked(original_region, &dl, &last_values.dt, widths)?;
                if let Some(target) = self.libver_target
                    && version == LayoutVersion::Three
                {
                    target.require_chunked_storage()?;
                }
                if inspection.dataspace().dimensions().contains(&0) {
                    return Ok(PlannedDatasetWrite::None);
                }

                let placeholder =
                    overwrite.placeholder_layout(widths, pipeline_message.is_some())?;
                let old_chunk_spans = self
                    .chunked_storage_spans_for_layout(&dl, inspection.dataspace())
                    .filter(|spans| {
                        spans
                            .iter()
                            .all(|(range, _)| !chunks.any_span_overlaps(*range))
                    })
                    .unwrap_or_default();

                Ok(PlannedDatasetWrite::Chunked {
                    write: Box::new(PlannedChunkedWrite {
                        overwrite,
                        pipeline_message,
                        source: last_id,
                        deferred: !last_values.elements_resolved(),
                        old_chunk_spans,
                    }),
                    placeholder: Box::new(placeholder),
                })
            }
        }
    }

    fn group_fixed_header_ops<'a>(
        &'a self,
        opened: &OpenedSource<'_>,
    ) -> Result<GroupedStagedOps<'a>, Error> {
        for group in self.staged.groups() {
            if group.path.is_empty() {
                return Err(Error::EditUnsupported("cannot create the root group"));
            }
        }
        for (path, _) in self.staged.dataset_attrs() {
            if path.is_empty() {
                return Err(Error::EditUnsupported(
                    "cannot set a dataset attribute on the root group\n\
                     HINT: set a group attribute instead",
                ));
            }
        }
        for entry in self.staged.writes() {
            if entry.path.split_leaf().is_none() {
                return Err(Error::EditUnsupported("cannot overwrite the root group"));
            }
        }
        for entry in self.staged.appends() {
            if entry.path.split_leaf().is_none() {
                return Err(Error::AppendUnsupported("cannot append to the root group"));
            }
            if entry.op.dt_conflict() {
                return Err(Error::AppendUnsupported(
                    "one append mixes element types\n\
                     HINT: use one element type per append",
                ));
            }
        }

        for StagedCopy { src, dst, .. } in self.staged.copies() {
            if src.is_empty() {
                return Err(Error::EditUnsupported("cannot copy the root group"));
            }
            if dst.split_leaf().is_none() {
                return Err(Error::EditUnsupported("copy destination path is empty"));
            }
            if dst.starts_with(src) {
                return Err(Error::EditUnsupported(
                    "cannot copy an object into itself or its own subtree",
                ));
            }
        }
        for StagedCrossCopy { dst, .. } in self.staged.cross_copies() {
            if dst.split_leaf().is_none() {
                return Err(Error::EditUnsupported("copy destination path is empty"));
            }
        }

        let mut new_groups: BTreeMap<ObjectPathBuf, PlannedGroupSpec> = BTreeMap::new();
        let mut copy_destinations: BTreeSet<ObjectPathBuf> = BTreeSet::new();
        let mut add_targets: Vec<ObjectPathBuf> = Vec::new();
        for group in self.staged.groups() {
            match new_groups.entry(group.path.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(PlannedGroupSpec {
                        link_phase_change: group.link_phase_change.unwrap_or_default(),
                        link_creation_order: group.link_creation_order.unwrap_or_default(),
                        order: group.order,
                    });
                    add_targets.push(group.path.clone());
                }
                Entry::Occupied(mut slot) => {
                    let spec = slot.get_mut();
                    if let Some(policy) = group.link_phase_change {
                        spec.link_phase_change = policy;
                    }
                    if let Some(order) = group.link_creation_order {
                        spec.link_creation_order = order;
                    }
                }
            }
        }
        for StagedDataset {
            parent,
            dataset: fd,
            ..
        } in self.staged.datasets()
        {
            add_targets.push(parent.join(&fd.name));
        }
        for link in self.staged.symbolic_links() {
            add_targets.push(link.parent.join(&link.name));
        }
        for committed in self.staged.committed_datatypes() {
            add_targets.push(committed.parent.join(&committed.name));
        }
        for StagedCopy { dst, .. } in self.staged.copies() {
            copy_destinations.insert(dst.clone());
            add_targets.push(dst.clone());
        }
        for StagedCrossCopy { dst, .. } in self.staged.cross_copies() {
            copy_destinations.insert(dst.clone());
            add_targets.push(dst.clone());
        }

        replacement::validate_replacement_conflicts(&self.staged, &new_groups, &add_targets)?;

        let superblock = self.context.superblock();
        let widths = self.context.widths();
        let base = self.context.address_map();
        let mut path_addresses: BTreeMap<ObjectPathBuf, PhysicalAddress> = BTreeMap::new();
        let mut existing_groups: BTreeMap<PhysicalAddress, StagedGroupOps<'a>> = BTreeMap::new();
        let mut existing_non_groups: BTreeMap<PhysicalAddress, StagedObjectOps<'a>> =
            BTreeMap::new();
        let mut new_group_attrs: BTreeMap<ObjectPathBuf, Vec<&'a AttrOp>> = BTreeMap::new();
        let mut write_targets: BTreeSet<ObjectPathBuf> = BTreeSet::new();
        let mut same_file_copies: Vec<CopyTree> = Vec::with_capacity(self.staged.copies().len());
        let mut planned_copies: Vec<PlannedCopy> =
            Vec::with_capacity(self.staged.copies().len() + self.staged.cross_copies().len());
        let mut stage_3a_increments: BTreeMap<PhysicalAddress, u32> = BTreeMap::new();

        let shared_table = if self.staged.copies().is_empty() {
            None
        } else {
            self.shared_message_table()?
        };

        for StagedCopy { src, dst, order } in self.staged.copies() {
            let Some((parent, leaf)) = dst.split_leaf() else {
                return Err(Error::EditUnsupported("copy destination path is empty"));
            };
            let src_addr =
                resolve_cached_path(&mut path_addresses, src, opened, superblock, widths)?;
            let tree = Self::read_copy_subtree(
                opened,
                AccessMode::ReadWrite,
                ObjectId::new(src_addr),
                SharedCopyMode::InlineSharedHeap(shared_table.as_ref()),
                widths,
            )?;
            if let Some(target) = self.libver_target {
                tree.check_libver(opened, target, shared_table.as_ref())?;
            }
            let Some(users) = tree.datatype_users(widths)? else {
                return Err(Error::EditUnsupported(
                    "the copy's committed-datatype users cannot be established",
                ));
            };
            for (rel_addr, count) in users.users() {
                let dt_addr = base.to_physical(rel_addr)?;
                let delta = u32::try_from(count.get()).map_err(|_overflow| {
                    Error::EditUnsupported(
                        "the planned reference count does not fit its stored field",
                    )
                })?;
                let entry = stage_3a_increments.entry(dt_addr).or_insert(0);
                add_reference_increment(entry, delta)?;
            }
            let id = CopyId::SameFile(same_file_copies.len());
            same_file_copies.push(tree);
            planned_copies.push(PlannedCopy {
                parent: parent.clone(),
                dst: dst.clone(),
                leaf: leaf.clone(),
                id,
                order: *order,
            });
            if !new_groups.contains_key(&parent) {
                let parent_addr =
                    resolve_cached_path(&mut path_addresses, &parent, opened, superblock, widths)?;
                let entry = existing_groups.entry(parent_addr).or_default();
                entry.paths.insert(parent);
                entry.added_links.push(StagedChildLink {
                    order: *order,
                    link: ChildLink::Hard {
                        path: dst.clone(),
                        leaf,
                    },
                });
            }
        }

        for (index, StagedCrossCopy { dst, tree, order }) in
            self.staged.cross_copies().iter().enumerate()
        {
            let Some((parent, leaf)) = dst.split_leaf() else {
                return Err(Error::EditUnsupported("copy destination path is empty"));
            };
            tree.require_foreign_datatype_users_absent()?;
            if let Some(target) = self.libver_target {
                tree.check_libver(opened, target, None)?;
            }
            planned_copies.push(PlannedCopy {
                parent: parent.clone(),
                dst: dst.clone(),
                leaf: leaf.clone(),
                id: CopyId::CrossFile(index),
                order: *order,
            });
            if !new_groups.contains_key(&parent) {
                let parent_addr =
                    resolve_cached_path(&mut path_addresses, &parent, opened, superblock, widths)?;
                let entry = existing_groups.entry(parent_addr).or_default();
                entry.paths.insert(parent);
                entry.added_links.push(StagedChildLink {
                    order: *order,
                    link: ChildLink::Hard {
                        path: dst.clone(),
                        leaf,
                    },
                });
            }
        }

        for include_refs in [false, true] {
            for StagedDataset {
                parent,
                dataset: fd,
                order,
                ..
            } in self.staged.datasets()
            {
                if fd.storage.reference_targets().is_some() != include_refs
                    || new_groups.contains_key(parent)
                {
                    continue;
                }
                let addr =
                    resolve_cached_path(&mut path_addresses, parent, opened, superblock, widths)?;
                let entry = existing_groups.entry(addr).or_default();
                entry.paths.insert(parent.clone());
                entry.added_links.push(StagedChildLink {
                    order: *order,
                    link: ChildLink::Hard {
                        path: parent.join(&fd.name),
                        leaf: fd.name.clone(),
                    },
                });
            }
        }

        for (path, spec) in &new_groups {
            let Some((parent, leaf)) = path.split_leaf() else {
                return Err(Error::EditUnsupported("cannot create the root group"));
            };
            if new_groups.contains_key(&parent) {
                continue;
            }
            let addr =
                resolve_cached_path(&mut path_addresses, &parent, opened, superblock, widths)?;
            let entry = existing_groups.entry(addr).or_default();
            entry.paths.insert(parent);
            entry.added_links.push(StagedChildLink {
                order: spec.order,
                link: ChildLink::Hard {
                    path: path.clone(),
                    leaf,
                },
            });
        }

        for link in self.staged.symbolic_links() {
            if new_groups.contains_key(&link.parent) {
                continue;
            }
            let addr = resolve_cached_path(
                &mut path_addresses,
                &link.parent,
                opened,
                superblock,
                widths,
            )?;
            let entry = existing_groups.entry(addr).or_default();
            entry.paths.insert(link.parent.clone());
            entry.added_links.push(StagedChildLink {
                order: link.order,
                link: ChildLink::Symbolic {
                    leaf: &link.name,
                    target: &link.target,
                },
            });
        }

        for committed in self.staged.committed_datatypes() {
            if new_groups.contains_key(&committed.parent) {
                continue;
            }
            let addr = resolve_cached_path(
                &mut path_addresses,
                &committed.parent,
                opened,
                superblock,
                widths,
            )?;
            let entry = existing_groups.entry(addr).or_default();
            entry.paths.insert(committed.parent.clone());
            entry.added_links.push(StagedChildLink {
                order: committed.order,
                link: ChildLink::Hard {
                    path: committed.parent.join(&committed.name),
                    leaf: committed.name.clone(),
                },
            });
        }

        for deleted in self.staged.deletes() {
            let Some((parent, leaf)) = deleted.split_leaf() else {
                return Err(Error::EditUnsupported("cannot delete the root group"));
            };
            let addr =
                resolve_cached_path(&mut path_addresses, &parent, opened, superblock, widths)?;
            let entry = existing_groups.entry(addr).or_default();
            entry.paths.insert(parent);
            if !new_groups.contains_key(deleted)
                && self.staged.dataset_at(deleted).is_none()
                && !self.staged.has_symbolic_link_at(deleted)
                && !self.staged.has_committed_datatype_at(deleted)
                && !copy_destinations.contains(deleted)
            {
                entry.has_unreplaced_deletes = true;
            }
            entry.deleted_leaves.push((deleted.clone(), leaf));
        }

        for (path, op) in self.staged.group_attrs() {
            if new_groups.contains_key(path) {
                new_group_attrs.entry(path.clone()).or_default().push(op);
                continue;
            }
            let addr = resolve_cached_path(&mut path_addresses, path, opened, superblock, widths)?;
            let entry = existing_groups.entry(addr).or_default();
            entry.paths.insert(path.clone());
            entry.attr_ops.push(op);
        }

        for (path, op) in self.staged.dataset_attrs() {
            write_targets.insert(path.clone());
            let addr = resolve_cached_path(&mut path_addresses, path, opened, superblock, widths)?;
            if let Some(group_entry) = existing_groups.get_mut(&addr) {
                group_entry.paths.insert(path.clone());
                group_entry.attr_ops.push(op);
            } else {
                let entry = existing_non_groups.entry(addr).or_default();
                entry.paths.insert(path.clone());
                entry.attr_ops.push(op);
            }
        }

        for (index, entry) in self.staged.writes().iter().enumerate() {
            write_targets.insert(entry.path.clone());
            let addr =
                resolve_cached_path(&mut path_addresses, &entry.path, opened, superblock, widths)?;
            let ops = existing_non_groups.entry(addr).or_default();
            ops.paths.insert(entry.path.clone());
            ops.dataset_ops.push(StagedDatasetOp::Write {
                id: OverwriteId::new(index),
                values: &entry.op,
                order: entry.order,
            });
        }

        for (index, entry) in self.staged.appends().iter().enumerate() {
            if entry.op.raw().is_empty() {
                continue;
            }
            write_targets.insert(entry.path.clone());
            let addr =
                resolve_cached_path(&mut path_addresses, &entry.path, opened, superblock, widths)?;
            let ops = existing_non_groups.entry(addr).or_default();
            ops.paths.insert(entry.path.clone());
            ops.dataset_ops.push(StagedDatasetOp::Append {
                id: AppendId::new(index),
                builder: &entry.op,
                order: entry.order,
            });
        }

        for ops in existing_non_groups.values_mut() {
            if ops.dataset_ops.len() > 1 {
                ops.dataset_ops.sort_by_key(StagedDatasetOp::order);
            }
        }

        Ok(GroupedStagedOps {
            new_groups,
            new_group_attrs,
            same_file_copies,
            planned_copies,
            stage_3a_increments,
            add_targets,
            write_targets,
            existing_groups,
            existing_non_groups,
            path_addresses,
        })
    }
}

fn apply_non_group_object(
    phase_one: &mut FixedHeaderPhaseOne<'_>,
    object: PlannedObjectUpdate,
    timestamp_update: TimestampUpdate,
    placed_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
    overwrites: &mut OverwritePayloads,
    append_payloads: &mut AppendPayloads,
    relocated_paths: &mut BTreeMap<ObjectPathBuf, ObjectId>,
    switches: &mut FixedHeaderSwitches,
) -> Result<(), Error> {
    match object {
        PlannedObjectUpdate::DataOnly {
            write,
            decrement_revision,
        } => {
            queue_contiguous_in_place_write(phase_one, overwrites, write, switches)?;
            if let Some(revision) = decrement_revision {
                revision.write_phase_one(phase_one, switches)?;
            }
            Ok(())
        }
        PlannedObjectUpdate::ReadyHeader {
            revision,
            contiguous_write,
            old_dense_spans,
        } => {
            if let Some(write) = contiguous_write {
                queue_contiguous_in_place_write(phase_one, overwrites, write, switches)?;
            }
            revision.write_phase_one(phase_one, switches)?;
            switches.freed.extend(old_dense_spans);
            Ok(())
        }
        PlannedObjectUpdate::RelocateReady(relocate) => {
            let RelocateReadyObject {
                old_addr,
                path,
                region,
                old_header_spans,
                contiguous_write,
                old_dense_spans,
            } = *relocate;
            if let Some(write) = contiguous_write {
                queue_contiguous_in_place_write(phase_one, overwrites, write, switches)?;
            }
            let engine = phase_one.engine_mut()?;
            let new_id = place_continuation_capable_header(engine, &region, timestamp_update)?;
            if let Some(heaps) = engine.vl_overwrite_heaps.remove(&old_addr) {
                engine
                    .vl_overwrite_heaps
                    .insert(new_id.header_address(), heaps);
            }
            relocated_paths.insert(path, new_id);
            switches
                .freed
                .extend(engine.object_header_free_spans(&old_header_spans)?);
            switches.freed.extend(old_dense_spans);
            Ok(())
        }
        PlannedObjectUpdate::NeedsPlacement(update) => {
            let NeedsPlacementUpdate {
                header_addr,
                chunks,
                mut base_region,
                attrs,
                ensure_attr_info,
                write,
                retention,
                increment,
                decrement,
                relocate_path,
                old_dense_spans,
            } = *update;
            match write {
                DeferredHeaderWrite::None => {}
                DeferredHeaderWrite::ContiguousInPlace(contiguous) => {
                    queue_contiguous_in_place_write(phase_one, overwrites, contiguous, switches)?;
                }
                DeferredHeaderWrite::CompactDeferred { source } => {
                    let engine = phase_one.engine_mut()?;
                    let raw =
                        engine.resolve_overwrite_bytes(header_addr, overwrites.take(source))?;
                    base_region = object_header::rebuild_compact_layout_region(&base_region, &raw)?;
                }
                DeferredHeaderWrite::ContiguousAllocate {
                    version,
                    source,
                    old_extent,
                } => {
                    let engine = phase_one.engine_mut()?;
                    let raw =
                        engine.resolve_overwrite_bytes(header_addr, overwrites.take(source))?;
                    let stored_addr = if raw.is_empty() {
                        None
                    } else {
                        let new_data_addr =
                            engine.alloc_or_append_typed(&raw, AllocationClass::Raw)?;
                        Some(
                            engine
                                .context
                                .address_map()
                                .to_stored(PhysicalAddress::new(new_data_addr))?,
                        )
                    };
                    let layout = write::DataLayout::contiguous(
                        version,
                        stored_addr,
                        raw.len() as u64,
                        base_region.widths(),
                    )?;
                    let splice = base_region.splice_first(MessageType::DATA_LAYOUT)?.ok_or(
                        Error::EditUnsupported("contiguous dataset header has no data layout"),
                    )?;
                    base_region = base_region.with_bytes(splice.replace_typed_body(layout)?);
                    if let Some(extent) = old_extent {
                        switches
                            .freed
                            .push((extent, FreeClass::Page(PageType::Raw)));
                    }
                }
                DeferredHeaderWrite::Chunked(chunked) => {
                    let PlannedChunkedWrite {
                        overwrite,
                        pipeline_message,
                        source,
                        deferred,
                        old_chunk_spans,
                    } = *chunked;
                    let engine = phase_one.engine_mut()?;
                    let raw = if deferred {
                        engine.resolve_overwrite_bytes(header_addr, overwrites.take(source))?
                    } else {
                        overwrites.take(source).into_prepared()?
                    };
                    let encoded = overwrite.prepare_chunks(&raw)?;
                    drop(raw);
                    let layout = engine.place_chunked_overwrite_layout(
                        &overwrite,
                        pipeline_message.as_deref(),
                        &encoded,
                    )?;
                    drop(encoded);
                    base_region =
                        dataset::replace_layout_message(&base_region, layout.as_prepared())?;
                    switches.freed.extend(old_chunk_spans);
                }
                DeferredHeaderWrite::ChunkedAppend(append) => {
                    let PlannedChunkedAppend {
                        encoder,
                        index,
                        chunk_dims_u32,
                        flags,
                        element_size,
                        raw_size,
                        has_filters,
                        new_dataspace_body,
                        base_write,
                        append_ids,
                        kept_chunks,
                        partial_tail,
                        current_dim,
                        new_dim,
                        old_storage_spans,
                    } = *append;
                    let engine = phase_one.engine_mut()?;
                    let encoded = match base_write {
                        None => {
                            let raw = append_payloads.take_concatenated(&append_ids);
                            let chunks = encoder.encode_chunks(
                                &engine.opened_source(),
                                partial_tail.as_ref(),
                                current_dim,
                                new_dim,
                                &raw,
                            )?;
                            drop(raw);
                            chunks
                        }
                        Some(BaseOverwriteSource { source, deferred }) => {
                            let mut raw = if deferred {
                                engine
                                    .resolve_overwrite_bytes(header_addr, overwrites.take(source))?
                            } else {
                                overwrites.take(source).into_prepared()?
                            };
                            if !append_ids.is_empty() {
                                let tail = append_payloads.take_concatenated(&append_ids);
                                raw.extend_from_slice(&tail);
                            }
                            let chunks = encoder.encode_chunks(
                                &engine.opened_source(),
                                None,
                                0,
                                new_dim,
                                &raw,
                            )?;
                            drop(raw);
                            chunks
                        }
                    };
                    let layout = engine.place_appended_chunks_layout(
                        flags,
                        &chunk_dims_u32,
                        element_size,
                        raw_size,
                        has_filters,
                        &index,
                        &kept_chunks,
                        &encoded,
                    )?;
                    if let Some(ds_body) = new_dataspace_body {
                        base_region = dataset::replace_dataspace_message(&base_region, &ds_body)?;
                    }
                    base_region = dataset::replace_layout_message(&base_region, layout)?;
                    drop(encoded);
                    switches.freed.extend(old_storage_spans);
                }
            }

            if let Some(attrs) = attrs {
                let engine = phase_one.engine_mut()?;
                engine.place_edited_attrs(&mut base_region, attrs, placed_paths)?;
            }
            if ensure_attr_info {
                attributes::ensure_attribute_info(&mut base_region)?;
            }

            if let Some(path) = relocate_path {
                let old_header_spans = chunks.spans();
                let engine = phase_one.engine_mut()?;
                let new_id =
                    place_continuation_capable_header(engine, &base_region, timestamp_update)?;
                if let Some(heaps) = engine.vl_overwrite_heaps.remove(&header_addr) {
                    engine
                        .vl_overwrite_heaps
                        .insert(new_id.header_address(), heaps);
                }
                relocated_paths.insert(path, new_id);
                switches
                    .freed
                    .extend(engine.object_header_free_spans(&old_header_spans)?);
            } else {
                let revision = PreparedHeaderRevision::plan(
                    &chunks,
                    &base_region,
                    SwitchStage::ObjectAndLink,
                    increment,
                    decrement,
                    retention,
                    timestamp_update,
                )?
                .ok_or_else(|| {
                    Error::from(FormatError::Internal(
                        "placed object header unexpectedly requires relocating an \
                         undersized first block"
                            .into(),
                    ))
                })?;
                revision.write_phase_one(phase_one, switches)?;
            }
            switches.freed.extend(old_dense_spans);
            Ok(())
        }
    }
}

fn apply_existing_group(
    phase_one: &mut FixedHeaderPhaseOne<'_>,
    existing_group: PlannedExistingGroup,
    timestamp_update: TimestampUpdate,
    placed_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
    relocated_paths: &mut BTreeMap<ObjectPathBuf, ObjectId>,
    switches: &mut FixedHeaderSwitches,
) -> Result<(), Error> {
    match existing_group {
        PlannedExistingGroup::FixedReady {
            revision,
            old_storage_spans,
        } => {
            revision.write_phase_one(phase_one, switches)?;
            switches.freed.extend(old_storage_spans);
            Ok(())
        }
        PlannedExistingGroup::FixedPlacement(placement) => {
            let FinalizedExistingGroup {
                chunks,
                region,
                switch_stage,
                increment,
                decrement,
                old_storage_spans,
            } = finalize_existing_group_region(
                phase_one,
                *placement,
                placed_paths,
                relocated_paths,
            )?;
            let revision = PreparedHeaderRevision::plan(
                &chunks,
                &region,
                switch_stage,
                increment,
                decrement,
                ChunkZeroRetention::None,
                timestamp_update,
            )?
            .ok_or_else(|| {
                Error::from(FormatError::Internal(
                    "placed group header unexpectedly requires relocating an undersized \
                     first block"
                        .into(),
                ))
            })?;
            revision.write_phase_one(phase_one, switches)?;
            switches.freed.extend(old_storage_spans);
            Ok(())
        }
        PlannedExistingGroup::RelocateNonRoot { path, placement } => {
            let FinalizedExistingGroup {
                chunks,
                region,
                switch_stage: _,
                increment: _,
                decrement: _,
                old_storage_spans,
            } = finalize_existing_group_region(
                phase_one,
                *placement,
                placed_paths,
                relocated_paths,
            )?;
            let old_header_spans = chunks.spans();
            let engine = phase_one.engine_mut()?;
            let new_id = place_continuation_capable_header(engine, &region, timestamp_update)?;
            if let Some(old_span) = old_header_spans.first()
                && let Some(heaps) = engine.vl_overwrite_heaps.remove(&old_span.start())
            {
                engine
                    .vl_overwrite_heaps
                    .insert(new_id.header_address(), heaps);
            }
            relocated_paths.insert(path, new_id);
            switches
                .freed
                .extend(engine.object_header_free_spans(&old_header_spans)?);
            switches.freed.extend(old_storage_spans);
            Ok(())
        }
        PlannedExistingGroup::RelocateRoot { placement } => {
            let FinalizedExistingGroup {
                chunks,
                region,
                switch_stage: _,
                increment: _,
                decrement: _,
                old_storage_spans,
            } = finalize_existing_group_region(
                phase_one,
                *placement,
                placed_paths,
                relocated_paths,
            )?;
            let old_header_spans = chunks.spans();
            let engine = phase_one.engine_mut()?;
            let new_id = place_continuation_capable_header(engine, &region, timestamp_update)?;
            if let Some(old_span) = old_header_spans.first()
                && let Some(heaps) = engine.vl_overwrite_heaps.remove(&old_span.start())
            {
                engine
                    .vl_overwrite_heaps
                    .insert(new_id.header_address(), heaps);
            }
            switches.relocated_root = Some(new_id.header_address());
            switches
                .freed
                .extend(engine.object_header_free_spans(&old_header_spans)?);
            switches.freed.extend(old_storage_spans);
            Ok(())
        }
    }
}

fn finalize_dry_run_group_region(
    mut region: OhRegion,
    dense_links: bool,
    attrs_need_placement: Option<&EditedAttrs>,
    has_attr_edits: bool,
) -> Result<OhRegion, Error> {
    if dense_links {
        region = strip_inline_link_records(&region)?;
    }
    match attrs_need_placement {
        Some(EditedAttrs::RebuildCompact(compact)) => {
            region.push_bytes(compact.records());
        }
        Some(EditedAttrs::Dense(_)) => {
            region.push_message(
                placeholder_dense_attribute_info(&region)?,
                MessageFlags::NONE,
                0,
            )?;
        }
        Some(EditedAttrs::Compact) | None => {}
    }
    if has_attr_edits {
        attributes::ensure_attribute_info(&mut region)?;
    }
    Ok(region)
}

fn finalize_existing_group_region(
    phase_one: &mut FixedHeaderPhaseOne<'_>,
    placement: ExistingGroupPlacement,
    placed_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
    relocated_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
) -> Result<FinalizedExistingGroup, Error> {
    let ExistingGroupPlacement {
        chunks,
        mut region,
        switch_stage,
        additions,
        repoints,
        link_order,
        dense_links,
        attrs,
        ensure_attr_info,
        increment,
        decrement,
        old_storage_spans,
    } = placement;
    let base = phase_one.engine().context.address_map();

    if !repoints.is_empty() {
        let mut patches =
            LinkPatches::new(&mut region, repoints.iter().map(|(leaf, _)| leaf.as_str()));
        for (_, child_path) in &repoints {
            let new_id = relocated_paths.get(child_path).ok_or_else(|| {
                FormatError::Internal("a relocated child object has not been placed".into())
            })?;
            patches.patch_next(base.to_stored(new_id.header_address())?)?;
        }
    }

    for planned in additions {
        match planned {
            PlannedLink::Hard {
                child_path,
                mut record,
            } => {
                let new_id = placed_paths.get(&child_path).ok_or_else(|| {
                    FormatError::Internal("a newly created child object has not been placed".into())
                })?;
                record.patch_target(base.to_stored(new_id.header_address())?)?;
                region.push_bytes(record.as_bytes());
            }
            PlannedLink::Symbolic(record) => {
                region.push_bytes(record.as_bytes());
            }
        }
    }

    if let Some(order) = link_order {
        order.record(&mut region)?;
    }
    if let Some(attrs) = attrs {
        phase_one
            .engine_mut()?
            .place_edited_attrs(&mut region, attrs, placed_paths)?;
    }
    if ensure_attr_info {
        attributes::ensure_attribute_info(&mut region)?;
    }
    if dense_links {
        phase_one
            .engine_mut()?
            .place_group_links(&mut region, true)?;
    }

    Ok(FinalizedExistingGroup {
        chunks,
        region,
        switch_stage,
        increment,
        decrement,
        old_storage_spans,
    })
}

fn strip_inline_link_records(region: &OhRegion) -> Result<OhRegion, Error> {
    let mut bytes = Vec::with_capacity(region.len());
    let mut pos = 0;
    while let Some((kind, _, end)) = region.next_message(pos)? {
        if kind != MessageType::LINK {
            bytes.extend_from_slice(&region[pos..end]);
        }
        pos = end;
    }
    Ok(region.with_bytes(bytes))
}

fn queue_contiguous_in_place_write(
    phase_one: &mut FixedHeaderPhaseOne<'_>,
    overwrites: &mut OverwritePayloads,
    write: ContiguousInPlaceWrite,
    switches: &mut FixedHeaderSwitches,
) -> Result<(), Error> {
    let ContiguousInPlaceWrite {
        header_addr,
        data_addr,
        size,
        source,
        deferred,
    } = write;
    if size == 0 {
        return Ok(());
    }
    let raw = if deferred {
        let engine = phase_one.engine_mut()?;
        engine.resolve_overwrite_bytes(header_addr, overwrites.take(source))?
    } else {
        overwrites.take(source).into_prepared()?
    };
    switches
        .object_and_link_switches
        .push(LiveWrite::new(data_addr, raw)?);
    Ok(())
}

fn resolve_cached_path(
    cache: &mut BTreeMap<ObjectPathBuf, PhysicalAddress>,
    path: &ObjectPathBuf,
    opened: &OpenedSource<'_>,
    superblock: &hdf5_pure_core::Superblock,
    widths: FormatWidths,
) -> Result<PhysicalAddress, Error> {
    if let Some(&addr) = cache.get(path) {
        return Ok(addr);
    }
    let physical = opened.physical_view();
    let resolved = match physical.resident() {
        Some(bytes) => group_v2::resolve_path_any_from_bytes(
            bytes,
            AccessMode::ReadWrite,
            superblock,
            widths,
            &path.as_path(),
        ),
        None => {
            group_v2::resolve_path_any(physical, AccessMode::ReadWrite, superblock, &path.as_path())
        }
    }?;
    let addr = PhysicalAddress::new(resolved);
    cache.insert(path.clone(), addr);
    Ok(addr)
}

/// Selects chunk-zero retention of the first dataspace message for extensible chunked datasets.
fn chunk_zero_retention_for_region(region: &OhRegion, widths: FormatWidths) -> ChunkZeroRetention {
    if object_header::extensible_chunked_dataspace_tail_len(region, widths).is_some() {
        ChunkZeroRetention::FirstMessage(MessageType::DATASPACE)
    } else {
        ChunkZeroRetention::None
    }
}

fn placeholder_dense_attribute_info(
    region: &OhRegion,
) -> Result<AttributeInfoMessage, FormatError> {
    let layout = region.v2_layout().ok_or_else(|| {
        FormatError::Internal(
            "dense attribute placeholder requires a version 2 object header".into(),
        )
    })?;
    let tracked = layout.tracks_creation_order();
    let max_creation_index = tracked.then_some(0);
    let creation_order_index = if tracked && layout.indexes_creation_order() {
        AttributeCreationOrderIndex::Defined(RelativeAddress::ZERO)
    } else {
        AttributeCreationOrderIndex::Absent
    };
    AttributeInfoMessage::new(
        region.widths().offsets,
        max_creation_index,
        DecodedRelativeAddress::Defined(RelativeAddress::ZERO),
        DecodedRelativeAddress::Defined(RelativeAddress::ZERO),
        creation_order_index,
    )
}

fn add_reference_increment(target: &mut u32, delta: u32) -> Result<(), Error> {
    *target = target.checked_add(delta).ok_or(Error::EditUnsupported(
        "the planned reference count does not fit its stored field",
    ))?;
    Ok(())
}

fn require_single_link_for_symbol_table_conversion(
    chunks: &ObjectHeaderChunks,
    paths: &BTreeSet<ObjectPathBuf>,
    increment: u32,
    decrement: u32,
) -> Result<(), Error> {
    let stored = chunks.reference_count()?;
    if stored == 0 {
        return Err(V2ReferenceCountError::ZeroStoredCount.into());
    }
    if stored > 1 || paths.len() > 1 || increment > 0 || decrement > 0 {
        return Err(Error::EditUnsupported(
            "cannot convert a symbol-table group with multiple hard links",
        ));
    }
    Ok(())
}

fn place_continuation_capable_header(
    engine: &mut WriteEngine,
    region: &OhRegion,
    timestamp_update: TimestampUpdate,
) -> Result<ObjectId, Error> {
    if region.is_v1() {
        let oh = object_header::build_v1_object_header_continuation_capable(region, 1)?;
        engine.place_sector_aligned_object_header(&oh)
    } else {
        engine.place_v2_object_header_continuation_capable(region, timestamp_update)
    }
}

#[derive(Default)]
struct GroupRelocationState {
    discovered_chunks: BTreeMap<PhysicalAddress, ObjectHeaderChunks>,
    planned_objects: BTreeSet<PhysicalAddress>,
}

fn topological_relocation_ranks(
    edges: &BTreeMap<PhysicalAddress, BTreeSet<PhysicalAddress>>,
) -> Result<BTreeMap<PhysicalAddress, usize>, Error> {
    let mut in_degree: BTreeMap<PhysicalAddress, usize> = BTreeMap::new();
    for (&child, parents) in edges {
        in_degree.entry(child).or_insert(0);
        for &parent in parents {
            *in_degree.entry(parent).or_insert(0) += 1;
        }
    }
    let mut ready: BTreeSet<PhysicalAddress> = in_degree
        .iter()
        .filter_map(|(&addr, &deg)| (deg == 0).then_some(addr))
        .collect();
    let mut ranks = BTreeMap::new();
    while let Some(addr) = ready.pop_first() {
        let rank = ranks.len();
        ranks.insert(addr, rank);
        if let Some(parents) = edges.get(&addr) {
            for &parent in parents {
                if let Some(deg) = in_degree.get_mut(&parent) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(parent);
                    }
                }
            }
        }
    }
    if ranks.len() != in_degree.len() {
        return Err(Error::EditUnsupported(
            "cannot relocate undersized object headers in a hard-link cycle",
        ));
    }
    Ok(ranks)
}

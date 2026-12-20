//! Pending editor operations, path indexes, and batch rollback.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::mem;

use hdf5_pure_core::__private::DataspaceExt;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_format::__private::AccessMode;

use super::attributes::AttrOp;
use super::copy::CopyTree;
use super::{AppendBuilder, FlatDataset, WriteEngine};
use crate::chunked_write::{self, FilterSpec, PartialEdgeFiltering, StorageAllocation};
use crate::dataset_request::ValueOverwrite;
use crate::error::Error;
use crate::layout_info::{ChunkIndex, ContiguousStorage, Layout};
use crate::object_path::{LinkNameBuf, ObjectPathBuf};
use crate::source::OriginalSource;

impl WriteEngine {
    /// Rolls back the additions made by `f` if it returns an error.
    ///
    /// Nested batches preserve the outer batch's restriction on modifying or withdrawing
    /// operations already staged. Rollback restores the operation counts and creation indexes.
    ///
    /// # Errors
    ///
    /// Returns the error from `f` after restoring the staged set to its previous mark.
    pub(crate) fn stage_atomically<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let mark = self.staged.mark();
        let outer = mem::replace(&mut self.staging_batch, true);
        let result = f(self);
        self.staging_batch = outer;
        if result.is_err() {
            self.staged.rewind(mark);
        }
        result
    }

    /// Stages an empty group for creation on the next [`commit`](Self::commit).
    ///
    /// The parent group must exist in the file or be created in the same commit. Repeated
    /// creation of the same staged group is allowed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root, overlaps a live buffered
    /// appender, or collides with a committed object or staged dataset.
    pub fn create_group(&mut self, path: &ObjectPathBuf) -> Result<(), Error> {
        if path.is_empty() {
            return Err(Error::EditUnsupported("cannot create the root group"));
        }
        self.refuse_if_claimed(path)?;
        self.refuse_creation_collision(path, StagedKind::Group)?;
        self.staged.push_group(path.clone());
        Ok(())
    }

    /// Stages link removal or withdraws an uncommitted creation at `path`.
    ///
    /// Withdrawing a creation also removes its staged descendants and edits. Existing
    /// staged deletions are preserved, including a deletion paired with a replacement.
    /// For committed objects, the next [`commit`](Self::commit) checks the deletion and
    /// reclaims storage where ownership can be established.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root, overlaps a live buffered
    /// appender, or withdraws a staged creation during an atomic batch.
    pub fn delete(&mut self, path: &ObjectPathBuf) -> Result<(), Error> {
        if path.is_empty() {
            return Err(Error::EditUnsupported(
                "cannot delete the root group; delete its members instead",
            ));
        }
        self.refuse_if_claimed(path)?;
        if self.staged.dataset_at(path).is_some() || self.staged.has_group_at(path) {
            self.refuse_mid_batch()?;
            self.staged.withdraw_at(path);
            // An existing deletion remains pending after its replacement is withdrawn.
            if self.staged.deletes_cover(path) || !self.path_in_file(path) {
                return Ok(());
            }
        }
        self.staged.push(StagedOp::DeleteObject(path.clone()));
        Ok(())
    }

    /// Drops every staged operation without applying it.
    ///
    /// Records the current staged generation as discarded and advances it, so a handle born onto
    /// a staged creation reports [`Error::StagingWithdrawn`]. Immediate appends are unaffected.
    pub(crate) fn discard_staged_edits(&mut self) {
        self.staged = StagedEdits::default();
        self.discarded_generations.insert(self.staged_generation);
        self.staged_generation += 1;
    }

    /// Returns whether any operation is pending for [`commit`](Self::commit).
    ///
    /// Immediate appends are excluded.
    pub fn has_staged_edits(&self) -> bool {
        !self.staged.is_empty()
    }

    /// Returns whether a staged operation overlaps cached append geometry for `target`.
    ///
    /// Group creation and group attribute edits are excluded because they do not relocate a
    /// descendant dataset header or release its storage.
    pub(super) fn append_conflicts_with_pending(&self, target: &ObjectPathBuf) -> bool {
        let hits = |p: &ObjectPathBuf| target.overlaps(p);
        self.staged.writes.iter().any(|entry| hits(&entry.path))
            || self.staged.appends.iter().any(|entry| hits(&entry.path))
            || self.staged.deletes.iter().any(&hits)
            || self.staged.copies.iter().any(|(_, dst)| hits(dst))
            || self.staged.cross_copies.iter().any(|(dst, _)| hits(dst))
            || self.staged.dataset_attrs.iter().any(|(p, _)| hits(p))
            || self
                .staged
                .datasets
                .iter()
                .any(|(parent, fd)| target.overlaps(&parent.join(&fd.name)))
    }

    /// Returns a staged creation visible to a handle at `path`.
    ///
    /// A creation is visible when the committed path is absent or a staged deletion replaces
    /// it. A deletion alone preserves visibility of the committed object. For an ancestor
    /// deletion, each removed ancestor must also have a staged group creation.
    pub(crate) fn staged_object(&self, path: &ObjectPathBuf) -> Option<StagedObject> {
        if !self.has_staged_creations() {
            return None;
        }
        if path.is_empty() {
            return None;
        }
        let kind = if self.staged.dataset_at(path).is_some() {
            StagedKind::Dataset
        } else if self.staged.has_group_at(path) {
            StagedKind::Group
        } else {
            return None;
        };
        let replaces_link = self.staged.deletes_hand_over(path);
        if !replaces_link && self.path_in_file(path) {
            return None;
        }
        Some(StagedObject {
            kind,
            replaces_link,
        })
    }

    /// Returns the generation used to distinguish pending handles across commit attempts.
    ///
    /// A handle uses this counter to detect that its creation is no longer staged.
    pub(crate) fn staged_generation(&self) -> u64 {
        self.staged_generation
    }

    /// Returns whether a commit that failed before its publish, or a discard, dropped the
    /// staged set of `generation`.
    pub(crate) fn generation_discarded(&self, generation: u64) -> bool {
        self.discarded_generations.contains(&generation)
    }

    /// Returns metadata from the prepared dataset creation visible at `path`.
    ///
    /// Visibility follows [`staged_object`](Self::staged_object). The fields are copied from
    /// the same [`FlatDataset`] used during the commit.
    pub(crate) fn staged_dataset_meta(&self, path: &ObjectPathBuf) -> Option<StagedMeta> {
        if self.staged_object(path)?.kind != StagedKind::Dataset {
            return None;
        }
        let fd = self.staged.dataset_at(path)?;
        let chunked =
            (fd.chunk_options.is_chunked() || fd.maxshape.is_some()).then(|| StagedChunkedMeta {
                chunk_shape: fd.chunk_options.resolve_chunk_dims(fd.ds.dimensions()),
                allocation: fd.storage.allocation(),
                partial_edge_filtering: fd.chunk_options.partial_edge_filtering.unwrap_or_default(),
            });
        Some(StagedMeta {
            datatype: fd.dt.clone(),
            dimensions: fd.ds.dimensions().to_vec(),
            maxshape: fd.ds.extensible_max_dimensions().map(<[MaxExtent]>::to_vec),
            extent: fd.extent,
            chunked,
            filters: fd.chunk_options.filters.clone(),
        })
    }

    /// Returns direct staged children in group order, followed by dataset order.
    ///
    /// Each kind preserves staging order, with repeated child names included once. The caller
    /// merges these children with committed links using [`StagedChild::replaces_link`].
    /// Committed paths are not resolved individually during this listing.
    pub(crate) fn staged_children(&self, parent: &ObjectPathBuf) -> Vec<StagedChild> {
        if !self.has_staged_creations() {
            return Vec::new();
        }
        // A rebuilt group's committed children are removed with the old group.
        let base_deleted =
            self.staged.deletes_hand_over(parent) && self.staged.has_group_at(parent);
        let deleted_here: BTreeSet<&str> = self
            .staged
            .deletes
            .iter()
            .filter_map(|d| d.name_under(parent))
            .map(LinkNameBuf::as_str)
            .collect();

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut out: Vec<StagedChild> = Vec::new();
        for path in &self.staged.groups {
            if let Some(name) = path.name_under(parent) {
                let name = name.as_str();
                if seen.insert(name) {
                    out.push(StagedChild {
                        name: name.to_string(),
                        kind: StagedKind::Group,
                        replaces_link: base_deleted || deleted_here.contains(name),
                    });
                }
            }
        }
        for (p, fd) in &self.staged.datasets {
            if p == parent && seen.insert(fd.name.as_str()) {
                out.push(StagedChild {
                    name: fd.name.as_str().to_string(),
                    kind: StagedKind::Dataset,
                    replaces_link: base_deleted || deleted_here.contains(fd.name.as_str()),
                });
            }
        }
        out
    }

    /// Rejects changes to existing staged work during an atomic batch.
    ///
    /// [`StagedEdits::rewind`] restores counts and indexes for additions only.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a batch is open.
    pub(super) fn refuse_mid_batch(&self) -> Result<(), Error> {
        if self.staging_batch {
            return Err(Error::EditUnsupported(
                "an edit that changes or withdraws an already-staged object cannot be made \
                 inside an atomic staging batch, whose undo drops additions only",
            ));
        }
        Ok(())
    }

    /// Rejects a creation whose path is occupied by another object.
    ///
    /// A staged deletion permits replacement when [`StagedEdits::deletes_hand_over`] is true.
    /// Repeated group creation is allowed, while a staged dataset excludes either kind.
    /// The callers reject the root before this check. Copy destinations are checked at commit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a committed object survives at `path`, or a
    /// staged creation conflicts with `kind`.
    pub(super) fn refuse_creation_collision(
        &self,
        path: &ObjectPathBuf,
        kind: StagedKind,
    ) -> Result<(), Error> {
        if path.is_empty() {
            return Ok(());
        }
        // Check staged collisions even when a deletion permits replacing the committed link.
        if self.staged.dataset_at(path).is_some()
            || (kind == StagedKind::Dataset && self.staged.has_group_at(path))
        {
            return Err(Error::EditUnsupported(
                "this session already stages an object with this name in the target group; \
                 delete it to withdraw that staging before staging another in its place",
            ));
        }
        if self.staged.deletes_hand_over(path) || !self.path_in_file(path) {
            return Ok(());
        }
        Err(Error::EditUnsupported(
            "a link with this name already exists in the target group",
        ))
    }

    /// Returns whether `path` resolves in the committed file image.
    ///
    /// Resolution uses a borrowed slice when the backing provides one. Read or resolution
    /// errors are reported as `false`.
    fn path_in_file(&self, path: &ObjectPathBuf) -> bool {
        let source = self.opened_source();
        let physical = source.physical_view();
        match physical.resident() {
            Some(bytes) => hdf5_pure_metadata::__private::group::v2::resolve_path_any_from_bytes(
                bytes,
                AccessMode::ReadWrite,
                self.context.superblock(),
                self.context.widths(),
                &path.as_path(),
            )
            .is_ok(),
            None => hdf5_pure_metadata::__private::group::v2::resolve_path_any(
                physical,
                AccessMode::ReadWrite,
                self.context.superblock(),
                &path.as_path(),
            )
            .is_ok(),
        }
    }

    /// Returns whether a group or dataset creation is staged.
    fn has_staged_creations(&self) -> bool {
        !self.staged.groups.is_empty() || !self.staged.datasets.is_empty()
    }
}

pub(super) struct StagedFixedPayloads {
    pub(super) datasets: Vec<(ObjectPathBuf, FlatDataset)>,
    pub(super) writes: Vec<(ObjectPathBuf, ValueOverwrite)>,
    pub(super) appends: Vec<AppendBuilder>,
}

/// A staged operation with its target path and shared dataset sequence number.
pub(super) struct StagedEntry<T> {
    pub(super) path: ObjectPathBuf,
    pub(super) op: T,
    pub(super) order: u64,
}

/// Pending operations and indexes derived from their creation paths.
///
/// During commit planning, the engine borrows this set, and application consumes it afterwards.
/// Batch marks record all operation counts, while creation indexes are updated with the vectors.
#[derive(Default)]
pub(super) struct StagedEdits {
    /// Parent group paths and prepared dataset creations.
    datasets: Vec<(ObjectPathBuf, FlatDataset)>,
    /// Full dataset paths and prepared replacement values.
    writes: Vec<StagedEntry<ValueOverwrite>>,
    /// Full dataset paths and elements to append after the committed values.
    appends: Vec<StagedEntry<AppendBuilder>>,
    groups: Vec<ObjectPathBuf>,
    group_attrs: Vec<(ObjectPathBuf, AttrOp)>,
    dataset_attrs: Vec<(ObjectPathBuf, AttrOp)>,
    deletes: Vec<ObjectPathBuf>,
    /// Same-file source and destination paths.
    copies: Vec<(ObjectPathBuf, ObjectPathBuf)>,
    /// Destination paths and subtrees read from another file at staging.
    cross_copies: Vec<(ObjectPathBuf, CopyTree)>,
    /// Full dataset creation paths mapped to their first positions in [`Self::datasets`].
    dataset_at: BTreeMap<ObjectPathBuf, usize>,
    /// Full group creation paths mapped to their first positions in [`Self::groups`].
    group_at: BTreeMap<ObjectPathBuf, usize>,
}

impl StagedEdits {
    fn next_dataset_order(&self) -> u64 {
        self.writes
            .last()
            .map_or(0, |entry| entry.order + 1)
            .max(self.appends.last().map_or(0, |entry| entry.order + 1))
    }

    /// Transfers creations, cross-file copies, and replacement values to commit application.
    ///
    /// Value replacements retain their staging order. Other operations have been prepared into
    /// commit-local plans and are discarded.
    pub(super) fn into_apply(self) -> (StagedApply, Vec<(ObjectPathBuf, ValueOverwrite)>) {
        let Self {
            datasets,
            writes,
            appends: _,
            groups: _,
            group_attrs: _,
            dataset_attrs: _,
            deletes: _,
            copies: _,
            cross_copies,
            dataset_at: _,
            group_at: _,
        } = self;
        (
            StagedApply {
                datasets,
                cross_copies,
            },
            writes
                .into_iter()
                .map(|entry| (entry.path, entry.op))
                .collect(),
        )
    }

    pub(super) fn into_fixed_header_payloads(self) -> StagedFixedPayloads {
        let Self {
            datasets,
            writes,
            appends,
            ..
        } = self;
        StagedFixedPayloads {
            datasets,
            writes: writes
                .into_iter()
                .map(|entry| (entry.path, entry.op))
                .collect(),
            appends: appends.into_iter().map(|entry| entry.op).collect(),
        }
    }

    /// Returns prepared dataset creations with their parent paths, in staging order.
    pub(super) fn datasets(&self) -> &[(ObjectPathBuf, FlatDataset)] {
        &self.datasets
    }

    /// Returns prepared value replacements with their full paths, in staging order.
    pub(super) fn writes(&self) -> &[StagedEntry<ValueOverwrite>] {
        &self.writes
    }

    /// Returns whether staged operations may copy or reuse existing heap references.
    ///
    /// Includes copies and address-bearing dataset creations or replacements without staged
    /// strings.
    pub(super) fn shares_heap_references(&self) -> bool {
        !self.copies.is_empty()
            || !self.cross_copies.is_empty()
            || self.datasets.iter().any(|(_, dataset)| {
                !dataset.storage.has_staged_vl_references()
                    && hdf5_pure_format::__private::datatype_holds_file_address(&dataset.dt)
            })
            || self.writes.iter().any(|entry| {
                entry.op.elements_resolved()
                    && hdf5_pure_format::__private::datatype_holds_file_address(&entry.op.dt)
            })
    }

    /// Returns committed-dataset appends with their full paths, in staging order.
    pub(super) fn appends(&self) -> &[StagedEntry<AppendBuilder>] {
        &self.appends
    }

    /// Returns group creation paths in staging order, including repeated paths.
    pub(super) fn groups(&self) -> &[ObjectPathBuf] {
        &self.groups
    }

    /// Returns group attribute operations with their target paths, in staging order.
    pub(super) fn group_attrs(&self) -> &[(ObjectPathBuf, AttrOp)] {
        &self.group_attrs
    }

    /// Returns dataset attribute operations with their target paths, in staging order.
    pub(super) fn dataset_attrs(&self) -> &[(ObjectPathBuf, AttrOp)] {
        &self.dataset_attrs
    }

    /// Returns link removal paths in staging order.
    pub(super) fn deletes(&self) -> &[ObjectPathBuf] {
        &self.deletes
    }

    /// Returns same-file source and destination paths in staging order.
    pub(super) fn copies(&self) -> &[(ObjectPathBuf, ObjectPathBuf)] {
        &self.copies
    }

    /// Returns cross-file destination paths and prepared subtrees in staging order.
    pub(super) fn cross_copies(&self) -> &[(ObjectPathBuf, CopyTree)] {
        &self.cross_copies
    }

    /// Classifies the pending operations for selection of the commit path.
    ///
    /// Dataset value writes, appends, and dataset attribute edits can use the dataset-only
    /// commit path when their prepared plans do not require relocation.
    pub(super) fn scope(&self) -> StagedScope {
        let Self {
            datasets,
            writes: _,
            appends: _,
            groups,
            group_attrs,
            dataset_attrs: _,
            deletes,
            copies,
            cross_copies,
            dataset_at: _,
            group_at: _,
        } = self;
        if datasets.is_empty()
            && groups.is_empty()
            && group_attrs.is_empty()
            && deletes.is_empty()
            && copies.is_empty()
            && cross_copies.is_empty()
        {
            StagedScope::Datasets
        } else {
            StagedScope::Tree
        }
    }

    /// Returns whether every staged operation count is zero.
    pub(super) fn is_empty(&self) -> bool {
        self.mark() == StagedMark::default()
    }

    pub(super) fn is_fixed_header_eligible(&self) -> bool {
        let Self {
            datasets,
            writes,
            appends,
            groups,
            group_attrs,
            dataset_attrs,
            deletes,
            copies,
            cross_copies,
            dataset_at: _,
            group_at: _,
        } = self;
        if !copies.is_empty() || !cross_copies.is_empty() {
            return false;
        }
        if !deletes
            .iter()
            .all(|path| self.has_group_at(path) || self.dataset_at(path).is_some())
        {
            return false;
        }
        !datasets.is_empty()
            || !groups.is_empty()
            || !group_attrs.is_empty()
            || !dataset_attrs.is_empty()
            || !writes.is_empty()
            || !appends.is_empty()
    }

    /// Stages a prepared dataset creation and indexes its full path.
    pub(super) fn push_dataset(&mut self, parent: ObjectPathBuf, fd: FlatDataset) {
        self.push(StagedOp::CreateDataset(parent, fd));
    }

    /// Stages a group creation and indexes its full path.
    fn push_group(&mut self, path: ObjectPathBuf) {
        self.push(StagedOp::CreateGroup(path));
    }

    /// Records one typed operation and updates any creation index.
    pub(super) fn push(&mut self, operation: StagedOp) {
        match operation {
            StagedOp::AppendDataset(path, op) => {
                let order = self.next_dataset_order();
                self.appends.push(StagedEntry { path, op, order });
            }
            StagedOp::CopyObject(src, dst) => self.copies.push((src, dst)),
            StagedOp::CopyObjectFrom(dst, tree) => self.cross_copies.push((dst, tree)),
            StagedOp::CreateDataset(parent, dataset) => {
                self.dataset_at
                    .entry(parent.join(&dataset.name))
                    .or_insert(self.datasets.len());
                self.datasets.push((parent, dataset));
            }
            StagedOp::CreateGroup(path) => {
                self.group_at
                    .entry(path.clone())
                    .or_insert(self.groups.len());
                self.groups.push(path);
            }
            StagedOp::DeleteObject(path) => self.deletes.push(path),
            StagedOp::EditDatasetAttribute(path, operation) => {
                self.dataset_attrs.push((path, operation));
            }
            StagedOp::EditGroupAttribute(path, operation) => {
                self.group_attrs.push((path, operation));
            }
            StagedOp::WriteDataset(path, op) => {
                let order = self.next_dataset_order();
                self.writes.push(StagedEntry { path, op, order });
            }
        }
    }

    /// Removes additions after `mark` and restores the creation indexes.
    ///
    /// Existing staged records must remain unchanged between the mark and rollback.
    /// [`WriteEngine::refuse_mid_batch`] enforces this for pending dataset appends and
    /// withdrawals.
    fn rewind(&mut self, mark: StagedMark) {
        for i in mark.datasets..self.datasets.len() {
            let key = {
                let (parent, fd) = &self.datasets[i];
                parent.join(&fd.name)
            };
            // Repeated creations keep the index of their first occurrence.
            if self.dataset_at.get(&key) == Some(&i) {
                self.dataset_at.remove(&key);
            }
        }
        for i in mark.groups..self.groups.len() {
            let key = self.groups[i].clone();
            if self.group_at.get(&key) == Some(&i) {
                self.group_at.remove(&key);
            }
        }
        let StagedMark {
            datasets,
            writes,
            appends,
            groups,
            group_attrs,
            dataset_attrs,
            deletes,
            copies,
            cross_copies,
        } = mark;
        self.datasets.truncate(datasets);
        self.writes.truncate(writes);
        self.appends.truncate(appends);
        self.groups.truncate(groups);
        self.group_attrs.truncate(group_attrs);
        self.dataset_attrs.truncate(dataset_attrs);
        self.deletes.truncate(deletes);
        self.copies.truncate(copies);
        self.cross_copies.truncate(cross_copies);
    }

    /// Returns the prepared dataset at `path` after checking its indexed position.
    pub(super) fn dataset_at_mut(&mut self, path: &ObjectPathBuf) -> Option<&mut FlatDataset> {
        let i = self.dataset_position(path)?;
        self.datasets.get_mut(i).map(|(_, fd)| fd)
    }

    /// Removes creations and edits at or below `path`, preserving staged deletions.
    ///
    /// Returns whether any dataset or group creation was removed. Indexes are rebuilt after
    /// removing a creation because subsequent vector positions may have changed.
    fn withdraw_at(&mut self, path: &ObjectPathBuf) -> bool {
        let before = {
            let Self {
                datasets,
                writes,
                appends,
                groups,
                group_attrs,
                dataset_attrs,
                deletes,
                copies,
                cross_copies,
                dataset_at: _,
                group_at: _,
            } = self;
            let before = datasets.len() + groups.len();
            datasets.retain(|(parent, fd)| !path.covers_child(parent, &fd.name));
            writes.retain(|entry| !entry.path.starts_with(path));
            appends.retain(|entry| !entry.path.starts_with(path));
            groups.retain(|p| !p.starts_with(path));
            group_attrs.retain(|(p, _)| !p.starts_with(path));
            dataset_attrs.retain(|(p, _)| !p.starts_with(path));
            copies.retain(|(_, dst)| !dst.starts_with(path));
            cross_copies.retain(|(dst, _)| !dst.starts_with(path));
            let _ = &deletes;
            before
        };
        let withdrew = self.datasets.len() + self.groups.len() < before;
        if withdrew {
            self.reindex();
        }
        withdrew
    }

    /// Rebuilds creation indexes from the staged vectors, preserving each first occurrence.
    fn reindex(&mut self) {
        let Self {
            datasets,
            writes: _,
            appends: _,
            groups,
            group_attrs: _,
            dataset_attrs: _,
            deletes: _,
            copies: _,
            cross_copies: _,
            dataset_at,
            group_at,
        } = self;
        dataset_at.clear();
        group_at.clear();
        for (i, (parent, fd)) in datasets.iter().enumerate() {
            dataset_at.entry(parent.join(&fd.name)).or_insert(i);
        }
        for (i, path) in groups.iter().enumerate() {
            group_at.entry(path.clone()).or_insert(i);
        }
    }

    /// Records every operation count for append-only batch rollback.
    ///
    /// Exhaustive destructuring requires every staged field to be classified here.
    fn mark(&self) -> StagedMark {
        let Self {
            datasets,
            writes,
            appends,
            groups,
            group_attrs,
            dataset_attrs,
            deletes,
            copies,
            cross_copies,
            dataset_at: _,
            group_at: _,
        } = self;
        StagedMark {
            datasets: datasets.len(),
            writes: writes.len(),
            appends: appends.len(),
            groups: groups.len(),
            group_attrs: group_attrs.len(),
            dataset_attrs: dataset_attrs.len(),
            deletes: deletes.len(),
            copies: copies.len(),
            cross_copies: cross_copies.len(),
        }
    }

    /// Returns the prepared dataset at `path` after checking its indexed position.
    pub(super) fn dataset_at(&self, path: &ObjectPathBuf) -> Option<&FlatDataset> {
        let i = self.dataset_position(path)?;
        self.datasets.get(i).map(|(_, fd)| fd)
    }

    /// Returns whether the indexed group position contains `path`.
    fn has_group_at(&self, path: &ObjectPathBuf) -> bool {
        match self.group_at.get(path) {
            Some(&i) => self.groups.get(i).is_some_and(|p| p == path),
            None => false,
        }
    }

    /// Returns a dataset's indexed position after checking its stored path.
    ///
    /// An out-of-range or mismatched index produces `None`.
    fn dataset_position(&self, path: &ObjectPathBuf) -> Option<usize> {
        let i = *self.dataset_at.get(path)?;
        let (parent, fd) = self.datasets.get(i)?;
        path.covers_child(parent, &fd.name).then_some(i)
    }

    /// Returns whether a staged deletion targets `path` or one of its ancestors.
    fn deletes_cover(&self, path: &ObjectPathBuf) -> bool {
        self.deletes.iter().any(|d| path.starts_with(d))
    }

    /// Returns whether a deletion permits a staged creation to replace `path`.
    ///
    /// An ancestor deletion permits replacement only if every removed group between that
    /// ancestor and `path` is recreated in this session. An exact deletion requires no
    /// ancestor recreation.
    fn deletes_hand_over(&self, path: &ObjectPathBuf) -> bool {
        self.deletes.iter().any(|d| {
            path.starts_with(d) && (d.len()..path.len()).all(|n| self.has_group_at(&path.prefix(n)))
        })
    }
}

/// The object kind of a pending creation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StagedKind {
    /// A dataset prepared from a builder.
    Dataset,
    /// A group to be created during commit.
    Group,
}

/// A pending creation visible at a path through [`WriteEngine::staged_object`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StagedObject {
    /// The kind of the pending creation.
    pub(crate) kind: StagedKind,
    /// Whether staged deletions permit replacement of a committed link at this path.
    pub(crate) replaces_link: bool,
}

/// A direct child to merge into a group's committed listing.
pub(crate) struct StagedChild {
    /// The final path component of the child.
    pub(crate) name: String,
    /// The kind of the pending creation.
    pub(crate) kind: StagedKind,
    /// Whether the caller must replace the committed child with this creation.
    pub(crate) replaces_link: bool,
}

/// Metadata copied from a prepared dataset creation for pending-handle queries.
pub(crate) struct StagedMeta {
    /// The prepared element datatype.
    pub(crate) datatype: Datatype,
    /// The current shape, including any append to the pending creation.
    pub(crate) dimensions: Vec<u64>,
    /// The maximum shape, or `None` for a fixed shape as in [`crate::Dataset::maxshape`].
    pub(crate) maxshape: Option<Vec<MaxExtent>>,
    pub(crate) extent: u64,
    pub(crate) chunked: Option<StagedChunkedMeta>,
    /// Configured filters and optional flags in pipeline order.
    pub(crate) filters: Vec<FilterSpec>,
}

impl StagedMeta {
    pub(crate) fn chunk_index(&self) -> Result<Option<ChunkIndex>, Error> {
        let Some(chunked) = &self.chunked else {
            return Ok(None);
        };
        chunked_write::planned_chunk_index(
            &self.dimensions,
            &chunked.chunk_shape,
            self.maxshape.as_deref(),
            chunked.allocation,
        )
        .map(Some)
        .map_err(Error::from)
    }

    pub(crate) fn layout(self) -> Result<Layout, Error> {
        let Some(chunked) = self.chunked else {
            return Ok(Layout::Contiguous {
                storage: ContiguousStorage::Unallocated,
                size: self.extent,
            });
        };
        let index = chunked_write::planned_chunk_index(
            &self.dimensions,
            &chunked.chunk_shape,
            self.maxshape.as_deref(),
            chunked.allocation,
        )?;
        Ok(Layout::Chunked {
            chunk_shape: chunked.chunk_shape,
            index,
            partial_edge_filtering: chunked.partial_edge_filtering,
        })
    }
}

pub(crate) struct StagedChunkedMeta {
    pub(crate) chunk_shape: Vec<u64>,
    pub(crate) allocation: StorageAllocation,
    pub(crate) partial_edge_filtering: PartialEdgeFiltering,
}

/// An operation accepted by the staged-set mutation interface.
#[allow(
    clippy::large_enum_variant,
    reason = "operations are immediately moved into unboxed per-kind vectors; boxing adds a \
              temporary allocation"
)]
pub(super) enum StagedOp {
    AppendDataset(ObjectPathBuf, AppendBuilder),
    CopyObject(ObjectPathBuf, ObjectPathBuf),
    CopyObjectFrom(ObjectPathBuf, CopyTree),
    /// The parent group path and prepared dataset, whose name is its final path component.
    CreateDataset(ObjectPathBuf, FlatDataset),
    CreateGroup(ObjectPathBuf),
    DeleteObject(ObjectPathBuf),
    EditDatasetAttribute(ObjectPathBuf, AttrOp),
    EditGroupAttribute(ObjectPathBuf, AttrOp),
    WriteDataset(ObjectPathBuf, ValueOverwrite),
}

/// Owned inputs not already represented by the prepared commit plans.
pub(super) struct StagedApply {
    /// Parent paths and prepared datasets to place.
    pub(super) datasets: Vec<(ObjectPathBuf, FlatDataset)>,
    /// Destination paths and prepared subtrees to place.
    pub(super) cross_copies: Vec<(ObjectPathBuf, CopyTree)>,
}

/// The operation scope used to select a commit path after dataset preparation.
#[derive(Eq, PartialEq)]
pub(super) enum StagedScope {
    /// Only value writes, dataset appends, or dataset attribute edits are staged.
    Datasets,
    /// Operations requiring tree reconstruction are staged.
    Tree,
}

/// Operation counts recorded before an append-only staging batch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct StagedMark {
    datasets: usize,
    writes: usize,
    appends: usize,
    groups: usize,
    group_attrs: usize,
    dataset_attrs: usize,
    deletes: usize,
    copies: usize,
    cross_copies: usize,
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

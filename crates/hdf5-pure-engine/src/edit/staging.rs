//! Pending editor operations, path indexes, and batch rollback.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString as _};
use alloc::vec::Vec;
use core::mem;

use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::LinkTarget;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SoftLink;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::write::{self, HeaderMessage};
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;

pub(super) use self::identity::CreationRegistry;
pub(crate) use self::identity::{CreationId, CreationState};
use super::attributes::AttrOp;
use super::copy::CopyTree;
use super::{AppendBuilder, FlatDataset, WriteEngine};
use crate::chunked_write::{self, FilterSpec, PartialEdgeFiltering, StorageAllocation};
use crate::creation_order::CreationOrder;
use crate::dataset_request::ValueOverwrite;
use crate::error::{Error, OBJECT_HEADER_MESSAGE_MAX};
use crate::layout_info::{ChunkIndex, ContiguousStorage, Layout};
use crate::link_phase_change::LinkPhaseChange;
use crate::object_path::{ObjectPathBuf, PathComponentBuf};
use crate::source::{OriginalSource as _, SourceReader};
use crate::type_builders::StagedSymbolicTarget;

mod identity;

impl WriteEngine {
    /// Rolls back the additions made by `f` if it returns an error.
    ///
    /// Nested batches preserve the outer batch's restriction on modifying or discarding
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
            self.staged.rewind(&mark);
        }
        result
    }

    /// Stages an empty group for creation on the next [`commit`](Self::commit) and returns its
    /// [`CreationId`].
    ///
    /// The parent group must exist in the file or be created in the same commit. A repeated
    /// creation of a staged group is allowed and returns the same identity.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root, overlaps a live buffered
    /// appender, or collides with a committed object or staged dataset.
    pub(crate) fn create_group(&mut self, path: &ObjectPathBuf) -> Result<CreationId, Error> {
        self.create_group_with_properties(path, None, None)
    }

    pub(crate) fn create_group_with_properties(
        &mut self,
        path: &ObjectPathBuf,
        link_phase_change: Option<LinkPhaseChange>,
        link_creation_order: Option<CreationOrder>,
    ) -> Result<CreationId, Error> {
        if path.is_empty() {
            return Err(Error::EditUnsupported("cannot create the root group"));
        }
        self.refuse_if_claimed(path)?;
        self.refuse_creation_collision(path, CreationKind::Group)?;
        let creation = match self.staged.creation_at(path) {
            Some((_, repeated)) => repeated,
            None => self.creations.issue(),
        };
        self.staged.push(StagedOp::CreateGroup {
            path: path.clone(),
            creation,
            link_phase_change,
            link_creation_order,
        });
        Ok(creation)
    }

    pub(crate) fn commit_datatype(
        &mut self,
        path: &ObjectPathBuf,
        datatype: Datatype,
    ) -> Result<(), Error> {
        let Some((parent, name)) = path.split_leaf() else {
            return Err(Error::EditUnsupported(
                "cannot commit a datatype at the root group",
            ));
        };
        self.refuse_if_claimed(path)?;
        self.refuse_creation_collision(path, CreationKind::CommittedDatatype)?;
        let widths = self.context.widths();
        let _ = datatype.stored_size(widths.offsets)?;
        crate::attribute_request::require_reference_width(widths, &datatype)?;
        let encoded = write::Datatype::new(&datatype, widths.offsets)?;
        drop(HeaderMessage::new(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.layout,
            MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING,
            0,
            encoded,
        )?);
        let link = write::Link::hard(
            widths.offsets,
            name.as_str(),
            RelativeAddress::ZERO,
            Some(0),
            CharacterSet::Ascii,
        )?;
        if link.encoded_size() > OBJECT_HEADER_MESSAGE_MAX {
            return Err(Error::EditUnsupported(
                "committed datatype name is too long to encode as a link message",
            ));
        }
        self.staged.push(StagedOp::CommitDatatype {
            parent,
            name,
            datatype,
        });
        Ok(())
    }

    pub(crate) fn create_soft_link(
        &mut self,
        path: &ObjectPathBuf,
        target: SoftLink,
    ) -> Result<(), Error> {
        self.create_symbolic_link(path, StagedSymbolicTarget::Soft(target))
    }

    pub(crate) fn create_external_link(
        &mut self,
        path: &ObjectPathBuf,
        target: ExternalLink,
    ) -> Result<(), Error> {
        self.create_symbolic_link(path, StagedSymbolicTarget::External(target))
    }

    fn create_symbolic_link(
        &mut self,
        path: &ObjectPathBuf,
        target: StagedSymbolicTarget,
    ) -> Result<(), Error> {
        let Some((parent, name)) = path.split_leaf() else {
            return Err(Error::EditUnsupported(
                "cannot create a symbolic link at the root group",
            ));
        };
        self.refuse_if_claimed(path)?;
        self.refuse_creation_collision(path, CreationKind::SymbolicLink)?;
        self.staged.push(StagedOp::CreateSymbolicLink {
            parent,
            name,
            target,
        });
        Ok(())
    }

    /// Stages link removal or discards an uncommitted creation at `path`.
    ///
    /// Discarding a creation also removes its staged descendants and edits. Existing
    /// staged deletions are preserved, including a deletion paired with a replacement.
    /// For committed objects, the next [`commit`](Self::commit) checks the deletion and
    /// reclaims storage where ownership can be established.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` is the root, overlaps a live buffered
    /// appender, or discards a staged creation during an atomic batch.
    pub fn delete(&mut self, path: &ObjectPathBuf) -> Result<(), Error> {
        if path.is_empty() {
            return Err(Error::EditUnsupported(
                "cannot delete the root group\n\
                 HINT: delete its members instead",
            ));
        }
        self.refuse_if_claimed(path)?;
        if self.staged.dataset_at(path).is_some()
            || self.staged.has_group_at(path)
            || self.staged.has_symbolic_link_at(path)
            || self.staged.has_committed_datatype_at(path)
        {
            self.refuse_mid_batch()?;
            self.creations.discard(self.staged.creations_under(path));
            self.staged.discard_creations_at(path);
            // An existing deletion remains pending after its replacement is discarded.
            if self.staged.deletes_cover(path) || !self.link_in_file(path) {
                return Ok(());
            }
        }
        self.staged.push(StagedOp::DeleteObject(path.clone()));
        Ok(())
    }

    /// Discards every staged operation without applying it.
    ///
    /// Records each staged creation as discarded. Immediate appends are unaffected.
    pub(crate) fn discard_staged_edits(&mut self) {
        self.staged = StagedEdits::default();
        self.creations.discard_staged();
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
            || self.staged.copies().iter().any(|entry| hits(&entry.dst))
            || self
                .staged
                .cross_copies()
                .iter()
                .any(|entry| hits(&entry.dst))
            || self
                .staged
                .committed_datatypes()
                .iter()
                .any(|staged| target.overlaps(&staged.parent.join(&staged.name)))
            || self.staged.dataset_attrs.iter().any(|(p, _)| hits(p))
            || self
                .staged
                .datasets
                .iter()
                .any(|staged| target.overlaps(&staged.parent.join(&staged.dataset.name)))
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
        let target = self.staged.target_at(path)?;
        let replaces_link = self.staged.deletes_hand_over(path);
        if !replaces_link && self.link_in_file(path) {
            return None;
        }
        Some(StagedObject {
            target,
            replaces_link,
        })
    }

    pub(crate) fn staged_symbolic_link_ancestor(
        &self,
        path: &ObjectPathBuf,
    ) -> Option<ObjectPathBuf> {
        if self.staged.symbolic_links().is_empty() {
            return None;
        }
        (1..path.len()).find_map(|depth| {
            let ancestor = path.prefix(depth);
            matches!(
                self.staged_object(&ancestor).map(|staged| staged.target),
                Some(StagedTarget::SymbolicLink(_))
            )
            .then_some(ancestor)
        })
    }

    pub(crate) fn staged_committed_datatype_ancestor(
        &self,
        path: &ObjectPathBuf,
    ) -> Option<ObjectPathBuf> {
        if self.staged.committed_datatypes().is_empty() {
            return None;
        }
        (1..path.len()).find_map(|depth| {
            let ancestor = path.prefix(depth);
            matches!(
                self.staged_object(&ancestor).map(|staged| staged.target),
                Some(StagedTarget::CommittedDatatype(_))
            )
            .then_some(ancestor)
        })
    }

    /// Returns whether `creation` is staged, committed, or discarded.
    pub(crate) fn creation_state(&self, creation: CreationId) -> CreationState {
        self.creations.state(creation)
    }

    /// Rejects a handle at `path` whose `creation` was discarded.
    pub(crate) fn require_creation(
        &self,
        path: &ObjectPathBuf,
        creation: Option<CreationId>,
    ) -> Result<(), Error> {
        if creation.is_some_and(|id| self.creation_state(id) == CreationState::Discarded) {
            return Err(Error::CreationDiscarded(path.to_string()));
        }
        Ok(())
    }

    /// Returns each staged ancestor of `path` with its creation identity.
    pub(crate) fn staged_ancestor_creations(
        &self,
        path: &ObjectPathBuf,
    ) -> Vec<(ObjectPathBuf, CreationId)> {
        if !self.has_staged_creations() || path.len() <= 1 {
            return Vec::new();
        }
        (1..path.len())
            .filter_map(|depth| {
                let ancestor = path.prefix(depth);
                self.staged
                    .creation_at(&ancestor)
                    .map(|(_, creation)| (ancestor, creation))
            })
            .collect()
    }

    /// Returns metadata from the dataset creation staged at `path`.
    ///
    /// The fields are copied from the same [`FlatDataset`] used during the commit.
    pub(crate) fn staged_dataset_meta(&self, path: &ObjectPathBuf) -> Option<StagedMeta> {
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

    /// Returns direct staged children in group, dataset, and symbolic-link order.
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
            .map(PathComponentBuf::as_str)
            .collect();

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut out: Vec<StagedChild> = Vec::new();
        for group in &self.staged.groups {
            if let Some(name) = group.path.name_under(parent) {
                let name = name.as_str();
                if seen.insert(name) {
                    out.push(StagedChild {
                        name: name.to_owned(),
                        path: group.path.clone(),
                        target: StagedTarget::Creation {
                            kind: StagedKind::Group,
                            creation: group.creation,
                        },
                        replaces_link: base_deleted || deleted_here.contains(name),
                    });
                }
            }
        }
        for staged in &self.staged.datasets {
            let name = staged.dataset.name.as_str();
            if staged.parent == *parent && seen.insert(name) {
                out.push(StagedChild {
                    name: name.to_owned(),
                    path: staged.parent.join(&staged.dataset.name),
                    target: StagedTarget::Creation {
                        kind: StagedKind::Dataset,
                        creation: staged.creation,
                    },
                    replaces_link: base_deleted || deleted_here.contains(name),
                });
            }
        }
        for link in self.staged.symbolic_links() {
            let name = link.name.as_str();
            if link.parent == *parent && seen.insert(name) {
                out.push(StagedChild {
                    name: name.to_owned(),
                    path: link.parent.join(&link.name),
                    target: StagedTarget::SymbolicLink(link.target.clone()),
                    replaces_link: base_deleted || deleted_here.contains(name),
                });
            }
        }
        for committed in self.staged.committed_datatypes() {
            let name = committed.name.as_str();
            if committed.parent == *parent && seen.insert(name) {
                out.push(StagedChild {
                    name: name.to_owned(),
                    path: committed.parent.join(&committed.name),
                    target: StagedTarget::CommittedDatatype(committed.datatype.clone()),
                    replaces_link: base_deleted || deleted_here.contains(name),
                });
            }
        }
        out
    }

    /// Returns direct staged children of committed parents for which `matches_parent` holds,
    /// deduplicated by name.
    pub(crate) fn staged_children_under_matching_parents(
        &self,
        mut matches_parent: impl FnMut(&ObjectPathBuf) -> bool,
    ) -> Vec<StagedChild> {
        if !self.has_staged_creations() {
            return Vec::new();
        }
        let mut checked: BTreeMap<ObjectPathBuf, bool> = BTreeMap::new();
        let mut parent_matches = |parent: &ObjectPathBuf| -> bool {
            if let Some(&matched) = checked.get(parent) {
                return matched;
            }
            let matched = !self.staged.has_creation_along(parent) && matches_parent(parent);
            checked.insert(parent.clone(), matched);
            matched
        };

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut out: Vec<StagedChild> = Vec::new();
        for group in &self.staged.groups {
            let Some(leaf) = group.path.components().last() else {
                continue;
            };
            let parent = group.path.prefix(group.path.len() - 1);
            if parent_matches(&parent) && seen.insert(leaf.as_str()) {
                out.push(StagedChild {
                    name: leaf.as_str().to_owned(),
                    path: group.path.clone(),
                    target: StagedTarget::Creation {
                        kind: StagedKind::Group,
                        creation: group.creation,
                    },
                    replaces_link: self.staged.deletes_hand_over(&group.path),
                });
            }
        }
        for staged in &self.staged.datasets {
            let name = staged.dataset.name.as_str();
            if parent_matches(&staged.parent) && seen.insert(name) {
                let path = staged.parent.join(&staged.dataset.name);
                let replaces_link = self.staged.deletes_hand_over(&path);
                out.push(StagedChild {
                    name: name.to_owned(),
                    path,
                    target: StagedTarget::Creation {
                        kind: StagedKind::Dataset,
                        creation: staged.creation,
                    },
                    replaces_link,
                });
            }
        }
        for link in self.staged.symbolic_links() {
            let name = link.name.as_str();
            if parent_matches(&link.parent) && seen.insert(name) {
                let path = link.parent.join(&link.name);
                let replaces_link = self.staged.deletes_hand_over(&path);
                out.push(StagedChild {
                    name: name.to_owned(),
                    path,
                    target: StagedTarget::SymbolicLink(link.target.clone()),
                    replaces_link,
                });
            }
        }
        for committed in self.staged.committed_datatypes() {
            let name = committed.name.as_str();
            if parent_matches(&committed.parent) && seen.insert(name) {
                let path = committed.parent.join(&committed.name);
                let replaces_link = self.staged.deletes_hand_over(&path);
                out.push(StagedChild {
                    name: name.to_owned(),
                    path,
                    target: StagedTarget::CommittedDatatype(committed.datatype.clone()),
                    replaces_link,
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
                "an edit that changes or discards an already-staged object cannot be made inside \
                 an atomic staging batch, whose undo drops additions only",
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
        kind: CreationKind,
    ) -> Result<(), Error> {
        if path.is_empty() {
            return Ok(());
        }
        if self.staged.has_symbolic_link_ancestor(path) {
            return Err(Error::EditUnsupported(
                "cannot stage a child under a staged symbolic link",
            ));
        }
        if self.staged.has_committed_datatype_ancestor(path) {
            return Err(Error::EditUnsupported(
                "cannot stage a child under a staged committed datatype",
            ));
        }
        if kind == CreationKind::SymbolicLink && self.staged.has_creation_descendant(path) {
            return Err(Error::EditUnsupported(
                "cannot stage a symbolic link at a path that already has staged children",
            ));
        }
        if kind == CreationKind::CommittedDatatype && self.staged.has_creation_descendant(path) {
            return Err(Error::EditUnsupported(
                "cannot stage a committed datatype at a path that already has staged children",
            ));
        }
        // Check staged collisions even when a deletion permits replacing the committed link.
        if self.staged.dataset_at(path).is_some()
            || self.staged.has_symbolic_link_at(path)
            || self.staged.has_committed_datatype_at(path)
            || (kind != CreationKind::Group && self.staged.has_group_at(path))
        {
            return Err(Error::EditUnsupported(
                "this session already stages an object with this name in the target group\n\
                 HINT: delete it to discard that creation before staging another in its place",
            ));
        }
        if self.staged.deletes_hand_over(path) || !self.link_in_file(path) {
            return Ok(());
        }
        Err(Error::EditUnsupported(
            "a link with this name already exists in the target group",
        ))
    }

    fn link_in_file(&self, path: &ObjectPathBuf) -> bool {
        let Some((parent, leaf)) = path.split_leaf() else {
            return false;
        };
        let source = self.opened_source();
        let physical = source.physical_view();
        let superblock = self.context.superblock();
        let Ok(parent_addr) = group_v2::resolve_path_any(
            physical,
            AccessMode::ReadWrite,
            superblock,
            &parent.as_path(),
        ) else {
            return false;
        };
        let mut keep_link_messages = |msg_type: MessageType, _: BorrowedBody<'_>| {
            matches!(
                msg_type,
                MessageType::SYMBOL_TABLE | MessageType::LINK_INFO | MessageType::LINK
            )
        };
        let Ok(header) = object_header::parse_from_source_filtered(
            &SourceReader::new(&source),
            AccessMode::ReadWrite,
            parent_addr,
            self.context.widths(),
            self.context.address_map().effective_base(),
            MessageFilter::Only(&mut keep_link_messages),
        ) else {
            return false;
        };
        let k = group_v1::group_leaf_node_k(superblock);
        matches!(
            group_v2::find_group_link(
                physical,
                AccessMode::ReadWrite,
                &header,
                k,
                leaf.as_str().as_bytes(),
            ),
            Ok(Some(_))
        )
    }

    pub(crate) fn has_staged_creations(&self) -> bool {
        !self.staged.groups.is_empty()
            || !self.staged.datasets.is_empty()
            || !self.staged.symbolic_links().is_empty()
            || !self.staged.committed_datatypes().is_empty()
    }
}

pub(super) struct StagedFixedPayloads {
    pub(super) datasets: Vec<StagedDataset>,
    pub(super) writes: Vec<(ObjectPathBuf, ValueOverwrite)>,
    pub(super) appends: Vec<AppendBuilder>,
    pub(super) cross_copies: Vec<(ObjectPathBuf, CopyTree)>,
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
    datasets: Vec<StagedDataset>,
    /// Full dataset paths and prepared replacement values.
    writes: Vec<StagedEntry<ValueOverwrite>>,
    /// Full dataset paths and elements to append after the committed values.
    appends: Vec<StagedEntry<AppendBuilder>>,
    groups: Vec<StagedGroupCreation>,
    group_attrs: Vec<(ObjectPathBuf, AttrOp)>,
    dataset_attrs: Vec<(ObjectPathBuf, AttrOp)>,
    deletes: Vec<ObjectPathBuf>,
    rare: Option<Box<RareStagedOps>>,
    creation_at: BTreeMap<ObjectPathBuf, StagedIndex>,
}

impl StagedEdits {
    fn rare_mut(&mut self) -> &mut RareStagedOps {
        self.rare.get_or_insert_with(Box::default)
    }

    fn next_dataset_order(&self) -> u64 {
        self.writes
            .last()
            .map_or(0, |entry| entry.order + 1)
            .max(self.appends.last().map_or(0, |entry| entry.order + 1))
    }

    fn next_link_order(&self) -> u64 {
        [
            self.datasets.last().map(|entry| entry.order),
            self.groups.last().map(|entry| entry.order),
            self.symbolic_links().last().map(|entry| entry.order),
            self.committed_datatypes().last().map(|entry| entry.order),
            self.copies().last().map(|entry| entry.order),
            self.cross_copies().last().map(|entry| entry.order),
        ]
        .into_iter()
        .flatten()
        .max()
        .map_or(0, |last| last + 1)
    }

    pub(super) fn into_fixed_header_payloads(self) -> StagedFixedPayloads {
        let Self {
            datasets,
            writes,
            appends,
            rare,
            ..
        } = self;
        let cross_copies = rare.map(|ops| ops.cross_copies).unwrap_or_default();
        StagedFixedPayloads {
            datasets,
            writes: writes
                .into_iter()
                .map(|entry| (entry.path, entry.op))
                .collect(),
            appends: appends.into_iter().map(|entry| entry.op).collect(),
            cross_copies: cross_copies
                .into_iter()
                .map(|entry| (entry.dst, entry.tree))
                .collect(),
        }
    }

    /// Returns prepared dataset creations with their parent paths, in staging order.
    pub(super) fn datasets(&self) -> &[StagedDataset] {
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
        !self.copies().is_empty()
            || !self.cross_copies().is_empty()
            || self.datasets.iter().any(|StagedDataset { dataset, .. }| {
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

    /// Returns group creations in staging order, including repeated paths.
    pub(super) fn groups(&self) -> &[StagedGroupCreation] {
        &self.groups
    }

    pub(super) fn symbolic_links(&self) -> &[StagedSymbolicLink] {
        self.rare.as_deref().map_or(&[], |ops| &ops.symbolic_links)
    }

    pub(super) fn committed_datatypes(&self) -> &[StagedCommittedDatatype] {
        self.rare
            .as_deref()
            .map_or(&[], |ops| &ops.committed_datatypes)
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
    pub(super) fn copies(&self) -> &[StagedCopy] {
        self.rare.as_deref().map_or(&[], |ops| &ops.copies)
    }

    /// Returns cross-file destination paths and prepared subtrees in staging order.
    pub(super) fn cross_copies(&self) -> &[StagedCrossCopy] {
        self.rare.as_deref().map_or(&[], |ops| &ops.cross_copies)
    }

    /// Returns whether every staged operation count is zero.
    pub(super) fn is_empty(&self) -> bool {
        self.mark() == StagedMark::default()
    }

    /// Stages a prepared dataset creation and indexes its full path.
    pub(super) fn push_dataset(
        &mut self,
        parent: ObjectPathBuf,
        fd: FlatDataset,
        creation: CreationId,
    ) {
        self.push(StagedOp::CreateDataset(parent, fd, creation));
    }

    /// Records one typed operation and updates any creation index.
    pub(super) fn push(&mut self, operation: StagedOp) {
        match operation {
            StagedOp::AppendDataset(path, op) => {
                let order = self.next_dataset_order();
                self.appends.push(StagedEntry { path, op, order });
            }
            StagedOp::CommitDatatype {
                parent,
                name,
                datatype,
            } => {
                let order = self.next_link_order();
                let key = parent.join(&name);
                let index = self.committed_datatypes().len();
                self.creation_at
                    .entry(key)
                    .or_insert(StagedIndex::CommittedDatatype(index));
                self.rare_mut()
                    .committed_datatypes
                    .push(StagedCommittedDatatype {
                        parent,
                        name,
                        datatype,
                        order,
                    });
            }
            StagedOp::CopyObject(src, dst) => {
                let order = self.next_link_order();
                self.rare_mut().copies.push(StagedCopy { src, dst, order });
            }
            StagedOp::CopyObjectFrom(dst, tree) => {
                let order = self.next_link_order();
                self.rare_mut()
                    .cross_copies
                    .push(StagedCrossCopy { dst, tree, order });
            }
            StagedOp::CreateDataset(parent, dataset, creation) => {
                let order = self.next_link_order();
                self.creation_at
                    .entry(parent.join(&dataset.name))
                    .or_insert(StagedIndex::Dataset(self.datasets.len()));
                self.datasets.push(StagedDataset {
                    parent,
                    dataset,
                    creation,
                    order,
                });
            }
            StagedOp::CreateGroup {
                path,
                creation,
                link_phase_change,
                link_creation_order,
            } => {
                let order = self.next_link_order();
                self.creation_at
                    .entry(path.clone())
                    .or_insert(StagedIndex::Group(self.groups.len()));
                self.groups.push(StagedGroupCreation {
                    path,
                    creation,
                    link_phase_change,
                    link_creation_order,
                    order,
                });
            }
            StagedOp::CreateSymbolicLink {
                parent,
                name,
                target,
            } => {
                let order = self.next_link_order();
                let key = parent.join(&name);
                let index = self.symbolic_links().len();
                self.creation_at
                    .entry(key)
                    .or_insert(StagedIndex::SymbolicLink(index));
                self.rare_mut().symbolic_links.push(StagedSymbolicLink {
                    parent,
                    name,
                    target,
                    order,
                });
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
    /// discards.
    fn rewind(&mut self, mark: &StagedMark) {
        for i in mark.datasets..self.datasets.len() {
            let key = {
                let staged = &self.datasets[i];
                staged.parent.join(&staged.dataset.name)
            };
            // Repeated creations keep the index of their first occurrence.
            if self.creation_at.get(&key) == Some(&StagedIndex::Dataset(i)) {
                self.creation_at.remove(&key);
            }
        }
        for i in mark.groups..self.groups.len() {
            let key = self.groups[i].path.clone();
            if self.creation_at.get(&key) == Some(&StagedIndex::Group(i)) {
                self.creation_at.remove(&key);
            }
        }
        if let Some(rare) = &self.rare {
            for (i, link) in rare
                .symbolic_links
                .iter()
                .enumerate()
                .skip(mark.symbolic_links)
            {
                let key = link.parent.join(&link.name);
                if self.creation_at.get(&key) == Some(&StagedIndex::SymbolicLink(i)) {
                    self.creation_at.remove(&key);
                }
            }
            for (i, committed) in rare
                .committed_datatypes
                .iter()
                .enumerate()
                .skip(mark.committed_datatypes)
            {
                let key = committed.parent.join(&committed.name);
                if self.creation_at.get(&key) == Some(&StagedIndex::CommittedDatatype(i)) {
                    self.creation_at.remove(&key);
                }
            }
        }
        let StagedMark {
            datasets,
            writes,
            appends,
            groups,
            symbolic_links,
            committed_datatypes,
            group_attrs,
            dataset_attrs,
            deletes,
            copies,
            cross_copies,
        } = *mark;
        self.datasets.truncate(datasets);
        self.writes.truncate(writes);
        self.appends.truncate(appends);
        self.groups.truncate(groups);
        self.group_attrs.truncate(group_attrs);
        self.dataset_attrs.truncate(dataset_attrs);
        self.deletes.truncate(deletes);
        if let Some(rare) = self.rare.as_deref_mut() {
            rare.symbolic_links.truncate(symbolic_links);
            rare.committed_datatypes.truncate(committed_datatypes);
            rare.copies.truncate(copies);
            rare.cross_copies.truncate(cross_copies);
            if rare.is_empty() {
                self.rare = None;
            }
        }
    }

    /// Returns the prepared dataset at `path` after checking its indexed position.
    pub(super) fn dataset_at_mut(&mut self, path: &ObjectPathBuf) -> Option<&mut FlatDataset> {
        let i = self.dataset_position(path)?;
        self.datasets.get_mut(i).map(|staged| &mut staged.dataset)
    }

    /// Removes creations and edits at or below `path`, preserving staged deletions.
    ///
    /// Rebuilds creation indexes because subsequent vector positions may have changed.
    fn discard_creations_at(&mut self, path: &ObjectPathBuf) {
        let Self {
            datasets,
            writes,
            appends,
            groups,
            group_attrs,
            dataset_attrs,
            deletes,
            rare,
            creation_at: _,
        } = self;
        datasets.retain(|staged| !path.covers_child(&staged.parent, &staged.dataset.name));
        writes.retain(|entry| !entry.path.starts_with(path));
        appends.retain(|entry| !entry.path.starts_with(path));
        groups.retain(|group| !group.path.starts_with(path));
        group_attrs.retain(|(p, _)| !p.starts_with(path));
        dataset_attrs.retain(|(p, _)| !p.starts_with(path));
        if let Some(ops) = rare.as_deref_mut() {
            ops.symbolic_links
                .retain(|link| !path.covers_child(&link.parent, &link.name));
            ops.committed_datatypes
                .retain(|committed| !path.covers_child(&committed.parent, &committed.name));
            ops.copies.retain(|entry| !entry.dst.starts_with(path));
            ops.cross_copies
                .retain(|entry| !entry.dst.starts_with(path));
            if ops.is_empty() {
                *rare = None;
            }
        }
        let _ = &deletes;
        self.reindex();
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
            rare,
            creation_at,
        } = self;
        creation_at.clear();
        for (i, staged) in datasets.iter().enumerate() {
            creation_at
                .entry(staged.parent.join(&staged.dataset.name))
                .or_insert(StagedIndex::Dataset(i));
        }
        for (i, group) in groups.iter().enumerate() {
            creation_at
                .entry(group.path.clone())
                .or_insert(StagedIndex::Group(i));
        }
        if let Some(ops) = rare.as_deref() {
            for (i, link) in ops.symbolic_links.iter().enumerate() {
                creation_at
                    .entry(link.parent.join(&link.name))
                    .or_insert(StagedIndex::SymbolicLink(i));
            }
            for (i, committed) in ops.committed_datatypes.iter().enumerate() {
                creation_at
                    .entry(committed.parent.join(&committed.name))
                    .or_insert(StagedIndex::CommittedDatatype(i));
            }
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
            rare,
            creation_at: _,
        } = self;
        let (symbolic_links, committed_datatypes, copies, cross_copies) = match rare.as_deref() {
            Some(ops) => (
                ops.symbolic_links.len(),
                ops.committed_datatypes.len(),
                ops.copies.len(),
                ops.cross_copies.len(),
            ),
            None => (0, 0, 0, 0),
        };
        StagedMark {
            datasets: datasets.len(),
            writes: writes.len(),
            appends: appends.len(),
            groups: groups.len(),
            symbolic_links,
            committed_datatypes,
            group_attrs: group_attrs.len(),
            dataset_attrs: dataset_attrs.len(),
            deletes: deletes.len(),
            copies,
            cross_copies,
        }
    }

    /// Returns the prepared dataset at `path` after checking its indexed position.
    pub(super) fn dataset_at(&self, path: &ObjectPathBuf) -> Option<&FlatDataset> {
        let i = self.dataset_position(path)?;
        self.datasets.get(i).map(|staged| &staged.dataset)
    }

    /// Returns the identities of the creations staged at or below `path`.
    fn creations_under(&self, path: &ObjectPathBuf) -> impl Iterator<Item = CreationId> {
        let datasets = self
            .datasets
            .iter()
            .filter(|staged| path.covers_child(&staged.parent, &staged.dataset.name))
            .map(|staged| staged.creation);
        let groups = self
            .groups
            .iter()
            .filter(|group| group.path.starts_with(path))
            .map(|group| group.creation);
        datasets.chain(groups)
    }

    /// Returns the kind and identity of the creation staged at `path`.
    fn creation_at(&self, path: &ObjectPathBuf) -> Option<(StagedKind, CreationId)> {
        match *self.creation_at.get(path)? {
            StagedIndex::Dataset(i) => {
                let staged = self.datasets.get(i)?;
                path.covers_child(&staged.parent, &staged.dataset.name)
                    .then_some((StagedKind::Dataset, staged.creation))
            }
            StagedIndex::Group(i) => {
                let group = self.groups.get(i)?;
                (group.path == *path).then_some((StagedKind::Group, group.creation))
            }
            StagedIndex::SymbolicLink(_) | StagedIndex::CommittedDatatype(_) => None,
        }
    }

    fn target_at(&self, path: &ObjectPathBuf) -> Option<StagedTarget> {
        match *self.creation_at.get(path)? {
            StagedIndex::Dataset(i) => {
                let staged = self.datasets.get(i)?;
                path.covers_child(&staged.parent, &staged.dataset.name)
                    .then_some(StagedTarget::Creation {
                        kind: StagedKind::Dataset,
                        creation: staged.creation,
                    })
            }
            StagedIndex::Group(i) => {
                let group = self.groups.get(i)?;
                (group.path == *path).then_some(StagedTarget::Creation {
                    kind: StagedKind::Group,
                    creation: group.creation,
                })
            }
            StagedIndex::SymbolicLink(i) => {
                let link = self.symbolic_links().get(i)?;
                path.covers_child(&link.parent, &link.name)
                    .then(|| StagedTarget::SymbolicLink(link.target.clone()))
            }
            StagedIndex::CommittedDatatype(i) => {
                let committed = self.committed_datatypes().get(i)?;
                path.covers_child(&committed.parent, &committed.name)
                    .then(|| StagedTarget::CommittedDatatype(committed.datatype.clone()))
            }
        }
    }

    /// Returns whether a staged creation exists at `path` or any of its ancestors.
    fn has_creation_along(&self, path: &ObjectPathBuf) -> bool {
        (1..=path.len()).any(|depth| self.creation_at.contains_key(&path.prefix(depth)))
    }

    fn has_symbolic_link_ancestor(&self, path: &ObjectPathBuf) -> bool {
        !self.symbolic_links().is_empty()
            && (1..path.len()).any(|depth| self.has_symbolic_link_at(&path.prefix(depth)))
    }

    fn has_committed_datatype_ancestor(&self, path: &ObjectPathBuf) -> bool {
        !self.committed_datatypes().is_empty()
            && (1..path.len()).any(|depth| self.has_committed_datatype_at(&path.prefix(depth)))
    }

    fn has_creation_descendant(&self, path: &ObjectPathBuf) -> bool {
        self.groups
            .iter()
            .any(|group| group.path.len() > path.len() && group.path.starts_with(path))
            || self
                .datasets
                .iter()
                .any(|staged| staged.parent.starts_with(path))
            || self
                .symbolic_links()
                .iter()
                .any(|link| link.parent.starts_with(path))
            || self
                .committed_datatypes()
                .iter()
                .any(|committed| committed.parent.starts_with(path))
    }

    /// Returns whether the indexed group position contains `path`.
    fn has_group_at(&self, path: &ObjectPathBuf) -> bool {
        matches!(
            self.creation_at.get(path),
            Some(&StagedIndex::Group(i))
                if self.groups.get(i).is_some_and(|group| group.path == *path)
        )
    }

    pub(super) fn has_symbolic_link_at(&self, path: &ObjectPathBuf) -> bool {
        matches!(
            self.creation_at.get(path),
            Some(&StagedIndex::SymbolicLink(i))
                if self
                    .symbolic_links()
                    .get(i)
                    .is_some_and(|link| path.covers_child(&link.parent, &link.name))
        )
    }

    pub(super) fn has_committed_datatype_at(&self, path: &ObjectPathBuf) -> bool {
        matches!(
            self.creation_at.get(path),
            Some(&StagedIndex::CommittedDatatype(i))
                if self
                    .committed_datatypes()
                    .get(i)
                    .is_some_and(|committed| path.covers_child(&committed.parent, &committed.name))
        )
    }

    /// Returns a dataset's indexed position after checking its stored path.
    ///
    /// An out-of-range or mismatched index produces `None`.
    fn dataset_position(&self, path: &ObjectPathBuf) -> Option<usize> {
        let StagedIndex::Dataset(i) = *self.creation_at.get(path)? else {
            return None;
        };
        let staged = self.datasets.get(i)?;
        path.covers_child(&staged.parent, &staged.dataset.name)
            .then_some(i)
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

pub(super) struct StagedCopy {
    pub(super) src: ObjectPathBuf,
    pub(super) dst: ObjectPathBuf,
    pub(super) order: u64,
}

pub(super) struct StagedCrossCopy {
    pub(super) dst: ObjectPathBuf,
    pub(super) tree: CopyTree,
    pub(super) order: u64,
}

/// A prepared dataset creation with its parent group path and identity.
pub(super) struct StagedDataset {
    pub(super) parent: ObjectPathBuf,
    pub(super) dataset: FlatDataset,
    creation: CreationId,
    pub(super) order: u64,
}

pub(super) struct StagedGroupCreation {
    pub(super) path: ObjectPathBuf,
    creation: CreationId,
    pub(super) link_phase_change: Option<LinkPhaseChange>,
    pub(super) link_creation_order: Option<CreationOrder>,
    pub(super) order: u64,
}

pub(super) struct StagedSymbolicLink {
    pub(super) parent: ObjectPathBuf,
    pub(super) name: PathComponentBuf,
    pub(super) target: StagedSymbolicTarget,
    pub(super) order: u64,
}

pub(super) struct StagedCommittedDatatype {
    pub(super) parent: ObjectPathBuf,
    pub(super) name: PathComponentBuf,
    pub(super) datatype: Datatype,
    pub(super) order: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CreationKind {
    CommittedDatatype,
    Dataset,
    Group,
    SymbolicLink,
}

/// The object kind of a pending creation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StagedKind {
    /// A dataset prepared from a builder.
    Dataset,
    /// A group to be created during commit.
    Group,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum StagedTarget {
    CommittedDatatype(Datatype),
    Creation {
        kind: StagedKind,
        creation: CreationId,
    },
    SymbolicLink(StagedSymbolicTarget),
}

impl StagedTarget {
    pub(crate) fn to_link_target(&self) -> LinkTarget {
        match self {
            Self::CommittedDatatype(_) | Self::Creation { .. } => LinkTarget::Hard,
            Self::SymbolicLink(target) => target.to_link_target(),
        }
    }
}

/// A pending creation visible at a path through [`WriteEngine::staged_object`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StagedObject {
    pub(crate) target: StagedTarget,
    /// Whether staged deletions permit replacement of a committed link at this path.
    pub(crate) replaces_link: bool,
}

/// A direct child to merge into a group's committed listing.
pub(crate) struct StagedChild {
    /// The final path component of the child.
    pub(crate) name: String,
    /// The root-relative path of the child.
    pub(crate) path: ObjectPathBuf,
    pub(crate) target: StagedTarget,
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
#[cfg_attr(
    all(feature = "provenance", target_pointer_width = "64"),
    expect(
        clippy::large_enum_variant,
        reason = "each operation moves into an unboxed per-kind vector, so a box adds one allocation"
    )
)]
pub(super) enum StagedOp {
    AppendDataset(ObjectPathBuf, AppendBuilder),
    CommitDatatype {
        parent: ObjectPathBuf,
        name: PathComponentBuf,
        datatype: Datatype,
    },
    CopyObject(ObjectPathBuf, ObjectPathBuf),
    CopyObjectFrom(ObjectPathBuf, CopyTree),
    /// The parent group path and prepared dataset, whose name is its final path component.
    CreateDataset(ObjectPathBuf, FlatDataset, CreationId),
    CreateGroup {
        path: ObjectPathBuf,
        creation: CreationId,
        link_phase_change: Option<LinkPhaseChange>,
        link_creation_order: Option<CreationOrder>,
    },
    CreateSymbolicLink {
        parent: ObjectPathBuf,
        name: PathComponentBuf,
        target: StagedSymbolicTarget,
    },
    DeleteObject(ObjectPathBuf),
    EditDatasetAttribute(ObjectPathBuf, AttrOp),
    EditGroupAttribute(ObjectPathBuf, AttrOp),
    WriteDataset(ObjectPathBuf, ValueOverwrite),
}

#[derive(Default)]
struct RareStagedOps {
    symbolic_links: Vec<StagedSymbolicLink>,
    committed_datatypes: Vec<StagedCommittedDatatype>,
    copies: Vec<StagedCopy>,
    cross_copies: Vec<StagedCrossCopy>,
}

impl RareStagedOps {
    fn is_empty(&self) -> bool {
        self.symbolic_links.is_empty()
            && self.committed_datatypes.is_empty()
            && self.copies.is_empty()
            && self.cross_copies.is_empty()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StagedIndex {
    CommittedDatatype(usize),
    Dataset(usize),
    Group(usize),
    SymbolicLink(usize),
}

/// Operation counts recorded before an append-only staging batch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct StagedMark {
    datasets: usize,
    writes: usize,
    appends: usize,
    groups: usize,
    symbolic_links: usize,
    committed_datatypes: usize,
    group_attrs: usize,
    dataset_attrs: usize,
    deletes: usize,
    copies: usize,
    cross_copies: usize,
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;

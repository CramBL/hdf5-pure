use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::cmp::Reverse;

use hdf5_pure_core::{PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::group::v2 as group_v2;

use super::InvalidatedAddresses;
use crate::edit::attributes::{self, AttrOp, EditedAttrs};
use crate::edit::copy::CopyTree;
use crate::edit::dataset::FlatDataset;
use crate::edit::group::{self, LinkCreationOrder, PreparedLinkRecord};
use crate::edit::object_header::{self, OhRegion, TimestampUpdate};
use crate::edit::staging::{StagedDataset, StagedGroupCreation, StagedSymbolicLink};
use crate::edit::{UNDEF, WriteEngine};
use crate::error::{Error, FormatError};
use crate::object_path::{ObjectPathBuf, PathComponentBuf};
use crate::source::OriginalSource as _;
use crate::type_builders::{self, ObjectRefTarget, StagedSymbolicTarget};

pub(super) struct PreparedReference {
    pub(super) byte_offset: usize,
    pub(super) target: ReferenceTarget,
}

#[derive(Debug, Eq, PartialEq)]
pub(in crate::edit) enum ReferenceTarget {
    Existing(RelativeAddress),
    Placed(ObjectPathBuf),
}

#[derive(Clone, Copy)]
pub(super) struct DatasetId {
    index: usize,
}

impl DatasetId {
    pub(super) const fn new(index: usize) -> Self {
        Self { index }
    }
}

pub(super) struct DatasetPayloads {
    datasets: Vec<Option<StagedDataset>>,
}

impl DatasetPayloads {
    pub(super) fn new(datasets: Vec<StagedDataset>) -> Self {
        Self {
            datasets: datasets.into_iter().map(Some).collect(),
        }
    }

    pub(super) fn take(&mut self, id: DatasetId) -> Result<StagedDataset, Error> {
        self.datasets
            .get_mut(id.index)
            .and_then(Option::take)
            .ok_or_else(|| {
                FormatError::Internal("a prepared dataset creation was already consumed".into())
                    .into()
            })
    }
}

#[derive(Clone, Copy)]
pub(super) enum CopyId {
    CrossFile(usize),
    SameFile(usize),
}

pub(super) struct CopyPayloads {
    same_file: Vec<Option<CopyTree>>,
    cross_file: Vec<Option<CopyTree>>,
}

impl CopyPayloads {
    pub(super) fn new(
        same_file: Vec<CopyTree>,
        cross_file: Vec<(ObjectPathBuf, CopyTree)>,
    ) -> Self {
        Self {
            same_file: same_file.into_iter().map(Some).collect(),
            cross_file: cross_file.into_iter().map(|(_, tree)| Some(tree)).collect(),
        }
    }

    pub(super) fn take(&mut self, id: CopyId) -> Result<CopyTree, Error> {
        let slot = match id {
            CopyId::SameFile(index) => self.same_file.get_mut(index),
            CopyId::CrossFile(index) => self.cross_file.get_mut(index),
        };
        slot.and_then(Option::take).ok_or_else(|| {
            FormatError::Internal("a prepared copy subtree was already consumed".into()).into()
        })
    }
}

pub(super) struct PlannedCopy {
    pub(super) parent: ObjectPathBuf,
    pub(super) dst: ObjectPathBuf,
    pub(super) leaf: PathComponentBuf,
    pub(super) id: CopyId,
}

pub(super) struct PlannedCreations {
    placement_order: Vec<ObjectPathBuf>,
    new_groups: BTreeMap<ObjectPathBuf, NewGroupPlan>,
    copies_by_parent: BTreeMap<ObjectPathBuf, Vec<(ObjectPathBuf, CopyId)>>,
    datasets_by_parent: BTreeMap<ObjectPathBuf, Vec<DatasetId>>,
    references: BTreeMap<ObjectPathBuf, Vec<PreparedReference>>,
}

struct NewGroupPlan {
    region: OhRegion,
    attrs: Option<EditedAttrs>,
    dense_links: bool,
    records: Vec<(ObjectPathBuf, PreparedLinkRecord)>,
    order: LinkCreationOrder,
}

#[derive(Clone, Copy)]
pub(super) struct CreationPlanInputs<'a> {
    pub(super) new_groups: &'a BTreeMap<ObjectPathBuf, &'a StagedGroupCreation>,
    pub(super) new_group_attrs: &'a BTreeMap<ObjectPathBuf, Vec<&'a AttrOp>>,
    pub(super) datasets: &'a [StagedDataset],
    pub(super) symbolic_links: &'a [StagedSymbolicLink],
    pub(super) copies: &'a [PlannedCopy],
    pub(super) modified_existing_paths: &'a BTreeSet<ObjectPathBuf>,
    pub(super) relocating_existing_paths: &'a BTreeSet<ObjectPathBuf>,
    pub(super) add_targets: &'a [ObjectPathBuf],
    pub(super) write_targets: &'a BTreeSet<ObjectPathBuf>,
    pub(super) delete_targets: &'a [ObjectPathBuf],
    pub(super) invalidated: &'a InvalidatedAddresses,
}

impl PlannedCreations {
    pub(super) fn is_empty(&self) -> bool {
        self.placement_order.is_empty()
    }

    pub(super) fn plan(
        engine: &WriteEngine,
        inputs: &CreationPlanInputs<'_>,
    ) -> Result<Self, Error> {
        let CreationPlanInputs {
            new_groups: staged_groups,
            new_group_attrs,
            datasets,
            symbolic_links,
            copies,
            modified_existing_paths,
            relocating_existing_paths,
            add_targets,
            write_targets,
            delete_targets,
            invalidated,
        } = *inputs;
        let widths = engine.context.widths();
        let opened = engine.opened_source();

        let mut copies_by_parent: BTreeMap<ObjectPathBuf, Vec<(ObjectPathBuf, CopyId)>> =
            BTreeMap::new();
        let mut new_child_copies: BTreeMap<ObjectPathBuf, Vec<(ObjectPathBuf, PathComponentBuf)>> =
            BTreeMap::new();
        for planned in copies {
            copies_by_parent
                .entry(planned.parent.clone())
                .or_default()
                .push((planned.dst.clone(), planned.id));
            if staged_groups.contains_key(&planned.parent) {
                new_child_copies
                    .entry(planned.parent.clone())
                    .or_default()
                    .push((planned.dst.clone(), planned.leaf.clone()));
            }
        }

        let mut raw_datasets_by_parent: BTreeMap<ObjectPathBuf, Vec<(DatasetId, &FlatDataset)>> =
            BTreeMap::new();
        for (
            index,
            StagedDataset {
                parent, dataset, ..
            },
        ) in datasets.iter().enumerate()
        {
            raw_datasets_by_parent
                .entry(parent.clone())
                .or_default()
                .push((DatasetId::new(index), dataset));
        }

        let mut new_child_groups: BTreeMap<ObjectPathBuf, Vec<(ObjectPathBuf, PathComponentBuf)>> =
            BTreeMap::new();
        for path in staged_groups.keys() {
            let Some((parent, leaf)) = path.split_leaf() else {
                return Err(Error::EditUnsupported("cannot create the root group"));
            };
            new_child_groups
                .entry(parent)
                .or_default()
                .push((path.clone(), leaf));
        }

        let mut new_child_symbolic_links: BTreeMap<
            &ObjectPathBuf,
            Vec<(&PathComponentBuf, &StagedSymbolicTarget)>,
        > = BTreeMap::new();
        for StagedSymbolicLink {
            parent,
            name,
            target,
        } in symbolic_links
        {
            if staged_groups.contains_key(parent) {
                new_child_symbolic_links
                    .entry(parent)
                    .or_default()
                    .push((name, target));
            }
        }

        let mut order_set: BTreeSet<ObjectPathBuf> = staged_groups.keys().cloned().collect();
        order_set.extend(copies_by_parent.keys().cloned());
        order_set.extend(raw_datasets_by_parent.keys().cloned());
        let mut placement_order: Vec<ObjectPathBuf> = order_set.into_iter().collect();
        placement_order.sort_by_key(|path| Reverse(path.len()));

        let mut datasets_by_parent: BTreeMap<ObjectPathBuf, Vec<DatasetId>> = BTreeMap::new();
        let mut new_groups: BTreeMap<ObjectPathBuf, NewGroupPlan> = BTreeMap::new();

        for (parent, mut entries) in raw_datasets_by_parent {
            entries.sort_by_key(|(_, fd)| fd.storage.reference_targets().is_some());
            datasets_by_parent.insert(parent, entries.into_iter().map(|(id, _)| id).collect());
        }

        for (path, staged_group) in staged_groups {
            let mut region = group::fresh_group_region_with_properties(
                widths,
                staged_group.link_phase_change,
                staged_group.link_creation_order,
            )?;
            let attrs = if let Some(ops) = new_group_attrs.get(path) {
                let edits = attributes::plan_attr_ops_with_target(
                    &opened,
                    &region,
                    ops,
                    engine.libver_target,
                )?;
                region = edits.region;
                Some(edits.attrs)
            } else {
                None
            };

            let child_copies = new_child_copies.remove(path).unwrap_or_default();
            let child_datasets = datasets_by_parent.get(path).map_or(&[][..], Vec::as_slice);
            let child_groups = new_child_groups.remove(path).unwrap_or_default();
            let child_symbolic_links = new_child_symbolic_links.remove(path).unwrap_or_default();

            let mut names: BTreeSet<&str> = BTreeSet::new();
            let mut adding: Vec<(ObjectPathBuf, &PathComponentBuf)> =
                Vec::with_capacity(child_copies.len() + child_datasets.len() + child_groups.len());
            for (child_path, leaf) in &child_copies {
                if !names.insert(leaf.as_str()) {
                    return Err(Error::EditUnsupported(
                        "a link with this name already exists in the target group",
                    ));
                }
                adding.push((child_path.clone(), leaf));
            }
            for id in child_datasets {
                let name = &datasets[id.index].dataset.name;
                if !names.insert(name.as_str()) {
                    return Err(Error::EditUnsupported(
                        "a link with this name already exists in the target group",
                    ));
                }
                adding.push((path.join(name), name));
            }
            for (child_path, leaf) in &child_groups {
                if !names.insert(leaf.as_str()) {
                    return Err(Error::EditUnsupported(
                        "a link with this name already exists in the target group",
                    ));
                }
                adding.push((child_path.clone(), leaf));
            }
            for (leaf, _) in &child_symbolic_links {
                if !names.insert(leaf.as_str()) {
                    return Err(Error::EditUnsupported(
                        "a link with this name already exists in the target group",
                    ));
                }
            }

            let mut order = LinkCreationOrder::for_region(&region)?;
            let mut records = Vec::with_capacity(adding.len());
            let has_links = !adding.is_empty() || !child_symbolic_links.is_empty();
            let dense_links = if !has_links {
                engine.plan_group_links(&region, false)?
            } else {
                let record_format = region.record_format();
                let offset_width = region.widths().offsets;
                for (child_path, name) in adding {
                    let record =
                        PreparedLinkRecord::hard(offset_width, record_format, name, order.take()?)?;
                    records.push((child_path, record));
                }
                for (leaf, target) in &child_symbolic_links {
                    let record =
                        PreparedLinkRecord::symbolic(record_format, leaf, target, order.take()?)?;
                    region.push_bytes(record.as_bytes());
                }
                let mut dry_run = region.clone();
                for (_, record) in &records {
                    dry_run.push_bytes(record.as_bytes());
                }
                order.record(&mut dry_run)?;
                engine.plan_group_links(&dry_run, false)?
            };

            new_groups.insert(
                path.clone(),
                NewGroupPlan {
                    region,
                    attrs,
                    dense_links,
                    records,
                    order,
                },
            );
        }

        let mut references: BTreeMap<ObjectPathBuf, Vec<PreparedReference>> = BTreeMap::new();
        let mut prior_paths: BTreeSet<ObjectPathBuf> = BTreeSet::new();
        let mut fixed_prior_groups: BTreeSet<ObjectPathBuf> = BTreeSet::new();

        for key in &placement_order {
            if let Some(copies) = copies_by_parent.get(key) {
                for (dst_path, _) in copies {
                    prior_paths.insert(dst_path.clone());
                }
            }
            if let Some(dataset_ids) = datasets_by_parent.get(key) {
                for id in dataset_ids {
                    let fd = &datasets[id.index].dataset;
                    let dataset_path = key.join(&fd.name);
                    if let Some(patches) = fd.storage.reference_targets()
                        && !patches.is_empty()
                    {
                        let mut resolved = Vec::with_capacity(patches.len());
                        for patch in patches {
                            let target = resolve_fixed_reference_target(
                                &patch.target,
                                &prior_paths,
                                &fixed_prior_groups,
                                modified_existing_paths,
                                add_targets,
                                write_targets,
                                delete_targets,
                                invalidated,
                                &opened,
                                engine,
                            )?;
                            resolved.push(PreparedReference {
                                byte_offset: patch.byte_offset,
                                target,
                            });
                        }
                        references.insert(dataset_path.clone(), resolved);
                    }
                    prior_paths.insert(dataset_path);
                }
            }
            if staged_groups.contains_key(key) {
                prior_paths.insert(key.clone());
            } else if !relocating_existing_paths.contains(key) {
                fixed_prior_groups.insert(key.clone());
            }
        }

        Ok(Self {
            placement_order,
            new_groups,
            copies_by_parent,
            datasets_by_parent,
            references,
        })
    }

    pub(super) fn place(
        self,
        engine: &mut WriteEngine,
        payloads: &mut DatasetPayloads,
        copy_payloads: &mut CopyPayloads,
        timestamp_update: TimestampUpdate,
    ) -> Result<BTreeMap<ObjectPathBuf, ObjectId>, Error> {
        let Self {
            placement_order,
            mut new_groups,
            mut copies_by_parent,
            mut datasets_by_parent,
            mut references,
        } = self;
        let base = engine.context.address_map();
        let mut placed_paths: BTreeMap<ObjectPathBuf, ObjectId> = BTreeMap::new();

        for key in placement_order {
            if let Some(copies) = copies_by_parent.remove(&key) {
                for (dst_path, copy_id) in copies {
                    let tree = copy_payloads.take(copy_id)?;
                    let root_id = engine.write_copy_subtree(&tree, timestamp_update)?;
                    placed_paths.insert(dst_path, root_id);
                }
            }
            if let Some(dataset_ids) = datasets_by_parent.remove(&key) {
                for id in dataset_ids {
                    let StagedDataset {
                        dataset: mut fd, ..
                    } = payloads.take(id)?;
                    let dataset_path = key.join(&fd.name);
                    engine.resolve_dataset_attributes(&mut fd)?;
                    if fd.storage.take_reference_targets().is_some()
                        && let Some(patches) = references.remove(&dataset_path)
                    {
                        for PreparedReference {
                            byte_offset,
                            target,
                        } in patches
                        {
                            let address = match target {
                                ReferenceTarget::Existing(address) => address,
                                ReferenceTarget::Placed(path) => base.to_stored(
                                    placed_paths
                                        .get(&path)
                                        .ok_or_else(|| {
                                            FormatError::Internal(
                                                "a prepared reference target has not been placed"
                                                    .into(),
                                            )
                                        })?
                                        .header_address(),
                                )?,
                            };
                            type_builders::write_reference_address(
                                fd.storage.raw_mut()?,
                                byte_offset,
                                address,
                            );
                        }
                    }
                    let oh_addr = engine.write_dataset_in_sector(&mut fd)?;
                    placed_paths.insert(dataset_path, oh_addr);
                }
            }

            if let Some(group_plan) = new_groups.remove(&key) {
                let NewGroupPlan {
                    mut region,
                    attrs,
                    dense_links,
                    records,
                    order,
                } = group_plan;
                for (child_path, mut record) in records {
                    let target_id = placed_paths.get(&child_path).ok_or_else(|| {
                        FormatError::Internal(
                            "a newly created child object has not been placed".into(),
                        )
                    })?;
                    record.patch_target(base.to_stored(target_id.header_address())?)?;
                    region.push_bytes(record.as_bytes());
                }
                order.record(&mut region)?;
                if let Some(attrs) = attrs {
                    engine.place_edited_attrs(&mut region, attrs)?;
                }
                engine.place_group_links(&mut region, dense_links)?;
                let oh = object_header::build_v2_object_header_continuation_capable(
                    &region,
                    timestamp_update,
                )?;
                let group_id = engine.place_sector_aligned_object_header(&oh)?;
                placed_paths.insert(key, group_id);
            }
        }

        Ok(placed_paths)
    }
}

pub(in crate::edit) fn resolve_fixed_reference_target(
    target: &ObjectRefTarget,
    prior_paths: &BTreeSet<ObjectPathBuf>,
    fixed_prior_groups: &BTreeSet<ObjectPathBuf>,
    modified_existing_paths: &BTreeSet<ObjectPathBuf>,
    add_targets: &[ObjectPathBuf],
    write_targets: &BTreeSet<ObjectPathBuf>,
    delete_targets: &[ObjectPathBuf],
    invalidated: &InvalidatedAddresses,
    opened: &crate::source::OpenedSource<'_>,
    engine: &WriteEngine,
) -> Result<ReferenceTarget, Error> {
    let path = match target {
        ObjectRefTarget::Raw(addr) => {
            if let Some(refusal) = invalidated.refusal(*addr) {
                return Err(Error::EditUnsupported(refusal));
            }
            return Ok(ReferenceTarget::Existing(*addr));
        }
        ObjectRefTarget::Path(path) => path,
        ObjectRefTarget::SourceIndex(_) => {
            return Err(FormatError::Internal(
                "a source object index reaches an edit reference writer".into(),
            )
            .into());
        }
    };
    let base = opened.address_map();
    if prior_paths.contains(path) {
        return Ok(ReferenceTarget::Placed(path.clone()));
    }
    if !fixed_prior_groups.contains(path)
        && (modified_existing_paths.contains(path)
            || add_targets.iter().any(|target| path.starts_with(target))
            || write_targets.contains(path))
    {
        return Err(Error::EditUnsupported(
            "an object-reference dataset targets a path this commit is still writing\n\
             HINT: use separate commits",
        ));
    }
    if delete_targets
        .iter()
        .any(|deleted| path.starts_with(deleted))
    {
        return Err(Error::EditUnsupported(
            "an object-reference dataset targets an object this commit deletes, or one \
             under it; the reference would be left pointing at storage the delete can \
             reclaim",
        ));
    }
    let stored = match group_v2::resolve_path_any(
        opened.physical_view(),
        AccessMode::ReadWrite,
        engine.context.superblock(),
        &path.as_path(),
    ) {
        Ok(addr) => {
            let stored = base.to_stored(PhysicalAddress::new(addr))?;
            if let Some(refusal) = invalidated.refusal(stored) {
                return Err(Error::EditUnsupported(refusal));
            }
            stored
        }
        Err(_) => RelativeAddress::new(UNDEF),
    };
    Ok(ReferenceTarget::Existing(stored))
}

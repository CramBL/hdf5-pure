use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;

use crate::userblock::Userblock;

use super::config::FileSpacePreset;
use super::config::InitialConfig;
use super::op::ATTR_NAMES;
use super::op::AppendPayload;
use super::op::AttrTarget;
use super::op::DatasetLayout;
use super::op::DatasetValues;
use super::op::EditOp;
use super::op::ModelAttrValue;
use super::op::OverwritePayload;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupState {
    pub attrs: BTreeMap<String, AttrValue>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatasetState {
    pub attrs: BTreeMap<String, AttrValue>,
    pub layout: DatasetLayout,
    pub values: DatasetValues,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreeState {
    pub datasets: BTreeMap<String, DatasetState>,
    pub groups: BTreeMap<String, GroupState>,
}

impl TreeState {
    pub fn contains_path(&self, path: &str) -> bool {
        self.groups.contains_key(path) || self.datasets.contains_key(path)
    }

    pub fn parent_group_exists(&self, path: &str) -> bool {
        match path.rsplit_once('/') {
            None => true,
            Some((parent, _)) => self.groups.contains_key(parent),
        }
    }

    pub fn remove_subtree(&mut self, path: &str) -> bool {
        if self.datasets.remove(path).is_some() {
            return true;
        }
        if self.groups.remove(path).is_none() {
            return false;
        }
        let prefix = format!("{path}/");
        self.groups.retain(|key, _| !key.starts_with(&prefix));
        self.datasets.retain(|key, _| !key.starts_with(&prefix));
        true
    }

    pub fn child_groups(&self, parent: &str) -> Vec<String> {
        let mut names = Vec::new();
        for path in self.groups.keys() {
            if let Some(child) = direct_child_name(parent, path) {
                names.push(child.to_owned());
            }
        }
        names
    }

    pub fn child_datasets(&self, parent: &str) -> Vec<String> {
        let mut names = Vec::new();
        for path in self.datasets.keys() {
            if let Some(child) = direct_child_name(parent, path) {
                names.push(child.to_owned());
            }
        }
        names
    }

    pub fn attrs_of(&self, target: &AttrTarget) -> Option<&BTreeMap<String, AttrValue>> {
        match target {
            AttrTarget::Root => self.groups.get("").map(|group| &group.attrs),
            AttrTarget::Path(path) => self
                .groups
                .get(path)
                .map(|group| &group.attrs)
                .or_else(|| self.datasets.get(path).map(|dataset| &dataset.attrs)),
        }
    }

    pub fn attrs_of_mut(
        &mut self,
        target: &AttrTarget,
    ) -> Option<&mut BTreeMap<String, AttrValue>> {
        match target {
            AttrTarget::Root => self.groups.get_mut("").map(|group| &mut group.attrs),
            AttrTarget::Path(path) => {
                if let Some(group) = self.groups.get_mut(path) {
                    Some(&mut group.attrs)
                } else {
                    self.datasets
                        .get_mut(path)
                        .map(|dataset| &mut dataset.attrs)
                }
            }
        }
    }
}

impl Default for TreeState {
    fn default() -> Self {
        let mut groups = BTreeMap::new();
        groups.insert(String::new(), GroupState::default());
        Self {
            datasets: BTreeMap::new(),
            groups,
        }
    }
}

#[derive(Debug)]
pub struct AbstractModel {
    committed: TreeState,
    file_space: FileSpacePreset,
    has_staged_edits: bool,
    staged: TreeState,
    staged_additions: BTreeSet<String>,
    staged_appended: BTreeSet<String>,
    staged_attr_edits: BTreeSet<String>,
    staged_copies: BTreeSet<String>,
    staged_copy_sources: BTreeSet<String>,
    staged_created_or_deleted: BTreeSet<String>,
    staged_deletes: BTreeSet<String>,
    staged_overwritten: BTreeSet<String>,
    userblock: Option<Userblock>,
    widths: (OffsetWidth, LengthWidth),
}

impl AbstractModel {
    pub fn new(config: &InitialConfig, userblock: Option<Userblock>) -> Self {
        Self {
            committed: TreeState::default(),
            file_space: config.file_space,
            has_staged_edits: false,
            staged: TreeState::default(),
            staged_additions: BTreeSet::new(),
            staged_appended: BTreeSet::new(),
            staged_attr_edits: BTreeSet::new(),
            staged_copies: BTreeSet::new(),
            staged_copy_sources: BTreeSet::new(),
            staged_created_or_deleted: BTreeSet::new(),
            staged_deletes: BTreeSet::new(),
            staged_overwritten: BTreeSet::new(),
            userblock,
            widths: (config.offset_width, config.length_width),
        }
    }

    pub fn committed(&self) -> &TreeState {
        &self.committed
    }

    pub fn staged(&self) -> &TreeState {
        &self.staged
    }

    pub const fn file_space(&self) -> FileSpacePreset {
        self.file_space
    }

    pub const fn has_staged_edits(&self) -> bool {
        self.has_staged_edits
    }

    pub fn userblock(&self) -> Option<&Userblock> {
        self.userblock.as_ref()
    }

    pub const fn widths(&self) -> (OffsetWidth, LengthWidth) {
        self.widths
    }

    pub fn can_apply(&self, op: &EditOp) -> bool {
        match op {
            EditOp::CreateGroup { path } => {
                !path.is_empty()
                    && !self.staged.contains_path(path)
                    && self.staged.parent_group_exists(path)
                    && !self.parent_is_staged_copy(path)
                    && !self.overlaps_copy_source(path)
            }
            EditOp::CreateDataset {
                layout,
                path,
                values,
                ..
            } => {
                !path.is_empty()
                    && !self.staged.contains_path(path)
                    && self.staged.parent_group_exists(path)
                    && !self.parent_is_staged_copy(path)
                    && !self.overlaps_copy_source(path)
                    && (values.is_fixed_size() || *layout == DatasetLayout::Contiguous)
                    && (!layout.is_unlimited_chunked() || self.widths.1 == LengthWidth::Eight)
            }
            EditOp::Delete { path } => self.can_delete(path),
            EditOp::Overwrite { path, .. } => self.can_overwrite(path),
            EditOp::AppendStaged { path, .. } => self.can_append_staged(path),
            EditOp::AppendImmediate { path, .. } => self.can_append_immediate(path),
            EditOp::SetAttr { target, .. } | EditOp::SetAttrBatch { target, .. } => {
                self.is_committed_unmodified_target(target)
            }
            EditOp::DeleteAttr { target, name } => {
                self.is_committed_unmodified_target(target)
                    && self
                        .staged
                        .attrs_of(target)
                        .is_some_and(|attrs| attrs.contains_key(name))
            }
            EditOp::DeleteAttrBatch { target, .. } => {
                self.is_committed_unmodified_target(target)
                    && self
                        .staged
                        .attrs_of(target)
                        .is_some_and(|attrs| !attrs.is_empty())
            }
            EditOp::Copy { src, dst } => self.can_copy(src, dst),
            EditOp::Commit
            | EditOp::DiscardStaged
            | EditOp::Sync
            | EditOp::CloseAndReopen
            | EditOp::Repack => true,
        }
    }

    pub fn apply(&mut self, op: &EditOp) -> bool {
        if !self.can_apply(op) {
            return false;
        }
        match op {
            EditOp::CreateGroup { path } => {
                self.staged
                    .groups
                    .insert(path.clone(), GroupState::default());
                self.staged_additions.insert(path.clone());
                self.staged_created_or_deleted.insert(path.clone());
                self.has_staged_edits = true;
            }
            EditOp::CreateDataset {
                attrs,
                layout,
                path,
                values,
            } => {
                let mut attr_map = BTreeMap::new();
                for (name, value) in attrs {
                    attr_map.insert(name.clone(), value.to_attr_value());
                }
                self.staged.datasets.insert(
                    path.clone(),
                    DatasetState {
                        attrs: attr_map,
                        layout: *layout,
                        values: values.clone(),
                    },
                );
                self.staged_additions.insert(path.clone());
                self.staged_created_or_deleted.insert(path.clone());
                self.has_staged_edits = true;
            }
            EditOp::Delete { path } => {
                let prefix = format!("{path}/");
                let removed_paths: Vec<String> = self
                    .staged
                    .groups
                    .keys()
                    .chain(self.staged.datasets.keys())
                    .filter(|key| *key == path || key.starts_with(&prefix))
                    .cloned()
                    .collect();
                let was_committed = self.committed.contains_path(path);
                self.staged.remove_subtree(path);
                for removed in removed_paths {
                    self.staged_created_or_deleted.insert(removed);
                }
                if was_committed {
                    self.staged_deletes.insert(path.clone());
                }
                self.has_staged_edits = true;
            }
            EditOp::Overwrite { path, payload } => {
                self.apply_overwrite(path, *payload);
            }
            EditOp::AppendStaged { path, payload } => {
                self.apply_append_staged(path, *payload);
            }
            EditOp::AppendImmediate { path, payload } => {
                self.apply_append_immediate(path, *payload);
            }
            EditOp::SetAttr {
                name,
                target,
                value,
            } => {
                if let Some(attrs) = self.staged.attrs_of_mut(target) {
                    attrs.insert(name.clone(), value.to_attr_value());
                    self.record_attr_edit(target);
                    self.has_staged_edits = true;
                }
            }
            EditOp::DeleteAttr { name, target } => {
                if let Some(attrs) = self.staged.attrs_of_mut(target) {
                    attrs.remove(name);
                    self.record_attr_edit(target);
                    self.has_staged_edits = true;
                }
            }
            EditOp::SetAttrBatch { count, target } => {
                self.apply_set_attr_batch(target, *count);
            }
            EditOp::DeleteAttrBatch { count, target } => {
                self.apply_delete_attr_batch(target, *count);
            }
            EditOp::Copy { src, dst } => {
                self.apply_copy(src, dst);
            }
            EditOp::Commit | EditOp::CloseAndReopen => {
                self.promote_staged();
            }
            EditOp::DiscardStaged => {
                self.staged = self.committed.clone();
                self.clear_staged_tracking();
            }
            EditOp::Sync => {}
            EditOp::Repack => {
                self.promote_staged();
                self.userblock = None;
                self.widths = (OffsetWidth::Eight, LengthWidth::Eight);
            }
        }
        true
    }

    pub fn batch_attr_entries(count: u8) -> Vec<(&'static str, AttrValue)> {
        let take = usize::from(count).min(ATTR_NAMES.len());
        ATTR_NAMES[..take]
            .iter()
            .enumerate()
            .map(|(index, &name)| (name, ModelAttrValue::I32(index as i32).to_attr_value()))
            .collect()
    }

    pub fn batch_delete_attr_names(&self, target: &AttrTarget, count: u8) -> Vec<String> {
        let Some(attrs) = self.staged.attrs_of(target) else {
            return Vec::new();
        };
        let limit = usize::from(count);
        ATTR_NAMES
            .iter()
            .filter(|&&name| attrs.contains_key(name))
            .take(limit)
            .map(|&name| name.to_owned())
            .collect()
    }

    fn can_delete(&self, path: &str) -> bool {
        if path.is_empty()
            || !self.staged.contains_path(path)
            || self.overlaps_staged_addition(path)
            || self.overlaps_copy_source(path)
            || self
                .staged_deletes
                .iter()
                .any(|deleted| paths_overlap(path, deleted))
        {
            return false;
        }
        let prefix = format!("{path}/");
        !self
            .staged_attr_edits
            .iter()
            .any(|edited| edited == path || edited.starts_with(&prefix))
            && !self
                .staged_overwritten
                .iter()
                .any(|edited| edited == path || edited.starts_with(&prefix))
            && !self
                .staged_appended
                .iter()
                .any(|edited| edited == path || edited.starts_with(&prefix))
    }

    fn can_overwrite(&self, path: &str) -> bool {
        self.committed.datasets.contains_key(path)
            && self.staged.datasets.contains_key(path)
            && !self.staged_created_or_deleted.contains(path)
            && !self.staged_appended.contains(path)
            && !self.overlaps_copy_source(path)
    }

    fn can_append_staged(&self, path: &str) -> bool {
        let Some(dataset) = self.committed.datasets.get(path) else {
            return false;
        };
        self.staged.datasets.contains_key(path)
            && !self.staged_created_or_deleted.contains(path)
            && !self.staged_overwritten.contains(path)
            && !self.overlaps_copy_source(path)
            && dataset.layout.is_unlimited_chunked()
            && dataset.values.is_fixed_size()
    }

    fn can_append_immediate(&self, path: &str) -> bool {
        if self.has_staged_edits
            || self.userblock.is_some()
            || (self.file_space.is_paged() && !self.file_space.is_persistent())
        {
            return false;
        }
        self.committed.datasets.get(path).is_some_and(|dataset| {
            dataset.layout.is_unlimited_chunked() && dataset.values.is_fixed_size()
        })
    }

    fn is_committed_unmodified_target(&self, target: &AttrTarget) -> bool {
        match target {
            AttrTarget::Root => true,
            AttrTarget::Path(path) => {
                self.committed.contains_path(path)
                    && self.staged.contains_path(path)
                    && !self.staged_created_or_deleted.contains(path)
                    && !self.overlaps_copy_source(path)
            }
        }
    }

    fn can_copy(&self, src: &str, dst: &str) -> bool {
        if src.is_empty() || dst.is_empty() || src == dst {
            return false;
        }
        if !self.committed.contains_path(src) || self.staged.contains_path(dst) {
            return false;
        }
        if !self.staged.parent_group_exists(dst) || self.parent_is_staged_copy(dst) {
            return false;
        }
        let src_prefix = format!("{src}/");
        if dst.starts_with(&src_prefix) {
            return false;
        }
        !self
            .staged_created_or_deleted
            .iter()
            .any(|path| path == src || path.starts_with(&src_prefix))
            && !self
                .staged_attr_edits
                .iter()
                .any(|path| path == src || path.starts_with(&src_prefix))
            && !self
                .staged_overwritten
                .iter()
                .any(|path| path == src || path.starts_with(&src_prefix))
            && !self
                .staged_appended
                .iter()
                .any(|path| path == src || path.starts_with(&src_prefix))
    }

    fn apply_overwrite(&mut self, path: &str, payload: OverwritePayload) {
        if let Some(dataset) = self.staged.datasets.get_mut(path) {
            dataset.values = dataset.values.synthesize_overwrite(payload);
            self.staged_overwritten.insert(path.to_owned());
            self.has_staged_edits = true;
        }
    }

    fn apply_append_staged(&mut self, path: &str, payload: AppendPayload) {
        if let Some(dataset) = self.staged.datasets.get_mut(path)
            && let Some(tail) = dataset.values.synthesize_append(payload)
        {
            dataset.values.extend_from(&tail);
            self.staged_appended.insert(path.to_owned());
            self.has_staged_edits = true;
        }
    }

    fn apply_append_immediate(&mut self, path: &str, payload: AppendPayload) {
        let Some(tail) = self
            .committed
            .datasets
            .get(path)
            .and_then(|dataset| dataset.values.synthesize_append(payload))
        else {
            return;
        };
        if let Some(dataset) = self.committed.datasets.get_mut(path) {
            dataset.values.extend_from(&tail);
        }
        if let Some(dataset) = self.staged.datasets.get_mut(path) {
            dataset.values.extend_from(&tail);
        }
    }

    fn apply_set_attr_batch(&mut self, target: &AttrTarget, count: u8) {
        if let Some(attrs) = self.staged.attrs_of_mut(target) {
            for (name, value) in Self::batch_attr_entries(count) {
                attrs.insert(name.to_owned(), value);
            }
            self.record_attr_edit(target);
            self.has_staged_edits = true;
        }
    }

    fn apply_delete_attr_batch(&mut self, target: &AttrTarget, count: u8) {
        let names = self.batch_delete_attr_names(target, count);
        if let Some(attrs) = self.staged.attrs_of_mut(target) {
            for name in names {
                attrs.remove(&name);
            }
            self.record_attr_edit(target);
            self.has_staged_edits = true;
        }
    }

    fn apply_copy(&mut self, src: &str, dst: &str) {
        if let Some(dataset) = self.committed.datasets.get(src).cloned() {
            self.staged.datasets.insert(dst.to_owned(), dataset);
            self.staged_additions.insert(dst.to_owned());
            self.staged_copies.insert(dst.to_owned());
            self.staged_copy_sources.insert(src.to_owned());
            self.staged_created_or_deleted.insert(dst.to_owned());
            self.has_staged_edits = true;
            return;
        }
        if let Some(group) = self.committed.groups.get(src).cloned() {
            self.staged.groups.insert(dst.to_owned(), group);
            self.staged_additions.insert(dst.to_owned());
            self.staged_copies.insert(dst.to_owned());
            self.staged_copy_sources.insert(src.to_owned());
            self.staged_created_or_deleted.insert(dst.to_owned());
            let src_prefix = format!("{src}/");
            let child_groups: Vec<(String, GroupState)> = self
                .committed
                .groups
                .iter()
                .filter_map(|(key, value)| {
                    key.strip_prefix(&src_prefix)
                        .map(|rest| (format!("{dst}/{rest}"), value.clone()))
                })
                .collect();
            let child_datasets: Vec<(String, DatasetState)> = self
                .committed
                .datasets
                .iter()
                .filter_map(|(key, value)| {
                    key.strip_prefix(&src_prefix)
                        .map(|rest| (format!("{dst}/{rest}"), value.clone()))
                })
                .collect();
            for (path, state) in child_groups {
                self.staged_additions.insert(path.clone());
                self.staged_copies.insert(path.clone());
                self.staged_created_or_deleted.insert(path.clone());
                self.staged.groups.insert(path, state);
            }
            for (path, state) in child_datasets {
                self.staged_additions.insert(path.clone());
                self.staged_copies.insert(path.clone());
                self.staged_created_or_deleted.insert(path.clone());
                self.staged.datasets.insert(path, state);
            }
            self.has_staged_edits = true;
        }
    }

    fn record_attr_edit(&mut self, target: &AttrTarget) {
        if let AttrTarget::Path(path) = target {
            self.staged_attr_edits.insert(path.clone());
        }
    }

    fn overlaps_copy_source(&self, path: &str) -> bool {
        self.staged_copy_sources
            .iter()
            .any(|src| paths_overlap(path, src))
    }

    fn parent_is_staged_copy(&self, path: &str) -> bool {
        match path.rsplit_once('/') {
            None => false,
            Some((parent, _)) => self.staged_copies.contains(parent),
        }
    }

    fn overlaps_staged_addition(&self, path: &str) -> bool {
        self.staged_additions
            .iter()
            .any(|added| paths_overlap(path, added))
    }

    fn promote_staged(&mut self) {
        self.committed = self.staged.clone();
        self.clear_staged_tracking();
    }

    fn clear_staged_tracking(&mut self) {
        self.has_staged_edits = false;
        self.staged_additions.clear();
        self.staged_attr_edits.clear();
        self.staged_copies.clear();
        self.staged_copy_sources.clear();
        self.staged_created_or_deleted.clear();
        self.staged_deletes.clear();
        self.staged_overwritten.clear();
        self.staged_appended.clear();
    }
}

fn paths_overlap(left: &str, right: &str) -> bool {
    left == right
        || left
            .strip_prefix(right)
            .is_some_and(|rest| rest.starts_with('/'))
        || right
            .strip_prefix(left)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn direct_child_name<'a>(parent: &str, candidate: &'a str) -> Option<&'a str> {
    if candidate.is_empty() {
        return None;
    }
    if parent.is_empty() {
        return (!candidate.contains('/')).then_some(candidate);
    }
    let rest = candidate
        .strip_prefix(parent)
        .and_then(|tail| tail.strip_prefix('/'))?;
    (!rest.contains('/')).then_some(rest)
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_engine::LibVer;
    use hdf5_pure_engine::LinkPhaseChange;

    use crate::edit_model::config::FileSpacePreset;
    use crate::edit_model::config::InitialConfig;
    use crate::edit_model::op::AppendPayload;
    use crate::edit_model::op::AttrTarget;
    use crate::edit_model::op::DatasetLayout;
    use crate::edit_model::op::DatasetValues;
    use crate::edit_model::op::EditOp;
    use crate::edit_model::op::OverwritePayload;

    use super::AbstractModel;

    fn sample_config() -> InitialConfig {
        InitialConfig {
            file_space: FileSpacePreset::FsmAggrPersistent,
            libver_low: LibVer::V110,
            offset_width: OffsetWidth::Four,
            length_width: LengthWidth::Eight,
            userblock_size: None,
            root_link_phase_change: LinkPhaseChange::builder()
                .max_compact::<2>()
                .min_dense::<1>()
                .build(),
        }
    }

    #[test]
    fn commit_discard_sync_and_repack_update_model_state() {
        let mut model = AbstractModel::new(&sample_config(), None);
        assert!(!model.apply(&EditOp::CreateGroup { path: "a/b".into() }));
        assert!(model.apply(&EditOp::CreateGroup { path: "a".into() }));
        assert!(model.apply(&EditOp::CreateGroup { path: "a/b".into() }));
        assert!(model.has_staged_edits());
        assert!(model.staged().groups.contains_key("a"));
        assert!(model.staged().groups.contains_key("a/b"));
        assert!(!model.committed().groups.contains_key("a"));

        assert!(model.apply(&EditOp::DiscardStaged));
        assert!(!model.has_staged_edits());
        assert!(!model.staged().groups.contains_key("a"));

        assert!(model.apply(&EditOp::CreateDataset {
            attrs: Vec::new(),
            layout: DatasetLayout::Contiguous,
            path: "vl".into(),
            values: DatasetValues::VarLenStrings(vec!["hi".into()]),
        }));
        assert!(model.apply(&EditOp::Sync));
        assert!(model.has_staged_edits());
        assert!(model.apply(&EditOp::Commit));
        assert!(!model.has_staged_edits());
        assert!(model.committed().datasets.contains_key("vl"));

        assert!(model.apply(&EditOp::Repack));
        assert!(model.userblock().is_none());
        assert_eq!(model.widths(), (OffsetWidth::Eight, LengthWidth::Eight));
        assert!(model.committed().datasets.contains_key("vl"));
    }

    #[test]
    fn overwrite_and_append_preconditions_match_engine_contract() {
        let mut model = AbstractModel::new(&sample_config(), None);
        let create = EditOp::CreateDataset {
            attrs: Vec::new(),
            layout: DatasetLayout::Chunked {
                chunk_len: 2,
                deflate_level: None,
                shuffle: false,
                unlimited: true,
            },
            path: "d".into(),
            values: DatasetValues::I32(vec![1, 2, 3]),
        };
        assert!(model.apply(&create));

        let overwrite = EditOp::Overwrite {
            path: "d".into(),
            payload: OverwritePayload {
                compressible: true,
                seed: 7,
                string_len_class: 1,
            },
        };
        let append_immediate = EditOp::AppendImmediate {
            path: "d".into(),
            payload: AppendPayload {
                compressible: false,
                count: 2,
                seed: 11,
            },
        };
        assert!(!model.can_apply(&overwrite));
        assert!(!model.can_apply(&append_immediate));

        assert!(model.apply(&EditOp::Commit));
        assert!(model.apply(&append_immediate));
        assert_eq!(model.committed().datasets["d"].values.len(), 5);
        assert_eq!(model.staged().datasets["d"].values.len(), 5);

        assert!(model.apply(&overwrite));
        assert_eq!(model.staged().datasets["d"].values.len(), 5);
        assert!(model.apply(&EditOp::Commit));
        assert_eq!(model.committed().datasets["d"].values.len(), 5);

        assert!(model.apply(&EditOp::SetAttrBatch {
            count: 10,
            target: AttrTarget::Path("d".into()),
        }));
        assert_eq!(model.staged().datasets["d"].attrs.len(), 10);
        assert!(model.apply(&EditOp::DeleteAttrBatch {
            count: 6,
            target: AttrTarget::Path("d".into()),
        }));
        assert_eq!(model.staged().datasets["d"].attrs.len(), 4);
        assert_eq!(model.committed().child_datasets(""), vec!["d"]);
        assert!(model.committed().child_groups("").is_empty());

        let narrow_config = InitialConfig {
            length_width: LengthWidth::Four,
            ..sample_config()
        };
        let narrow_model = AbstractModel::new(&narrow_config, None);
        assert!(!narrow_model.can_apply(&create));

        let non_persistent_paged = InitialConfig {
            file_space: FileSpacePreset::PageNonPersistent,
            ..sample_config()
        };
        let mut paged_model = AbstractModel::new(&non_persistent_paged, None);
        assert!(paged_model.apply(&create));
        assert!(paged_model.apply(&EditOp::Commit));
        assert!(!paged_model.can_apply(&append_immediate));
    }

    #[test]
    fn same_commit_deletion_and_replacement_conflicts_are_rejected() {
        let mut model = AbstractModel::new(&sample_config(), None);
        assert!(model.apply(&EditOp::CreateGroup { path: "a".into() }));
        assert!(model.apply(&EditOp::CreateDataset {
            attrs: Vec::new(),
            layout: DatasetLayout::Contiguous,
            path: "a/d".into(),
            values: DatasetValues::I32(vec![1, 2]),
        }));
        assert!(model.apply(&EditOp::Commit));

        assert!(model.apply(&EditOp::Delete { path: "a/d".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a".into() }));
        assert!(model.apply(&EditOp::DiscardStaged));

        assert!(model.apply(&EditOp::SetAttrBatch {
            count: 2,
            target: AttrTarget::Path("a/d".into()),
        }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a/d".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a".into() }));
        assert!(model.apply(&EditOp::DiscardStaged));

        assert!(model.apply(&EditOp::Copy {
            dst: "b".into(),
            src: "a".into(),
        }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a/d".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "b".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "b/d".into() }));
        assert!(!model.can_apply(&EditOp::Overwrite {
            path: "a/d".into(),
            payload: OverwritePayload {
                compressible: false,
                seed: 1,
                string_len_class: 0,
            },
        }));
        assert!(model.apply(&EditOp::DiscardStaged));

        assert!(model.apply(&EditOp::CreateDataset {
            attrs: Vec::new(),
            layout: DatasetLayout::Contiguous,
            path: "a/c".into(),
            values: DatasetValues::I32(vec![0]),
        }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a/c".into() }));
        assert!(model.apply(&EditOp::DiscardStaged));

        assert!(model.apply(&EditOp::CreateGroup { path: "a/g".into() }));
        assert!(model.apply(&EditOp::CreateGroup {
            path: "a/g/sub".into(),
        }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a".into() }));
        assert!(!model.can_apply(&EditOp::Delete { path: "a/g".into() }));
        assert!(!model.can_apply(&EditOp::Delete {
            path: "a/g/sub".into(),
        }));
        assert!(model.apply(&EditOp::DiscardStaged));
    }
}

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::AppendBuilder;
use hdf5_pure_engine::DatasetBuilder;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FileAccessProperties;
use hdf5_pure_engine::RepackOptions;
use hdf5_pure_engine::ReusableSpaceStats;
use hdf5_pure_engine::SyncPolicy;

use crate::session;
use crate::session::EditFixture;

use super::config::InitialConfig;
use super::model::AbstractModel;
use super::op::AppendPayload;
use super::op::AttrTarget;
use super::op::DatasetLayout;
use super::op::DatasetValues;
use super::op::EditOp;
use super::oracle;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Checkpoint {
    CloseAndReopen,
    Repack,
}

#[derive(Debug)]
pub struct EditRunner {
    // Fields drop in declaration order, so the active session closes before the fixture file is
    // removed.
    session: Option<File>,
    fixture: EditFixture,
    model: AbstractModel,
    sync_policy: SyncPolicy,
    repack_counter: u32,
}

impl EditRunner {
    #[track_caller]
    pub fn new(name: &str, config: &InitialConfig) -> Self {
        Self::with_sync_policy(name, config, SyncPolicy::OnClose)
    }

    #[track_caller]
    pub fn with_sync_policy(name: &str, config: &InitialConfig, sync_policy: SyncPolicy) -> Self {
        let (fixture, userblock) = config.write_fixture(name);
        let model = AbstractModel::new(config, userblock);
        let session = open_session(fixture.path(), sync_policy);
        Self {
            session: Some(session),
            fixture,
            model,
            sync_policy,
            repack_counter: 0,
        }
    }

    #[track_caller]
    pub fn step(&mut self, op: &EditOp) -> bool {
        self.step_with_checkpoint(op, |_, _, _| {})
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test runner panics when an edit or oracle assertion fails"
    )]
    #[track_caller]
    pub fn step_with_checkpoint(
        &mut self,
        op: &EditOp,
        mut on_checkpoint: impl FnMut(Checkpoint, &Path, &AbstractModel),
    ) -> bool {
        if !self.model.can_apply(op) {
            return false;
        }
        match op {
            EditOp::CreateGroup { path } => {
                self.session().root().create_group(path).unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::CreateDataset {
                attrs,
                layout,
                path,
                values,
            } => {
                self.session()
                    .root()
                    .create_dataset(path, |builder| {
                        configure_dataset_values(builder, values);
                        configure_dataset_layout(builder, *layout);
                        for (name, value) in attrs {
                            builder.set_attr(name, value.clone());
                        }
                    })
                    .unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::Delete { path } => {
                self.session().root().delete(path).unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::Overwrite { path, payload } => {
                let next_values = self.model.staged().datasets[path]
                    .values
                    .synthesize_overwrite(*payload);
                let mut dataset = self.session().dataset(path).unwrap();
                dataset
                    .write_staged(|builder| {
                        configure_dataset_values(builder, &next_values);
                    })
                    .unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::AppendStaged { path, payload } => {
                let tail = self.model.staged().datasets[path]
                    .values
                    .synthesize_append(*payload)
                    .unwrap();
                let mut dataset = self.session().dataset(path).unwrap();
                dataset
                    .append_staged(|builder| {
                        configure_append_builder(builder, &tail);
                    })
                    .unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::AppendImmediate { path, payload } => {
                self.execute_append_immediate(path, *payload);
                assert!(self.model.apply(op));
            }
            EditOp::SetAttr {
                name,
                target,
                value,
            } => {
                set_attr_on_target(self.session(), &self.model, target, name, value.clone());
                assert!(self.model.apply(op));
            }
            EditOp::DeleteAttr { name, target } => {
                remove_attr_on_target(self.session(), &self.model, target, name);
                assert!(self.model.apply(op));
            }
            EditOp::SetAttrBatch { count, target } => {
                for (name, value) in AbstractModel::batch_attr_entries(*count) {
                    set_attr_on_target(self.session(), &self.model, target, name, value);
                }
                assert!(self.model.apply(op));
            }
            EditOp::DeleteAttrBatch { count, target } => {
                let names = self.model.batch_delete_attr_names(target, *count);
                for name in &names {
                    remove_attr_on_target(self.session(), &self.model, target, name);
                }
                assert!(self.model.apply(op));
            }
            EditOp::Copy { dst, src } => {
                self.session().copy(src, dst).unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::Commit => {
                self.session().commit().unwrap();
                assert!(self.model.apply(op));
                oracle::assert_tree_state(self.session(), self.model.committed());
                oracle::assert_active_session_storage(self.session());
            }
            EditOp::DiscardStaged => {
                self.session().discard_staged_edits().unwrap();
                assert!(self.model.apply(op));
            }
            EditOp::Sync => {
                self.session().sync().unwrap();
                assert!(self.model.apply(op));
                if !self.model.has_staged_edits() {
                    oracle::assert_tree_state(self.session(), self.model.committed());
                }
                oracle::assert_active_session_storage(self.session());
            }
            EditOp::CloseAndReopen => {
                self.close_and_reopen(&mut on_checkpoint);
            }
            EditOp::Repack => {
                self.repack_and_reopen(&mut on_checkpoint);
            }
        }
        true
    }

    #[track_caller]
    pub fn apply_all(&mut self, ops: &[EditOp]) -> usize {
        self.apply_all_with_checkpoint(ops, |_, _, _| {})
    }

    #[track_caller]
    pub fn apply_all_with_checkpoint(
        &mut self,
        ops: &[EditOp],
        mut on_checkpoint: impl FnMut(Checkpoint, &Path, &AbstractModel),
    ) -> usize {
        let mut applied = 0;
        for op in ops {
            if self.step_with_checkpoint(op, &mut on_checkpoint) {
                applied += 1;
            }
        }
        applied
    }

    #[track_caller]
    pub fn finish(self) {
        self.finish_with_checkpoint(|_, _, _| {});
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test runner panics when final close or verification fails"
    )]
    #[track_caller]
    pub fn finish_with_checkpoint(
        mut self,
        mut on_checkpoint: impl FnMut(Checkpoint, &Path, &AbstractModel),
    ) {
        if let Some(session) = self.session.take() {
            oracle::assert_active_session_storage(&session);
            session.close().unwrap();
        }
        assert!(self.model.apply(&EditOp::CloseAndReopen));
        oracle::assert_read_only_checkpoint(self.fixture.path(), &self.model);
        on_checkpoint(Checkpoint::CloseAndReopen, self.fixture.path(), &self.model);
    }

    pub const fn model(&self) -> &AbstractModel {
        &self.model
    }

    pub fn path(&self) -> &Path {
        self.fixture.path()
    }

    pub fn file_size(&self) -> u64 {
        self.session
            .as_ref()
            .map_or_else(|| self.fixture.file_size(), File::file_size)
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test runner panics when inspecting active session space fails"
    )]
    #[track_caller]
    pub fn reusable_space_stats(&self) -> ReusableSpaceStats {
        self.session().reusable_space_stats().unwrap()
    }

    pub const fn sync_policy(&self) -> SyncPolicy {
        self.sync_policy
    }

    fn close_and_reopen(
        &mut self,
        on_checkpoint: &mut impl FnMut(Checkpoint, &Path, &AbstractModel),
    ) {
        let session = self.session.take().unwrap();
        oracle::assert_active_session_storage(&session);
        session.close().unwrap();
        assert!(self.model.apply(&EditOp::CloseAndReopen));
        oracle::assert_read_only_checkpoint(self.fixture.path(), &self.model);
        on_checkpoint(Checkpoint::CloseAndReopen, self.fixture.path(), &self.model);
        self.session = Some(open_session(self.fixture.path(), self.sync_policy));
    }

    fn repack_and_reopen(
        &mut self,
        on_checkpoint: &mut impl FnMut(Checkpoint, &Path, &AbstractModel),
    ) {
        let session = self.session.take().unwrap();
        oracle::assert_active_session_storage(&session);
        session.close().unwrap();
        let repack_name = format!("repack_{}.h5", self.repack_counter);
        self.repack_counter += 1;
        let source = self.fixture.reopen();
        let repacked = EditFixture::write_with(&repack_name, |dst| {
            hdf5_pure_engine::repack_to_path(&source, dst, &RepackOptions::default()).unwrap();
        });
        source.close().unwrap();
        self.fixture = repacked;
        assert!(self.model.apply(&EditOp::Repack));
        oracle::assert_read_only_checkpoint(self.fixture.path(), &self.model);
        on_checkpoint(Checkpoint::Repack, self.fixture.path(), &self.model);
        self.session = Some(open_session(self.fixture.path(), self.sync_policy));
    }

    fn execute_append_immediate(&self, path: &str, payload: AppendPayload) {
        let tail = self.model.committed().datasets[path]
            .values
            .synthesize_append(payload)
            .unwrap();
        let mut dataset = self.session().dataset(path).unwrap();
        match &tail {
            DatasetValues::I32(values) => dataset.append(values).unwrap(),
            DatasetValues::F64(values) => dataset.append(values).unwrap(),
            DatasetValues::FixedAscii { width, values } => {
                let raw = DatasetValues::encode_fixed_ascii_raw(*width, values);
                dataset.append_raw(&raw).unwrap();
            }
            DatasetValues::VarLenStrings(_) => {
                panic!("variable-length strings are not fixed-size")
            }
        }
    }

    fn session(&self) -> &File {
        self.session.as_ref().unwrap()
    }
}

fn open_session(path: &Path, sync_policy: SyncPolicy) -> File {
    if sync_policy == SyncPolicy::OnClose {
        session::open_rw(path).unwrap()
    } else {
        File::open_rw_with_options(
            path,
            FileAccessProperties::new().with_sync_policy(sync_policy),
        )
        .unwrap()
    }
}

fn configure_dataset_values(builder: &mut DatasetBuilder, values: &DatasetValues) {
    match values {
        DatasetValues::I32(vals) => {
            builder.with_data(vals);
        }
        DatasetValues::F64(vals) => {
            builder.with_data(vals);
        }
        DatasetValues::FixedAscii { width, values } => {
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            builder
                .with_ascii_strings_sized(&refs, u32::try_from(width.get()).unwrap())
                .unwrap();
        }
        DatasetValues::VarLenStrings(values) => {
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            builder.with_vlen_strings(&refs);
        }
    }
}

fn configure_dataset_layout(builder: &mut DatasetBuilder, layout: DatasetLayout) {
    match layout {
        DatasetLayout::Contiguous => {}
        DatasetLayout::Chunked {
            chunk_len,
            deflate_level,
            shuffle,
            unlimited,
        } => {
            builder.with_chunks(&[chunk_len]);
            if unlimited {
                builder.with_maxshape(&[MaxExtent::unlimited()]);
            }
            if shuffle {
                builder.with_shuffle();
            }
            if let Some(level) = deflate_level {
                builder.with_deflate(DeflateLevel::try_from(level).unwrap());
            }
        }
    }
}

fn configure_append_builder(builder: &mut AppendBuilder, tail: &DatasetValues) {
    match tail {
        DatasetValues::I32(values) => {
            builder.append(values);
        }
        DatasetValues::F64(values) => {
            builder.append(values);
        }
        DatasetValues::FixedAscii { width, values } => {
            let raw = DatasetValues::encode_fixed_ascii_raw(*width, values);
            builder.append_raw(&raw);
        }
        DatasetValues::VarLenStrings(_) => {
            panic!("variable-length strings are not fixed-size")
        }
    }
}

fn set_attr_on_target(
    session: &File,
    model: &AbstractModel,
    target: &AttrTarget,
    name: &str,
    value: AttrValue,
) {
    match target {
        AttrTarget::Root => {
            session.root().set_attr(name, value).unwrap();
        }
        AttrTarget::Path(path) => {
            if model.committed().groups.contains_key(path) {
                session.group(path).unwrap().set_attr(name, value).unwrap();
            } else {
                session
                    .dataset(path)
                    .unwrap()
                    .set_attr(name, value)
                    .unwrap();
            }
        }
    }
}

fn remove_attr_on_target(session: &File, model: &AbstractModel, target: &AttrTarget, name: &str) {
    match target {
        AttrTarget::Root => {
            session.root().remove_attr(name).unwrap();
        }
        AttrTarget::Path(path) => {
            if model.committed().groups.contains_key(path) {
                session.group(path).unwrap().remove_attr(name).unwrap();
            } else {
                session.dataset(path).unwrap().remove_attr(name).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::num::NonZeroUsize;

    use hdf5_pure_core::AttrValue;
    use hdf5_pure_core::FileSpacePageSize;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::UserblockSize;
    use hdf5_pure_engine::LibVer;
    use hdf5_pure_engine::SyncPolicy;
    use proptest::prelude::Strategy as _;
    use proptest::test_runner::TestRunner;
    use rstest::rstest;

    use crate::edit_model::config::FileSpacePreset;
    use crate::edit_model::config::InitialConfig;
    use crate::edit_model::config::LOW_LINK_PHASE_CHANGE;
    use crate::edit_model::op::AppendPayload;
    use crate::edit_model::op::AttrTarget;
    use crate::edit_model::op::DatasetLayout;
    use crate::edit_model::op::DatasetValues;
    use crate::edit_model::op::EditOp;
    use crate::edit_model::op::OverwritePayload;

    use super::Checkpoint;
    use super::EditRunner;

    fn preset_config(file_space: FileSpacePreset) -> InitialConfig {
        let libver_low = if file_space == FileSpacePreset::Default {
            LibVer::V18
        } else {
            LibVer::V110
        };
        InitialConfig {
            file_space,
            libver_low,
            offset_width: OffsetWidth::Eight,
            length_width: LengthWidth::Eight,
            userblock_size: None,
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        }
    }

    #[rstest]
    #[case::default_v18(FileSpacePreset::Default)]
    #[case::fsm_aggr_persistent(FileSpacePreset::FsmAggrPersistent)]
    #[case::page_non_persistent(FileSpacePreset::PageNonPersistent)]
    #[case::page_persistent(FileSpacePreset::PagePersistent)]
    fn runner_verifies_presets_across_commit_sync_copy_delete_and_reopen(
        #[case] file_space: FileSpacePreset,
    ) {
        let config = preset_config(file_space);
        let mut runner = EditRunner::new("runner_preset.h5", &config);
        let ops = vec![
            EditOp::CreateGroup { path: "a".into() },
            EditOp::CreateDataset {
                attrs: vec![("a0".into(), AttrValue::I32(7))],
                layout: DatasetLayout::Contiguous,
                path: "a/nums".into(),
                values: DatasetValues::I32(vec![1, 2, 3, 4]),
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Chunked {
                    chunk_len: 2,
                    deflate_level: Some(1),
                    shuffle: true,
                    unlimited: false,
                },
                path: "floats".into(),
                values: DatasetValues::F64(vec![1.5, 2.5, 3.5]),
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "vl".into(),
                values: DatasetValues::VarLenStrings(vec!["alpha".into(), String::new()]),
            },
            EditOp::Commit,
            EditOp::Copy {
                dst: "b".into(),
                src: "a".into(),
            },
            EditOp::Sync,
            EditOp::Commit,
            EditOp::Delete { path: "a".into() },
            EditOp::CloseAndReopen,
        ];
        assert_eq!(runner.sync_policy(), SyncPolicy::OnClose);
        assert_eq!(runner.apply_all(&ops), ops.len());
        assert!(!runner.model().committed().contains_path("a"));
        assert!(runner.model().committed().contains_path("b/nums"));
        runner.finish();
    }

    #[rstest]
    #[case::classic_narrow_userblock(
        FileSpacePreset::FsmAggrPersistent,
        OffsetWidth::Four,
        LengthWidth::Four,
        UserblockSize::MIN
    )]
    #[case::paged_aligned_userblock(
        FileSpacePreset::PagePersistent,
        OffsetWidth::Eight,
        LengthWidth::Eight,
        UserblockSize::try_from(FileSpacePageSize::DEFAULT.get()).unwrap()
    )]
    fn runner_preserves_userblock_until_repack_and_invokes_checkpoint_hook(
        #[case] file_space: FileSpacePreset,
        #[case] offset_width: OffsetWidth,
        #[case] length_width: LengthWidth,
        #[case] userblock_size: UserblockSize,
    ) {
        let config = InitialConfig {
            file_space,
            libver_low: LibVer::V110,
            offset_width,
            length_width,
            userblock_size: Some(userblock_size),
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        };
        let mut runner = EditRunner::new("runner_userblock_repack.h5", &config);
        let mut checkpoints = Vec::new();
        let ops = vec![
            EditOp::CreateDataset {
                attrs: vec![("a1".into(), AttrValue::VarLenString("note".into()))],
                layout: DatasetLayout::Contiguous,
                path: "vl".into(),
                values: DatasetValues::VarLenStrings(vec!["one".into(), "two".into()]),
            },
            EditOp::CloseAndReopen,
            EditOp::Repack,
        ];
        let applied = runner.apply_all_with_checkpoint(&ops, |checkpoint, path, model| {
            assert!(path.is_file());
            checkpoints.push((checkpoint, model.userblock().is_some(), model.widths()));
        });
        assert_eq!(applied, ops.len());
        assert_eq!(
            checkpoints,
            vec![
                (
                    Checkpoint::CloseAndReopen,
                    true,
                    (offset_width, length_width)
                ),
                (
                    Checkpoint::Repack,
                    false,
                    (OffsetWidth::Eight, LengthWidth::Eight),
                ),
            ]
        );
        runner.finish();
    }

    #[test]
    fn runner_exercises_compact_and_dense_attribute_and_link_transitions() {
        let config = preset_config(FileSpacePreset::FsmAggrPersistent);
        let mut runner = EditRunner::new("runner_phase_change.h5", &config);
        let ops = vec![
            EditOp::CreateGroup { path: "a".into() },
            EditOp::CreateGroup { path: "b".into() },
            EditOp::CreateGroup { path: "c".into() },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "d".into(),
                values: DatasetValues::I32(vec![10, 20]),
            },
            EditOp::Commit,
            EditOp::SetAttrBatch {
                count: 11,
                target: AttrTarget::Root,
            },
            EditOp::SetAttrBatch {
                count: 10,
                target: AttrTarget::Path("a".into()),
            },
            EditOp::SetAttrBatch {
                count: 10,
                target: AttrTarget::Path("d".into()),
            },
            EditOp::Commit,
            EditOp::DeleteAttrBatch {
                count: 7,
                target: AttrTarget::Root,
            },
            EditOp::DeleteAttrBatch {
                count: 6,
                target: AttrTarget::Path("a".into()),
            },
            EditOp::DeleteAttrBatch {
                count: 6,
                target: AttrTarget::Path("d".into()),
            },
            EditOp::Delete { path: "b".into() },
            EditOp::Delete { path: "c".into() },
            EditOp::CloseAndReopen,
        ];
        assert_eq!(runner.apply_all(&ops), ops.len());
        assert_eq!(runner.model().committed().groups[""].attrs.len(), 4);
        assert_eq!(runner.model().committed().groups["a"].attrs.len(), 4);
        assert_eq!(runner.model().committed().datasets["d"].attrs.len(), 4);
        runner.finish();
    }

    #[test]
    fn runner_discard_staged_reverts_uncommitted_edits_and_skips_invalid_ops() {
        let config = preset_config(FileSpacePreset::FsmAggrNonPersistent);
        let mut runner = EditRunner::new("runner_discard.h5", &config);
        assert!(runner.step(&EditOp::CreateDataset {
            attrs: Vec::new(),
            layout: DatasetLayout::Contiguous,
            path: "a".into(),
            values: DatasetValues::I32(vec![1, 2, 3]),
        }));
        assert!(!runner.step(&EditOp::Overwrite {
            path: "a".into(),
            payload: OverwritePayload {
                compressible: false,
                seed: 5,
                string_len_class: 1,
            },
        }));
        assert!(runner.step(&EditOp::Commit));

        assert!(runner.step(&EditOp::CreateGroup { path: "b".into() }));
        assert!(runner.step(&EditOp::SetAttr {
            name: "a0".into(),
            target: AttrTarget::Path("a".into()),
            value: AttrValue::String("temp".into()),
        }));
        assert!(runner.step(&EditOp::Overwrite {
            path: "a".into(),
            payload: OverwritePayload {
                compressible: true,
                seed: 9,
                string_len_class: 1,
            },
        }));
        assert!(runner.step(&EditOp::DiscardStaged));
        assert!(runner.step(&EditOp::Commit));
        assert!(!runner.model().committed().contains_path("b"));
        assert!(runner.model().committed().datasets["a"].attrs.is_empty());
        assert_eq!(
            runner.model().committed().datasets["a"].values,
            DatasetValues::I32(vec![1, 2, 3])
        );
        runner.finish();
    }

    #[test]
    fn runner_exercises_append_staged_append_immediate_and_same_shape_overwrite() {
        let config = preset_config(FileSpacePreset::FsmAggrPersistent);
        let mut runner =
            EditRunner::with_sync_policy("runner_append_overwrite.h5", &config, SyncPolicy::Always);
        let width = NonZeroUsize::new(8).unwrap();
        let ops = vec![
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Chunked {
                    chunk_len: 2,
                    deflate_level: Some(1),
                    shuffle: true,
                    unlimited: true,
                },
                path: "nums".into(),
                values: DatasetValues::I32(vec![1, 2, 3]),
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Chunked {
                    chunk_len: 2,
                    deflate_level: None,
                    shuffle: false,
                    unlimited: true,
                },
                path: "ascii".into(),
                values: DatasetValues::FixedAscii {
                    width,
                    values: vec!["a1".into(), "b2".into()],
                },
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "vl".into(),
                values: DatasetValues::VarLenStrings(vec!["short".into(), "x".into()]),
            },
            EditOp::Commit,
            EditOp::AppendImmediate {
                path: "nums".into(),
                payload: AppendPayload {
                    compressible: true,
                    count: 3,
                    seed: 10,
                },
            },
            EditOp::AppendImmediate {
                path: "ascii".into(),
                payload: AppendPayload {
                    compressible: false,
                    count: 2,
                    seed: 20,
                },
            },
            EditOp::Sync,
            EditOp::AppendStaged {
                path: "nums".into(),
                payload: AppendPayload {
                    compressible: false,
                    count: 2,
                    seed: 30,
                },
            },
            EditOp::Overwrite {
                path: "vl".into(),
                payload: OverwritePayload {
                    compressible: false,
                    seed: 40,
                    string_len_class: 3,
                },
            },
            EditOp::Commit,
            EditOp::Overwrite {
                path: "nums".into(),
                payload: OverwritePayload {
                    compressible: true,
                    seed: 50,
                    string_len_class: 0,
                },
            },
            EditOp::Overwrite {
                path: "ascii".into(),
                payload: OverwritePayload {
                    compressible: false,
                    seed: 60,
                    string_len_class: 2,
                },
            },
            EditOp::CloseAndReopen,
        ];
        assert_eq!(runner.sync_policy(), SyncPolicy::Always);
        assert_eq!(runner.reusable_space_stats().reusable_free_bytes(), 0);
        assert_eq!(runner.apply_all(&ops), ops.len());
        assert_eq!(runner.model().committed().datasets["nums"].values.len(), 8);
        assert_eq!(runner.model().committed().datasets["ascii"].values.len(), 4);
        assert_eq!(runner.model().committed().datasets["vl"].values.len(), 2);
        assert!(runner.file_size() > 0);
        runner.finish();
    }

    #[test]
    fn runner_handles_generated_configs_and_operation_sequences() {
        let mut proptest_runner = TestRunner::deterministic();
        let config_strategy = crate::edit_model::config::initial_config_strategy();
        let ops_strategy = crate::edit_model::op::edit_sequence_strategy(true, 16..=16);
        for index in 0..16 {
            let config = config_strategy
                .new_tree(&mut proptest_runner)
                .unwrap()
                .current();
            let ops = ops_strategy
                .new_tree(&mut proptest_runner)
                .unwrap()
                .current();
            let mut runner = EditRunner::new(&format!("generated_{index}.h5"), &config);
            runner.apply_all(&ops);
            runner.finish();
        }
    }

    #[test]
    fn runner_skips_parent_delete_overlapping_same_commit_child_dataset_creation() {
        let config = InitialConfig {
            file_space: FileSpacePreset::Aggr,
            libver_low: LibVer::V110,
            offset_width: OffsetWidth::Four,
            length_width: LengthWidth::Four,
            userblock_size: None,
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        };
        let mut runner = EditRunner::new("runner_delete_overlaps_staged_child.h5", &config);
        let ops = vec![
            EditOp::CreateGroup { path: "f".into() },
            EditOp::Commit,
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "f/a".into(),
                values: DatasetValues::I32(vec![0]),
            },
            EditOp::Delete { path: "f".into() },
        ];
        assert_eq!(runner.apply_all(&ops), 3);
        assert!(runner.model().staged().contains_path("f/a"));
        runner.finish();
    }
}

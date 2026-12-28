use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure::LengthWidth;
use hdf5_pure::LibVer;
use hdf5_pure::LinkPhaseChange;
use hdf5_pure::OffsetWidth;
use hdf5_pure::SyncPolicy;
use proptest::bool as prop_bool;
use proptest::prelude::BoxedStrategy;
use proptest::prelude::Just;
use proptest::prelude::ProptestConfig;
use proptest::prelude::Strategy as _;
use proptest::prop_assert;
use proptest::prop_oneof;
use proptest::proptest;
use proptest::sample;
use proptest::test_runner::FileFailurePersistence;
use rstest::rstest;
use test_util_hdf5::edit_model;
use test_util_hdf5::edit_model::AppendPayload;
use test_util_hdf5::edit_model::Checkpoint;
use test_util_hdf5::edit_model::DatasetLayout;
use test_util_hdf5::edit_model::DatasetValues;
use test_util_hdf5::edit_model::EditOp;
use test_util_hdf5::edit_model::EditRunner;
use test_util_hdf5::edit_model::FileSpacePreset;
use test_util_hdf5::edit_model::InitialConfig;

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 20,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/edit_state_machine.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn edit_sequences_preserve_model_and_storage_invariants(
        config in edit_model::initial_config_strategy(),
        ops in edit_model::edit_sequence_strategy(cfg!(feature = "deflate"), 1..=20),
    ) {
        let mut runner = EditRunner::new("state_machine.h5", &config);
        runner.apply_all(&ops);
        runner.finish();
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 16,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/edit_state_machine.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn edit_sequences_match_across_sync_policies(
        config in edit_model::initial_config_strategy(),
        ops in edit_model::edit_sequence_strategy(cfg!(feature = "deflate"), 1..=20),
    ) {
        let mut pair = DualPolicyRun::new("state_machine_parity", &config);
        for op in &ops {
            pair.step(op);
        }
        pair.finish();
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 16,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/edit_state_machine.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn delete_recreate_churn_keeps_file_size_bounded(
        config in reclaiming_config_strategy(),
        layout in churn_layout_strategy(cfg!(feature = "deflate")),
        barrier_mode in churn_barrier_strategy(),
    ) {
        let mut pair = DualPolicyRun::new("state_machine_churn", &config);
        let barrier = barrier_mode.to_edit_op(config.file_space);

        let initial_create = EditOp::CreateDataset {
            attrs: Vec::new(),
            layout,
            path: CHURN_DATASET_PATH.into(),
            values: churn_payload(0),
        };
        prop_assert!(pair.step(&initial_create));
        prop_assert!(pair.step(&EditOp::Commit));
        if let Some(op) = &barrier {
            prop_assert!(pair.step(op));
        }

        for round in 1..=CHURN_WARMUP_ROUNDS {
            prop_assert!(replace_churn_dataset(&mut pair, layout, round, barrier.as_ref()));
        }
        let warmup_size = pair.file_size();

        for round in (CHURN_WARMUP_ROUNDS + 1)..=(CHURN_WARMUP_ROUNDS + CHURN_MEASURED_ROUNDS) {
            prop_assert!(replace_churn_dataset(&mut pair, layout, round, barrier.as_ref()));
        }
        let final_size = pair.file_size();
        pair.finish();

        prop_assert!(
            final_size <= warmup_size + CHURN_MAX_GROWTH_BYTES,
            "file size grew from {warmup_size} to {final_size} bytes across {CHURN_MEASURED_ROUNDS} churn rounds (config={config:?}, layout={layout:?}, barrier_mode={barrier_mode:?})"
        );
    }
}

#[rstest]
#[case::fsm_aggr_non_persistent_without_sync(
    FileSpacePreset::FsmAggrNonPersistent,
    ChurnBarrier::None
)]
#[case::fsm_aggr_non_persistent_with_sync(
    FileSpacePreset::FsmAggrNonPersistent,
    ChurnBarrier::Sync
)]
#[case::fsm_aggr_persistent_without_sync(FileSpacePreset::FsmAggrPersistent, ChurnBarrier::None)]
#[case::fsm_aggr_persistent_with_sync(FileSpacePreset::FsmAggrPersistent, ChurnBarrier::Sync)]
#[case::fsm_aggr_persistent_with_reopen(
    FileSpacePreset::FsmAggrPersistent,
    ChurnBarrier::CloseAndReopen
)]
#[case::page_persistent_without_sync(FileSpacePreset::PagePersistent, ChurnBarrier::None)]
#[case::page_persistent_with_sync(FileSpacePreset::PagePersistent, ChurnBarrier::Sync)]
#[case::page_persistent_with_reopen(FileSpacePreset::PagePersistent, ChurnBarrier::CloseAndReopen)]
fn append_immediate_churn_reclaims_space_and_matches_sync_policies(
    #[case] file_space: FileSpacePreset,
    #[case] barrier_mode: ChurnBarrier,
) {
    let config = InitialConfig {
        file_space,
        libver_low: LibVer::V110,
        offset_width: OffsetWidth::Eight,
        length_width: LengthWidth::Eight,
        userblock_size: None,
        root_link_phase_change: LinkPhaseChange::builder()
            .max_compact::<2>()
            .min_dense::<1>()
            .build(),
    };
    let barrier = barrier_mode.to_edit_op(file_space);
    let mut pair = DualPolicyRun::new("state_machine_append_churn", &config);

    let create_stream = EditOp::CreateDataset {
        attrs: Vec::new(),
        layout: DatasetLayout::Chunked {
            chunk_len: APPEND_CHURN_CHUNK_LEN,
            deflate_level: None,
            shuffle: false,
            unlimited: true,
        },
        path: APPEND_STREAM_PATH.into(),
        values: DatasetValues::I32(vec![0; APPEND_INITIAL_LEN]),
    };
    assert!(pair.step(&create_stream));
    assert!(pair.step(&EditOp::Commit));

    for round in 1..=CHURN_WARMUP_ROUNDS {
        assert!(run_append_churn_round(&mut pair, round, barrier.as_ref()));
    }
    let warmup_size = pair.file_size();

    for round in (CHURN_WARMUP_ROUNDS + 1)..=(CHURN_WARMUP_ROUNDS + CHURN_MEASURED_ROUNDS) {
        assert!(run_append_churn_round(&mut pair, round, barrier.as_ref()));
    }
    let final_size = pair.file_size();
    pair.finish();

    assert!(
        final_size <= warmup_size + CHURN_MAX_GROWTH_BYTES,
        "file size grew from {warmup_size} to {final_size} bytes across {CHURN_MEASURED_ROUNDS} append-immediate churn rounds (file_space={file_space:?}, barrier_mode={barrier_mode:?})"
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 128,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/edit_state_machine.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn extended_edit_sequences_preserve_model_and_storage_invariants(
        config in edit_model::initial_config_strategy(),
        ops in edit_model::edit_sequence_strategy(cfg!(feature = "deflate"), 1..=40),
    ) {
        let mut runner = EditRunner::new("extended_state_machine.h5", &config);
        runner.apply_all(&ops);
        runner.finish();
    }
}

#[derive(Clone, Copy, Debug)]
enum ChurnBarrier {
    CloseAndReopen,
    None,
    Sync,
}

impl ChurnBarrier {
    const fn to_edit_op(self, file_space: FileSpacePreset) -> Option<EditOp> {
        match self {
            Self::CloseAndReopen if file_space.is_persistent() => Some(EditOp::CloseAndReopen),
            Self::CloseAndReopen | Self::None => None,
            Self::Sync => Some(EditOp::Sync),
        }
    }
}

struct DualPolicyRun {
    always: EditRunner,
    always_checkpoints: Vec<(Checkpoint, Vec<u8>)>,
    on_close: EditRunner,
    on_close_checkpoints: Vec<(Checkpoint, Vec<u8>)>,
}

impl DualPolicyRun {
    #[track_caller]
    fn new(fixture_prefix: &str, config: &InitialConfig) -> Self {
        Self {
            always: EditRunner::with_sync_policy(
                &format!("{fixture_prefix}_always.h5"),
                config,
                SyncPolicy::Always,
            ),
            always_checkpoints: Vec::new(),
            on_close: EditRunner::with_sync_policy(
                &format!("{fixture_prefix}_on_close.h5"),
                config,
                SyncPolicy::OnClose,
            ),
            on_close_checkpoints: Vec::new(),
        }
    }

    #[track_caller]
    fn step(&mut self, op: &EditOp) -> bool {
        let always_checkpoints = &mut self.always_checkpoints;
        let always_applied = self.always.step_with_checkpoint(op, |checkpoint, path, _| {
            always_checkpoints.push((checkpoint, std::fs::read(path).unwrap()));
        });
        let on_close_checkpoints = &mut self.on_close_checkpoints;
        let on_close_applied = self
            .on_close
            .step_with_checkpoint(op, |checkpoint, path, _| {
                on_close_checkpoints.push((checkpoint, std::fs::read(path).unwrap()));
            });
        assert_eq!(
            always_applied, on_close_applied,
            "sync policy application disagreed on {op:?}"
        );
        if always_applied {
            assert_eq!(
                self.always.file_size(),
                self.on_close.file_size(),
                "file size diverged between SyncPolicy::Always and SyncPolicy::OnClose after {op:?}"
            );
            assert_eq!(
                self.always.reusable_space_stats(),
                self.on_close.reusable_space_stats(),
                "reusable_space_stats diverged between SyncPolicy::Always and SyncPolicy::OnClose after {op:?}"
            );
        }
        always_applied
    }

    #[track_caller]
    fn file_size(&self) -> u64 {
        let always_size = self.always.file_size();
        assert_eq!(always_size, self.on_close.file_size());
        always_size
    }

    #[track_caller]
    fn finish(self) {
        let Self {
            always,
            always_checkpoints,
            on_close,
            on_close_checkpoints,
        } = self;
        let mut always_final = Vec::new();
        always.finish_with_checkpoint(|_, path, _| {
            always_final = std::fs::read(path).unwrap();
        });
        let mut on_close_final = Vec::new();
        on_close.finish_with_checkpoint(|_, path, _| {
            on_close_final = std::fs::read(path).unwrap();
        });
        assert_eq!(
            always_checkpoints, on_close_checkpoints,
            "checkpoint bytes diverged between SyncPolicy::Always and SyncPolicy::OnClose"
        );
        assert_eq!(
            always_final.len(),
            on_close_final.len(),
            "final file length diverged between SyncPolicy::Always and SyncPolicy::OnClose"
        );
        assert_eq!(
            always_final, on_close_final,
            "final file bytes diverged between SyncPolicy::Always and SyncPolicy::OnClose"
        );
    }
}

fn replace_churn_dataset(
    pair: &mut DualPolicyRun,
    layout: DatasetLayout,
    round: u32,
    barrier: Option<&EditOp>,
) -> bool {
    let delete = EditOp::Delete {
        path: CHURN_DATASET_PATH.into(),
    };
    let recreate = EditOp::CreateDataset {
        attrs: Vec::new(),
        layout,
        path: CHURN_DATASET_PATH.into(),
        values: churn_payload(round),
    };
    if !pair.step(&delete) || !pair.step(&recreate) || !pair.step(&EditOp::Commit) {
        return false;
    }
    barrier.is_none_or(|op| pair.step(op))
}

fn run_append_churn_round(pair: &mut DualPolicyRun, round: u32, barrier: Option<&EditOp>) -> bool {
    let create_scratch = EditOp::CreateDataset {
        attrs: Vec::new(),
        layout: DatasetLayout::Contiguous,
        path: CHURN_DATASET_PATH.into(),
        values: churn_payload(round),
    };
    let append_before_delete = EditOp::AppendImmediate {
        path: APPEND_STREAM_PATH.into(),
        payload: AppendPayload {
            compressible: false,
            count: APPEND_STEP_LEN,
            seed: round.wrapping_mul(17),
        },
    };
    let delete_scratch = EditOp::Delete {
        path: CHURN_DATASET_PATH.into(),
    };
    let append_after_delete = EditOp::AppendImmediate {
        path: APPEND_STREAM_PATH.into(),
        payload: AppendPayload {
            compressible: false,
            count: APPEND_STEP_LEN,
            seed: round.wrapping_mul(31).wrapping_add(1),
        },
    };
    if !pair.step(&create_scratch)
        || !pair.step(&EditOp::Commit)
        || !pair.step(&append_before_delete)
        || !pair.step(&delete_scratch)
        || !pair.step(&EditOp::Commit)
    {
        return false;
    }
    if let Some(op) = barrier
        && !pair.step(op)
    {
        return false;
    }
    pair.step(&append_after_delete)
}

fn reclaiming_config_strategy() -> BoxedStrategy<InitialConfig> {
    edit_model::initial_config_strategy()
        .prop_filter("reclaiming file-space strategy", |config| {
            matches!(
                config.file_space,
                FileSpacePreset::FsmAggrNonPersistent
                    | FileSpacePreset::FsmAggrPersistent
                    | FileSpacePreset::PagePersistent
            )
        })
        .boxed()
}

fn churn_barrier_strategy() -> BoxedStrategy<ChurnBarrier> {
    sample::select(vec![
        ChurnBarrier::None,
        ChurnBarrier::Sync,
        ChurnBarrier::CloseAndReopen,
    ])
    .boxed()
}

fn churn_layout_strategy(allow_deflate: bool) -> BoxedStrategy<DatasetLayout> {
    let deflate = if allow_deflate {
        sample::select(vec![None, Some(1)])
    } else {
        sample::select(vec![None])
    };
    prop_oneof![
        1 => Just(DatasetLayout::Contiguous),
        1 => (prop_bool::ANY, deflate).prop_map(|(shuffle, deflate_level)| {
            DatasetLayout::Chunked {
                chunk_len: CHURN_CHUNK_LEN,
                deflate_level,
                shuffle,
                unlimited: false,
            }
        }),
    ]
    .boxed()
}

fn churn_payload(round: u32) -> DatasetValues {
    let values = (0..CHURN_ELEMENT_COUNT)
        .map(|index| {
            let mixed = index
                .wrapping_mul(2_654_435_761)
                .wrapping_add(round.wrapping_mul(1_013_904_223));
            (mixed ^ (mixed >> 13)).cast_signed()
        })
        .collect();
    DatasetValues::I32(values)
}

const CHURN_DATASET_PATH: &str = "churn";
const APPEND_STREAM_PATH: &str = "stream";
const CHURN_ELEMENT_COUNT: u32 = 1_024;
const CHURN_CHUNK_LEN: u64 = 256;
const APPEND_CHURN_CHUNK_LEN: u64 = 16;
const APPEND_INITIAL_LEN: usize = 8;
const APPEND_STEP_LEN: u8 = 6;
const CHURN_WARMUP_ROUNDS: u32 = 2;
const CHURN_MEASURED_ROUNDS: u32 = 10;
const CHURN_MAX_GROWTH_BYTES: u64 = 8_192;

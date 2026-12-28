use alloc::vec::Vec;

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
use test_util_hdf5::edit_model;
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
        cases: 12,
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
        sync_always in prop_bool::ANY,
        reopen_between_rounds in prop_bool::ANY,
    ) {
        let sync_policy = if sync_always {
            SyncPolicy::Always
        } else {
            SyncPolicy::OnClose
        };
        let mut runner = EditRunner::with_sync_policy("state_machine_churn.h5", &config, sync_policy);
        let barrier = if reopen_between_rounds && config.file_space.is_persistent() {
            Some(EditOp::CloseAndReopen)
        } else if sync_always {
            None
        } else {
            Some(EditOp::Sync)
        };

        let initial_create = EditOp::CreateDataset {
            attrs: Vec::new(),
            layout,
            path: CHURN_DATASET_PATH.into(),
            values: churn_payload(0),
        };
        prop_assert!(runner.step(&initial_create));
        prop_assert!(runner.step(&EditOp::Commit));
        if let Some(op) = &barrier {
            prop_assert!(runner.step(op));
        }

        for round in 1..=CHURN_WARMUP_ROUNDS {
            prop_assert!(replace_churn_dataset(&mut runner, layout, round, barrier.as_ref()));
        }
        let warmup_size = runner.file_size();

        for round in (CHURN_WARMUP_ROUNDS + 1)..=(CHURN_WARMUP_ROUNDS + CHURN_MEASURED_ROUNDS) {
            prop_assert!(replace_churn_dataset(&mut runner, layout, round, barrier.as_ref()));
        }
        let final_size = runner.file_size();
        runner.finish();

        prop_assert!(
            final_size <= warmup_size + CHURN_MAX_GROWTH_BYTES,
            "file size grew from {warmup_size} to {final_size} bytes across {CHURN_MEASURED_ROUNDS} churn rounds (config={config:?}, layout={layout:?}, sync_always={sync_always}, reopen={reopen_between_rounds})"
        );
    }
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

fn replace_churn_dataset(
    runner: &mut EditRunner,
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
    if !runner.step(&delete) || !runner.step(&recreate) || !runner.step(&EditOp::Commit) {
        return false;
    }
    barrier.is_none_or(|op| runner.step(op))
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
const CHURN_ELEMENT_COUNT: u32 = 1_024;
const CHURN_CHUNK_LEN: u64 = 256;
const CHURN_WARMUP_ROUNDS: u32 = 2;
const CHURN_MEASURED_ROUNDS: u32 = 10;
const CHURN_MAX_GROWTH_BYTES: u64 = 8_192;

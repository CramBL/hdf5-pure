#![cfg(feature = "__libhdf5-1.10")]

use proptest::prelude::ProptestConfig;
use proptest::proptest;
use proptest::test_runner::FileFailurePersistence;
use test_util_hdf5::edit_model;
use test_util_hdf5::edit_model::EditRunner;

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
    fn edit_sequences_agree_with_libhdf5_at_checkpoints(
        config in edit_model::initial_config_strategy(),
        ops in edit_model::edit_sequence_strategy(true, 1..=16),
    ) {
        let mut runner = EditRunner::new("native_state_machine.h5", &config);
        runner.apply_all_with_checkpoint(&ops, |_, path, model| {
            edit_model::assert_native_checkpoint(path, model);
        });
        runner.finish_with_checkpoint(|_, path, model| {
            edit_model::assert_native_checkpoint(path, model);
        });
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proptest-regressions/edit_state_machine.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn extended_edit_sequences_agree_with_libhdf5_at_checkpoints(
        config in edit_model::initial_config_strategy(),
        ops in edit_model::edit_sequence_strategy(true, 1..=32),
    ) {
        let mut runner = EditRunner::new("extended_native_state_machine.h5", &config);
        runner.apply_all_with_checkpoint(&ops, |_, path, model| {
            edit_model::assert_native_checkpoint(path, model);
        });
        runner.finish_with_checkpoint(|_, path, model| {
            edit_model::assert_native_checkpoint(path, model);
        });
    }
}

#![cfg(test)]

extern crate alloc;

use alloc::collections::BTreeMap;
use core::hint;
use std::fs;
use std::path::Path;

use benchmark_util::{ObjectScale, WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{AttrValue, File, FileBuilder};
use test_util::temp;
use test_util::values;
use test_util_hdf5::assertion;
use test_util_hdf5::file_builder::MultiObjectTree;
use test_util_hdf5::file_space::FileSpaceConfiguration;
use test_util_hdf5::session;

fn session_lifecycle(criterion: &mut Criterion) {
    let path = temp::temp_path("session_lifecycle.h5");
    let dataset_values = values::noisy_sine_f64(DATASET_ELEMENTS);

    let mut group = criterion.benchmark_group("session_lifecycle");
    group.throughput(Throughput::Elements(1));
    for &file_space in FileSpaceConfiguration::VARIANTS {
        let template = ObjectScale::Objects64
            .multi_object_tree(&dataset_values)
            .with_file_space_settings(file_space.settings())
            .build()
            .finish()
            .unwrap();

        for &session_activity in SessionActivity::VARIANTS {
            let case_name = benchmark_case_name!("open_close", session_activity, file_space);
            fs::write(&path, &template).unwrap();
            run_session_lifecycle(&path, session_activity);
            assert_session_lifecycle(
                &path,
                file_space,
                session_activity,
                &dataset_values,
                &case_name,
            );

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || fs::write(&path, &template).unwrap(),
                    |()| run_session_lifecycle(hint::black_box(&path), session_activity),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

fn small_file_batch_commit(criterion: &mut Criterion) {
    let path = temp::temp_path("small_file_batch_commit.h5");
    let initial_overwrite = values::noisy_sine_f64(BATCH_OVERWRITE_ELEMENTS);
    let replacement = values::uniform_random_f64(BATCH_OVERWRITE_ELEMENTS);
    let created_payload = values::noisy_sine_f64(BATCH_CREATED_ELEMENTS);
    let removable_payload = values::uniform_random_f64(BATCH_REMOVABLE_ELEMENTS);
    let sibling_values = values::noisy_sine_f64(DATASET_ELEMENTS);

    let mut group = criterion.benchmark_group("small_file_batch_commit");
    group.throughput(Throughput::Elements(1));
    for &file_space in FileSpaceConfiguration::VARIANTS {
        let case_name = benchmark_case_name!("commit_batch", file_space);
        let template = build_small_batch_template(
            file_space,
            &initial_overwrite,
            &removable_payload,
            &sibling_values,
        );
        let editable = session::open_rw_copy(&path, &template).unwrap();
        commit_mixed_batch(editable, &replacement, &created_payload)
            .close()
            .unwrap();
        assert_mixed_batch(
            &path,
            file_space,
            &replacement,
            &created_payload,
            &sibling_values,
            &case_name,
        );

        group.bench_function(&case_name, |bencher| {
            bencher.iter_batched(
                || session::open_rw_copy(&path, &template).unwrap(),
                |editable| {
                    commit_mixed_batch(
                        editable,
                        hint::black_box(&replacement),
                        hint::black_box(&created_payload),
                    )
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

fn run_session_lifecycle(path: &Path, session_activity: SessionActivity) {
    let editable = session::open_rw(path).unwrap();
    match session_activity {
        SessionActivity::Unmodified => {}
        SessionActivity::CompactEdit => {
            let mut dataset = editable.dataset(SESSION_TARGET_DATASET_PATH).unwrap();
            dataset
                .set_attr(
                    MultiObjectTree::COUNTER_ATTRIBUTE,
                    AttrValue::I64(UPDATED_COUNTER),
                )
                .unwrap();
            drop(dataset);
            editable.commit().unwrap();
        }
    }
    editable.close().unwrap();
}

fn assert_session_lifecycle(
    path: &Path,
    file_space: FileSpaceConfiguration,
    session_activity: SessionActivity,
    dataset_values: &[f64],
    case_name: &str,
) {
    let file = File::open(path).unwrap();
    assert_eq!(
        file.file_space_settings().unwrap(),
        Some(file_space.settings()),
        "{case_name} file space settings",
    );
    let expected_counter = match session_activity {
        SessionActivity::Unmodified => MultiObjectTree::INITIAL_COUNTER,
        SessionActivity::CompactEdit => UPDATED_COUNTER,
    };
    let target = file.dataset(SESSION_TARGET_DATASET_PATH).unwrap();
    assert_eq!(
        target.attrs().unwrap(),
        BTreeMap::from([
            (
                String::from(MultiObjectTree::COUNTER_ATTRIBUTE),
                AttrValue::I64(expected_counter),
            ),
            (
                String::from(MultiObjectTree::DATASET_INDEX_ATTRIBUTE),
                AttrValue::I64(0),
            ),
        ]),
        "{case_name} target attributes",
    );
    assert_eq!(
        target.read::<f64>().unwrap(),
        dataset_values,
        "{case_name} target values",
    );
    drop(target);
    assert_eq!(
        file.root().groups().unwrap().len(),
        ObjectScale::Objects64.group_count(),
        "{case_name} group count",
    );
    file.close().unwrap();
}

fn build_small_batch_template(
    file_space: FileSpaceConfiguration,
    initial_overwrite: &[f64],
    removable_payload: &[f64],
    sibling_values: &[f64],
) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space.settings());
    builder
        .create_group_with(BATCH_GROUP_NAME, |batch| {
            batch
                .create_dataset(BATCH_ATTRIBUTE_DATASET_NAME)
                .with_data(&[1_i64, 2, 3, 4])
                .set_attr(
                    MultiObjectTree::COUNTER_ATTRIBUTE,
                    AttrValue::I64(MultiObjectTree::INITIAL_COUNTER),
                );
            batch
                .create_dataset(BATCH_OVERWRITE_DATASET_NAME)
                .with_data(initial_overwrite);
            batch
                .create_dataset(BATCH_REMOVABLE_DATASET_NAME)
                .with_data(removable_payload);
            for sibling_index in 0..BATCH_SIBLING_COUNT {
                batch
                    .create_dataset(&batch_sibling_name(sibling_index))
                    .with_data(sibling_values)
                    .set_attr(
                        MultiObjectTree::DATASET_INDEX_ATTRIBUTE,
                        AttrValue::I64(i64::try_from(sibling_index).unwrap()),
                    );
            }
            Ok(())
        })
        .unwrap();
    builder.finish().unwrap()
}

fn commit_mixed_batch(editable: File, replacement: &[f64], created_payload: &[f64]) -> File {
    let mut attribute_target = editable.dataset(BATCH_ATTRIBUTE_DATASET_PATH).unwrap();
    attribute_target
        .set_attr(
            MultiObjectTree::COUNTER_ATTRIBUTE,
            AttrValue::I64(UPDATED_COUNTER),
        )
        .unwrap();
    drop(attribute_target);

    let mut overwrite_target = editable.dataset(BATCH_OVERWRITE_DATASET_PATH).unwrap();
    overwrite_target.write(replacement).unwrap();
    drop(overwrite_target);

    let group = editable.group(BATCH_GROUP_NAME).unwrap();
    let created = group
        .create_dataset(BATCH_ADDED_DATASET_NAME, |dataset| {
            dataset.with_data(created_payload);
        })
        .unwrap();
    drop(created);
    group.delete(BATCH_REMOVABLE_DATASET_NAME).unwrap();
    drop(group);

    editable.commit().unwrap();
    editable
}

fn assert_mixed_batch(
    path: &Path,
    file_space: FileSpaceConfiguration,
    replacement: &[f64],
    created_payload: &[f64],
    sibling_values: &[f64],
    case_name: &str,
) {
    let reopened = File::open(path).unwrap();
    assert_eq!(
        reopened.file_space_settings().unwrap(),
        Some(file_space.settings()),
        "{case_name} file space settings",
    );
    let mut datasets = reopened
        .group(BATCH_GROUP_NAME)
        .unwrap()
        .datasets()
        .unwrap();
    datasets.sort();
    assert_eq!(
        datasets,
        vec![
            BATCH_ADDED_DATASET_NAME,
            BATCH_ATTRIBUTE_DATASET_NAME,
            BATCH_OVERWRITE_DATASET_NAME,
            "sibling_0",
            "sibling_1",
            "sibling_2",
            "sibling_3",
        ],
        "{case_name} datasets",
    );
    assert_eq!(
        reopened
            .dataset(BATCH_ATTRIBUTE_DATASET_PATH)
            .unwrap()
            .attrs()
            .unwrap(),
        BTreeMap::from([(
            String::from(MultiObjectTree::COUNTER_ATTRIBUTE),
            AttrValue::I64(UPDATED_COUNTER),
        )]),
        "{case_name} edited attributes",
    );
    assert_eq!(
        reopened
            .dataset(BATCH_OVERWRITE_DATASET_PATH)
            .unwrap()
            .read::<f64>()
            .unwrap(),
        replacement,
        "{case_name} overwritten values",
    );
    assert_eq!(
        reopened
            .dataset(BATCH_ADDED_DATASET_PATH)
            .unwrap()
            .read::<f64>()
            .unwrap(),
        created_payload,
        "{case_name} created values",
    );
    assertion::path_not_found(
        reopened.dataset(BATCH_REMOVABLE_DATASET_PATH).unwrap_err(),
        BATCH_REMOVABLE_DATASET_PATH,
    );
    for sibling_index in 0..BATCH_SIBLING_COUNT {
        let sibling_path = format!("{BATCH_GROUP_NAME}/{}", batch_sibling_name(sibling_index));
        assert_eq!(
            reopened
                .dataset(&sibling_path)
                .unwrap()
                .read::<f64>()
                .unwrap(),
            sibling_values,
            "{case_name} sibling {sibling_index} values",
        );
    }
    reopened.close().unwrap();
}

fn batch_sibling_name(index: usize) -> String {
    format!("sibling_{index}")
}

#[derive(Clone, Copy)]
enum SessionActivity {
    CompactEdit,
    Unmodified,
}

impl WorkloadAxis for SessionActivity {
    const VARIANTS: &'static [Self] = &[Self::Unmodified, Self::CompactEdit];

    fn case_label(self) -> &'static str {
        match self {
            Self::Unmodified => "unmodified",
            Self::CompactEdit => "compact_edit",
        }
    }
}

const DATASET_ELEMENTS: usize = 16;
const UPDATED_COUNTER: i64 = 2;
const SESSION_TARGET_DATASET_PATH: &str = "group_000/dataset_0";

const BATCH_GROUP_NAME: &str = "batch";
const BATCH_ATTRIBUTE_DATASET_NAME: &str = "attribute_target";
const BATCH_ATTRIBUTE_DATASET_PATH: &str = "batch/attribute_target";
const BATCH_OVERWRITE_DATASET_NAME: &str = "overwrite_target";
const BATCH_OVERWRITE_DATASET_PATH: &str = "batch/overwrite_target";
const BATCH_REMOVABLE_DATASET_NAME: &str = "removable";
const BATCH_REMOVABLE_DATASET_PATH: &str = "batch/removable";
const BATCH_ADDED_DATASET_NAME: &str = "added";
const BATCH_ADDED_DATASET_PATH: &str = "batch/added";
const BATCH_SIBLING_COUNT: usize = 4;
const BATCH_OVERWRITE_ELEMENTS: usize = 1024;
const BATCH_CREATED_ELEMENTS: usize = 64;
const BATCH_REMOVABLE_ELEMENTS: usize = 64;

benchmark_entry_point!(session_lifecycle, small_file_batch_commit);

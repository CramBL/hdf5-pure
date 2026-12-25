#![cfg(test)]

extern crate alloc;

use alloc::collections::BTreeMap;
use core::hint;
use std::fs;
use std::path::Path;

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{
    AttrValue, Error, File, FileAccessProperties, FileBuilder, FormatError, SyncPolicy,
};
use test_util::values;

fn attribute_edits(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("attribute_edits.h5");
    let growing_bytes = growing_attribute_bytes();

    let mut group = criterion.benchmark_group("attribute_edits");
    group.throughput(Throughput::Elements(1));
    for &attribute_edit in AttributeEdit::VARIANTS {
        for &file_scale in FileScale::VARIANTS {
            let case_name = benchmark_case_name!("set_attr", attribute_edit, file_scale);
            let template = build_attribute_template(file_scale, attribute_edit);
            let session = open_editing_session_on_copy(&path, &template);
            commit_attribute_edit(
                session,
                attribute_edit,
                attribute_edit.replacement_value(&growing_bytes),
            )
            .close()
            .unwrap();
            assert_attribute_edit(&path, attribute_edit, &growing_bytes, &case_name);

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || {
                        (
                            open_editing_session_on_copy(&path, &template),
                            attribute_edit.replacement_value(&growing_bytes),
                        )
                    },
                    |(session, value)| {
                        commit_attribute_edit(session, attribute_edit, hint::black_box(value))
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

fn dataset_overwrites(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dataset_overwrites.h5");
    let initial = values::noisy_sine_f64(OVERWRITE_ELEMENTS);
    let replacement = values::uniform_random_f64(OVERWRITE_ELEMENTS);

    let mut group = criterion.benchmark_group("dataset_overwrites");
    group.throughput(Throughput::Bytes(
        u64::try_from(OVERWRITE_ELEMENTS * size_of::<f64>()).unwrap(),
    ));
    for &dataset_layout in DatasetLayout::VARIANTS {
        for &file_scale in FileScale::VARIANTS {
            let case_name = benchmark_case_name!("overwrite", dataset_layout, file_scale);
            let template = build_overwrite_template(file_scale, dataset_layout, &initial);
            let session = open_editing_session_on_copy(&path, &template);
            commit_dataset_overwrite(session, &replacement)
                .close()
                .unwrap();
            assert_dataset_overwrite(&path, &replacement, &case_name);

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || open_editing_session_on_copy(&path, &template),
                    |session| commit_dataset_overwrite(session, hint::black_box(&replacement)),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

fn group_mutations(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("group_mutations.h5");
    let payload = values::noisy_sine_f64(GROUP_MUTATION_ELEMENTS);

    let mut group = criterion.benchmark_group("group_mutations");
    group.throughput(Throughput::Elements(1));
    for &group_mutation in GroupMutation::VARIANTS {
        for &file_scale in FileScale::VARIANTS {
            let case_name = benchmark_case_name!("mutate", group_mutation, file_scale);
            let template = build_group_mutation_template(file_scale, &payload);
            let session = open_editing_session_on_copy(&path, &template);
            commit_group_mutation(session, group_mutation, &payload)
                .close()
                .unwrap();
            assert_group_mutation(&path, group_mutation, &payload, &case_name);

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || open_editing_session_on_copy(&path, &template),
                    |session| {
                        commit_group_mutation(session, group_mutation, hint::black_box(&payload))
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

fn commit_attribute_edit(session: File, attribute_edit: AttributeEdit, value: AttrValue) -> File {
    let mut dataset = session.dataset(TARGET_DATASET_PATH).unwrap();
    dataset
        .set_attr(attribute_edit.attribute_name(), value)
        .unwrap();
    drop(dataset);
    session.commit().unwrap();
    session
}

fn assert_attribute_edit(
    path: &Path,
    attribute_edit: AttributeEdit,
    growing_bytes: &[u8],
    case_name: &str,
) {
    let stored = File::open(path)
        .unwrap()
        .dataset(TARGET_DATASET_PATH)
        .unwrap()
        .attrs()
        .unwrap();
    let expected = match attribute_edit {
        AttributeEdit::Compact => BTreeMap::from([(
            String::from(COMPACT_ATTRIBUTE_NAME),
            AttrValue::I64(UPDATED_COUNTER),
        )]),
        AttributeEdit::Growing => BTreeMap::from([
            (
                String::from(COMPACT_ATTRIBUTE_NAME),
                AttrValue::I64(INITIAL_COUNTER),
            ),
            (
                String::from(GROWING_ATTRIBUTE_NAME),
                AttrValue::U8Array(growing_bytes.to_vec()),
            ),
        ]),
        AttributeEdit::Dense => (0..=DENSE_INITIAL_ATTRIBUTE_COUNT)
            .map(|index| {
                (
                    format!("attr_{index}"),
                    AttrValue::I64(i64::try_from(index).unwrap()),
                )
            })
            .collect(),
    };
    assert_eq!(stored, expected, "{case_name} round trip");
}

fn build_attribute_template(file_scale: FileScale, attribute_edit: AttributeEdit) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    add_sibling_datasets(&mut builder, file_scale);
    builder
        .create_group_with(OUTER_GROUP_NAME, |outer| {
            outer.create_group_with(INNER_GROUP_NAME, |inner| {
                let target = inner
                    .create_dataset(TARGET_DATASET_NAME)
                    .with_data(&[1_i64, 2, 3, 4]);
                match attribute_edit {
                    AttributeEdit::Compact | AttributeEdit::Growing => {
                        target.set_attr(COMPACT_ATTRIBUTE_NAME, AttrValue::I64(INITIAL_COUNTER));
                    }
                    AttributeEdit::Dense => {
                        for index in 0..DENSE_INITIAL_ATTRIBUTE_COUNT {
                            target.set_attr(
                                &format!("attr_{index}"),
                                AttrValue::I64(i64::try_from(index).unwrap()),
                            );
                        }
                    }
                }
                Ok(())
            })
        })
        .unwrap();
    builder.finish().unwrap()
}

fn commit_dataset_overwrite(session: File, replacement: &[f64]) -> File {
    let mut dataset = session.dataset(TARGET_DATASET_PATH).unwrap();
    dataset.write(replacement).unwrap();
    drop(dataset);
    session.commit().unwrap();
    session
}

fn assert_dataset_overwrite(path: &Path, replacement: &[f64], case_name: &str) {
    let stored = File::open(path)
        .unwrap()
        .dataset(TARGET_DATASET_PATH)
        .unwrap()
        .read::<f64>()
        .unwrap();
    assert_eq!(stored, replacement, "{case_name} round trip");
}

fn build_overwrite_template(
    file_scale: FileScale,
    dataset_layout: DatasetLayout,
    initial: &[f64],
) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    add_sibling_datasets(&mut builder, file_scale);
    builder
        .create_group_with(OUTER_GROUP_NAME, |outer| {
            outer.create_group_with(INNER_GROUP_NAME, |inner| {
                let target = inner.create_dataset(TARGET_DATASET_NAME).with_data(initial);
                if matches!(dataset_layout, DatasetLayout::Chunked) {
                    target.with_chunks(&[OVERWRITE_CHUNK_ELEMENTS]);
                }
                Ok(())
            })
        })
        .unwrap();
    builder.finish().unwrap()
}

fn commit_group_mutation(session: File, group_mutation: GroupMutation, payload: &[f64]) -> File {
    let group = session.group(TARGET_GROUP_PATH).unwrap();
    match group_mutation {
        GroupMutation::Create => {
            let created = group
                .create_dataset(ADDED_DATASET_NAME, |dataset| {
                    dataset.with_data(payload);
                })
                .unwrap();
            drop(created);
        }
        GroupMutation::Delete => {
            group.delete(REMOVABLE_DATASET_NAME).unwrap();
        }
    }
    drop(group);
    session.commit().unwrap();
    session
}

fn assert_group_mutation(
    path: &Path,
    group_mutation: GroupMutation,
    payload: &[f64],
    case_name: &str,
) {
    let reopened = File::open(path).unwrap();
    let mut datasets = reopened
        .group(TARGET_GROUP_PATH)
        .unwrap()
        .datasets()
        .unwrap();
    datasets.sort();
    match group_mutation {
        GroupMutation::Create => {
            assert_eq!(
                datasets,
                vec![
                    ADDED_DATASET_NAME,
                    ANCHOR_DATASET_NAME,
                    REMOVABLE_DATASET_NAME,
                ],
                "{case_name} datasets",
            );
            let stored = reopened
                .dataset(ADDED_DATASET_PATH)
                .unwrap()
                .read::<f64>()
                .unwrap();
            assert_eq!(stored, payload, "{case_name} created payload");
        }
        GroupMutation::Delete => {
            assert_eq!(datasets, vec![ANCHOR_DATASET_NAME], "{case_name} datasets");
            let err = reopened.dataset(REMOVABLE_DATASET_PATH).unwrap_err();
            let Error::Format(FormatError::PathNotFound(missing_path)) = &err else {
                panic!("{case_name} expected PathNotFound, got {err:?}");
            };
            assert_eq!(
                missing_path, REMOVABLE_DATASET_PATH,
                "{case_name} missing path",
            );
        }
    }
}

fn build_group_mutation_template(file_scale: FileScale, payload: &[f64]) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    add_sibling_datasets(&mut builder, file_scale);
    builder
        .create_group_with(OUTER_GROUP_NAME, |outer| {
            outer.create_group_with(INNER_GROUP_NAME, |inner| {
                inner
                    .create_dataset(ANCHOR_DATASET_NAME)
                    .with_data(&[1_i64, 2, 3, 4]);
                inner
                    .create_dataset(REMOVABLE_DATASET_NAME)
                    .with_data(payload);
                Ok(())
            })
        })
        .unwrap();
    builder.finish().unwrap()
}

fn add_sibling_datasets(builder: &mut FileBuilder, file_scale: FileScale) {
    builder
        .create_group_with(SIBLINGS_GROUP_NAME, |siblings| {
            for index in 0..file_scale.sibling_datasets() {
                siblings
                    .create_dataset(&format!("sibling_{index:03}"))
                    .with_data(&[i64::try_from(index).unwrap()]);
            }
            Ok(())
        })
        .unwrap();
}

fn open_editing_session_on_copy(path: &Path, template: &[u8]) -> File {
    fs::write(path, template).unwrap();
    let properties = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
    File::open_rw_with_options(path, properties).unwrap()
}

fn growing_attribute_bytes() -> Vec<u8> {
    (0..GROWING_ATTRIBUTE_BYTES)
        .map(|index| u8::try_from(index % 251).unwrap())
        .collect()
}

#[derive(Clone, Copy)]
enum FileScale {
    Large,
    Small,
}

impl FileScale {
    fn sibling_datasets(self) -> usize {
        match self {
            Self::Small => SMALL_SIBLING_COUNT,
            Self::Large => LARGE_SIBLING_COUNT,
        }
    }
}

impl WorkloadAxis for FileScale {
    const VARIANTS: &'static [Self] = &[Self::Small, Self::Large];

    fn case_label(self) -> &'static str {
        match self {
            Self::Small => "8_siblings",
            Self::Large => "512_siblings",
        }
    }
}

#[derive(Clone, Copy)]
enum AttributeEdit {
    Compact,
    Dense,
    Growing,
}

impl AttributeEdit {
    fn attribute_name(self) -> &'static str {
        match self {
            Self::Compact => COMPACT_ATTRIBUTE_NAME,
            Self::Growing => GROWING_ATTRIBUTE_NAME,
            Self::Dense => DENSE_TRIGGER_ATTRIBUTE_NAME,
        }
    }

    fn replacement_value(self, growing_bytes: &[u8]) -> AttrValue {
        match self {
            Self::Compact => AttrValue::I64(UPDATED_COUNTER),
            Self::Growing => AttrValue::U8Array(growing_bytes.to_vec()),
            Self::Dense => AttrValue::I64(i64::try_from(DENSE_INITIAL_ATTRIBUTE_COUNT).unwrap()),
        }
    }
}

impl WorkloadAxis for AttributeEdit {
    const VARIANTS: &'static [Self] = &[Self::Compact, Self::Growing, Self::Dense];

    fn case_label(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Growing => "growing",
            Self::Dense => "dense",
        }
    }
}

#[derive(Clone, Copy)]
enum DatasetLayout {
    Chunked,
    Contiguous,
}

impl WorkloadAxis for DatasetLayout {
    const VARIANTS: &'static [Self] = &[Self::Contiguous, Self::Chunked];

    fn case_label(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Chunked => "chunked",
        }
    }
}

#[derive(Clone, Copy)]
enum GroupMutation {
    Create,
    Delete,
}

impl WorkloadAxis for GroupMutation {
    const VARIANTS: &'static [Self] = &[Self::Create, Self::Delete];

    fn case_label(self) -> &'static str {
        match self {
            Self::Create => "create_dataset",
            Self::Delete => "delete_dataset",
        }
    }
}

const SMALL_SIBLING_COUNT: usize = 8;
const LARGE_SIBLING_COUNT: usize = 512;

const SIBLINGS_GROUP_NAME: &str = "siblings";
const OUTER_GROUP_NAME: &str = "outer";
const INNER_GROUP_NAME: &str = "inner";
const TARGET_GROUP_PATH: &str = "outer/inner";
const TARGET_DATASET_NAME: &str = "target";
const TARGET_DATASET_PATH: &str = "outer/inner/target";

const COMPACT_ATTRIBUTE_NAME: &str = "counter";
const GROWING_ATTRIBUTE_NAME: &str = "payload";
const DENSE_INITIAL_ATTRIBUTE_COUNT: usize = 8;
const DENSE_TRIGGER_ATTRIBUTE_NAME: &str = "attr_8";
const INITIAL_COUNTER: i64 = 1;
const UPDATED_COUNTER: i64 = 2;
const GROWING_ATTRIBUTE_BYTES: usize = 1024;

const OVERWRITE_ELEMENTS: usize = 16 * 1024;
const OVERWRITE_CHUNK_ELEMENTS: u64 = 4 * 1024;

const GROUP_MUTATION_ELEMENTS: usize = 64;
const ANCHOR_DATASET_NAME: &str = "anchor";
const REMOVABLE_DATASET_NAME: &str = "removable";
const REMOVABLE_DATASET_PATH: &str = "outer/inner/removable";
const ADDED_DATASET_NAME: &str = "added";
const ADDED_DATASET_PATH: &str = "outer/inner/added";

benchmark_entry_point!(attribute_edits, dataset_overwrites, group_mutations);

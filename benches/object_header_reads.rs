#![cfg(test)]

extern crate alloc;

use alloc::collections::BTreeMap;
use core::hint;
use std::fs;
use std::path::Path;

use benchmark_util::{ObjectScale, WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{AttrValue, File};
use test_util::bytes;
use test_util::object_header::v2::CONTINUATION_SIGNATURE;
use test_util::temp;
use test_util::values;
use test_util_hdf5::file_builder::MultiObjectTree;
use test_util_hdf5::session;

fn object_header_reads(criterion: &mut Criterion) {
    let dataset_values = values::noisy_sine_f64(DATASET_ELEMENTS);
    let payload = growing_attribute_bytes();

    let mut group = criterion.benchmark_group("object_header_reads");
    for &object_scale in ObjectScale::VARIANTS {
        group.throughput(Throughput::Elements(
            u64::try_from(object_scale.object_count()).unwrap(),
        ));
        for &header_layout in HeaderLayout::VARIANTS {
            let case_name = benchmark_case_name!("read_all", header_layout, object_scale);
            let path = temp::temp_path(&format!(
                "object_header_reads_{}_{}.h5",
                header_layout.case_label(),
                object_scale.case_label(),
            ));
            prepare_header_read_file(
                &path,
                object_scale,
                header_layout,
                &dataset_values,
                &payload,
            );
            assert_header_read_file(
                &path,
                object_scale,
                header_layout,
                &dataset_values,
                &payload,
                &case_name,
            );

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || (),
                    |()| read_all_objects(hint::black_box(&path)),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

fn prepare_header_read_file(
    path: &Path,
    object_scale: ObjectScale,
    header_layout: HeaderLayout,
    dataset_values: &[f64],
    payload: &[u8],
) {
    match header_layout {
        HeaderLayout::SingleBlock => {
            object_scale
                .multi_object_tree(dataset_values)
                .with_payload_attribute(payload)
                .build()
                .write(path)
                .unwrap();
        }
        HeaderLayout::SplitContinuation => {
            object_scale
                .multi_object_tree(dataset_values)
                .build()
                .write(path)
                .unwrap();
            let editable = session::open_rw(path).unwrap();
            for group_index in 0..object_scale.group_count() {
                let group = editable
                    .group(&MultiObjectTree::group_name(group_index))
                    .unwrap();
                group
                    .set_attr(
                        MultiObjectTree::PAYLOAD_ATTRIBUTE,
                        AttrValue::U8Array(payload.to_vec()),
                    )
                    .unwrap();
                for dataset_index in 0..object_scale.datasets_per_group() {
                    let mut dataset = group
                        .dataset(&MultiObjectTree::dataset_name(dataset_index))
                        .unwrap();
                    dataset
                        .set_attr(
                            MultiObjectTree::PAYLOAD_ATTRIBUTE,
                            AttrValue::U8Array(payload.to_vec()),
                        )
                        .unwrap();
                }
            }
            editable.commit().unwrap();
            editable.close().unwrap();
        }
    }
}

fn read_all_objects(path: &Path) -> (File, ReadSummary) {
    let file = File::open(path).unwrap();
    let root = file.root();
    let mut group_count = 0usize;
    let mut dataset_count = 0usize;
    let mut attribute_count = 0usize;
    let mut payload_bytes = 0usize;
    let mut element_count = 0usize;
    let mut value_checksum = 0u64;

    for child_group_name in root.groups().unwrap() {
        let group = root.group(&child_group_name).unwrap();
        let group_attrs = test_util_hdf5::attr::attrs_map(group.attrs().unwrap());
        attribute_count += group_attrs.len();
        payload_bytes += payload_byte_len(&group_attrs);
        group_count += 1;

        for child_dataset_name in group.datasets().unwrap() {
            let dataset = group.dataset(&child_dataset_name).unwrap();
            let dataset_attrs = test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap());
            attribute_count += dataset_attrs.len();
            payload_bytes += payload_byte_len(&dataset_attrs);
            let values = dataset.read::<f64>().unwrap();
            element_count += values.len();
            value_checksum = values.iter().fold(value_checksum, |acc, value| {
                acc.wrapping_add(value.to_bits())
            });
            dataset_count += 1;
        }
    }
    drop(root);

    let summary = ReadSummary {
        group_count,
        dataset_count,
        attribute_count,
        payload_bytes,
        element_count,
        value_checksum,
    };
    (file, summary)
}

fn assert_header_read_file(
    path: &Path,
    object_scale: ObjectScale,
    header_layout: HeaderLayout,
    dataset_values: &[f64],
    payload: &[u8],
    case_name: &str,
) {
    let raw_bytes = fs::read(path).unwrap();
    let continuation_chunks = bytes::signature_offsets(&raw_bytes, CONTINUATION_SIGNATURE).len();
    let expected_continuations = match header_layout {
        HeaderLayout::SingleBlock => 0,
        HeaderLayout::SplitContinuation => object_scale.object_count(),
    };
    assert_eq!(
        continuation_chunks, expected_continuations,
        "{case_name} continuation chunks",
    );

    let (file, summary) = read_all_objects(path);
    let expected_groups = object_scale.group_count();
    let expected_datasets = object_scale.dataset_count();
    let expected_attributes = expected_groups * 2 + expected_datasets * 3;
    let per_dataset_checksum = dataset_values
        .iter()
        .fold(0u64, |acc, value| acc.wrapping_add(value.to_bits()));
    let expected_summary = ReadSummary {
        group_count: expected_groups,
        dataset_count: expected_datasets,
        attribute_count: expected_attributes,
        payload_bytes: object_scale.object_count() * payload.len(),
        element_count: expected_datasets * dataset_values.len(),
        value_checksum: per_dataset_checksum
            .wrapping_mul(u64::try_from(expected_datasets).unwrap()),
    };
    assert_eq!(summary, expected_summary, "{case_name} summary");
    object_scale
        .multi_object_tree(dataset_values)
        .with_payload_attribute(payload)
        .assert_contents(&file, case_name);
    file.close().unwrap();
}

fn payload_byte_len(attrs: &BTreeMap<String, AttrValue>) -> usize {
    match attrs.get(MultiObjectTree::PAYLOAD_ATTRIBUTE) {
        Some(AttrValue::U8Array(bytes)) => bytes.len(),
        _ => 0,
    }
}

fn growing_attribute_bytes() -> Vec<u8> {
    (0..GROWING_ATTRIBUTE_BYTES)
        .map(|index| u8::try_from(index % 251).unwrap())
        .collect()
}

#[derive(Debug, Eq, PartialEq)]
struct ReadSummary {
    group_count: usize,
    dataset_count: usize,
    attribute_count: usize,
    payload_bytes: usize,
    element_count: usize,
    value_checksum: u64,
}

#[derive(Clone, Copy)]
enum HeaderLayout {
    SingleBlock,
    SplitContinuation,
}

impl WorkloadAxis for HeaderLayout {
    const VARIANTS: &'static [Self] = &[Self::SingleBlock, Self::SplitContinuation];

    fn case_label(self) -> &'static str {
        match self {
            Self::SingleBlock => "single_block",
            Self::SplitContinuation => "split_continuation",
        }
    }
}

const DATASET_ELEMENTS: usize = 16;
const GROWING_ATTRIBUTE_BYTES: usize = 1024;

benchmark_entry_point!(object_header_reads);

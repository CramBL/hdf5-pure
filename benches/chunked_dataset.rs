//! Measures writing and reading a chunked `f64` dataset through the public file API.
//!
//! Each case builds a whole in-memory file with `FileBuilder` or opens one with
//! `File::from_bytes` and reads the dataset back. Throughput counts decoded dataset bytes.

#![cfg(test)]

use core::hint::black_box;

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{File, FileBuilder};
use test_util::values;
use test_util_hdf5::dataset::{Pipeline, apply_filters};

const DATASET_ELEMENTS: usize = 256 * 1024;
const CHUNK_ELEMENTS: u64 = 8 * 1024;

/// The values stored in the dataset.
#[derive(Clone, Copy)]
enum DatasetValues {
    /// A sine wave with noise below 1: compressible, like sensor data.
    NoisySine,
    /// Uniformly random values from a fixed seed: incompressible.
    UniformRandom,
}

impl DatasetValues {
    fn generate(self) -> Vec<f64> {
        match self {
            Self::NoisySine => values::noisy_sine_f64(DATASET_ELEMENTS),
            Self::UniformRandom => values::uniform_random_f64(DATASET_ELEMENTS),
        }
    }
}

impl WorkloadAxis for DatasetValues {
    const VARIANTS: &'static [Self] = &[Self::NoisySine, Self::UniformRandom];

    fn case_label(self) -> &'static str {
        match self {
            Self::NoisySine => "noisy_sine",
            Self::UniformRandom => "uniform_random",
        }
    }
}

fn write_in_memory_file(values: &[f64], pipeline: Pipeline) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("signal")
        .with_data(values)
        .with_chunks(&[CHUNK_ELEMENTS]);
    apply_filters(dataset, pipeline.filters());
    builder.finish().unwrap()
}

fn read_in_memory_file(bytes: Vec<u8>) -> Vec<f64> {
    File::from_bytes(bytes)
        .unwrap()
        .dataset("signal")
        .unwrap()
        .read::<f64>()
        .unwrap()
}

fn chunked_dataset(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("chunked_dataset");
    group.throughput(Throughput::Bytes(
        (DATASET_ELEMENTS * size_of::<f64>()) as u64,
    ));
    for &dataset_values in DatasetValues::VARIANTS {
        let values = dataset_values.generate();
        for &pipeline in Pipeline::VARIANTS {
            let file = write_in_memory_file(&values, pipeline);
            let round_trip = read_in_memory_file(file.clone());
            let write_case = benchmark_case_name!("write", pipeline, dataset_values);
            assert_eq!(round_trip, values, "{write_case} round trip");

            group.bench_function(&write_case, |bencher| {
                bencher.iter(|| write_in_memory_file(black_box(&values), pipeline));
            });
            group.bench_function(
                benchmark_case_name!("read", pipeline, dataset_values),
                |bencher| {
                    bencher.iter_batched(
                        || file.clone(),
                        read_in_memory_file,
                        BatchSize::LargeInput,
                    );
                },
            );
        }
    }
    group.finish();
}

benchmark_entry_point!(chunked_dataset);

//! Measures writing and reading a chunked `f64` dataset through the public file API.
//!
//! Each case builds a whole in-memory file with `FileBuilder` or opens one with
//! `File::from_bytes` and reads the dataset back. Throughput counts decoded dataset bytes.

use std::hint::black_box;

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{Dataset, File, FileBuilder, StoredChunk};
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
        .with_f64_data(values)
        .with_chunks(&[CHUNK_ELEMENTS]);
    apply_filters(dataset, pipeline.filters());
    builder.finish().unwrap()
}

fn read_in_memory_file(bytes: Vec<u8>) -> Vec<f64> {
    File::from_bytes(bytes)
        .unwrap()
        .dataset("signal")
        .unwrap()
        .read_f64()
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

/// Reading a whole dataset or fetching its chunks before decoding them.
#[derive(Clone, Copy)]
enum ReadMethod {
    Whole,
    Deferred,
    FourWorkers,
}

impl WorkloadAxis for ReadMethod {
    const VARIANTS: &'static [Self] = &[Self::Whole, Self::Deferred, Self::FourWorkers];

    fn case_label(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Deferred => "deferred",
            Self::FourWorkers => "four_workers",
        }
    }
}

impl ReadMethod {
    fn read(self, dataset: Dataset) -> Vec<u8> {
        if matches!(self, Self::Whole) {
            return dataset.read_raw().unwrap();
        }
        let mut reads: Vec<_> = dataset.chunk_reads().unwrap().collect();
        reads.sort_unstable_by_key(|read| read.chunk().offset()[0]);
        let chunks: Vec<_> = reads.into_iter().map(|read| read.read().unwrap()).collect();
        if matches!(self, Self::Deferred) {
            return decode(chunks);
        }
        let mut chunks = chunks.into_iter();
        let per_worker = chunks.len().div_ceil(4);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            while chunks.len() > 0 {
                let batch = chunks.by_ref().take(per_worker).collect();
                workers.push(scope.spawn(move || decode(batch)));
            }
            let mut bytes = Vec::with_capacity(DATASET_ELEMENTS * size_of::<f64>());
            for worker in workers {
                bytes.extend_from_slice(&worker.join().unwrap());
            }
            bytes
        })
    }
}

fn decode(chunks: Vec<StoredChunk>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(
        chunks.len() * usize::try_from(CHUNK_ELEMENTS).unwrap() * size_of::<f64>(),
    );
    for chunk in chunks {
        bytes.extend_from_slice(&chunk.decode().unwrap());
    }
    bytes
}

/// Includes chunk discovery, payload reads, worker startup and assembly in row order.
fn chunk_reads(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("chunk_reads");
    group.throughput(Throughput::Bytes(
        (DATASET_ELEMENTS * size_of::<f64>()) as u64,
    ));
    for &dataset_values in DatasetValues::VARIANTS {
        let values = dataset_values.generate();
        let expected: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        for &pipeline in Pipeline::VARIANTS {
            let file = write_in_memory_file(&values, pipeline);
            let open = || {
                File::from_bytes(file.clone())
                    .unwrap()
                    .dataset("signal")
                    .unwrap()
            };
            for &method in ReadMethod::VARIANTS {
                let case = benchmark_case_name!("read", pipeline, dataset_values, method);
                assert_eq!(method.read(open()), expected, "{case} decoded bytes");
                group.bench_function(case, |bencher| {
                    bencher.iter_batched(
                        open,
                        |dataset| method.read(dataset),
                        BatchSize::LargeInput,
                    );
                });
            }
        }
    }
    group.finish();
}

benchmark_entry_point!(chunked_dataset, chunk_reads);

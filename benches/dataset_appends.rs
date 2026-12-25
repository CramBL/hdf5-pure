//! Measures appending batches to an unlimited `f64` dataset in an editing session.
//!
//! Each case appends the same values to an empty dataset in a file on disk, either with one
//! `Dataset::append` per batch or through a `BufferedAppender`. Opening the session and closing it
//! happen outside the measurement. Throughput counts appended decoded bytes.

#![cfg(test)]

use core::num::NonZeroU32;
use std::path::Path;

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{File, FileAccessProperties, FileBuilder, MaxExtent, SyncPolicy};
use test_util::values::{self, Xorshift32};
use test_util_hdf5::dataset::{Pipeline, apply_filters};

const DATASET_ELEMENTS: usize = 32 * 1024;
const CHUNK_ELEMENTS: u64 = 4 * 1024;
const ALIGNED_BATCH_ELEMENTS: usize = 256;
const IRREGULAR_BATCH_LENGTH_SEED: NonZeroU32 = NonZeroU32::new(0x1234_5678).unwrap();

/// The public API that appends each batch.
#[derive(Clone, Copy)]
enum AppendMethod {
    /// One `Dataset::append` per batch, each published before it returns.
    Immediate,
    /// A `BufferedAppender` that writes whole chunks and flushes the tail on `finish`.
    Buffered,
}

impl WorkloadAxis for AppendMethod {
    const VARIANTS: &'static [Self] = &[Self::Immediate, Self::Buffered];

    fn case_label(self) -> &'static str {
        match self {
            Self::Immediate => "immediate",
            Self::Buffered => "buffered",
        }
    }
}

/// How the values are split into appended batches.
#[derive(Clone, Copy)]
enum BatchLengths {
    /// Equal batches that divide the chunk, so every chunk boundary falls between batches.
    ChunkAligned,
    /// Batches of 1 to 511 elements from a fixed seed, so batches straddle chunk boundaries.
    Irregular,
}

impl BatchLengths {
    fn split(self, values: &[f64]) -> Vec<&[f64]> {
        match self {
            Self::ChunkAligned => values.chunks(ALIGNED_BATCH_ELEMENTS).collect(),
            Self::Irregular => {
                let mut lengths = Xorshift32::new(IRREGULAR_BATCH_LENGTH_SEED)
                    .map(|value| 1 + value as usize % 511);
                let mut remaining = values;
                let mut batches = Vec::new();
                while !remaining.is_empty() {
                    let length = lengths.next().unwrap().min(remaining.len());
                    let (batch, rest) = remaining.split_at(length);
                    batches.push(batch);
                    remaining = rest;
                }
                batches
            }
        }
    }
}

impl WorkloadAxis for BatchLengths {
    const VARIANTS: &'static [Self] = &[Self::ChunkAligned, Self::Irregular];

    fn case_label(self) -> &'static str {
        match self {
            Self::ChunkAligned => "chunk_aligned",
            Self::Irregular => "irregular",
        }
    }
}

fn empty_unlimited_dataset_file(pipeline: Pipeline) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("samples")
        .with_data::<f64>(&[])
        .with_shape(&[0])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMENTS]);
    apply_filters(dataset, pipeline.filters());
    builder.finish().unwrap()
}

/// Opens a fresh copy of `template` for editing. Durability depends on the storage device, so the
/// session defers synchronization to close, which happens outside the measurement.
fn open_editing_session_on_copy(path: &Path, template: &[u8]) -> File {
    std::fs::write(path, template).unwrap();
    let properties = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
    File::open_rw_with_options(path, properties).unwrap()
}

fn append_batches(session: File, append_method: AppendMethod, batches: &[&[f64]]) -> File {
    let mut dataset = session.dataset("samples").unwrap();
    match append_method {
        AppendMethod::Immediate => {
            for batch in batches {
                dataset.append(batch).unwrap();
            }
        }
        AppendMethod::Buffered => {
            let mut appender = dataset.buffered_appender().unwrap();
            for batch in batches {
                appender.append(batch).unwrap();
            }
            appender.finish().unwrap();
        }
    }
    drop(dataset);
    session
}

fn dataset_appends(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("appends.h5");
    let values = values::noisy_sine_f64(DATASET_ELEMENTS);

    let mut group = criterion.benchmark_group("dataset_appends");
    group.throughput(Throughput::Bytes(
        (DATASET_ELEMENTS * size_of::<f64>()) as u64,
    ));
    for &pipeline in Pipeline::VARIANTS {
        let template = empty_unlimited_dataset_file(pipeline);
        for &batch_lengths in BatchLengths::VARIANTS {
            let batches = batch_lengths.split(&values);
            for &append_method in AppendMethod::VARIANTS {
                let case = benchmark_case_name!("append", append_method, pipeline, batch_lengths);
                let session = open_editing_session_on_copy(&path, &template);
                append_batches(session, append_method, &batches)
                    .close()
                    .unwrap();
                let stored = File::open(&path)
                    .unwrap()
                    .dataset("samples")
                    .unwrap()
                    .read::<f64>();
                assert_eq!(stored.unwrap(), values, "{case} round trip");

                group.bench_function(&case, |bencher| {
                    bencher.iter_batched(
                        || open_editing_session_on_copy(&path, &template),
                        |session| append_batches(session, append_method, &batches),
                        BatchSize::PerIteration,
                    );
                });
            }
        }
    }
    group.finish();
}

benchmark_entry_point!(dataset_appends);

//! Measures lock contention during concurrent cached reads and concurrent appends with active
//! readers.
//!
//! `concurrent_cached_reads` reads a warmed chunked `f64` dataset across 2, 4, or 8 threads from
//! cloned or independent `Dataset` handles in read-only and read-write opens.
//! `concurrent_append_with_readers` measures buffered and immediate small appends alongside 0 or 4
//! active reader threads. Throughput counts decoded or appended dataset bytes.

#![cfg(test)]

extern crate alloc;

use alloc::sync::Arc;
use core::hint;
use core::sync::atomic::{AtomicBool, Ordering};
use std::fs;
use std::path::Path;
use std::sync::Barrier;
use std::thread::{self, JoinHandle};

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{
    Dataset, File, FileAccessProperties, FileBuilder, MaxExtent, OwnedBufferedAppender, SyncPolicy,
};
use test_util::values;

fn concurrent_cached_reads(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cached_reads.h5");
    let expected = values::noisy_sine_f64(CACHED_READ_ELEMENTS);
    let template = build_cached_read_file(&expected);

    let mut group = criterion.benchmark_group("concurrent_cached_reads");
    for &open_mode in OpenMode::VARIANTS {
        fs::write(&path, &template).unwrap();
        let file = open_mode.open(&path);
        for &handle_sharing in HandleSharing::VARIANTS {
            for &thread_count in ThreadCount::VARIANTS {
                let case_name =
                    benchmark_case_name!("read", open_mode, handle_sharing, thread_count);
                let handles = open_warm_handles(&file, handle_sharing, thread_count, &expected);
                let decoded_bytes = thread_count.count()
                    * READS_PER_THREAD
                    * CACHED_READ_ELEMENTS
                    * size_of::<f64>();
                group.throughput(Throughput::Bytes(u64::try_from(decoded_bytes).unwrap()));

                let verified = read_concurrently_checked(&handles, &expected);
                assert_eq!(
                    verified,
                    thread_count.count() * READS_PER_THREAD,
                    "{case_name}"
                );

                group.bench_function(&case_name, |bencher| {
                    bencher.iter(|| read_concurrently(hint::black_box(&handles)));
                });
            }
        }
        file.close().unwrap();
    }
    group.finish();
}

fn concurrent_append_with_readers(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("concurrent_append.h5");
    let reader_expected = values::noisy_sine_f64(CACHED_READ_ELEMENTS);
    let append_batch = values::uniform_random_f64(APPEND_BATCH_ELEMENTS);
    let template = build_concurrent_append_file(&reader_expected);

    let mut group = criterion.benchmark_group("concurrent_append_with_readers");
    for &workload in AppendWorkload::VARIANTS {
        let bytes = workload.elements_per_iteration() * size_of::<f64>();
        group.throughput(Throughput::Bytes(u64::try_from(bytes).unwrap()));
        for &readers in ReaderConcurrency::VARIANTS {
            let case_name = benchmark_case_name!("append", workload, readers);
            verify_append_workload(
                &path,
                &template,
                workload,
                &reader_expected,
                &append_batch,
                &case_name,
            );

            match workload {
                AppendWorkload::BufferedMemoryPush => {
                    let file = open_editing_session_on_copy(&path, &template);
                    let active_readers = ActiveReaders::start(&file, readers, &reader_expected);
                    group.bench_function(&case_name, |bencher| {
                        bencher.iter_batched(
                            || {
                                file.dataset(APPEND_DATASET)
                                    .unwrap()
                                    .into_buffered_appender()
                                    .unwrap()
                            },
                            |mut appender| {
                                for _ in 0..BUFFERED_PUSH_COUNT {
                                    appender.append(hint::black_box(&append_batch)).unwrap();
                                }
                                DiscardAppender(Some(appender))
                            },
                            BatchSize::PerIteration,
                        );
                    });
                    drop(active_readers);
                    file.close().unwrap();
                }
                AppendWorkload::ImmediateSmallAppend => {
                    group.bench_function(&case_name, |bencher| {
                        bencher.iter_batched(
                            || {
                                let file = open_editing_session_on_copy(&path, &template);
                                let mut dataset = file.dataset(APPEND_DATASET).unwrap();
                                dataset.append(&append_batch).unwrap();
                                let active_readers =
                                    ActiveReaders::start(&file, readers, &reader_expected);
                                (file, dataset, active_readers)
                            },
                            |(file, mut dataset, active_readers)| {
                                for _ in 0..IMMEDIATE_APPEND_COUNT {
                                    dataset.append(hint::black_box(&append_batch)).unwrap();
                                }
                                ImmediateAppendCleanup {
                                    active_readers,
                                    dataset: Some(dataset),
                                    file: Some(file),
                                }
                            },
                            BatchSize::PerIteration,
                        );
                    });
                }
            }
        }
    }
    group.finish();
}

fn build_cached_read_file(values: &[f64]) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset(READER_DATASET)
        .with_data(values)
        .with_chunks(&[u64::try_from(values.len()).unwrap()]);
    builder.finish().unwrap()
}

fn build_concurrent_append_file(reader_values: &[f64]) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset(READER_DATASET)
        .with_data(reader_values)
        .with_chunks(&[u64::try_from(reader_values.len()).unwrap()]);
    builder
        .create_dataset(APPEND_DATASET)
        .with_data::<f64>(&[])
        .with_shape(&[0])
        .with_maxshape(&[MaxExtent::fixed(APPEND_MAX_ELEMENTS).unwrap()])
        .with_chunks(&[APPEND_CHUNK_ELEMENTS]);
    builder.finish().unwrap()
}

fn open_editing_session_on_copy(path: &Path, template: &[u8]) -> File {
    fs::write(path, template).unwrap();
    let properties = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
    File::open_rw_with_options(path, properties).unwrap()
}

fn open_warm_handles(
    file: &File,
    sharing: HandleSharing,
    thread_count: ThreadCount,
    expected: &[f64],
) -> Vec<Dataset> {
    match sharing {
        HandleSharing::Cloned => {
            let dataset = file.dataset(READER_DATASET).unwrap();
            assert_eq!(dataset.read::<f64>().unwrap(), expected);
            (0..thread_count.count()).map(|_| dataset.clone()).collect()
        }
        HandleSharing::Independent => (0..thread_count.count())
            .map(|_| {
                let dataset = file.dataset(READER_DATASET).unwrap();
                assert_eq!(dataset.read::<f64>().unwrap(), expected);
                dataset
            })
            .collect(),
    }
}

fn read_concurrently_checked(handles: &[Dataset], expected: &[f64]) -> usize {
    let barrier = Barrier::new(handles.len());
    thread::scope(|scope| {
        let workers: Vec<_> = handles
            .iter()
            .map(|dataset| {
                scope.spawn(|| {
                    barrier.wait();
                    for _ in 0..READS_PER_THREAD {
                        let actual = dataset.read::<f64>().unwrap();
                        assert_eq!(actual, expected);
                    }
                    READS_PER_THREAD
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .sum()
    })
}

fn read_concurrently(handles: &[Dataset]) {
    let barrier = Barrier::new(handles.len());
    thread::scope(|scope| {
        for dataset in handles {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..READS_PER_THREAD {
                    hint::black_box(dataset.read::<f64>().unwrap());
                }
            });
        }
    });
}

fn verify_append_workload(
    path: &Path,
    template: &[u8],
    workload: AppendWorkload,
    reader_expected: &[f64],
    batch: &[f64],
    case_name: &str,
) {
    let file = open_editing_session_on_copy(path, template);
    let reader = file.dataset(READER_DATASET).unwrap();
    assert_eq!(
        reader.read::<f64>().unwrap(),
        reader_expected,
        "{case_name}"
    );
    drop(reader);

    let expected_batches = match workload {
        AppendWorkload::BufferedMemoryPush => {
            let mut appender = file
                .dataset(APPEND_DATASET)
                .unwrap()
                .into_buffered_appender()
                .unwrap();
            for _ in 0..BUFFERED_PUSH_COUNT {
                appender.append(batch).unwrap();
            }
            appender.finish().unwrap();
            BUFFERED_PUSH_COUNT
        }
        AppendWorkload::ImmediateSmallAppend => {
            let mut dataset = file.dataset(APPEND_DATASET).unwrap();
            dataset.append(batch).unwrap();
            for _ in 0..IMMEDIATE_APPEND_COUNT {
                dataset.append(batch).unwrap();
            }
            IMMEDIATE_APPEND_COUNT + 1
        }
    };
    file.close().unwrap();

    let reopened = File::open(path).unwrap();
    let stored = reopened
        .dataset(APPEND_DATASET)
        .unwrap()
        .read::<f64>()
        .unwrap();
    reopened.close().unwrap();

    let expected: Vec<f64> = (0..expected_batches)
        .flat_map(|_| batch.iter().copied())
        .collect();
    assert_eq!(stored, expected, "{case_name} round trip");
}

struct DiscardAppender(Option<OwnedBufferedAppender>);

impl Drop for DiscardAppender {
    fn drop(&mut self) {
        if let Some(appender) = self.0.take() {
            drop(appender.discard());
        }
    }
}

struct ImmediateAppendCleanup {
    active_readers: ActiveReaders,
    dataset: Option<Dataset>,
    file: Option<File>,
}

impl Drop for ImmediateAppendCleanup {
    fn drop(&mut self) {
        self.active_readers.stop();
        drop(self.dataset.take());
        if let Some(file) = self.file.take() {
            file.close().unwrap();
        }
    }
}

struct ActiveReaders {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl ActiveReaders {
    fn start(file: &File, concurrency: ReaderConcurrency, expected: &[f64]) -> Self {
        let count = concurrency.thread_count();
        let stop = Arc::new(AtomicBool::new(false));
        if count == 0 {
            return Self {
                stop,
                handles: Vec::new(),
            };
        }
        let barrier = Arc::new(Barrier::new(count + 1));
        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let dataset = file.dataset(READER_DATASET).unwrap();
            assert_eq!(dataset.read::<f64>().unwrap(), expected);
            let stop_flag = Arc::clone(&stop);
            let start_barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                start_barrier.wait();
                while !stop_flag.load(Ordering::Relaxed) {
                    hint::black_box(dataset.read::<f64>().unwrap());
                }
            }));
        }
        barrier.wait();
        Self { stop, handles }
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for handle in self.handles.drain(..) {
            handle.join().unwrap();
        }
    }
}

impl Drop for ActiveReaders {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Clone, Copy)]
enum OpenMode {
    ReadOnly,
    ReadWrite,
}

impl OpenMode {
    fn open(self, path: &Path) -> File {
        match self {
            Self::ReadOnly => File::open(path).unwrap(),
            Self::ReadWrite => {
                let properties = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);
                File::open_rw_with_options(path, properties).unwrap()
            }
        }
    }
}

impl WorkloadAxis for OpenMode {
    const VARIANTS: &'static [Self] = &[Self::ReadOnly, Self::ReadWrite];

    fn case_label(self) -> &'static str {
        match self {
            Self::ReadOnly => "open",
            Self::ReadWrite => "open_rw",
        }
    }
}

#[derive(Clone, Copy)]
enum HandleSharing {
    Cloned,
    Independent,
}

impl WorkloadAxis for HandleSharing {
    const VARIANTS: &'static [Self] = &[Self::Cloned, Self::Independent];

    fn case_label(self) -> &'static str {
        match self {
            Self::Cloned => "cloned",
            Self::Independent => "independent",
        }
    }
}

#[derive(Clone, Copy)]
enum ThreadCount {
    Threads2,
    Threads4,
    Threads8,
}

impl ThreadCount {
    const fn count(self) -> usize {
        match self {
            Self::Threads2 => 2,
            Self::Threads4 => 4,
            Self::Threads8 => 8,
        }
    }
}

impl WorkloadAxis for ThreadCount {
    const VARIANTS: &'static [Self] = &[Self::Threads2, Self::Threads4, Self::Threads8];

    fn case_label(self) -> &'static str {
        match self {
            Self::Threads2 => "2_threads",
            Self::Threads4 => "4_threads",
            Self::Threads8 => "8_threads",
        }
    }
}

#[derive(Clone, Copy)]
enum AppendWorkload {
    BufferedMemoryPush,
    ImmediateSmallAppend,
}

impl AppendWorkload {
    const fn elements_per_iteration(self) -> usize {
        match self {
            Self::BufferedMemoryPush => BUFFERED_PUSH_COUNT * APPEND_BATCH_ELEMENTS,
            Self::ImmediateSmallAppend => IMMEDIATE_APPEND_COUNT * APPEND_BATCH_ELEMENTS,
        }
    }
}

impl WorkloadAxis for AppendWorkload {
    const VARIANTS: &'static [Self] = &[Self::BufferedMemoryPush, Self::ImmediateSmallAppend];

    fn case_label(self) -> &'static str {
        match self {
            Self::BufferedMemoryPush => "buffered_memory_push",
            Self::ImmediateSmallAppend => "immediate_small_append",
        }
    }
}

#[derive(Clone, Copy)]
enum ReaderConcurrency {
    NoReaders,
    WithReaders4,
}

impl ReaderConcurrency {
    const fn thread_count(self) -> usize {
        match self {
            Self::NoReaders => 0,
            Self::WithReaders4 => 4,
        }
    }
}

impl WorkloadAxis for ReaderConcurrency {
    const VARIANTS: &'static [Self] = &[Self::NoReaders, Self::WithReaders4];

    fn case_label(self) -> &'static str {
        match self {
            Self::NoReaders => "0_readers",
            Self::WithReaders4 => "4_readers",
        }
    }
}

const READER_DATASET: &str = "signal";
const APPEND_DATASET: &str = "samples";
const CACHED_READ_ELEMENTS: usize = 100;
const READS_PER_THREAD: usize = 256;
const APPEND_CHUNK_ELEMENTS: u64 = 4096;
const APPEND_MAX_ELEMENTS: u64 = 16 * APPEND_CHUNK_ELEMENTS;
const APPEND_BATCH_ELEMENTS: usize = 8;
const BUFFERED_PUSH_COUNT: usize = 256;
const IMMEDIATE_APPEND_COUNT: usize = 16;

benchmark_entry_point!(concurrent_cached_reads, concurrent_append_with_readers);

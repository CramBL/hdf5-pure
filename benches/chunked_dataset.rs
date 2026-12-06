//! Measures writing and reading a chunked `f64` dataset through the public file API.
//!
//! Each case builds a whole in-memory file with `FileBuilder` or opens one with
//! `File::from_bytes` and reads the dataset back. Throughput counts decoded dataset bytes.

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use hdf5_pure::{DatasetBuilder, DeflateLevel, File, FileBuilder};
use mimalloc::MiMalloc;

#[global_allocator]
static ALLOCATOR: MiMalloc = MiMalloc;

const ELEMENTS: usize = 256 * 1024;
const CHUNK: u64 = 8 * 1024;
/// 2^64 divided by the golden ratio, a conventional seed with well-spread bits.
const GOLDEN_RATIO_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Clone, Copy)]
enum Pipeline {
    Raw,
    ShuffleDeflate,
}

impl Pipeline {
    const ALL: [Self; 2] = [Self::Raw, Self::ShuffleDeflate];

    fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::ShuffleDeflate => "shuffle_deflate",
        }
    }

    fn apply(self, dataset: &mut DatasetBuilder) {
        match self {
            Self::Raw => {}
            Self::ShuffleDeflate => {
                dataset.with_shuffle().with_deflate(DeflateLevel::Six);
            }
        }
    }
}

/// The value sequence stored in the dataset.
#[derive(Clone, Copy)]
enum Values {
    /// A sampled sine wave with low-order noise: compressible, like sensor data.
    Smooth,
    /// Uniformly random values from a fixed seed: incompressible.
    Random,
}

impl Values {
    const ALL: [Self; 2] = [Self::Smooth, Self::Random];

    fn name(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::Random => "random",
        }
    }

    fn generate(self) -> Vec<f64> {
        let mut state = GOLDEN_RATIO_SEED;
        (0..ELEMENTS)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                match self {
                    Self::Smooth => (index as f64 / 64.0).sin() * 1000.0 + unit,
                    Self::Random => unit.mul_add(2000.0, -1000.0),
                }
            })
            .collect()
    }
}

fn write(values: &[f64], pipeline: Pipeline) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("signal")
        .with_f64_data(values)
        .with_chunks(&[CHUNK]);
    pipeline.apply(dataset);
    builder.finish().unwrap()
}

fn read(bytes: Vec<u8>) -> Vec<f64> {
    File::from_bytes(bytes)
        .unwrap()
        .dataset("signal")
        .unwrap()
        .read_f64()
        .unwrap()
}

fn chunked_dataset(c: &mut Criterion) {
    assert_eq!(
        std::env::var("MIMALLOC_PURGE_DELAY").as_deref(),
        Ok("-1"),
        "run through cargo so that .cargo/config.toml sets the allocator options",
    );
    let decoded_bytes = (ELEMENTS * size_of::<f64>()) as u64;

    let mut group = c.benchmark_group("chunked_dataset");
    group.throughput(Throughput::Bytes(decoded_bytes));
    for values in Values::ALL {
        let data = values.generate();
        for pipeline in Pipeline::ALL {
            let case = format!("{}/{}", pipeline.name(), values.name());
            let file = write(&data, pipeline);
            assert_eq!(read(file.clone()), data, "{case} round trip");

            group.bench_function(BenchmarkId::new("write", &case), |b| {
                b.iter(|| write(black_box(&data), pipeline));
            });
            group.bench_function(BenchmarkId::new("read", &case), |b| {
                b.iter_batched(|| file.clone(), read, BatchSize::LargeInput);
            });
        }
    }
    group.finish();
}

criterion_group!(benches, chunked_dataset);
criterion_main!(benches);

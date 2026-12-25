#![cfg(test)]

use core::hint::black_box;

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{CompoundTypeBuilder, Dataset, Datatype, File, FileBuilder, FloatingPointType};
use test_util::values;
use test_util_hdf5::dataset::{Pipeline, apply_filters};

fn dataset_rereads(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("dataset_rereads");
    group.throughput(Throughput::Elements(DATASET_COUNT as u64));
    for &contents in DatasetContents::VARIANTS {
        let file = contents.create_file();
        let expected = contents.element_bytes();
        let datasets = open_datasets(&file);
        for dataset in &datasets {
            assert_eq!(dataset.read_raw().unwrap(), expected, "first read");
            assert_eq!(dataset.read_raw().unwrap(), expected, "second read");
            assert_eq!(dataset.datatype().unwrap(), contents.datatype());
        }

        group.bench_function(benchmark_case_name!("reread", contents), |bencher| {
            bencher.iter(|| read_all(black_box(&datasets)));
        });
        group.bench_function(benchmark_case_name!("datatype", contents), |bencher| {
            bencher.iter(|| {
                for dataset in black_box(&datasets) {
                    black_box(dataset.datatype().unwrap());
                }
            });
        });
        group.bench_function(benchmark_case_name!("first_read", contents), |bencher| {
            bencher.iter_batched_ref(
                || open_datasets(&file),
                |datasets| read_all(datasets),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn open_datasets(file: &File) -> Vec<Dataset> {
    (0..DATASET_COUNT)
        .map(|index| file.dataset(&dataset_name(index)).unwrap())
        .collect()
}

fn read_all(datasets: &[Dataset]) {
    for dataset in datasets {
        black_box(dataset.read_raw().unwrap());
    }
}

fn dataset_name(index: usize) -> String {
    format!("dataset_{index}")
}

#[derive(Clone, Copy)]
enum DatasetContents {
    ChunkedF64,
    ContiguousF64,
    ShuffleDeflateF64,
    WideCompound,
}

impl DatasetContents {
    fn create_file(self) -> File {
        let mut builder = FileBuilder::new();
        let values = values::noisy_sine_f64(DATASET_ELEMENTS);
        for index in 0..DATASET_COUNT {
            let dataset = builder.create_dataset(&dataset_name(index));
            match self {
                Self::ContiguousF64 => {
                    dataset.with_data(&values);
                }
                Self::ChunkedF64 => {
                    dataset
                        .with_data(&values)
                        .with_chunks(&[DATASET_ELEMENTS as u64]);
                }
                Self::ShuffleDeflateF64 => {
                    dataset
                        .with_data(&values)
                        .with_chunks(&[DATASET_ELEMENTS as u64]);
                    apply_filters(dataset, Pipeline::ShuffleDeflate.filters());
                }
                Self::WideCompound => {
                    dataset.with_compound_data(
                        self.datatype(),
                        self.element_bytes(),
                        COMPOUND_ELEMENTS as u64,
                    );
                }
            }
        }
        File::from_bytes(builder.finish().unwrap()).unwrap()
    }

    fn element_bytes(self) -> Vec<u8> {
        match self {
            Self::ChunkedF64 | Self::ContiguousF64 | Self::ShuffleDeflateF64 => {
                values::noisy_sine_f64(DATASET_ELEMENTS)
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect()
            }
            Self::WideCompound => vec![0; COMPOUND_ELEMENTS * COMPOUND_FIELDS * size_of::<f64>()],
        }
    }

    fn datatype(self) -> Datatype {
        match self {
            Self::ChunkedF64 | Self::ContiguousF64 | Self::ShuffleDeflateF64 => {
                FloatingPointType::f64().into()
            }
            Self::WideCompound => (0..COMPOUND_FIELDS)
                .fold(CompoundTypeBuilder::new(), |builder, index| {
                    builder.f64_field(format!("field_{index}"))
                })
                .build()
                .unwrap()
                .into(),
        }
    }
}

impl WorkloadAxis for DatasetContents {
    const VARIANTS: &'static [Self] = &[
        Self::ChunkedF64,
        Self::ContiguousF64,
        Self::ShuffleDeflateF64,
        Self::WideCompound,
    ];

    fn case_label(self) -> &'static str {
        match self {
            Self::ChunkedF64 => "chunked_f64",
            Self::ContiguousF64 => "contiguous_f64",
            Self::ShuffleDeflateF64 => "shuffle_deflate_f64",
            Self::WideCompound => "wide_compound",
        }
    }
}

const DATASET_COUNT: usize = 60;
const DATASET_ELEMENTS: usize = 200;
const COMPOUND_ELEMENTS: usize = 10;
const COMPOUND_FIELDS: usize = 40;

benchmark_entry_point!(dataset_rereads);

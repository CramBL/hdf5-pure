#![cfg(test)]

use core::hint;
use std::path::Path;

use benchmark_util::{ObjectScale, WorkloadAxis as _, benchmark_case_name, benchmark_entry_point};
use criterion::{Criterion, Throughput};
use hdf5_pure::File;
use test_util::temp;
use test_util::values;
use test_util_hdf5::file_space::FileSpaceConfiguration;

fn file_creation(criterion: &mut Criterion) {
    let path = temp::temp_path("file_creation.h5");
    let dataset_values = values::noisy_sine_f64(DATASET_ELEMENTS);

    let mut group = criterion.benchmark_group("file_creation");
    for &object_scale in ObjectScale::VARIANTS {
        group.throughput(Throughput::Elements(
            u64::try_from(object_scale.object_count()).unwrap(),
        ));
        for &file_space in FileSpaceConfiguration::VARIANTS {
            let case_name = benchmark_case_name!("write", object_scale, file_space);
            let tree = object_scale
                .multi_object_tree(&dataset_values)
                .with_file_space_settings(file_space.settings());
            write_multi_object_file(&path, object_scale, file_space, &dataset_values);
            let file = File::open(&path).unwrap();
            tree.assert_contents(&file, &case_name);
            file.close().unwrap();

            group.bench_function(&case_name, |bencher| {
                bencher.iter(|| {
                    write_multi_object_file(
                        &path,
                        object_scale,
                        file_space,
                        hint::black_box(&dataset_values),
                    );
                });
            });
        }
    }
    group.finish();
}

fn write_multi_object_file(
    path: &Path,
    object_scale: ObjectScale,
    file_space: FileSpaceConfiguration,
    dataset_values: &[f64],
) {
    object_scale
        .multi_object_tree(dataset_values)
        .with_file_space_settings(file_space.settings())
        .build()
        .write(path)
        .unwrap();
}

const DATASET_ELEMENTS: usize = 16;

benchmark_entry_point!(file_creation);

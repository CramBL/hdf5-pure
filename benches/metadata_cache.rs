//! Measures metadata-cache lookup and attribute-read throughput through the public `File` API.
//!
//! File construction, cache priming, and value checks run outside measured work.

use std::hint;
use std::io::Cursor;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use hdf5_pure::{
    AttrValue, File, FileAccessProperties, FileBuilder, MetadataCacheConfig, ReadSeekSource,
};

fn metadata_cache_object_lookups(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("metadata_cache_object_lookups");
    for object_count in [64, 512] {
        let (bytes, paths) = build_lookup_file(object_count);
        let cached = open_cached(bytes.clone());
        let uncached = open_uncached(bytes);

        check_lookups(&cached, &paths);
        let primed = cached.metadata_cache_stats().unwrap();
        assert!(primed.entries() > 0);
        assert!(primed.bytes() > 0);
        assert!(primed.misses() > 0);
        assert_eq!(primed.evictions(), 0);
        assert_eq!(primed.oversize_reads(), 0);

        check_lookups(&cached, &paths);
        let warmed = cached.metadata_cache_stats().unwrap();
        assert_eq!(warmed.entries(), primed.entries());
        assert_eq!(warmed.bytes(), primed.bytes());
        assert!(warmed.hits() > primed.hits());
        assert_eq!(warmed.misses(), primed.misses());
        assert_eq!(warmed.evictions(), 0);
        assert_eq!(warmed.oversize_reads(), 0);

        check_lookups(&uncached, &paths);
        assert_eq!(uncached.metadata_cache_stats(), None);

        group.throughput(Throughput::Elements(u64::try_from(object_count).unwrap()));

        cached.reset_metadata_cache_stats();
        group.bench_function(BenchmarkId::new("cached", object_count), |bench| {
            bench.iter(|| {
                for path in &paths {
                    let dataset = cached.dataset(hint::black_box(path)).unwrap();
                    hint::black_box(dataset.shape().unwrap());
                }
            });
        });
        let after = cached.metadata_cache_stats().unwrap();
        assert_eq!(after.entries(), primed.entries());
        assert_eq!(after.bytes(), primed.bytes());
        assert!(after.hits() > 0);
        assert_eq!(after.misses(), 0);
        assert_eq!(after.evictions(), 0);
        assert_eq!(after.oversize_reads(), 0);

        group.bench_function(BenchmarkId::new("uncached", object_count), |bench| {
            bench.iter(|| {
                for path in &paths {
                    let dataset = uncached.dataset(hint::black_box(path)).unwrap();
                    hint::black_box(dataset.shape().unwrap());
                }
            });
        });
    }
    group.finish();
}

fn metadata_cache_attribute_reads(criterion: &mut Criterion) {
    const DATASETS: usize = 64;
    let mut group = criterion.benchmark_group("metadata_cache_attribute_reads");
    group.throughput(Throughput::Elements(u64::try_from(DATASETS).unwrap()));
    for payload_len in [64, 1_024, 16_384] {
        let (bytes, paths) = build_attribute_file(DATASETS, payload_len);
        let cached = open_cached(bytes);
        let expected = AttrValue::U8Array(vec![7u8; payload_len]);

        for path in &paths {
            let attrs = cached.dataset(path).unwrap().attrs().unwrap();
            assert_eq!(attrs.get("payload"), Some(&expected));
        }
        let primed = cached.metadata_cache_stats().unwrap();
        assert!(primed.entries() > 0);
        assert!(primed.bytes() > 0);
        assert!(primed.misses() > 0);
        assert_eq!(primed.evictions(), 0);
        assert_eq!(primed.oversize_reads(), 0);

        for path in &paths {
            let attrs = cached.dataset(path).unwrap().attrs().unwrap();
            assert_eq!(attrs.get("payload"), Some(&expected));
        }
        let warmed = cached.metadata_cache_stats().unwrap();
        assert_eq!(warmed.entries(), primed.entries());
        assert_eq!(warmed.bytes(), primed.bytes());
        assert!(warmed.hits() > primed.hits());
        assert_eq!(warmed.misses(), primed.misses());
        assert_eq!(warmed.evictions(), 0);
        assert_eq!(warmed.oversize_reads(), 0);

        cached.reset_metadata_cache_stats();
        group.bench_function(BenchmarkId::from_parameter(payload_len), |bench| {
            bench.iter(|| {
                for path in &paths {
                    let dataset = cached.dataset(hint::black_box(path)).unwrap();
                    hint::black_box(dataset.attrs().unwrap());
                }
            });
        });
        let after = cached.metadata_cache_stats().unwrap();
        assert_eq!(after.entries(), primed.entries());
        assert_eq!(after.bytes(), primed.bytes());
        assert!(after.hits() > 0);
        assert_eq!(after.misses(), 0);
        assert_eq!(after.evictions(), 0);
        assert_eq!(after.oversize_reads(), 0);
    }
    group.finish();
}

fn build_lookup_file(object_count: usize) -> (Vec<u8>, Vec<String>) {
    let mut builder = FileBuilder::new();
    let mut paths = Vec::with_capacity(object_count);
    for index in 0..object_count {
        let name = format!("dataset_{index:04}");
        let value = u64::try_from(index).unwrap();
        builder
            .create_dataset(&name)
            .with_u64_data(&[value])
            .set_attr("index", AttrValue::U64(value));
        paths.push(name);
    }
    (builder.finish().unwrap(), paths)
}

fn build_attribute_file(dataset_count: usize, payload_len: usize) -> (Vec<u8>, Vec<String>) {
    let payload = vec![7u8; payload_len];
    let mut builder = FileBuilder::new();
    let mut paths = Vec::with_capacity(dataset_count);
    for index in 0..dataset_count {
        let name = format!("dataset_{index:04}");
        builder
            .create_dataset(&name)
            .with_u64_data(&[u64::try_from(index).unwrap()])
            .set_attr("payload", AttrValue::U8Array(payload.clone()));
        paths.push(name);
    }
    (builder.finish().unwrap(), paths)
}

fn open_cached(bytes: Vec<u8>) -> File {
    let budget = bytes.len() * 2;
    let config = MetadataCacheConfig::new(budget).with_max_entry_bytes(budget);
    let source = ReadSeekSource::new(Cursor::new(bytes)).unwrap();
    File::from_source_with_options(
        source,
        FileAccessProperties::new().with_metadata_cache(config),
    )
    .unwrap()
}

fn open_uncached(bytes: Vec<u8>) -> File {
    let source = ReadSeekSource::new(Cursor::new(bytes)).unwrap();
    File::from_source(source).unwrap()
}

fn check_lookups(file: &File, paths: &[String]) {
    for path in paths {
        let dataset = file.dataset(path).unwrap();
        assert_eq!(dataset.shape().unwrap(), [1]);
    }
}

criterion_group!(
    benches,
    metadata_cache_object_lookups,
    metadata_cache_attribute_reads
);
criterion_main!(benches);

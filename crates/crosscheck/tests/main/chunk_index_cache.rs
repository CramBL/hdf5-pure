#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::ChunkCacheConfig;
use hdf5_pure::ChunkIndex;
use hdf5_pure::DatasetAccessProperties;
use hdf5_pure::Hyperslab;
use hdf5_pure::{AttrValue, File, FileAccessProperties, MetadataCacheConfig, ReadSeekSource};
use libhdf5::Extent;
use libhdf5::dataset::AllocTime;
use libhdf5::file::LibraryVersion;
use ndarray::{ArrayD, IxDyn};
use rstest::rstest;
use test_util_hdf5::file;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::region;

#[rstest]
fn reads_with_and_without_a_retained_index_match_libhdf5(
    #[values(
        ChunkIndex::BTreeV1,
        ChunkIndex::BTreeV2,
        ChunkIndex::ExtensibleArray,
        ChunkIndex::FixedArray,
        ChunkIndex::Implicit,
        ChunkIndex::SingleChunk
    )]
    index: ChunkIndex,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(false, true)] index_cache: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("indexed.h5");
    libhdf5_create(&path, index);
    let whole = values();
    let window = libhdf5::File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read_slice::<u32, _, IxDyn>(region::selection(&WINDOW_START, &WINDOW_COUNT))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    let file = backend.open(&path).unwrap();
    let dataset = file
        .dataset_with_options(
            "d",
            DatasetAccessProperties::new()
                .with_chunk_cache(ChunkCacheConfig::disabled().with_index_cache(index_cache)),
        )
        .unwrap();
    assert_eq!(dataset.chunk_index().unwrap(), Some(index));
    let start = WINDOW_START.map(|start| start as u64);
    let count = WINDOW_COUNT.map(|count| count as u64);
    let window_bytes: Vec<_> = window
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let whole_bytes: Vec<_> = whole.iter().flat_map(|value| value.to_ne_bytes()).collect();
    let read = || {
        assert_eq!(dataset.read_raw().unwrap(), whole_bytes);
        assert_eq!(dataset.read::<u32>().unwrap(), whole);
        let region = Hyperslab::starting_at(&start).with_count(&count);
        assert_eq!(dataset.read_raw_region(region).unwrap(), window_bytes);
        assert_eq!(dataset.read_region::<u32>(region).unwrap(), window);
    };

    read();
    read();

    assert_eq!(dataset.chunk_cache_stats().index_loaded(), index_cache);
}

#[rstest]
#[case::streaming_zero(0, false)]
#[case::streaming_userblock(512, false)]
#[case::source_zero(0, true)]
#[case::source_userblock(512, true)]
fn shared_metadata_reads_preserve_native_values_and_userblock_coordinates(
    #[case] userblock: u64,
    #[case] custom_source: bool,
) {
    let path = test_util::temp::temp_path("shared-metadata.h5");
    let expected: Vec<i32> = (0..96).collect();
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|properties| {
                properties.libver_bounds(LibraryVersion::V110, LibraryVersion::latest())
            })
            .with_fcpl(|properties| properties.userblock(userblock))
            .create(&path)
            .unwrap();
        let group = file.create_group("measurements").unwrap();
        let dataset = group
            .new_dataset::<i32>()
            .shape([96])
            .chunk([8])
            .create("values")
            .unwrap();
        dataset.write_raw(&expected).unwrap();
        dataset
            .new_attr::<i32>()
            .shape([2])
            .create("bounds")
            .unwrap()
            .write_raw(&[0, 95])
            .unwrap();
        assert_eq!(dataset.read_raw::<i32>().unwrap(), expected);
        drop(dataset);
        drop(group);
        file.close().unwrap();
    }
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1_048_576));
    let file = if custom_source {
        File::from_source_with_options(
            ReadSeekSource::new(std::fs::File::open(&path).unwrap()).unwrap(),
            properties,
        )
    } else {
        File::open_with_options(&path, properties)
    }
    .unwrap();
    assert_eq!(file.superblock().base_address().get(), userblock);
    let dataset = file
        .dataset_with_options(
            "measurements/values",
            DatasetAccessProperties::new()
                .with_chunk_cache(ChunkCacheConfig::disabled().with_index_cache(false)),
        )
        .unwrap();
    assert_eq!(dataset.chunk_index().unwrap(), Some(ChunkIndex::FixedArray));
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![8]));
    assert_eq!(dataset.shape().unwrap(), vec![96]);
    assert_eq!(
        dataset.attrs().unwrap().get("bounds"),
        Some(&AttrValue::I32Array(vec![0, 95]))
    );
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(
        dataset.read_region::<i32>((11..28,)).unwrap(),
        expected[11..28]
    );
    let populated = file.metadata_cache_stats().unwrap();
    assert!(populated.entries() > 0);
    assert!(populated.misses() > 0);
    assert_eq!(populated.evictions(), 0);
    file.reset_metadata_cache_stats();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(
        dataset.read_region::<i32>((11..28,)).unwrap(),
        expected[11..28]
    );
    let warm = file.metadata_cache_stats().unwrap();
    assert!(warm.hits() > 0);
    assert_eq!(
        (warm.misses(), warm.evictions(), warm.invalidations()),
        (0, 0, 0)
    );
    assert_eq!(warm.bytes(), populated.bytes());
    assert!(!dataset.chunk_cache_stats().index_loaded());
    drop(dataset);
    file.close().unwrap();
}

#[rstest]
#[case::rank_1(
    &[35],
    &[3],
    &[
        (&[33][..], &[2][..]),
        (&[34][..], &[1][..]),
        (&[14][..], &[1][..]),
        (&[5][..], &[15][..]),
        (&[0][..], &[35][..]),
    ],
)]
#[case::rank_2(
    &[13, 14],
    &[2, 3],
    &[
        (&[12, 12][..], &[1, 2][..]),
        (&[12, 13][..], &[1, 1][..]),
        (&[5, 4][..], &[3, 5][..]),
        (&[2, 6][..], &[2, 3][..]),
        (&[0, 0][..], &[13, 14][..]),
    ],
)]
#[case::rank_3(
    &[7, 7, 7],
    &[2, 2, 2],
    &[
        (&[6, 6, 6][..], &[1, 1, 1][..]),
        (&[1, 2, 1][..], &[4, 4, 3][..]),
        (&[4, 0, 2][..], &[2, 2, 2][..]),
        (&[0, 0, 0][..], &[7, 7, 7][..]),
    ],
)]
fn multi_level_v1_btree_region_reads_match_libhdf5_with_and_without_index_cache(
    #[case] shape: &[usize],
    #[case] chunk: &[usize],
    #[case] queries: &[(&[usize], &[usize])],
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("multi-level-v1.h5");
    let expected = create_sparse_multi_level_v1_dataset(&path, shape, chunk, queries);

    let file = backend.open(&path).unwrap();
    let uncached = file
        .dataset_with_options(
            "d",
            DatasetAccessProperties::new()
                .with_chunk_cache(ChunkCacheConfig::disabled().with_index_cache(false)),
        )
        .unwrap();
    let cached = file
        .dataset_with_options(
            "d",
            DatasetAccessProperties::new()
                .with_chunk_cache(ChunkCacheConfig::disabled().with_index_cache(true)),
        )
        .unwrap();
    assert_eq!(uncached.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));
    assert_eq!(cached.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));

    for ((start, count), expected_values) in queries.iter().zip(&expected) {
        let start_u64: Vec<u64> = start.iter().map(|&v| v as u64).collect();
        let count_u64: Vec<u64> = count.iter().map(|&v| v as u64).collect();
        let region = Hyperslab::starting_at(&start_u64).with_count(&count_u64);
        assert_eq!(
            uncached.read_region::<u32>(region).unwrap(),
            *expected_values,
            "uncached mismatch for start={start:?}, count={count:?}"
        );
        assert_eq!(
            cached.read_region::<u32>(region).unwrap(),
            *expected_values,
            "cached mismatch for start={start:?}, count={count:?}"
        );
    }
    assert!(!uncached.chunk_cache_stats().index_loaded());
    assert!(cached.chunk_cache_stats().index_loaded());

    drop(uncached);
    drop(cached);
    file.close().unwrap();
}

fn create_sparse_multi_level_v1_dataset(
    path: &Path,
    shape: &[usize],
    chunk: &[usize],
    queries: &[(&[usize], &[usize])],
) -> Vec<Vec<u32>> {
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::Earliest, LibraryVersion::V18)
        })
        .with_fcpl(|properties| properties.istore_k(1))
        .create(path)
        .unwrap();
    let dataset = file
        .new_dataset::<u32>()
        .shape(shape)
        .chunk(chunk)
        .alloc_time(Some(AllocTime::Incr))
        .fill_value(0xDEAD_BEEFu32)
        .create("d")
        .unwrap();

    let chunk_counts: Vec<usize> = shape
        .iter()
        .zip(chunk)
        .map(|(&s, &c)| s.div_ceil(c))
        .collect();
    let total_chunks: usize = chunk_counts.iter().product();
    let mut chunk_indices: Vec<usize> = (0..total_chunks)
        .filter(|&ordinal| ordinal == total_chunks - 1 || ordinal % 3 != 1)
        .collect();
    chunk_indices.sort_by_key(|&ordinal| (ordinal * 7 + 3) % total_chunks);

    for ordinal in chunk_indices {
        let mut remaining = ordinal;
        let mut start = vec![0usize; shape.len()];
        let mut count = vec![0usize; shape.len()];
        for axis in (0..shape.len()).rev() {
            let coord = remaining % chunk_counts[axis];
            remaining /= chunk_counts[axis];
            let origin = coord * chunk[axis];
            start[axis] = origin;
            count[axis] = chunk[axis].min(shape[axis] - origin);
        }
        let len: usize = count.iter().product();
        let data: Vec<u32> = (0..len)
            .map(|i| u32::try_from(ordinal * 1000 + i + 1).unwrap())
            .collect();
        let array = ArrayD::from_shape_vec(IxDyn(&count), data).unwrap();
        dataset
            .write_slice(&array, region::selection(&start, &count))
            .unwrap();
    }

    let expected: Vec<Vec<u32>> = queries
        .iter()
        .map(|(start, count)| {
            dataset
                .read_slice::<u32, _, IxDyn>(region::selection(start, count))
                .unwrap()
                .into_raw_vec_and_offset()
                .0
        })
        .collect();
    drop(dataset);
    file.close().unwrap();
    expected
}

fn libhdf5_create(path: &Path, index: ChunkIndex) {
    let file = match index {
        ChunkIndex::BTreeV1 => file::libhdf5_create_earliest(path),
        _ => file::libhdf5_create_v110(path),
    };
    let builder = file.new_dataset::<u32>();
    let builder = match index {
        ChunkIndex::BTreeV2 => builder.chunk(CHUNK).shape(vec![
            Extent::new(SHAPE[0], None),
            Extent::new(SHAPE[1], None),
        ]),
        ChunkIndex::ExtensibleArray => builder.chunk(CHUNK).shape(vec![
            Extent::new(SHAPE[0], None),
            Extent::new(SHAPE[1], Some(SHAPE[1])),
        ]),
        ChunkIndex::Implicit => builder
            .chunk(CHUNK)
            .alloc_time(Some(AllocTime::Early))
            .shape(SHAPE),
        ChunkIndex::SingleChunk => builder.chunk(SHAPE).shape(SHAPE),
        _ => builder.chunk(CHUNK).shape(SHAPE),
    };
    let dataset = builder.create("d").unwrap();
    dataset.write_raw(&values()).unwrap();
    drop(dataset);
    file.close().unwrap();
}

fn values() -> Vec<u32> {
    (0..u32::try_from(SHAPE[0] * SHAPE[1]).unwrap()).collect()
}

const SHAPE: [usize; 2] = [10, 9];

const CHUNK: [usize; 2] = [3, 4];

const WINDOW_START: [usize; 2] = [2, 3];

const WINDOW_COUNT: [usize; 2] = [6, 6];

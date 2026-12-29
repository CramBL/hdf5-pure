use core::panic::AssertUnwindSafe;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::panic;
use std::sync::Mutex;

use ::test_util;
use hdf5_pure_format::__private::ChunkIndexLayout;
use rstest::rstest;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::object_header::{Message, MessageType as WireMessageType};
use test_util::superblock::v2::Superblock as WireSuperblock;
use test_util::temp;
use test_util::widths::Widths;
use test_util_hdf5::dataset::Unlimited;
use test_util_io::{CountingSource as SharedCountingSource, MemorySource, SharedSource};

use super::super::*;
use super::read_counts;
use crate::FileBuilder;
use crate::source::BytesSource;

#[rstest]
#[case::no_retention(ChunkCacheConfig::disabled())]
#[case::index_only(ChunkCacheConfig::disabled().with_index_cache(true))]
#[case::payload_only(ChunkCacheConfig::new().with_index_cache(false))]
#[case::all_retained(ChunkCacheConfig::new())]
fn typed_sweeps_load_the_index_once_and_respect_cache_retention(#[case] config: ChunkCacheConfig) {
    let n = 3 * 131_072 + 5;
    let edge = 128;
    let (bytes, expected) = chunked_f64_file(n, edge);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let counts = ReadCounts {
        requests: Some(Arc::clone(&requests)),
        ..ReadCounts::default()
    };
    let file = counting_streaming_file(
        bytes,
        &counts,
        FileAccessProperties::new()
            .with_chunk_cache(config)
            .with_metadata_cache(MetadataCacheConfig::disabled()),
    );
    let dataset = file.dataset("d").unwrap();
    let layout = dataset.data_layout().unwrap();
    let dataspace = dataset.dataspace().unwrap();
    let rows = typed_window_rows(&layout, &dataspace, NonZeroUsize::new(8).unwrap())
        .unwrap()
        .get();
    assert!(rows < n as u64);
    let DataLayout::Chunked {
        index: ChunkIndexLayout::FixedArray {
            address: Some(index),
        },
        ..
    } = layout
    else {
        panic!("the fixture requires a stored fixed-array index");
    };
    let index = file.resolve_address(index).unwrap().get();
    let index_reads = || {
        let reads = core::mem::take(&mut *requests.lock().unwrap());
        reads
            .into_iter()
            .filter(|&(address, len)| address <= index && index - address < len as u64)
            .count()
    };
    assert_eq!(index_reads(), 0);
    let chunks = n.div_ceil(edge as usize) as u64;

    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(index_reads(), 1);
    let stats = dataset.chunk_cache_stats();
    assert_eq!(stats.index_loaded(), config.index_cache_enabled());
    assert_eq!(stats.lookups(), chunks);
    assert_eq!(stats.cached_chunks() != 0, config.max_slots() != 0);

    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(index_reads(), usize::from(!config.index_cache_enabled()));
    let stats = dataset.chunk_cache_stats();
    assert_eq!(stats.index_loaded(), config.index_cache_enabled());
    assert_eq!(stats.lookups(), 2 * chunks);
    assert_eq!(stats.cached_chunks() != 0, config.max_slots() != 0);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SweepOpen {
    InMemory,
    Positioned,
    ReadWrite,
    ReadWriteUserblock,
}

#[rstest]
#[case::in_memory(SweepOpen::InMemory)]
#[case::positioned(SweepOpen::Positioned)]
#[case::read_write_userblock(SweepOpen::ReadWriteUserblock)]
#[case::read_write(SweepOpen::ReadWrite)]
fn typed_sweeps_preserve_backend_address_framing(#[case] open: SweepOpen) {
    let path = temp::temp_path("sweep.h5");
    let n = 131_077;
    let expected: Vec<f64> = (0..n).map(f64::from).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<f64>(&expected)
        .with_shape(&[n as u64])
        .with_chunks(&[128]);
    if open != SweepOpen::ReadWrite {
        builder.with_userblock(UserblockSize::try_from(512).unwrap());
    }
    builder.write(&path).unwrap();
    let options = FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled());
    let file = match open {
        SweepOpen::InMemory => {
            File::from_bytes_with_options(std::fs::read(&path).unwrap(), options).unwrap()
        }
        SweepOpen::Positioned => File::open_with_options(&path, options).unwrap(),
        SweepOpen::ReadWrite | SweepOpen::ReadWriteUserblock => {
            File::open_rw_with_options(&path, options).unwrap()
        }
    };
    assert_eq!(file.dataset("d").unwrap().read::<f64>().unwrap(), expected);
    file.close().unwrap();
}

/// Builds an in-memory dataset of 256 [`i32`] values in 32-element chunks.
fn chunked_file_bytes() -> Vec<u8> {
    let data: Vec<i32> = (0..256).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("chunked")
        .with_data::<i32>(&data)
        .with_shape(&[256])
        .with_chunks(&[32]);
    b.finish().unwrap()
}

// The DAPL override must drive the *live* `ChunkCache`, not merely the value
// reported by `chunk_cache_config()`. These assertions reach the crate's
// `#[cfg(test)]` cache introspection (unavailable to integration tests), so
// they fail if the resolved config ever stops flowing into the real cache.

#[test]
fn enabled_override_populates_live_cache_over_disabled_file_default() {
    let file = File::from_bytes_with_options(
        chunked_file_bytes(),
        FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled()),
    )
    .unwrap();

    let ds = file
        .dataset_with_options(
            "chunked",
            DatasetAccessProperties::new().with_chunk_cache(ChunkCacheConfig::new()),
        )
        .unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), (0..256).collect::<Vec<i32>>());

    assert!(ds.chunk_cache_stats().index_loaded());
    assert!(ds.chunk_cache_stats().cached_chunks() > 0);
}

#[test]
fn disabled_override_suppresses_live_cache_over_enabled_file_default() {
    let file = File::from_bytes_with_options(
        chunked_file_bytes(),
        FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::new()),
    )
    .unwrap();

    let ds = file
        .dataset_with_options(
            "chunked",
            DatasetAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled()),
        )
        .unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), (0..256).collect::<Vec<i32>>());

    assert!(!ds.chunk_cache_stats().index_loaded());
    assert_eq!(ds.chunk_cache_stats().cached_chunks(), 0);
}

// -----------------------------------------------------------------------
// Coalesced chunk reads
// -----------------------------------------------------------------------

type ReadRequests = Arc<Mutex<Vec<(u64, usize)>>>;

/// A [`Source`] with counters for read calls and requested byte lengths.
struct CountingSource {
    bytes: Vec<u8>,
    reads: Arc<AtomicUsize>,
    bytes_read: Arc<AtomicUsize>,
    requests: Option<ReadRequests>,
}

impl Source for CountingSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(buf.len(), Ordering::Relaxed);
        if let Some(requests) = &self.requests {
            requests.lock().unwrap().push((offset, buf.len()));
        }
        BytesSource::new(&self.bytes).read_at(offset, buf)
    }
}

/// Counters for one measured read.
#[derive(Default)]
struct ReadCounts {
    reads: Arc<AtomicUsize>,
    bytes: Arc<AtomicUsize>,
    requests: Option<ReadRequests>,
}

/// Builds a streaming [`File`] over `bytes` with shared read counters.
fn counting_streaming_file(
    bytes: Vec<u8>,
    counts: &ReadCounts,
    access: FileAccessProperties,
) -> File {
    File::from_source_with_options(
        CountingSource {
            bytes,
            reads: Arc::clone(&counts.reads),
            bytes_read: Arc::clone(&counts.bytes),
            requests: counts.requests.clone(),
        },
        access,
    )
    .expect("open from source")
}

/// Builds file bytes and sequential values for an `n`-element [`f64`] dataset.
fn chunked_f64_file(n: usize, chunk: u64) -> (Vec<u8>, Vec<f64>) {
    let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<f64>(&data)
        .with_shape(&[n as u64])
        .with_chunks(&[chunk]);
    (builder.finish().expect("write file"), data)
}

// The dataset has 1,024 adjacent single-row chunks.
#[test]
fn a_streaming_read_coalesces_a_run_of_small_chunks() {
    let n = 1024usize;
    let (bytes, data) = chunked_f64_file(n, 1);
    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();

    let mut got = Vec::new();
    let (reads, _) = read_counts::measure_counted_reads(&counts, || {
        got = file.dataset("d").unwrap().read::<f64>().unwrap();
    });
    assert_eq!(got, data, "the coalesced read must return the same values");

    assert!(
        reads < n / 8,
        "expected the {n} chunks to be coalesced into few reads, got {reads}"
    );
}

#[rstest]
#[case::one_chunk(12_001, 1, 32)]
#[case::crosses_chunks(12_003, 2, 64)]
#[case::partial_edge(16_384, 2, 32)]
fn a_warm_window_reads_only_its_overlapping_chunks(
    #[case] start: usize,
    #[case] rows: usize,
    #[case] bytes_needed: usize,
) {
    let (bytes, data) = chunked_f64_file(16_384 + 2, 4);
    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(
        counts.clone(),
        FileAccessProperties::new()
            .with_chunk_cache(ChunkCacheConfig::disabled().with_index_cache(true))
            .with_metadata_cache(MetadataCacheConfig::disabled()),
    )
    .unwrap();
    let dataset = file.dataset("d").unwrap();
    let read = || {
        dataset
            .read_rows::<f64>(start as u64..(start + rows) as u64)
            .unwrap()
    };
    let expected = &data[start..start + rows];
    let bounds = || read_counts::measure_counted_reads(&counts, || assert_eq!(read(), expected));

    // Both reads return the same small window. The first fetches its index.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let ((cold_calls, cold_bytes), cold) =
        test_util::allocation::measure(&format!("chunk_window_cold_{start}_{rows}"), bounds);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (cold_calls, cold_bytes) = bounds();
    assert!(dataset.chunk_cache_stats().index_loaded());
    assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 0);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let ((warm_calls, warm_bytes), warm) =
        test_util::allocation::measure(&format!("chunk_window_warm_{start}_{rows}"), bounds);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (warm_calls, warm_bytes) = bounds();
    assert!(cold_calls > warm_calls, "{cold_calls} vs {warm_calls}");
    assert!(cold_bytes > 16 * 1024, "{cold_bytes}");
    assert!((1..=2).contains(&warm_calls), "{warm_calls}");
    assert_eq!(warm_bytes, bytes_needed);
    eprintln!(
        "{start}+{rows} rows: cold {cold_calls} requests for {cold_bytes} bytes, \
         warm {warm_calls} requests for {warm_bytes} bytes"
    );

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        assert!(cold.bytes > 128 * 1024, "{cold}");
        assert!(warm.blocks <= 32, "{warm}");
        assert!(warm.bytes <= 4 * 1024, "{warm}");
        assert!(warm.peak_bytes <= 2 * 1024, "{warm}");
        assert!(warm.live_bytes <= 1024, "{warm}");
    }
}

/// The second read, through the retained index, fetches at most the dataset's bytes.
#[test]
fn a_second_whole_read_costs_what_the_first_did() {
    // 512 KiB of f64 in 1 KiB chunks: more than one 256 KiB span, so an
    // unordered walk has somewhere to thrash between.
    let n = 64 * 1024usize;
    let dataset_bytes = n * 8;
    let (bytes, data) = chunked_f64_file(n, 128);
    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();
    let ds = file.dataset("d").unwrap();

    read_counts::measure_counted_reads(&counts, || assert_eq!(ds.read::<f64>().unwrap(), data));
    let (_, second) =
        read_counts::measure_counted_reads(&counts, || assert_eq!(ds.read::<f64>().unwrap(), data));

    assert!(
        second <= dataset_bytes,
        "the second read fetched {second} bytes of a {dataset_bytes}-byte dataset"
    );
}

/// The loop, through the retained index, fetches at most twice the dataset's bytes.
#[test]
fn a_window_loop_costs_the_dataset_once() {
    // Read 2 MiB in 512 KiB windows across 1 KiB chunks.
    let rows = 256 * 1024usize;
    let dataset_bytes = rows * 8;
    let (bytes, data) = chunked_f64_file(rows, 128);
    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();
    let ds = file.dataset("d").unwrap();

    let window = 64 * 1024;
    let (_, total) = read_counts::measure_counted_reads(&counts, || {
        for lo in (0..rows).step_by(window) {
            let got = ds
                .read_rows::<f64>(lo as u64..(lo + window) as u64)
                .unwrap();
            assert_eq!(got, data[lo..lo + window]);
        }
    });

    assert!(
        total <= 2 * dataset_bytes,
        "a window loop over a {dataset_bytes}-byte dataset read {total} bytes"
    );
}

// The cache can retain every chunk across both reads.
#[test]
fn a_warm_chunk_cache_is_not_re_fetched() {
    // 32 KiB of f64 in 32 chunks of 1 KiB, laid end to end.
    let n = 4096usize;
    let chunk_bytes = 1024usize;
    let (bytes, data) = chunked_f64_file(n, 128);
    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(
        counts.clone(),
        FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::new().with_max_slots(64)),
    )
    .unwrap();
    let ds = file.dataset("d").unwrap();

    // Warm the second half of the dataset: chunks 16..31.
    assert_eq!(ds.read_rows::<f64>(2048..4096).unwrap(), data[2048..]);
    assert_eq!(
        ds.chunk_cache_stats().cached_chunks(),
        16,
        "the window's own chunks stay cached"
    );

    let (_, second) =
        read_counts::measure_counted_reads(&counts, || assert_eq!(ds.read::<f64>().unwrap(), data));
    assert_eq!(
        second,
        16 * chunk_bytes,
        "only the cold half was needed; a span over the whole dataset would \
         have fetched {} bytes",
        32 * chunk_bytes
    );
}

#[test]
fn streaming_cached_whole_reads_issue_zero_source_reads_on_complete_hit() {
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    let bytes = builder.finish().unwrap();

    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();
    let dataset = file.dataset("chunks").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    dataset.reset_chunk_cache_stats();

    let (decoded_calls, decoded_bytes) = read_counts::measure_counted_reads(&counts, || {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
    });
    assert_eq!((decoded_calls, decoded_bytes), (0, 0));
    assert_eq!(dataset.chunk_cache_stats().hits(), 3);
    assert_eq!(dataset.chunk_cache_stats().misses(), 0);

    let (raw_calls, raw_bytes) = read_counts::measure_counted_reads(&counts, || {
        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
    });
    assert_eq!((raw_calls, raw_bytes), (0, 0));
    assert_eq!(dataset.chunk_cache_stats().hits(), 6);
    assert_eq!(dataset.chunk_cache_stats().misses(), 0);
}

#[test]
fn filesystem_open_cached_whole_reads_skip_backend_lock_through_weak_close_until_strong_close() {
    let path = temp::temp_path("fs-open-cached-whole-reads.h5");
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    builder.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("chunks").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let warm_stats = dataset.chunk_cache_stats();
    assert_eq!(warm_stats.hits(), 0);
    assert_eq!(warm_stats.misses(), 3);
    assert_eq!(warm_stats.cached_chunks(), 3);
    dataset.reset_chunk_cache_stats();

    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        let after_decoded = dataset.chunk_cache_stats();
        assert_eq!(after_decoded.hits(), 3);
        assert_eq!(after_decoded.misses(), 0);
        assert_eq!(after_decoded.evictions(), 0);
        assert_eq!(after_decoded.rejections(), 0);

        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
        let after_raw = dataset.chunk_cache_stats();
        assert_eq!(after_raw.hits(), 6);
        assert_eq!(after_raw.misses(), 0);
        assert_eq!(after_raw.evictions(), 0);
        assert_eq!(after_raw.rejections(), 0);
    });

    file.clone().close_weak().unwrap();
    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
    });
    assert_eq!(dataset.chunk_cache_stats().hits(), 12);

    file.close().unwrap();
    let decoded_err = dataset.read::<i32>().unwrap_err();
    assert!(matches!(decoded_err, Error::FileClosed), "{decoded_err:?}");
    let raw_err = dataset.read_raw().unwrap_err();
    assert!(matches!(raw_err, Error::FileClosed), "{raw_err:?}");
    assert_eq!(dataset.chunk_cache_stats().hits(), 12);
    drop(dataset);
}

#[test]
fn row_band_window_read_skips_whole_cache_fast_path_when_all_chunks_are_cached() {
    let n = 131_072 + 128;
    let (bytes, expected) = chunked_f64_file(n, 4096);
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let file = File::from_bytes_with_options(
        bytes,
        FileAccessProperties::new().with_chunk_cache(
            ChunkCacheConfig::new()
                .with_max_bytes(2 * 1024 * 1024)
                .with_max_slots(64),
        ),
    )
    .unwrap();
    let dataset = file.dataset("d").unwrap();
    let chunk_count = n.div_ceil(4096) as u64;

    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(
        dataset.chunk_cache_stats().cached_chunks() as u64,
        chunk_count
    );
    dataset.reset_chunk_cache_stats();

    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
        assert_reentrant_backend_panic(|| dataset.read::<f64>());
    });
    assert_eq!(dataset.chunk_cache_stats().hits(), chunk_count);
    assert_eq!(dataset.chunk_cache_stats().misses(), 0);

    dataset.reset_chunk_cache_stats();
    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(dataset.chunk_cache_stats().hits(), chunk_count);
    assert_eq!(dataset.chunk_cache_stats().misses(), 0);
}

#[test]
fn warm_edit_and_swmr_chunked_reads_bypass_fast_path_and_invalidate_on_updates() {
    let path = temp::temp_path("edit-swmr-warm-invalidation.h5");
    let initial: Vec<i32> = (0..8).collect();
    let appended: Vec<i32> = (8..12).collect();
    let combined: Vec<i32> = (0..12).collect();
    let combined_raw: Vec<u8> = combined.iter().flat_map(|v| v.to_le_bytes()).collect();
    Unlimited::new("values", &initial, 4).pure_create(&path);

    let rw = File::open_rw(&path).unwrap();
    let rw_reader = rw.dataset("values").unwrap();
    assert_eq!(rw_reader.read::<i32>().unwrap(), initial);
    assert_eq!(rw_reader.chunk_cache_stats().cached_chunks(), 2);
    rw.inner.backend.write_with(|_| {
        assert_reentrant_backend_panic(|| rw_reader.read::<i32>());
        assert_reentrant_backend_panic(|| rw_reader.read_raw());
    });

    rw.dataset("values").unwrap().append(&appended).unwrap();
    assert_eq!(rw_reader.read::<i32>().unwrap(), combined);
    assert_eq!(rw_reader.read_raw().unwrap(), combined_raw);
    assert_eq!(rw_reader.chunk_cache_stats().invalidations(), 2);
    drop(rw_reader);
    rw.close().unwrap();

    let swmr_path = temp::temp_path("swmr-warm-invalidation.h5");
    Unlimited::new("values", &initial, 4).pure_create(&swmr_path);
    let mut swmr_reader = File::open_swmr(&swmr_path).unwrap();
    let swmr_dataset = swmr_reader.dataset("values").unwrap();
    assert_eq!(swmr_dataset.read::<i32>().unwrap(), initial);
    assert_eq!(swmr_dataset.chunk_cache_stats().cached_chunks(), 2);
    swmr_reader.inner.backend.write_with(|_| {
        assert_reentrant_backend_panic(|| swmr_dataset.read::<i32>());
        assert_reentrant_backend_panic(|| swmr_dataset.read_raw());
    });
    drop(swmr_dataset);

    let swmr_writer = File::open_swmr_writer(&swmr_path).unwrap();
    swmr_writer
        .dataset("values")
        .unwrap()
        .append(&appended)
        .unwrap();
    swmr_writer.close().unwrap();

    swmr_reader.refresh().unwrap();
    let refreshed_dataset = swmr_reader.dataset("values").unwrap();
    assert_eq!(refreshed_dataset.read::<i32>().unwrap(), combined);
    assert_eq!(refreshed_dataset.read_raw().unwrap(), combined_raw);
    drop(refreshed_dataset);
    swmr_reader.close().unwrap();
}

#[rstest]
#[case::disabled(ChunkCacheConfig::disabled())]
#[case::index_disabled(ChunkCacheConfig::new().with_index_cache(false))]
#[case::zero_max_bytes(ChunkCacheConfig::new().with_max_bytes(0))]
#[case::zero_max_slots(ChunkCacheConfig::new().with_max_slots(0))]
fn immutable_read_only_disabled_chunk_cache_configs_acquire_backend_lock(
    #[case] cache: ChunkCacheConfig,
    #[values(ImmutableOpen::Bytes, ImmutableOpen::SourceUncached)] open: ImmutableOpen,
) {
    let expected: Vec<i32> = (0..12).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    let image = builder.finish().unwrap();
    let properties = FileAccessProperties::new().with_chunk_cache(cache);
    let file = match open {
        ImmutableOpen::Bytes => File::from_bytes_with_options(image, properties).unwrap(),
        ImmutableOpen::SourceUncached => {
            File::from_source_with_options(BytesSource::new(image), properties).unwrap()
        }
    };
    let dataset = file.dataset("chunks").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(
        dataset.chunk_cache_stats().cached_chunks() == 3,
        cache.max_bytes() > 0 && cache.max_slots() > 0
    );

    file.inner.backend.write_with(|_| {
        assert_reentrant_backend_panic(|| dataset.read::<i32>());
        assert_reentrant_backend_panic(|| dataset.read_raw());
    });
}

#[rstest]
#[case::bytes(ImmutableOpen::Bytes)]
#[case::source_uncached(ImmutableOpen::SourceUncached)]
fn immutable_read_only_compact_fallback_acquires_backend_lock_and_rejects_strong_close(
    #[case] open: ImmutableOpen,
) {
    let expected: Vec<f64> = vec![1.5, 2.5, 3.5, 4.5];
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let image = Image::starting_with(&vec![0; WireSuperblock::new(Widths::EIGHT).build().len()])
        .build_with_dataset(
            "values",
            [
                Message::new(
                    WireMessageType::DATASPACE,
                    &dataspace::VersionTwo::simple(Widths::EIGHT, &[4], None).build(),
                ),
                Message::new(WireMessageType::DATATYPE, &datatype::f64_le()),
                Message::new(
                    WireMessageType::DATA_LAYOUT,
                    &data_layout::compact(&expected_raw),
                ),
            ],
        );
    let file = match open {
        ImmutableOpen::Bytes => File::from_bytes(image).unwrap(),
        ImmutableOpen::SourceUncached => File::from_source(BytesSource::new(image)).unwrap(),
    };
    let dataset = file.dataset("values").unwrap();
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Compact {
            size: expected_raw.len() as u64,
        }
    );

    assert_immutable_fallback_reads_and_strong_close(file, &dataset, &expected, &expected_raw);
}

#[rstest]
#[case::bytes(ImmutableOpen::Bytes)]
#[case::source_uncached(ImmutableOpen::SourceUncached)]
fn immutable_read_only_contiguous_fallback_acquires_backend_lock_and_rejects_strong_close(
    #[case] open: ImmutableOpen,
) {
    let expected: Vec<f64> = vec![1.5, 2.5, 3.5, 4.5];
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data(&expected);
    let image = builder.finish().unwrap();
    let file = match open {
        ImmutableOpen::Bytes => File::from_bytes(image).unwrap(),
        ImmutableOpen::SourceUncached => File::from_source(BytesSource::new(image)).unwrap(),
    };
    let dataset = file.dataset("values").unwrap();
    let actual_layout = dataset.layout().unwrap();
    assert!(
        matches!(
            actual_layout,
            Layout::Contiguous {
                storage: ContiguousStorage::Allocated { .. },
                size,
            } if size == expected_raw.len() as u64
        ),
        "{actual_layout:?}"
    );

    assert_immutable_fallback_reads_and_strong_close(file, &dataset, &expected, &expected_raw);
}

#[derive(Clone, Copy)]
enum ImmutableOpen {
    Bytes,
    SourceUncached,
}

#[track_caller]
fn assert_immutable_fallback_reads_and_strong_close(
    file: File,
    dataset: &Dataset,
    expected: &[f64],
    expected_raw: &[u8],
) {
    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);

    file.inner.backend.write_with(|_| {
        assert_reentrant_backend_panic(|| dataset.read::<f64>());
        assert_reentrant_backend_panic(|| dataset.read_raw());
    });

    file.clone().close_weak().unwrap();
    assert_eq!(dataset.read::<f64>().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);

    file.close().unwrap();
    let decoded_err = dataset.read::<f64>().unwrap_err();
    assert!(matches!(decoded_err, Error::FileClosed), "{decoded_err:?}");
    let raw_err = dataset.read_raw().unwrap_err();
    assert!(matches!(raw_err, Error::FileClosed), "{raw_err:?}");
}

#[track_caller]
fn assert_reentrant_backend_panic<T: fmt::Debug>(f: impl FnOnce() -> T) {
    let payload = panic::catch_unwind(AssertUnwindSafe(f)).unwrap_err();
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied());
    assert_eq!(
        message,
        Some(
            "re-entrant acquisition of the same ReadWriteLock on one \
             thread: a File handle cannot be re-entered from inside a visitor or Source callback"
        )
    );
}

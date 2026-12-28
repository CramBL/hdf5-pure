use hdf5_pure::ChunkCacheConfig;
use hdf5_pure::ChunkIndex;
use hdf5_pure::DeflateLevel;
use hdf5_pure::UserblockSize;
use hdf5_pure::{Chunk, File, FileAccessProperties, FileBuilder};
use rstest::rstest;
use test_util::allocation;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util_hdf5::reader::ReadBackend;

use super::support;

#[test]
fn full_inner_chunk_bands_preserve_the_whole_reads_allocation_count() {
    let values: Vec<_> = (0..2048).map(f64::from).collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bands.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<f64>(&values)
        .with_shape(&[128, 16])
        .with_chunks(&[64, 16]);
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<f64>().unwrap(), values);
    let (whole, baseline) =
        allocation::measure("chunk_bands_whole", || dataset.read_raw().unwrap());
    let (rows, measured) = allocation::measure("chunk_bands_rows", || {
        dataset.read_raw_rows(1..127).unwrap()
    });
    support::assert_f64_bytes(&whole, values.iter().copied());
    assert_eq!(rows, whole[128..whole.len() - 128]);
    assert!(measured.live_bytes >= rows.len() as u64, "{measured}");
    assert!(
        measured.blocks <= baseline.blocks,
        "rows: {measured}; whole: {baseline}"
    );
}

/// A dataset whose chunks lie end to end for its whole length is what the
/// coalescing reader (`crates/hdf5-pure-io/src/chunk_span.rs`) exists for, and the worst case for
/// its memory bound: a coalescer with no budget would merge all 2,048 chunks
/// into a single 8 MiB span and hold the dataset a second time to serve them.
/// The 256 KiB budget is what keeps the span a constant beside the read, not
/// a second copy of it.
///
/// The read here is [`Dataset::read_raw`], not a typed one, on purpose:
/// a typed read allocates its own copy of the dataset, and a term that large
/// hides the one being measured.
///
/// The three bounds cover three axes (peak, bytes, blocks), and
/// each catches a defect the others do not: a second buffer of dataset size, a
/// throwaway copy of every chunk, and a per-chunk `Vec` in the scatter loop.
#[test]
fn whole_read_of_adjacent_chunks_costs_a_constant_per_chunk() {
    // 8 MiB of f64 in 4 KiB chunks: 2,048 of them, unfiltered so a chunk's
    // stored bytes are its data and a span holds at least as much as the file does.
    const N0: usize = 1024 * 1024;
    const DATASET_BYTES: usize = N0 * 8;
    const CHUNK_ELEMS: usize = 512;
    const CHUNKS: u64 = (N0 / CHUNK_ELEMS) as u64;

    const BLOCKS_PER_CHUNK: u64 = 3;

    let data: Vec<f64> = (0..N0).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("t")
        .with_data::<f64>(&data)
        .with_shape(&[N0 as u64])
        .with_chunks(&[CHUNK_ELEMS as u64]);
    builder.write(&path).unwrap();
    drop(data);

    let file = File::open(&path).unwrap();
    let ds = file.dataset("t").unwrap();

    let (all, measured) = allocation::measure("whole_read", || ds.read_raw().unwrap());

    // The read's own output is the dataset, and the parsed chunk index is most
    // of what is left. An unbudgeted span would add the dataset again.
    assert!(
        measured.peak_bytes < (DATASET_BYTES + DATASET_BYTES / 2) as u64,
        "peak allocation during the whole read must not grow with the run of \
         adjacent chunks; measured {measured} against a {DATASET_BYTES}-byte dataset"
    );

    // Bytes *ever* allocated, which the peak cannot see: a copy of each chunk
    // that is made and dropped costs the dataset over again without moving the
    // high-water mark at all. The read's own output is one dataset. The chunk
    // cache is entitled to its configured budget on top, and nothing else here
    // scales with the data.
    assert!(
        measured.bytes < (DATASET_BYTES + DATASET_BYTES / 4) as u64,
        "a whole read must allocate the dataset about once — its output — not a \
         second time in throwaway per-chunk copies; measured {measured} against a \
         {DATASET_BYTES}-byte dataset"
    );

    // Per-chunk *count*, which neither byte figure can see: a `Vec` of the
    // chunk's coordinates costs 32 bytes and is invisible next to 8 MiB, but it
    // is an allocator round trip per chunk of every dataset this crate reads.
    assert!(
        measured.blocks <= BLOCKS_PER_CHUNK * CHUNKS + 256,
        "a whole read must cost a small constant number of allocations per chunk, \
         not a growing one: measured {measured} over {CHUNKS} chunks, above the \
         {BLOCKS_PER_CHUNK} per chunk this bound allows"
    );

    // The read's own output is the dataset, so its size is a floor a measurement
    // of nothing cannot reach, which is what all three ceilings above become if
    // the per-chunk work moves to a thread this region does not see.
    assert!(
        measured.live_bytes >= DATASET_BYTES as u64,
        "the dataset this read returned is not in its own measurement, so the \
         three bounds above are bounding something other than the read: {measured}"
    );

    support::assert_f64_bytes(&all, (0..N0).map(|index| index as f64));
}

/// With no decompressed chunk retained, the warm read reuses only the cold read's index.
#[rstest]
#[case::buffered(false, "warm_whole_read_buffered")]
#[case::streaming(true, "warm_whole_read_streaming")]
fn a_warm_whole_read_lists_its_chunks_without_an_allocation_per_chunk(
    #[case] streaming: bool,
    #[case] region: &'static str,
) {
    const CHUNKS: u64 = 2048;
    const CHUNK_ELEMS: u64 = 8;

    let data: Vec<f64> = (0..CHUNKS * CHUNK_ELEMS).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("warm.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("t")
        .with_data::<f64>(&data)
        .with_shape(&[CHUNKS * CHUNK_ELEMS])
        .with_chunks(&[CHUNK_ELEMS]);
    builder.write(&path).unwrap();
    let access = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(0).with_max_slots(0));
    let file = if streaming {
        File::open_with_options(&path, access)
    } else {
        File::from_bytes_with_options(std::fs::read(&path).unwrap(), access)
    }
    .unwrap();
    let ds = file.dataset("t").unwrap();
    let cold = ds.read_raw().unwrap();
    assert!(ds.chunk_cache_stats().index_loaded());

    let (warm, measured) = allocation::measure(region, || ds.read_raw().unwrap());

    support::assert_f64_bytes(&cold, data.iter().copied());
    assert_eq!(warm, cold);
    assert!(
        measured.live_bytes >= warm.len() as u64,
        "the dataset this read returned is not in its own measurement: {measured}"
    );
    assert!(
        measured.blocks < CHUNKS / 16,
        "a warm whole read must take its {CHUNKS} chunks from the retained index without an \
         allocation per chunk: {measured}"
    );
}

#[rstest]
#[case::buffered_zero(UserblockSize::NONE, "large_chunk_buffered_zero")]
#[case::buffered_userblock(UserblockSize::MIN, "large_chunk_buffered_userblock")]
fn resident_whole_reads_borrow_large_unfiltered_chunks(
    #[case] userblock: UserblockSize,
    #[case] region: &str,
) {
    const CHUNK_ELEMENTS: u64 = 1_048_576;
    let values: Vec<i32> = (0..i32::try_from(CHUNK_ELEMENTS * 2).unwrap()).collect();
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let path = test_util::temp::temp_path("large-chunks.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(userblock);
    builder
        .create_dataset("data")
        .with_data::<i32>(&values)
        .with_shape(&[CHUNK_ELEMENTS * 2])
        .with_chunks(&[CHUNK_ELEMENTS]);
    builder.write(&path).unwrap();
    let access = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(0).with_max_slots(0));
    let file = File::from_bytes_with_options(std::fs::read(&path).unwrap(), access).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![CHUNK_ELEMENTS]));
    let chunks = dataset.chunks().unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks.iter().map(Chunk::storage_size).collect::<Vec<_>>(),
        vec![CHUNK_ELEMENTS * 4; 2]
    );
    assert_eq!(dataset.read_raw().unwrap(), expected);
    assert!(dataset.chunk_cache_stats().index_loaded());
    let (actual, allocations) = allocation::measure(region, || dataset.read_raw().unwrap());
    assert_eq!(actual, expected);
    assert!(
        allocations.live_bytes >= expected.len() as u64,
        "{allocations}"
    );
    assert!(
        allocations.peak_bytes < expected.len() as u64 + 256 * 1024,
        "{allocations}"
    );
    assert!(
        allocations.bytes < expected.len() as u64 + 512 * 1024,
        "{allocations}"
    );
    drop(dataset);
    file.close().unwrap();
}

#[rstest]
#[case::rank_two(&[256, 256], &[8, 8], "rank_two_scatter")]
#[case::rank_two_bands(&[1024, 64], &[1, 64], "rank_two_bands")]
#[case::rank_two_edges(&[255, 253], &[8, 8], "rank_two_edges")]
#[case::rank_three(&[32, 32, 32], &[2, 4, 4], "rank_three_scatter")]
#[case::rank_three_bands(&[256, 8, 8], &[1, 8, 8], "rank_three_bands")]
fn warm_chunk_scatter_uses_bounded_allocations(
    #[case] shape: &[u64],
    #[case] chunks: &[u64],
    #[case] region: &str,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let values: Vec<_> = (0..shape.iter().product::<u64>())
        .map(|value| value as f64)
        .collect();
    let expected: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let path = test_util::temp::temp_path("scatter.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<f64>(&values)
        .with_shape(shape)
        .with_chunks(chunks);
    builder.write(&path).unwrap();
    let access = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(0).with_max_slots(0));
    let file = backend.open_with_options(&path, access).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read_raw().unwrap(), expected);
    assert!(dataset.chunk_cache_stats().index_loaded());
    let whole_region = format!("{region}_{backend:?}_whole");
    let rows_region = format!("{region}_{backend:?}_rows");
    let (whole, whole_allocations) =
        allocation::measure(&whole_region, || dataset.read_raw().unwrap());
    let (rows, rows_allocations) = allocation::measure(&rows_region, || {
        dataset.read_raw_rows(1..shape[0] - 1).unwrap()
    });
    let row_bytes = usize::try_from(shape[1..].iter().product::<u64>()).unwrap() * 8;
    assert_eq!(whole, expected);
    assert_eq!(rows, expected[row_bytes..expected.len() - row_bytes]);
    assert!(
        whole_allocations.live_bytes >= whole.len() as u64,
        "{whole_allocations}"
    );
    assert!(
        rows_allocations.live_bytes >= rows.len() as u64,
        "{rows_allocations}"
    );
    assert!(whole_allocations.blocks < 64, "{whole_allocations}");
    assert!(rows_allocations.blocks < 64, "{rows_allocations}");
}

#[rstest]
#[case::buffered(false, "cold_implicit_read_buffered", "warm_implicit_read_buffered")]
#[case::streaming(true, "cold_implicit_read_streaming", "warm_implicit_read_streaming")]
fn a_cold_implicit_read_bounds_extra_allocations_beyond_a_warm_read(
    #[case] streaming: bool,
    #[case] cold_region: &'static str,
    #[case] warm_region: &'static str,
) {
    const CHUNKS: u64 = 131_072;

    let data: Vec<u8> = (0..CHUNKS).flat_map(|i| (i as f64).to_le_bytes()).collect();
    let mut image = Image::starting_with(&[0; 64]);
    let data_address = image.append(&data) as u64;
    let image = image.build_with_dataset(
        "data",
        [
            Message::new(
                MessageType::DATASPACE,
                &dataspace::v2(
                    1,
                    dataspace::Flags::NONE,
                    dataspace::Kind::SIMPLE,
                    &[CHUNKS],
                    None,
                ),
            ),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
            Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::implicit(data_address, &[1], 8),
            ),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("implicit.h5");
    std::fs::write(&path, image).unwrap();
    let access = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::new().with_max_bytes(0).with_max_slots(0));
    let file = if streaming {
        File::open_with_options(&path, access)
    } else {
        File::from_bytes_with_options(std::fs::read(&path).unwrap(), access)
    }
    .unwrap();
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::Implicit));

    let (cold_bytes, cold) = allocation::measure(cold_region, || ds.read_raw().unwrap());
    let (warm_bytes, warm) = allocation::measure(warm_region, || ds.read_raw().unwrap());

    assert_eq!(cold_bytes, data);
    assert_eq!(warm_bytes, data);
    assert!(ds.chunk_cache_stats().index_loaded());
    assert!(
        cold.live_bytes >= warm.live_bytes + CHUNKS * 8,
        "the index the cold read retained is not in its own measurement: cold: {cold}; warm: \
         {warm}"
    );
    assert!(
        warm.live_bytes >= warm_bytes.len() as u64,
        "the dataset the warm read returned is not in its own measurement: {warm}"
    );
    let index_bytes = cold.live_bytes - warm.live_bytes;
    assert!(
        cold.bytes - warm.bytes < index_bytes + CHUNKS * 8,
        "a cold read through an implicit index of {CHUNKS} chunks must allocate the \
         {index_bytes} bytes of the index it retains and little else beside the warm read: \
         cold: {cold}; warm: {warm}"
    );
}

/// The same for the read side, where a decoder per chunk cost 174 MB to read the
/// 8 MiB back (issue #228).
#[test]
fn filtered_read_does_not_build_a_decompressor_per_chunk() {
    const N0: usize = 1024 * 1024;
    const DATASET_BYTES: usize = N0 * 8;
    const CHUNKS: u64 = (N0 as u64) / 512;

    let data: Vec<f64> = (0..N0).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deflate_read.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("t")
        .with_data::<f64>(&data)
        .with_shape(&[N0 as u64])
        .with_chunks(&[512])
        .with_deflate(DeflateLevel::Three);
    builder.write(&path).unwrap();
    drop(data);

    let file = File::open(&path).unwrap();
    let ds = file.dataset("t").unwrap();
    let (all, measured) = allocation::measure("filtered_read", || ds.read_raw().unwrap());

    assert!(
        measured.bytes >= DATASET_BYTES as u64,
        "the read's own output is not in this measurement: {measured}"
    );

    // One decoder per chunk would be ~85 MiB of Huffman state on top of the
    // decoded data, ten times this bound.
    assert!(
        measured.bytes < (DATASET_BYTES * 4) as u64,
        "a filtered read must build its decoder once, not per chunk: measured \
         {measured} against a {DATASET_BYTES}-byte dataset"
    );

    // The block limit also catches one allocation for each filter description per chunk.
    assert!(
        measured.blocks <= 9 * CHUNKS / 2 + 256,
        "filtered read allocated an extra block per chunk: {measured} over {CHUNKS} chunks"
    );

    support::assert_f64_bytes(&all, (0..N0).map(|index| index as f64));
}

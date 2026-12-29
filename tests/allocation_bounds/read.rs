use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::FixedAscii;
use hdf5_pure::Hyperslab;
use hdf5_pure::{ChunkCacheStats, File, FileBuilder};
use hdf5_pure_data::__private::{FillPattern, RawReadSpec, ReadRegion};
use hdf5_pure_format::__private::DataLayout;
use rstest::rstest;
use test_util::allocation;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2::{Header, HeaderFlags};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

use super::support;

#[rstest]
#[case::compact_whole(true, 0, None, "compact_whole_baseline", "compact_whole_rows")]
#[case::compact_partial(true, 2, Some(2), "compact_partial_baseline", "compact_partial_rows")]
#[case::contiguous_whole(false, 0, None, "contiguous_whole_baseline", "contiguous_whole_rows")]
#[case::contiguous_partial(
    false,
    2,
    Some(2),
    "contiguous_partial_baseline",
    "contiguous_partial_rows"
)]
fn row_windows_preserve_the_whole_reads_allocation_count(
    #[case] compact: bool,
    #[case] start: u64,
    #[case] count: Option<u64>,
    #[case] baseline_region: &'static str,
    #[case] rows_region: &'static str,
) {
    let values: Vec<_> = (0..16).map(f64::from).collect();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut image = Image::starting_with(&[0; 64]);
    let layout = if compact {
        data_layout::compact(&bytes)
    } else {
        let address = image.append(&bytes);
        data_layout::contiguous(address as u64, bytes.len() as u64)
    };
    let file = open_with_f64_dataset(image, [8, 2], &layout);
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read_raw().unwrap(), bytes);
    let (whole, baseline) = allocation::measure(baseline_region, || dataset.read_raw().unwrap());
    let (window, measured) = allocation::measure(rows_region, || match count {
        Some(count) => dataset.read_raw_rows(start..start + count).unwrap(),
        None => dataset.read_raw_rows(start..).unwrap(),
    });
    let start_bytes = usize::try_from(start).unwrap() * 2 * 8;
    let end_bytes = match count {
        Some(count) => start_bytes + usize::try_from(count).unwrap() * 2 * 8,
        None => whole.len(),
    };
    assert_eq!(whole, bytes);
    assert_eq!(window, whole[start_bytes..end_bytes]);
    assert!(measured.live_bytes >= window.len() as u64, "{measured}");
    assert!(
        measured.blocks <= baseline.blocks,
        "rows: {measured}; whole: {baseline}"
    );
}

#[test]
fn a_first_compact_read_keeps_only_the_returned_copy_of_the_elements() {
    let bytes: Vec<_> = (0..4_096)
        .flat_map(|value| f64::from(value).to_le_bytes())
        .collect();
    let file = open_with_f64_dataset(
        Image::starting_with(&[0; 64]),
        [2_048, 2],
        &data_layout::compact(&bytes),
    );
    let dataset = file.dataset("data").unwrap();
    let (read, measured) =
        allocation::measure("compact_first_read", || dataset.read_raw().unwrap());
    assert_eq!(read, bytes);
    assert!(measured.live_bytes >= bytes.len() as u64, "{measured}");
    assert!(measured.live_bytes < 2 * bytes.len() as u64, "{measured}");
}

fn open_with_f64_dataset(mut image: Image, dimensions: [u64; 2], layout: &[u8]) -> File {
    let dataset = image.append(
        &Header::new()
            .flags(HeaderFlags::CHUNK_SIZE_WIDTH)
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(
                        2,
                        dataspace::Flags::NONE,
                        dataspace::Kind::SIMPLE,
                        &dimensions,
                        None,
                    ),
                ),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(MessageType::DATA_LAYOUT, layout),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("data", dataset as u64).build(Widths::EIGHT),
            ))
            .build(),
    );
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    File::from_bytes(image.build()).unwrap()
}

#[test]
fn hyperslab_and_multidimensional_read_region_allocate_nothing() {
    allocation::assert_profiler_active("hyperslab_and_read_region_control", 1_024);

    let layout = DataLayout::Contiguous {
        address: None,
        size: 0,
    };
    let dataspace_3d = hdf5_pure::Dataspace::simple(vec![8, 9, 10], None).unwrap();
    let dataspace_32d = hdf5_pure::Dataspace::simple(vec![2; 32], None).unwrap();
    let datatype = Datatype::u8();
    let spec_3d =
        RawReadSpec::parse(&layout, &dataspace_3d, &datatype, None, FillPattern::ZERO).unwrap();
    let spec_32d =
        RawReadSpec::parse(&layout, &dataspace_32d, &datatype, None, FillPattern::ZERO).unwrap();
    let start_32 = [0u64; 32];
    let mut count_32 = [1u64; 32];
    count_32[0] = 2;
    count_32[31] = 1;

    let ((runs_3d, byte_len_32d), measured) =
        allocation::measure("hyperslab_and_read_region_inline", || {
            let from_array = Hyperslab::new([1..4, 2..6, 3..8]);
            let from_tuple: Hyperslab = (1..4, 2..=5, 3..).into();
            let from_list = Hyperslab::starting_at(&[1, 2, 3]).with_count(&[3, 4, 5]);
            let region_3d = ReadRegion::parse_hyperslab(&spec_3d, &from_array).unwrap();
            let _ = ReadRegion::parse_hyperslab(&spec_3d, &from_tuple).unwrap();
            let _ = ReadRegion::parse_hyperslab(&spec_3d, &from_list).unwrap();
            let mut runs = 0usize;
            region_3d
                .visit_runs(|_offset, _length| {
                    runs += 1;
                    Ok(())
                })
                .unwrap();

            let slab_32 = Hyperslab::starting_at(&start_32).with_count(&count_32);
            let region_32 = ReadRegion::parse_hyperslab(&spec_32d, &slab_32).unwrap();
            let mut runs_32 = 0usize;
            region_32
                .visit_runs(|_offset, _length| {
                    runs_32 += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(runs_32, 2);
            (runs, region_32.byte_len())
        });

    assert_eq!(runs_3d, 12);
    assert_eq!(byte_len_32d, 2);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");

    let mut shape_32_strided = [1u64; 32];
    shape_32_strided[0] = 6;
    shape_32_strided[31] = 6;
    let dataspace_32d_strided =
        hdf5_pure::Dataspace::simple(shape_32_strided.to_vec(), None).unwrap();
    let spec_32d_strided = RawReadSpec::parse(
        &layout,
        &dataspace_32d_strided,
        &datatype,
        None,
        FillPattern::ZERO,
    )
    .unwrap();
    let mut stride_32 = [1u64; 32];
    stride_32[0] = 2;
    stride_32[31] = 3;
    let mut count_32_strided = [1u64; 32];
    count_32_strided[0] = 3;
    count_32_strided[31] = 2;

    let ((strided_runs_3d, strided_runs_32d, strided_len_32d), strided_measured) =
        allocation::measure("strided_hyperslab_and_read_region_inline", || {
            let from_array = Hyperslab::new([0..8, 1..9, 0..10]).with_stride(&[2, 3, 2]);
            let from_tuple = Hyperslab::new((0..8, 1..=8, 0..)).with_stride(&[2, 3, 2]);
            let from_list = Hyperslab::starting_at(&[0, 1, 0])
                .with_count(&[4, 3, 5])
                .with_stride(&[2, 3, 2]);
            let region_3d = ReadRegion::parse_hyperslab(&spec_3d, &from_array).unwrap();
            let _ = ReadRegion::parse_hyperslab(&spec_3d, &from_tuple).unwrap();
            let _ = ReadRegion::parse_hyperslab(&spec_3d, &from_list).unwrap();
            let mut runs = 0usize;
            region_3d
                .visit_runs(|_offset, _length| {
                    runs += 1;
                    Ok(())
                })
                .unwrap();

            let slab_32 = Hyperslab::starting_at(&start_32)
                .with_count(&count_32_strided)
                .with_stride(&stride_32);
            let region_32 = ReadRegion::parse_hyperslab(&spec_32d_strided, &slab_32).unwrap();
            let mut runs_32 = 0usize;
            region_32
                .visit_runs(|_offset, _length| {
                    runs_32 += 1;
                    Ok(())
                })
                .unwrap();
            (runs, runs_32, region_32.byte_len())
        });

    assert_eq!(strided_runs_3d, 60);
    assert_eq!(strided_runs_32d, 6);
    assert_eq!(strided_len_32d, 6);
    assert_eq!(strided_measured.blocks, 0, "{strided_measured}");
    assert_eq!(strided_measured.bytes, 0, "{strided_measured}");
}

#[test]
fn typed_contiguous_sweeps_allocate_the_output_and_windows() {
    const WINDOWS: u64 = 8;
    let values: Vec<_> = (0..1024 * 1024).map(f64::from).collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sweep.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<f64>(&values)
        .with_shape(&[1024, 1024]);
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read_rows::<f64>(0..1).unwrap(), values[..1024]);
    assert_eq!(dataset.chunk_cache_stats(), ChunkCacheStats::default());
    let (whole, baseline) =
        allocation::measure("contiguous_sweep_whole", || dataset.read_raw().unwrap());
    let (typed, measured) =
        allocation::measure("contiguous_sweep_typed", || dataset.read::<f64>().unwrap());
    assert_eq!(typed, values);
    support::assert_f64_bytes(&whole, values.iter().copied());
    assert!(measured.live_bytes >= whole.len() as u64, "{measured}");
    assert!(
        measured.blocks <= baseline.blocks + WINDOWS,
        "typed: {measured}; whole: {baseline}"
    );
}

#[test]
fn typed_byte_arrays_keep_only_one_read_window_beside_output() {
    const COUNT: usize = 1_048_576;
    let values = vec![[0, 127, 128, 255, 42, 19, 5]; COUNT];
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("byte_arrays.h5");
    let mut builder = FileBuilder::new();
    let ((), staged) = allocation::measure("typed_byte_array_staging", || {
        builder.create_dataset("values").with_data(&values);
    });
    let payload = (COUNT * 7) as u64;
    assert!(staged.live_bytes >= payload, "{staged}");
    assert!(staged.peak_bytes < payload + payload / 2, "{staged}");
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let (output, measured) = allocation::measure("typed_byte_array_read", || {
        dataset.read::<[u8; 7]>().unwrap()
    });
    assert_eq!(output, values);
    assert!(measured.live_bytes >= payload, "{measured}");
    assert!(measured.peak_bytes < payload + payload / 2, "{measured}");
    let ((raw, copied), control) = allocation::measure("typed_byte_array_copy_control", || {
        let raw = dataset.read_raw().unwrap();
        let copied = raw.clone();
        (raw, copied)
    });
    assert_eq!(raw, values.as_flattened());
    assert_eq!(copied, raw);
    assert!(control.peak_bytes >= 2 * payload, "{control}");
}

#[test]
fn typed_ascii_keeps_only_one_read_window_beside_output() {
    const COUNT: usize = 1_048_576;
    let value = FixedAscii::<7>::new("abcdefg").unwrap();
    let values = vec![value; COUNT];
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ascii.h5");
    let mut builder = FileBuilder::new();
    let ((), staged) = allocation::measure("typed_ascii_staging", || {
        builder.create_dataset("values").with_data(&values);
    });
    let payload = (COUNT * 7) as u64;
    assert!(staged.live_bytes >= payload, "{staged}");
    assert!(staged.peak_bytes < payload + payload / 2, "{staged}");
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let (output, measured) = allocation::measure("typed_ascii_read", || {
        dataset.read::<FixedAscii<7>>().unwrap()
    });
    assert_eq!(output, values);
    assert!(measured.live_bytes >= payload, "{measured}");
    assert!(measured.peak_bytes < payload + payload / 2, "{measured}");
    let ((raw, copied), control) = allocation::measure("typed_ascii_copy_control", || {
        let raw = dataset.read_raw().unwrap();
        let copied = raw.clone();
        (raw, copied)
    });
    assert_eq!(raw, b"abcdefg".repeat(COUNT));
    assert_eq!(copied, raw);
    assert!(control.peak_bytes >= 2 * payload, "{control}");
}

#[test]
fn windowed_row_read_allocates_on_the_order_of_the_window() {
    // 4 MiB of f64 rows with inner-split storage chunks: [2048, 32, 8] in
    // [64, 16, 4] chunks, a 2x2 inner chunk grid per 64-row band, deflated so
    // chunks really decode (32 KiB decompressed each).
    const N0: usize = 2048;
    const ROW_ELEMS: usize = 32 * 8;
    const DATASET_BYTES: usize = N0 * ROW_ELEMS * 8;

    const WINDOW_BYTES: usize = 64 * ROW_ELEMS * 8;

    let data: Vec<f64> = (0..N0 * ROW_ELEMS).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("t")
        .with_data::<f64>(&data)
        .with_shape(&[N0 as u64, 32, 8])
        .with_chunks(&[64, 16, 4])
        .with_deflate(DeflateLevel::Three);
    builder.write(&path).unwrap();
    drop(data);

    // The streaming backend reads from disk on demand. The buffered backend
    // would hold the whole file in memory by design and drown the signal.
    let file = File::open(&path).unwrap();
    let ds = file.dataset("t").unwrap();

    // A 64-row window straddling a chunk-band boundary mid-file, so it decodes
    // chunks from two leading bands.
    let (window, measured) = allocation::measure("windowed_row_read", || {
        ds.read_rows::<f64>(992..1056).unwrap()
    });

    // Window + raw/typed conversion + a few decompressed 32 KiB chunks lands
    // well under 1 MiB. A whole-read fallback peaks above the full dataset
    // (the assembled whole read plus cached chunks and the sliced window).
    assert!(
        measured.peak_bytes < (DATASET_BYTES / 4) as u64,
        "peak allocation during the windowed read must be bounded by the window, \
         not the {DATASET_BYTES}-byte dataset; measured {measured}"
    );

    // The read's own output is in this measurement, so its size is a floor a
    // measurement of nothing cannot reach. Without it the ceiling above passes
    // on a read whose work moved to a thread this region does not see.
    assert!(
        measured.live_bytes >= WINDOW_BYTES as u64,
        "the window this read returned is not in its own measurement, so the \
         ceiling above is bounding something other than the read: {measured}"
    );

    // The window must still be the right bytes.
    let expected: Vec<f64> = (992 * ROW_ELEMS..(992 + 64) * ROW_ELEMS)
        .map(|i| i as f64)
        .collect();
    assert_eq!(window, expected);
}

#[test]
fn windowed_vlen_string_read_allocates_on_the_order_of_the_window() {
    // ~4 MiB of variable-length string payload: 32k rows of 128-byte strings,
    // plus ~512 KiB of heap references in the dataset itself. The writer packs
    // the strings into one giant heap collection, the degenerate case for a
    // windowed read, whose directory alone rivals the window if parsed whole.
    const N0: usize = 32 * 1024;
    const STR_LEN: usize = 128;
    const PAYLOAD_BYTES: usize = N0 * STR_LEN;

    const WINDOW_TEXT_BYTES: usize = 256 * STR_LEN;

    let strings: Vec<String> = (0..N0).map(|i| format!("{i:0>STR_LEN$}")).collect();
    let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("labels").with_vlen_strings(&refs);
    builder.write(&path).unwrap();
    drop(refs);
    drop(strings);

    let file = File::open(&path).unwrap();
    let ds = file.dataset("labels").unwrap();

    // 256 mid-file rows: ~32 KiB of text plus ~4 KiB of references, resolved
    // against a window-filtered slice of the collection's directory.
    let (window, measured) = allocation::measure("windowed_vlen_read", || {
        ds.read_string_rows(15_000..15_256).unwrap()
    });

    // Window references + text + touched heap-collection directories land far
    // under 1 MiB. Resolving every reference first peaks above the full payload
    // (all references plus a `Vec<String>` of every row). This also catches a
    // collection parse that starts buffering whole collections without
    // walking their metadata.
    assert!(
        measured.peak_bytes < (PAYLOAD_BYTES / 4) as u64,
        "peak allocation during the windowed vlen read must be bounded by the window, \
         not the {PAYLOAD_BYTES}-byte payload; measured {measured}"
    );

    // The allocation count is the second axis, which the peak cannot see. A global heap
    // collection chains each object's position in the previous object's header,
    // so reaching the window's objects means passing every object before them.
    // the traversal is the format's, not this crate's, and no bound here can
    // remove it. What it must not cost is an *allocation* apiece: reading this
    // window once took 65,536 of them, two per object of a collection it kept 256
    // entries from (issue #228). One per eight objects is far above what a
    // windowed walk needs and far below what a per-object one takes, which is the
    // gap this bound is placed in.
    assert!(
        measured.blocks < (N0 / 8) as u64,
        "a windowed vlen read must not allocate per object of the collection it \
         walks: measured {measured} over a {N0}-object collection"
    );

    // The third axis, and the one this test was blind to: bytes *moved*. The
    // peak cannot see it, because each directory window replaces the last without
    // accumulating, and the block count *falls* when refills get larger,
    // so a change that reads a megabyte per refill, not a page, passes both
    // bounds above while reading thirty times the file. What holds is that the
    // walk crosses the collection about once: it must pass every object before
    // the window, since the format chains each object's position in the previous
    // one, but it has no reason to pass any of them twice.
    assert!(
        measured.bytes < (PAYLOAD_BYTES * 2) as u64,
        "a windowed vlen read must cross its collection about once, not \
         repeatedly: measured {measured} against a {PAYLOAD_BYTES}-byte payload"
    );

    // The strings this read returned are in the measurement, so their size is a
    // floor a measurement of nothing cannot reach.
    assert!(
        measured.live_bytes >= WINDOW_TEXT_BYTES as u64,
        "the strings this read returned are not in its own measurement, so the \
         bounds above are bounding something other than the read: {measured}"
    );

    // The window must still be the right strings.
    assert_eq!(window.len(), 256);
    let expected: Vec<String> = (15_000..15_000 + 256)
        .map(|i| format!("{i:0>STR_LEN$}"))
        .collect();
    assert_eq!(window, expected);
}

/// A typed whole-dataset read costs its output, not its output *and* a whole
/// copy of the stored bytes beside it.
///
/// Decoding used to be a `read_raw` followed by a conversion of the entire
/// buffer, so both were live at once and the peak was twice the dataset: a
/// caller reading a 4 GiB array needed 8 GiB (issue #289). What replaced it
/// sweeps row windows, and both figures below say so: the peak because only one
/// window of stored bytes stands beside the output, and the byte total because
/// each window is decoded straight into that output and never into a buffer
/// that is then copied into it.
///
/// The fixture is the one [`whole_read_of_adjacent_chunks_costs_a_constant_per_chunk`]
/// reads raw, at the same stored width as the target `f64` type, so "the dataset"
/// is one figure for both the stored bytes and the decoded values and the two
/// tests are directly comparable. The margin is a quarter of the dataset against
/// a window of one mebibyte (an eighth of it), so a window budget that grew
/// with the dataset and did not stay constant would fail this, and so would a
/// return to reading whole.
#[test]
fn typed_whole_read_costs_its_output_and_a_window() {
    // 8 MiB of f64 in 4 KiB chunks, read as `f64`: output and stored bytes are
    // the same size, so one constant names both.
    const N0: usize = 1024 * 1024;
    const DATASET_BYTES: usize = N0 * 8;
    const CHUNK_ELEMS: usize = 512;

    const BLOCKS_PER_CHUNK: u64 = 5;
    const CHUNKS: u64 = (N0 / CHUNK_ELEMS) as u64;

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

    let (values, measured) = allocation::measure("typed_whole_read", || ds.read::<f64>().unwrap());

    assert!(
        measured.peak_bytes < (DATASET_BYTES + DATASET_BYTES / 4) as u64,
        "peak allocation during a typed whole read must be its output plus a \
         window, not a second copy of the {DATASET_BYTES}-byte dataset; \
         measured {measured}"
    );

    // Bytes *ever* allocated, which the peak cannot see: a window decoded into a
    // fresh `Vec` and then appended to the output, or a chunk copied into a
    // cache that has no room for it, costs the whole dataset over again without
    // moving the high-water mark at all. Two copies are what this read is
    // entitled to (its output, and the stored bytes it sweeps past one window
    // at a time), plus the span buffer each window refills, so the bound is
    // placed where a *third* would put it.
    assert!(
        measured.bytes < (3 * DATASET_BYTES) as u64,
        "a typed whole read must allocate its output and one sweep of the \
         stored bytes, not a third copy of either; measured {measured} against \
         a {DATASET_BYTES}-byte dataset"
    );

    // Per-chunk *count*, which neither byte figure can see, and the axis a sweep
    // is most easily made quadratic on: a window that takes the whole chunk
    // index out of the cache to find the chunks it overlaps allocates per chunk
    // of the *dataset* per window, and this read visits each chunk once through
    // eight windows.
    assert!(
        measured.blocks <= BLOCKS_PER_CHUNK * CHUNKS + 256,
        "a typed whole read must cost a small constant number of allocations \
         per chunk, not one per chunk per window: measured {measured} over \
         {CHUNKS} chunks, above the {BLOCKS_PER_CHUNK} per chunk this bound allows"
    );

    // The values this read returned are in the measurement, so their size is a
    // floor a measurement of nothing cannot reach.
    assert!(
        measured.live_bytes >= DATASET_BYTES as u64,
        "the values this read returned are not in its own measurement, so the \
         bounds above are bounding something other than the read: {measured}"
    );

    // The values must still be the right ones, in the right order. A sweep that
    // lost or repeated a window would pass every bound above.
    assert_eq!(
        values,
        (0..N0).map(|index| index as f64).collect::<Vec<_>>()
    );
}

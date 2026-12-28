//! Dataset region and row-window reads across layouts and reader backends.

use alloc::sync::Arc;
use core::fmt::Debug;
use core::num::NonZeroU32;
use core::ops::{Bound, Range, RangeFull};
use std::io::Cursor;
use std::sync::Mutex;

use hdf5_pure::CharacterSet;
use hdf5_pure::ChunkCacheConfig;
use hdf5_pure::DatasetAccessProperties;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FixedAscii;
use hdf5_pure::FormatError;
use hdf5_pure::H5Element;
use hdf5_pure::Hyperslab;
use hdf5_pure::OffsetWidth;
use hdf5_pure::ReadSeekSource;
use hdf5_pure::Source;
use hdf5_pure::StringPadding;
use hdf5_pure::StringType;
use hdf5_pure::UserblockSize;
use hdf5_pure::VariableLengthStringType;
use hdf5_pure::VariableLengthType;
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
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
use test_util_hdf5::reader::ReadBackend;

/// Row windows worth checking for a dataset whose leading dimension is `n0`:
/// whole, first row, a middle band, the last row, empty, past-the-end (clamps to
/// empty), and an over-long window (clamps to the tail).
fn windows(n0: u64) -> Vec<(u64, u64)> {
    let mut w = vec![
        (0, n0),
        (0, 1.min(n0)),
        (n0 / 2, n0 - n0 / 2),
        (n0.saturating_sub(1), 1.min(n0)),
        (n0 / 3, n0 / 3),
        (0, 0),
    ];
    w.dedup();
    w
}

fn check_row_windows<T: H5Element + Debug + PartialEq>(
    file: &File,
    dataset_name: &str,
    row_elems: usize,
    extra: &[(u64, u64)],
) {
    let ds = file.dataset(dataset_name).unwrap();
    let full = ds.read::<T>().unwrap();
    let n0 = (full.len() / row_elems.max(1)) as u64;

    for (start, count) in windows(n0).into_iter().chain(extra.iter().copied()) {
        let clamped_start = start.min(n0);
        let clamped_count = count.min(n0 - clamped_start);
        let lo = clamped_start as usize * row_elems;
        let hi = lo + clamped_count as usize * row_elems;

        let window = ds
            .read_rows::<T>(clamped_start..clamped_start + clamped_count)
            .unwrap();
        assert_eq!(
            window,
            &full[lo..hi],
            "{dataset_name}: read_rows({clamped_start}..{}) != full[{lo}..{hi}]",
            clamped_start + clamped_count
        );
    }
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn contiguous_1d_f64(#[case] backend: ReadBackend) {
    let data: Vec<f64> = (0..100).map(|i| f64::from(i) * 1.5).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("x")
            .with_data::<f64>(&data)
            .with_shape(&[100]);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    check_row_windows::<f64>(&file, "x", 1, &[]);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn contiguous_2d_f64_preserves_inner_shape(#[case] backend: ReadBackend) {
    // shape [20, 3]: each row is 3 elements; the window must keep that stride.
    let data: Vec<f64> = (0..60).map(f64::from).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("m")
            .with_data::<f64>(&data)
            .with_shape(&[20, 3]);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    check_row_windows::<f64>(&file, "m", 3, &[(5, 7), (0, 20)]);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn chunked_1d_deflate_multi_chunk(#[case] backend: ReadBackend) {
    // 1000 rows in 64-row chunks -> many chunks; windows straddle boundaries.
    let data: Vec<f64> = (0..1000).map(|i| f64::from(i) * 0.25).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("c")
            .with_data::<f64>(&data)
            .with_shape(&[1000])
            .with_chunks(&[64])
            .with_deflate(DeflateLevel::Four);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    // Windows that start/end inside a chunk, cross exactly one boundary, and span
    // several chunks.
    let extra = &[(60, 10), (64, 64), (100, 300), (63, 2), (999, 1)];
    check_row_windows::<f64>(&file, "c", 1, extra);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn chunked_frame_per_chunk_4d_u8(#[case] backend: ReadBackend) {
    // The re_hdf5 image case: [10, 2, 2, 3] uint8, one frame per chunk, deflated.
    let data: Vec<u8> = (0..10 * 2 * 2 * 3).map(|i| (i % 251) as u8).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("frames")
            .with_data::<u8>(&data)
            .with_shape(&[10, 2, 2, 3])
            .with_chunks(&[1, 2, 2, 3])
            .with_deflate(DeflateLevel::Four);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let extra = &[(3, 4), (0, 1), (9, 1)];
    check_row_windows::<u8>(&file, "frames", 2 * 2 * 3, extra);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn chunked_multi_row_chunk_partial_edges(#[case] backend: ReadBackend) {
    // shape [50, 4], chunks [8, 4]: a chunk spans 8 rows, so a window straddling a
    // chunk exercises the top/bottom row-band trim inside a single chunk.
    let data: Vec<f64> = (0..200).map(f64::from).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<f64>(&data)
            .with_shape(&[50, 4])
            .with_chunks(&[8, 4])
            .with_deflate(DeflateLevel::Two);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let extra = &[(3, 2), (6, 5), (7, 1), (8, 8), (0, 9), (49, 1)];
    check_row_windows::<f64>(&file, "d", 4, extra);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn inner_chunked_2d_grid_windows(#[case] backend: ReadBackend) {
    // shape [20, 6], chunks [4, 2]: the inner dim is chunked, so each window
    // scatters the overlapping chunks of a 2-D chunk grid into a window-shaped
    // output (no whole-read fallback).
    let data: Vec<f64> = (0..120).map(f64::from).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("t")
            .with_data::<f64>(&data)
            .with_shape(&[20, 6])
            .with_chunks(&[4, 2]);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let extra = &[(3, 5), (0, 20), (10, 1)];
    check_row_windows::<f64>(&file, "t", 6, extra);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn inner_chunked_edge_overhang_deflate(#[case] backend: ReadBackend) {
    // shape [23, 10], chunks [4, 3], deflated: neither dimension is a multiple of
    // its chunk extent, so the grid's last chunk row and column overhang the
    // dataset — the scatter must clip them in both the leading and inner dims,
    // and windows straddling chunk boundaries must trim inside a chunk.
    let data: Vec<f64> = (0..230).map(|i| f64::from(i) * 0.5 - 3.0).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("e")
            .with_data::<f64>(&data)
            .with_shape(&[23, 10])
            .with_chunks(&[4, 3])
            .with_deflate(DeflateLevel::Four);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let extra = &[(3, 2), (4, 4), (7, 9), (19, 4), (22, 1), (0, 23)];
    check_row_windows::<f64>(&file, "e", 10, extra);
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn inner_chunked_4d_image_grid(#[case] backend: ReadBackend) {
    // The image-tile case: shape [13, 5, 7, 3] u8 with chunks [4, 2, 3, 2] — an
    // inner-split grid in every dimension, with overhanging edge chunks in every
    // dimension. Windows must assemble each row from the full inner chunk grid.
    let data: Vec<u8> = (0..13 * 5 * 7 * 3).map(|i| (i % 251) as u8).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.create_dataset("img")
            .with_data::<u8>(&data)
            .with_shape(&[13, 5, 7, 3])
            .with_chunks(&[4, 2, 3, 2])
            .with_deflate(DeflateLevel::Two);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let extra = &[(3, 2), (4, 4), (11, 2), (12, 1), (0, 13)];
    check_row_windows::<u8>(&file, "img", 5 * 7 * 3, extra);
}

#[test]
fn scalar_0d_is_a_single_row() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("s")
            .with_data::<i64>(&[42])
            .with_shape(&[]);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("s").unwrap();
        assert_eq!(ds.read_rows::<i64>(0..1).unwrap(), vec![42]);
        assert_eq!(ds.read_rows::<i64>(1..1).unwrap(), Vec::<i64>::new());
        let Error::Format(err) = ds.read_rows::<i64>(1..2).unwrap_err() else {
            panic!("expected FormatError::RegionOutOfBounds");
        };
        assert_eq!(
            err,
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 1,
                count: 1,
                extent: 1,
            }
        );
    }
    directory.close().unwrap();
}

#[test]
fn fixed_length_strings_window() {
    // Fixed-length strings decode straight from the raw window (the bounded path).
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        let dtype = Datatype::String(StringType::new(
            const { NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Utf8,
        ));
        let mut bytes = Vec::new();
        for value in ["ab", "cde", "f", "ghij"] {
            let mut element = value.as_bytes().to_vec();
            element.resize(4, 0);
            bytes.extend_from_slice(&element);
        }
        b.create_dataset("fixed").with_raw_data(dtype, bytes, 4);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("fixed").unwrap();
        let full = ds.read_string().unwrap();
        assert_eq!(ds.read_string_rows(0..4).unwrap(), full);
        assert_eq!(ds.read_string_rows(1..3).unwrap(), &full[1..3]);
        assert_eq!(ds.read_string_rows(3..).unwrap(), &full[3..4]);
        let Err(Error::Format(error)) = ds.read_string_rows(3..8) else {
            panic!("expected out-of-bounds format error");
        };
        assert_eq!(
            error,
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 3,
                count: 5,
                extent: 4,
            }
        );
    }
    directory.close().unwrap();
}

#[test]
fn vlen_strings_window() {
    // Variable-length strings are heap-backed; `read_string_rows` resolves only
    // the window's heap references, and the window must match the whole read
    // sliced to the same rows.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("labels")
            .with_vlen_strings(&["idle", "reach", "grasp", "lift", "place"]);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("labels").unwrap();
        let full = ds.read_string().unwrap();
        assert_eq!(ds.read_string_rows(0..5).unwrap(), full);
        assert_eq!(ds.read_string_rows(1..3).unwrap(), &full[1..3]);
        assert_eq!(ds.read_string_rows(4..).unwrap(), &full[4..5]);
        assert_eq!(ds.read_string_rows(5..5).unwrap(), Vec::<String>::new());
        let Err(Error::Format(error)) = ds.read_string_rows(5..8) else {
            panic!("expected out-of-bounds format error");
        };
        assert_eq!(
            error,
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 5,
                count: 3,
                extent: 5,
            }
        );
    }
    directory.close().unwrap();
}

#[test]
fn vlen_strings_multidim_window_slices_by_row() {
    // On a multi-dimensional VL string dataset a row spans its inner dimensions,
    // so `read_string_rows` must slice by row — the same rows `read_raw_rows`
    // returns — not treat the flat per-element array as one string per row.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("grid")
            .with_vlen_strings(&["a", "bb", "ccc", "dddd", "e", "ff"])
            .with_shape(&[3, 2]); // 3 rows x 2 columns -> each row is 2 elements
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("grid").unwrap();
        let all = ds.read_string().unwrap();
        assert_eq!(all.len(), 6);

        // Each row is the pair of inner-dimension elements, not a single string.
        assert_eq!(ds.read_string_rows(0..1).unwrap(), vec!["a", "bb"]);
        assert_eq!(ds.read_string_rows(1..2).unwrap(), vec!["ccc", "dddd"]);
        assert_eq!(ds.read_string_rows(2..3).unwrap(), vec!["e", "ff"]);
        assert_eq!(
            ds.read_string_rows(1..3).unwrap(),
            vec!["ccc", "dddd", "e", "ff"]
        );

        assert_eq!(ds.read_string_rows(0..3).unwrap(), all);
        assert_eq!(ds.read_string_rows(..).unwrap(), all);
        assert!(ds.read_string_rows(3..3).unwrap().is_empty());

        // Lockstep with the raw path: the string count of a window equals the
        // number of elements `read_raw_rows` reads for the same window.
        let elem = ds
            .datatype()
            .unwrap()
            .stored_size(OffsetWidth::Eight)
            .unwrap()
            .get() as usize;
        for (start, count) in [(0u64, 1u64), (1, 1), (2, 1), (0, 2), (1, 2), (0, 3)] {
            let n_strings = ds.read_string_rows(start..start + count).unwrap().len();
            let n_raw_elems = ds.read_raw_rows(start..start + count).unwrap().len() / elem;
            assert_eq!(n_strings, n_raw_elems, "window ({start}, {count})");
        }
    }
    directory.close().unwrap();
}

#[test]
fn typed_readers_match_whole_dataset() {
    // Spot-check several dtypes go through the same window path and decode right.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("i32")
            .with_data::<i32>(&[10, 20, 30, 40, 50]);
        b.create_dataset("u64")
            .with_data::<u64>(&[1, 2, 3, 4])
            .with_chunks(&[2])
            .with_shape(&[4]);
        b.create_dataset("f32").with_data::<f32>(&[1.5, 2.5, 3.5]);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let i32s = file.dataset("i32").unwrap();
        assert_eq!(
            i32s.read_rows::<i32>(1..4).unwrap(),
            &i32s.read::<i32>().unwrap()[1..4]
        );

        let u64s = file.dataset("u64").unwrap();
        assert_eq!(
            u64s.read_rows::<u64>(1..3).unwrap(),
            &u64s.read::<u64>().unwrap()[1..3]
        );

        let f32s = file.dataset("f32").unwrap();
        assert_eq!(
            f32s.read_rows::<f32>(0..2).unwrap(),
            &f32s.read::<f32>().unwrap()[0..2]
        );
    }
    directory.close().unwrap();
}

#[test]
fn read_raw_rows_matches_read_raw() {
    // The raw-byte contract, independent of dtype decoding, on a compressed chunked
    // dataset large enough to span chunks.
    let data: Vec<f64> = (0..500).map(|i| f64::from(i) * -0.5).collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("r")
            .with_data::<f64>(&data)
            .with_shape(&[500])
            .with_chunks(&[100])
            .with_deflate(DeflateLevel::Six);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("r").unwrap();
        let full = ds.read_raw().unwrap();
        let elem = 8; // f64
        for (start, end) in [(0u64, 500u64), (150, 350), (99, 102), (450, 500)] {
            let s = start as usize * elem;
            let e = end as usize * elem;
            assert_eq!(ds.read_raw_rows(start..end).unwrap(), &full[s..e]);
        }
        assert_eq!(ds.read_raw_rows(450..).unwrap(), &full[450 * elem..]);
    }
    directory.close().unwrap();
}

#[test]
fn full_range_window_delegates_to_whole_read() {
    // A window covering every row (including one clamped down from over-long)
    // must cost and return exactly the whole read: `read_raw_rows` delegates to
    // it, and a vlen-string window resolves the same full set of heap
    // references. Checked on an inner-chunked grid and on variable-length
    // strings; the observable contract is equality with the whole read.
    let data: Vec<f64> = (0..120).map(f64::from).collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("t")
            .with_data::<f64>(&data)
            .with_shape(&[20, 6])
            .with_chunks(&[4, 2]); // inner dim chunked
        b.create_dataset("labels")
            .with_vlen_strings(&["idle", "reach", "grasp", "lift", "place"]);
        b.write(&path).unwrap();
    }
    for backend in [
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming,
    ] {
        let file = backend.open(&path).unwrap();
        let ds = file.dataset("t").unwrap();
        let full = ds.read_raw().unwrap();
        assert_eq!(ds.read_raw_rows(0..20).unwrap(), full);
        assert_eq!(ds.read_raw_rows(..).unwrap(), full);
        assert_eq!(ds.read_rows::<f64>(0..20).unwrap(), data);
        assert_eq!(ds.read_rows::<f64>(..).unwrap(), data);

        let ds = file.dataset("labels").unwrap();
        let full = ds.read_string().unwrap();
        assert_eq!(ds.read_string_rows(0..5).unwrap(), full);
        assert_eq!(ds.read_string_rows(..).unwrap(), full);
    }
    directory.close().unwrap();
}

#[rstest]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn userblock_windows_go_through_base_framing(#[case] backend: ReadBackend) {
    // A userblock makes the superblock base non-zero, so reads route through the
    // base-framed source. Exercise that path for both contiguous and chunked
    // windowed reads, on both backends.
    let chunked: Vec<f64> = (0..300).map(|i| f64::from(i) * 0.5).collect();
    let contig: Vec<f64> = (0..40).map(f64::from).collect();
    let image = {
        let mut b = FileBuilder::new();
        b.with_userblock(UserblockSize::MIN);
        b.create_dataset("chunked")
            .with_data::<f64>(&chunked)
            .with_shape(&[300])
            .with_chunks(&[64])
            .with_deflate(DeflateLevel::Three);
        b.create_dataset("contig")
            .with_data::<f64>(&contig)
            .with_shape(&[40]);
        b.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    check_row_windows::<f64>(&file, "chunked", 1, &[(70, 100), (63, 5)]);
    check_row_windows::<f64>(&file, "contig", 1, &[(10, 20)]);
}

#[rstest]
#[case::full_rows(1, 1)]
#[case::inner_split(6, 2)]
fn high_row_windows_read_allocated_chunks_on_both_backends(
    #[case] columns: u32,
    #[case] chunk_columns: u32,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let bytes = sparse_high_row_file(columns, chunk_columns);
    let file = backend.open_image(bytes).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.shape().unwrap(),
        vec![4_294_967_424, u64::from(columns)]
    );
    assert_eq!(
        dataset.read_rows::<f64>(HIGH_ROW..HIGH_ROW + 1).unwrap(),
        high_row_values(columns, 0, 1)
    );
    assert_eq!(
        dataset
            .read_rows::<f64>(HIGH_ROW + 1..HIGH_ROW + 3)
            .unwrap(),
        high_row_values(columns, 1, 2)
    );
    assert_eq!(
        dataset
            .read_rows::<f64>(HIGH_ROW + 3..HIGH_ROW + 6)
            .unwrap(),
        high_row_values(columns, 3, 3)
    );
    assert_eq!(
        dataset
            .read_rows::<f64>(HIGH_ROW + 3..HIGH_ROW + 6)
            .unwrap(),
        high_row_values(columns, 3, 3)
    );
    assert_eq!(
        dataset.read_rows::<f64>(1..3).unwrap(),
        (columns + 1..3 * columns + 1)
            .map(f64::from)
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[case::full_rows(1, 1)]
#[case::inner_split(6, 2)]
fn high_row_index_selection_reads_only_selected_payloads(
    #[case] columns: u32,
    #[case] chunk_columns: u32,
    #[values(false, true)] warm_index: bool,
) {
    let reads = Arc::new(Mutex::new(Vec::new()));
    let source = RecordingRowSource {
        inner: ReadSeekSource::new(Cursor::new(sparse_high_row_file(columns, chunk_columns)))
            .unwrap(),
        reads: Arc::clone(&reads),
    };
    let file = File::from_source(source).unwrap();
    let dataset = file.dataset("d").unwrap();
    if warm_index {
        assert_eq!(
            dataset.read_rows::<f64>(HIGH_ROW..HIGH_ROW + 1).unwrap(),
            high_row_values(columns, 0, 1)
        );
    }
    reads.lock().unwrap().clear();
    assert_eq!(
        dataset.read_rows::<f64>(0..1).unwrap(),
        (1..=columns).map(f64::from).collect::<Vec<_>>()
    );
    let payload_reads: Vec<_> = reads
        .lock()
        .unwrap()
        .iter()
        .copied()
        .filter(|&(offset, _)| {
            (PAYLOAD_START..PAYLOAD_START + u64::from(3 * 4 * columns * 8)).contains(&offset)
        })
        .collect();
    assert_eq!(
        payload_reads,
        vec![(PAYLOAD_START, usize::try_from(4 * columns * 8).unwrap())]
    );
    assert_eq!(
        dataset.read_rows::<f64>(HIGH_ROW..HIGH_ROW + 1).unwrap(),
        high_row_values(columns, 0, 1)
    );
    reads.lock().unwrap().clear();
    assert_eq!(
        dataset.read_rows::<f64>(HIGH_ROW..HIGH_ROW + 1).unwrap(),
        high_row_values(columns, 0, 1)
    );
    assert!(reads.lock().unwrap().is_empty());
}

fn high_row_values(columns: u32, skip: u32, rows: u32) -> Vec<f64> {
    (101 + skip * columns..101 + (skip + rows) * columns)
        .map(f64::from)
        .collect()
}

fn sparse_high_row_file(columns: u32, chunk_columns: u32) -> Vec<u8> {
    let mut image = Image::new();
    let mut keys = Vec::new();
    let mut addresses = Vec::new();
    for row in [0, HIGH_ROW, HIGH_ROW + 4] {
        for column in (0..columns).step_by(usize::try_from(chunk_columns).unwrap()) {
            let values: Vec<_> = (0..4)
                .flat_map(|local_row| {
                    (column..column + chunk_columns).flat_map(move |column| {
                        let base = if row == 0 {
                            1
                        } else {
                            101 + u32::try_from(row - HIGH_ROW).unwrap() * columns
                        };
                        f64::from(base + local_row * columns + column).to_le_bytes()
                    })
                })
                .collect();
            let address = PAYLOAD_START + addresses.len() as u64 * u64::from(4 * chunk_columns * 8);
            image.place(usize::try_from(address).unwrap(), &values);
            keys.push(btree_v1::chunk_key(
                4 * chunk_columns * 8,
                0,
                &[row, u64::from(column), 0],
            ));
            addresses.push(address);
        }
    }
    keys.push(btree_v1::chunk_key(0, 0, &[u64::MAX; 3]));
    let index = image.append(&btree_v1::node(
        btree_v1::NodeType::CHUNK,
        0,
        &keys,
        &addresses,
        Widths::EIGHT,
    ));
    let shape = dataspace::v2(
        2,
        dataspace::Flags::NONE,
        dataspace::Kind::SIMPLE,
        &[4_294_967_424, u64::from(columns)],
        None,
    );
    let dataset = image.append(
        &Header::new()
            .messages([
                Message::new(MessageType::DATASPACE, &shape),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::chunked(index as u64, &[4, chunk_columns], 8),
                ),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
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
    image.build()
}

#[rstest]
#[case::huge_then_zero(&[2, 4_294_967_296, 0], 1, 1)]
#[case::zero_then_huge(&[2, 0, 4_294_967_296], 1, 1)]
#[case::zero_rows_huge_then_zero(&[2, 4_294_967_296, 0], 1, 0)]
#[case::zero_rows_zero_then_huge(&[2, 0, 4_294_967_296], 1, 0)]
#[case::high_row(&[4_294_967_424, 0], 4_294_967_360, 1)]
#[case::many_rows(&[4_294_967_424, 0], 1, 4_294_967_296)]
fn empty_row_windows_accept_large_extents(
    #[case] shape: &[u64],
    #[case] start: u64,
    #[case] count: u64,
    #[values("compact", "contiguous", "unallocated", "chunked")] layout: &str,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let bytes = empty_row_file(shape, layout);
    let file = backend.open_image(bytes).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.shape().unwrap(), shape);
    assert_eq!(
        dataset.read_raw_rows(start..start + count).unwrap(),
        Vec::<u8>::new()
    );
    if shape.contains(&0) {
        assert_eq!(dataset.read_raw().unwrap(), Vec::<u8>::new());
    }
}

#[rstest]
fn zero_row_windows_return_empty_vectors_for_large_rows(
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let shape = [2, 4_294_967_296];
    let bytes = empty_row_file(&shape, "unallocated");
    let file = backend.open_image(bytes).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw_rows(1..1).unwrap(),
        Vec::<u8>::new(),
    );
}

#[cfg(target_pointer_width = "32")]
#[rstest]
fn nonempty_row_windows_report_the_materialized_byte_length(
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    assert_eq!(usize::BITS, 32);
    let bytes = empty_row_file(&[2, 4_294_967_296], "unallocated");
    let file = backend.open_image(bytes).unwrap();
    let err = file.dataset("d").unwrap().read_raw_rows(1..2).unwrap_err();
    let Error::Format(err) = err else {
        panic!("expected format error, got {err:?}");
    };
    assert_eq!(
        err,
        FormatError::ValueTooLargeForPlatform {
            value: 34_359_738_368,
            target: "usize",
        }
    );
}

fn empty_row_file(shape: &[u64], layout: &str) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let layout = match layout {
        "compact" => data_layout::compact(&[]),
        "contiguous" => data_layout::contiguous(64, 0),
        "unallocated" => data_layout::contiguous(u64::MAX, 0),
        "chunked" => data_layout::chunked(u64::MAX, &vec![1; shape.len()], 8),
        _ => panic!("unknown test layout {layout:?}"),
    };
    let shape = dataspace::v2(
        u8::try_from(shape.len()).unwrap(),
        dataspace::Flags::NONE,
        dataspace::Kind::SIMPLE,
        shape,
        None,
    );
    let mut header = Header::new();
    if shape.len() > 24 {
        header = header.flags(TWO_BYTE_CHUNK_SIZE);
    }
    let dataset = image.append(
        &header
            .messages([
                Message::new(MessageType::DATASPACE, &shape),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(MessageType::DATA_LAYOUT, &layout),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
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
    image.build()
}

struct RecordingRowSource {
    inner: ReadSeekSource<Cursor<Vec<u8>>>,
    reads: Arc<Mutex<Vec<(u64, usize)>>>,
}

impl Source for RecordingRowSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        let Self { inner, reads } = self;
        reads.lock().unwrap().push((offset, bytes.len()));
        inner.read_at(offset, bytes)
    }
}

#[rstest]
fn numeric_region_methods_read_selected_columns(
    #[values(false, true)] chunked: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let values: Vec<i32> = (0..30).collect();
    let image = {
        let mut builder = FileBuilder::new();
        let dataset = builder.create_dataset("matrix");
        dataset.with_data::<i32>(&values).with_shape(&[5, 6]);
        if chunked {
            dataset
                .with_chunks(&[2, 4])
                .with_deflate(DeflateLevel::Four);
        }
        builder.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    let dataset = file.dataset("matrix").unwrap();
    let start = &[1, 1];
    let count = &[2, 3];
    let selection = Hyperslab::starting_at(start).with_count(count);
    assert_eq!(
        dataset.read_region::<f64>(selection).unwrap(),
        [7.0, 8.0, 9.0, 13.0, 14.0, 15.0]
    );
    assert_eq!(
        dataset.read_region::<f32>(selection).unwrap(),
        [7.0, 8.0, 9.0, 13.0, 14.0, 15.0]
    );
    assert_eq!(
        dataset.read_region::<i8>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<i16>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<i32>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<i64>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<u8>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<u16>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<u32>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_region::<u64>(selection).unwrap(),
        [7, 8, 9, 13, 14, 15]
    );
    assert_eq!(
        dataset.read_raw_region(selection).unwrap(),
        [7i32, 8, 9, 13, 14, 15]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[case::fixed(false)]
#[case::variable(true)]
fn string_regions_read_selected_columns(
    #[case] variable: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(false, true)] chunked: bool,
) {
    let image = {
        let mut builder = FileBuilder::new();
        let dataset = builder.create_dataset("labels");
        if variable {
            dataset.with_vlen_strings(&["zero", "one", "two", "three", "four", "five"]);
        } else {
            dataset
                .with_strings(&["zero", "one", "two", "three", "four", "five"])
                .unwrap();
        }
        dataset.with_shape(&[2, 3]);
        if chunked {
            dataset
                .with_chunks(&[1, 2])
                .with_deflate(DeflateLevel::Four);
        }
        builder.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();
    assert_eq!(
        file.dataset("labels")
            .unwrap()
            .read_string_region([0..2, 1..3])
            .unwrap(),
        ["one", "two", "four", "five"]
    );
}

#[rstest]
#[case::start_rank(&[0], &[1, 1], FormatError::RegionRankMismatch { rank: 2, start: 1, count: 2 })]
#[case::count_rank(&[0, 0], &[1], FormatError::RegionRankMismatch { rank: 2, start: 2, count: 1 })]
#[case::start_bound(&[6, 0], &[0, 0], FormatError::RegionOutOfBounds { dimension: 0, start: 6, count: 0, extent: 5 })]
#[case::count_bound(&[1, 4], &[1, 3], FormatError::RegionOutOfBounds { dimension: 1, start: 4, count: 3, extent: 6 })]
#[case::count_overflow(&[1, 1], &[1, u64::MAX], FormatError::RegionOutOfBounds { dimension: 1, start: 1, count: u64::MAX, extent: 6 })]
fn region_requests_return_exact_rank_and_bounds_errors(
    #[case] start: &[u64],
    #[case] count: &[u64],
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("matrix")
        .with_data::<u8>(&[0; 30])
        .with_shape(&[5, 6]);
    let dataset = File::from_bytes(builder.finish().unwrap())
        .unwrap()
        .dataset("matrix")
        .unwrap();
    let error = dataset
        .read_raw_region(Hyperslab::starting_at(start).with_count(count))
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected format error, got {error:?}")
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::empty_rows(&[1, 1], &[0, 2])]
#[case::empty_columns(&[1, 1], &[2, 0])]
#[case::empty_at_end(&[5, 6], &[0, 0])]
fn empty_regions_read_no_payload(
    #[case] start: &[u64],
    #[case] count: &[u64],
    #[values(false, true)] chunked: bool,
) {
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("matrix");
    dataset.with_data::<u8>(&[7; 30]).with_shape(&[5, 6]);
    if chunked {
        dataset.with_chunks(&[2, 3]);
    }
    let reads = Arc::new(Mutex::new(Vec::new()));
    let file = File::from_source(RecordingRowSource {
        inner: ReadSeekSource::new(Cursor::new(builder.finish().unwrap())).unwrap(),
        reads: Arc::clone(&reads),
    })
    .unwrap();
    let dataset = file.dataset("matrix").unwrap();
    reads.lock().unwrap().clear();
    assert_eq!(
        dataset
            .read_raw_region(Hyperslab::starting_at(start).with_count(count))
            .unwrap(),
        Vec::<u8>::new()
    );
    assert!(reads.lock().unwrap().is_empty());
}

#[rstest]
#[case::contiguous(false)]
#[case::filtered_chunks(true)]
fn region_reads_fetch_only_intersecting_payload(#[case] chunked: bool) {
    let values: Vec<u32> = (0..64 * 128).collect();
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("matrix");
    dataset.with_data::<u32>(&values).with_shape(&[64, 128]);
    if chunked {
        dataset
            .with_chunks(&[4, 8])
            .with_deflate(DeflateLevel::Four);
    }
    let bytes = builder.finish().unwrap();
    let reads = Arc::new(Mutex::new(Vec::new()));
    let file = File::from_source(RecordingRowSource {
        inner: ReadSeekSource::new(Cursor::new(bytes)).unwrap(),
        reads: Arc::clone(&reads),
    })
    .unwrap();
    let dataset = file.dataset("matrix").unwrap();
    let (expected_reads, payload) = if chunked {
        let chunks = dataset.chunks().unwrap();
        let selected = chunks
            .iter()
            .find(|chunk| chunk.offset() == [16, 40])
            .unwrap();
        (
            vec![(
                selected.address().get(),
                usize::try_from(selected.storage_size()).unwrap(),
            )],
            chunks
                .into_iter()
                .map(|chunk| chunk.address().get()..chunk.address().get() + chunk.storage_size())
                .collect::<Vec<_>>(),
        )
    } else {
        let hdf5_pure::Layout::Contiguous {
            storage: hdf5_pure::ContiguousStorage::Allocated(address),
            size,
        } = dataset.layout().unwrap()
        else {
            panic!("expected allocated contiguous layout")
        };
        let address = address.get();
        (
            vec![(address + 2218 * 4, 12), (address + 2346 * 4, 12)],
            core::iter::once(address..address + size).collect(),
        )
    };
    reads.lock().unwrap().clear();
    assert_eq!(
        dataset.read_region::<u32>([17..19, 42..45]).unwrap(),
        [2218, 2219, 2220, 2346, 2347, 2348]
    );
    let payload_reads: Vec<_> = reads
        .lock()
        .unwrap()
        .iter()
        .copied()
        .filter(|&(offset, length)| {
            payload
                .iter()
                .any(|range| offset < range.end && offset + length as u64 > range.start)
        })
        .collect();
    assert_eq!(payload_reads, expected_reads);
}

#[rstest]
#[case::scalar(&[], &[42.0])]
#[case::empty(&[0], &[])]
fn region_reads_preserve_scalar_and_empty_dataspaces(
    #[case] shape: &[u64],
    #[case] expected: &[f64],
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<f64>(expected)
        .with_shape(shape);
    let dataset = File::from_bytes(builder.finish().unwrap())
        .unwrap()
        .dataset("data")
        .unwrap();
    let start = vec![0; shape.len()];
    assert_eq!(
        dataset
            .read_region::<f64>(Hyperslab::starting_at(&start).with_count(shape))
            .unwrap(),
        expected
    );
    assert_eq!(dataset.read_rows::<f64>(..).unwrap(), expected);
}

#[rstest]
#[case::wide_leading_coordinate(&[4_294_967_424, 0], &[4_294_967_360, 0], &[1, 0])]
#[case::wide_trailing_coordinate(&[2, 0, 4_294_967_296], &[1, 0, 4_294_967_295], &[1, 0, 1])]
fn empty_regions_preserve_file_width_coordinates(
    #[case] shape: &[u64],
    #[case] start: &[u64],
    #[case] count: &[u64],
    #[values("compact", "contiguous", "unallocated", "chunked")] layout: &str,
) {
    let file = File::from_bytes(empty_row_file(shape, layout)).unwrap();
    assert_eq!(
        file.dataset("d")
            .unwrap()
            .read_raw_region(Hyperslab::starting_at(start).with_count(count))
            .unwrap(),
        Vec::<u8>::new()
    );
}

#[rstest]
#[case::full_columns(4, 4)]
#[case::split_columns(4, 2)]
fn regions_read_high_chunk_coordinates(#[case] columns: u32, #[case] chunk_columns: u32) {
    let file = File::from_bytes(sparse_high_row_file(columns, chunk_columns)).unwrap();
    assert_eq!(
        file.dataset("d")
            .unwrap()
            .read_region::<f64>([HIGH_ROW + 1..HIGH_ROW + 3, 1..3])
            .unwrap(),
        [106.0, 107.0, 110.0, 111.0]
    );
}

#[test]
fn zero_count_regions_preserve_large_nonempty_extents() {
    let file = File::from_bytes(empty_row_file(&[2, 4_294_967_296], "unallocated")).unwrap();
    assert_eq!(
        file.dataset("d")
            .unwrap()
            .read_raw_region(Hyperslab::starting_at(&[1, 4_294_967_295]).with_count(&[0, 1]))
            .unwrap(),
        Vec::<u8>::new()
    );
}

#[rstest]
#[case::partial(2)]
#[case::whole(3)]
fn oversized_region_buffers_return_a_platform_error(#[case] rows: u64) {
    let limit = isize::MAX as u64 + 1;
    let columns = limit / 16;
    let file = File::from_bytes(empty_row_file(&[3, columns], "unallocated")).unwrap();
    let error = file
        .dataset("d")
        .unwrap()
        .read_raw_region([0..rows, 0..columns])
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected format error, got {error:?}")
    };
    assert_eq!(
        error,
        FormatError::ValueTooLargeForPlatform {
            value: rows * columns * 8,
            target: "isize"
        }
    );
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn numeric_region_reads_convert_to_every_numeric_type_across_layouts(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let file = backend
        .open_image(build_numeric_layout_image(layout))
        .unwrap();
    let expected = if layout == LayoutKind::UnallocatedFill {
        vec![42i32; 4]
    } else {
        vec![5, 6, 9, 10]
    };
    let dataset = file.dataset("num").unwrap();
    let slab = Hyperslab::new([1..3, 1..3]);
    assert_eq!(dataset.read_region::<i32>(slab).unwrap(), expected);
    assert_eq!(
        dataset.read_region::<f64>(slab).unwrap(),
        expected.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<f32>((1..=2, 1..3)).unwrap(),
        expected.iter().map(|&v| v as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<i8>((1.., 1..=2)).unwrap(),
        expected.iter().map(|&v| v as i8).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<i16>([1..=2, 1..=2]).unwrap(),
        expected.iter().map(|&v| v as i16).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset
            .read_region::<i64>(Hyperslab::starting_at(&[1, 1]).with_count(&[2, 2]))
            .unwrap(),
        expected.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<u8>([1..3, 1..3]).unwrap(),
        expected.iter().map(|&v| v as u8).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<u16>([1..3, 1..3]).unwrap(),
        expected.iter().map(|&v| v as u16).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<u32>([1..3, 1..3]).unwrap(),
        expected.iter().map(|&v| v as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_region::<u64>([1..3, 1..3]).unwrap(),
        expected.iter().map(|&v| v as u64).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn numeric_region_and_row_reads_accept_range_forms_and_match_raw_bytes_across_layouts(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let file = backend
        .open_image(build_numeric_layout_image(layout))
        .unwrap();
    let expected_sub = if layout == LayoutKind::UnallocatedFill {
        vec![42i32; 4]
    } else {
        vec![5, 6, 9, 10]
    };
    let expected_rows = if layout == LayoutKind::UnallocatedFill {
        vec![42i32; 8]
    } else {
        vec![4, 5, 6, 7, 8, 9, 10, 11]
    };
    let dataset = file.dataset("num").unwrap();
    let full = dataset.read::<i32>().unwrap();
    assert_eq!(
        dataset.read_region::<i32>((1.., ..)).unwrap(),
        expected_rows
    );
    assert_eq!(
        dataset
            .read_region::<i32>(Hyperslab::starting_at(&[1, 0]))
            .unwrap(),
        expected_rows
    );
    assert_eq!(dataset.read_rows::<i32>(1..).unwrap(), expected_rows);
    assert_eq!(dataset.read_rows::<i32>(1..3).unwrap(), expected_rows);
    assert_eq!(dataset.read_rows::<i32>(1..=2).unwrap(), expected_rows);
    assert_eq!(dataset.read_rows::<i32>(..).unwrap(), full);
    assert_eq!(dataset.read_rows::<i32>(..2).unwrap(), full[..8]);
    assert_eq!(dataset.read_rows::<i32>(..=1).unwrap(), full[..8]);
    assert_eq!(dataset.read_region::<i32>([.., ..]).unwrap(), full);
    assert_eq!(
        dataset
            .read_raw_region(Hyperslab::new([1..3, 1..3]))
            .unwrap(),
        expected_sub
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        dataset.read_raw_rows(1..).unwrap(),
        expected_rows
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
}

fn build_numeric_layout_image(layout: LayoutKind) -> Vec<u8> {
    let numeric: Vec<i32> = (0..12).collect();
    match layout {
        LayoutKind::Compact => {
            let raw: Vec<u8> = numeric
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            compact_datasets_file(&[("num", Datatype::i32(), &[3, 4], &raw)])
        }
        LayoutKind::Contiguous => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_data(&numeric)
                .with_shape(&[3, 4]);
            builder.finish().unwrap()
        }
        LayoutKind::Chunked => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_data(&numeric)
                .with_shape(&[3, 4])
                .with_chunks(&[2, 2])
                .with_deflate(DeflateLevel::Four);
            builder.finish().unwrap()
        }
        LayoutKind::UnallocatedFill => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_unallocated_storage_for::<i32>(&[3, 4])
                .with_fill_value(42i32);
            builder.finish().unwrap()
        }
    }
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn byte_array_region_and_row_reads_match_expected_values_across_layouts(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let bytes: Vec<[u8; 3]> = (0..12u8).map(|i| [i, i + 10, i + 20]).collect();
    let fill = [9u8, 8, 7];
    let image = match layout {
        LayoutKind::Compact => {
            let raw: Vec<u8> = bytes.iter().flat_map(|value| *value).collect();
            compact_datasets_file(&[(
                "bin",
                <[u8; 3] as H5Element>::datatype().unwrap(),
                &[3, 4],
                &raw,
            )])
        }
        LayoutKind::Contiguous => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("bin")
                .with_data(&bytes)
                .with_shape(&[3, 4]);
            builder.finish().unwrap()
        }
        LayoutKind::Chunked => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("bin")
                .with_data(&bytes)
                .with_shape(&[3, 4])
                .with_chunks(&[2, 2]);
            builder.finish().unwrap()
        }
        LayoutKind::UnallocatedFill => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("bin")
                .with_unallocated_storage_for::<[u8; 3]>(&[3, 4])
                .with_fill_value(fill);
            builder.finish().unwrap()
        }
    };
    let expected = if layout == LayoutKind::UnallocatedFill {
        vec![fill; 4]
    } else {
        vec![bytes[5], bytes[6], bytes[9], bytes[10]]
    };
    let file = backend.open_image(image).unwrap();
    let dataset = file.dataset("bin").unwrap();
    assert_eq!(
        dataset
            .read_region::<[u8; 3]>(Hyperslab::new([1..3, 1..3]))
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset.read_rows::<[u8; 3]>(1..=2).unwrap(),
        dataset.read::<[u8; 3]>().unwrap()[4..12]
    );
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn fixed_ascii_region_and_row_reads_match_expected_values_across_layouts(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let ascii: Vec<FixedAscii<4>> = (0..12u8)
        .map(|i| FixedAscii::new(format!("k{i:02}")).unwrap())
        .collect();
    let fill = FixedAscii::<4>::new("nil").unwrap();
    let image = match layout {
        LayoutKind::Compact => {
            let raw: Vec<u8> = ascii.iter().flat_map(|value| *value.as_bytes()).collect();
            compact_datasets_file(&[(
                "asc",
                <FixedAscii<4> as H5Element>::datatype().unwrap(),
                &[3, 4],
                &raw,
            )])
        }
        LayoutKind::Contiguous => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("asc")
                .with_data(&ascii)
                .with_shape(&[3, 4]);
            builder.finish().unwrap()
        }
        LayoutKind::Chunked => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("asc")
                .with_data(&ascii)
                .with_shape(&[3, 4])
                .with_chunks(&[2, 2]);
            builder.finish().unwrap()
        }
        LayoutKind::UnallocatedFill => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("asc")
                .with_unallocated_storage_for::<FixedAscii<4>>(&[3, 4])
                .with_fill_value(fill);
            builder.finish().unwrap()
        }
    };
    let expected = if layout == LayoutKind::UnallocatedFill {
        vec![fill; 4]
    } else {
        vec![ascii[5], ascii[6], ascii[9], ascii[10]]
    };
    let file = backend.open_image(image).unwrap();
    let dataset = file.dataset("asc").unwrap();
    assert_eq!(
        dataset
            .read_region::<FixedAscii<4>>(Hyperslab::new([1..3, 1..3]))
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset.read_rows::<FixedAscii<4>>(1..).unwrap(),
        dataset.read::<FixedAscii<4>>().unwrap()[4..12]
    );
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn fixed_string_region_and_row_reads_match_expected_values_across_layouts(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let strings = [
        "s00", "s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s10", "s11",
    ];
    let image = match layout {
        LayoutKind::Compact => {
            let raw: Vec<u8> = strings
                .iter()
                .flat_map(|s| {
                    let mut slot = [0u8; 4];
                    slot[..s.len()].copy_from_slice(s.as_bytes());
                    slot
                })
                .collect();
            compact_datasets_file(&[(
                "fixed_str",
                Datatype::String(StringType::new(
                    const { NonZeroU32::new(4).unwrap() },
                    StringPadding::NullPad,
                    CharacterSet::Utf8,
                )),
                &[3, 4],
                &raw,
            )])
        }
        LayoutKind::Contiguous => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("fixed_str")
                .with_strings(&strings)
                .unwrap()
                .with_shape(&[3, 4]);
            builder.finish().unwrap()
        }
        LayoutKind::Chunked => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("fixed_str")
                .with_strings(&strings)
                .unwrap()
                .with_shape(&[3, 4])
                .with_chunks(&[2, 2]);
            builder.finish().unwrap()
        }
        LayoutKind::UnallocatedFill => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("fixed_str")
                .with_unallocated_storage_for::<FixedAscii<4>>(&[3, 4])
                .with_fill_value(FixedAscii::<4>::new("zzz").unwrap());
            builder.finish().unwrap()
        }
    };
    let expected: Vec<String> = if layout == LayoutKind::UnallocatedFill {
        vec!["zzz".into(); 4]
    } else {
        [strings[5], strings[6], strings[9], strings[10]]
            .into_iter()
            .map(str::to_owned)
            .collect()
    };
    let file = backend.open_image(image).unwrap();
    let dataset = file.dataset("fixed_str").unwrap();
    assert_eq!(
        dataset
            .read_string_region(Hyperslab::new([1..3, 1..3]))
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset.read_string_rows(1..3).unwrap(),
        dataset.read_string().unwrap()[4..12]
    );
}

#[rstest]
#[case::contiguous(VariableLengthLayoutKind::Contiguous)]
#[case::chunked(VariableLengthLayoutKind::Chunked)]
#[case::unallocated_fill(VariableLengthLayoutKind::UnallocatedFill)]
fn variable_length_string_region_and_row_reads_match_expected_values(
    #[case] layout: VariableLengthLayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let strings = [
        "s00", "s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s10", "s11",
    ];
    let mut builder = FileBuilder::new();
    match layout {
        VariableLengthLayoutKind::Contiguous => {
            builder
                .create_dataset("vlen_str")
                .with_vlen_strings(&strings)
                .with_shape(&[3, 4]);
        }
        VariableLengthLayoutKind::Chunked => {
            builder
                .create_dataset("vlen_str")
                .with_vlen_strings(&strings)
                .with_shape(&[3, 4])
                .with_chunks(&[2, 2]);
        }
        VariableLengthLayoutKind::UnallocatedFill => {
            builder.create_dataset("vlen_str").with_unallocated_storage(
                Datatype::VariableLength(VariableLengthType::String(
                    VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
                )),
                &[3, 4],
            );
        }
    }
    let expected: Vec<String> = if layout == VariableLengthLayoutKind::UnallocatedFill {
        vec![String::new(); 4]
    } else {
        [strings[5], strings[6], strings[9], strings[10]]
            .into_iter()
            .map(str::to_owned)
            .collect()
    };
    let file = backend.open_image(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("vlen_str").unwrap();
    assert_eq!(
        dataset
            .read_string_region(Hyperslab::new([1..3, 1..3]))
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset.read_string_rows(1..3).unwrap(),
        dataset.read_string().unwrap()[4..12]
    );
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum VariableLengthLayoutKind {
    Chunked,
    Contiguous,
    UnallocatedFill,
}

#[test]
fn empty_generic_region_and_row_reads_check_datatype_compatibility() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("ints")
        .with_data(&[1i32, 2, 3, 4])
        .with_shape(&[2, 2]);
    builder
        .create_dataset("bytes")
        .with_data(&[[1u8, 2, 3], [4, 5, 6]])
        .with_shape(&[2, 1]);
    builder
        .create_dataset("ascii")
        .with_data(&[
            FixedAscii::<4>::new("ab").unwrap(),
            FixedAscii::<4>::new("cd").unwrap(),
        ])
        .with_shape(&[2, 1]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let ints = file.dataset("ints").unwrap();
    assert_eq!(
        ints.read_region::<i32>([0..0, 0..2]).unwrap(),
        Vec::<i32>::new()
    );
    assert_eq!(ints.read_rows::<f64>(2..2).unwrap(), Vec::<f64>::new());
    let Error::Format(ints_as_bytes) = ints.read_region::<[u8; 4]>([0..0, 0..2]).unwrap_err()
    else {
        panic!("expected TypeMismatch for reading i32 as [u8; 4]");
    };
    assert_eq!(
        ints_as_bytes,
        FormatError::TypeMismatch {
            expected: "one-dimensional array of full-width unsigned bytes with matching width",
            actual: "fixed-point",
        }
    );
    let Error::Format(ints_as_ascii) = ints.read_rows::<FixedAscii<4>>(0..0).unwrap_err() else {
        panic!("expected TypeMismatch for reading i32 as FixedAscii<4>");
    };
    assert_eq!(
        ints_as_ascii,
        FormatError::TypeMismatch {
            expected: "null-padded ASCII string with matching width",
            actual: "fixed-point",
        }
    );

    let bytes = file.dataset("bytes").unwrap();
    assert_eq!(
        bytes.read_region::<[u8; 3]>([0..0, 0..1]).unwrap(),
        Vec::<[u8; 3]>::new()
    );
    let Error::Format(bytes_wrong_width) = bytes.read_region::<[u8; 4]>([0..0, 0..1]).unwrap_err()
    else {
        panic!("expected TypeMismatch for reading [u8; 3] as [u8; 4]");
    };
    assert_eq!(
        bytes_wrong_width,
        FormatError::TypeMismatch {
            expected: "one-dimensional array of full-width unsigned bytes with matching width",
            actual: "array",
        }
    );
    let Error::Format(bytes_as_u8) = bytes.read_rows::<u8>(0..0).unwrap_err() else {
        panic!("expected TypeMismatch for reading [u8; 3] as u8");
    };
    assert_eq!(
        bytes_as_u8,
        FormatError::TypeMismatch {
            expected: "numeric",
            actual: "array",
        }
    );

    let ascii = file.dataset("ascii").unwrap();
    assert_eq!(
        ascii.read_rows::<FixedAscii<4>>(0..0).unwrap(),
        Vec::<FixedAscii<4>>::new()
    );
    let Error::Format(ascii_wrong_width) = ascii
        .read_region::<FixedAscii<5>>([0..0, 0..1])
        .unwrap_err()
    else {
        panic!("expected TypeMismatch for reading FixedAscii<4> as FixedAscii<5>");
    };
    assert_eq!(
        ascii_wrong_width,
        FormatError::TypeMismatch {
            expected: "null-padded ASCII string with matching width",
            actual: "string",
        }
    );
    let Error::Format(ascii_as_i32) = ascii.read_rows::<i32>(0..0).unwrap_err() else {
        panic!("expected TypeMismatch for reading FixedAscii<4> as i32");
    };
    assert_eq!(
        ascii_as_i32,
        FormatError::TypeMismatch {
            expected: "numeric",
            actual: "string",
        }
    );
}

#[expect(
    clippy::reversed_empty_ranges,
    reason = "constructs inverted ranges to verify rejection"
)]
#[test]
fn read_region_and_read_rows_reject_invalid_ranges_without_clamping() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("matrix")
        .with_data(&(0..30i32).collect::<Vec<_>>())
        .with_shape(&[5, 6]);
    builder
        .create_dataset("labels")
        .with_vlen_strings(&vec!["x"; 30])
        .with_shape(&[5, 6]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let matrix = file.dataset("matrix").unwrap();
    let labels = file.dataset("labels").unwrap();

    let region_cases: Vec<(Hyperslab, FormatError)> = vec![
        (
            Hyperslab::new((0..1,)),
            FormatError::RegionRankMismatch {
                rank: 2,
                start: 1,
                count: 1,
            },
        ),
        (
            Hyperslab::starting_at(&[0]).with_count(&[1, 1]),
            FormatError::RegionRankMismatch {
                rank: 2,
                start: 1,
                count: 2,
            },
        ),
        (
            Hyperslab::starting_at(&[0; 33]),
            FormatError::RegionRankMismatch {
                rank: 2,
                start: 33,
                count: 33,
            },
        ),
        (
            Hyperslab::from(core::array::from_fn::<_, 33, _>(|_| 0..1)),
            FormatError::RegionRankMismatch {
                rank: 2,
                start: 33,
                count: 33,
            },
        ),
        (
            Hyperslab::new([6..6, 0..1]),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 6,
                count: 0,
                extent: 5,
            },
        ),
        (
            Hyperslab::new((0..5, 0..=6)),
            FormatError::RegionOutOfBounds {
                dimension: 1,
                start: 0,
                count: 7,
                extent: 6,
            },
        ),
        (
            Hyperslab::new((6.., ..)),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 6,
                count: 0,
                extent: 5,
            },
        ),
        (
            Hyperslab::new((u64::MAX.., ..)),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: u64::MAX,
                count: 0,
                extent: 5,
            },
        ),
        (
            Hyperslab::new([5..3, 0..1]),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(5),
                end: Bound::Excluded(3),
            },
        ),
        (
            Hyperslab::new((0..2, 5..=4)),
            FormatError::InvalidRegionRange {
                dimension: 1,
                start: Bound::Included(5),
                end: Bound::Included(4),
            },
        ),
        (
            Hyperslab::new((..=u64::MAX, ..)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Unbounded,
                end: Bound::Included(u64::MAX),
            },
        ),
        (
            Hyperslab::new((u64::MAX..=u64::MAX, ..)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(u64::MAX),
                end: Bound::Included(u64::MAX),
            },
        ),
    ];

    for (slab, expected) in region_cases {
        let Error::Format(actual) = matrix.read_region::<i32>(slab).unwrap_err() else {
            panic!("expected format error for read_region({slab:?})");
        };
        assert_eq!(actual, expected, "read_region({slab:?})");
        let Error::Format(actual_raw) = matrix.read_raw_region(slab).unwrap_err() else {
            panic!("expected format error for read_raw_region({slab:?})");
        };
        assert_eq!(actual_raw, expected, "read_raw_region({slab:?})");
        let Error::Format(actual_str) = labels.read_string_region(slab).unwrap_err() else {
            panic!("expected format error for read_string_region({slab:?})");
        };
        assert_eq!(actual_str, expected, "read_string_region({slab:?})");
    }

    let row_cases = [
        (
            (Bound::Included(0), Bound::Excluded(6)),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 6,
                extent: 5,
            },
        ),
        (
            (Bound::Included(0), Bound::Included(5)),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 6,
                extent: 5,
            },
        ),
        (
            (Bound::Included(6), Bound::Excluded(6)),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 6,
                count: 0,
                extent: 5,
            },
        ),
        (
            (Bound::Included(6), Bound::Unbounded),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 6,
                count: 0,
                extent: 5,
            },
        ),
        (
            (Bound::Included(5), Bound::Excluded(3)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(5),
                end: Bound::Excluded(3),
            },
        ),
        (
            (Bound::Included(5), Bound::Included(4)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(5),
                end: Bound::Included(4),
            },
        ),
        (
            (Bound::Unbounded, Bound::Included(u64::MAX)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Unbounded,
                end: Bound::Included(u64::MAX),
            },
        ),
        (
            (Bound::Included(u64::MAX), Bound::Included(u64::MAX)),
            FormatError::InvalidRegionRange {
                dimension: 0,
                start: Bound::Included(u64::MAX),
                end: Bound::Included(u64::MAX),
            },
        ),
    ];

    for (range, expected) in row_cases {
        let Error::Format(actual) = matrix.read_rows::<i32>(range).unwrap_err() else {
            panic!("expected format error for read_rows({range:?})");
        };
        assert_eq!(actual, expected, "read_rows({range:?})");
        let Error::Format(actual_raw) = matrix.read_raw_rows(range).unwrap_err() else {
            panic!("expected format error for read_raw_rows({range:?})");
        };
        assert_eq!(actual_raw, expected, "read_raw_rows({range:?})");
        let Error::Format(actual_str) = labels.read_string_rows(range).unwrap_err() else {
            panic!("expected format error for read_string_rows({range:?})");
        };
        assert_eq!(actual_str, expected, "read_string_rows({range:?})");
    }
}

#[test]
fn read_region_and_read_rows_read_scalar_null_and_rank_32_and_reject_rank_33() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("scalar")
        .with_data(&[42.5f64])
        .with_shape(&[]);
    let mut shape_32 = [1u64; 32];
    shape_32[0] = 2;
    shape_32[31] = 2;
    builder
        .create_dataset("rank32")
        .with_data(&[10i32, 20, 30, 40])
        .with_shape(&shape_32);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let scalar = file.dataset("scalar").unwrap();
    let empty_ranges: [RangeFull; 0] = [];
    assert_eq!(scalar.read_region::<f64>(empty_ranges).unwrap(), [42.5]);
    assert_eq!(scalar.read_region::<f64>(()).unwrap(), [42.5]);
    assert_eq!(
        scalar
            .read_region::<f64>(Hyperslab::starting_at(&[]))
            .unwrap(),
        [42.5]
    );
    assert_eq!(scalar.read_rows::<f64>(..).unwrap(), [42.5]);
    assert_eq!(scalar.read_rows::<f64>(0..1).unwrap(), [42.5]);
    assert_eq!(scalar.read_rows::<f64>(0..=0).unwrap(), [42.5]);
    assert_eq!(scalar.read_rows::<f64>(1..1).unwrap(), Vec::<f64>::new());
    let Error::Format(scalar_rank_err) = scalar.read_region::<f64>((0..1,)).unwrap_err() else {
        panic!("expected format error");
    };
    assert_eq!(
        scalar_rank_err,
        FormatError::RegionRankMismatch {
            rank: 0,
            start: 1,
            count: 1,
        }
    );
    let Error::Format(scalar_row_err) = scalar.read_rows::<f64>(0..2).unwrap_err() else {
        panic!("expected format error");
    };
    assert_eq!(
        scalar_row_err,
        FormatError::RegionOutOfBounds {
            dimension: 0,
            start: 0,
            count: 2,
            extent: 1,
        }
    );

    let rank32 = file.dataset("rank32").unwrap();
    let ranges_32: [Range<u64>; 32] = core::array::from_fn(|dimension| match dimension {
        0 | 31 => 1..2,
        _ => 0..1,
    });
    assert_eq!(rank32.read_region::<i32>(ranges_32).unwrap(), [40]);
    let mut start_32 = [0u64; 32];
    start_32[0] = 1;
    let mut count_32 = [1u64; 32];
    count_32[31] = 2;
    assert_eq!(
        rank32
            .read_region::<i32>(Hyperslab::starting_at(&start_32).with_count(&count_32))
            .unwrap(),
        [30, 40]
    );

    let null_file = File::from_bytes(null_dataspace_file()).unwrap();
    let null_ds = null_file.dataset("d").unwrap();
    assert_eq!(
        null_ds.read_region::<f64>(empty_ranges).unwrap(),
        Vec::<f64>::new()
    );
    assert_eq!(null_ds.read_region::<f64>(()).unwrap(), Vec::<f64>::new());
    assert_eq!(null_ds.read_rows::<f64>(..).unwrap(), Vec::<f64>::new());
    assert_eq!(null_ds.read_rows::<f64>(0..0).unwrap(), Vec::<f64>::new());
    let Error::Format(null_row_err) = null_ds.read_rows::<f64>(0..1).unwrap_err() else {
        panic!("expected format error");
    };
    assert_eq!(
        null_row_err,
        FormatError::RegionOutOfBounds {
            dimension: 0,
            start: 0,
            count: 1,
            extent: 0,
        }
    );

    let rank33_file = File::from_bytes(empty_row_file(&[1u64; 33], "unallocated")).unwrap();
    let rank33_ds = rank33_file.dataset("d").unwrap();
    let Error::Format(rank33_err) = rank33_ds
        .read_region::<f64>(Hyperslab::starting_at(&[0; 33]))
        .unwrap_err()
    else {
        panic!("expected format error");
    };
    assert_eq!(
        rank33_err,
        FormatError::DatasetRankUnsupported {
            rank: 33,
            maximum: 32,
        }
    );
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated typed row readers preserve clamping"
)]
fn monomorphic_typed_row_readers_preserve_clamping() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[1i32, 2, 3, 4, 5]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let ds = file.dataset("values").unwrap();

    assert_eq!(ds.read_f64_rows(3, 10).unwrap(), [4.0, 5.0]);
    assert_eq!(ds.read_f32_rows(3, 10).unwrap(), [4.0, 5.0]);
    assert_eq!(ds.read_i8_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_i16_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_i32_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_i64_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_u8_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_u16_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_u32_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_u64_rows(3, 10).unwrap(), [4, 5]);
    assert_eq!(ds.read_i32_rows(10, 5).unwrap(), Vec::<i32>::new());
    assert_eq!(ds.read_i32_rows(0, u64::MAX).unwrap(), [1, 2, 3, 4, 5]);
    assert_eq!(
        ds.read_f64_rows(u64::MAX, u64::MAX).unwrap(),
        Vec::<f64>::new()
    );

    let Error::Format(strict_err) = ds.read_rows::<i32>(3..13).unwrap_err() else {
        panic!("expected format error");
    };
    assert_eq!(
        strict_err,
        FormatError::RegionOutOfBounds {
            dimension: 0,
            start: 3,
            count: 10,
            extent: 5,
        }
    );
}

#[rstest]
#[case::compact(LayoutKind::Compact)]
#[case::contiguous(LayoutKind::Contiguous)]
#[case::chunked(LayoutKind::Chunked)]
#[case::unallocated_fill(LayoutKind::UnallocatedFill)]
fn strided_region_reads_match_expected_elements_across_layouts_types_and_backends(
    #[case] layout: LayoutKind,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let shape = [6u64, 7u64];
    let total = 42usize;
    let numeric: Vec<i32> = (0..total as i32).collect();
    let bytes: Vec<[u8; 3]> = (0..total as u8).map(|i| [i, i + 50, i + 100]).collect();
    let ascii: Vec<FixedAscii<4>> = (0..total as u8)
        .map(|i| FixedAscii::new(format!("a{i:02}")).unwrap())
        .collect();
    let strings: Vec<String> = (0..total).map(|i| format!("s{i:02}")).collect();
    let string_refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let fill_i32 = -77i32;
    let fill_bytes = [7u8, 6, 5];
    let fill_ascii = FixedAscii::<4>::new("nil").unwrap();

    let image = match layout {
        LayoutKind::Compact => {
            let num_raw: Vec<u8> = numeric.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bin_raw: Vec<u8> = bytes.iter().flat_map(|v| *v).collect();
            let asc_raw: Vec<u8> = ascii.iter().flat_map(|v| *v.as_bytes()).collect();
            let str_raw: Vec<u8> = string_refs
                .iter()
                .flat_map(|s| {
                    let mut slot = [0u8; 4];
                    slot[..s.len()].copy_from_slice(s.as_bytes());
                    slot
                })
                .collect();
            compact_datasets_file(&[
                ("num", Datatype::i32(), &shape, &num_raw),
                (
                    "bin",
                    <[u8; 3] as H5Element>::datatype().unwrap(),
                    &shape,
                    &bin_raw,
                ),
                (
                    "asc",
                    <FixedAscii<4> as H5Element>::datatype().unwrap(),
                    &shape,
                    &asc_raw,
                ),
                (
                    "fixed_str",
                    Datatype::String(StringType::new(
                        const { NonZeroU32::new(4).unwrap() },
                        StringPadding::NullPad,
                        CharacterSet::Utf8,
                    )),
                    &shape,
                    &str_raw,
                ),
            ])
        }
        LayoutKind::Contiguous => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_data(&numeric)
                .with_shape(&shape);
            builder
                .create_dataset("bin")
                .with_data(&bytes)
                .with_shape(&shape);
            builder
                .create_dataset("asc")
                .with_data(&ascii)
                .with_shape(&shape);
            builder
                .create_dataset("fixed_str")
                .with_strings(&string_refs)
                .unwrap()
                .with_shape(&shape);
            builder
                .create_dataset("vlen_str")
                .with_vlen_strings(&string_refs)
                .with_shape(&shape);
            builder.finish().unwrap()
        }
        LayoutKind::Chunked => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_data(&numeric)
                .with_shape(&shape)
                .with_chunks(&[2, 3])
                .with_shuffle()
                .with_deflate(DeflateLevel::Four)
                .with_fletcher32();
            builder
                .create_dataset("bin")
                .with_data(&bytes)
                .with_shape(&shape)
                .with_chunks(&[2, 3]);
            builder
                .create_dataset("asc")
                .with_data(&ascii)
                .with_shape(&shape)
                .with_chunks(&[2, 3]);
            builder
                .create_dataset("fixed_str")
                .with_strings(&string_refs)
                .unwrap()
                .with_shape(&shape)
                .with_chunks(&[2, 3]);
            builder
                .create_dataset("vlen_str")
                .with_vlen_strings(&string_refs)
                .with_shape(&shape)
                .with_chunks(&[2, 3]);
            builder.finish().unwrap()
        }
        LayoutKind::UnallocatedFill => {
            let mut builder = FileBuilder::new();
            builder
                .create_dataset("num")
                .with_unallocated_storage_for::<i32>(&shape)
                .with_fill_value(fill_i32);
            builder
                .create_dataset("bin")
                .with_unallocated_storage_for::<[u8; 3]>(&shape)
                .with_fill_value(fill_bytes);
            builder
                .create_dataset("asc")
                .with_unallocated_storage_for::<FixedAscii<4>>(&shape)
                .with_fill_value(fill_ascii);
            builder
                .create_dataset("fixed_str")
                .with_unallocated_storage_for::<FixedAscii<4>>(&shape)
                .with_fill_value(FixedAscii::<4>::new("zzz").unwrap());
            builder.create_dataset("vlen_str").with_unallocated_storage(
                Datatype::VariableLength(VariableLengthType::String(
                    VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
                )),
                &shape,
            );
            builder.finish().unwrap()
        }
    };
    let file = backend.open_image(image).unwrap();

    let indices = [8usize, 10, 12, 22, 24, 26, 36, 38, 40];
    let range_slab = Hyperslab::new((1..6, 1..=5)).with_stride(&[2, 2]);
    let open_slab = Hyperslab::starting_at(&[1, 1]).with_stride(&[2, 2]);
    let count_slab = Hyperslab::starting_at(&[1, 1])
        .with_count(&[3, 3])
        .with_stride(&[2, 2]);

    let expected_num: Vec<i32> = if layout == LayoutKind::UnallocatedFill {
        vec![fill_i32; indices.len()]
    } else {
        indices.iter().map(|&idx| numeric[idx]).collect()
    };
    let expected_raw: Vec<u8> = expected_num
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let expected_bin: Vec<[u8; 3]> = if layout == LayoutKind::UnallocatedFill {
        vec![fill_bytes; indices.len()]
    } else {
        indices.iter().map(|&idx| bytes[idx]).collect()
    };
    let expected_asc: Vec<FixedAscii<4>> = if layout == LayoutKind::UnallocatedFill {
        vec![fill_ascii; indices.len()]
    } else {
        indices.iter().map(|&idx| ascii[idx]).collect()
    };
    let expected_fixed_str: Vec<String> = if layout == LayoutKind::UnallocatedFill {
        vec!["zzz".into(); indices.len()]
    } else {
        indices.iter().map(|&idx| strings[idx].clone()).collect()
    };
    let expected_vlen_str: Vec<String> = if layout == LayoutKind::UnallocatedFill {
        vec![String::new(); indices.len()]
    } else {
        indices.iter().map(|&idx| strings[idx].clone()).collect()
    };

    let num = file.dataset("num").unwrap();
    for slab in [range_slab, count_slab] {
        assert_eq!(num.read_raw_region(slab).unwrap(), expected_raw);
        assert_eq!(num.read_region::<i32>(slab).unwrap(), expected_num);
        assert_eq!(
            num.read_region::<f64>(slab).unwrap(),
            expected_num
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>()
        );
    }
    let open_indices = [8usize, 10, 12, 22, 24, 26, 36, 38, 40];
    let expected_open_num: Vec<i32> = if layout == LayoutKind::UnallocatedFill {
        vec![fill_i32; open_indices.len()]
    } else {
        open_indices.iter().map(|&idx| numeric[idx]).collect()
    };
    assert_eq!(
        num.read_region::<i32>(open_slab).unwrap(),
        expected_open_num
    );

    let bin = file.dataset("bin").unwrap();
    assert_eq!(
        bin.read_region::<[u8; 3]>(range_slab).unwrap(),
        expected_bin
    );
    assert_eq!(
        bin.read_region::<[u8; 3]>(count_slab).unwrap(),
        expected_bin
    );

    let asc = file.dataset("asc").unwrap();
    assert_eq!(
        asc.read_region::<FixedAscii<4>>(range_slab).unwrap(),
        expected_asc
    );
    assert_eq!(
        asc.read_region::<FixedAscii<4>>(count_slab).unwrap(),
        expected_asc
    );

    let fixed_str = file.dataset("fixed_str").unwrap();
    assert_eq!(
        fixed_str.read_string_region(range_slab).unwrap(),
        expected_fixed_str
    );
    assert_eq!(
        fixed_str.read_string_region(count_slab).unwrap(),
        expected_fixed_str
    );

    if layout != LayoutKind::Compact {
        let vlen_str = file.dataset("vlen_str").unwrap();
        assert_eq!(
            vlen_str.read_string_region(range_slab).unwrap(),
            expected_vlen_str
        );
        assert_eq!(
            vlen_str.read_string_region(count_slab).unwrap(),
            expected_vlen_str
        );
    }
    drop(fixed_str);
    drop(asc);
    drop(bin);
    drop(num);
    drop(file);
}

#[rstest]
fn strided_1d_and_3d_range_and_count_selections_match_stepped_coordinates(
    #[values(false, true)] chunked: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Source, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let values_1d: Vec<u32> = (0..1000).collect();
    let values_3d: Vec<i32> = (0..5 * 6 * 7).collect();
    let image = {
        let mut builder = FileBuilder::new();
        let d1 = builder.create_dataset("line");
        d1.with_data(&values_1d).with_shape(&[1000]);
        if chunked {
            d1.with_chunks(&[37]).with_deflate(DeflateLevel::Four);
        }
        let d3 = builder.create_dataset("cube");
        d3.with_data(&values_3d).with_shape(&[5, 6, 7]);
        if chunked {
            d3.with_chunks(&[2, 2, 3]).with_deflate(DeflateLevel::Four);
        }
        builder.finish().unwrap()
    };
    let file = backend.open_image(image).unwrap();

    let line = file.dataset("line").unwrap();
    let every_ten: Vec<u32> = (0..1000u32).step_by(10).collect();
    assert_eq!(
        line.read_region::<u32>(Hyperslab::new((0..1000,)).with_stride(&[10]))
            .unwrap(),
        every_ten
    );
    assert_eq!(
        line.read_region::<u32>(Hyperslab::new((0..10,)).with_stride(&[3]))
            .unwrap(),
        [0, 3, 6, 9]
    );
    assert_eq!(
        line.read_region::<u32>(Hyperslab::new((1..=7,)).with_stride(&[2]))
            .unwrap(),
        [1, 3, 5, 7]
    );
    let from_5: Vec<u32> = (5..1000u32).step_by(3).collect();
    assert_eq!(
        line.read_region::<u32>(Hyperslab::new((5..,)).with_stride(&[3]))
            .unwrap(),
        from_5
    );
    assert_eq!(
        line.read_region::<u32>(Hyperslab::starting_at(&[5]).with_stride(&[3]))
            .unwrap(),
        from_5
    );

    let cube = file.dataset("cube").unwrap();
    let mut expected_3d = Vec::new();
    for x in (0..5usize).step_by(2) {
        for y in (1..6usize).step_by(2) {
            for z in (1..=6usize).step_by(3) {
                expected_3d.push((x * 6 * 7 + y * 7 + z) as i32);
            }
        }
    }
    assert_eq!(
        cube.read_region::<i32>(Hyperslab::new((0..5, 1.., 1..=6)).with_stride(&[2, 2, 3]))
            .unwrap(),
        expected_3d
    );
    assert_eq!(
        cube.read_region::<i32>(
            Hyperslab::starting_at(&[0, 1, 1])
                .with_count(&[3, 3, 2])
                .with_stride(&[2, 2, 3])
        )
        .unwrap(),
        expected_3d
    );
    drop(cube);
    drop(line);
    drop(file);
}

#[rstest]
fn stride_exceeding_chunk_dimension_reads_only_intersecting_chunks(
    #[values(false, true)] index_cache_enabled: bool,
) {
    let values: Vec<u32> = (0..100).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("line")
        .with_data(&values)
        .with_shape(&[100])
        .with_chunks(&[4])
        .with_deflate(DeflateLevel::Four);
    let bytes = builder.finish().unwrap();

    let reads = Arc::new(Mutex::new(Vec::new()));
    let file = File::from_source(RecordingRowSource {
        inner: ReadSeekSource::new(Cursor::new(bytes)).unwrap(),
        reads: Arc::clone(&reads),
    })
    .unwrap();
    let cache = if index_cache_enabled {
        ChunkCacheConfig::new()
    } else {
        ChunkCacheConfig::disabled()
    };
    let dataset = file
        .dataset_with_options(
            "line",
            DatasetAccessProperties::new().with_chunk_cache(cache),
        )
        .unwrap();
    let chunks = dataset.chunks().unwrap();
    let hit_chunks: Vec<_> = chunks
        .iter()
        .filter(|chunk| [0, 20, 40, 60, 80].contains(&chunk.offset()[0]))
        .collect();
    assert_eq!(hit_chunks.len(), 5);
    let all_payload_ranges: Vec<_> = chunks
        .iter()
        .map(|chunk| chunk.address().get()..chunk.address().get() + chunk.storage_size())
        .collect();

    reads.lock().unwrap().clear();
    dataset.reset_chunk_cache_stats();
    let slab = Hyperslab::starting_at(&[2])
        .with_count(&[5])
        .with_stride(&[20]);
    assert_eq!(
        dataset.read_region::<u32>(slab).unwrap(),
        [2, 22, 42, 62, 82]
    );

    let payload_reads: Vec<_> = reads
        .lock()
        .unwrap()
        .iter()
        .copied()
        .filter(|&(offset, length)| {
            all_payload_ranges
                .iter()
                .any(|range| offset < range.end && offset + length as u64 > range.start)
        })
        .collect();
    let expected_reads: Vec<_> = hit_chunks
        .iter()
        .map(|chunk| {
            (
                chunk.address().get(),
                usize::try_from(chunk.storage_size()).unwrap(),
            )
        })
        .collect();
    assert_eq!(payload_reads, expected_reads);

    let stats = dataset.chunk_cache_stats();
    if index_cache_enabled {
        assert_eq!(stats.cached_chunks(), 5);
        assert_eq!(stats.misses(), 5);
    } else {
        assert_eq!(stats.cached_chunks(), 0);
    }
}

#[test]
fn strided_btree_v1_read_combines_allocated_chunks_and_fill_values() {
    let bytes = sparse_high_row_file(4, 2);
    let file = File::from_bytes(bytes).unwrap();
    let dataset = file
        .dataset_with_options(
            "d",
            DatasetAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled()),
        )
        .unwrap();

    let hit_and_unallocated = Hyperslab::starting_at(&[HIGH_ROW, 1])
        .with_count(&[3, 2])
        .with_stride(&[5, 2]);
    assert_eq!(
        dataset.read_region::<f64>(hit_and_unallocated).unwrap(),
        [102.0, 104.0, 122.0, 124.0, 0.0, 0.0]
    );

    let only_unallocated = Hyperslab::starting_at(&[10, 0])
        .with_count(&[2, 2])
        .with_stride(&[100, 2]);
    assert_eq!(
        dataset.read_region::<f64>(only_unallocated).unwrap(),
        [0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn strided_reads_support_scalar_null_and_rank_32_and_reject_virtual_layout() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("scalar")
        .with_data(&[42.5f64])
        .with_shape(&[]);
    let mut shape_32 = [1u64; 32];
    shape_32[0] = 5;
    shape_32[31] = 4;
    let data_32: Vec<i32> = (0..20).collect();
    builder
        .create_dataset("rank32")
        .with_data(&data_32)
        .with_shape(&shape_32);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let scalar = file.dataset("scalar").unwrap();
    let empty_ranges: [RangeFull; 0] = [];
    assert_eq!(
        scalar
            .read_region::<f64>(Hyperslab::new(empty_ranges).with_stride(&[]))
            .unwrap(),
        [42.5]
    );
    assert_eq!(
        scalar
            .read_region::<f64>(Hyperslab::new(()).with_stride(&[]))
            .unwrap(),
        [42.5]
    );

    let rank32 = file.dataset("rank32").unwrap();
    let mut strides_32 = [1u64; 32];
    strides_32[0] = 2;
    strides_32[31] = 3;
    let ranges_32: [RangeFull; 32] = core::array::from_fn(|_| ..);
    assert_eq!(
        rank32
            .read_region::<i32>(Hyperslab::from(ranges_32).with_stride(&strides_32))
            .unwrap(),
        [0, 3, 8, 11, 16, 19]
    );

    let null_file = File::from_bytes(null_dataspace_file()).unwrap();
    let null_ds = null_file.dataset("d").unwrap();
    assert_eq!(
        null_ds
            .read_region::<f64>(Hyperslab::new(()).with_stride(&[]))
            .unwrap(),
        Vec::<f64>::new()
    );

    let virtual_file = File::from_bytes(virtual_dataset_file()).unwrap();
    let virtual_ds = virtual_file.dataset("d").unwrap();
    let Error::Format(virtual_err) = virtual_ds
        .read_region::<f64>(Hyperslab::new((0..4,)).with_stride(&[2]))
        .unwrap_err()
    else {
        panic!("expected format error for virtual dataset");
    };
    assert_eq!(virtual_err, FormatError::UnsupportedVirtualLayout);
}

#[test]
fn strided_region_reads_reject_invalid_strides_and_bounds_without_clamping() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("matrix")
        .with_data(&(0..30i32).collect::<Vec<_>>())
        .with_shape(&[5, 6]);
    builder
        .create_dataset("labels")
        .with_vlen_strings(&vec!["x"; 30])
        .with_shape(&[5, 6]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let matrix = file.dataset("matrix").unwrap();
    let labels = file.dataset("labels").unwrap();

    let cases: Vec<(Hyperslab, FormatError)> = vec![
        (
            Hyperslab::new([0..5, 0..6]).with_stride(&[0, 1]),
            FormatError::ZeroRegionStride { dimension: 0 },
        ),
        (
            Hyperslab::new([0..0, 0..6]).with_stride(&[1, 0]),
            FormatError::ZeroRegionStride { dimension: 1 },
        ),
        (
            Hyperslab::new([0..5, 0..6]).with_stride(&[2]),
            FormatError::RegionStrideRankMismatch { rank: 2, stride: 1 },
        ),
        (
            Hyperslab::new([0..5, 0..6]).with_stride(&[2, 2, 2]),
            FormatError::RegionStrideRankMismatch { rank: 2, stride: 3 },
        ),
        (
            Hyperslab::new([0..5, 0..6]).with_stride(&[1; 33]),
            FormatError::RegionStrideRankMismatch {
                rank: 2,
                stride: 33,
            },
        ),
        (
            Hyperslab::starting_at(&[1, 0])
                .with_count(&[3, 1])
                .with_stride(&[2, 1]),
            FormatError::StridedRegionOutOfBounds {
                dimension: 0,
                start: 1,
                count: 3,
                stride: 2,
                extent: 5,
            },
        ),
        (
            Hyperslab::starting_at(&[0, 1])
                .with_count(&[1, u64::MAX])
                .with_stride(&[1, 2]),
            FormatError::StridedRegionOutOfBounds {
                dimension: 1,
                start: 1,
                count: u64::MAX,
                stride: 2,
                extent: 6,
            },
        ),
        (
            Hyperslab::new([0..6, 0..6]).with_stride(&[3, 1]),
            FormatError::RegionOutOfBounds {
                dimension: 0,
                start: 0,
                count: 6,
                extent: 5,
            },
        ),
    ];

    for (slab, expected) in cases {
        let Error::Format(actual) = matrix.read_region::<i32>(slab).unwrap_err() else {
            panic!("expected format error for read_region({slab:?})");
        };
        assert_eq!(actual, expected, "read_region({slab:?})");
        let Error::Format(actual_raw) = matrix.read_raw_region(slab).unwrap_err() else {
            panic!("expected format error for read_raw_region({slab:?})");
        };
        assert_eq!(actual_raw, expected, "read_raw_region({slab:?})");
        let Error::Format(actual_str) = labels.read_string_region(slab).unwrap_err() else {
            panic!("expected format error for read_string_region({slab:?})");
        };
        assert_eq!(actual_str, expected, "read_string_region({slab:?})");
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LayoutKind {
    Chunked,
    Compact,
    Contiguous,
    UnallocatedFill,
}

fn compact_datasets_file(datasets: &[(&str, Datatype, &[u64], &[u8])]) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let mut links = Vec::with_capacity(datasets.len());
    for &(name, ref datatype, shape, raw) in datasets {
        let encoded_type = hdf5_pure_format::__private::serialize_datatype(datatype).unwrap();
        let header = image.append(
            &Header::new()
                .messages([
                    Message::new(
                        MessageType::DATASPACE,
                        &dataspace::v2(
                            u8::try_from(shape.len()).unwrap(),
                            dataspace::Flags::NONE,
                            dataspace::Kind::SIMPLE,
                            shape,
                            None,
                        ),
                    ),
                    Message::new(MessageType::DATATYPE, &encoded_type),
                    Message::new(MessageType::DATA_LAYOUT, &data_layout::compact(raw)),
                ])
                .build(),
        );
        links.push(HardLink::new(name, header as u64).build(Widths::EIGHT));
    }
    let mut root_header = Header::new();
    for link in &links {
        root_header = root_header.message(Message::new(MessageType::LINK, link));
    }
    let root = image.append(&root_header.build());
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

fn virtual_dataset_file() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let dataset = image.append(
        &Header::new()
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(
                        1,
                        dataspace::Flags::NONE,
                        dataspace::Kind::SIMPLE,
                        &[4],
                        None,
                    ),
                ),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(MessageType::DATA_LAYOUT, &data_layout::virtual_storage()),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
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
    image.build()
}

fn null_dataspace_file() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let dataset = image.append(
        &Header::new()
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(0, dataspace::Flags::NONE, dataspace::Kind::NULL, &[], None),
                ),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::contiguous(u64::MAX, 0),
                ),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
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
    image.build()
}

// Version 2 object header flag bits 0-1 = 0x01 encode a 2-byte chunk-0 size field
// ("Version 2 Data Object Header Prefix" of the format specification, version 4.0).
const TWO_BYTE_CHUNK_SIZE: HeaderFlags = HeaderFlags(0x01);
const HIGH_ROW: u64 = 4_294_967_360;
const PAYLOAD_START: u64 = 4096;

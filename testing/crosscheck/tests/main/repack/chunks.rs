use std::path::Path;

use hdf5_pure::ChunkIndex;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FilterId;
use hdf5_pure::FormatError;
use hdf5_pure::RepackOptions;
#[cfg(feature = "__libhdf5-2")]
use hdf5_pure::VlenStringReadOptions;
use rstest::rstest;
use test_util_hdf5::assertion;
use test_util_hdf5::native::chunk_index;
use test_util_hdf5::native::file;
use test_util_hdf5::session;

use super::support::WRITER_CONTENT;

#[test]
fn c_reads_repacked_scale_offset() {
    // hdf5-pure writes an integer dataset compressed with lossless scale-offset,
    // hdf5-pure repacks it (a chunked dataset, so its compressed chunks are copied
    // verbatim with the source filter-pipeline message carried through), and the
    // reference C library decodes the result. That the C library reads the exact
    // values back proves the verbatim-copied chunk format and reused pipeline
    // message are valid and interoperable, not a layout that merely round-trips
    // in-crate.
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("so_src.h5");
    let dst = dir.path().join("so_repacked.h5");

    let data: Vec<i32> = (0..1024).map(|i| 100 + i % 17).collect();
    {
        let mut b = hdf5_pure::FileBuilder::new();
        b.create_dataset("vals")
            .with_data::<i32>(&data)
            .with_chunks(&[128])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0));
        b.write(&src).unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(f.dataset("vals").unwrap().read::<i32>().unwrap(), data);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.dataset("vals").unwrap().read_raw::<i32>().unwrap(), data);
}

#[test]
fn c_deflate_dataset_repacked_verbatim_read_by_both() {
    // libhdf5 writes a chunked + shuffle + deflate dataset.
    // hdf5-pure repacks it by copying the C library's *own* compressed chunk
    // streams verbatim (it never re-encodes them), then both readers decode the
    // result. That the C library reads its exact values back proves the copied
    // chunk bytes and the carried-through filter-pipeline message remain valid.
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_deflate.h5");
    let dst = dir.path().join("c_deflate_repacked.h5");

    let data: Vec<i32> = (0..4096).map(|i| i % 13).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape((4096,))
            .chunk((512,))
            .shuffle()
            .deflate(6)
            .create("vals")
            .unwrap();
        ds.write_raw(data.as_slice()).unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(f.dataset("vals").unwrap().read::<i32>().unwrap(), data);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.dataset("vals").unwrap().read_raw::<i32>().unwrap(), data);
}

#[test]
fn c_sparse_chunked_lossless_repacked_falls_back() {
    // libhdf5 writes only the first chunks of a chunked dataset, leaving the
    // tail unallocated (a sparse chunk grid). The verbatim path needs a dense
    // grid, so repack falls back to the read-raw + re-encode path. With a lossless
    // pipeline (deflate) that fallback is faithful: the written values survive and
    // the unwritten tail reads back as the fill value (0).
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse.h5");
    let dst = dir.path().join("c_sparse_repacked.h5");

    let n = 2000usize; // chunk 512 -> 4 chunks, only the first ~1000 written
    let written = 1000usize;
    let head: Vec<i32> = (1..=written as i32).collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .deflate(4)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let vals = f.dataset("data").unwrap().read::<i32>().unwrap();
    assert_eq!(vals.len(), n);
    assert_eq!(&vals[..written], head.as_slice());
    assert!(
        vals[written..].iter().all(|&v| v == 0),
        "unwritten tail should read back as the fill value"
    );
}

/// The same fixture in the lossless mode, which repack now reproduces
/// without rejecting it (issue #297).
///
/// It was rejected for the fill value, not for the mode: the reference records a
/// defined fill value on **every** scale-offset dataset it writes, and the
/// writer here had nowhere to put one, so re-encoding would have dropped the
/// source's chunk-fill semantics. That covered essentially every C-written and
/// h5py-written scale-offset dataset whose grid has a hole in it.
///
/// The filter parameters are compared entry for entry, because the values alone
/// cannot see the difference: a chunk re-encoded with the fill value dropped
/// decodes to exactly the same numbers, just packed a code point wider and no
/// longer collapsing runs of the fill value.
#[test]
fn c_sparse_chunked_scale_offset_repacks_with_its_fill_value() {
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse_so.h5");
    let dst = dir.path().join("c_sparse_so_repacked.h5");

    let n = 2000usize;
    let written = 1000usize;
    let fill = 7i32;
    // Copies of the fill value inside the written region, so the fill value is
    // exercised where the data is, not only where it is missing.
    let head: Vec<i32> = (0..written)
        .map(|i| {
            if i % 5 == 0 {
                fill
            } else {
                100 + (i % 17) as i32
            }
        })
        .collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .scale_offset(CScaleOffset::Integer(0))
            .fill_value(fill)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let parms = |path: &Path| {
        File::open(path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .filter_pipeline()
            .unwrap()
            .into_iter()
            .find(|f| f.id() == FilterId::ScaleOffset)
            .expect("a scale-offset filter")
            .client_data()
            .to_vec()
    };

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let mut want = head.clone();
    want.resize(n, fill);
    assert_eq!(
        File::open(&dst)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        want
    );
    assert_eq!(
        libhdf5::File::open(&dst)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        want,
        "the C library must decode the re-encoded chunks"
    );
    assert_eq!(
        parms(&dst),
        parms(&src),
        "the rebuilt filter must record the source's fill value"
    );
}

#[test]
fn c_sparse_chunked_lossy_repack_refused() {
    // libhdf5 writes only the first chunks of a chunked dataset compressed
    // with float D-scale scale-offset (a lossy filter), leaving the tail
    // unallocated (a sparse grid). The verbatim path needs a dense grid, so repack
    // would fall back to the read-raw + re-encode path. Re-encoding a lossy
    // filter is not guaranteed idempotent, so repack must reject by name to
    // avoid silently perturbing the data.
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse_lossy.h5");
    let dst = dir.path().join("c_sparse_lossy_repacked.h5");

    let n = 2000usize;
    let written = 1000usize;
    let head: Vec<f64> = (0..written).map(|i| i as f64 * 0.01).collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<f64>()
            .shape([n])
            .chunk([512])
            .scale_offset(CScaleOffset::FloatDScale(3))
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        err,
        "dataset \"data\": only lossless integer scale-offset can be repacked faithfully",
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

/// A source pipeline's filter *order* and per-filter *optional* flags survive a
/// re-encoding repack (issue #333).
///
/// The order is not cosmetic. `shuffle -> fletcher32 -> deflate` checksums the
/// shuffled bytes. Moving fletcher32 last checksums the deflated bytes instead,
/// so the destination verifies a different thing on read than the source did.
/// And a filter that loses its optional flag becomes mandatory, so a reader that
/// cannot apply it must now fail where it was previously allowed to skip.
///
/// Driven through the *sparse* chunked source that forces the re-encode
/// fallback: the dense verbatim chunk-copy path copies the source's pipeline
/// message byte-exact and never had this defect.
#[test]
fn c_pipeline_order_and_optional_flags_survive_re_encoding_repack() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_order.h5");
    let dst = dir.path().join("c_order_repacked.h5");

    let n = 2000usize; // chunk 512 -> 4 chunks, only the first 1000 written
    let written = 1000usize;
    let head: Vec<i32> = (1..=written as i32).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let source_pipeline = pipeline_of(&src, "data");

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source_pipeline,
        "repack must reproduce the source's filter order and optional flags"
    );

    // The data still round-trips, through both readers.
    let f = File::open(&dst).unwrap();
    let ds = f.dataset("data").unwrap();
    let vals = ds.read::<i32>().unwrap();
    assert_eq!(&vals[..written], head.as_slice());
    assert!(vals[written..].iter().all(|&v| v == 0));

    let c = libhdf5::File::open(&dst).unwrap();
    let c_vals = c.dataset("data").unwrap().read_raw::<i32>().unwrap();
    assert_eq!(&c_vals[..written], head.as_slice());
}

#[test]
fn a_never_written_dataset_keeps_its_pipeline_order_and_optional_flags() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_unwritten.h5");
    let dst = dir.path().join("c_unwritten_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape([2000])
            .chunk([512])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap();
        file.close().unwrap();
    }

    let source = pipeline_of(&src, "data");
    assert_eq!(
        source,
        [
            (FilterId::Shuffle, true),
            (FilterId::Fletcher32, false),
            (FilterId::Deflate, true)
        ],
        "the C library did not write the pipeline this test is about"
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source,
        "repack must reproduce the source's filter order and optional flags"
    );
}

/// And through `emit_vlen_string_dataset`, the third kind of re-encoding path.
///
/// A variable-length string dataset is never chunk-copied verbatim. Its
/// elements are heap references that go stale on rewrite, so every one is
/// re-staged and re-encoded, whatever its layout. That routes it through the
/// same `check_pipeline` + `carry_shape_and_pipeline` pair, so it lost its
/// source's filter order and optional flags exactly as the fixed-size paths did
/// (issue #333). The existing variable-length repack tests could not see it:
/// they build their sources through this crate's own writer, which emits one
/// canonically ordered, all-mandatory pipeline.
// Before 2.0 the C library rejects a mandatory filter, fletcher32 here, on a
// variable-length dataset.
#[cfg(feature = "__libhdf5-2")]
#[test]
fn a_vlen_string_dataset_keeps_its_pipeline_order_and_optional_flags() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_order.h5");
    let dst = dir.path().join("c_vlen_order_repacked.h5");

    let words: Vec<libhdf5::types::VarLenUnicode> = (0..64)
        .map(|i| format!("value-{i}").parse().unwrap())
        .collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<libhdf5::types::VarLenUnicode>()
            .shape([words.len()])
            .chunk([8])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap()
            .write(&words)
            .unwrap();
        file.close().unwrap();
    }

    let source = pipeline_of(&src, "data");
    assert_eq!(
        source,
        [
            (FilterId::Shuffle, true),
            (FilterId::Fletcher32, false),
            (FilterId::Deflate, true)
        ],
        "the C library did not write the pipeline this test is about"
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source,
        "repack must reproduce the source's filter order and optional flags"
    );

    // And the strings themselves survive the re-staging, through both readers.
    let f = File::open(&dst).unwrap();
    let read: Vec<String> = f
        .dataset("data")
        .unwrap()
        .read_vlen_strings(VlenStringReadOptions::default())
        .unwrap();
    let expected: Vec<String> = words.iter().map(ToString::to_string).collect();
    assert_eq!(read, expected);

    let c = libhdf5::File::open(&dst).unwrap();
    let c_read = c
        .dataset("data")
        .unwrap()
        .read_raw::<libhdf5::types::VarLenUnicode>()
        .unwrap();
    assert_eq!(
        c_read.iter().map(ToString::to_string).collect::<Vec<_>>(),
        expected
    );
}

#[rstest]
#[case::version_1_btree(ChunkIndex::BTreeV1, false)]
#[case::filtered_version_1_btree(ChunkIndex::BTreeV1, true)]
#[case::single_chunk(ChunkIndex::SingleChunk, false)]
#[case::filtered_single_chunk(ChunkIndex::SingleChunk, true)]
#[case::implicit(ChunkIndex::Implicit, false)]
#[case::fixed_array(ChunkIndex::FixedArray, false)]
#[case::filtered_fixed_array(ChunkIndex::FixedArray, true)]
#[case::extensible_array(ChunkIndex::ExtensibleArray, false)]
#[case::filtered_extensible_array(ChunkIndex::ExtensibleArray, true)]
fn repacks_of_native_chunks_write_the_same_bytes_from_an_editing_session(
    #[case] index: ChunkIndex,
    #[case] filtered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let expected_path = directory.path().join("expected.h5");
    let output_path = directory.path().join("output.h5");
    let values: Vec<i32> = (0..24).collect();
    chunk_index::write_indexed_chunks(&source_path, index, [4, 6], [2, 2], filtered, &values);
    let options = RepackOptions::new();
    let source = File::open(&source_path).unwrap();
    let written_index = source.dataset("d").unwrap().chunk_index().unwrap();
    assert_eq!(written_index, Some(index));
    hdf5_pure::repack_to_path(&source, &expected_path, &options).unwrap();
    source.close().unwrap();

    let source = session::open_rw(&source_path).unwrap();
    let mut bytes = Vec::new();
    hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap();
    hdf5_pure::repack_to_path(&source, &output_path, &options).unwrap();
    source.close().unwrap();

    let expected = std::fs::read(&expected_path).unwrap();
    assert_eq!(bytes, expected);
    assert_eq!(std::fs::read(&output_path).unwrap(), expected);
    let native = libhdf5::File::open(&output_path).unwrap();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        values
    );
}

#[rstest]
#[case::read_only(|path: &Path| File::open(path))]
#[case::editing_session(session::open_rw)]
fn a_repack_rejects_a_native_version_2_btree_before_it_writes(
    #[case] open: fn(&Path) -> Result<File, Error>,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    chunk_index::write_indexed_chunks(
        &source_path,
        ChunkIndex::BTreeV2,
        [4, 6],
        [2, 2],
        false,
        &[0i32; 24],
    );
    let source = open(&source_path).unwrap();
    let written_index = source.dataset("d").unwrap().chunk_index().unwrap();
    assert_eq!(written_index, Some(ChunkIndex::BTreeV2));

    let mut bytes = WRITER_CONTENT.to_vec();
    let err = hdf5_pure::repack_into(&source, &mut bytes, &RepackOptions::new()).unwrap_err();

    let Error::Format(FormatError::InvalidChunkGeometry(reason)) = &err else {
        panic!("expected InvalidChunkGeometry, got {err:?}");
    };
    assert_eq!(
        *reason,
        "at most one dimension of a maxshape may be unlimited; the chunk index for more than one \
         is a version-2 B-tree, which this crate cannot write"
    );
    assert_eq!(bytes, WRITER_CONTENT);
}

/// A dataset's pipeline as `(filter id, is_optional)`, in stored order: the
/// two properties issue #333 is about, and the pair `h5dump` and `H5Pget_filter2`
/// report.
fn pipeline_of(path: &Path, dataset: &str) -> Vec<(FilterId, bool)> {
    File::open(path)
        .unwrap()
        .dataset(dataset)
        .unwrap()
        .filter_pipeline()
        .unwrap()
        .iter()
        .map(|f| (f.id(), f.is_optional()))
        .collect()
}

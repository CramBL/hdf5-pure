use hdf5_pure::AttrValue;
use hdf5_pure::ChunkIndex;
use hdf5_pure::File;
use hdf5_pure::FillTime;
use hdf5_pure::MaxExtent;
use hdf5_pure::RepackOptions;
use rstest::rstest;
use test_util_hdf5::native::file;

use crate::test_util::dataset as native_dataset;

#[test]
fn c_file_with_fill_times_repacked_then_read_by_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_fill_src.h5");
    let dst = dir.path().join("c_fill_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset_builder()
            .fill_time(libhdf5::dataset::FillTime::Never)
            .with_data(&[1_i32, 2, 3])
            .create("never")
            .unwrap();
        file.new_dataset::<f64>()
            .shape((2,))
            .fill_time(libhdf5::dataset::FillTime::Alloc)
            .create("alloc")
            .unwrap()
            .write(&[1.5, 2.5])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((4,))
            .fill_value(42_i32)
            .fill_time(libhdf5::dataset::FillTime::IfSet)
            .create("if_set")
            .unwrap()
            .write(&[10, 20, 30, 40])
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("never").unwrap().fill_time().unwrap(),
        FillTime::Never
    );
    assert_eq!(
        f.dataset("alloc").unwrap().fill_time().unwrap(),
        FillTime::Alloc
    );
    assert_eq!(
        f.dataset("if_set").unwrap().fill_time().unwrap(),
        FillTime::IfSet
    );
    assert_eq!(
        f.dataset("if_set").unwrap().fill_value::<i32>().unwrap(),
        Some(42)
    );

    let c = libhdf5::File::open(&dst).unwrap();
    let never_dcpl = c.dataset("never").unwrap().dcpl().unwrap();
    assert_eq!(never_dcpl.fill_time(), libhdf5::dataset::FillTime::Never);
    let alloc_dcpl = c.dataset("alloc").unwrap().dcpl().unwrap();
    assert_eq!(alloc_dcpl.fill_time(), libhdf5::dataset::FillTime::Alloc);
    let if_set_dcpl = c.dataset("if_set").unwrap().dcpl().unwrap();
    assert_eq!(if_set_dcpl.fill_time(), libhdf5::dataset::FillTime::IfSet);
    assert_eq!(if_set_dcpl.get_fill_value_as::<i32>().unwrap(), Some(42));
    c.close().unwrap();
}

/// Storage the C library never allocated survives a repack as unallocated storage,
/// not as the materialized fill values reading it returns (issue #293).
///
/// By default the reference library does not allocate a contiguous or chunked
/// dataset's storage until something is written to it, so one created and never
/// written allocates no raw data in the file. (Compact data is inline in the layout message
/// and is always present, which is why it is not among the layouts below.)
/// Since #292 reading one returns its fill value for every element, and
/// repack used to write those values out, turning a schema-only file into a
/// fully materialized one of whatever size its shape declared.
///
/// Every layout the source can be in is covered here because each reaches a
/// different part of the writer: a contiguous dataset is preserved by leaving its
/// data address undefined, a chunked one by emitting no chunks and no index, and
/// a filtered one has to carry its pipeline across without a single chunk to
/// apply it to. The attribute on each is what proves the new path still ends at
/// `copy_dataset_attrs`. An early return that skipped it would lose every
/// attribute silently, which is the failure mode that makes each of repack's
/// other exits end there too.
#[test]
fn repack_preserves_c_written_unallocated_storage_in_every_layout() {
    const N: usize = 1000;
    const FILL: i32 = 7;
    // The bytes the elements would occupy if they were written out. Every
    // destination has to come in under this, whatever its metadata costs. That is a
    // coarse bound, and deliberately the weaker of the two checks: measured
    // before the fix, the *filtered* destination was 665 B, well inside it,
    // because deflate had squeezed a thousand copies of the fill value. What
    // catches that arm is the chunk count below.
    const MATERIALIZED: u64 = (N * size_of::<i32>()) as u64;

    for layout in ["contiguous", "chunked", "filtered", "extensible"] {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.h5");
        let dst = dir.path().join("dst.h5");
        {
            let file = libhdf5::File::create(&src).unwrap();
            let b = file.new_dataset::<i32>().fill_value(FILL);
            // The C builder's shape call changes its type, so each layout is
            // built to completion in its own arm.
            let ds = match layout {
                "contiguous" => b.shape((N,)).create("col"),
                "chunked" => b.shape((N,)).chunk((100,)).create("col"),
                "filtered" => b
                    .shape((N,))
                    .chunk((100,))
                    .shuffle()
                    .deflate(6)
                    .create("col"),
                _ => b
                    .shape((libhdf5::Extent::resizable(N),))
                    .chunk((100,))
                    .create("col"),
            }
            .unwrap();
            ds.new_attr::<i32>()
                .shape(())
                .create("units")
                .unwrap()
                .write_scalar(&42i32)
                .unwrap();
            drop(ds);
            file.close().unwrap();
        }

        // Ground truth: the source stores nothing, and the C library reads it as
        // the fill value anyway.
        {
            let c = libhdf5::File::open(&src).unwrap();
            assert_eq!(
                c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
                vec![FILL; N],
                "[{layout}] C ground truth"
            );
        }

        hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

        let f = File::open(&dst).unwrap();
        let ds = f.dataset("col").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![N as u64], "[{layout}] shape");
        assert_eq!(
            ds.read::<i32>().unwrap(),
            vec![FILL; N],
            "[{layout}] values still read as the fill value"
        );
        assert_eq!(
            ds.fill_value::<i32>().unwrap(),
            Some(FILL),
            "[{layout}] fill value carried"
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(ds.attrs().unwrap()).get("units"),
            // libhdf5 wrote it as a 4-byte signed integer, and it keeps
            // that width through the repack and back out of the reader (#350).
            Some(&AttrValue::I32(42)),
            "[{layout}] the attribute survived the new path"
        );

        // Nothing is stored. A contiguous dataset says so by leaving its address
        // undefined, and a chunked one by holding no chunks. The chunked
        // destinations index differently from the source (the C library
        // defaults to the 1.8 format and its version-1 B-tree, and this crate
        // writes the 1.10 indices), so only the contiguous layout is comparable
        // field for field, and it has to be: the size recorded beside an
        // undefined address is the extent the dataset would occupy, and writing
        // zero there would contradict `Layout::Contiguous`'s own promise.
        match ds.layout().unwrap() {
            hdf5_pure::Layout::Contiguous { storage, size } => {
                assert_eq!(
                    (storage, size),
                    (hdf5_pure::ContiguousStorage::Unallocated, MATERIALIZED),
                    "[{layout}] the destination must match the source's undefined \
                     address and declared extent"
                );
            }
            hdf5_pure::Layout::Chunked { .. } => assert_eq!(
                ds.chunks().unwrap().len(),
                0,
                "[{layout}] the destination wrote chunks"
            ),
            other @ (hdf5_pure::Layout::Compact { .. } | hdf5_pure::Layout::Virtual | _) => {
                panic!("[{layout}] unexpected destination layout: {other:?}")
            }
        }

        if layout == "filtered" {
            assert_eq!(
                ds.filter_pipeline().unwrap().len(),
                2,
                "[{layout}] shuffle + deflate must be carried onto a dataset with \
                 no chunk to apply them to"
            );
        }
        if layout == "extensible" {
            assert_eq!(
                ds.maxshape().unwrap(),
                Some(vec![MaxExtent::unlimited()]),
                "[{layout}] resizability carried"
            );
            // The one case where the destination is not smaller than the source:
            // an extensible dataset keeps its eagerly built Extensible Array over
            // zero chunks, the same index this crate gives every empty resizable
            // dataset, because an in-place append needs the index to exist
            // already. That costs a few hundred bytes of index with zero chunks
            // stored, which is the part this test is about.
            assert!(
                matches!(ds.chunk_index().unwrap(), Some(ChunkIndex::ExtensibleArray)),
                "[{layout}] a resizable destination keeps its growable index"
            );
        }
        drop(f);

        let dst_len = std::fs::metadata(&dst).unwrap().len();
        assert!(
            dst_len < MATERIALIZED,
            "[{layout}] the destination ({dst_len} B) still carries the \
             {MATERIALIZED} B of elements the source never stored"
        );

        // And the reference library reads back what it wrote in the first place.
        let c = libhdf5::File::open(&dst).unwrap();
        assert_eq!(
            c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
            vec![FILL; N],
            "[{layout}] the C library reads the repacked dataset"
        );
    }
}

#[test]
fn repack_writes_an_empty_compact_dataset_as_contiguous() {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let destination_path = directory.path().join("destination.h5");
    let file = libhdf5::File::create(&source_path).unwrap();
    file.new_dataset::<i32>()
        .layout(libhdf5::plist::dataset_create::Layout::Compact)
        .no_chunk()
        .shape((0, 3))
        .create("values")
        .unwrap();
    file.close().unwrap();
    let source = File::open(&source_path).unwrap();
    assert_eq!(
        source.dataset("values").unwrap().layout().unwrap(),
        hdf5_pure::Layout::Compact { size: 0 }
    );
    drop(source);

    hdf5_pure::repack(&source_path, &destination_path, &RepackOptions::new()).unwrap();

    let destination = File::open(&destination_path).unwrap();
    assert_eq!(
        destination.dataset("values").unwrap().layout().unwrap(),
        hdf5_pure::Layout::Contiguous {
            storage: hdf5_pure::ContiguousStorage::Unallocated,
            size: 0,
        }
    );
    drop(destination);
    let destination = libhdf5::File::open(&destination_path).unwrap();
    let values = destination.dataset("values").unwrap();
    assert!(values.dtype().unwrap().is::<i32>());
    assert_eq!(values.shape(), [0, 3]);
    assert_eq!(values.read_raw::<i32>().unwrap(), Vec::<i32>::new());
}

/// The other side of the same predicate: a dataset that stores *some* of its
/// chunks is not "unallocated", and repack must still carry every element it
/// holds.
///
/// A predicate that returned "stores nothing" from the chunk count being less
/// than the grid would throw the written chunks away, and the neighbouring
/// sparse tests already catch that through the values they lose. What this adds
/// beside the positive case is the geometry those do not have: one *interior*
/// chunk of ten written, so there are holes on both sides of it, not only
/// a tail.
///
/// It also records what repack does with the holes, which is not what the
/// never-written case does with its whole grid. A sparse source cannot take the
/// verbatim path, so it falls back to read-and-re-encode and the destination
/// stores every slot: one chunk in, ten out, 2,959 B to 4,309 B on this
/// fixture. That is unchanged by #293 and is the case its predicate must *not*
/// catch. Asserting the exact count keeps the two apart, since "not empty" is
/// equally true of one chunk and ten.
#[test]
fn repack_keeps_the_chunks_a_partly_written_dataset_holds() {
    const N: usize = 1000;
    const FILL: i32 = 7;
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape((N,))
            .chunk((100,))
            .fill_value(FILL)
            .create("col")
            .unwrap();
        // One chunk of the ten, so the dataset is neither empty nor dense.
        ds.write_slice(&[5i32; 100], 300..400).unwrap();
        file.close().unwrap();
    }

    let mut expected = vec![FILL; N];
    expected[300..400].fill(5);
    {
        let c = libhdf5::File::open(&src).unwrap();
        assert_eq!(
            c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
            expected,
            "C ground truth"
        );
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let ds = f.dataset("col").unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        expected,
        "the written chunk must survive a repack"
    );
    assert_eq!(
        ds.chunks().unwrap().len(),
        10,
        "the sparse fallback re-encodes the whole grid: the source stored one \
         chunk of the ten and the destination stores all ten, which is the \
         behaviour a dataset that stores *something* still gets"
    );
    drop(f);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
        expected,
        "the C library reads the repacked dataset"
    );
}

#[rstest]
#[case::empty_unlimited(0, libhdf5::dataset::FillTime::IfSet)]
#[case::unwritten_unlimited(2000, libhdf5::dataset::FillTime::Alloc)]
#[case::unwritten_never_fill(2000, libhdf5::dataset::FillTime::Never)]
fn repack_preserves_native_unallocated_lossy_float_datasets(
    #[case] size: usize,
    #[case] fill_time: libhdf5::dataset::FillTime,
) {
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_unwritten_lossy.h5");
    let dst = dir.path().join("c_unwritten_lossy_repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = native_dataset::create_empty::<f64>(
            &file,
            "data",
            [libhdf5::Extent::resizable(size)],
            |properties| {
                properties
                    .chunk([512])
                    .fill_value(7.25_f64)
                    .fill_time(fill_time)
                    .scale_offset(CScaleOffset::FloatDScale(7))
                    .deflate(4);
            },
        );
        assert_eq!(ds.storage_size(), 0);
        drop(ds);
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    {
        let source = File::open(&src).unwrap();
        let source = source.dataset("data").unwrap();
        let destination = File::open(&dst).unwrap();
        let destination = destination.dataset("data").unwrap();
        assert_eq!(source.chunks().unwrap(), []);
        assert_eq!(destination.chunks().unwrap(), []);
        assert_eq!(
            destination.filter_pipeline().unwrap(),
            source.filter_pipeline().unwrap()
        );
        assert_eq!(
            destination.fill_time().unwrap(),
            source.fill_time().unwrap()
        );
        assert_eq!(destination.fill_value::<f64>().unwrap(), Some(7.25));
        assert_eq!(destination.shape().unwrap(), [u64::try_from(size).unwrap()]);
        assert_eq!(
            destination.maxshape().unwrap(),
            Some(vec![MaxExtent::unlimited()])
        );
        assert_eq!(destination.chunk_shape().unwrap(), Some(vec![512]));
        assert_eq!(destination.datatype().unwrap(), source.datatype().unwrap());
    }

    let source = libhdf5::File::open(&src).unwrap();
    let source_ds = source.dataset("data").unwrap();
    let destination = libhdf5::File::open(&dst).unwrap();
    let destination_ds = destination.dataset("data").unwrap();
    assert_eq!(destination_ds.storage_size(), 0);
    assert_eq!(destination_ds.shape(), [size]);
    assert_eq!(destination_ds.space().unwrap().maxdims(), [None]);
    assert_eq!(destination_ds.chunk(), Some(vec![512]));
    assert_eq!(destination_ds.dtype().unwrap(), source_ds.dtype().unwrap());
    assert_eq!(destination_ds.filters(), source_ds.filters());
    let dcpl = destination_ds.dcpl().unwrap();
    assert_eq!(dcpl.get_fill_value_as::<f64>().unwrap(), Some(7.25));
    assert_eq!(dcpl.fill_time(), fill_time);
    if fill_time != libhdf5::dataset::FillTime::Never {
        assert_eq!(destination_ds.read_raw::<f64>().unwrap(), vec![7.25; size]);
    }
    drop(dcpl);
    drop(destination_ds);
    destination.close().unwrap();
    drop(source_ds);
    source.close().unwrap();
}

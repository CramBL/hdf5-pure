use alloc::collections::BTreeMap;
use core::str::FromStr as _;
use std::path::Path;

use hdf5_pure::{AttrValue, DatasetBuilder, File, FileBuilder, FillTime, MaxExtent, ScaleOffset};
use libhdf5::Extent;
use libhdf5::dataset::FillTime as ReferenceFillTime;
use libhdf5::file::LibraryVersion;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;
use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::native::file;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

use crate::test_util::dataset as native_dataset;

#[rstest]
#[case::default_policy(FillTime::IfSet, ReferenceFillTime::IfSet)]
#[case::allocate(FillTime::Alloc, ReferenceFillTime::Alloc)]
#[case::never(FillTime::Never, ReferenceFillTime::Never)]
fn creation_requests_preserve_reference_values_and_metadata(
    #[case] fill_time: FillTime,
    #[case] reference_fill_time: ReferenceFillTime,
    #[values(CreationTarget::ExistingFile, CreationTarget::NewFile)] target: CreationTarget,
) {
    let directory = tempfile::tempdir().unwrap();
    let reference_path = directory.path().join("reference.h5");
    let pure_path = directory.path().join("created.h5");
    let values = [11_i32, 13, 17, 19, 23, 29];
    {
        let reference = file::libhdf5_create_v110(&reference_path);
        {
            let dataset = native_dataset::create_empty::<i32>(
                &reference,
                "data",
                (Extent::resizable(2), Extent::fixed(3)),
                |properties| {
                    properties
                        .chunk((2, 2))
                        .fill_value(-7_i32)
                        .fill_time(reference_fill_time);
                },
            );
            dataset.write_raw(&values).unwrap();
            dataset
                .new_attr::<VarLenUnicode>()
                .create("note")
                .unwrap()
                .write_scalar(&VarLenUnicode::from_str("prepared attribute").unwrap())
                .unwrap();
        }
        reference.close().unwrap();
    }
    let configure = |dataset: &mut DatasetBuilder| {
        dataset
            .with_data::<i32>(&values)
            .with_shape(&[2, 3])
            .with_chunks(&[2, 2])
            .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(3).unwrap()])
            .with_fill_value(-7_i32)
            .with_fill_time(fill_time)
            .set_attr("note", AttrValue::VarLenString("prepared attribute".into()));
    };
    match target {
        CreationTarget::ExistingFile => {
            std::fs::copy(&reference_path, &pure_path).unwrap();
            let session = session::open_rw(&pure_path).unwrap();
            session.root().create_dataset("created", configure).unwrap();
            session.commit().unwrap();
        }
        CreationTarget::NewFile => {
            let mut builder = FileBuilder::new();
            configure(builder.create_dataset("created"));
            builder.write(&pure_path).unwrap();
        }
    }
    {
        let reference = libhdf5::File::open(&reference_path).unwrap();
        let pure = libhdf5::File::open(&pure_path).unwrap();
        let expected = reference.dataset("data").unwrap();
        let actual = pure.dataset("created").unwrap();
        assert_eq!(expected.shape(), [2, 3]);
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(expected.space().unwrap().maxdims(), [None, Some(3)]);
        assert_eq!(
            actual.space().unwrap().maxdims(),
            expected.space().unwrap().maxdims()
        );
        assert_eq!(expected.chunk(), Some(vec![2, 2]));
        assert_eq!(actual.chunk(), expected.chunk());
        assert_eq!(expected.read_raw::<i32>().unwrap(), values);
        assert_eq!(actual.read_raw::<i32>().unwrap(), values);
        let expected_properties = expected.dcpl().unwrap();
        let actual_properties = actual.dcpl().unwrap();
        assert_eq!(expected_properties.fill_time(), reference_fill_time);
        assert_eq!(
            actual_properties.fill_time(),
            expected_properties.fill_time()
        );
        assert_eq!(
            expected_properties.get_fill_value_as::<i32>().unwrap(),
            Some(-7)
        );
        assert_eq!(
            actual_properties.get_fill_value_as::<i32>().unwrap(),
            expected_properties.get_fill_value_as::<i32>().unwrap()
        );
        assert_eq!(expected.attr_names().unwrap(), ["note"]);
        assert_eq!(actual.attr_names().unwrap(), ["note"]);
        assert_eq!(
            expected
                .attr("note")
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
                .as_str(),
            "prepared attribute"
        );
        assert_eq!(
            actual
                .attr("note")
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
                .as_str(),
            "prepared attribute"
        );
    }
    let reference = File::open(&reference_path).unwrap();
    let pure = File::open(&pure_path).unwrap();
    let expected = reference.dataset("data").unwrap();
    let actual = pure.dataset("created").unwrap();
    assert_eq!(expected.read::<i32>().unwrap(), values);
    assert_eq!(actual.read::<i32>().unwrap(), values);
    assert_eq!(expected.fill_time().unwrap(), fill_time);
    assert_eq!(actual.fill_time().unwrap(), fill_time);
    assert_eq!(expected.fill_value::<i32>().unwrap(), Some(-7));
    assert_eq!(actual.fill_value::<i32>().unwrap(), Some(-7));
    let attributes = BTreeMap::from([(
        "note".into(),
        AttrValue::VarLenString("prepared attribute".into()),
    )]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(expected.attrs().unwrap()),
        attributes
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(actual.attrs().unwrap()),
        attributes
    );
}

// ---- pure writes, C library reads ------------------------------------------

#[test]
fn c_reads_pure_written_contiguous_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_contig.h5");
    let mut fb = FileBuilder::new();
    fb.create_dataset("d")
        .with_data::<i32>(&[10, 20, 30])
        .with_fill_value(-7_i32);
    fb.write(&path).unwrap();

    assert_eq!(c_fill_value::<i32>(&path, "d"), Some(-7));
}

#[test]
fn c_reads_pure_written_chunked_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_chunked.h5");
    Unlimited::new("d", &[1.0, 2.0, 3.0, 4.0], 2)
        .fill_value(3.5_f64)
        .pure_create(&path);

    assert_eq!(c_fill_value::<f64>(&path, "d"), Some(3.5));
}

#[test]
fn c_sees_no_fill_value_when_pure_sets_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_none.h5");
    let mut fb = FileBuilder::new();
    fb.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    fb.write(&path).unwrap();

    // The crate writes HDF5's *default* fill message (neither the "defined" nor
    // the "undefined" bit set). libhdf5 resolves that default to the type's
    // implicit zero, so it reports `Some(0)`, whereas the pure reader reports
    // `None` for the same message, since there is no *user-defined* value. Both
    // describe the same on-disk state: unwritten elements read back as zero.
    assert_eq!(c_fill_value::<i32>(&path, "d"), Some(0));
}

// ---- C library writes, pure reads ------------------------------------------

#[test]
fn pure_reads_c_written_v2_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_v2.h5");
    c_write_i32_fill(&path, LibraryVersion::Earliest, LibraryVersion::V18);

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_value::<i32>().unwrap(), Some(-7));
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30]);
}

#[test]
fn pure_reads_c_written_v3_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_v3.h5");
    c_write_i32_fill(&path, LibraryVersion::V110, LibraryVersion::latest());

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_value::<i32>().unwrap(), Some(-7));
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30]);
}

#[rstest]
#[case::v2(LibraryVersion::Earliest, LibraryVersion::V18)]
#[case::v3(LibraryVersion::V110, LibraryVersion::latest())]
fn pure_reads_c_written_fill_time_never(#[case] low: LibraryVersion, #[case] high: LibraryVersion) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_never.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(low, high))
            .create(&path)
            .unwrap();
        drop(native_dataset::create_empty::<i32>(
            &file,
            "d",
            (3,),
            |properties| {
                properties
                    .fill_value(-7_i32)
                    .fill_time(ReferenceFillTime::Never);
            },
        ));
        file.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_time().unwrap(), FillTime::Never);
    assert_eq!(ds.fill_value::<i32>().unwrap(), Some(-7));
}

#[rstest]
#[case::v2(LibraryVersion::Earliest, LibraryVersion::V18)]
#[case::v3(LibraryVersion::V110, LibraryVersion::latest())]
fn pure_reads_c_written_fill_time_alloc(#[case] low: LibraryVersion, #[case] high: LibraryVersion) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_alloc.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(low, high))
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .fill_value(42_i32)
            .fill_time(ReferenceFillTime::Alloc)
            .shape((3,))
            .create("d")
            .unwrap();
        file.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_time().unwrap(), FillTime::Alloc);
    assert_eq!(ds.fill_value::<i32>().unwrap(), Some(42));
}

#[rstest]
#[case::v2(LibraryVersion::Earliest, LibraryVersion::V18)]
#[case::v3(LibraryVersion::V110, LibraryVersion::latest())]
fn pure_reads_c_written_default_fill_time_as_if_set(
    #[case] low: LibraryVersion,
    #[case] high: LibraryVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_default.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(low, high))
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .fill_value(10_i32)
            .shape((3,))
            .create("d")
            .unwrap();
        file.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_time().unwrap(), FillTime::IfSet);
    assert_eq!(ds.fill_value::<i32>().unwrap(), Some(10));
}

#[test]
fn pure_reads_c_written_chunked_f64_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_chunked.h5");
    c_write_chunked_f64_fill(&path);

    let file = File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.fill_value::<f64>().unwrap(), Some(2.5));
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[rstest]
#[case::rank_two_band(&[3, 5], &[2, 5])]
#[case::rank_three_band(&[3, 5, 3], &[2, 5, 3])]
#[case::rank_three_scatter(&[3, 5, 3], &[2, 3, 2])]
fn pure_reads_c_written_dense_edge_chunks(
    #[case] shape: &[usize],
    #[case] chunks: &[usize],
    #[values(false, true)] filtered: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let path = test_util::temp::temp_path("dense_edges.h5");
    let expected: Vec<i32> = (0..i32::try_from(shape.iter().product::<usize>()).unwrap()).collect();
    {
        let file = file::libhdf5_create_v110(&path);
        let builder = file
            .new_dataset::<i32>()
            .shape(shape)
            .chunk(chunks)
            .fill_value(-7);
        let builder = if filtered { builder.shuffle() } else { builder };
        let dataset = builder.create("d").unwrap();
        dataset.write_raw(&expected).unwrap();
    }
    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.chunk_shape().unwrap(),
        Some(chunks.iter().map(|&edge| edge as u64).collect())
    );
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let row_elements = shape[1..].iter().product::<usize>();
    assert_eq!(
        dataset.read_rows::<i32>(1..2).unwrap(),
        expected[row_elements..2 * row_elements]
    );
    drop(dataset);
    file.close().unwrap();
}

#[test]
fn pure_reads_none_when_c_sets_no_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_no_fill.h5");
    c_write_i32_no_fill(&path);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().fill_value::<i32>().unwrap(),
        None
    );
}

// ---- fill value alongside a filter -----------------------------------------

#[test]
fn c_reads_pure_scaleoffset_dataset_data_and_fill() {
    // The pure writer emits a fill-defined scale-offset filter alongside the dataset Fill Value
    // message, and libhdf5 decodes the data and reads the dataset fill value.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_so_fill.h5");
    let data: Vec<i32> = (0..16).collect();
    let mut fb = FileBuilder::new();
    fb.create_dataset("d")
        .with_data::<i32>(&data)
        .with_shape(&[16])
        .with_chunks(&[8])
        .with_scale_offset(ScaleOffset::Integer(0))
        .with_fill_value(-1_i32);
    fb.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), data);
    assert_eq!(
        ds.dcpl().unwrap().get_fill_value_as::<i32>().unwrap(),
        Some(-1)
    );
    file.close().unwrap();
}

#[test]
fn c_reads_pure_written_fill_time_never() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_never.h5");
    let mut fb = FileBuilder::new();
    fb.create_dataset("contig")
        .with_data::<i32>(&[10, 20, 30])
        .with_fill_time(FillTime::Never);
    fb.create_dataset("chunked")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4])
        .with_chunks(&[2])
        .with_fill_time(FillTime::Never);
    fb.write(&path).unwrap();

    let f = libhdf5::File::open(&path).unwrap();
    let contig_dcpl = f.dataset("contig").unwrap().dcpl().unwrap();
    assert_eq!(contig_dcpl.fill_time(), ReferenceFillTime::Never);
    let chunked_dcpl = f.dataset("chunked").unwrap().dcpl().unwrap();
    assert_eq!(chunked_dcpl.fill_time(), ReferenceFillTime::Never);
    f.close().unwrap();
}

#[test]
fn c_reads_pure_written_fill_time_alloc() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_alloc.h5");
    let mut fb = FileBuilder::new();
    fb.create_dataset("d")
        .with_data::<f64>(&[1.5, 2.5])
        .with_fill_time(FillTime::Alloc);
    fb.write(&path).unwrap();

    let f = libhdf5::File::open(&path).unwrap();
    let dcpl = f.dataset("d").unwrap().dcpl().unwrap();
    assert_eq!(dcpl.fill_time(), ReferenceFillTime::Alloc);
    f.close().unwrap();
}

#[test]
fn c_reads_pure_written_fill_time_never_with_defined_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_never_def.h5");
    let mut fb = FileBuilder::new();
    fb.create_dataset("d")
        .with_data::<i32>(&[1, 2, 3])
        .with_fill_value(-7_i32)
        .with_fill_time(FillTime::Never);
    fb.write(&path).unwrap();

    let f = libhdf5::File::open(&path).unwrap();
    let dcpl = f.dataset("d").unwrap().dcpl().unwrap();
    assert_eq!(dcpl.fill_time(), ReferenceFillTime::Never);
    assert_eq!(dcpl.get_fill_value_as::<i32>().unwrap(), Some(-7));
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    f.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum CreationTarget {
    ExistingFile,
    NewFile,
}

/// Reads a dataset's typed fill value through libhdf5.
fn c_fill_value<T: libhdf5::H5Type>(path: &Path, name: &str) -> Option<T> {
    let file = libhdf5::File::open(path).unwrap();
    let ds = file.dataset(name).unwrap();
    let fv = ds.dcpl().unwrap().get_fill_value_as::<T>().unwrap();
    file.close().unwrap();
    fv
}

/// Creates an `i32` dataset with a fill value using libhdf5 under library-version bounds `low`
/// and `high`: libhdf5 writes a version 2 Fill Value message under `Earliest` and version 3
/// under `V110` and latest.
fn c_write_i32_fill(path: &Path, low: LibraryVersion, high: LibraryVersion) {
    let file = libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(low, high))
        .create(path)
        .unwrap();
    let ds = file
        .new_dataset::<i32>()
        .fill_value(-7_i32)
        .shape((3,))
        .create("d")
        .unwrap();
    ds.write(&[10_i32, 20, 30]).unwrap();
    file.close().unwrap();
}

/// Creates a chunked `f64` dataset with a fill value using libhdf5 and closes the file.
fn c_write_chunked_f64_fill(path: &Path) {
    let file = file::libhdf5_create_v110(path);
    let ds = file
        .new_dataset::<f64>()
        .fill_value(2.5_f64)
        .chunk((2,))
        .shape((4,))
        .create("d")
        .unwrap();
    ds.write(&[1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    file.close().unwrap();
}

/// Creates an `i32` dataset with an explicitly undefined fill value using libhdf5.
fn c_write_i32_no_fill(path: &Path) {
    let file = file::libhdf5_create_v110(path);
    let ds = file
        .new_dataset::<i32>()
        .no_fill_value()
        .shape((3,))
        .create("d")
        .unwrap();
    ds.write(&[1_i32, 2, 3]).unwrap();
    file.close().unwrap();
}

use hdf5_pure::{ChunkIndex, File};
use libhdf5::plist::dataset_create::Layout;
use rstest::rstest;
use test_util_hdf5::native::file;

#[rstest]
#[case::unallocated_buffered(false, false, 4_294_967_360, 7.0)]
#[case::unallocated_streaming(false, true, 4_294_967_360, 7.0)]
#[case::allocated_buffered(true, false, 2, 13.0)]
#[case::allocated_streaming(true, true, 2, 13.0)]
fn row_windows_read_large_chunked_extents_written_by_the_c_library(
    #[case] allocated: bool,
    #[case] streaming: bool,
    #[case] start: u64,
    #[case] expected: f64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.h5");
    {
        let file = file::libhdf5_create_v18(&path);
        let dataset = file
            .new_dataset::<f64>()
            .shape((4_294_967_424usize, 1))
            .chunk((4, 1))
            .fill_value(7.0)
            .create("values")
            .unwrap();
        if allocated {
            let values = ndarray::arr2(&[[11.0], [12.0], [13.0], [14.0]]);
            dataset.write_slice(&values, (0..4, ..)).unwrap();
        }
        drop(dataset);
        file.close().unwrap();
    }
    let file_bytes = std::fs::metadata(&path).unwrap().len();
    assert!(file_bytes < 1_048_576, "fixture has {file_bytes} bytes");
    let file = if streaming {
        File::open(&path)
    } else {
        File::from_bytes(std::fs::read(&path).unwrap())
    }
    .unwrap();
    assert_eq!(
        file.dataset("values")
            .unwrap()
            .read_rows::<f64>(start..start + 1)
            .unwrap(),
        vec![expected],
    );
}

#[rstest]
#[case::full_rows(1, 1)]
#[case::inner_split(6, 2)]
fn high_row_windows_read_chunks_written_by_the_c_library(
    #[case] columns: usize,
    #[case] chunk_columns: usize,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("high_rows.h5");
    let start = 4_294_967_360usize;
    let values = ndarray::Array2::from_shape_vec(
        (8, columns),
        (101..101 + 8 * columns)
            .map(|value| f64::from(u32::try_from(value).unwrap()))
            .collect(),
    )
    .unwrap();
    {
        let file = file::libhdf5_create_v18(&path);
        let dataset = file
            .new_dataset::<f64>()
            .shape((4_294_967_424usize, columns))
            .chunk((4, chunk_columns))
            .create("d")
            .unwrap();
        dataset
            .write_slice(&values, (start..start + 8, ..))
            .unwrap();
        drop(dataset);
        file.close().unwrap();
    }
    let file_bytes = std::fs::metadata(&path).unwrap().len();
    assert!(file_bytes < 1_048_576, "fixture has {file_bytes} bytes");
    let file = if streaming {
        File::open(&path)
    } else {
        File::from_bytes(std::fs::read(&path).unwrap())
    }
    .unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));
    let expected = values
        .slice(ndarray::s![3..6, ..])
        .iter()
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(
        dataset
            .read_rows::<f64>(start as u64 + 3..start as u64 + 6)
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset
            .read_rows::<f64>(start as u64 + 3..start as u64 + 6)
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset
            .read_rows::<f64>(start as u64 + 1..start as u64 + 2)
            .unwrap(),
        values.row(1).to_vec()
    );
}

#[rstest]
#[case::huge_then_zero(&[2, 4_294_967_296, 0], 1, 1)]
#[case::zero_then_huge(&[2, 0, 4_294_967_296], 1, 1)]
#[case::zero_rows_huge_then_zero(&[2, 4_294_967_296, 0], 1, 0)]
#[case::zero_rows_zero_then_huge(&[2, 0, 4_294_967_296], 1, 0)]
#[case::high_row(&[4_294_967_424, 0], 4_294_967_360, 1)]
#[case::many_rows(&[4_294_967_424, 0], 1, 4_294_967_296)]
fn empty_row_windows_read_large_extents_written_by_the_c_library(
    #[case] shape: &[usize],
    #[case] start: u64,
    #[case] count: u64,
    #[values(Layout::Compact, Layout::Contiguous)] layout: Layout,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty_rows.h5");
    {
        let file = file::libhdf5_create_v18(&path);
        let dataset = file
            .new_dataset::<f64>()
            .shape(shape)
            .layout(layout)
            .create("values")
            .unwrap();
        assert_eq!(dataset.read_raw::<f64>().unwrap(), Vec::<f64>::new());
        drop(dataset);
        file.close().unwrap();
    }
    let file = if streaming {
        File::open(&path)
    } else {
        File::from_bytes(std::fs::read(&path).unwrap())
    }
    .unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.read::<f64>().unwrap(), Vec::<f64>::new());
    assert_eq!(
        dataset.read_rows::<f64>(start..start + count).unwrap(),
        Vec::<f64>::new()
    );
}

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::{ChunkIndex, File, Layout, PartialEdgeFiltering};
use rstest::rstest;

use crate::dataset::{self, DatasetWriter, Filter, Unlimited};

#[test]
fn a_created_dataset_is_unlimited_and_grows_by_either_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &[1i32, 2, 3], 2)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
        .fill_value(9)
        .pure_create(&path);
    dataset::pure_append(&path, "d", &[4i32]);
    dataset::pure_append_staged(&path, "d", &[5i32, 6]);

    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        vec![1, 2, 3, 4, 5, 6]
    );
    let file = File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.maxshape().unwrap(), Some(vec![MaxExtent::unlimited()]));
    assert_eq!(
        d.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![2],
            index: ChunkIndex::ExtensibleArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert_eq!(
        d.filters().unwrap(),
        vec![FilterId::Shuffle, FilterId::Deflate]
    );
    assert_eq!(d.fill_value::<i32>().unwrap(), Some(9));
}

#[rstest]
fn dataset_writer_preserves_default_and_explicit_file_space_settings(
    #[values(
        DatasetWriter::Buffered,
        DatasetWriter::Staged,
        DatasetWriter::Streaming
    )]
    writer: DatasetWriter,
) {
    let dir = tempfile::tempdir().unwrap();
    let default_path = dir.path().join("default.h5");
    writer.create(&default_path, "values", |dataset| {
        dataset.with_data::<i32>(&[1, 2, 3]);
    });
    let file = File::open(&default_path).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), None);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    file.close().unwrap();

    let configured_path = dir.path().join("configured.h5");
    let settings = FileSpaceSettings::page().with_persistence(true).build();
    writer.create_with_settings(&configured_path, "values", settings, |dataset| {
        dataset.with_data::<i32>(&[4, 5]);
    });
    let file = File::open(&configured_path).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(settings));
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [4, 5]
    );
    file.close().unwrap();
}

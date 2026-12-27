use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::{ChunkIndex, File, Layout, PartialEdgeFiltering};

use crate::dataset::{self, Filter, Unlimited};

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

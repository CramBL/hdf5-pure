use core::ops::Range;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private as format;
use hdf5_pure_space::__private::AGGREGATE_BLOCK_SIZE;
use rstest::rstest;
use test_util::global_heap;
use test_util::temp;
use test_util::widths::Widths;

use crate::ContiguousStorage;
use crate::File;
use crate::FileBuilder;
use crate::Layout;
use crate::edit::SpaceOwnership;
use crate::edit::test_util as edit_test_util;

#[rstest]
#[case::plain(0, &[])]
#[case::userblock(USERBLOCK_SIZE, &[(0, USERBLOCK_SIZE)])]
fn a_contiguous_i32_dataset_has_complete_ownership(
    #[case] userblock: u64,
    #[case] userblock_space: &[(u64, u64)],
) {
    let path = temp::temp_path("supported_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();
    let engine = edit_test_util::open_engine(&path);
    let ownership: SpaceOwnership = engine.storage_snapshot();
    assert!(ownership.unclassified_space.is_empty());
    assert_eq!(ownership.userblock_space, userblock_space);
    ownership.assert_exact();
    assert_eq!(
        ownership
            .live_raw_space
            .iter()
            .map(|&(_, len)| len)
            .sum::<u64>(),
        12
    );
    drop(engine);
}

#[rstest]
fn default_creation_leaves_only_unused_metadata_spare_unclassified(
    #[values(0, USERBLOCK_SIZE)] userblock: u64,
) {
    let path = temp::temp_path("default_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();
    let data = contiguous_extent(&path, "d");
    let reader = File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    reader.close().unwrap();
    let engine = edit_test_util::open_engine(&path);
    let ownership = engine.storage_snapshot();
    let metadata_end = ownership
        .live_metadata_space
        .iter()
        .map(|&(start, len)| start + len)
        .max()
        .unwrap();
    assert_eq!(ownership.live_raw_space, [(data.start, 12)]);
    assert_eq!(ownership.free_space_manager_space, []);
    assert_eq!(ownership.reusable_free_space, []);
    assert_eq!(ownership.trailing_slack_space, []);
    assert_eq!(
        ownership.unclassified_space,
        [(metadata_end, data.start - metadata_end)]
    );
    let superblock_len = format::write::Superblock::new(engine.superblock())
        .unwrap()
        .encoded_size() as u64;
    assert_eq!(
        data.start,
        userblock + superblock_len + AGGREGATE_BLOCK_SIZE
    );
    ownership.assert_classified(&[(metadata_end, data.start - metadata_end)]);
    assert_eq!(ownership.logical_size, data.end);
    assert_eq!(ownership.physical_size, data.end);
    drop(engine);
}

#[rstest]
#[case::dataset(true, 0)]
#[case::compact_attribute(false, 0)]
#[case::dense_attribute(false, 12)]
fn variable_length_collections_are_live_raw_space(
    #[case] dataset: bool,
    #[case] attributes: usize,
) {
    let path = temp::temp_path("variable_length_ownership.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    if dataset {
        builder
            .create_dataset("d")
            .with_vlen_strings(&["alpha", "beta"]);
    } else {
        builder.set_attr(
            "labels",
            AttrValue::VarLenAsciiCharArray(vec!["alpha".into(), "beta".into()]),
        );
        for index in 0..attributes {
            builder.set_attr(&format!("a{index}"), AttrValue::I64(1));
        }
    }
    builder.write(&path).unwrap();
    let mut expected: Vec<(u64, u64)> =
        global_heap::collection_ranges(&std::fs::read(&path).unwrap(), Widths::EIGHT)
            .into_iter()
            .map(|collection| (collection.start, collection.end - collection.start))
            .collect();
    if dataset {
        let data = contiguous_extent(&path, "d");
        expected.push((data.start, data.end - data.start));
    }
    expected.sort_unstable();
    let engine = edit_test_util::open_engine(&path);

    engine.storage_snapshot().assert_exact();
    let mut live_raw_space = engine.storage_snapshot().live_raw_space;
    live_raw_space.sort_unstable();
    assert_eq!(live_raw_space, expected);
    drop(engine);
}

fn contiguous_extent(path: &Path, dataset: &str) -> Range<u64> {
    let file = File::from_bytes(std::fs::read(path).unwrap()).unwrap();
    let layout = file.dataset(dataset).unwrap().layout().unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = layout
    else {
        panic!("expected allocated contiguous storage, got {layout:?}");
    };
    address.get()..address.get() + size
}

const USERBLOCK_SIZE: u64 = 512;

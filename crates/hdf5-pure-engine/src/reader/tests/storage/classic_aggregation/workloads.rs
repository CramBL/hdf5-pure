use alloc::collections::BTreeSet;
use std::path::Path;

use hdf5_pure_core::FileSpaceStrategy;
use rstest::rstest;
use test_util_hdf5::aggregation;
use test_util_hdf5::aggregation::Object;
use test_util_hdf5::aggregation::Step;
use test_util_hdf5::aggregation::Workload;
use test_util_hdf5::file_space;

use super::report;
use crate::File;
use crate::FileAccessProperties;
use crate::FileCreateProperties;
use crate::edit::SpaceOwnership;
use crate::reader::test_util as reader_test_util;

#[rstest]
fn hdf5_pure_writes_no_free_space_manager_under_aggr_or_none(
    #[values(FileSpaceStrategy::Aggr, FileSpaceStrategy::None)] strategy: FileSpaceStrategy,
    #[values(
        aggregation::METADATA_HEAVY,
        aggregation::SMALL_RAW,
        aggregation::ALTERNATING,
        aggregation::GLOBAL_HEAP,
        aggregation::FREED_EXTENT,
        aggregation::BLOCK_EDGES
    )]
    workload: Workload,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workload.h5");

    let file = create_file(&path, strategy, true);
    for step in workload.steps {
        apply_step(*step, &file);
        assert_eq!(
            reader_test_util::ownership(&file)
                .unwrap()
                .free_space_manager_space,
            [],
            "{step:?}"
        );
    }
    drop(file);

    let file = File::open(&path).unwrap();
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(
        (info.strategy(), info.persist(), info.manager_addrs()),
        (strategy, false, [].as_slice())
    );
    assert_eq!(file.persisted_free_sections().unwrap(), None);
}

#[rstest]
fn hdf5_pure_places_every_allocation_of_an_edit_under_none_at_or_past_the_end_of_the_file(
    #[values(
        aggregation::METADATA_HEAVY,
        aggregation::SMALL_RAW,
        aggregation::ALTERNATING,
        aggregation::GLOBAL_HEAP,
        aggregation::FREED_EXTENT,
        aggregation::BLOCK_EDGES
    )]
    workload: Workload,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workload.h5");

    let file = create_file(&path, FileSpaceStrategy::None, false);
    let mut strings = Vec::new();
    for step in workload.steps {
        let before = reader_test_util::ownership(&file).unwrap();
        apply_step(*step, &file);
        let after = reader_test_util::ownership(&file).unwrap();

        let placed = live_extents(&after)
            .difference(&live_extents(&before))
            .copied()
            .collect::<Vec<_>>();
        assert!(
            placed.iter().all(|&(addr, _)| addr >= before.logical_size),
            "{step:?} placed {placed:?} below the end of the file at {}",
            before.logical_size
        );
        if let Step::Create(object) = *step {
            assert!(!placed.is_empty(), "{step:?} placed no extent");
            if let Object::Strings(name) = object {
                strings.push((name, before.logical_size));
            }
        }
    }
    drop(file);

    let bytes = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    for (name, end) in strings {
        let collection = aggregation::collection_address(
            &bytes,
            reader_test_util::contiguous_extent(&file, name).start,
        );
        assert!(
            collection >= end,
            "{name:?} stores its strings in a collection at {collection}, below the end of the file at {end}"
        );
    }
}

#[rstest]
fn hdf5_pure_places_a_workload_under_page_as_recorded(
    #[values(
        aggregation::METADATA_HEAVY,
        aggregation::SMALL_RAW,
        aggregation::ALTERNATING,
        aggregation::GLOBAL_HEAP,
        aggregation::FREED_EXTENT,
        aggregation::BLOCK_EDGES
    )]
    workload: Workload,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workload.h5");

    let file = create_file(&path, FileSpaceStrategy::Page, true);
    let mut report = format!(
        "PAGE allocation workload: {}\n\n\
         All sizes and offsets are in bytes. End offsets are exclusive.\n",
        workload.name
    );
    for (index, &step) in workload.steps.iter().enumerate() {
        apply_step(step, &file);
        report::write_page_step(
            &mut report,
            index + 1,
            step,
            reader_test_util::ownership(&file).unwrap(),
        );
    }

    insta::assert_snapshot!(format!("page_{}", workload.name), report);
}

/// Returns the extents that hold metadata, raw data, or a free-space manager.
fn live_extents(ownership: &SpaceOwnership) -> BTreeSet<(u64, u64)> {
    ownership
        .live_metadata_space
        .iter()
        .chain(&ownership.live_raw_space)
        .chain(&ownership.free_space_manager_space)
        .copied()
        .collect()
}

fn create_file(path: &Path, strategy: FileSpaceStrategy, persist: bool) -> File {
    File::create_with_options(
        path,
        FileCreateProperties::new()
            .with_file_space_settings(file_space::build_settings(strategy, |managed| {
                managed.with_persistence(persist)
            })),
        FileAccessProperties::default(),
    )
    .unwrap()
}

fn apply_step(step: Step, file: &File) {
    match step {
        Step::Create(Object::Dataset(name, len)) => {
            file.root()
                .create_dataset(name, |builder| {
                    builder.with_data::<i32>(&vec![aggregation::DATASET_VALUE; len]);
                })
                .unwrap();
        }
        Step::Create(Object::Group(name)) => {
            file.root().create_group(name).unwrap();
        }
        Step::Create(Object::Strings(name)) => {
            file.root()
                .create_dataset(name, |builder| {
                    builder.with_vlen_strings(aggregation::STRINGS);
                })
                .unwrap();
        }
        Step::Delete(name) => file.root().delete(name).unwrap(),
    }
    file.commit().unwrap();
}

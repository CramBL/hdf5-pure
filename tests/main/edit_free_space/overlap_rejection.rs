use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::ManagedFileSpaceSettings;
use hdf5_pure::SyncPolicy;
use rstest::rstest;
use test_util::checksum;
use test_util::global_heap;
use test_util::temp;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::storage;

#[rstest]
fn deleting_a_dataset_stored_in_persisted_free_space_or_a_manager_block_is_rejected(
    #[values(FileSpaceSettings::fsm_aggr(), FileSpaceSettings::page())]
    settings: ManagedFileSpaceSettings,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let path = temp::temp_path("dataset_in_reserved_space.h5");
    write_datasets(&path, settings.with_persistence(true).build(), 4);
    let file = session::open_rw(&path).unwrap();
    file.root().delete("first").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let original = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    let logical_size = file.superblock().eof_address().get();
    let reserved = file
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .sections()
        .map(|section| section.address().get()..section.end_address().get())
        .chain(
            storage::manager_extents(&file, &original)
                .into_iter()
                .map(|range| range.start().get()..range.end().get()),
        )
        .filter(|range| range.end - range.start >= NEIGHBOR_BYTES)
        .collect::<Vec<_>>();
    file.close().unwrap();
    assert!(reserved.len() >= 2, "{reserved:?}");

    for range in reserved {
        std::fs::write(&path, &original).unwrap();
        retarget_contiguous_dataset(&path, "second", range.start);
        let damaged = std::fs::read(&path).unwrap();
        let file =
            File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
                .unwrap();
        file.root().delete("second").unwrap();
        let error = file.commit().unwrap_err();
        assert!(
            matches!(
                error,
                Error::InvalidSpaceOwnershipExtent {
                    address,
                    length: NEIGHBOR_BYTES,
                    previous_end,
                    logical_size: actual_size,
                } if address == range.start
                    && previous_end == range.end
                    && actual_size == logical_size
            ),
            "{range:?}: {error:?}"
        );
        file.close().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), damaged, "{range:?}");
    }
}

#[rstest]
fn deleting_a_dataset_whose_storage_an_earlier_commit_freed_is_rejected(
    #[values(
        FileSpaceSettings::fsm_aggr(),
        FileSpaceSettings::fsm_aggr().with_persistence(true),
        FileSpaceSettings::page().with_persistence(true)
    )]
    settings: ManagedFileSpaceSettings,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
    #[values(&[], &["created"])] created: &[&str],
) {
    let path = temp::temp_path("datasets_sharing_storage.h5");
    write_datasets(&path, settings.build(), 4);
    let shared = file_space::contiguous_extent(&File::open(&path).unwrap(), "first");
    retarget_contiguous_dataset(&path, "second", shared.start);

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    file.root().delete("first").unwrap();
    file.commit().unwrap();
    file.root().delete("second").unwrap();
    for dataset in created {
        create_neighbor(&file, dataset);
    }
    let error = file.commit().unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: NEIGHBOR_BYTES,
                ..
            } if address == shared.start
        ),
        "{error:?}"
    );
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    let second = file.dataset("second").unwrap();
    assert_eq!(file_space::contiguous_extent(&file, "second"), shared);
    assert_eq!(second.read::<i32>().unwrap(), [1; 4]);
}

#[rstest]
#[case::values_written_directly(1 << 18, 0)]
#[case::page_buffer(4, 1 << 20)]
fn a_rejected_deletion_preserves_the_values_of_a_dataset_in_persisted_free_space(
    #[case] elements: usize,
    #[case] page_buffer_size: usize,
) {
    let path = temp::temp_path("rejected_shared_storage_values.h5");
    write_datasets(
        &path,
        FileSpaceSettings::page().with_persistence(true).build(),
        elements,
    );
    let shared = file_space::contiguous_extent(&File::open(&path).unwrap(), "first");
    retarget_contiguous_dataset(&path, "second", shared.start);
    let file = session::open_rw(&path).unwrap();
    file.root().delete("first").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(page_buffer_size),
    )
    .unwrap();
    file.root().delete("second").unwrap();
    file.root()
        .create_dataset("created", |builder| {
            builder.with_data::<i32>(&vec![2; elements]);
        })
        .unwrap();
    let error = file.commit().unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent { address, length, .. }
                if (address..address + length) == shared
        ),
        "{error:?}"
    );
    let expected = vec![1; elements];
    let read = file.dataset("second").unwrap().read::<i32>().unwrap();
    assert!(read == expected);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    let read = file.dataset("second").unwrap().read::<i32>().unwrap();
    assert!(read == expected);
}

#[rstest]
fn overwriting_strings_whose_heap_an_earlier_commit_freed_is_rejected(
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let path = temp::temp_path("strings_heap_shared_with_a_dataset.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["a", "b"]);
    builder.create_dataset("second").with_data::<i32>(&[1; 4]);
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let options = FileAccessProperties::new().with_sync_policy(policy);
    let overwrite = |file: &File| {
        file.dataset("strings")
            .unwrap()
            .write_staged(|builder| {
                builder.with_vlen_strings(&["c", "d"]);
            })
            .unwrap();
        file.commit()
    };

    let file = File::open_rw_with_options(&path, options).unwrap();
    overwrite(&file).unwrap();
    file.close().unwrap();
    let original_heaps = global_heap::collection_starts(&original);
    let mut heaps = global_heap::collection_starts(&std::fs::read(&path).unwrap());
    heaps.retain(|heap| !original_heaps.contains(heap));
    let [heap] = heaps[..] else {
        panic!("expected one new heap collection, got {heaps:?}");
    };

    std::fs::write(&path, &original).unwrap();
    retarget_contiguous_dataset(&path, "second", heap);
    let file = File::open_rw_with_options(&path, options).unwrap();
    overwrite(&file).unwrap();
    file.root().delete("second").unwrap();
    file.commit().unwrap();
    let error = overwrite(&file).unwrap_err();
    assert!(
        matches!(error, Error::InvalidSpaceOwnershipExtent { address, .. } if address == heap),
        "{error:?}"
    );
    file.close().unwrap();
}

#[rstest]
fn deleting_a_dataset_stored_in_an_aggregate_the_same_commit_allocates_from_is_rejected(
    #[values(false, true)] persist: bool,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let path = temp::temp_path("dataset_in_aggregate.h5");
    write_datasets(
        &path,
        FileSpaceSettings::fsm_aggr()
            .with_persistence(persist)
            .build(),
        4,
    );
    let original = std::fs::read(&path).unwrap();
    let options = FileAccessProperties::new().with_sync_policy(policy);

    let file = File::open_rw_with_options(&path, options).unwrap();
    for dataset in ["third", "fourth"] {
        create_neighbor(&file, dataset);
        file.commit().unwrap();
    }
    file.close().unwrap();
    let aggregate = file_space::contiguous_extent(&File::open(&path).unwrap(), "fourth");

    std::fs::write(&path, &original).unwrap();
    retarget_contiguous_dataset(&path, "second", aggregate.start);
    let file = File::open_rw_with_options(&path, options).unwrap();
    create_neighbor(&file, "third");
    file.commit().unwrap();
    file.root().delete("second").unwrap();
    create_neighbor(&file, "fourth");
    let error = file.commit().unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: NEIGHBOR_BYTES,
                ..
            } if address == aggregate.start
        ),
        "{error:?}"
    );
    file.close().unwrap();
    assert_eq!(
        File::open(&path).unwrap().root().datasets().unwrap(),
        ["before", "first", "second", "after", "third"]
    );
}

fn create_neighbor(file: &File, dataset: &str) {
    file.root()
        .create_dataset(dataset, |builder| {
            builder.with_data::<i32>(&[2; 4]);
        })
        .unwrap();
}

fn write_datasets(path: &std::path::Path, settings: FileSpaceSettings, elements: usize) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    for dataset in ["before", "first", "second", "after"] {
        builder
            .create_dataset(dataset)
            .with_data::<i32>(&vec![1; elements]);
    }
    builder.write(path).unwrap();
}

fn retarget_contiguous_dataset(path: &std::path::Path, dataset: &str, address: u64) {
    let mut bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let stored = file_space::contiguous_extent(&file, dataset)
        .start
        .to_le_bytes();
    let header = storage::root_object_address(&file, &bytes, dataset);
    let extents = storage::header_extents(&file, &bytes, header);
    file.close().unwrap();
    let [chunk] = extents.as_slice() else {
        panic!("expected one header chunk, got {extents:?}");
    };
    let at = usize::try_from(chunk.start().get()).unwrap();
    let length = usize::try_from(chunk.length()).unwrap();
    let field = at
        + bytes[at..at + length]
            .windows(stored.len())
            .position(|window| window == stored)
            .unwrap();
    bytes[field..field + stored.len()].copy_from_slice(&address.to_le_bytes());
    checksum::restamp(&mut bytes, at, length);
    std::fs::write(path, bytes).unwrap();
}

const NEIGHBOR_BYTES: u64 = 16;

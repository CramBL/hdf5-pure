use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::UserblockSize;
use rstest::rstest;

use crate::File;
use crate::FileBuilder;
use crate::reader::test_util as reader_test_util;

#[rstest]
fn persistent_creation_recovers_settled_spare_and_reuses_it_after_reopen(
    #[values(0, 512)] userblock: u64,
    #[values(1, 4_096, u64::MAX)] threshold: u64,
) {
    let has_manager = threshold == 1;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("persistent.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(threshold),
    );
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.create_dataset("values").with_data::<i32>(&[17; 16]);
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let free = file.persisted_free_sections().unwrap().unwrap();
    assert_eq!(free.section_count() > 0, has_manager);
    drop(file);
    let file = reader_test_util::open_rw(&path).unwrap();
    let before = reader_test_util::ownership(&file).unwrap();
    assert_eq!(before.physical_size, before.logical_size);
    assert_eq!(before.trailing_slack_space, []);
    assert_eq!(!before.free_space_manager_space.is_empty(), has_manager);
    if has_manager {
        assert_eq!(before.unclassified_space, []);
    }
    file.close().unwrap();
    let file = reader_test_util::open_rw(&path).unwrap();
    let reusable = file.reusable_free_sections().unwrap();
    assert_eq!(reusable.section_count() > 0, has_manager);
    file.root()
        .create_dataset("added", |builder| {
            builder.with_data::<i32>(&[23; 16]);
        })
        .unwrap();
    file.commit().unwrap();
    let extent = reader_test_util::contiguous_extent(&file, "added");
    if has_manager {
        assert!(
            reusable
                .sections()
                .iter()
                .any(|section| section.address().get() <= extent.start
                    && extent.end <= section.end_address().get())
        );
    }
    file.close().unwrap();
    let file = reader_test_util::open_rw(&path).unwrap();
    file.root()
        .create_dataset("third", |builder| {
            builder.with_data::<i32>(&[29; 16]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let file = reader_test_util::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [17; 16]
    );
    assert_eq!(
        file.dataset("added").unwrap().read::<i32>().unwrap(),
        [23; 16]
    );
    assert_eq!(
        file.dataset("third").unwrap().read::<i32>().unwrap(),
        [29; 16]
    );
    let after = reader_test_util::ownership(&file).unwrap();
    assert_eq!(after.physical_size, after.logical_size);
    assert_eq!(after.trailing_slack_space, []);
}

#[rstest]
fn staged_aggr_allocations_reuse_session_windows(
    #[values(0, 512)] userblock: u64,
    #[values(false, true)] reopen: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("session.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.write(&path).unwrap();
    let mut file = File::open_rw(&path).unwrap();
    let original_end = reader_test_util::ownership(&file).unwrap().logical_size;
    file.root()
        .create_dataset("first", |builder| {
            builder.with_data::<i32>(&[23; 16]);
        })
        .unwrap();
    file.commit().unwrap();
    let first = reader_test_util::contiguous_extent(&file, "first");
    let ownership = reader_test_util::ownership(&file).unwrap();
    assert_eq!(ownership.physical_size, ownership.logical_size);
    assert_eq!(ownership.free_space_manager_space, []);
    assert_eq!(ownership.trailing_slack_space, []);
    assert!(
        ownership
            .unclassified_space
            .iter()
            .all(|&(start, length)| start + length <= original_end)
    );
    assert!(!ownership.reusable_free_space.is_empty());
    test_util_hdf5::assert_free_sections!(
        &file.reusable_free_sections().unwrap(),
        &ownership.reusable_free_space,
        PhysicalAddress
    );
    if reopen {
        file.close().unwrap();
        file = File::open_rw(&path).unwrap();
        assert_eq!(file.reusable_free_sections().unwrap().section_count(), 0);
    }
    let before_second = reader_test_util::ownership(&file).unwrap().logical_size;
    file.root()
        .create_dataset("second", |builder| {
            builder.with_data::<i32>(&[29; 16]);
        })
        .unwrap();
    file.commit().unwrap();
    let second = reader_test_util::contiguous_extent(&file, "second");
    if reopen {
        assert!(second.start >= before_second);
    } else {
        assert_eq!(second.start, first.end);
        assert_eq!(
            reader_test_util::ownership(&file).unwrap().logical_size,
            before_second
        );
    }
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("first").unwrap().read::<i32>().unwrap(),
        [23; 16]
    );
    assert_eq!(
        file.dataset("second").unwrap().read::<i32>().unwrap(),
        [29; 16]
    );
    assert_eq!(file.persisted_free_sections().unwrap(), None);
    assert_eq!(
        file.superblock().eof_address().get(),
        std::fs::metadata(&path).unwrap().len()
    );
}

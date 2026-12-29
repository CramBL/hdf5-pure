use std::fs;
use std::io::ErrorKind;

use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent};
use test_util_hdf5::file_space;

use crate::{Error, File, FileAccessProperties, FileBuilder, SyncPolicy};

#[rstest]
#[case::page(FileSpaceStrategy::Page)]
#[case::flat(FileSpaceStrategy::FsmAggr)]
fn unpublished_append_restores_space_before_a_larger_retry(
    #[case] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append-rollback.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(1)
        })
        .with_page_size(FileSpacePageSize::try_from(PAGE_BYTES).unwrap()),
    );
    builder
        .create_dataset("values")
        .with_data::<i32>(&vec![0; CHUNK_ELEMENTS])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMENTS as u64]);
    builder.write(&path).unwrap();
    let properties = FileAccessProperties::new().with_sync_policy(policy);
    let file = File::open_rw_with_options(&path, properties).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    let before = file.disk_bytes().unwrap();
    let observation = File::from_bytes(before.clone()).unwrap();
    let free = observation.persisted_free_sections().unwrap().unwrap();
    assert!(
        free.sections()
            .all(|section| section.length().get() < CHUNK_BYTES)
    );
    let old_eof = observation.file_size();
    assert_eq!(old_eof, before.len() as u64);
    if strategy == FileSpaceStrategy::Page {
        assert_eq!(old_eof % PAGE_BYTES, 0);
        assert_ne!(CHUNK_BYTES % PAGE_BYTES, 0);
    }
    drop(observation);
    disk_log::fail_write_after(0, 0);
    let error = dataset.append(&vec![1; CHUNK_ELEMENTS]).unwrap_err();
    disk_log::clear_failures();
    let Error::Io(error) = error else {
        panic!("expected the injected write error, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert_eq!(file.disk_bytes().unwrap(), before);
    assert_eq!(dataset.shape().unwrap(), [CHUNK_ELEMENTS as u64]);
    assert_eq!(dataset.read::<i32>().unwrap(), vec![0; CHUNK_ELEMENTS]);

    dataset.append(&vec![2; 2 * CHUNK_ELEMENTS]).unwrap();
    let mut expected = vec![0; CHUNK_ELEMENTS];
    expected.extend(vec![2; 2 * CHUNK_ELEMENTS]);
    let retry_image = file.disk_bytes().unwrap();
    let chunks = assert_image(&retry_image, &expected);
    assert!(chunks[1].0 >= old_eof);
    assert_eq!(chunks[2].0, chunks[1].1);
    if strategy == FileSpaceStrategy::Page {
        let failed_end = old_eof + CHUNK_BYTES;
        let failed_padding_end = failed_end.next_multiple_of(PAGE_BYTES);
        assert!(failed_end < failed_padding_end);
        assert!(chunks[2].0 < failed_padding_end && failed_end < chunks[2].1);
    }
    drop(dataset);
    file.close().unwrap();
    assert_image(&fs::read(&path).unwrap(), &expected);
    let file = File::open_rw_with_options(&path, properties).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    dataset.append(&vec![3; CHUNK_ELEMENTS]).unwrap();
    expected.extend(vec![3; CHUNK_ELEMENTS]);
    assert_image(&file.disk_bytes().unwrap(), &expected);
    drop(dataset);
    file.close().unwrap();
    assert_image(&fs::read(&path).unwrap(), &expected);
}

#[test]
fn unpublished_append_failing_before_growth_skips_truncation() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append-rollback-no-growth.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.create_dataset("scratch").with_data::<u8>(&vec![
        7;
        usize::try_from(CHUNK_BYTES * 2)
            .unwrap()
    ]);
    builder
        .create_dataset("values")
        .with_data::<i32>(&vec![0; CHUNK_ELEMENTS])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMENTS as u64]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("scratch").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    let before = file.disk_bytes().unwrap();
    let observation = File::from_bytes(before.clone()).unwrap();
    assert!(
        observation
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .any(|section| section.length().get() >= CHUNK_BYTES)
    );
    drop(observation);

    disk_log::start();
    disk_log::fail_write_after(0, 0);
    disk_log::fail_resize_after(0, FailurePoint::Before);
    let error = dataset.append(&vec![1; CHUNK_ELEMENTS]).unwrap_err();
    let trace = disk_log::finish();
    disk_log::clear_failures();

    let Error::Io(error) = error else {
        panic!("expected the injected write error, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert!(
        !trace
            .events
            .iter()
            .any(|event| matches!(event, IoEvent::Resize { .. })),
        "rollback without file growth should not resize: {:?}",
        trace.events
    );
    assert_eq!(file.disk_bytes().unwrap(), before);

    dataset.append(&vec![2; CHUNK_ELEMENTS]).unwrap();
    let mut expected = vec![0; CHUNK_ELEMENTS];
    expected.extend(vec![2; CHUNK_ELEMENTS]);
    drop(dataset);
    file.close().unwrap();
    assert_image(&fs::read(&path).unwrap(), &expected);
}

fn assert_image(bytes: &[u8], expected: &[i32]) -> Vec<(u64, u64)> {
    let file = File::from_bytes(bytes.to_vec()).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.shape().unwrap(), [expected.len() as u64]);
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let chunks = dataset.chunks().unwrap();
    assert_eq!(chunks.len(), expected.len() / CHUNK_ELEMENTS);
    let free = file.persisted_free_sections().unwrap().unwrap();
    let mut extents = Vec::new();
    for chunk in chunks {
        assert_eq!(chunk.storage_size(), CHUNK_BYTES);
        let start = chunk.address().get();
        let end = start + chunk.storage_size();
        assert!(end <= bytes.len() as u64);
        for &(other_start, other_end) in &extents {
            assert!(start >= other_end || other_start >= end);
        }
        for section in free.sections() {
            let address: RelativeAddress = section.address();
            assert!(section.end_address().get() <= bytes.len() as u64);
            assert!(
                address.get() >= end || start >= section.end_address().get(),
                "free section {section:?} overlaps chunk {chunk:?}"
            );
        }
        extents.push((start, end));
    }
    extents
}

const CHUNK_ELEMENTS: usize = 32_800;
const CHUNK_BYTES: u64 = CHUNK_ELEMENTS as u64 * 4;
const PAGE_BYTES: u64 = 4096;

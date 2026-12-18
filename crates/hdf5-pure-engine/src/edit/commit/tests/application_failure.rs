use std::io::ErrorKind;

use hdf5_pure_core::AttrValue;
use rstest::rstest;
use test_util::disk_log::{self, FailurePoint, IoEvent};

use crate::{Error, File, FileAccessProperties, FileBuilder, FileLocking};

#[rstest]
#[case::write(|| disk_log::fail_write_after(0, 4), "injected disk write failure")]
#[case::barrier(
    || disk_log::fail_sync_after(0, FailurePoint::Before),
    "injected disk synchronization failure"
)]
fn application_failure_before_publication_discards_the_batch(
    #[case] inject: fn(),
    #[case] message: &str,
) {
    let path = test_util::temp::temp_path("application-failure.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("value").with_data::<i32>(&[7, 11]);
    builder
        .create_dataset("removed")
        .with_data::<i32>(&[0; 1_024]);
    builder.write(&path).unwrap();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_locking(FileLocking::Disabled)
            .with_page_buffer_size(0),
    )
    .unwrap();
    file.root().delete("removed").unwrap();
    file.commit().unwrap();
    let free = file.reusable_free_sections().unwrap();
    assert!(!free.sections().is_empty());
    let root = file.root().header_address().unwrap();

    let mut value = file.dataset("value").unwrap();
    value.write(&[13, 17]).unwrap();
    file.root().set_attr("label", AttrValue::I64(1)).unwrap();
    let created = file
        .root()
        .create_dataset("created", |builder| {
            builder.with_data::<i32>(&[19]);
        })
        .unwrap();
    disk_log::start();
    inject();
    let error = file.commit().unwrap_err();
    disk_log::clear_failures();
    let recording = disk_log::finish();
    let Error::Io(error) = error else {
        panic!("expected the injected I/O failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), message);
    assert!(
        recording
            .events
            .iter()
            .all(|event| !matches!(event, IoEvent::Write { offset: 0, .. }))
    );

    assert!(!file.has_staged_edits());
    assert_eq!(file.reusable_free_sections().unwrap(), free);
    assert_eq!(file.root().header_address().unwrap(), root);
    assert_eq!(value.read::<i32>().unwrap(), [7, 11]);
    let error = created.read::<i32>().unwrap_err();
    assert!(
        matches!(&error, Error::StagingWithdrawn(path) if path == "created"),
        "{error:?}"
    );

    file.root().create_group("unrelated").unwrap();
    file.commit().unwrap();
    let error = created.read::<i32>().unwrap_err();
    assert!(
        matches!(&error, Error::StagingWithdrawn(path) if path == "created"),
        "{error:?}"
    );
    drop((created, value));
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().datasets().unwrap(), ["value"]);
    assert_eq!(reopened.root().groups().unwrap(), ["unrelated"]);
    assert!(reopened.root().attrs().unwrap().is_empty());
    assert_eq!(
        reopened.dataset("value").unwrap().read::<i32>().unwrap(),
        [7, 11]
    );
}

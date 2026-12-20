//! Integration checks for [`SyncPolicy`].
//!
//! Library tests verify barrier counts and power-loss invariants under deferred
//! frees. These tests verify through the public API that [`SyncPolicy::OnClose`]
//! produces the same HDF5 content as [`SyncPolicy::Always`] and honors the same
//! `sync`, `close`, and default-policy contracts.

use hdf5_pure::{AttrValue, Error, File, FileAccessProperties, SyncPolicy};

use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::file_space;

/// A file with one unlimited chunked dataset, so a session can reach it by both
/// an immediate append and a staged commit.
fn fixture(path: &std::path::Path) {
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).pure_create(path);
}

/// Drives one read-write session across immediate and staged writes under `policy`.
fn write_everything(path: &std::path::Path, policy: SyncPolicy) {
    fixture(path);
    let file =
        File::open_rw_with_options(path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();

    // Immediate: the ordered, barriered in-place append.
    file.dataset("d")
        .unwrap()
        .append(&[8i32, 9, 10, 11])
        .unwrap();
    // Staged: a new group, a new dataset, and an attribute, applied by commits.
    file.root().create_group("g").unwrap();
    file.commit().unwrap();
    file.group("g")
        .unwrap()
        .create_dataset("inner", |b| {
            b.with_data::<f64>(&[2.5; 4]).with_shape(&[4]);
        })
        .unwrap();
    file.root().set_attr("tag", AttrValue::I64(7)).unwrap();
    file.commit().unwrap();

    // Request a mid-session checkpoint before `close` issues the closing barrier.
    file.sync().unwrap();
    file.close().unwrap();
}

#[test]
fn on_close_writes_the_same_content_as_always() {
    let dir = tempfile::tempdir().unwrap();
    let always_path = dir.path().join("always.h5");
    let on_close_path = dir.path().join("on_close.h5");
    write_everything(&always_path, SyncPolicy::Always);
    write_everything(&on_close_path, SyncPolicy::OnClose);

    for path in [&always_path, &on_close_path] {
        let f = File::open(path).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read::<i32>().unwrap(),
            (0..12).collect::<Vec<_>>()
        );
        assert_eq!(
            f.dataset("g/inner").unwrap().read::<f64>().unwrap(),
            vec![2.5; 4]
        );
        assert_eq!(
            f.root().attrs().unwrap().get("tag").unwrap().as_i64(),
            Some(7)
        );
    }
}

/// `sync` is a write-path operation: a read-only file has nothing to make
/// durable and says so, rather than reporting a success it did not perform.
#[test]
fn sync_is_refused_on_a_read_only_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ro.h5");
    fixture(&path);

    let file = File::open(&path).unwrap();
    assert!(
        matches!(file.sync(), Err(Error::ReadOnly)),
        "a read-only file must refuse sync"
    );
}

/// A sealed file refuses `sync` like every other write-path method — and needs
/// no sync, because `close` issued one. This is the pair that makes `OnClose`
/// a contract with no recipe attached: the caller cannot sync a closed file, and
/// does not have to.
#[test]
fn a_closed_file_refuses_sync_and_does_not_need_one() {
    let dir = tempfile::tempdir().unwrap();

    // A file that persists its free space, so `close` has manager re-homing to
    // do after the last barrier the caller could have asked for.
    let path = dir.path().join("persist.h5");
    file_space::write_persisting_unlimited_i32(&path, 8, 4, 1);

    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.dataset("d")
        .unwrap()
        .append(&[8i32, 9, 10, 11])
        .unwrap();
    file.root().create_group("g").unwrap();

    let handle = file.clone();
    file.close().unwrap();
    assert!(
        matches!(handle.sync(), Err(Error::FileClosed)),
        "a closed file must refuse sync; close already issued the barrier"
    );
    assert!(
        matches!(handle.root().create_group("late"), Err(Error::FileClosed)),
        "and must still be sealed against writes"
    );

    drop(handle);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(
        f.group("g").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
}

/// The default is the durable one: an application that never mentions the policy
/// keeps every barrier it had before this setting existed.
#[test]
fn the_default_policy_is_always() {
    assert_eq!(
        FileAccessProperties::new().sync_policy(),
        SyncPolicy::Always
    );
    assert_eq!(
        FileAccessProperties::default().sync_policy(),
        SyncPolicy::Always
    );
    assert_eq!(
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .sync_policy(),
        SyncPolicy::OnClose,
        "and the accessor reports what was asked for"
    );
}

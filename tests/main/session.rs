use hdf5_pure::{File, FileBuilder, SyncPolicy, UserblockSize};
use rstest::rstest;
use test_util_hdf5::session;

#[rstest]
#[case::zero_base(None)]
#[case::userblock(Some(4096))]
fn open_rw_selects_on_close_sync_policy(#[case] userblock: Option<u64>) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("session.h5");
    let mut builder = FileBuilder::new();
    if let Some(size) = userblock {
        builder.with_userblock(UserblockSize::try_from(size).unwrap());
    }
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    assert_eq!(file.access_properties().sync_policy(), SyncPolicy::OnClose);
    file.root()
        .create_dataset("values", |dataset| {
            dataset.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
}

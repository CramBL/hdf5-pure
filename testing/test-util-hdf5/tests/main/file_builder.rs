use hdf5_pure_core::AttrValue;
use hdf5_pure_engine::File;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::file_builder::MultiObjectTree;
use test_util_hdf5::file_space::FileSpaceConfiguration;
use test_util_hdf5::session;

#[rstest]
fn multi_object_tree_round_trips_with_file_space_and_payload(
    #[values(
        FileSpaceConfiguration::None,
        FileSpaceConfiguration::FsmAggrPersistent,
        FileSpaceConfiguration::PagePersistent
    )]
    file_space: FileSpaceConfiguration,
) {
    let path = temp::temp_path("multi_object_tree.h5");
    let values = [1.5, -2.25, 3.75];
    let payload = [0xAA_u8; 32];
    let tree = MultiObjectTree::new(2, 3, &values)
        .with_file_space_settings(file_space.settings())
        .with_payload_attribute(&payload);
    assert_eq!(tree.group_count(), 2);
    assert_eq!(tree.datasets_per_group(), 3);
    assert_eq!(tree.dataset_count(), 6);
    assert_eq!(tree.object_count(), 8);

    tree.build().write(&path).unwrap();
    let reopened = File::open(&path).unwrap();
    tree.assert_contents(&reopened, "multi_object_tree");
    reopened.close().unwrap();
}

#[test]
fn open_rw_copy_writes_template_and_persists_edits() {
    let path = temp::temp_path("open_rw_copy.h5");
    let values = [4.0, 5.0];
    let template = MultiObjectTree::new(1, 1, &values)
        .build()
        .finish()
        .unwrap();

    let editable = session::open_rw_copy(&path, &template).unwrap();
    let mut dataset = editable
        .dataset(&MultiObjectTree::dataset_path(0, 0))
        .unwrap();
    dataset
        .set_attr(MultiObjectTree::COUNTER_ATTRIBUTE, AttrValue::I64(9))
        .unwrap();
    drop(dataset);
    editable.commit().unwrap();
    editable.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let stored = test_util_hdf5::attr::attrs_map(
        reopened
            .dataset(&MultiObjectTree::dataset_path(0, 0))
            .unwrap()
            .attrs()
            .unwrap(),
    );
    assert_eq!(
        stored.get(MultiObjectTree::COUNTER_ATTRIBUTE),
        Some(&AttrValue::I64(9))
    );
    reopened.close().unwrap();
}

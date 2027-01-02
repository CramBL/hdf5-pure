use core::num::NonZeroU32;

use hdf5_pure::{
    AttrValue, CompoundMember, CompoundType, Datatype, DatatypeMemberName, Error, File,
    FileBuilder, LinkTarget, Object,
};

#[test]
fn group_and_staged_group_commit_datatype_persist_and_expose_pre_commit_visibility() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commit-datatype-visibility.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_dt", Datatype::u16());
    builder.create_group_with("g", |group| {
        group.create_dataset("child").with_data::<i32>(&[1, 2]);
    });
    builder
        .create_group("replaced_group")
        .create_dataset("old")
        .with_data::<i32>(&[9]);
    builder.write(&path).unwrap();

    let custom_compound = Datatype::Compound(
        CompoundType::new(
            NonZeroU32::new(12).unwrap(),
            vec![
                CompoundMember::new(DatatypeMemberName::new("a").unwrap(), 0, Datatype::i32()),
                CompoundMember::new(DatatypeMemberName::new("b").unwrap(), 4, Datatype::f64()),
            ],
        )
        .unwrap(),
    );

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("root_dt", Datatype::f64())
        .unwrap();
    file.group("g")
        .unwrap()
        .commit_datatype("nested_dt", custom_compound.clone())
        .unwrap();
    file.root()
        .create_group_with("fresh", |group| {
            group
                .commit_datatype("inner_dt", Datatype::i64())
                .commit_datatype("/anchored_dt", Datatype::u32());
        })
        .unwrap();

    file.root().delete("replaced_group").unwrap();
    file.root()
        .commit_datatype("replaced_group", Datatype::i32())
        .unwrap();

    let mut root_dts = file.root().named_datatypes().unwrap();
    root_dts.sort();
    assert_eq!(
        root_dts,
        vec!["anchored_dt", "existing_dt", "replaced_group", "root_dt"]
    );
    assert_eq!(
        file.root().named_datatype("root_dt").unwrap(),
        Datatype::f64()
    );
    assert_eq!(
        file.root().named_datatype("g/nested_dt").unwrap(),
        custom_compound
    );
    assert_eq!(
        file.group("fresh").unwrap().named_datatypes().unwrap(),
        vec!["inner_dt"]
    );
    assert_eq!(
        file.group("fresh")
            .unwrap()
            .named_datatype("inner_dt")
            .unwrap(),
        Datatype::i64()
    );
    assert!(matches!(
        file.object("root_dt").unwrap(),
        Object::NamedDatatype(dt) if dt == Datatype::f64()
    ));
    assert!(matches!(
        file.group("fresh").unwrap().object("inner_dt").unwrap(),
        Object::NamedDatatype(dt) if dt == Datatype::i64()
    ));

    let err = file
        .root()
        .named_datatype_references("root_dt")
        .unwrap_err();
    assert!(
        matches!(err, Error::NotCommitted(ref p) if p == "root_dt"),
        "{err:?}"
    );

    let root_link = file.root().link("root_dt").unwrap().unwrap();
    assert_eq!(root_link.target(), &LinkTarget::Hard);
    let fresh_links: Vec<_> = file
        .group("fresh")
        .unwrap()
        .links()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(fresh_links.len(), 1);
    assert_eq!(fresh_links[0].name().as_str(), Ok("inner_dt"));
    assert_eq!(fresh_links[0].target(), &LinkTarget::Hard);

    assert!(matches!(
        file.dataset("root_dt").unwrap_err(),
        Error::NotADataset(ref p) if p == "root_dt"
    ));
    assert!(matches!(
        file.group("root_dt").unwrap_err(),
        Error::NotAGroup(ref p) if p == "root_dt"
    ));
    assert!(matches!(
        file.root().dataset("root_dt").unwrap_err(),
        Error::NotADataset(ref p) if p == "root_dt"
    ));
    assert!(matches!(
        file.root().group("root_dt").unwrap_err(),
        Error::NotAGroup(ref p) if p == "root_dt"
    ));

    assert!(matches!(
        file.dataset("replaced_group/old").unwrap_err(),
        Error::NotAGroup(ref p) if p == "replaced_group"
    ));
    assert!(matches!(
        file.object("replaced_group/old").unwrap_err(),
        Error::NotAGroup(ref p) if p == "replaced_group"
    ));
    assert!(matches!(
        file.group("replaced_group/old").unwrap_err(),
        Error::NotAGroup(ref p) if p == "replaced_group"
    ));

    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().named_datatype("root_dt").unwrap(),
        Datatype::f64()
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("root_dt")
            .unwrap(),
        1
    );
    assert_eq!(
        reopened.root().named_datatype("g/nested_dt").unwrap(),
        custom_compound
    );
    assert_eq!(
        reopened.root().named_datatype("fresh/inner_dt").unwrap(),
        Datatype::i64()
    );
    assert_eq!(
        reopened.root().named_datatype("anchored_dt").unwrap(),
        Datatype::u32()
    );
    assert_eq!(
        reopened.root().named_datatype("replaced_group").unwrap(),
        Datatype::i32()
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("replaced_group")
            .unwrap(),
        1
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn facade_set_attr_committed_persists_on_groups_staged_groups_and_datasets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("facade-set-attr-committed.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.create_dataset("ds").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("staged_f64", Datatype::f64())
        .unwrap();
    file.root()
        .set_attr_committed("root_a", AttrValue::I32(10), "existing_i32")
        .unwrap();
    file.root()
        .create_group_with("g", |group| {
            group.set_attr_committed("group_a", AttrValue::F64(2.5), "/staged_f64");
        })
        .unwrap();
    let mut ds = file.dataset("ds").unwrap();
    ds.set_attr_committed("ds_a", AttrValue::I32(20), "/existing_i32")
        .unwrap();
    drop(ds);
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("existing_i32")
            .unwrap(),
        3
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("staged_f64")
            .unwrap(),
        2
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(reopened.root().attrs().unwrap())["root_a"],
        AttrValue::I32(10)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(reopened.group("g").unwrap().attrs().unwrap())["group_a"],
        AttrValue::F64(2.5)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(reopened.dataset("ds").unwrap().attrs().unwrap())["ds_a"],
        AttrValue::I32(20)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn facade_create_dataset_with_committed_datatype_and_attrs_roundtrips_and_decrements_on_delete() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("facade-create-dataset-committed.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("staged_f64", Datatype::f64())
        .unwrap();
    let pending = file
        .root()
        .create_dataset("d1", |ds| {
            ds.with_data::<i32>(&[4, 5])
                .with_committed_datatype("existing_i32")
                .set_attr_committed("a_staged", AttrValue::F64(1.5), "/staged_f64");
        })
        .unwrap();
    assert_eq!(pending.datatype().unwrap(), Datatype::i32());
    drop(pending);

    file.root()
        .create_group_with("g", |group| {
            group.create_dataset("d2", |ds| {
                ds.with_data::<f64>(&[2.5, 3.5])
                    .with_committed_datatype("staged_f64")
                    .set_attr_committed("a_existing", AttrValue::I32(8), "existing_i32");
            });
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.root()
            .named_datatype_references("existing_i32")
            .unwrap(),
        3
    );
    assert_eq!(
        file.root().named_datatype_references("staged_f64").unwrap(),
        3
    );

    file.root().delete("d1").unwrap();
    file.root().delete("g/d2").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("existing_i32")
            .unwrap(),
        1
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("staged_f64")
            .unwrap(),
        1
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

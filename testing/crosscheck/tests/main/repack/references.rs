use hdf5_pure::File;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::RepackOptions;
use libhdf5::ObjectReference as _;
use libhdf5::ObjectReference1;
use libhdf5::ReferencedObject;
use rstest::rstest;
use test_util_hdf5::assertion;
use test_util_hdf5::file_space;
use test_util_hdf5::native::file;

#[rstest]
#[case::preserved(None)]
#[case::page(Some(FileSpaceStrategy::Page))]
#[case::none(Some(FileSpaceStrategy::None))]
fn repack_roundtrips_c_object_reference_dataset(#[case] strategy: Option<FileSpaceStrategy>) {
    use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_refs.h5");
    let dst = dir.path().join("refs_repacked.h5");

    // libhdf5 writes two targets plus a dataset of object references to
    // them (one in the root, one in a subgroup).
    {
        let file = file::libhdf5_create_v18(&src);
        file.new_dataset::<f64>()
            .shape((3,))
            .create("alpha")
            .unwrap()
            .write(&[1.0f64, 2.0, 3.0])
            .unwrap();
        let grp = file.create_group("grp").unwrap();
        grp.new_dataset::<i32>()
            .shape((4,))
            .create("beta")
            .unwrap()
            .write(&[10i32, 20, 30, 40])
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[31_i32])
            .create("raw")
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[47_i32])
            .create("x�")
            .unwrap();
        let refs = vec![
            ObjectReference1::create(&file, "alpha").unwrap(),
            ObjectReference1::create(&file, "grp/beta").unwrap(),
            ObjectReference1::create(&file, "/").unwrap(),
            ObjectReference1::create(&file, "raw").unwrap(),
            ObjectReference1::create(&file, "x�").unwrap(),
        ];
        file.new_dataset::<ObjectReference1>()
            .shape((5,))
            .create("refs")
            .unwrap()
            .write(&refs)
            .unwrap();
        test_util_hdf5::native::dense_links::rename_link_bytes(&file, b"raw", b"x\xff");
        drop(grp);
        file.close().unwrap();
    }

    let options = strategy.map_or_else(RepackOptions::new, |strategy| {
        RepackOptions::new()
            .with_file_space_settings(file_space::build_settings(strategy, |managed| {
                managed.with_persistence(true)
            }))
    });
    hdf5_pure::repack(&src, &dst, &options).unwrap();

    // hdf5-pure sees the repacked datatype as an object reference (not converted).
    let f = File::open(&dst).unwrap();
    assert!(
        matches!(
            f.dataset("refs").unwrap().datatype().unwrap(),
            hdf5_pure::Datatype::Reference(reference)
                if reference.kind() == hdf5_pure::ReferenceKind::Object
        ),
        "repacked datatype must stay an object reference"
    );

    // libhdf5 dereferences each repacked reference to the right
    // object, proving that the addresses were rewritten to the new locations
    // and not copied stale.
    let c = libhdf5::File::open(&dst).unwrap();
    let cds = c.dataset("refs").unwrap();
    let cvals = cds.read_raw::<ObjectReference1>().unwrap();
    assert_eq!(cvals.len(), 5);
    let object = cvals[0].dereference(&c).unwrap();
    let ReferencedObject::Dataset(alpha) = object else {
        panic!("ref 0 should resolve to a dataset, got {object:?}");
    };
    assert_eq!(alpha.read_raw::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
    let object = cvals[1].dereference(&c).unwrap();
    let ReferencedObject::Dataset(beta) = object else {
        panic!("ref 1 should resolve to a dataset, got {object:?}");
    };
    assert_eq!(beta.read_raw::<i32>().unwrap(), vec![10, 20, 30, 40]);
    let root = cvals[2].dereference(&c).unwrap();
    assert!(
        matches!(root, ReferencedObject::Group(_)),
        "ref 2 should resolve to the root group, got {root:?}"
    );
    let object = cvals[3].dereference(&c).unwrap();
    let ReferencedObject::Dataset(raw) = object else {
        panic!("expected a dataset, got {object:?}");
    };
    let object = cvals[4].dereference(&c).unwrap();
    let ReferencedObject::Dataset(utf8) = object else {
        panic!("expected a dataset, got {object:?}");
    };
    assert_eq!(raw.read_raw::<i32>().unwrap(), [31]);
    assert_eq!(utf8.read_raw::<i32>().unwrap(), [47]);
    assert_ne!(
        raw.loc_info().unwrap().token,
        utf8.loc_info().unwrap().token
    );
    drop(alpha);
    drop(beta);
    drop(root);
    drop(raw);
    drop(utf8);
    drop(cvals);
    drop(cds);
    c.close().unwrap();
    f.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn repack_refuses_reference_to_dropped_object() {
    use libhdf5::{ObjectReference as _, ObjectReference1};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_refs_drop.h5");
    let dst = dir.path().join("refs_drop_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<f64>()
            .shape((2,))
            .create("target")
            .unwrap()
            .write(&[1.0f64, 2.0])
            .unwrap();
        let refs = vec![ObjectReference1::create(&file, "target").unwrap()];
        file.new_dataset::<ObjectReference1>()
            .shape((1,))
            .create("refs")
            .unwrap()
            .write(&refs)
            .unwrap();
        file.close().unwrap();
    }

    // Dropping the referenced object must fail the repack by name and never
    // silently leave a dangling reference.
    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("target")).unwrap_err();
    assertion::repack_unsupported(
        err,
        r#"dataset "refs": object reference to dropped object "target" cannot be repacked"#,
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

#[test]
fn an_object_reference_through_a_dropped_alias_resolves_to_the_surviving_link() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("aliased_reference.h5");
    let dst = dir.path().join("repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        file.create_group("g")
            .unwrap()
            .new_dataset::<i32>()
            .shape((3,))
            .create("d1")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        file.link_hard("g/d1", "g/d2").unwrap();
        file.new_dataset::<ObjectReference1>()
            .shape((2,))
            .create("refs")
            .unwrap()
            .write(&[
                ObjectReference1::create(&file, "g/d1").unwrap(),
                ObjectReference1::create(&file, "g").unwrap(),
            ])
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("g/d1")).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let refs = c
        .dataset("refs")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let ReferencedObject::Dataset(dataset) = refs[0].dereference(&c).unwrap() else {
        panic!("expected the first reference to read a dataset");
    };
    assert_eq!(dataset.name(), "/g/d2");
    assert_eq!(dataset.read_raw::<i32>().unwrap(), vec![1, 2, 3]);
    let ReferencedObject::Group(group) = refs[1].dereference(&c).unwrap() else {
        panic!("expected the second reference to read a group");
    };
    assert_eq!(group.name(), "/g");
    assert_eq!(group.member_names().unwrap(), vec!["d2"]);
}

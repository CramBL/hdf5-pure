use hdf5_pure::File;
use hdf5_pure::RepackOptions;
use test_util_hdf5::assertion;

/// A compound whose members include a variable-length string stores a 16-byte
/// global-heap reference *inside* each element. Copying those element bytes
/// verbatim leaves the reference pointing at a collection in the source file's
/// address space, which the destination never allocates (issue #201). Repack has
/// to re-stage the payloads through the destination's own heap and rewrite the
/// embedded references, exactly as it does for a top-level VL dataset.
///
/// libhdf5 is the independent reader here: this crate's own reader
/// resolves the heap lazily and reads `read_raw` bytes without validating the
/// embedded addresses, so a self-round-trip alone would not catch a stale one.
#[test]
fn repack_roundtrips_c_compound_with_vlen_string_member() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    #[derive(libhdf5::H5Type, Clone, Debug, PartialEq)]
    #[repr(C)]
    struct Labelled {
        id: i32,
        label: VarLenUnicode,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_compound_vlen.h5");
    let dst = dir.path().join("compound_vlen_repacked.h5");

    let rows = [
        "alpha",
        "",
        "gamma",
        "δelta",
        "a longer label than the rest",
    ];
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<Labelled> = rows
            .iter()
            .enumerate()
            .map(|(i, s)| Labelled {
                id: i as i32 * 10,
                label: VarLenUnicode::from_str(s).unwrap(),
            })
            .collect();
        file.new_dataset::<Labelled>()
            .shape((rows.len(),))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    // The datatype must stay a compound carrying a variable-length member, not
    // be flattened or converted.
    let f = File::open(&dst).unwrap();
    let ds = f.dataset("rows").unwrap();
    let datatype = ds.datatype().unwrap();
    let hdf5_pure::Datatype::Compound(compound) = datatype else {
        panic!("expected a compound datatype, got {datatype:?}");
    };
    assert_eq!(compound.members().len(), 2);
    assert!(
        matches!(
            compound.members()[1].datatype(),
            hdf5_pure::Datatype::VariableLength(_)
        ),
        "the label member must stay variable-length"
    );

    // libhdf5 reads every row back - the interop proof that the
    // embedded heap references name collections in the *destination*.
    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c.dataset("rows").unwrap().read_raw::<Labelled>().unwrap();
    assert_eq!(cvals.len(), rows.len());
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(cvals[i].id, i as i32 * 10, "row {i} id differs");
        assert_eq!(cvals[i].label.as_str(), *row, "row {i} label differs");
    }
}

/// A compound can carry several variable-length members of different kinds, and
/// each one's reference stores a *count* in the units of its own base type: bytes
/// for a string, elements for a sequence. Re-staging has to keep those units
/// straight per member, not per dataset.
#[test]
fn repack_roundtrips_c_compound_with_two_vlen_members() {
    use core::str::FromStr as _;
    use libhdf5::types::{VarLenArray, VarLenUnicode};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        label: VarLenUnicode,
        id: i64,
        samples: VarLenArray<i32>,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_compound_two_vlen.h5");
    let dst = dir.path().join("compound_two_vlen_repacked.h5");

    let labels = ["first", "", "third"];
    let samples: Vec<Vec<i32>> = vec![vec![1, 2, 3], vec![], vec![-9, 400_000]];
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<Row> = labels
            .iter()
            .zip(&samples)
            .enumerate()
            .map(|(i, (l, s))| Row {
                label: VarLenUnicode::from_str(l).unwrap(),
                id: i as i64 - 1,
                samples: VarLenArray::from_slice(s.as_slice()),
            })
            .collect();
        file.new_dataset::<Row>()
            .shape((labels.len(),))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c.dataset("rows").unwrap().read_raw::<Row>().unwrap();
    assert_eq!(cvals.len(), labels.len());
    for i in 0..labels.len() {
        assert_eq!(cvals[i].label.as_str(), labels[i], "row {i} label differs");
        assert_eq!(cvals[i].id, i as i64 - 1, "row {i} id differs");
        assert_eq!(
            cvals[i].samples.as_slice(),
            samples[i].as_slice(),
            "row {i} samples differ"
        );
    }
}

/// A chunked compound with a variable-length member has to reach the re-staging
/// path, not the verbatim chunk copy: copying compressed chunks would
/// carry the source's heap addresses through untouched, and the destination's own
/// collections have to be placed before the chunks are encoded (issue #109).
#[test]
fn repack_roundtrips_c_chunked_compound_with_vlen_member() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        id: i32,
        label: VarLenUnicode,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_chunked_compound_vlen.h5");
    let dst = dir.path().join("chunked_compound_vlen_repacked.h5");

    let n = 40usize;
    let labels: Vec<String> = (0..n).map(|i| format!("row-{i}")).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<Row> = labels
            .iter()
            .enumerate()
            .map(|(i, l)| Row {
                id: i as i32,
                label: VarLenUnicode::from_str(l).unwrap(),
            })
            .collect();
        file.new_dataset::<Row>()
            .shape((n,))
            .chunk((8,))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    // Chunking must survive the rebuild, not be flattened to contiguous.
    let f = File::open(&dst).unwrap();
    assert!(
        matches!(
            f.dataset("rows").unwrap().layout().unwrap(),
            hdf5_pure::Layout::Chunked { .. }
        ),
        "repacked dataset must stay chunked"
    );

    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c.dataset("rows").unwrap().read_raw::<Row>().unwrap();
    assert_eq!(cvals.len(), n);
    for i in 0..n {
        assert_eq!(cvals[i].id, i as i32, "row {i} id differs");
        assert_eq!(cvals[i].label.as_str(), labels[i], "row {i} label differs");
    }
}

/// An object-header address embedded in a compound member goes stale on rewrite
/// for the same reason a top-level one does: the destination puts the target
/// object somewhere else. Copying the element bytes verbatim leaves a file whose
/// fixed-size members read back correctly and whose references dereference into
/// whatever now occupies that address. This test dereferences the rows,
/// beyond reading their raw bytes.
#[test]
fn repack_roundtrips_c_compound_with_object_reference_member() {
    use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        id: i32,
        target: ObjectReference1,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_compound_ref.h5");
    let dst = dir.path().join("compound_ref_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("alpha")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        let grp = file.create_group("grp").unwrap();
        grp.new_dataset::<i32>()
            .shape((2,))
            .create("beta")
            .unwrap()
            .write(&[40i32, 50])
            .unwrap();
        let vals = vec![
            Row {
                id: 7,
                target: ObjectReference1::create(&file, "alpha").unwrap(),
            },
            Row {
                id: 8,
                target: ObjectReference1::create(&file, "grp/beta").unwrap(),
            },
        ];
        file.new_dataset::<Row>()
            .shape((vals.len(),))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c.dataset("rows").unwrap().read_raw::<Row>().unwrap();
    assert_eq!(cvals.len(), 2);
    assert_eq!(cvals[0].id, 7);
    assert_eq!(cvals[1].id, 8);

    // Each embedded reference must resolve to its own target's *new* address, and
    // that target must still hold the right data.
    let expected: [&[i32]; 2] = [&[1, 2, 3], &[40, 50]];
    for (i, row) in cvals.iter().enumerate() {
        let object = row.target.dereference(&c).unwrap();
        let ReferencedObject::Dataset(ds) = object else {
            panic!("row {i}: expected a dataset, got {object:?}");
        };
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            expected[i],
            "row {i} reference resolves to the wrong dataset"
        );
    }
}

/// The refusals that guard the top-level object-reference path have to guard the
/// embedded one too: a reference into a dropped subtree cannot be rewritten to
/// anything meaningful, so the repack must fail by name and never emit a
/// dangling address.
#[test]
fn repack_refuses_compound_reference_to_dropped_object() {
    use libhdf5::{ObjectReference as _, ObjectReference1};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        id: i32,
        target: ObjectReference1,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_compound_ref_dropped.h5");
    let dst = dir.path().join("compound_ref_dropped_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((2,))
            .create("doomed")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        let vals = vec![Row {
            id: 1,
            target: ObjectReference1::create(&file, "doomed").unwrap(),
        }];
        file.new_dataset::<Row>()
            .shape((1,))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("doomed")).unwrap_err();
    assertion::repack_unsupported(
        err,
        r#"dataset "rows": object reference to dropped object "doomed" cannot be repacked"#,
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

/// A compound can carry a variable-length member *and* an object-reference
/// member. Both kinds of embedded address go stale on rewrite, so rewriting only
/// the first kind found leaves the other pointing into the source file, so the
/// original defect survives for the one shape that reaches both paths.
///
/// The reference is dereferenced, because a stale address decodes as an
/// ordinary 8-byte value.
#[test]
fn repack_roundtrips_c_compound_with_both_vlen_and_reference_members() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;
    use libhdf5::{ObjectReference as _, ObjectReference1, ReferencedObject};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        label: VarLenUnicode,
        id: i32,
        target: ObjectReference1,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_compound_both.h5");
    let dst = dir.path().join("compound_both_repacked.h5");

    let labels = ["alpha", "", "gamma"];
    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("pointee")
            .unwrap()
            .write(&[11i32, 22, 33])
            .unwrap();
        let vals: Vec<Row> = labels
            .iter()
            .enumerate()
            .map(|(i, l)| Row {
                label: VarLenUnicode::from_str(l).unwrap(),
                id: i as i32,
                target: ObjectReference1::create(&file, "pointee").unwrap(),
            })
            .collect();
        file.new_dataset::<Row>()
            .shape((labels.len(),))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c.dataset("rows").unwrap().read_raw::<Row>().unwrap();
    assert_eq!(cvals.len(), labels.len());
    for (i, row) in cvals.iter().enumerate() {
        assert_eq!(row.label.as_str(), labels[i], "row {i} label differs");
        assert_eq!(row.id, i as i32, "row {i} id differs");
        let object = row.target.dereference(&c).unwrap();
        let ReferencedObject::Dataset(ds) = object else {
            panic!("row {i}: expected a dataset, got {object:?}");
        };
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            vec![11, 22, 33],
            "row {i} reference resolves to the wrong data"
        );
    }
}

/// The object-reference refusals must not be reachable-around by adding a
/// variable-length member: a reference into a dropped subtree cannot be rewritten
/// to anything meaningful whatever else the compound carries.
#[test]
fn repack_refuses_dropped_target_in_a_compound_that_also_has_a_vlen_member() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;
    use libhdf5::{ObjectReference as _, ObjectReference1};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        label: VarLenUnicode,
        target: ObjectReference1,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_both_dropped.h5");
    let dst = dir.path().join("both_dropped_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((2,))
            .create("doomed")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        let vals = vec![Row {
            label: VarLenUnicode::from_str("x").unwrap(),
            target: ObjectReference1::create(&file, "doomed").unwrap(),
        }];
        file.new_dataset::<Row>()
            .shape((1,))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("doomed")).unwrap_err();
    assertion::repack_unsupported(
        err,
        r#"dataset "rows": object reference to dropped object "doomed" cannot be repacked"#,
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

/// Likewise the chunked rejection: an object address inside a compressed chunk
/// would need rewriting in place, and a variable-length member alongside it does
/// not make that possible.
#[test]
fn repack_refuses_chunked_compound_with_both_vlen_and_reference_members() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;
    use libhdf5::{ObjectReference as _, ObjectReference1};

    #[derive(libhdf5::H5Type, Clone, Debug)]
    #[repr(C)]
    struct Row {
        label: VarLenUnicode,
        target: ObjectReference1,
    }

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_both_chunked.h5");
    let dst = dir.path().join("both_chunked_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((2,))
            .create("pointee")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        let vals: Vec<Row> = (0..8)
            .map(|i| Row {
                label: VarLenUnicode::from_str(&format!("r{i}")).unwrap(),
                target: ObjectReference1::create(&file, "pointee").unwrap(),
            })
            .collect();
        file.new_dataset::<Row>()
            .shape((8,))
            .chunk((4,))
            .create("rows")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        err,
        "dataset \"rows\": chunked or filtered datasets with an object-reference member cannot be repacked (their addresses live inside compressed chunks and would need rewriting in place)",
    );
}

use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MaxExtent;
use hdf5_pure::RepackOptions;
use hdf5_pure::VariableLengthType;
use hdf5_pure::VlenStringReadOptions;
use rstest::rstest;
use test_util_hdf5::file_space;

#[rstest]
#[case::preserved(None)]
#[case::page(Some(FileSpaceStrategy::Page))]
#[case::none(Some(FileSpaceStrategy::None))]
fn repack_roundtrips_c_vlen_string_dataset(#[case] strategy: Option<FileSpaceStrategy>) {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen.h5");
    let dst = dir.path().join("vlen_repacked.h5");

    let words = ["alpha", "beta", "gamma", "", "δelta"];
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<VarLenUnicode> = words
            .iter()
            .map(|s| VarLenUnicode::from_str(s).unwrap())
            .collect();
        file.new_dataset::<VarLenUnicode>()
            .shape((words.len(),))
            .create("labels")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    // A VL-string dataset the C library wrote must now round-trip faithfully.
    let options = strategy.map_or_else(RepackOptions::new, |strategy| {
        RepackOptions::new()
            .with_file_space_settings(file_space::build_settings(strategy, |managed| {
                managed.with_persistence(true)
            }))
    });
    hdf5_pure::repack(&src, &dst, &options).unwrap();

    // hdf5-pure reads the repacked values back, in order, including the empty
    // and non-ASCII elements.
    let f = File::open(&dst).unwrap();
    let labels = f.dataset("labels").unwrap();
    let got = labels
        .read_vlen_strings(VlenStringReadOptions::default())
        .unwrap();
    assert_eq!(got, words);

    // The datatype must remain variable-length, not be silently converted to a
    // fixed-length string.
    assert!(
        matches!(
            labels.datatype().unwrap(),
            hdf5_pure::Datatype::VariableLength(_)
        ),
        "repacked datatype must stay variable-length"
    );

    // libhdf5 agrees on both values and that the datatype is
    // variable-length, which is the real interop proof.
    let c = libhdf5::File::open(&dst).unwrap();
    let cds = c.dataset("labels").unwrap();
    let cvals = cds.read_raw::<VarLenUnicode>().unwrap();
    let cstrings: Vec<String> = cvals.iter().map(|v| v.as_str().to_owned()).collect();
    assert_eq!(cstrings, words);
    assert!(
        cds.dtype().unwrap().is::<VarLenUnicode>(),
        "C library must see a variable-length Unicode string datatype"
    );
}

/// libhdf5 fills a collection and allocates another, so a large enough
/// variable-length dataset it writes already spans several of them. Repack
/// re-stages that data through fresh collections of its own, which is only
/// faithful if both the read and the write sides carry each element's
/// collection along with its index.
#[test]
fn repack_roundtrips_c_vlen_dataset_spanning_many_collections() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_many.h5");
    let dst = dir.path().join("vlen_many_repacked.h5");

    // Past one collection's 65,535-object index, so the destination splits too.
    let count = u16::MAX as usize + 5_000;
    let words: Vec<String> = (0..count).map(|i| format!("s{i}")).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<VarLenUnicode> = words
            .iter()
            .map(|s| VarLenUnicode::from_str(s).unwrap())
            .collect();
        file.new_dataset::<VarLenUnicode>()
            .shape((count,))
            .create("labels")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let got = f
        .dataset("labels")
        .unwrap()
        .read_vlen_strings(VlenStringReadOptions::default())
        .unwrap();
    assert_eq!(got, words);

    // The reference library agrees, element for element.
    let c = libhdf5::File::open(&dst).unwrap();
    let cvals = c
        .dataset("labels")
        .unwrap()
        .read_raw::<VarLenUnicode>()
        .unwrap();
    assert_eq!(cvals.len(), count);
    for i in [0, 65_534, 65_535, count - 1] {
        assert_eq!(cvals[i].as_str(), words[i], "element {i} differs");
    }
}

#[test]
fn repack_roundtrips_vlen_string_2d() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_2d.h5");
    let dst = dir.path().join("vlen_2d_repacked.h5");

    // 2x3 grid, row-major.
    let words = ["a", "bb", "ccc", "", "ee", "ffffff"];
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<VarLenUnicode> = words
            .iter()
            .map(|s| VarLenUnicode::from_str(s).unwrap())
            .collect();
        file.new_dataset::<VarLenUnicode>()
            .shape((2, 3))
            .create("grid")
            .unwrap()
            .write_raw(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let grid = f.dataset("grid").unwrap();
    assert_eq!(grid.shape().unwrap(), vec![2, 3]);
    assert_eq!(
        grid.read_vlen_strings(VlenStringReadOptions::default())
            .unwrap(),
        words
    );

    // C library agrees on shape and values.
    let c = libhdf5::File::open(&dst).unwrap();
    let cds = c.dataset("grid").unwrap();
    assert_eq!(cds.shape(), vec![2, 3]);
    let cvals = cds.read_raw::<VarLenUnicode>().unwrap();
    let cstrings: Vec<String> = cvals.iter().map(|v| v.as_str().to_owned()).collect();
    assert_eq!(cstrings, words);
}

#[test]
fn repack_roundtrips_c_vlen_sequence_dataset() {
    use libhdf5::types::VarLenArray;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_seq.h5");
    let dst = dir.path().join("vlen_seq_repacked.h5");

    // libhdf5 writes a non-string VL dataset (`H5T_VLEN { i32 }`),
    // including an empty sequence.
    let seqs: Vec<Vec<i32>> = vec![vec![1, 2, 3], vec![], vec![-7, 42, 0, 99], vec![5]];
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<VarLenArray<i32>> = seqs
            .iter()
            .map(|s| VarLenArray::from_slice(s.as_slice()))
            .collect();
        file.new_dataset::<VarLenArray<i32>>()
            .shape((seqs.len(),))
            .create("seqs")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    // hdf5-pure must see the repacked datatype as a non-string variable-length
    // sequence (not silently converted).
    let f = File::open(&dst).unwrap();
    let ds = f.dataset("seqs").unwrap();
    assert!(
        matches!(
            ds.datatype().unwrap(),
            hdf5_pure::Datatype::VariableLength(VariableLengthType::Sequence(_))
        ),
        "repacked datatype must stay a non-string variable-length sequence"
    );

    // libhdf5 reads the exact sequences back - the interop proof
    // that the re-staged global heap and rebuilt references are valid.
    let c = libhdf5::File::open(&dst).unwrap();
    let cds = c.dataset("seqs").unwrap();
    let cvals = cds.read_raw::<VarLenArray<i32>>().unwrap();
    let got: Vec<Vec<i32>> = cvals.iter().map(|v| v.as_slice().to_vec()).collect();
    assert_eq!(got, seqs);
}

/// A chunked VL-string dataset the C library wrote repacks into an equally
/// chunked one, with its heap references rebuilt against the new file's
/// collections (issue #109). libhdf5 reading the *output* is the check
/// that those rebuilt addresses are real.
#[test]
fn repack_roundtrips_chunked_vlen_string_dataset() {
    use core::str::FromStr as _;
    use libhdf5::types::VarLenUnicode;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_chunked.h5");
    let dst = dir.path().join("vlen_chunked_repacked.h5");

    let expected: Vec<String> = (0..8).map(|i| format!("word{i}")).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let vals: Vec<VarLenUnicode> = expected
            .iter()
            .map(|s| VarLenUnicode::from_str(s).unwrap())
            .collect();
        file.new_dataset::<VarLenUnicode>()
            .shape((8,))
            .chunk((4,))
            .create("chunked_labels")
            .unwrap()
            .write(&vals)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        File::open(&dst)
            .unwrap()
            .dataset("chunked_labels")
            .unwrap()
            .read_string()
            .unwrap(),
        expected
    );
    let f = libhdf5::File::open(&dst).unwrap();
    let ds = f.dataset("chunked_labels").unwrap();
    assert!(
        ds.is_chunked(),
        "repack must reproduce the source's chunked layout, not flatten it"
    );
    let read: Vec<String> = ds
        .read_raw::<VarLenUnicode>()
        .unwrap()
        .into_iter()
        .map(|s| s.as_str().to_owned())
        .collect();
    assert_eq!(read, expected);
}

/// The compressed and resizable variants of the same path, written by this crate
/// and repacked: the pipeline and the unlimited dimension must survive, and the
/// C library must read the result.
#[test]
fn repack_roundtrips_filtered_and_resizable_vlen_string_datasets() {
    use libhdf5::types::VarLenUnicode;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("filtered_vlen.h5");
    let dst = dir.path().join("filtered_vlen_repacked.h5");

    let words: Vec<String> = (0..40).map(|i| format!("label-{i}")).collect();
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    {
        let mut b = hdf5_pure::FileBuilder::new();
        b.create_dataset("compressed")
            .with_vlen_strings(&refs)
            .with_chunks(&[8])
            .with_deflate(DeflateLevel::Six);
        b.create_dataset("growable")
            .with_vlen_strings(&refs)
            .with_shape(&[words.len() as u64])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[8]);
        b.write(&src).unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let out = File::open(&dst).unwrap();
    for name in ["compressed", "growable"] {
        assert_eq!(
            out.dataset(name).unwrap().read_string().unwrap(),
            words,
            "{name} did not survive the repack"
        );
    }

    let f = libhdf5::File::open(&dst).unwrap();
    let compressed = f.dataset("compressed").unwrap();
    assert!(
        !compressed.filters().is_empty(),
        "repack must carry the deflate pipeline onto the rebuilt dataset"
    );
    assert!(
        f.dataset("growable").unwrap().is_resizable(),
        "repack must carry the unlimited dimension onto the rebuilt dataset"
    );
    for name in ["compressed", "growable"] {
        let read: Vec<String> = f
            .dataset(name)
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .into_iter()
            .map(|s| s.as_str().to_owned())
            .collect();
        assert_eq!(read, words, "C library disagreed on {name}");
    }
}

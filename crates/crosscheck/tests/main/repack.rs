#![cfg(feature = "__libhdf5-1.10")]
//! Repack crosschecks against libhdf5.

use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::ChunkIndex;
use hdf5_pure::DeflateLevel;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FilterId;
use hdf5_pure::PersistedFreeSpacePolicy;
use hdf5_pure::TraversalLimit;
use hdf5_pure::VariableLengthType;
use hdf5_pure::{
    Error, File, FillTime, FormatError, MaxExtent, RepackOptions, VlenStringReadOptions,
};
use libhdf5::GroupStorageType;
use libhdf5::ObjectReference as _;
use libhdf5::ObjectReference1;
use libhdf5::ReferencedObject;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use rstest::rstest;

use test_util_hdf5::chunk_filter;
use test_util_hdf5::chunk_index;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::{absence, assertion, file, fixtures};

use crate::test_util::hard_link_graphs::RepeatedObjectGraph;
use crate::test_util::hard_link_graphs::TreeGraph;

#[test]
fn c_file_repacked_then_read_by_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_src.h5");
    let dst = dir.path().join("repacked.h5");

    // libhdf5 writes alpha (f64), doomed (i32, to be dropped), and a group
    // grp/beta (i32), using the 1.10+ format.
    {
        let file = libhdf5::File::create(&src).unwrap();
        fixtures::populate_libhdf5_edit_repack_starter(&file, &[7, 8, 9, 10]);
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("doomed")).unwrap();

    // hdf5-pure reads the repacked file: survivors intact, dropped gone.
    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("alpha").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("grp/beta").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");

    // libhdf5 agrees - the real interop proof.
    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        c.dataset("grp/beta").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    absence::assert_libhdf5_absent(&c.dataset("doomed").unwrap_err(), "doomed");
}

#[rstest]
#[case::preserved(None)]
#[case::none(Some(FileSpaceStrategy::None))]
#[case::aggr(Some(FileSpaceStrategy::Aggr))]
#[case::fsm(Some(FileSpaceStrategy::FsmAggr))]
#[case::page(Some(FileSpaceStrategy::Page))]
fn repack_rebuilds_a_native_persistent_page_files_allocation_policy(
    #[case] strategy: Option<FileSpaceStrategy>,
) {
    let directory = tempfile::tempdir().unwrap();
    let src = directory.path().join("native.h5");
    let dst = directory.path().join("repacked.h5");
    let values: Vec<i32> = (0..4096).map(|index| index % 13).collect();
    {
        let native = libhdf5::FileBuilder::new()
            .with_fapl(|properties| properties.libver_v110())
            .with_fcpl(|properties| {
                properties
                    .file_space_strategy(CStrategy::FreeSpaceManager {
                        paged: true,
                        persist: true,
                        threshold: 0,
                    })
                    .file_space_page_size(16_384)
            })
            .create(&src)
            .unwrap();
        native
            .new_dataset_builder()
            .with_data(&vec![99i32; 20_000])
            .create("drop_me")
            .unwrap();
        native
            .new_dataset::<i32>()
            .shape([values.len()])
            .chunk([512])
            .shuffle()
            .deflate(6)
            .create("values")
            .unwrap()
            .write_raw(&values)
            .unwrap();
        native.unlink("drop_me").unwrap();
        native.close().unwrap();
    }
    let source_settings = FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(0)
        .with_page_size(FileSpacePageSize::try_from(16_384).unwrap())
        .build();
    let expected = strategy.map_or(source_settings, |strategy| {
        file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(0)
        })
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
    });
    let source = File::open(&src).unwrap();
    assert_eq!(source.file_space_settings().unwrap(), Some(source_settings));
    let source_info = source.file_space_info().unwrap().unwrap();
    assert!(
        !source
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .managers()
            .is_empty()
    );
    let source_dataset = source.dataset("values").unwrap();
    let pipeline = source_dataset.filter_pipeline().unwrap();
    let encoded = encoded_chunks(&src, "values");
    assert_eq!(encoded.len(), 8);
    assert!(encoded.iter().all(|(_, mask, _)| *mask == 0));
    drop(source_dataset);
    drop(source);
    let mut options = RepackOptions::new();
    if strategy.is_some() {
        options = options.with_file_space_settings(expected);
    }
    hdf5_pure::repack(&src, &dst, &options).unwrap();
    let output = File::open(&dst).unwrap();
    assert_eq!(output.file_space_settings().unwrap(), Some(expected));
    let output_info = output.file_space_info().unwrap().unwrap();
    let dataset = output.dataset("values").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), values);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![512]));
    assert_eq!(dataset.filter_pipeline().unwrap(), pipeline);
    assert_eq!(encoded_chunks(&dst, "values"), encoded);
    if expected.persist() {
        let free = output.persisted_free_sections().unwrap().unwrap();
        assert!(!free.managers().is_empty());
        assert_ne!(output_info.manager_addrs(), source_info.manager_addrs());
        assert_ne!(output_info.eoa_pre_fsm(), source_info.eoa_pre_fsm());
    } else {
        assert!(output_info.manager_addrs().is_empty());
        assert_eq!(output.persisted_free_sections().unwrap(), None);
        if expected.strategy() == FileSpaceStrategy::None {
            assert!(std::fs::metadata(&dst).unwrap().len() < expected.page_size().get());
            assert!(
                dataset
                    .chunks()
                    .unwrap()
                    .iter()
                    .any(|chunk| { chunk.address().get() % expected.page_size().get() != 0 })
            );
        }
    }
    drop(dataset);
    drop(output);
    {
        let native = libhdf5::File::open(&dst).unwrap();
        let properties = native.create_plist().unwrap();
        let native_strategy = match expected.strategy() {
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page => CStrategy::FreeSpaceManager {
                paged: expected.strategy() == FileSpaceStrategy::Page,
                persist: expected.persist(),
                threshold: expected.threshold(),
            },
            FileSpaceStrategy::Aggr => CStrategy::PageAggregation,
            FileSpaceStrategy::None => CStrategy::None,
        };
        assert_eq!(
            properties.get_file_space_strategy().unwrap(),
            native_strategy
        );
        assert_eq!(
            properties.get_file_space_page_size().unwrap(),
            expected.page_size().get()
        );
        assert_eq!(
            native.dataset("values").unwrap().read_raw::<i32>().unwrap(),
            values
        );
        drop(properties);
        native.close().unwrap();
    }
    let output = File::open_rw_with_options(
        &dst,
        FileAccessProperties::new()
            .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
    )
    .unwrap();
    output
        .root()
        .create_dataset("added", |dataset| {
            dataset.with_data::<i32>(&[4, 5, 6]);
        })
        .unwrap();
    output.commit().unwrap();
    output.close().unwrap();
    let native = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        native.dataset("values").unwrap().read_raw::<i32>().unwrap(),
        values
    );
    assert_eq!(
        native.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        [4, 5, 6]
    );
}

#[rstest]
#[case::page(FileSpaceStrategy::Page)]
#[case::none(FileSpaceStrategy::None)]
fn repack_policy_overrides_preserve_native_encoded_chunks_with_skipped_filters(
    #[case] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let src = directory.path().join("masked.h5");
    let dst = directory.path().join("repacked.h5");
    let chunks = [[1, 2, 3, 4], [5, 6, 7, 8]];
    chunk_filter::write_masked_chunks(&src, 0x8000_0002, &chunks);
    let original = encoded_chunks(&src, "d");
    assert_eq!(original.len(), 2);
    assert!(original.iter().all(|(_, mask, _)| *mask == 0x8000_0002));
    let options = RepackOptions::new()
        .with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true)
        }));
    hdf5_pure::repack(&src, &dst, &options).unwrap();
    assert_eq!(encoded_chunks(&dst, "d"), original);
    let source = File::open(&src).unwrap();
    let output = File::open(&dst).unwrap();
    let source_dataset = source.dataset("d").unwrap();
    let dataset = output.dataset("d").unwrap();
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![4]));
    assert_eq!(
        dataset.filter_pipeline().unwrap(),
        source_dataset.filter_pipeline().unwrap()
    );
    assert_eq!(dataset.read::<i32>().unwrap(), chunks.concat());
    drop(dataset);
    drop(output);
    let native = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        chunks.concat()
    );
}

fn encoded_chunks(path: &Path, dataset_path: &str) -> Vec<(Vec<u64>, u32, Vec<u8>)> {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let dataset = file.dataset(dataset_path).unwrap();
    let mut chunks = dataset.chunks().unwrap();
    chunks.sort_by(|left, right| left.offset().cmp(right.offset()));
    chunks
        .into_iter()
        .map(|chunk| {
            let start = usize::try_from(chunk.address().get()).unwrap();
            let length = usize::try_from(chunk.storage_size()).unwrap();
            let mask = chunk.filter_mask().raw_bits();
            (
                chunk.offset().to_vec(),
                mask,
                bytes[start..start + length].to_vec(),
            )
        })
        .collect()
}

#[test]
fn c_reads_repacked_scale_offset() {
    // hdf5-pure writes an integer dataset compressed with lossless scale-offset,
    // hdf5-pure repacks it (a chunked dataset, so its compressed chunks are copied
    // verbatim with the source filter-pipeline message carried through), and the
    // reference C library decodes the result. That the C library reads the exact
    // values back proves the verbatim-copied chunk format and reused pipeline
    // message are valid and interoperable, not a layout that merely round-trips
    // in-crate.
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("so_src.h5");
    let dst = dir.path().join("so_repacked.h5");

    let data: Vec<i32> = (0..1024).map(|i| 100 + i % 17).collect();
    {
        let mut b = hdf5_pure::FileBuilder::new();
        b.create_dataset("vals")
            .with_data::<i32>(&data)
            .with_chunks(&[128])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0));
        b.write(&src).unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(f.dataset("vals").unwrap().read::<i32>().unwrap(), data);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.dataset("vals").unwrap().read_raw::<i32>().unwrap(), data);
}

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
    // variable-length — the real interop proof.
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
        test_util_hdf5::dense_links::rename_link_bytes(&file, b"raw", b"x\xff");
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
    // object — the proof that the addresses were rewritten to the new locations
    // rather than copied stale.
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

    // Dropping the referenced object must fail the repack by name rather than
    // silently leave a dangling reference.
    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("target")).unwrap_err();
    assertion::repack_unsupported(
        err,
        r#"dataset "refs": object reference to dropped object "target" cannot be repacked"#,
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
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

#[test]
fn c_file_with_fill_times_repacked_then_read_by_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_fill_src.h5");
    let dst = dir.path().join("c_fill_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .fill_time(libhdf5::dataset::FillTime::Never)
            .create("never")
            .unwrap()
            .write(&[1, 2, 3])
            .unwrap();
        file.new_dataset::<f64>()
            .shape((2,))
            .fill_time(libhdf5::dataset::FillTime::Alloc)
            .create("alloc")
            .unwrap()
            .write(&[1.5, 2.5])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((4,))
            .fill_value(42_i32)
            .fill_time(libhdf5::dataset::FillTime::IfSet)
            .create("if_set")
            .unwrap()
            .write(&[10, 20, 30, 40])
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("never").unwrap().fill_time().unwrap(),
        FillTime::Never
    );
    assert_eq!(
        f.dataset("alloc").unwrap().fill_time().unwrap(),
        FillTime::Alloc
    );
    assert_eq!(
        f.dataset("if_set").unwrap().fill_time().unwrap(),
        FillTime::IfSet
    );
    assert_eq!(
        f.dataset("if_set").unwrap().fill_value::<i32>().unwrap(),
        Some(42)
    );

    let c = libhdf5::File::open(&dst).unwrap();
    let never_dcpl = c.dataset("never").unwrap().dcpl().unwrap();
    assert_eq!(never_dcpl.fill_time(), libhdf5::dataset::FillTime::Never);
    let alloc_dcpl = c.dataset("alloc").unwrap().dcpl().unwrap();
    assert_eq!(alloc_dcpl.fill_time(), libhdf5::dataset::FillTime::Alloc);
    let if_set_dcpl = c.dataset("if_set").unwrap().dcpl().unwrap();
    assert_eq!(if_set_dcpl.fill_time(), libhdf5::dataset::FillTime::IfSet);
    assert_eq!(if_set_dcpl.get_fill_value_as::<i32>().unwrap(), Some(42));
    c.close().unwrap();
}

/// A boolean attribute is an HDF5 enumeration, which [`AttrValue`] cannot carry
/// faithfully: it decodes through the integer base type, so the codes reach the
/// caller and `enum[FALSE, TRUE]` does not. Repack used to refuse the whole file
/// over one — the only honest answer while every attribute went through a
/// decode, since the alternative was writing the base type back in its place.
///
/// Copying the message verbatim answers it properly instead: an enumeration
/// carries no address, so its bytes mean the same thing in the destination and
/// the attribute survives with its members. This is the general form of the
/// refusal that went away, not a special case for booleans — a compound or
/// opaque attribute travels for the same reason (issue #241).
#[test]
#[cfg(target_endian = "little")]
fn repack_carries_an_attribute_attr_value_cannot_express_faithfully() {
    use libhdf5::types::TypeDescriptor;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_boolattr.h5");
    let dst = dir.path().join("boolattr_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<f64>()
            .shape((2,))
            .create("data")
            .unwrap();
        ds.write(&[1.0f64, 2.0]).unwrap();
        ds.new_attr::<bool>()
            .shape(())
            .create("active")
            .unwrap()
            .write_scalar(&true)
            .unwrap();
        file.close().unwrap();
    }

    let source_type = {
        let c = libhdf5::File::open(&src).unwrap();
        c.dataset("data")
            .unwrap()
            .attr("active")
            .unwrap()
            .dtype()
            .unwrap()
            .to_descriptor()
            .unwrap()
    };
    assert!(
        matches!(source_type, TypeDescriptor::Boolean),
        "the C library should have written an enumeration: {source_type:?}"
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let attr = c.dataset("data").unwrap().attr("active").unwrap();
    assert_eq!(
        attr.dtype().unwrap().to_descriptor().unwrap(),
        source_type,
        "the enumeration must cross the repack as itself"
    );
    assert!(
        attr.read_scalar::<bool>().unwrap(),
        "and still hold its value"
    );
}

/// What the fail-loud contract still covers once verbatim copying has taken the
/// address-free datatypes off the refusal list.
///
/// An object-reference attribute stores an object-header address, so its bytes
/// cannot be copied, and [`AttrValue`] has no variant to re-encode it from
/// either. Repack must still name it and refuse rather than write a file the
/// attribute is missing from — dropping it silently is the failure this test
/// exists to catch, and the shrinking refusal list makes it the last one holding
/// that line for attributes.
#[test]
fn repack_refuses_an_attribute_whose_address_it_cannot_rewrite() {
    use libhdf5::{ObjectReference as _, ObjectReference1};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_refattr.h5");
    let dst = dir.path().join("refattr_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<f64>()
            .shape((2,))
            .create("data")
            .unwrap();
        ds.write(&[1.0f64, 2.0]).unwrap();
        ds.new_attr::<ObjectReference1>()
            .shape(())
            .create("points_at")
            .unwrap()
            .write_scalar(&ObjectReference1::create(&file, "data").unwrap())
            .unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        err,
        r#"dataset "data": attribute "points_at" has a datatype that cannot be repacked faithfully yet"#,
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

#[test]
fn c_deflate_dataset_repacked_verbatim_read_by_both() {
    // libhdf5 writes a chunked + shuffle + deflate dataset.
    // hdf5-pure repacks it by copying the C library's *own* compressed chunk
    // streams verbatim (it never re-encodes them), then both readers decode the
    // result. That the C library reads its exact values back proves the copied
    // chunk bytes and the carried-through filter-pipeline message remain valid.
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_deflate.h5");
    let dst = dir.path().join("c_deflate_repacked.h5");

    let data: Vec<i32> = (0..4096).map(|i| i % 13).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape((4096,))
            .chunk((512,))
            .shuffle()
            .deflate(6)
            .create("vals")
            .unwrap();
        ds.write_raw(data.as_slice()).unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(f.dataset("vals").unwrap().read::<i32>().unwrap(), data);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.dataset("vals").unwrap().read_raw::<i32>().unwrap(), data);
}

#[test]
fn c_sparse_chunked_lossless_repacked_falls_back() {
    // libhdf5 writes only the first chunks of a chunked dataset, leaving the
    // tail unallocated (a sparse chunk grid). The verbatim path needs a dense
    // grid, so repack falls back to the read-raw + re-encode path. With a lossless
    // pipeline (deflate) that fallback is faithful: the written values survive and
    // the unwritten tail reads back as the fill value (0).
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse.h5");
    let dst = dir.path().join("c_sparse_repacked.h5");

    let n = 2000usize; // chunk 512 -> 4 chunks; only the first ~1000 written
    let written = 1000usize;
    let head: Vec<i32> = (1..=written as i32).collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .deflate(4)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let vals = f.dataset("data").unwrap().read::<i32>().unwrap();
    assert_eq!(vals.len(), n);
    assert_eq!(&vals[..written], head.as_slice());
    assert!(
        vals[written..].iter().all(|&v| v == 0),
        "unwritten tail should read back as the fill value"
    );
}

/// The same fixture in the lossless mode, which repack now reproduces rather
/// than refusing (issue #297).
///
/// It was refused for the fill value, not for the mode: the reference records a
/// defined fill value on **every** scale-offset dataset it writes, and the
/// writer here had nowhere to put one, so re-encoding would have dropped the
/// source's chunk-fill semantics. That covered essentially every C-written and
/// h5py-written scale-offset dataset whose grid has a hole in it.
///
/// The filter parameters are compared entry for entry, because the values alone
/// cannot see the difference: a chunk re-encoded with the fill value dropped
/// decodes to exactly the same numbers, just packed a code point wider and no
/// longer collapsing runs of the fill value.
#[test]
fn c_sparse_chunked_scale_offset_repacks_with_its_fill_value() {
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse_so.h5");
    let dst = dir.path().join("c_sparse_so_repacked.h5");

    let n = 2000usize;
    let written = 1000usize;
    let fill = 7i32;
    // Copies of the fill value inside the written region, so the sentinel is
    // exercised where the data is rather than only where it is missing.
    let head: Vec<i32> = (0..written)
        .map(|i| {
            if i % 5 == 0 {
                fill
            } else {
                100 + (i % 17) as i32
            }
        })
        .collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .scale_offset(CScaleOffset::Integer(0))
            .fill_value(fill)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let parms = |path: &Path| {
        File::open(path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .filter_pipeline()
            .unwrap()
            .into_iter()
            .find(|f| f.id() == FilterId::ScaleOffset)
            .expect("a scale-offset filter")
            .client_data()
            .to_vec()
    };

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let mut want = head.clone();
    want.resize(n, fill);
    assert_eq!(
        File::open(&dst)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        want
    );
    assert_eq!(
        libhdf5::File::open(&dst)
            .unwrap()
            .dataset("data")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        want,
        "the C library must decode the re-encoded chunks"
    );
    assert_eq!(
        parms(&dst),
        parms(&src),
        "the rebuilt filter must record the source's fill value"
    );
}

#[test]
fn c_sparse_chunked_lossy_repack_refused() {
    // libhdf5 writes only the first chunks of a chunked dataset compressed
    // with float D-scale scale-offset (a lossy filter), leaving the tail
    // unallocated (a sparse grid). The verbatim path needs a dense grid, so repack
    // would fall back to the read-raw + re-encode path — but re-encoding a lossy
    // filter is not guaranteed idempotent, so repack must refuse by name rather
    // than risk silently perturbing the data.
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_sparse_lossy.h5");
    let dst = dir.path().join("c_sparse_lossy_repacked.h5");

    let n = 2000usize;
    let written = 1000usize;
    let head: Vec<f64> = (0..written).map(|i| i as f64 * 0.01).collect();
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<f64>()
            .shape([n])
            .chunk([512])
            .scale_offset(CScaleOffset::FloatDScale(3))
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    assertion::repack_unsupported(
        err,
        "dataset \"data\": only lossless integer scale-offset can be repacked faithfully",
    );
    assert!(!dst.exists(), "dst must not be created when repack refuses");
}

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
/// each one's reference stores a *count* in the units of its own base type — bytes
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
/// path rather than the verbatim chunk copy: copying compressed chunks would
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
/// whatever now occupies that address — which is why this test dereferences
/// rather than merely reading the rows.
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
/// anything meaningful, so the repack must fail by name rather than emit a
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
/// the first kind found leaves the other pointing into the source file — the
/// original defect surviving for the one shape that reaches both paths.
///
/// The reference is dereferenced rather than merely read back, because a stale
/// address reads as a perfectly ordinary 8 bytes.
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

/// Likewise the chunked refusal: an object address inside a compressed chunk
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

/// The attribute encodings libhdf5 can write and this crate
/// cannot, carried across a repack and read back by that same library
/// (issue #241).
///
/// This is the half of the fidelity contract no pure-Rust test can reach.
/// `AttrValue` has no byte order, no sub-width precision and no rank above one,
/// so a source this crate *writes* cannot exhibit those losses at all — only a
/// C-written file can, which is exactly the file a user repacks.
/// Every assertion is made through the C library's own type system, so it states
/// what a consumer sees rather than what this crate's reader reports.
#[test]
fn c_written_attribute_encodings_survive_a_repack() {
    use core::str::FromStr as _;
    use libhdf5::types::{FixedAscii, FloatSize, IntSize, TypeDescriptor, VarLenUnicode};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_attr_src.h5");
    let dst = dir.path().join("c_attr_dst.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<f64>()
            .shape((4,))
            .create("data")
            .unwrap();
        ds.write(&[1.0f64, 2.0, 3.0, 4.0]).unwrap();

        // One writer for both owners: an attribute on the root group takes a
        // different path through the repack walk than one on a dataset, and the
        // widening hit both.
        let (ds_loc, root_loc): (&libhdf5::Location, &libhdf5::Location) = (&ds, &file);
        for owner in [ds_loc, root_loc] {
            owner
                .new_attr::<i8>()
                .create("i8")
                .unwrap()
                .write_scalar(&-3i8)
                .unwrap();
            owner
                .new_attr::<i32>()
                .create("i32")
                .unwrap()
                .write_scalar(&-7i32)
                .unwrap();
            owner
                .new_attr::<u16>()
                .create("u16")
                .unwrap()
                .write_scalar(&65535u16)
                .unwrap();
            owner
                .new_attr::<f32>()
                .create("f32")
                .unwrap()
                .write_scalar(&1.5f32)
                .unwrap();
            owner
                .new_attr::<i16>()
                .shape([3])
                .create("i16arr")
                .unwrap()
                .write(&[1i16, 2, 3])
                .unwrap();
            // Rank 2: `AttrValue`'s array variants are all one-dimensional, so a
            // decode flattens this to six elements.
            owner
                .new_attr::<i32>()
                .shape([2, 3])
                .create("rank2")
                .unwrap()
                .write_raw(&[1i32, 2, 3, 4, 5, 6])
                .unwrap();
            // A true variable-length string. Repack carries it across verbatim,
            // and a decode now reports it as `AttrValue::VarLenString` (#383).
            owner
                .new_attr::<VarLenUnicode>()
                .create("vlstr")
                .unwrap()
                .write_scalar(&VarLenUnicode::from_str("hello").unwrap())
                .unwrap();
            // The same, as an array: a scalar and a one-element-per-entry array
            // reach the writer by different paths.
            owner
                .new_attr::<VarLenUnicode>()
                .shape([2])
                .create("vlstrs")
                .unwrap()
                .write_raw(&[
                    VarLenUnicode::from_str("alpha").unwrap(),
                    VarLenUnicode::from_str("beta").unwrap(),
                ])
                .unwrap();
            // A fixed-width string declared far wider than its content: the
            // declared width is the part a decode drops, since it reports the
            // content and nothing else.
            owner
                .new_attr::<FixedAscii<16>>()
                .create("units")
                .unwrap()
                .write_scalar(&FixedAscii::<16>::from_ascii("m/s").unwrap())
                .unwrap();
            // Rank 2 over strings rather than numbers, which is the shape
            // issue #241 measured being flattened.
            owner
                .new_attr::<FixedAscii<4>>()
                .shape([2, 2])
                .create("grid")
                .unwrap()
                .write_raw(&[
                    FixedAscii::<4>::from_ascii("ab").unwrap(),
                    FixedAscii::<4>::from_ascii("cd").unwrap(),
                    FixedAscii::<4>::from_ascii("ef").unwrap(),
                    FixedAscii::<4>::from_ascii("gh").unwrap(),
                ])
                .unwrap();
        }
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    // One row per entry in issue #241's table of what a decode loses.
    let expected: [(&str, TypeDescriptor, Vec<usize>); 10] = [
        ("i8", TypeDescriptor::Integer(IntSize::U1), vec![]),
        ("i32", TypeDescriptor::Integer(IntSize::U4), vec![]),
        ("u16", TypeDescriptor::Unsigned(IntSize::U2), vec![]),
        ("f32", TypeDescriptor::Float(FloatSize::U4), vec![]),
        ("i16arr", TypeDescriptor::Integer(IntSize::U2), vec![3]),
        ("rank2", TypeDescriptor::Integer(IntSize::U4), vec![2, 3]),
        ("vlstr", TypeDescriptor::VarLenUnicode, vec![]),
        ("vlstrs", TypeDescriptor::VarLenUnicode, vec![2]),
        // 16, not 3: the declared width outlives the content.
        ("units", TypeDescriptor::FixedAscii(16), vec![]),
        ("grid", TypeDescriptor::FixedAscii(4), vec![2, 2]),
    ];

    let c = libhdf5::File::open(&dst).unwrap();
    let ds = c.dataset("data").unwrap();
    let (ds_loc, root_loc): (&libhdf5::Location, &libhdf5::Location) = (&ds, &c);
    for (owner_name, owner) in [("dataset data", ds_loc), ("root group", root_loc)] {
        for (name, descriptor, shape) in &expected {
            let attr = owner
                .attr(name)
                .unwrap_or_else(|e| panic!("{owner_name} lost attribute {name:?}: {e}"));
            assert_eq!(
                &attr.dtype().unwrap().to_descriptor().unwrap(),
                descriptor,
                "{owner_name}: attribute {name:?} changed datatype across the repack"
            );
            assert_eq!(
                &attr.shape(),
                shape,
                "{owner_name}: attribute {name:?} changed shape across the repack"
            );
        }
        // The variable-length string is the one whose bytes cannot be copied, so
        // it proves the fallback re-encoded it against the destination's own heap
        // rather than leaving an address pointing into the source.
        assert_eq!(
            owner
                .attr("vlstr")
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
                .as_str(),
            "hello",
            "{owner_name}: the variable-length string must still resolve"
        );
        assert_eq!(
            owner.attr("rank2").unwrap().read_raw::<i32>().unwrap(),
            vec![1, 2, 3, 4, 5, 6]
        );
        assert_eq!(
            owner
                .attr("units")
                .unwrap()
                .read_scalar::<FixedAscii<16>>()
                .unwrap()
                .as_str(),
            "m/s"
        );
        assert_eq!(
            owner
                .attr("vlstrs")
                .unwrap()
                .read_raw::<VarLenUnicode>()
                .unwrap()
                .iter()
                .map(|s| s.as_str().to_owned())
                .collect::<Vec<_>>(),
            ["alpha", "beta"]
        );
        assert_eq!(owner.attr("i8").unwrap().read_scalar::<i8>().unwrap(), -3);
        assert_eq!(
            owner.attr("f32").unwrap().read_scalar::<f32>().unwrap(),
            1.5
        );
    }
}

/// Storage the C library never allocated survives a repack as storage rather
/// than as the values reading it answers with (issue #293).
///
/// By default the reference library does not allocate a contiguous or chunked
/// dataset's storage until something is written to it, so one created and never
/// written allocates no raw data in the file. (Compact data is inline in the layout message
/// and is always present, which is why it is not among the layouts below.)
/// Since #292 reading one answers its fill value for every element, and
/// repack used to write those values out — turning a schema-only file into a
/// fully materialized one of whatever size its shape declared.
///
/// Every layout the source can be in is covered here because each reaches a
/// different part of the writer: a contiguous dataset is preserved by leaving its
/// data address undefined, a chunked one by emitting no chunks and no index, and
/// a filtered one has to carry its pipeline across without a single chunk to
/// apply it to. The attribute on each is what proves the new path still ends at
/// `copy_dataset_attrs` — an early return that skipped it would lose every
/// attribute silently, which is the failure mode that makes each of repack's
/// other exits end there too.
#[test]
fn repack_preserves_c_written_unallocated_storage_in_every_layout() {
    const N: usize = 1000;
    const FILL: i32 = 7;
    // The bytes the elements would occupy if they were written out. Every
    // destination has to come in under this, whatever its metadata costs — a
    // coarse bound, and deliberately the weaker of the two checks: measured
    // before the fix, the *filtered* destination was 665 B, well inside it,
    // because deflate had squeezed a thousand copies of the fill value. What
    // catches that arm is the chunk count below.
    const MATERIALIZED: u64 = (N * size_of::<i32>()) as u64;

    for layout in ["contiguous", "chunked", "filtered", "extensible"] {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.h5");
        let dst = dir.path().join("dst.h5");
        {
            let file = libhdf5::File::create(&src).unwrap();
            let b = file.new_dataset::<i32>().fill_value(FILL);
            // The C builder's shape call changes its type, so each layout is
            // built to completion in its own arm rather than accumulated.
            let ds = match layout {
                "contiguous" => b.shape((N,)).create("col"),
                "chunked" => b.shape((N,)).chunk((100,)).create("col"),
                "filtered" => b
                    .shape((N,))
                    .chunk((100,))
                    .shuffle()
                    .deflate(6)
                    .create("col"),
                _ => b
                    .shape((libhdf5::Extent::resizable(N),))
                    .chunk((100,))
                    .create("col"),
            }
            .unwrap();
            ds.new_attr::<i32>()
                .shape(())
                .create("units")
                .unwrap()
                .write_scalar(&42i32)
                .unwrap();
            drop(ds);
            file.close().unwrap();
        }

        // Ground truth: the source stores nothing, and the C library reads it as
        // the fill value anyway.
        {
            let c = libhdf5::File::open(&src).unwrap();
            assert_eq!(
                c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
                vec![FILL; N],
                "[{layout}] C ground truth"
            );
        }

        hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

        let f = File::open(&dst).unwrap();
        let ds = f.dataset("col").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![N as u64], "[{layout}] shape");
        assert_eq!(
            ds.read::<i32>().unwrap(),
            vec![FILL; N],
            "[{layout}] values still read as the fill value"
        );
        assert_eq!(
            ds.fill_value::<i32>().unwrap(),
            Some(FILL),
            "[{layout}] fill value carried"
        );
        assert_eq!(
            ds.attrs().unwrap().get("units"),
            // libhdf5 wrote it as a 4-byte signed integer, and it keeps
            // that width through the repack and back out of the reader (#350).
            Some(&AttrValue::I32(42)),
            "[{layout}] the attribute survived the new path"
        );

        // Nothing is stored. A contiguous dataset says so by leaving its address
        // undefined; a chunked one by holding no chunks. The chunked
        // destinations index differently from the source — the C library
        // defaults to the 1.8 format and its version-1 B-tree, and this crate
        // writes the 1.10 indices — so only the contiguous layout is comparable
        // field for field, and it has to be: the size recorded beside an
        // undefined address is the extent the dataset would occupy, and writing
        // zero there would contradict `Layout::Contiguous`'s own promise.
        match ds.layout().unwrap() {
            hdf5_pure::Layout::Contiguous { storage, size } => {
                assert_eq!(
                    (storage, size),
                    (hdf5_pure::ContiguousStorage::Unallocated, MATERIALIZED),
                    "[{layout}] the destination must match the source's undefined \
                     address and declared extent"
                );
            }
            hdf5_pure::Layout::Chunked { .. } => assert_eq!(
                ds.chunks().unwrap().len(),
                0,
                "[{layout}] the destination wrote chunks"
            ),
            other @ (hdf5_pure::Layout::Compact { .. } | hdf5_pure::Layout::Virtual | _) => {
                panic!("[{layout}] unexpected destination layout: {other:?}")
            }
        }

        if layout == "filtered" {
            assert_eq!(
                ds.filter_pipeline().unwrap().len(),
                2,
                "[{layout}] shuffle + deflate must be carried onto a dataset with \
                 no chunk to apply them to"
            );
        }
        if layout == "extensible" {
            assert_eq!(
                ds.maxshape().unwrap(),
                Some(vec![MaxExtent::unlimited()]),
                "[{layout}] resizability carried"
            );
            // The one case where the destination is not smaller than the source:
            // an extensible dataset keeps its eagerly built Extensible Array over
            // zero chunks, the same index this crate gives every empty resizable
            // dataset, because an in-place append needs the index to exist
            // already. That costs a few hundred bytes of index and still stores
            // no chunk, which is the part this test is about.
            assert!(
                matches!(ds.chunk_index().unwrap(), Some(ChunkIndex::ExtensibleArray)),
                "[{layout}] a resizable destination keeps its growable index"
            );
        }
        drop(f);

        let dst_len = std::fs::metadata(&dst).unwrap().len();
        assert!(
            dst_len < MATERIALIZED,
            "[{layout}] the destination ({dst_len} B) still carries the \
             {MATERIALIZED} B of elements the source never stored"
        );

        // And the reference library reads back what it wrote in the first place.
        let c = libhdf5::File::open(&dst).unwrap();
        assert_eq!(
            c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
            vec![FILL; N],
            "[{layout}] the C library reads the repacked dataset"
        );
    }
}

#[test]
fn repack_writes_an_empty_compact_dataset_as_contiguous() {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let destination_path = directory.path().join("destination.h5");
    let file = libhdf5::File::create(&source_path).unwrap();
    file.new_dataset::<i32>()
        .layout(libhdf5::plist::dataset_create::Layout::Compact)
        .no_chunk()
        .shape((0, 3))
        .create("values")
        .unwrap();
    file.close().unwrap();
    let source = File::open(&source_path).unwrap();
    assert_eq!(
        source.dataset("values").unwrap().layout().unwrap(),
        hdf5_pure::Layout::Compact { size: 0 }
    );
    drop(source);

    hdf5_pure::repack(&source_path, &destination_path, &RepackOptions::new()).unwrap();

    let destination = File::open(&destination_path).unwrap();
    assert_eq!(
        destination.dataset("values").unwrap().layout().unwrap(),
        hdf5_pure::Layout::Contiguous {
            storage: hdf5_pure::ContiguousStorage::Unallocated,
            size: 0,
        }
    );
    drop(destination);
    let destination = libhdf5::File::open(&destination_path).unwrap();
    let values = destination.dataset("values").unwrap();
    assert!(values.dtype().unwrap().is::<i32>());
    assert_eq!(values.shape(), [0, 3]);
    assert_eq!(values.read_raw::<i32>().unwrap(), Vec::<i32>::new());
}

/// The other side of the same predicate: a dataset that stores *some* of its
/// chunks is not "unallocated", and repack must still carry every element it
/// holds.
///
/// A predicate that answered "stores nothing" from the chunk count being less
/// than the grid would throw the written chunks away, and the neighbouring
/// sparse tests already catch that through the values they lose. What this adds
/// beside the positive case is the geometry those do not have: one *interior*
/// chunk of ten written, so there are holes on both sides of it rather than only
/// a tail.
///
/// It also records what repack does with the holes, which is not what the
/// never-written case does with its whole grid. A sparse source cannot take the
/// verbatim path, so it falls back to read-and-re-encode and the destination
/// stores every slot — one chunk in, ten out, 2,959 B to 4,309 B on this
/// fixture. That is unchanged by #293 and is the case its predicate must *not*
/// catch; asserting the count rather than merely that it is non-zero is what
/// keeps the two apart, since "not empty" is equally true of one chunk and ten.
#[test]
fn repack_keeps_the_chunks_a_partly_written_dataset_holds() {
    const N: usize = 1000;
    const FILL: i32 = 7;
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape((N,))
            .chunk((100,))
            .fill_value(FILL)
            .create("col")
            .unwrap();
        // One chunk of the ten, so the dataset is neither empty nor dense.
        ds.write_slice(&[5i32; 100], 300..400).unwrap();
        file.close().unwrap();
    }

    let mut expected = vec![FILL; N];
    expected[300..400].fill(5);
    {
        let c = libhdf5::File::open(&src).unwrap();
        assert_eq!(
            c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
            expected,
            "C ground truth"
        );
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let ds = f.dataset("col").unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        expected,
        "the written chunk must survive a repack"
    );
    assert_eq!(
        ds.chunks().unwrap().len(),
        10,
        "the sparse fallback re-encodes the whole grid: the source stored one \
         chunk of the ten and the destination stores all ten, which is the \
         behaviour a dataset that stores *something* still gets"
    );
    drop(f);

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("col").unwrap().read_raw::<i32>().unwrap(),
        expected,
        "the C library reads the repacked dataset"
    );
}

#[rstest]
#[case::empty_unlimited(0, libhdf5::dataset::FillTime::IfSet)]
#[case::unwritten_unlimited(2000, libhdf5::dataset::FillTime::Alloc)]
#[case::unwritten_never_fill(2000, libhdf5::dataset::FillTime::Never)]
fn repack_preserves_native_unallocated_lossy_float_datasets(
    #[case] size: usize,
    #[case] fill_time: libhdf5::dataset::FillTime,
) {
    use libhdf5::filters::ScaleOffset as CScaleOffset;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_unwritten_lossy.h5");
    let dst = dir.path().join("c_unwritten_lossy_repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        let ds = file
            .new_dataset::<f64>()
            .shape([libhdf5::Extent::resizable(size)])
            .chunk([512])
            .fill_value(7.25_f64)
            .fill_time(fill_time)
            .scale_offset(CScaleOffset::FloatDScale(7))
            .deflate(4)
            .create("data")
            .unwrap();
        assert_eq!(ds.storage_size(), 0);
        drop(ds);
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    {
        let source = File::open(&src).unwrap();
        let source = source.dataset("data").unwrap();
        let destination = File::open(&dst).unwrap();
        let destination = destination.dataset("data").unwrap();
        assert_eq!(source.chunks().unwrap(), []);
        assert_eq!(destination.chunks().unwrap(), []);
        assert_eq!(
            destination.filter_pipeline().unwrap(),
            source.filter_pipeline().unwrap()
        );
        assert_eq!(
            destination.fill_time().unwrap(),
            source.fill_time().unwrap()
        );
        assert_eq!(destination.fill_value::<f64>().unwrap(), Some(7.25));
        assert_eq!(destination.shape().unwrap(), [u64::try_from(size).unwrap()]);
        assert_eq!(
            destination.maxshape().unwrap(),
            Some(vec![MaxExtent::unlimited()])
        );
        assert_eq!(destination.chunk_shape().unwrap(), Some(vec![512]));
        assert_eq!(destination.datatype().unwrap(), source.datatype().unwrap());
    }

    let source = libhdf5::File::open(&src).unwrap();
    let source_ds = source.dataset("data").unwrap();
    let destination = libhdf5::File::open(&dst).unwrap();
    let destination_ds = destination.dataset("data").unwrap();
    assert_eq!(destination_ds.storage_size(), 0);
    assert_eq!(destination_ds.shape(), [size]);
    assert_eq!(destination_ds.space().unwrap().maxdims(), [None]);
    assert_eq!(destination_ds.chunk(), Some(vec![512]));
    assert_eq!(destination_ds.dtype().unwrap(), source_ds.dtype().unwrap());
    assert_eq!(destination_ds.filters(), source_ds.filters());
    let dcpl = destination_ds.dcpl().unwrap();
    assert_eq!(dcpl.get_fill_value_as::<f64>().unwrap(), Some(7.25));
    assert_eq!(dcpl.fill_time(), fill_time);
    if fill_time != libhdf5::dataset::FillTime::Never {
        assert_eq!(destination_ds.read_raw::<f64>().unwrap(), vec![7.25; size]);
    }
    drop(dcpl);
    drop(destination_ds);
    destination.close().unwrap();
    drop(source_ds);
    source.close().unwrap();
}

/// A dataset's pipeline as `(filter id, is_optional)`, in stored order — the
/// two properties issue #333 is about, and the pair `h5dump` and `H5Pget_filter2`
/// report.
fn pipeline_of(path: &Path, dataset: &str) -> Vec<(FilterId, bool)> {
    File::open(path)
        .unwrap()
        .dataset(dataset)
        .unwrap()
        .filter_pipeline()
        .unwrap()
        .iter()
        .map(|f| (f.id(), f.is_optional()))
        .collect()
}

/// A source pipeline's filter *order* and per-filter *optional* flags survive a
/// re-encoding repack (issue #333).
///
/// The order is not cosmetic. `shuffle -> fletcher32 -> deflate` checksums the
/// shuffled bytes; moving fletcher32 last checksums the deflated bytes instead,
/// so the destination verifies a different thing on read than the source did.
/// And a filter that loses its optional flag becomes mandatory, so a reader that
/// cannot apply it must now fail where it was previously allowed to skip.
///
/// Driven through the *sparse* chunked source that forces the re-encode
/// fallback: the dense verbatim chunk-copy path copies the source's pipeline
/// message byte-exact and never had this defect.
#[test]
fn c_pipeline_order_and_optional_flags_survive_re_encoding_repack() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_order.h5");
    let dst = dir.path().join("c_order_repacked.h5");

    let n = 2000usize; // chunk 512 -> 4 chunks; only the first 1000 written
    let written = 1000usize;
    let head: Vec<i32> = (1..=written as i32).collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([n])
            .chunk([512])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap();
        ds.write_slice(head.as_slice(), 0..written).unwrap();
        file.close().unwrap();
    }

    let source_pipeline = pipeline_of(&src, "data");

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source_pipeline,
        "repack must reproduce the source's filter order and optional flags"
    );

    // The data still round-trips, through both readers.
    let f = File::open(&dst).unwrap();
    let ds = f.dataset("data").unwrap();
    let vals = ds.read::<i32>().unwrap();
    assert_eq!(&vals[..written], head.as_slice());
    assert!(vals[written..].iter().all(|&v| v == 0));

    let c = libhdf5::File::open(&dst).unwrap();
    let c_vals = c.dataset("data").unwrap().read_raw::<i32>().unwrap();
    assert_eq!(&c_vals[..written], head.as_slice());
}

#[test]
fn a_never_written_dataset_keeps_its_pipeline_order_and_optional_flags() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_unwritten.h5");
    let dst = dir.path().join("c_unwritten_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<i32>()
            .shape([2000])
            .chunk([512])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap();
        file.close().unwrap();
    }

    let source = pipeline_of(&src, "data");
    assert_eq!(
        source,
        [
            (FilterId::Shuffle, true),
            (FilterId::Fletcher32, false),
            (FilterId::Deflate, true)
        ],
        "the C library did not write the pipeline this test is about"
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source,
        "repack must reproduce the source's filter order and optional flags"
    );
}

/// And through `emit_vlen_string_dataset`, the third kind of re-encoding path.
///
/// A variable-length string dataset is never chunk-copied verbatim — its
/// elements are heap references that go stale on rewrite, so every one is
/// re-staged and re-encoded, whatever its layout. That routes it through the
/// same `check_pipeline` + `carry_shape_and_pipeline` pair, so it lost its
/// source's filter order and optional flags exactly as the fixed-size paths did
/// (issue #333). The existing variable-length repack tests could not see it:
/// they build their sources through this crate's own writer, which emits one
/// canonically ordered, all-mandatory pipeline.
// Before 2.0 the C library refuses a mandatory filter, fletcher32 here, on a
// variable-length dataset.
#[cfg(feature = "__libhdf5-2")]
#[test]
fn a_vlen_string_dataset_keeps_its_pipeline_order_and_optional_flags() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_vlen_order.h5");
    let dst = dir.path().join("c_vlen_order_repacked.h5");

    let words: Vec<libhdf5::types::VarLenUnicode> = (0..64)
        .map(|i| format!("value-{i}").parse().unwrap())
        .collect();
    {
        let file = libhdf5::File::create(&src).unwrap();
        file.new_dataset::<libhdf5::types::VarLenUnicode>()
            .shape([words.len()])
            .chunk([8])
            .shuffle()
            .fletcher32()
            .deflate(4)
            .create("data")
            .unwrap()
            .write(&words)
            .unwrap();
        file.close().unwrap();
    }

    let source = pipeline_of(&src, "data");
    assert_eq!(
        source,
        [
            (FilterId::Shuffle, true),
            (FilterId::Fletcher32, false),
            (FilterId::Deflate, true)
        ],
        "the C library did not write the pipeline this test is about"
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(
        pipeline_of(&dst, "data"),
        source,
        "repack must reproduce the source's filter order and optional flags"
    );

    // And the strings themselves survive the re-staging, through both readers.
    let f = File::open(&dst).unwrap();
    let read: Vec<String> = f
        .dataset("data")
        .unwrap()
        .read_vlen_strings(VlenStringReadOptions::default())
        .unwrap();
    let expected: Vec<String> = words.iter().map(ToString::to_string).collect();
    assert_eq!(read, expected);

    let c = libhdf5::File::open(&dst).unwrap();
    let c_read = c
        .dataset("data")
        .unwrap()
        .read_raw::<libhdf5::types::VarLenUnicode>()
        .unwrap();
    assert_eq!(
        c_read.iter().map(ToString::to_string).collect::<Vec<_>>(),
        expected
    );
}

/// A drop path reads the way the C library reads a path it is handed: `H5G__component` walks
/// past the separators between two names, so a repeated or a trailing one separates nothing, and
/// `H5G__traverse_real` resolves a `.` component to the group it is already in (`H5Gname.c` and
/// `H5Gtraverse.c`, HDF5 1.14.6). Every spelling below drops the one dataset the C library wrote
/// at `grp/doomed`, and both readers agree on what the output holds.
#[rstest]
#[case::relative("grp/doomed")]
#[case::absolute("/grp/doomed")]
#[case::repeated_separator("grp//doomed")]
#[case::leading_dot("./grp/doomed")]
#[case::interior_dot_and_trailing_separator("grp/./doomed/")]
fn every_spelling_of_a_drop_path_drops_one_object_the_c_library_wrote(#[case] spelling: &str) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_drop_spelling.h5");
    let dst = dir.path().join("drop_spelling_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        let grp = file.create_group("grp").unwrap();
        grp.new_dataset::<i32>()
            .shape((2,))
            .create("doomed")
            .unwrap()
            .write(&[7i32, 8])
            .unwrap();
        grp.new_dataset::<i32>()
            .shape((2,))
            .create("kept")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(spelling)).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("grp/kept").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    let err = f.dataset("grp/doomed").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "grp/doomed");

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("grp/kept").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2]
    );
    absence::assert_libhdf5_absent(&c.dataset("grp/doomed").unwrap_err(), "doomed");
}

#[rstest]
fn a_repack_rejects_a_surviving_alias_or_cycle_before_it_writes(
    #[values(
        RepeatedObjectGraph::AncestorCycle,
        RepeatedObjectGraph::SelfLinked,
        RepeatedObjectGraph::SharedDataset,
        RepeatedObjectGraph::SharedSubgroup
    )]
    graph: RepeatedObjectGraph,
    #[values(RepackCall::Repack, RepackCall::RepackInto, RepackCall::RepackToPath)]
    call: RepackCall,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("graph.h5");
    graph.write(&src);

    let err = call.rejected(&src, &dir.path().join("repacked.h5"), &RepackOptions::new());

    let Error::RepackUnsupported(reason) = err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(reason, REPEATED_OBJECT);
}

#[rstest]
#[case::closing_link_of_a_self_link(
    RepeatedObjectGraph::SelfLinked,
    "g/self",
    vec![("/", vec!["g"]), ("g", vec![])],
    None
)]
#[case::self_link_spelled_through_the_cycle(
    RepeatedObjectGraph::SelfLinked,
    "g/self/self",
    vec![("/", vec!["g"]), ("g", vec![])],
    None
)]
#[case::closing_link_of_an_ancestor_cycle(
    RepeatedObjectGraph::AncestorCycle,
    "g/child/back",
    vec![("/", vec!["g"]), ("g", vec!["child"]), ("g/child", vec![])],
    None
)]
#[case::first_link_to_a_shared_dataset(
    RepeatedObjectGraph::SharedDataset,
    "g/d1",
    vec![("/", vec!["g"]), ("g", vec!["d2"])],
    Some(("g/d2", vec![1, 2, 3]))
)]
#[case::second_link_to_a_shared_dataset(
    RepeatedObjectGraph::SharedDataset,
    "g/d2",
    vec![("/", vec!["g"]), ("g", vec!["d1"])],
    Some(("g/d1", vec![1, 2, 3]))
)]
#[case::first_link_to_a_shared_subgroup(
    RepeatedObjectGraph::SharedSubgroup,
    "g/a/sub",
    vec![("/", vec!["g"]), ("g", vec!["a", "b"]), ("g/a", vec![]), ("g/b", vec!["sub"]), ("g/b/sub", vec!["d"])],
    Some(("g/b/sub/d", vec![4]))
)]
#[case::second_link_to_a_shared_subgroup(
    RepeatedObjectGraph::SharedSubgroup,
    "g/b/sub",
    vec![("/", vec!["g"]), ("g", vec!["a", "b"]), ("g/a", vec!["sub"]), ("g/b", vec![]), ("g/a/sub", vec!["d"])],
    Some(("g/a/sub/d", vec![4]))
)]
fn a_repack_that_drops_the_repeated_link_writes_a_tree_the_c_library_reads(
    #[case] graph: RepeatedObjectGraph,
    #[case] dropped: &str,
    #[case] members: Vec<(&str, Vec<&str>)>,
    #[case] dataset: Option<(&str, Vec<i32>)>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("graph.h5");
    let dst = dir.path().join("repacked.h5");
    graph.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(dropped)).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    for (group, expected) in members {
        assert_eq!(
            c.group(group).unwrap().member_names().unwrap(),
            expected,
            "{group}"
        );
    }
    if let Some((path, values)) = dataset {
        assert_eq!(c.dataset(path).unwrap().read_raw::<i32>().unwrap(), values);
    }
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

#[rstest]
#[case::root("/", Some("g"))]
#[case::group("g", Some("h"))]
#[case::nested_group("g/h", None)]
fn the_c_library_reads_the_dense_groups_of_a_repack(
    #[case] group_path: &str,
    #[case] subgroup: Option<&str>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("dense.h5");
    let dst = dir.path().join("repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        let g = file.create_group("g").unwrap();
        let h = g.create_group("h").unwrap();
        for group in [file.as_group().unwrap(), g, h] {
            for value in 0..DENSE_LINKS {
                group
                    .new_dataset::<i32>()
                    .shape((1,))
                    .create(format!("d{value:02}").as_str())
                    .unwrap()
                    .write(&[value])
                    .unwrap();
            }
        }
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let group = c.group(group_path).unwrap();
    assert_eq!(group.info().unwrap().storage_type, GroupStorageType::Dense);
    let mut names = group.member_names().unwrap();
    names.sort();
    assert_eq!(
        names,
        (0..DENSE_LINKS)
            .map(|value| format!("d{value:02}"))
            .chain(subgroup.map(String::from))
            .collect::<Vec<_>>()
    );
    for value in 0..DENSE_LINKS {
        assert_eq!(
            group
                .dataset(&format!("d{value:02}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![value]
        );
    }
}

#[test]
fn the_c_library_reads_every_dataset_of_a_repacked_wide_tree() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("wide.h5");
    let dst = dir.path().join("repacked.h5");
    TreeGraph::Wide.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    TreeGraph::Wide.assert_read_by_c_library(&c.group("g").unwrap());
}

#[rstest]
fn a_repack_of_a_chain_past_the_depth_bound_reports_the_limit_before_it_writes(
    #[values(RepackCall::Repack, RepackCall::RepackInto, RepackCall::RepackToPath)]
    call: RepackCall,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("deep.h5");
    TreeGraph::DeepChain.write(&src);

    let err = call.rejected(&src, &dir.path().join("repacked.h5"), &RepackOptions::new());

    let Error::TraversalLimitExceeded { limit, maximum } = err else {
        panic!("expected TraversalLimitExceeded, got {err:?}");
    };
    assert_eq!((limit, maximum), (TraversalLimit::Depth, MAX_REPACK_DEPTH));
}

#[test]
fn a_repack_that_drops_a_deep_chain_writes_the_rest_for_the_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("deep.h5");
    let dst = dir.path().join("repacked.h5");
    TreeGraph::DeepChain.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("g/g")).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.member_names().unwrap(), vec!["g"]);
    assert_eq!(
        c.group("g").unwrap().member_names().unwrap(),
        Vec::<String>::new()
    );
}

#[test]
fn the_c_library_reads_a_repacked_chain_at_the_depth_bound() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("chain.h5");
    let dst = dir.path().join("repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        (0..MAX_REPACK_DEPTH).fold(file.as_group().unwrap(), |group, _| {
            group.create_group("g").unwrap()
        });
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let deepest = (0..MAX_REPACK_DEPTH).fold(c.as_group().unwrap(), |group, _| {
        assert_eq!(group.member_names().unwrap(), vec!["g"]);
        group.group("g").unwrap()
    });
    assert_eq!(deepest.member_names().unwrap(), Vec::<String>::new());
}

#[rstest]
#[case::classic(None)]
#[case::persistent(Some(FileSpaceStrategy::FsmAggr))]
#[case::page(Some(FileSpaceStrategy::Page))]
fn repack_preserves_native_metadata_trees_with_empty_and_populated_datasets(
    #[case] strategy: Option<FileSpaceStrategy>,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("native.h5");
    let output_path = directory.path().join("repacked.h5");
    let settings = strategy.map(|strategy| {
        file_space::build_settings(strategy, |managed| managed.with_persistence(true))
    });
    let values: Vec<i32> = (0..8).collect();
    write_native_metadata_tree(&source_path, strategy, &values);
    hdf5_pure::repack(
        &source_path,
        &output_path,
        &RepackOptions::new().drop_path("padding"),
    )
    .unwrap();
    assert_native_metadata_tree(&source_path, &output_path, settings, &values);
}

/// Writes dense groups, filtered resizable datasets, and object references through libhdf5.
fn write_native_metadata_tree(path: &Path, strategy: Option<FileSpaceStrategy>, values: &[i32]) {
    let mut builder = libhdf5::FileBuilder::new();
    builder.with_fapl(|properties| properties.libver_v110());
    if let Some(strategy) = strategy {
        builder.with_fcpl(|properties| {
            properties.file_space_strategy(CStrategy::FreeSpaceManager {
                paged: strategy == FileSpaceStrategy::Page,
                persist: true,
                threshold: 1,
            })
        });
    }
    let native = builder.create(path).unwrap();
    native
        .new_dataset_builder()
        .with_data(&vec![99_i32; 4_096])
        .create("padding")
        .unwrap();
    for group in 0..12 {
        let parent = native.create_group(&format!("group{group:02}")).unwrap();
        for attribute in 0..12 {
            parent
                .new_attr::<i32>()
                .shape(())
                .create(format!("attribute{attribute:02}").as_str())
                .unwrap()
                .write_scalar(&attribute)
                .unwrap();
        }
        for index in 0..12 {
            let count = if index == 0 { values.len() } else { 0 };
            let dataset = parent
                .new_dataset::<i32>()
                .shape([libhdf5::Extent::resizable(count)])
                .chunk([4])
                .shuffle()
                .deflate(6)
                .fill_value(7)
                .create(format!("data{index:02}").as_str())
                .unwrap();
            if count > 0 {
                dataset.write_raw(values).unwrap();
            }
            dataset
                .new_attr::<i32>()
                .shape(())
                .create("index")
                .unwrap()
                .write_scalar(&index)
                .unwrap();
            assert_eq!(dataset.num_chunks(), Some(if count > 0 { 2 } else { 0 }));
            assert_eq!(
                dataset.read_raw::<i32>().unwrap(),
                if count > 0 {
                    values.to_vec()
                } else {
                    Vec::new()
                }
            );
            if count == 0 {
                assert_eq!(dataset.storage_size(), 0);
            }
        }
        assert_eq!(parent.info().unwrap().storage_type, GroupStorageType::Dense);
    }
    let references: Vec<_> = ["group11/data00", "group11/data11", "/"]
        .into_iter()
        .map(|path| ObjectReference1::create(&native, path).unwrap())
        .collect();
    native
        .new_dataset_builder()
        .with_data(&references)
        .create("references")
        .unwrap();
    assert_eq!(native.info().unwrap().storage_type, GroupStorageType::Dense);
    native.close().unwrap();
}

/// Checks both readers' values and metadata, encoded chunks, and native reference targets.
fn assert_native_metadata_tree(
    source_path: &Path,
    output_path: &Path,
    settings: Option<FileSpaceSettings>,
    values: &[i32],
) {
    let source = File::open(source_path).unwrap();
    let output = File::open(output_path).unwrap();
    let native = libhdf5::File::open(output_path).unwrap();
    let native_source = libhdf5::File::open(source_path).unwrap();
    assert_eq!(source.file_space_settings().unwrap(), settings);
    assert_eq!(output.file_space_settings().unwrap(), settings);
    let creation = native.create_plist().unwrap();
    assert_eq!(
        creation.get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: settings.is_some_and(|settings| settings.strategy() == FileSpaceStrategy::Page),
            persist: settings.is_some(),
            threshold: 1,
        }
    );
    absence::assert_libhdf5_absent(&native.dataset("padding").unwrap_err(), "padding");
    assert_eq!(native.info().unwrap().storage_type, GroupStorageType::Dense);
    assert_ne!(
        output.dataset("references").unwrap().read_raw().unwrap(),
        source.dataset("references").unwrap().read_raw().unwrap()
    );
    for group in 0..12 {
        let group_path = format!("group{group:02}");
        let pure_group = output.group(&group_path).unwrap();
        assert_eq!(
            pure_group.attrs().unwrap(),
            source.group(&group_path).unwrap().attrs().unwrap()
        );
        let native_group = native.group(&group_path).unwrap();
        assert_eq!(
            native_group.info().unwrap().storage_type,
            GroupStorageType::Dense
        );
        assert_eq!(native_group.attr_names().unwrap().len(), 12);
        for attribute in 0..12 {
            assert_eq!(
                native_group
                    .attr(&format!("attribute{attribute:02}"))
                    .unwrap()
                    .read_scalar::<i32>()
                    .unwrap(),
                attribute
            );
        }
        for index in 0..12 {
            let path = format!("{group_path}/data{index:02}");
            let dataset = output.dataset(&path).unwrap();
            let expected = if index == 0 {
                values.to_vec()
            } else {
                Vec::new()
            };
            assert_eq!(dataset.read::<i32>().unwrap(), expected);
            assert_eq!(
                dataset.shape().unwrap(),
                [u64::try_from(expected.len()).unwrap()]
            );
            assert_eq!(
                dataset.maxshape().unwrap(),
                Some(vec![MaxExtent::unlimited()])
            );
            assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![4]));
            assert_eq!(
                dataset.filter_pipeline().unwrap(),
                source.dataset(&path).unwrap().filter_pipeline().unwrap()
            );
            assert_eq!(dataset.fill_value::<i32>().unwrap(), Some(7));
            assert_eq!(dataset.attrs().unwrap()["index"], AttrValue::I32(index));
            assert_eq!(dataset.chunks().unwrap().len(), expected.len() / 4);
            let native_dataset = native.dataset(&path).unwrap();
            assert_eq!(native_dataset.read_raw::<i32>().unwrap(), expected);
            assert_eq!(native_dataset.shape(), [expected.len()]);
            assert_eq!(native_dataset.space().unwrap().maxdims(), [None]);
            assert_eq!(native_dataset.chunk(), Some(vec![4]));
            let original = native_source.dataset(&path).unwrap();
            assert_eq!(native_dataset.filters(), original.filters());
            assert_eq!(
                native_dataset.fill_value().unwrap(),
                original.fill_value().unwrap()
            );
            assert_eq!(native_dataset.num_chunks(), Some(expected.len() / 4));
            assert_eq!(
                native_dataset
                    .attr("index")
                    .unwrap()
                    .read_scalar::<i32>()
                    .unwrap(),
                index
            );
            assert_eq!(
                encoded_chunks(output_path, &path),
                encoded_chunks(source_path, &path)
            );
        }
    }
    let references = native
        .dataset("references")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    assert_eq!(references.len(), 3);
    for (reference, expected_path) in references
        .iter()
        .zip(["/group11/data00", "/group11/data11"])
    {
        let ReferencedObject::Dataset(dataset) = reference.dereference(&native).unwrap() else {
            panic!("expected reference to dataset {expected_path:?}");
        };
        assert_eq!(dataset.name(), expected_path);
        assert_eq!(
            dataset.read_raw::<i32>().unwrap(),
            if expected_path.ends_with("00") {
                values.to_vec()
            } else {
                Vec::new()
            }
        );
    }
    let ReferencedObject::Group(root) = references[2].dereference(&native).unwrap() else {
        panic!("expected reference to root group");
    };
    assert_eq!(root.name(), "/");
    drop(root);
    drop(native);
    drop(output);
    drop(source);
}

#[rstest]
#[case::version_1_btree(ChunkIndex::BTreeV1, false)]
#[case::filtered_version_1_btree(ChunkIndex::BTreeV1, true)]
#[case::single_chunk(ChunkIndex::SingleChunk, false)]
#[case::filtered_single_chunk(ChunkIndex::SingleChunk, true)]
#[case::implicit(ChunkIndex::Implicit, false)]
#[case::fixed_array(ChunkIndex::FixedArray, false)]
#[case::filtered_fixed_array(ChunkIndex::FixedArray, true)]
#[case::extensible_array(ChunkIndex::ExtensibleArray, false)]
#[case::filtered_extensible_array(ChunkIndex::ExtensibleArray, true)]
fn repacks_of_native_chunks_write_the_same_bytes_from_an_editing_session(
    #[case] index: ChunkIndex,
    #[case] filtered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let expected_path = directory.path().join("expected.h5");
    let output_path = directory.path().join("output.h5");
    let values: Vec<i32> = (0..24).collect();
    chunk_index::write_indexed_chunks(&source_path, index, [4, 6], [2, 2], filtered, &values);
    let options = RepackOptions::new();
    let source = File::open(&source_path).unwrap();
    let written_index = source.dataset("d").unwrap().chunk_index().unwrap();
    assert_eq!(written_index, Some(index));
    hdf5_pure::repack_to_path(&source, &expected_path, &options).unwrap();
    source.close().unwrap();

    let source = session::open_rw(&source_path).unwrap();
    let mut bytes = Vec::new();
    hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap();
    hdf5_pure::repack_to_path(&source, &output_path, &options).unwrap();
    source.close().unwrap();

    let expected = std::fs::read(&expected_path).unwrap();
    assert_eq!(bytes, expected);
    assert_eq!(std::fs::read(&output_path).unwrap(), expected);
    let native = libhdf5::File::open(&output_path).unwrap();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        values
    );
}

#[rstest]
#[case::read_only(|path: &Path| File::open(path))]
#[case::editing_session(session::open_rw)]
fn a_repack_rejects_a_native_version_2_btree_before_it_writes(
    #[case] open: fn(&Path) -> Result<File, Error>,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    chunk_index::write_indexed_chunks(
        &source_path,
        ChunkIndex::BTreeV2,
        [4, 6],
        [2, 2],
        false,
        &[0i32; 24],
    );
    let source = open(&source_path).unwrap();
    let written_index = source.dataset("d").unwrap().chunk_index().unwrap();
    assert_eq!(written_index, Some(ChunkIndex::BTreeV2));

    let mut bytes = WRITER_CONTENT.to_vec();
    let err = hdf5_pure::repack_into(&source, &mut bytes, &RepackOptions::new()).unwrap_err();

    let Error::Format(FormatError::InvalidChunkGeometry(reason)) = &err else {
        panic!("expected InvalidChunkGeometry, got {err:?}");
    };
    assert_eq!(
        *reason,
        "at most one dimension of a maxshape may be unlimited; the chunk index for more than one \
         is a version-2 B-tree, which this crate cannot write"
    );
    assert_eq!(bytes, WRITER_CONTENT);
}

#[derive(Clone, Copy, Debug)]
enum RepackCall {
    Repack,
    RepackInto,
    RepackToPath,
}

impl RepackCall {
    fn rejected(self, src: &Path, dst: &Path, options: &RepackOptions) -> Error {
        let err = match self {
            Self::Repack => hdf5_pure::repack(src, dst, options).unwrap_err(),
            Self::RepackInto => {
                let mut bytes = WRITER_CONTENT.to_vec();
                let err = hdf5_pure::repack_into(&File::open(src).unwrap(), &mut bytes, options)
                    .unwrap_err();
                assert_eq!(bytes, WRITER_CONTENT);
                err
            }
            Self::RepackToPath => {
                hdf5_pure::repack_to_path(&File::open(src).unwrap(), dst, options).unwrap_err()
            }
        };
        assert!(!dst.exists(), "a failed repack created {dst:?}");
        err
    }
}

const REPEATED_OBJECT: &str = "the repacked file would hold more than one hard link to one object \
     (an alias or a cycle), which a repack cannot reproduce yet";

// More than the 8 links a group holds in compact storage by default.
const DENSE_LINKS: i32 = 20;

const WRITER_CONTENT: &[u8] = b"held by the caller";

const MAX_REPACK_DEPTH: usize = 128;

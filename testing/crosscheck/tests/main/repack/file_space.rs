use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MaxExtent;
use hdf5_pure::PersistedFreeSpacePolicy;
use hdf5_pure::RepackOptions;
use libhdf5::GroupStorageType;
use libhdf5::ObjectReference as _;
use libhdf5::ObjectReference1;
use libhdf5::ReferencedObject;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use rstest::rstest;
use test_util_hdf5::file_space;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::chunk_filter;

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
            test_util_hdf5::attr::attrs_map(pure_group.attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(source.group(&group_path).unwrap().attrs().unwrap())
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
            assert_eq!(
                test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["index"],
                AttrValue::I32(index)
            );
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

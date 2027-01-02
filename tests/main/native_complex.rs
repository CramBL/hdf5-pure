use core::num::NonZeroU64;

use hdf5_pure::ContiguousStorage;
#[expect(
    deprecated,
    reason = "verifies deprecated DType classification of native complex datatypes"
)]
use hdf5_pure::DType;
use hdf5_pure::DatatypeMemberName;
use hdf5_pure::{
    ArrayType, AttrValue, ComplexType, CompoundTypeBuilder, Datatype, DatatypeByteOrder, Error,
    File, FileAccessProperties, FileBuilder, FloatingPointType, FormatError, Layout, LibVer,
    MaxExtent, MessageType, OffsetWidth, RepackOptions, VariableLengthType,
};
use hdf5_pure_format::__private::{AccessMode, AttributeContext, FormatWidths, read};
use rstest::rstest;
use test_util::native_complex::{Component, Container};
use test_util::temp;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;
use test_util_hdf5::storage;

#[rstest]
#[case::native(datatype(Component::F32Le, Container::Native))]
#[case::array(datatype(Component::F32Le, Container::Array))]
#[case::compound(datatype(Component::F32Le, Container::Compound))]
#[case::sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Native
))))]
#[case::nested_sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Array
))))]
fn native_complex_editing_applies_ceilings_to_new_datasets(
    #[case] datatype: Datatype,
    #[values(
        None,
        Some(LibVer::V18),
        Some(LibVer::V110),
        Some(LibVer::V112),
        Some(LibVer::V114)
    )]
    ceiling: Option<LibVer>,
    #[values(false, true)] nested: bool,
) {
    let path = temp::temp_path("native_complex_edit_ceiling.h5");
    FileBuilder::new().write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let properties = editing_properties(ceiling);
    let file = File::open_rw_with_options(&path, properties).unwrap();
    let group = if nested {
        file.root().create_group("group").unwrap()
    } else {
        file.root()
    };
    let dataset = group
        .create_dataset("value", |builder| {
            builder.with_unallocated_storage(datatype.clone(), &[1]);
        })
        .unwrap();
    if let Some(ceiling) = ceiling {
        assert_content_ceiling(file.commit().unwrap_err(), ceiling);
        let error = dataset.datatype().unwrap_err();
        let expected = if nested { "group/value" } else { "value" };
        test_util_hdf5::assertion::creation_discarded(error, expected);
        file.commit().unwrap();
    } else {
        file.commit().unwrap();
        assert_eq!(dataset.datatype().unwrap(), datatype);
        assert_eq!(dataset.shape().unwrap(), [1]);
        assert_eq!(
            dataset.layout().unwrap(),
            Layout::Contiguous {
                storage: ContiguousStorage::Unallocated,
                size: NonZeroU64::from(datatype.stored_size(OffsetWidth::Eight).unwrap()).get()
            }
        );
    }
    drop(dataset);
    drop(group);
    drop(file);
    if ceiling.is_some() {
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
}

#[rstest]
#[case::native(Container::Native)]
#[case::array(Container::Array)]
#[case::compound(Container::Compound)]
fn editing_ceilings_preserve_existing_native_complex_content(
    #[case] container: Container,
    #[values(LibVer::V18, LibVer::V110, LibVer::V112, LibVer::V114)] ceiling: LibVer,
) {
    let path = temp::temp_path("native_complex_existing_ceiling.h5");
    std::fs::write(&path, container.file(Component::F32Le)).unwrap();
    let file = File::open_rw_with_options(&path, editing_properties(Some(ceiling))).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    assert_eq!(
        dataset.datatype().unwrap(),
        datatype(Component::F32Le, container)
    );
    dataset.set_attr("label", AttrValue::I32(9)).unwrap();
    file.root().set_attr("label", AttrValue::I32(10)).unwrap();
    file.root()
        .create_dataset("plain", |builder| {
            builder.with_data::<i32>(&[11]);
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(dataset.read_raw().unwrap(), Component::F32Le.values());
    drop(dataset);
    file.close().unwrap();
    let image = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    assert_attribute_bytes(
        &file,
        &image,
        &datatype(Component::F32Le, container),
        &Component::F32Le.values(),
    );
    assert_eq!(file.dataset("plain").unwrap().read::<i32>().unwrap(), [11]);
    file.close().unwrap();
}

fn editing_properties(ceiling: Option<LibVer>) -> FileAccessProperties {
    ceiling.map_or_else(FileAccessProperties::new, |ceiling| {
        FileAccessProperties::new().with_libver_bounds(LibVer::Earliest, ceiling)
    })
}

#[rstest]
#[case::native(Container::Native)]
#[case::array(Container::Array)]
#[case::compound(Container::Compound)]
fn native_complex_editing_applies_ceilings_to_copies(
    #[case] container: Container,
    #[values(None, Some(LibVer::V18), Some(LibVer::V114))] ceiling: Option<LibVer>,
    #[values(false, true)] foreign: bool,
) {
    let path = temp::temp_path("native_complex_copy_ceiling.h5");
    let source = Container::file(container, Component::F32Le);
    std::fs::write(&path, &source).unwrap();
    let file = File::open_rw_with_options(&path, editing_properties(ceiling)).unwrap();
    if foreign {
        let source = File::from_bytes(source.clone()).unwrap();
        file.copy_from(&source, "values", "copied").unwrap();
        source.close().unwrap();
    } else {
        file.copy("values", "copied").unwrap();
    }
    if let Some(ceiling) = ceiling {
        assert_content_ceiling(file.commit().unwrap_err(), ceiling);
    } else {
        file.commit().unwrap();
        let copied = file.dataset("copied").unwrap();
        assert_eq!(
            copied.datatype().unwrap(),
            datatype(Component::F32Le, container)
        );
        assert_eq!(copied.read_raw().unwrap(), Component::F32Le.values());
        assert_eq!(
            test_util_hdf5::attr::attr_datatypes_map(copied.attrs().unwrap()),
            [("values".into(), datatype(Component::F32Le, container))].into()
        );
        drop(copied);
    }
    drop(file);
    if ceiling.is_some() {
        assert_eq!(std::fs::read(&path).unwrap(), source);
    }
}

fn assert_content_ceiling(error: Error, ceiling: LibVer) {
    let Error::Format(actual) = error else {
        panic!("expected format error, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content: "a native complex datatype",
            needs: "v2.0",
            writing: ceiling.name(),
        }
    );
}

#[rstest]
#[case::f32_le(Component::F32Le)]
#[case::f32_be(Component::F32Be)]
#[case::f64_le(Component::F64Le)]
#[case::f64_be(Component::F64Be)]
fn native_complex_public_inspection_preserves_type_and_extent(
    #[case] component: Component,
    #[values(
        Container::Native,
        Container::Array,
        Container::Compound,
        Container::MatlabCompound
    )]
    container: Container,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
) {
    let file = backend.open_image(container.file(component)).unwrap();
    let dataset = file.dataset("values").unwrap();
    let expected = datatype(component, container);
    assert_eq!(dataset.datatype().unwrap(), expected);
    #[expect(
        deprecated,
        reason = "verifies deprecated Dataset::dtype classification of native complex datatypes"
    )]
    {
        assert_eq!(dataset.dtype().unwrap(), dtype(component, container));
    }
    assert_eq!(dataset.shape().unwrap(), [container.count()]);
    assert_eq!(
        dataset.element_size().unwrap(),
        NonZeroU64::from(expected.fixed_size().unwrap()).get()
    );
    assert_eq!(dataset.read_raw().unwrap(), component.values());
    assert_eq!(
        dataset.read_raw_rows(0..1).unwrap(),
        component.values()[..usize::try_from(expected.fixed_size().unwrap().get()).unwrap()]
    );
    assert_eq!(
        dataset.read_raw_region((0..1,)).unwrap(),
        dataset.read_raw_rows(0..1).unwrap()
    );
    assert_eq!(
        test_util_hdf5::attr::attr_datatypes_map(dataset.attrs().unwrap()),
        [("values".into(), expected.clone())].into()
    );
    assert_eq!(
        test_util_hdf5::attr::attr_datatypes_map(file.root().attrs().unwrap()),
        [("values".into(), expected.clone())].into()
    );
    for attr in [
        dataset.attrs().unwrap().next().unwrap().unwrap(),
        file.root().attrs().unwrap().next().unwrap().unwrap(),
    ] {
        assert_eq!(attr.name(), "values");
        assert_eq!(attr.datatype(), &expected);
        assert_eq!(attr.raw_data(), component.values().as_slice());
        let err = attr.value().unwrap_err();
        let Error::AttributeDatatypeUnsupported { name, datatype } = &err else {
            panic!("expected AttributeDatatypeUnsupported, got {err:?}");
        };
        assert_eq!(name, "values");
        assert_eq!(datatype, &expected);
    }
    drop(dataset);
    file.close().unwrap();
}

#[rstest]
#[case::f32_le(Component::F32Le)]
#[case::f32_be(Component::F32Be)]
#[case::f64_le(Component::F64Le)]
#[case::f64_be(Component::F64Be)]
fn native_complex_numeric_readers_report_the_complex_class(#[case] component: Component) {
    let file = File::from_bytes(Container::Native.file(component)).unwrap();
    let dataset = file.dataset("values").unwrap();
    numeric_mismatch(&dataset.read::<f64>().unwrap_err());
    numeric_mismatch(&dataset.read::<f32>().unwrap_err());
    numeric_mismatch(&dataset.read::<i64>().unwrap_err());
    numeric_mismatch(&dataset.read::<i32>().unwrap_err());
    numeric_mismatch(&dataset.read::<i16>().unwrap_err());
    numeric_mismatch(&dataset.read::<i8>().unwrap_err());
    numeric_mismatch(&dataset.read::<u64>().unwrap_err());
    numeric_mismatch(&dataset.read::<u32>().unwrap_err());
    numeric_mismatch(&dataset.read::<u16>().unwrap_err());
    numeric_mismatch(&dataset.read::<u8>().unwrap_err());
    numeric_mismatch(&dataset.read::<f64>().unwrap_err());
    numeric_mismatch(&dataset.read_rows::<f64>(0..1).unwrap_err());
    numeric_mismatch(&dataset.read_region::<f64>((0..1,)).unwrap_err());
}

#[rstest]
#[case::f32_le(Component::F32Le)]
#[case::f32_be(Component::F32Be)]
#[case::f64_le(Component::F64Le)]
#[case::f64_be(Component::F64Be)]
fn native_complex_repack_preserves_metadata_and_element_bytes(
    #[case] component: Component,
    #[values(
        Container::Native,
        Container::Array,
        Container::Compound,
        Container::MatlabCompound
    )]
    container: Container,
) {
    let source = temp::temp_path("native_complex_source.h5");
    let destination = temp::temp_path("native_complex_destination.h5");
    std::fs::write(&source, container.file(component)).unwrap();
    hdf5_pure::repack(&source, &destination, &RepackOptions::new()).unwrap();
    let image = std::fs::read(&destination).unwrap();
    let file = File::open(&destination).unwrap();
    let expected = datatype(component, container);
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), expected);
    #[expect(
        deprecated,
        reason = "verifies deprecated Dataset::dtype classification of native complex datatypes"
    )]
    {
        assert_eq!(dataset.dtype().unwrap(), dtype(component, container));
    }
    assert_eq!(dataset.shape().unwrap(), [container.count()]);
    assert_eq!(dataset.read_raw().unwrap(), component.values());
    assert_attribute_bytes(&file, &image, &expected, &component.values());
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::f32_le(Component::F32Le)]
#[case::f32_be(Component::F32Be)]
#[case::f64_le(Component::F64Le)]
#[case::f64_be(Component::F64Be)]
fn native_complex_edits_preserve_datatypes_and_attributes(
    #[case] component: Component,
    #[values(
        Container::Native,
        Container::Array,
        Container::Compound,
        Container::MatlabCompound
    )]
    container: Container,
) {
    let path = temp::temp_path("native_complex_edit.h5");
    std::fs::write(&path, container.file(component)).unwrap();
    let expected = datatype(component, container);
    let replacement = vec![0; component.values().len()];
    {
        let file = session::open_rw(&path).unwrap();
        let mut dataset = file.dataset("values").unwrap();
        dataset
            .write_staged(|builder| {
                builder.with_raw_data(expected.clone(), replacement.clone(), container.count());
            })
            .unwrap();
        file.commit().unwrap();
        dataset.set_attr("label", AttrValue::I32(7)).unwrap();
        file.root().set_attr("label", AttrValue::I32(8)).unwrap();
        file.commit().unwrap();
    }
    let image = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), replacement);
    assert_eq!(
        test_util_hdf5::attr::supported_attrs_map(dataset.attrs().unwrap()),
        [("label".into(), AttrValue::I32(7))].into()
    );
    assert_eq!(
        test_util_hdf5::attr::supported_attrs_map(file.root().attrs().unwrap()),
        [("label".into(), AttrValue::I32(8))].into()
    );
    assert_attribute_bytes(&file, &image, &expected, &component.values());
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::f32_le(Component::F32Le)]
#[case::f32_be(Component::F32Be)]
#[case::f64_le(Component::F64Le)]
#[case::f64_be(Component::F64Be)]
fn native_complex_raw_append_preserves_element_width_and_order(
    #[case] component: Component,
    #[values(
        Container::Native,
        Container::Array,
        Container::Compound,
        Container::MatlabCompound
    )]
    container: Container,
) {
    let path = temp::temp_path("native_complex_append.h5");
    let expected = datatype(component, container);
    let raw = component.values();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_raw_data(expected.clone(), raw.clone(), container.count())
        .with_chunks(&[1])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    if component.big_endian() {
        let err = dataset.append_raw(&raw).unwrap_err();
        test_util_hdf5::assertion::append_in_place_unsupported(
            &err,
            "a raw append to this dataset's datatype (non-little-endian, variable-length, or reference) could misencode the bytes\nHINT: use a typed append",
        );
        assert_eq!(dataset.shape().unwrap(), [container.count()]);
        assert_eq!(dataset.read_raw().unwrap(), raw);
    } else {
        dataset.append_raw(&raw).unwrap();
        assert_eq!(dataset.shape().unwrap(), [container.count() * 2]);
        assert_eq!(dataset.read_raw().unwrap(), raw.repeat(2));
    }
    assert_eq!(dataset.datatype().unwrap(), expected);
    let err = dataset.append(&[1.0f32; 8]).unwrap_err();
    test_util_hdf5::assertion::append_in_place_unsupported(
        &err,
        "append datatype does not match the on-disk dataset (wrong element type or byte order)",
    );
    drop(dataset);
    drop(file);
}

#[test]
fn native_complex_overwrite_rejects_a_compound_substitution() {
    let path = temp::temp_path("native_complex_retype.h5");
    let original = Container::Native.file(Component::F32Le);
    std::fs::write(&path, &original).unwrap();
    {
        let file = session::open_rw(&path).unwrap();
        file.dataset("values")
            .unwrap()
            .write_staged(|builder| {
                builder.with_complex32_data(&[(0.0, 0.0), (0.0, 0.0)]);
            })
            .unwrap();
        let err = file.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "dataset overwrite datatype does not match the on-disk dataset (overwrite, not retype)",
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[rstest]
#[case::native(datatype(Component::F32Le, Container::Native))]
#[case::array(datatype(Component::F32Le, Container::Array))]
#[case::compound(datatype(Component::F32Le, Container::Compound))]
#[case::sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Native
))))]
#[case::nested_sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Array
))))]
fn native_complex_creation_honors_explicit_content_ceilings(
    #[case] datatype: Datatype,
    #[values(
        None,
        Some(LibVer::V18),
        Some(LibVer::V110),
        Some(LibVer::V112),
        Some(LibVer::V114)
    )]
    ceiling: Option<LibVer>,
    #[values(
        CreationTarget::Dataset,
        CreationTarget::GroupDataset,
        CreationTarget::Committed,
        CreationTarget::GroupCommitted
    )]
    target: CreationTarget,
) {
    let mut builder = FileBuilder::new();
    if let Some(ceiling) = ceiling {
        builder.with_libver_bounds(LibVer::Earliest, ceiling);
    }
    let path = match target {
        CreationTarget::Dataset => {
            builder
                .create_dataset("value")
                .with_unallocated_storage(datatype.clone(), &[1]);
            "value"
        }
        CreationTarget::GroupDataset => {
            let group = builder.create_group("group");
            group
                .create_dataset("value")
                .with_unallocated_storage(datatype.clone(), &[1]);
            "group/value"
        }
        CreationTarget::Committed => {
            builder.commit_datatype("value", datatype.clone());
            "value"
        }
        CreationTarget::GroupCommitted => {
            let group = builder.create_group("group");
            group.commit_datatype("value", datatype.clone());
            "group/value"
        }
    };
    if let Some(ceiling) = ceiling {
        let error = builder.finish().unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected format error, got {error:?}");
        };
        assert_eq!(
            actual,
            FormatError::LibverTooOldForContent {
                content: "a native complex datatype",
                needs: "v2.0",
                writing: ceiling.name(),
            }
        );
        assert_eq!(
            actual.to_string(),
            format!(
                "a native complex datatype requires the v2.0 format, but the requested \
                 library-version bounds allow at most {}",
                ceiling.name(),
            ),
        );
    } else {
        let file = File::from_bytes(builder.finish().unwrap()).unwrap();
        assert_eq!(file.libver_bound(), LibVer::WRITER_DEFAULT);
        match target {
            CreationTarget::Dataset | CreationTarget::GroupDataset => {
                let dataset = file.dataset(path).unwrap();
                assert_eq!(dataset.datatype().unwrap(), datatype);
                assert_eq!(dataset.shape().unwrap(), [1]);
                assert_eq!(
                    dataset.layout().unwrap(),
                    Layout::Contiguous {
                        storage: ContiguousStorage::Unallocated,
                        size: NonZeroU64::from(datatype.stored_size(OffsetWidth::Eight).unwrap())
                            .get(),
                    },
                );
            }
            CreationTarget::Committed | CreationTarget::GroupCommitted => {
                assert_eq!(file.root().named_datatype(path).unwrap(), datatype);
            }
        }
    }
}

#[rstest]
#[case::native(datatype(Component::F32Le, Container::Native))]
#[case::array(datatype(Component::F32Le, Container::Array))]
#[case::compound(datatype(Component::F32Le, Container::Compound))]
#[case::sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Native
))))]
#[case::nested_sequence(Datatype::VariableLength(VariableLengthType::sequence(datatype(
    Component::F32Le,
    Container::Array
))))]
fn native_complex_repack_honors_explicit_content_ceilings(
    #[case] datatype: Datatype,
    #[values(
        None,
        Some(LibVer::V18),
        Some(LibVer::V110),
        Some(LibVer::V112),
        Some(LibVer::V114)
    )]
    ceiling: Option<LibVer>,
    #[values(
        CreationTarget::Dataset,
        CreationTarget::GroupDataset,
        CreationTarget::Committed,
        CreationTarget::GroupCommitted
    )]
    target: CreationTarget,
) {
    let mut builder = FileBuilder::new();
    let path = match target {
        CreationTarget::Dataset => {
            builder
                .create_dataset("value")
                .with_unallocated_storage(datatype.clone(), &[1]);
            "value"
        }
        CreationTarget::GroupDataset => {
            let group = builder.create_group("group");
            group
                .create_dataset("value")
                .with_unallocated_storage(datatype.clone(), &[1]);
            "group/value"
        }
        CreationTarget::Committed => {
            builder.commit_datatype("value", datatype.clone());
            "value"
        }
        CreationTarget::GroupCommitted => {
            let group = builder.create_group("group");
            group.commit_datatype("value", datatype.clone());
            "group/value"
        }
    };
    let source = File::from_bytes(builder.finish().unwrap()).unwrap();
    let options = ceiling.map_or_else(RepackOptions::new, |ceiling| {
        RepackOptions::new().with_libver_bounds(LibVer::Earliest, ceiling)
    });
    let mut bytes = b"previous bytes".to_vec();
    let destination = temp::temp_path("native_complex_ceiling.h5");
    if let Some(ceiling) = ceiling {
        let error = hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected format error, got {error:?}");
        };
        assert_eq!(
            actual,
            FormatError::LibverTooOldForContent {
                content: "a native complex datatype",
                needs: "v2.0",
                writing: ceiling.name(),
            }
        );
        assert_eq!(bytes, b"previous bytes");
        let error = hdf5_pure::repack_to_path(&source, &destination, &options).unwrap_err();
        let Error::Format(path_error) = error else {
            panic!("expected format error, got {error:?}");
        };
        assert_eq!(path_error, actual);
        assert!(!destination.exists());
    } else {
        bytes.clear();
        hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap();
        let output = File::from_bytes(bytes).unwrap();
        match target {
            CreationTarget::Dataset | CreationTarget::GroupDataset => {
                let dataset = output.dataset(path).unwrap();
                assert_eq!(dataset.datatype().unwrap(), datatype);
                assert_eq!(dataset.shape().unwrap(), [1]);
                assert_eq!(
                    dataset.layout().unwrap(),
                    Layout::Contiguous {
                        storage: ContiguousStorage::Unallocated,
                        size: NonZeroU64::from(datatype.stored_size(OffsetWidth::Eight).unwrap())
                            .get(),
                    }
                );
            }
            CreationTarget::Committed | CreationTarget::GroupCommitted => {
                assert_eq!(output.root().named_datatype(path).unwrap(), datatype);
            }
        }
    }
}

#[rstest]
fn native_complex_creation_accepts_an_upper_bound_of_v200(
    #[values(LibVer::Earliest, LibVer::V18, LibVer::V110, LibVer::V200)] low: LibVer,
) {
    let datatype = datatype(Component::F32Le, Container::Native);
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(low, LibVer::V200);
    builder
        .create_dataset("value")
        .with_unallocated_storage(datatype.clone(), &[1]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.dataset("value").unwrap().datatype().unwrap(), datatype);
}

#[test]
fn native_complex_editing_accepts_an_upper_bound_of_v200() {
    let path = temp::temp_path("native_complex_edit_v200.h5");
    std::fs::write(&path, Container::Native.file(Component::F32Le)).unwrap();
    let datatype = datatype(Component::F32Le, Container::Native);
    let file = File::open_rw_with_options(&path, editing_properties(Some(LibVer::V200))).unwrap();
    file.copy("values", "copied").unwrap();
    file.root()
        .create_dataset("added", |builder| {
            builder.with_unallocated_storage(datatype.clone(), &[1]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    let copied = file.dataset("copied").unwrap();
    assert_eq!(copied.datatype().unwrap(), datatype);
    assert_eq!(copied.read_raw().unwrap(), Component::F32Le.values());
    assert_eq!(file.dataset("added").unwrap().datatype().unwrap(), datatype);
}

#[test]
fn native_complex_repack_accepts_an_upper_bound_of_v200() {
    let source = File::from_bytes(Container::Native.file(Component::F32Le)).unwrap();
    let mut bytes = Vec::new();
    hdf5_pure::repack_into(
        &source,
        &mut bytes,
        &RepackOptions::new().with_libver_bounds(LibVer::Earliest, LibVer::V200),
    )
    .unwrap();
    let output = File::from_bytes(bytes).unwrap();
    let values = output.dataset("values").unwrap();
    assert_eq!(
        values.datatype().unwrap(),
        datatype(Component::F32Le, Container::Native)
    );
    assert_eq!(values.read_raw().unwrap(), Component::F32Le.values());
}

#[derive(Clone, Copy)]
enum CreationTarget {
    Committed,
    Dataset,
    GroupCommitted,
    GroupDataset,
}

fn datatype(component: Component, container: Container) -> Datatype {
    let order = if component.big_endian() {
        DatatypeByteOrder::BigEndian
    } else {
        DatatypeByteOrder::LittleEndian
    };
    let component = if component.size() == 4 {
        FloatingPointType::ieee754_binary32(order)
    } else {
        FloatingPointType::ieee754_binary64(order)
    };
    let native = Datatype::Complex(ComplexType::new(component).unwrap());
    match container {
        Container::Native => native,
        Container::Array => Datatype::Array(ArrayType::new(native, vec![2]).unwrap()),
        Container::Compound => CompoundTypeBuilder::with_size(native.fixed_size().unwrap())
            .field("value", 0, native)
            .build()
            .unwrap()
            .into(),
        Container::MatlabCompound => CompoundTypeBuilder::with_size(
            core::num::NonZeroU32::new(component.size().get() * 2).unwrap(),
        )
        .field("real", 0, component)
        .field("imag", NonZeroU64::from(component.size()).get(), component)
        .build()
        .unwrap()
        .into(),
    }
}

#[expect(
    deprecated,
    reason = "constructs expected deprecated DType values for native complex compatibility checks"
)]
fn dtype(component: Component, container: Container) -> DType {
    let native = DType::Other(Box::new(datatype(component, Container::Native)));
    match container {
        Container::Native => native,
        Container::Array => DType::Array(Box::new(native), vec![2]),
        Container::Compound => DType::Compound(vec![(DatatypeMemberName::from(c"value"), native)]),
        Container::MatlabCompound => {
            let scalar = if component.size() == 4 {
                DType::F32
            } else {
                DType::F64
            };
            DType::Compound(vec![
                (DatatypeMemberName::from(c"real"), scalar.clone()),
                (DatatypeMemberName::from(c"imag"), scalar),
            ])
        }
    }
}

fn numeric_mismatch(err: &Error) {
    let Error::Format(FormatError::TypeMismatch { expected, actual }) = &err else {
        panic!("{err:?}");
    };
    assert_eq!(*expected, "numeric");
    assert_eq!(*actual, "complex");
}

fn assert_attribute_bytes(file: &File, image: &[u8], expected: &Datatype, raw: &[u8]) {
    let superblock = file.superblock();
    for address in [
        file.resolve_address(superblock.root_group_address())
            .unwrap(),
        storage::root_object_address(file, image, "values"),
    ] {
        let header = hdf5_pure_metadata::__private::object_header::parse(
            image,
            AccessMode::ReadOnly,
            usize::try_from(address.get()).unwrap(),
            FormatWidths {
                offsets: superblock.offset_size(),
                lengths: superblock.length_size(),
            },
        )
        .unwrap();
        let attributes: Vec<_> = header
            .message_bodies()
            .filter(|(record, _)| record.msg_type == MessageType::ATTRIBUTE)
            .map(|(_, body)| {
                body.decode::<read::Attribute>(AttributeContext::without_resolver(FormatWidths {
                    offsets: superblock.offset_size(),
                    lengths: superblock.length_size(),
                }))
                .unwrap()
                .into_value()
                .into_message()
            })
            .filter(|attribute| attribute.name == "values")
            .collect();
        assert_eq!(attributes.len(), 1);
        assert_eq!(&attributes[0].datatype, expected);
        assert_eq!(attributes[0].raw_data, raw);
    }
}

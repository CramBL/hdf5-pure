use std::path::Path;

use ::test_util;
use hdf5_pure_core::Datatype;
use rstest::rstest;
use test_util::object_header;
use test_util::temp;

use super::super::*;
use super::shared_fill_value;
use crate::FileBuilder;
use crate::reader::session_observer;

#[test]
fn a_link_phase_change_query_returns_the_policy_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            for (name, policy) in [
                ("group", LinkPhaseChange::default()),
                (
                    "replacement",
                    LinkPhaseChange::builder()
                        .max_compact::<12>()
                        .min_dense::<8>()
                        .build(),
                ),
            ] {
                builder
                    .create_group_with(name, |group| {
                        group.with_link_phase_change(policy);
                        Ok(())
                    })
                    .unwrap();
            }
        },
        |file| {
            file.root().delete("group").unwrap();
            file.copy("replacement", "group").unwrap();
        },
        |file| file.group("group").unwrap(),
        |group| format!("{:?}", group.link_phase_change().unwrap()),
    );
}

#[test]
fn a_named_datatype_query_returns_path_not_found_for_a_type_deleted_before_its_only_acquisition() {
    let path = temp::temp_path("deleted-datatype.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("type", Datatype::i32());
    builder.write(&path).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let root = file.root();
    assert_eq!(root.named_datatype("type").unwrap(), Datatype::i32());

    let editor = file.clone();
    let (result, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                editor.root().delete("type").unwrap();
                editor.commit().unwrap();
            }
        },
        || root.named_datatype("type"),
    );
    let err = result.unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "type");
    assert_eq!(acquisitions, 1);
}

#[test]
fn a_reference_count_query_returns_the_count_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            builder.commit_datatype("type", Datatype::i32());
            builder
                .create_dataset("values")
                .with_data(&[1i32])
                .with_committed_datatype("type");
        },
        |file| file.copy("values", "copy").unwrap(),
        File::root,
        |root| root.named_datatype_references("type").unwrap().to_string(),
    );
}

#[rstest]
#[case::attr(|dataset: &Dataset| format!("{:?}", dataset.attr("unit").unwrap()))]
#[case::attr_datatypes(|dataset: &Dataset| format!("{:?}", dataset.attr_datatypes().unwrap()))]
#[case::attrs(|dataset: &Dataset| format!("{:?}", dataset.attrs().unwrap()))]
fn a_dataset_attribute_read_returns_the_attributes_of_an_edit_before_its_only_session_acquisition(
    #[case] query: fn(&Dataset) -> String,
    #[values(write_attributes::<2>, write_attributes::<12>)] write: fn(&mut FileBuilder),
) {
    assert_query_returns_edited_version(
        write,
        |file| {
            let mut dataset = file.dataset("group/values").unwrap();
            for (name, value) in edited_attributes() {
                dataset.set_attr(name, value).unwrap();
            }
        },
        |file| file.dataset("group/values").unwrap(),
        query,
    );
}

#[rstest]
#[case::attr(|group: &Group| format!("{:?}", group.attr("unit").unwrap()))]
#[case::attr_datatypes(|group: &Group| format!("{:?}", group.attr_datatypes().unwrap()))]
#[case::attrs(|group: &Group| format!("{:?}", group.attrs().unwrap()))]
fn a_group_attribute_read_returns_the_attributes_of_an_edit_before_its_only_session_acquisition(
    #[case] query: fn(&Group) -> String,
    #[values(write_attributes::<2>, write_attributes::<12>)] write: fn(&mut FileBuilder),
) {
    assert_query_returns_edited_version(
        write,
        |file| {
            let group = file.group("group").unwrap();
            for (name, value) in edited_attributes() {
                group.set_attr(name, value).unwrap();
            }
        },
        |file| file.group("group").unwrap(),
        query,
    );
}

#[cfg(feature = "provenance")]
#[test]
fn a_verification_compares_the_hash_and_elements_of_an_edit_before_its_only_session_acquisition() {
    let write = |builder: &mut DatasetBuilder, seed: u32| {
        builder
            .with_data(&[seed; 100])
            .with_provenance("test-suite", "2026-12-24T00:00:00Z", None);
    };
    let path = temp::temp_path("verified-dataset.h5");
    let mut builder = FileBuilder::new();
    write(builder.create_dataset("values"), 1);
    builder.write(&path).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file.dataset("values").unwrap();

    let (editor, commit_file) = (file.root(), file.clone());
    let (result, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                editor.delete("values").unwrap();
                editor
                    .create_dataset("values", |builder| write(builder, 2))
                    .unwrap();
                commit_file.commit().unwrap();
            }
        },
        || dataset.verify_provenance().unwrap(),
    );
    assert_eq!(result, crate::VerifyResult::Ok);
    assert_eq!(acquisitions, 1);
}

#[rstest]
#[case::datatype(|dataset: &Dataset| format!("{:?}", dataset.datatype().unwrap()))]
#[case::element_size(|dataset: &Dataset| dataset.element_size().unwrap().to_string())]
#[case::fill_value(|dataset: &Dataset| format!("{:?}", dataset.fill_value::<f64>().unwrap()))]
fn a_query_of_a_committed_datatype_returns_the_version_after_an_edit_before_its_only_acquisition(
    #[case] query: fn(&Dataset) -> String,
) {
    assert_query_returns_edited_version(
        |builder| {
            builder.commit_datatype("type", Datatype::i32());
            builder
                .create_dataset("values")
                .with_data(&[1i32])
                .with_fill_value(2i32)
                .with_committed_datatype("type");
            builder.commit_datatype("other type", Datatype::f64());
            builder
                .create_dataset("replacement")
                .with_data(&[1f64])
                .with_fill_value(0.5f64)
                .with_committed_datatype("other type");
        },
        |file| {
            file.root().delete("values").unwrap();
            file.root().delete("type").unwrap();
            file.copy("replacement", "values").unwrap();
        },
        |file| file.dataset("values").unwrap(),
        query,
    );
}

#[rstest]
#[case::chunk_shape(|dataset: &Dataset| format!("{:?}", dataset.chunk_shape().unwrap()))]
#[case::layout(|dataset: &Dataset| format!("{:?}", dataset.layout().unwrap()))]
#[case::shape(|dataset: &Dataset| format!("{:?}", dataset.shape().unwrap()))]
fn a_query_of_a_shared_dataspace_returns_the_version_after_an_edit_before_its_only_acquisition(
    #[case] query: fn(&Dataset) -> String,
) {
    let path = temp::temp_path("shared-dataspace.h5");
    let mut builder = FileBuilder::new();
    for name in ["values", "extent"] {
        builder
            .create_dataset(name)
            .with_data(&[0u32; 8])
            .with_shape(&[4, 2])
            .with_chunks(&[2, 2]);
    }
    let mut bytes = builder.finish().unwrap();
    shared_fill_value::share_message(
        &mut bytes,
        object_header::MessageType::DATASPACE,
        "values",
        "extent",
    );
    std::fs::write(&path, bytes).unwrap();
    assert_file_query_returns_edited_version(
        &path,
        |file| {
            file.root().delete("values").unwrap();
            file.root()
                .create_dataset("values", |builder| {
                    builder.with_data(&[0u32; 9]).with_chunks(&[3]);
                })
                .unwrap();
        },
        |file| file.dataset("values").unwrap(),
        query,
    );
}

#[test]
fn a_shape_query_of_a_dataset_with_a_committed_datatype_acquires_no_session() {
    let path = temp::temp_path("committed-datatype.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("type", Datatype::i32());
    builder
        .create_dataset("values")
        .with_data(&[1i32, 2])
        .with_committed_datatype("type");
    builder.write(&path).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let (shape, acquisitions) =
        session_observer::observe_acquisitions(|_| {}, || dataset.shape().unwrap());
    assert_eq!(shape, [2]);
    assert_eq!(acquisitions, 0);
}

#[test]
fn a_chunk_listing_returns_the_chunks_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            builder
                .create_dataset("values")
                .with_data(&[1u32; 64])
                .with_chunks(&[8])
                .with_shuffle();
        },
        |file| {
            file.root().delete("values").unwrap();
            file.root()
                .create_dataset("values", |builder| {
                    builder.with_data(&[2u32; 60]).with_chunks(&[20]);
                })
                .unwrap();
        },
        |file| file.dataset("values").unwrap(),
        |dataset| format!("{:?}", dataset.chunks().unwrap()),
    );
}

#[test]
fn a_dereference_returns_the_targets_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            builder.create_dataset("values").with_data(&[1i32]);
            builder.create_group_with("group", |_| Ok(())).unwrap();
            builder
                .create_dataset("references")
                .with_path_references(&["values", "values"]);
        },
        |file| {
            file.root().delete("references").unwrap();
            file.root()
                .create_dataset("references", |builder| {
                    builder.with_path_references(&["group", "values"]);
                })
                .unwrap();
        },
        |file| file.dataset("references").unwrap(),
        |references| {
            let objects = references.dereference().unwrap();
            let addresses = objects.iter().map(|object| match object {
                Object::Dataset(dataset) => ("dataset", dataset.header_address().unwrap()),
                Object::Group(group) => ("group", group.header_address().unwrap()),
                Object::NamedDatatype(datatype) => {
                    panic!("unexpected named datatype: {datatype:?}")
                }
            });
            format!("{:?}", addresses.collect::<Vec<_>>())
        },
    );
}

#[track_caller]
fn assert_query_returns_edited_version<H>(
    write: fn(&mut FileBuilder),
    edit: fn(&File),
    open: fn(&File) -> H,
    query: fn(&H) -> String,
) {
    let path = temp::temp_path("edited-object.h5");
    let mut builder = FileBuilder::new();
    write(&mut builder);
    builder.write(&path).unwrap();
    assert_file_query_returns_edited_version(&path, edit, open, query);
}

#[track_caller]
fn assert_file_query_returns_edited_version<H>(
    path: &Path,
    edit: fn(&File),
    open: fn(&File) -> H,
    query: fn(&H) -> String,
) {
    let file = crate::reader::test_util::open_rw(path).unwrap();
    let original = query(&open(&file));
    let handle = open(&file);

    let editor = file.clone();
    let (value, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                edit(&editor);
                editor.commit().unwrap();
                // The new dataset can take the storage that the edit released.
                editor
                    .root()
                    .create_dataset("other", |builder| {
                        builder.with_data(&[7u8; 4096]);
                    })
                    .unwrap();
                editor.commit().unwrap();
            }
        },
        || query(&handle),
    );
    assert_ne!(value, original);
    assert_eq!(value, query(&open(&file)));
    assert_eq!(acquisitions, 1);
}

fn write_attributes<const COUNT: usize>(builder: &mut FileBuilder) {
    builder
        .create_group_with("group", |group| {
            let dataset = group.create_dataset("values").with_data(&[1i32]);
            for index in 1..COUNT {
                dataset.set_attr(&format!("index {index}"), AttrValue::I64(index as i64));
            }
            dataset.set_attr("unit", AttrValue::VarLenString("metre".into()));
            for index in 1..COUNT {
                group.set_attr(&format!("index {index}"), AttrValue::I64(index as i64));
            }
            group.set_attr("unit", AttrValue::VarLenString("metre".into()));
            Ok(())
        })
        .unwrap();
}

fn edited_attributes() -> [(&'static str, AttrValue); 2] {
    [
        ("index 1", AttrValue::F64(0.5)),
        ("unit", AttrValue::F64Array(vec![1.5, 2.5, 3.5])),
    ]
}

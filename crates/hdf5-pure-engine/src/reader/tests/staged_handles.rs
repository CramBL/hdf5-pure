use std::path::Path;

use ::test_util;
use rstest::rstest;
use test_util::temp;

use super::super::*;
use crate::FileBuilder;
use crate::reader::session_observer;
use crate::reader::test_util as reader_test_util;

#[rstest]
#[case::file_dataset(|file: &File| collect_attrs(file.dataset("dataset")?.attrs()?))]
#[case::file_group(|file: &File| collect_attrs(file.group("group")?.attrs()?))]
#[case::group_dataset(|file: &File| collect_attrs(file.root().dataset("dataset")?.attrs()?))]
#[case::group_group(|file: &File| collect_attrs(file.root().group("group")?.attrs()?))]
#[case::iter_datasets(|file: &File| collect_attrs(file.root().iter_datasets()?.next().unwrap().1.attrs()?))]
#[case::iter_groups(|file: &File| collect_attrs(file.root().iter_groups()?.next().unwrap().1.attrs()?))]
fn a_handle_opened_onto_a_staged_object_reads_it_after_a_commit(
    #[case] read: fn(&File) -> Result<BTreeMap<String, AttrValue>, Error>,
) {
    let path = temp::temp_path("opened-staged-object.h5");
    let file = open_empty(&path);
    create_dataset(&file);
    create_group(&file);

    let editor = file.clone();
    let (attributes, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 1 {
                editor.commit().unwrap();
            }
        },
        || read(&file),
    );
    assert_eq!(attributes.unwrap(), created_attributes());
    assert_eq!(acquisitions, 2);
}

#[rstest]
#[case::dataset(|file: &File| collect_attrs(create_dataset(file).attrs()?))]
#[case::group(|file: &File| collect_attrs(create_group(file).attrs()?))]
fn a_handle_returned_by_a_creation_reads_the_object_after_a_commit(
    #[case] read: fn(&File) -> Result<BTreeMap<String, AttrValue>, Error>,
) {
    let path = temp::temp_path("created-object.h5");
    let file = open_empty(&path);

    let editor = file.clone();
    let (attributes, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 1 {
                editor.commit().unwrap();
            }
        },
        || read(&file),
    );
    assert_eq!(attributes.unwrap(), created_attributes());
    assert_eq!(acquisitions, 2);
}

#[rstest]
#[case::attribute(|group: &Group| group.set_attr("value", AttrValue::I64(3)), 0)]
#[case::attribute_removal(|group: &Group| group.remove_attr("value"), 0)]
#[case::creation(|group: &Group| group.create_group("child").map(drop), 1)]
#[case::soft_link(|group: &Group| group.create_soft_link("child", SoftLink::new("/dataset").unwrap()), 1)]
#[case::external_link(|group: &Group| group.create_external_link("child", ExternalLink::new("other.h5", "/dataset").unwrap()), 1)]
#[case::deletion(|group: &Group| group.delete("child"), 1)]
fn an_edit_is_rejected_if_the_creation_is_discarded_just_before_the_staging_acquisition(
    #[case] edit: fn(&Group) -> Result<(), Error>,
    #[case] staging_acquisition: usize,
) {
    let path = temp::temp_path("discarded-before-staging.h5");
    let file = open_with_staged_replacements(&path);
    let group = file.group("group").unwrap();

    let editor = file.clone();
    let (result, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == staging_acquisition {
                discard_staged_edits(&editor);
            }
        },
        || edit(&group),
    );
    assert_creation_discarded(&result.unwrap_err(), "group");
    assert_eq!(acquisitions, staging_acquisition + 1);
    assert!(!file.has_staged_edits());
}

#[rstest]
#[case::deletion(delete_objects)]
#[case::discard(discard_staged_edits)]
#[case::rejected_commit(reject_commit)]
#[case::second_replacement(replace_staged_objects)]
fn iterated_handles_onto_discarded_replacements_return_creation_discarded(
    #[case] discard: fn(&File),
) {
    let path = temp::temp_path("iterated-replacements.h5");
    let file = open_with_staged_replacements(&path);
    let (dataset, group) = iterate_across_edit(&file, discard);
    assert_creation_discarded(&dataset.attrs().unwrap_err(), "dataset");
    assert_creation_discarded(&group.attrs().unwrap_err(), "group");
}

#[rstest]
#[case::deletion(delete_objects)]
#[case::discard(discard_staged_edits)]
#[case::rejected_commit(reject_commit)]
#[case::second_replacement(replace_staged_objects)]
fn iterated_handles_onto_discarded_replacements_return_creation_discarded_after_a_commit(
    #[case] discard: fn(&File),
) {
    let path = temp::temp_path("discarded-replacements.h5");
    let file = open_with_staged_replacements(&path);
    let (dataset, group) = iterate_across_edit(&file, discard);
    file.commit().unwrap();
    assert_creation_discarded(&dataset.attrs().unwrap_err(), "dataset");
    assert_creation_discarded(&group.attrs().unwrap_err(), "group");
}

#[rstest]
#[case::file_dataset(|file: &File| file.dataset("dataset").map(drop))]
#[case::file_group(|file: &File| file.group("group").map(drop))]
#[case::group_dataset(|file: &File| file.root().dataset("dataset").map(drop))]
#[case::group_group(|file: &File| file.root().group("group").map(drop))]
fn opening_a_stored_object_acquires_the_session_once(#[case] open: fn(&File) -> Result<(), Error>) {
    let path = temp::temp_path("opened-stored-object.h5");
    let file = open_empty(&path);
    create_dataset(&file);
    create_group(&file);
    file.commit().unwrap();

    let (opened, acquisitions) = session_observer::observe_acquisitions(|_| {}, || open(&file));
    opened.unwrap();
    assert_eq!(acquisitions, 1);
}

fn iterate_across_edit(file: &File, edit: fn(&File)) -> (Dataset, Group) {
    let mut datasets = file.root().iter_datasets().unwrap();
    let mut groups = file.root().iter_groups().unwrap();
    edit(file);
    (datasets.next().unwrap().1, groups.next().unwrap().1)
}

fn open_empty(path: &Path) -> File {
    FileBuilder::new().write(path).unwrap();
    crate::reader::test_util::open_rw(path).unwrap()
}

fn open_with_staged_replacements(path: &Path) -> File {
    let mut builder = FileBuilder::new();
    builder.create_dataset("dataset").with_data(&[1i32]);
    builder.create_group_with("group", |_| {});
    builder.write(path).unwrap();
    let file = crate::reader::test_util::open_rw(path).unwrap();
    delete_objects(&file);
    create_dataset(&file);
    create_group(&file);
    file
}

fn create_dataset(file: &File) -> Dataset {
    file.root()
        .create_dataset("dataset", |builder| {
            builder
                .with_data(&[2i32])
                .set_attr("value", AttrValue::I64(2));
        })
        .unwrap()
}

fn create_group(file: &File) -> Group {
    file.root()
        .create_group_with("group", |group| {
            group.set_attr("value", AttrValue::I64(2));
        })
        .unwrap()
}

fn delete_objects(file: &File) {
    file.root().delete("dataset").unwrap();
    file.root().delete("group").unwrap();
}

fn replace_staged_objects(file: &File) {
    delete_objects(file);
    create_dataset(file);
    create_group(file);
}

fn discard_staged_edits(file: &File) {
    file.discard_staged_edits().unwrap();
}

fn reject_commit(file: &File) {
    file.root().delete("missing").unwrap();
    reader_test_util::assert_path_not_found(&file.commit().unwrap_err(), "missing");
}

fn created_attributes() -> BTreeMap<String, AttrValue> {
    BTreeMap::from([("value".into(), AttrValue::I64(2))])
}

fn assert_creation_discarded(err: &Error, expected: &str) {
    let Error::CreationDiscarded(object_path) = err else {
        panic!("expected CreationDiscarded, got {err:?}");
    };
    assert_eq!(object_path, expected);
}

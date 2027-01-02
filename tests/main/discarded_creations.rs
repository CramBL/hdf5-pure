use alloc::collections::BTreeMap;
use std::path::PathBuf;
use std::thread;

use hdf5_pure::{
    AttrValue, Dataset, DatasetAccessProperties, Error, File, FileAccessProperties, FileBuilder,
    FileLocking, Group, MaxExtent,
};
use rstest::rstest;
use tempfile::TempDir;
use test_util_hdf5::assertion;

#[rstest]
#[case::append_staged(append_staged, "values")]
#[case::create_dataset(create_dataset, "results")]
#[case::create_group_with(create_group_with, "results")]
#[case::nested_group(create_nested_group, "results")]
fn an_edit_is_rejected_if_its_closure_discards_all_staged_edits(
    #[case] edit: fn(&mut Creations, &dyn Fn()) -> Result<(), Error>,
    #[case] discarded: &str,
    #[values(discard_edits, discard_edits_on_another_thread, reject_commit)] discard: fn(&File),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let before = fixture.bytes();
    let mut created = Creations::replace_stored_objects(&file);

    let error = edit(&mut created, &|| discard(&file)).unwrap_err();
    assertion::creation_discarded(error, discarded);
    assert!(!file.has_staged_edits());

    file.commit().unwrap();
    assert_eq!(fixture.bytes(), before);
}

#[rstest]
#[case::append_staged(append_staged, "values")]
#[case::create_dataset(create_dataset, "results")]
#[case::create_group_with(create_group_with, "results")]
#[case::nested_group(create_nested_group, "results")]
fn an_edit_is_rejected_if_its_closure_deletes_the_creation(
    #[case] edit: fn(&mut Creations, &dyn Fn()) -> Result<(), Error>,
    #[case] discarded: &str,
    #[values(delete_objects, delete_objects_and_commit)] delete: fn(&File),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);
    file.root().create_group("unrelated").unwrap();

    let error = edit(&mut created, &|| delete(&file)).unwrap_err();
    assertion::creation_discarded(error, discarded);

    file.commit().unwrap();
    assert_eq!(file.root().groups().unwrap(), ["unrelated"]);
    assert!(file.root().datasets().unwrap().is_empty());
}

#[rstest]
#[case::append_staged(append_staged, &[], &["nested"], &[7, 8, 9])]
#[case::create_dataset(create_dataset, &["created"], &["nested"], &[7, 8])]
#[case::create_group_with(create_group_with, &[], &["created", "nested"], &[7, 8])]
#[case::nested_group(create_nested_group, &[], &["created", "nested"], &[7, 8])]
fn an_edit_applies_to_the_object_its_closure_commits(
    #[case] edit: fn(&mut Creations, &dyn Fn()) -> Result<(), Error>,
    #[case] datasets: &[&str],
    #[case] groups: &[&str],
    #[case] values: &[i32],
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);

    edit(&mut created, &|| file.commit().unwrap()).unwrap();
    file.commit().unwrap();

    let results = file.group("results").unwrap();
    assert_eq!(results.datasets().unwrap(), datasets);
    let mut stored_groups = results.groups().unwrap();
    stored_groups.sort();
    assert_eq!(stored_groups, groups);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        values
    );
}

#[test]
fn append_staged_is_rejected_if_its_closure_commits_and_then_replaces_the_dataset() {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);

    let error = append_staged(&mut created, &|| {
        file.commit().unwrap();
        file.root().delete("values").unwrap();
        create_dataset_at(&file, "values", &[5]);
    })
    .unwrap_err();
    assertion::edit_unsupported(
        &error,
        "a dataset is staged at this path in the same commit, so an append through a handle onto \
         the object the file holds there could only grow the object being replaced\n\
         HINT: append through the handle that staged the creation, or commit first",
    );

    file.commit().unwrap();
    assert_eq!(file.dataset("values").unwrap().read::<i32>().unwrap(), [5]);
}

#[rstest]
#[case::with_a_dataset(Kind::Dataset)]
#[case::with_a_group(Kind::Group)]
fn append_staged_is_rejected_if_its_closure_replaces_the_creation(#[case] replacement: Kind) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);

    let error = append_staged(&mut created, &|| {
        file.root().delete("values").unwrap();
        Handle::create(&file, "values", replacement);
    })
    .unwrap_err();
    assertion::creation_discarded(error, "values");

    file.commit().unwrap();
    Handle::open(&file, "values", replacement).assert_contents(&[7, 8], None);
}

#[rstest]
#[case::cloned(|_: &File, created: Handle| created.clone())]
#[case::returned_by_the_creation(|_: &File, created: Handle| created)]
#[case::opened_from_the_file(|file: &File, created: Handle| {
    Handle::open(file, "outer/object", created.kind())
})]
fn reads_and_edits_through_a_discarded_creation_are_rejected_after_a_later_creation_at_its_path(
    #[case] obtain: fn(&File, Handle) -> Handle,
    #[values(Kind::Dataset, Kind::Group)] first: Kind,
    #[values(Kind::Dataset, Kind::Group)] second: Kind,
    #[values(delete_object, delete_outer, discard_edits, reject_commit)] discard: fn(&File),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root().create_group("outer").unwrap();
    let created = Handle::create(&file, "outer/object", first);
    let mut discarded = obtain(&file, created);
    discard(&file);
    file.root().create_group("outer").unwrap();
    let mut later = Handle::create(&file, "outer/object", second);

    assertion::creation_discarded(discarded.read().unwrap_err(), "outer/object");
    assertion::creation_discarded(discarded.edit(9).unwrap_err(), "outer/object");
    later.edit(9).unwrap();
    file.commit().unwrap();
    later.assert_contents(&[7, 8, 9], Some(9));

    assertion::creation_discarded(discarded.read().unwrap_err(), "outer/object");
    assertion::creation_discarded(discarded.edit(9).unwrap_err(), "outer/object");
    assert!(!file.has_staged_edits());
    later.edit(10).unwrap();
    file.commit().unwrap();
    later.assert_contents(&[7, 8, 9, 10], Some(10));
}

#[rstest]
#[case::dataset(|group: &Group| group.dataset("dataset").map(drop))]
#[case::dataset_by_absolute_path(|group: &Group| group.dataset("/outer/dataset").map(drop))]
#[case::dataset_with_options(|group: &Group| {
    group
        .dataset_with_options("dataset", DatasetAccessProperties::new())
        .map(drop)
})]
#[case::group(|group: &Group| group.group("group").map(drop))]
#[case::group_by_absolute_path(|group: &Group| group.group("/outer/group").map(drop))]
#[case::group_by_dot_path(|group: &Group| group.group(".").map(drop))]
#[case::group_by_empty_path(|group: &Group| group.group("").map(drop))]
#[case::root_group(|group: &Group| group.group("/").map(drop))]
#[case::stored_dataset_outside_the_group(|group: &Group| group.dataset("/values").map(drop))]
fn a_lookup_through_a_discarded_group_creation_is_rejected_after_a_later_creation_at_its_path(
    #[case] look_up: fn(&Group) -> Result<(), Error>,
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let discarded = file.root().create_group("outer").unwrap();
    file.root().delete("outer").unwrap();
    let later = file.root().create_group("outer").unwrap();
    create_dataset_at(&file, "outer/dataset", &[7, 8]);
    later.create_group("group").unwrap();

    assertion::creation_discarded(look_up(&discarded).unwrap_err(), "outer");
    file.commit().unwrap();
    assertion::creation_discarded(look_up(&discarded).unwrap_err(), "outer");
    look_up(&later).unwrap();
}

#[test]
fn every_discarded_creation_at_a_path_stays_discarded() {
    let fixture = Fixture::new();
    let file = fixture.open();
    let first = Handle::create(&file, "object", Kind::Dataset);
    file.root().delete("object").unwrap();
    let second = Handle::create(&file, "object", Kind::Dataset);
    file.root().delete("object").unwrap();
    file.commit().unwrap();
    let third = Handle::create(&file, "object", Kind::Dataset);
    file.commit().unwrap();

    assertion::creation_discarded(first.read().unwrap_err(), "object");
    assertion::creation_discarded(second.read().unwrap_err(), "object");
    third.assert_contents(&[7, 8], None);
}

#[test]
fn the_handles_of_a_repeated_group_creation_address_one_creation_after_a_rejected_repeat_and_a_sibling_deletion()
 {
    let fixture = Fixture::new();
    let file = fixture.open();
    let root = file.root();
    root.create_group("removed").unwrap();
    let first = root.create_group("kept").unwrap();
    let repeated = root.create_group("kept").unwrap();
    let error = root
        .create_group_with("kept", |group| {
            group.create_group("");
        })
        .map(drop)
        .unwrap_err();
    assertion::edit_unsupported(
        &error,
        "a write needs a link name, and this path holds none",
    );
    root.delete("removed").unwrap();

    first.set_attr("first", AttrValue::I64(1)).unwrap();
    repeated.set_attr("repeated", AttrValue::I64(2)).unwrap();
    file.commit().unwrap();
    let attributes = BTreeMap::from([
        ("first".to_owned(), AttrValue::I64(1)),
        ("repeated".to_owned(), AttrValue::I64(2)),
    ]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(first.attrs().unwrap()),
        attributes
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(repeated.attrs().unwrap()),
        attributes
    );
}

#[test]
fn every_handle_to_a_repeated_group_creation_returns_creation_discarded_after_a_deletion_and_recreation()
 {
    let fixture = Fixture::new();
    let file = fixture.open();
    let first = file.root().create_group("repeated").unwrap();
    let repeated = file.root().create_group("repeated").unwrap();
    file.root().delete("repeated").unwrap();
    file.root().create_group("repeated").unwrap();

    assertion::creation_discarded(first.attrs().unwrap_err(), "repeated");
    assertion::creation_discarded(repeated.attrs().unwrap_err(), "repeated");
}

#[rstest]
#[case::dataset_append(|created: &mut Creations| created.values.append(&[9]), "values")]
#[case::dataset_append_staged(|created: &mut Creations| append_staged(created, &|| ()), "values")]
#[case::dataset_attribute(
    |created: &mut Creations| created.values.set_attr("label", AttrValue::I64(1)),
    "values"
)]
#[case::dataset_attribute_removal(
    |created: &mut Creations| created.values.remove_attr("label"),
    "values"
)]
#[case::dataset_write(|created: &mut Creations| created.values.write(&[9, 9]), "values")]
#[case::dataset_write_staged(
    |created: &mut Creations| created.values.write_staged(|builder| {
        builder.with_data(&[9, 9]);
    }),
    "values"
)]
#[case::group_attribute(
    |created: &mut Creations| created.results.set_attr("label", AttrValue::I64(1)),
    "results"
)]
#[case::group_attribute_removal(
    |created: &mut Creations| created.results.remove_attr("label"),
    "results"
)]
#[case::group_creation(
    |created: &mut Creations| created.results.create_group("created").map(drop),
    "results"
)]
#[case::group_deletion(|created: &mut Creations| created.results.delete("nested"), "results")]
#[case::nested_group_attribute(
    |created: &mut Creations| created.nested.set_attr("label", AttrValue::I64(1)),
    "results/nested"
)]
fn an_edit_is_rejected_after_the_creation_is_deleted_and_the_batch_committed(
    #[case] edit: fn(&mut Creations) -> Result<(), Error>,
    #[case] discarded: &str,
    #[values(
        delete_objects_and_commit,
        recreate_objects_and_commit,
        exchange_object_kinds_and_commit
    )]
    delete: fn(&File),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);
    delete(&file);

    assertion::creation_discarded(edit(&mut created).unwrap_err(), discarded);
    assert!(!file.has_staged_edits());
}

#[test]
fn a_creation_that_follows_a_deleted_one_is_editable_after_the_commit() {
    let fixture = Fixture::new();
    let file = fixture.open();
    Creations::replace_stored_objects(&file);
    delete_objects(&file);
    let mut created = Creations::create(&file);
    file.commit().unwrap();

    append_staged(&mut created, &|| ()).unwrap();
    create_dataset(&mut created, &|| ()).unwrap();
    file.commit().unwrap();
    assert_eq!(created.values.read::<i32>().unwrap(), [7, 8, 9]);
    assert_eq!(created.results.datasets().unwrap(), ["created"]);
}

#[test]
fn a_handle_to_a_stored_group_stages_an_edit_whose_closure_discards_all_staged_edits() {
    let fixture = Fixture::new();
    let file = fixture.open();
    let results = file.group("results").unwrap();
    file.root().create_group("unrelated").unwrap();

    results
        .create_dataset("created", |builder| {
            discard_edits(&file);
            builder.with_data(&[9]);
        })
        .unwrap();
    file.commit().unwrap();
    let mut datasets = results.datasets().unwrap();
    datasets.sort();
    assert_eq!(datasets, ["created", "stored"]);
    assert_eq!(file.root().groups().unwrap(), ["results"]);
}

#[rstest]
#[case::dataset_through_root(
    |file: &File, during: &dyn Fn()| {
        file.root()
            .create_dataset("results/created", |builder| {
                during();
                builder.with_data::<i32>(&[9]);
            })
            .map(drop)
    }
)]
#[case::group_through_root(
    |file: &File, during: &dyn Fn()| {
        file.root()
            .create_group_with("results/created", |group| {
                during();
                group.set_attr("label", AttrValue::I64(1));
            })
            .map(drop)
    }
)]
#[case::dataset_by_absolute_path_through_other_group(
    |file: &File, during: &dyn Fn()| {
        file.group("other")
            .unwrap()
            .create_dataset("/results/created", |builder| {
                during();
                builder.with_data::<i32>(&[9]);
            })
            .map(drop)
    }
)]
#[case::group_by_absolute_path_through_other_group(
    |file: &File, during: &dyn Fn()| {
        file.group("other")
            .unwrap()
            .create_group_with("/results/created", |group| {
                during();
                group.set_attr("label", AttrValue::I64(1));
            })
            .map(drop)
    }
)]
fn a_multi_component_creation_is_rejected_if_its_closure_discards_a_staged_ancestor(
    #[case] create: fn(&File, &dyn Fn()) -> Result<(), Error>,
    #[values(discard_edits, discard_edits_on_another_thread, reject_commit)] discard: fn(&File),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root().create_group("other").unwrap();
    file.commit().unwrap();
    let before = fixture.bytes();

    file.root().delete("results").unwrap();
    file.root().create_group("results").unwrap();

    let error = create(&file, &|| discard(&file)).unwrap_err();
    assertion::creation_discarded(error, "results");
    assert!(!file.has_staged_edits());

    file.commit().unwrap();
    assert_eq!(fixture.bytes(), before);
    file.close().unwrap();
}

#[rstest]
#[case::dataset_through_root(
    |file: &File, during: &dyn Fn()| {
        file.root()
            .create_dataset("results/created", |builder| {
                during();
                builder.with_data::<i32>(&[9]);
            })
            .map(drop)
    }
)]
#[case::group_through_root(
    |file: &File, during: &dyn Fn()| {
        file.root()
            .create_group_with("results/created", |group| {
                during();
                group.set_attr("label", AttrValue::I64(1));
            })
            .map(drop)
    }
)]
#[case::dataset_by_absolute_path_through_other_group(
    |file: &File, during: &dyn Fn()| {
        file.group("other")
            .unwrap()
            .create_dataset("/results/created", |builder| {
                during();
                builder.with_data::<i32>(&[9]);
            })
            .map(drop)
    }
)]
#[case::group_by_absolute_path_through_other_group(
    |file: &File, during: &dyn Fn()| {
        file.group("other")
            .unwrap()
            .create_group_with("/results/created", |group| {
                during();
                group.set_attr("label", AttrValue::I64(1));
            })
            .map(drop)
    }
)]
fn a_multi_component_creation_is_rejected_if_its_closure_deletes_or_recreates_a_staged_ancestor(
    #[case] create: fn(&File, &dyn Fn()) -> Result<(), Error>,
    #[values(false, true)] recreate: bool,
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root().create_group("other").unwrap();
    file.commit().unwrap();

    file.root().delete("results").unwrap();
    file.root().create_group("results").unwrap();

    let error = create(&file, &|| {
        file.root().delete("results").unwrap();
        if recreate {
            file.root().create_group("results").unwrap();
        }
    })
    .unwrap_err();
    assertion::creation_discarded(error, "results");

    file.commit().unwrap();
    if recreate {
        let results = file.group("results").unwrap();
        assert!(results.datasets().unwrap().is_empty());
        assert!(results.groups().unwrap().is_empty());
    } else {
        assertion::path_not_found(file.group("results").unwrap_err(), "results");
    }
    file.close().unwrap();
}

#[rstest]
#[case::dataset(
    |outer: &Group, during: &dyn Fn()| {
        outer
            .create_dataset("sub/created", |builder| {
                during();
                builder.with_data::<i32>(&[9]);
            })
            .map(drop)
    }
)]
#[case::group(
    |outer: &Group, during: &dyn Fn()| {
        outer
            .create_group_with("sub/created", |group| {
                during();
                group.set_attr("label", AttrValue::I64(1));
            })
            .map(drop)
    }
)]
fn a_relative_multi_component_creation_through_a_subgroup_detects_a_discarded_staged_ancestor(
    #[case] create: fn(&Group, &dyn Fn()) -> Result<(), Error>,
    #[values(false, true)] recreate: bool,
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root()
        .create_group_with("outer", |outer| {
            outer.create_group_with("sub", |sub| {
                sub.create_dataset("stored", |builder| {
                    builder.with_data::<i32>(&[1]);
                });
            });
        })
        .unwrap();
    file.commit().unwrap();

    let outer = file.group("outer").unwrap();
    outer.delete("sub").unwrap();
    outer.create_group("sub").unwrap();

    let error = create(&outer, &|| {
        if recreate {
            outer.delete("sub").unwrap();
            outer.create_group("sub").unwrap();
        } else {
            discard_edits(&file);
        }
    })
    .unwrap_err();
    assertion::creation_discarded(error, "outer/sub");

    file.commit().unwrap();
    let sub = outer.group("sub").unwrap();
    if recreate {
        assert!(sub.datasets().unwrap().is_empty());
        assert!(sub.groups().unwrap().is_empty());
    } else {
        assert_eq!(sub.datasets().unwrap(), ["stored"]);
        assert!(sub.groups().unwrap().is_empty());
    }
    drop(sub);
    drop(outer);
    file.close().unwrap();
}

#[rstest]
#[case::discard_outer("outer", "outer")]
#[case::discard_inner("outer/inner", "outer/inner")]
fn a_multi_component_creation_reports_the_discarded_nested_staged_ancestor(
    #[case] to_delete: &str,
    #[case] expected_discarded: &str,
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root()
        .create_group_with("outer", |outer| {
            outer.create_group("inner");
        })
        .unwrap();

    let error = file
        .root()
        .create_dataset("outer/inner/created", |builder| {
            file.root().delete(to_delete).unwrap();
            builder.with_data::<i32>(&[9]);
        })
        .unwrap_err();
    assertion::creation_discarded(error, expected_discarded);

    file.commit().unwrap();
    if to_delete == "outer" {
        assertion::path_not_found(file.group("outer").unwrap_err(), "outer");
    } else {
        assert!(file.group("outer").unwrap().groups().unwrap().is_empty());
    }
    file.close().unwrap();
}

#[test]
fn a_multi_component_creation_succeeds_when_its_intermediate_ancestor_was_not_staged() {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root().create_group("unrelated").unwrap();

    file.root()
        .create_dataset("results/created", |builder| {
            discard_edits(&file);
            builder.with_data::<i32>(&[9]);
        })
        .unwrap();
    file.root()
        .create_group_with("results/created_group", |group| {
            group.set_attr("label", AttrValue::I64(1));
        })
        .unwrap();
    file.commit().unwrap();

    let results = file.group("results").unwrap();
    let mut datasets = results.datasets().unwrap();
    datasets.sort();
    assert_eq!(datasets, ["created", "stored"]);
    assert_eq!(results.groups().unwrap(), ["created_group"]);
    assert_eq!(file.root().groups().unwrap(), ["results"]);
    drop(results);
    file.close().unwrap();
}

#[test]
fn a_multi_component_creation_succeeds_when_its_closure_commits_the_staged_ancestor() {
    let fixture = Fixture::new();
    let file = fixture.open();
    file.root().delete("results").unwrap();
    file.root().create_group("results").unwrap();

    file.root()
        .create_dataset("results/created", |builder| {
            file.commit().unwrap();
            builder.with_data::<i32>(&[9]);
        })
        .unwrap();
    file.commit().unwrap();

    let results = file.group("results").unwrap();
    assert_eq!(results.datasets().unwrap(), ["created"]);
    assert_eq!(
        results.dataset("created").unwrap().read::<i32>().unwrap(),
        [9]
    );
    drop(results);
    file.close().unwrap();
}

fn append_staged(created: &mut Creations, during: &dyn Fn()) -> Result<(), Error> {
    created.values.append_staged(|builder| {
        during();
        builder.append(&[9]);
    })
}

fn create_dataset(created: &mut Creations, during: &dyn Fn()) -> Result<(), Error> {
    created
        .results
        .create_dataset("created", |builder| {
            during();
            builder.with_data(&[9]);
        })
        .map(drop)
}

fn create_group_with(created: &mut Creations, during: &dyn Fn()) -> Result<(), Error> {
    created
        .results
        .create_group_with("created", |group| {
            during();
            group.set_attr("label", AttrValue::I64(1));
        })
        .map(drop)
}

fn create_nested_group(created: &mut Creations, during: &dyn Fn()) -> Result<(), Error> {
    created
        .results
        .create_group_with("created", |group| {
            group.create_group_with("inner", |_| during());
        })
        .map(drop)
}

fn discard_edits(file: &File) {
    file.discard_staged_edits().unwrap();
}

fn discard_edits_on_another_thread(file: &File) {
    thread::scope(|scope| scope.spawn(|| discard_edits(file)).join().unwrap());
}

fn reject_commit(file: &File) {
    file.root().delete("missing").unwrap();
    assertion::path_not_found(file.commit().unwrap_err(), "missing");
}

fn delete_objects(file: &File) {
    file.root().delete("results").unwrap();
    file.root().delete("values").unwrap();
}

fn delete_objects_and_commit(file: &File) {
    delete_objects(file);
    file.commit().unwrap();
}

fn recreate_objects_and_commit(file: &File) {
    delete_objects(file);
    Creations::create(file);
    file.commit().unwrap();
}

fn exchange_object_kinds_and_commit(file: &File) {
    delete_objects(file);
    file.root().create_group("values").unwrap();
    create_dataset_at(file, "results", &[7, 8]);
    file.commit().unwrap();
}

fn delete_object(file: &File) {
    file.root().delete("outer/object").unwrap();
}

fn delete_outer(file: &File) {
    file.root().delete("outer").unwrap();
}

fn create_dataset_at(file: &File, path: &str, values: &[i32]) -> Dataset {
    file.root()
        .create_dataset(path, |builder| {
            builder
                .with_data(values)
                .with_chunks(&[2])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Dataset,
    Group,
}

#[derive(Clone)]
enum Handle {
    Dataset(Dataset),
    Group(Group),
}

impl Handle {
    fn create(file: &File, path: &str, kind: Kind) -> Self {
        match kind {
            Kind::Dataset => Self::Dataset(create_dataset_at(file, path, &[7, 8])),
            Kind::Group => Self::Group(file.root().create_group(path).unwrap()),
        }
    }

    fn open(file: &File, path: &str, kind: Kind) -> Self {
        match kind {
            Kind::Dataset => Self::Dataset(file.dataset(path).unwrap()),
            Kind::Group => Self::Group(file.group(path).unwrap()),
        }
    }

    fn edit(&mut self, value: i32) -> Result<(), Error> {
        match self {
            Self::Dataset(dataset) => dataset.append_staged(|builder| {
                builder.append(&[value]);
            }),
            Self::Group(group) => group.set_attr("label", AttrValue::I32(value)),
        }
    }

    fn kind(&self) -> Kind {
        match self {
            Self::Dataset(_) => Kind::Dataset,
            Self::Group(_) => Kind::Group,
        }
    }

    fn read(&self) -> Result<(), Error> {
        match self {
            Self::Dataset(dataset) => dataset.shape().map(drop),
            Self::Group(group) => group.attrs().map(drop),
        }
    }

    fn assert_contents(&self, values: &[i32], label: Option<i32>) {
        match self {
            Self::Dataset(dataset) => assert_eq!(dataset.read::<i32>().unwrap(), values),
            Self::Group(group) => assert_eq!(
                test_util_hdf5::attr::attrs_map(group.attrs().unwrap()),
                BTreeMap::from_iter(label.map(|value| ("label".to_owned(), AttrValue::I32(value))))
            ),
        }
    }
}

struct Creations {
    results: Group,
    nested: Group,
    values: Dataset,
}

impl Creations {
    fn replace_stored_objects(file: &File) -> Self {
        delete_objects(file);
        Self::create(file)
    }

    fn create(file: &File) -> Self {
        let results = file.root().create_group("results").unwrap();
        Self {
            nested: results.create_group("nested").unwrap(),
            results,
            values: create_dataset_at(file, "values", &[7, 8]),
        }
    }
}

struct Fixture {
    path: PathBuf,
    _directory: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("file.h5");
        let mut builder = FileBuilder::new();
        builder.create_group_with("results", |group| {
            group.create_dataset("stored").with_data(&[1]);
        });
        builder
            .create_dataset("values")
            .with_data(&[1, 2])
            .with_chunks(&[2])
            .with_maxshape(&[MaxExtent::unlimited()]);
        builder.write(&path).unwrap();
        Self {
            path,
            _directory: directory,
        }
    }

    fn open(&self) -> File {
        File::open_rw_with_options(
            &self.path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .unwrap()
    }

    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.path).unwrap()
    }
}

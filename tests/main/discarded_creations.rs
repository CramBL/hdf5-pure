use std::path::PathBuf;
use std::thread;

use hdf5_pure::{
    AttrValue, Dataset, Error, File, FileAccessProperties, FileBuilder, FileLocking, Group,
    MaxExtent,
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
        create_values(&file, &[5]);
    })
    .unwrap_err();
    assertion::edit_unsupported(
        error,
        "a dataset is staged at this path in the same commit, so an append through a handle onto \
         the object the file holds there could only grow the object being replaced\n\
         HINT: append through the handle that staged the creation, or commit first",
    );

    file.commit().unwrap();
    assert_eq!(file.dataset("values").unwrap().read::<i32>().unwrap(), [5]);
}

#[test]
fn append_staged_is_rejected_if_its_closure_replaces_the_creation_with_a_group() {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);

    let error = append_staged(&mut created, &|| {
        file.root().delete("values").unwrap();
        file.root().create_group("values").unwrap();
    })
    .unwrap_err();
    assertion::creation_discarded(error, "values");

    file.commit().unwrap();
    assert!(file.group("values").unwrap().datasets().unwrap().is_empty());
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
fn an_edit_is_rejected_after_the_creation_is_deleted_and_the_deletion_committed(
    #[case] edit: fn(&mut Creations) -> Result<(), Error>,
    #[case] discarded: &str,
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut created = Creations::replace_stored_objects(&file);
    delete_objects_and_commit(&file);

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

fn create_values(file: &File, values: &[i32]) -> Dataset {
    file.root()
        .create_dataset("values", |builder| {
            builder
                .with_data(values)
                .with_chunks(&[2])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap()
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
            values: create_values(file, &[7, 8]),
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
        builder
            .create_group_with("results", |group| {
                group.create_dataset("stored").with_data(&[1]);
                Ok(())
            })
            .unwrap();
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

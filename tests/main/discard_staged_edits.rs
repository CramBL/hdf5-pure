use std::path::{Path, PathBuf};

use hdf5_pure::{
    AttrValue, Error, File, FileAccessProperties, FileBuilder, FileLocking, MaxExtent,
};
use rstest::rstest;
use tempfile::TempDir;
use test_util_hdf5::assertion;

#[rstest]
#[case::attribute_and_overwrite(
    |file: &File| {
        let mut values = file.dataset("values").unwrap();
        values.write(&[4.0, 5.0, 6.0]).unwrap();
        values.set_attr("updated_at", AttrValue::I64(1)).unwrap();
    },
    |error| assertion::edit_unsupported(
        error,
        "the same dataset is edited more than once in one commit (an attribute edit plus another edit); use separate commits",
    )
)]
#[case::repeated_overwrite(
    |file: &File| {
        let mut values = file.dataset("values").unwrap();
        values.write(&[4.0, 5.0, 6.0]).unwrap();
        values.write(&[7.0, 8.0, 9.0]).unwrap();
    },
    |error| assertion::edit_unsupported(
        error,
        "the same dataset is overwritten twice in one commit; use separate commits",
    )
)]
#[case::missing_deletion_target(
    |file: &File| file.root().delete("missing").unwrap(),
    |error| assertion::path_not_found(error, "missing")
)]
#[case::stored_shape_mismatch(
    |file: &File| file
        .dataset("values")
        .unwrap()
        .write_staged(|builder| {
            builder.with_f64_data(&[4.0, 5.0]);
        })
        .unwrap(),
    |error| assertion::edit_unsupported(
        error,
        "write_dataset shape does not match the on-disk dataset (overwrite, not reshape)",
    )
)]
fn unrelated_edits_commit_after_a_rejected_commit(
    #[case] stage: fn(&File),
    #[case] assert_rejection: fn(Error),
) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let before = fixture.bytes();
    let free = file.reusable_free_sections().unwrap();
    file.root().create_group("rejected").unwrap();
    stage(&file);

    assert_rejection(file.commit().unwrap_err());
    assert!(!file.has_staged_edits());
    assert_eq!(fixture.bytes(), before);
    assert_eq!(file.reusable_free_sections().unwrap(), free);

    file.root().create_group("unrelated").unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    fixture.assert_original_contents_and_groups(&["group", "unrelated"]);
}

#[rstest]
#[case::rejected_commit(reject_commit)]
fn handles_to_discarded_creations_stay_withdrawn(#[case] discard: fn(&File)) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let root = file.root();
    let mut created = root
        .create_dataset("created", |builder| {
            builder.with_i32_data(&[1]);
        })
        .unwrap();
    let looked_up = file.dataset("created").unwrap();
    let group = root.create_group("created_group").unwrap();
    root.delete("values").unwrap();
    let mut replacement = root
        .create_dataset("values", |builder| {
            builder.with_i32_data(&[9]);
        })
        .unwrap();

    discard(&file);
    assert_withdrawn(created.shape().unwrap_err(), "created");
    assert_withdrawn(created.write(&[2]).unwrap_err(), "created");
    assert_withdrawn(group.create_group("child").unwrap_err(), "created_group");
    assert_withdrawn(
        replacement
            .set_attr("label", AttrValue::I64(1))
            .unwrap_err(),
        "values",
    );
    assert!(!file.has_staged_edits());

    let recreated = root
        .create_dataset("created", |builder| {
            builder.with_i32_data(&[3, 4]);
        })
        .unwrap();
    assert_eq!(recreated.shape().unwrap(), [2]);
    assert_withdrawn(created.shape().unwrap_err(), "created");
    file.commit().unwrap();
    assert_eq!(recreated.read_i32().unwrap(), [3, 4]);
    assert_withdrawn(created.read_i32().unwrap_err(), "created");
    assert_withdrawn(looked_up.read_i32().unwrap_err(), "created");
    assert_withdrawn(group.attrs().unwrap_err(), "created_group");
    assert_withdrawn(replacement.read_f64().unwrap_err(), "values");
}

#[rstest]
#[case::rejected_commit(reject_commit)]
fn handles_to_stored_objects_read_the_file_after_a_discard(#[case] discard: fn(&File)) {
    let fixture = Fixture::new();
    let file = fixture.open();
    let mut values = file.dataset("values").unwrap();
    let group = file.group("group").unwrap();
    values.write(&[4.0, 5.0, 6.0]).unwrap();
    group.set_attr("label", AttrValue::I64(1)).unwrap();

    discard(&file);
    assert_eq!(values.read_f64().unwrap(), VALUES);
    assert!(group.attrs().unwrap().is_empty());

    values.write(&[7.0, 8.0, 9.0]).unwrap();
    file.commit().unwrap();
    assert_eq!(values.read_f64().unwrap(), [7.0, 8.0, 9.0]);
}

#[test]
fn closing_with_a_rejected_batch_discards_it_and_keeps_the_file_open() {
    let fixture = Fixture::new();
    let file = fixture.open();
    let before = fixture.bytes();
    let remaining = file.clone();
    file.root().create_group("rejected").unwrap();
    file.root().delete("missing").unwrap();

    assertion::path_not_found(file.close().unwrap_err(), "missing");
    assert!(!remaining.has_staged_edits());
    assert_eq!(fixture.bytes(), before);
    remaining.close().unwrap();
    fixture.assert_original_contents_and_groups(&["group"]);
}

struct Fixture {
    path: PathBuf,
    _directory: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("file.h5");
        write_original(&path);
        Self {
            path,
            _directory: directory,
        }
    }

    fn open(&self) -> File {
        let file = File::open_rw_with_options(
            &self.path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .unwrap();
        file.root().delete("removed").unwrap();
        file.commit().unwrap();
        assert!(!file.reusable_free_sections().unwrap().sections().is_empty());
        file
    }

    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.path).unwrap()
    }

    fn assert_original_contents_and_groups(&self, groups: &[&str]) {
        let file = File::open(&self.path).unwrap();
        let mut stored = file.root().groups().unwrap();
        stored.sort();
        assert_eq!(stored, groups);
        let mut datasets = file.root().datasets().unwrap();
        datasets.sort();
        assert_eq!(datasets, ["log", "values"]);
        assert!(file.root().attrs().unwrap().is_empty());
        let values = file.dataset("values").unwrap();
        assert_eq!(values.read_f64().unwrap(), VALUES);
        assert!(values.attrs().unwrap().is_empty());
        assert_eq!(
            file.dataset("log").unwrap().read_i32().unwrap(),
            [1, 2, 3, 4]
        );
    }
}

fn write_original(path: &Path) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_f64_data(&VALUES);
    builder
        .create_dataset("log")
        .with_i32_data(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.create_dataset("removed").with_i32_data(&[0; 1_024]);
    let group = builder.create_group("group").finish();
    builder.add_group(group);
    builder.write(path).unwrap();
}

fn reject_commit(file: &File) {
    file.root().delete("missing").unwrap();
    assertion::path_not_found(file.commit().unwrap_err(), "missing");
}

fn assert_withdrawn(error: Error, expected: &str) {
    let Error::StagingWithdrawn(path) = &error else {
        panic!("expected StagingWithdrawn, got {error:?}");
    };
    assert_eq!(path, expected);
}

const VALUES: [f64; 3] = [1.0, 2.0, 3.0];

//! Object paths through the public entry points: every spelling of one path, a path relative to a
//! group, an absolute path from either, and the path each error reports the object by.
//!
//! `crates/crosscheck/tests/main/object_path.rs` runs the same spellings through the C library, which
//! is the oracle for the grammar.

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::{Dataset, Error, File, FileBuilder, FormatError, Group, Object, StagedGroup};
use rstest::rstest;

use test_util::fuzz;

#[test]
fn chunked_path_references_resolve() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[7]);
    builder
        .create_dataset("refs")
        .with_path_references(&["target"])
        .with_chunks(&[1]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let references = file.dataset("refs").unwrap();
    let objects = references.dereference().unwrap();
    let Object::Dataset(target) = &objects[0] else {
        panic!("expected a dataset target, got {:?}", objects[0]);
    };
    assert_eq!(target.read::<i32>().unwrap(), [7]);
}

/// Returns a file holding `/b`, `/a/b`, `/a/mytype` and `/a/inner`, where `/b` reads 2 and `/a/b`
/// reads 1, so that a path resolved from the root and the same path resolved from `a` reach
/// different data.
fn nested_file() -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.create_dataset("b").with_data::<i32>(&[2]);
    let mut a = builder.create_group("a");
    a.create_dataset("b").with_data::<i32>(&[1]);
    a.commit_datatype("mytype", Datatype::i32());
    let inner = a.create_group("inner");
    a.add_group(inner.finish());
    builder.add_group(a.finish());
    builder.finish().unwrap()
}

/// The two entry points that resolve a path from the root: `File::dataset`, and `Group::dataset`
/// on the root group, which agree on what a path identifies and on what an error reports.
#[derive(Clone, Copy, Debug)]
enum EntryPoint {
    File,
    Root,
}

impl EntryPoint {
    fn dataset(self, file: &File, path: &str) -> Result<Dataset, Error> {
        match self {
            EntryPoint::File => file.dataset(path),
            EntryPoint::Root => file.root().dataset(path),
        }
    }
}

#[rstest]
#[case::relative("a/b")]
#[case::absolute("/a/b")]
#[case::trailing_separator("a/b/")]
#[case::absolute_trailing_separator("/a/b/")]
#[case::repeated_separator("a//b")]
#[case::repeated_separators("///a///b///")]
#[case::leading_dot("./a/b")]
#[case::interior_dot("a/./b")]
#[case::trailing_dot("a/b/.")]
fn every_spelling_of_a_path_names_one_dataset(
    #[case] spelling: &str,
    #[values(EntryPoint::File, EntryPoint::Root)] entry: EntryPoint,
) {
    let file = File::from_bytes(nested_file()).unwrap();
    assert_eq!(
        entry
            .dataset(&file, spelling)
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![1]
    );
}

#[test]
fn a_group_resolves_every_kind_of_object_below_it() {
    let file = File::from_bytes(nested_file()).unwrap();
    let root = file.root();

    assert_eq!(root.dataset("a/b").unwrap().read::<i32>().unwrap(), vec![1]);
    assert_eq!(
        root.group("a/inner").unwrap().groups().unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(root.named_datatype("a/mytype").unwrap(), Datatype::i32());
    assert_eq!(root.named_datatype_references("a/mytype").unwrap(), 1);
}

#[rstest]
#[case::relative("b")]
#[case::leading_dot("./b")]
#[case::trailing_separator("b/")]
fn a_subgroup_resolves_a_path_relative_to_itself(#[case] spelling: &str) {
    let file = File::from_bytes(nested_file()).unwrap();
    let a = file.group("a").unwrap();
    assert_eq!(a.dataset(spelling).unwrap().read::<i32>().unwrap(), vec![1]);
}

#[rstest]
#[case::absolute_sibling("/b", 2)]
#[case::repeated_root_separator("//b", 2)]
#[case::absolute_nested("/a/b", 1)]
#[case::absolute_nested_with_dots("/./a/b/", 1)]
fn an_absolute_path_through_a_subgroup_starts_at_the_root(
    #[case] spelling: &str,
    #[case] value: i32,
) {
    let file = File::from_bytes(nested_file()).unwrap();
    let a = file.group("a").unwrap();
    assert_eq!(
        a.dataset(spelling).unwrap().read::<i32>().unwrap(),
        vec![value]
    );
}

#[test]
fn an_absolute_path_stages_a_creation_at_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("absolute.h5");
    let mut builder = FileBuilder::new();
    let a = builder.create_group("a");
    builder.add_group(a.finish());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let a = file.group("a").unwrap();
    a.create_dataset("/z", |b| {
        b.with_data::<i32>(&[7]);
    })
    .unwrap();
    file.commit().unwrap();

    assert_eq!(file.root().datasets().unwrap(), vec!["z"]);
    assert_eq!(a.datasets().unwrap(), Vec::<String>::new());
    assert_eq!(file.dataset("z").unwrap().read::<i32>().unwrap(), vec![7]);
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::repeated_dots("./.")]
fn a_relative_path_that_spells_no_link_identifies_the_group_it_is_relative_to(
    #[case] spelling: &str,
) {
    let file = File::from_bytes(nested_file()).unwrap();

    let err = file.group("a").unwrap().dataset(spelling).unwrap_err();
    let Error::NotADataset(named) = &err else {
        panic!("expected NotADataset, got {err:?}");
    };
    assert_eq!(named, "a");

    assert_eq!(file.group(spelling).unwrap().datasets().unwrap(), vec!["b"]);
}

#[rstest]
#[case::root_separator("/")]
#[case::repeated_root_separators("//")]
#[case::root_with_dot("/./")]
fn an_absolute_path_that_spells_no_link_identifies_the_root(#[case] spelling: &str) {
    let file = File::from_bytes(nested_file()).unwrap();

    let err = file.group("a").unwrap().dataset(spelling).unwrap_err();
    let Error::NotADataset(named) = &err else {
        panic!("expected NotADataset, got {err:?}");
    };
    assert!(named.is_empty(), "the root is identified by the empty path");

    assert_eq!(
        file.group("a")
            .unwrap()
            .group(spelling)
            .unwrap()
            .datasets()
            .unwrap(),
        vec!["b"]
    );
}

#[rstest]
#[case::missing_at_root("absent", "absent")]
#[case::missing_below_group("a/absent", "a/absent")]
#[case::normalized_missing("/a//absent/", "a/absent")]
fn a_component_that_reaches_nothing_is_named_by_its_path(
    #[case] asked: &str,
    #[case] missing: &str,
    #[values(EntryPoint::File, EntryPoint::Root)] entry: EntryPoint,
) {
    let file = File::from_bytes(nested_file()).unwrap();
    let err = entry.dataset(&file, asked).unwrap_err();
    let Error::Format(FormatError::PathNotFound(named)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(named, missing);
}

#[rstest]
#[case::dataset_at_root("b/deeper", "b")]
#[case::nested_dataset("a/b/deeper", "a/b")]
#[case::committed_datatype("a/mytype/deeper", "a/mytype")]
fn an_object_that_stopped_a_walk_is_named_by_its_path(
    #[case] asked: &str,
    #[case] stopper: &str,
    #[values(EntryPoint::File, EntryPoint::Root)] entry: EntryPoint,
) {
    let file = File::from_bytes(nested_file()).unwrap();
    let err = entry.dataset(&file, asked).unwrap_err();
    let Error::NotAGroup(named) = &err else {
        panic!("expected NotAGroup, got {err:?}");
    };
    assert_eq!(named, stopper);
}

#[test]
fn a_subgroup_names_the_object_that_stopped_its_walk_from_the_root() {
    let file = File::from_bytes(nested_file()).unwrap();
    let err = file.group("a").unwrap().dataset("b/deeper").unwrap_err();
    let Error::NotAGroup(named) = &err else {
        panic!("expected NotAGroup, got {err:?}");
    };
    assert_eq!(named, "a/b");
}

#[test]
fn a_group_created_at_a_path_is_found_at_that_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("created.h5");
    let mut builder = FileBuilder::new();
    let x = builder.create_group("x");
    builder.add_group(x.finish());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    root.create_group("x/y").unwrap();
    file.commit().unwrap();
    assert_eq!(
        root.group("x/y").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );

    root.create_dataset("x//y/./z", |b| {
        b.with_data::<i32>(&[7]);
    })
    .unwrap();
    file.commit().unwrap();
    assert_eq!(
        root.dataset("x/y/z").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    assert_eq!(
        file.dataset("/x/y/z/").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
}

#[test]
fn a_group_rejected_as_a_dataset_is_reported_the_same_way_before_and_after_a_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    root.create_group("g").unwrap();

    let staged = file.dataset("/g/").unwrap_err();
    let Error::NotADataset(named) = &staged else {
        panic!("expected NotADataset, got {staged:?}");
    };
    assert_eq!(named, "g");

    file.commit().unwrap();
    let written = file.dataset("/g/").unwrap_err();
    let Error::NotADataset(named) = &written else {
        panic!("expected NotADataset, got {written:?}");
    };
    assert_eq!(named, "g");
}

/// The fixture's one link has an empty name, which no path spells.
#[test]
fn a_link_whose_name_is_no_path_component_is_listed_and_not_opened() {
    let bytes = fuzz::fixture_with_recorded_extent("oom_chunked_string_huge_elem.h5");
    let file = File::from_bytes(bytes).unwrap();
    let root = file.root();

    assert_eq!(root.datasets().unwrap(), vec![""]);

    let err = root.dataset("").unwrap_err();
    let Error::NotADataset(named) = &err else {
        panic!("expected NotADataset, got {err:?}");
    };
    assert!(
        named.is_empty(),
        "the empty path names the root, got {named:?}"
    );

    let (name, dataset) = root.iter_datasets().unwrap().next().unwrap();
    assert_eq!(name, "");
    assert_eq!(dataset.shape().unwrap(), vec![50]);
}

/// The three writes a group stages for a child identified by path.
#[derive(Clone, Copy, Debug)]
enum StagedWrite {
    CreateDataset,
    CreateGroup,
    Delete,
}

impl StagedWrite {
    fn stage(self, group: &Group, path: &str) -> Result<(), Error> {
        match self {
            StagedWrite::CreateDataset => group
                .create_dataset(path, |b| {
                    b.with_data::<i32>(&[1]);
                })
                .map(|_| ()),
            StagedWrite::CreateGroup => group.create_group(path).map(|_| ()),
            StagedWrite::Delete => group.delete(path),
        }
    }
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::repeated_dots("./.")]
#[case::root_separator("/")]
#[case::repeated_root_separators("//")]
#[case::root_with_dot("/./")]
fn staged_group_rejects_paths_without_a_link_name_and_rolls_back_earlier_edits(
    #[case] spelling: &str,
    #[values(
        StagedGroupCreation::Group,
        StagedGroupCreation::GroupWith,
        StagedGroupCreation::Dataset
    )]
    creation: StagedGroupCreation,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_group_linkless.h5");
    let mut builder = FileBuilder::new();
    let mut a = builder.create_group("a");
    a.create_dataset("d").with_data::<i32>(&[1]);
    builder.add_group(a.finish());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let expected = file.root().create_group(spelling).unwrap_err();
    let Error::EditUnsupported(expected_reason) = expected else {
        panic!("expected EditUnsupported from Group::create_group, got {expected:?}");
    };
    assert_eq!(
        expected_reason,
        "a write needs a link name, and this path holds none"
    );

    let mut nested_called = false;
    let err = file
        .root()
        .create_group_with("g", |group| {
            group.set_attr("label", AttrValue::String(String::from("discarded")));
            group.create_group("earlier_group");
            group.create_dataset("earlier_dataset", |builder| {
                builder.with_data::<i32>(&[9]);
            });
            creation.stage(group, spelling, &mut nested_called);
        })
        .unwrap_err();
    assert!(!nested_called);
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(reason, expected_reason);
    assert!(!file.has_staged_edits());

    let nested_err = file
        .root()
        .create_group_with("outer", |outer| {
            outer.set_attr("k", AttrValue::I64(1));
            outer.create_group_with("inner", |inner| {
                creation.stage(inner, spelling, &mut nested_called);
            });
        })
        .unwrap_err();
    assert!(!nested_called);
    let Error::EditUnsupported(nested_reason) = nested_err else {
        panic!("expected EditUnsupported for nested StagedGroup, got {nested_err:?}");
    };
    assert_eq!(nested_reason, expected_reason);
    assert!(!file.has_staged_edits());

    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().groups().unwrap(), vec!["a"]);
    assert_eq!(reopened.root().datasets().unwrap(), Vec::<String>::new());
    assert!(reopened.root().attrs().unwrap().is_empty());
    assert_eq!(reopened.group("a").unwrap().datasets().unwrap(), vec!["d"]);
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum StagedGroupCreation {
    Dataset,
    Group,
    GroupWith,
}

impl StagedGroupCreation {
    fn stage(self, group: &mut StagedGroup<'_>, path: &str, called: &mut bool) {
        match self {
            Self::Dataset => {
                group.create_dataset(path, |builder| {
                    *called = true;
                    builder.with_data::<i32>(&[1]);
                });
            }
            Self::Group => {
                group.create_group(path);
            }
            Self::GroupWith => {
                group.create_group_with(path, |_| {
                    *called = true;
                });
            }
        }
    }
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::repeated_dots("./.")]
fn a_path_that_spells_no_link_is_no_target_for_a_write(
    #[case] spelling: &str,
    #[values(
        StagedWrite::CreateDataset,
        StagedWrite::CreateGroup,
        StagedWrite::Delete
    )]
    write: StagedWrite,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("write.h5");
    let mut builder = FileBuilder::new();
    let mut a = builder.create_group("a");
    a.create_dataset("d").with_data::<i32>(&[1]);
    builder.add_group(a.finish());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let a = file.group("a").unwrap();

    let err = write.stage(&a, spelling).unwrap_err();
    let Error::EditUnsupported(reason) = &err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(
        *reason,
        "a write needs a link name, and this path holds none"
    );

    file.commit().unwrap();
    assert_eq!(file.root().groups().unwrap(), vec!["a"]);
    assert_eq!(a.datasets().unwrap(), vec!["d"]);
}

/// Four of the builder entry points that take a name: a dataset, a group and a committed
/// datatype in the root group, and a dataset in a group.
#[derive(Clone, Copy, Debug)]
enum BuilderEntryPoint {
    CommittedDatatype,
    GroupDataset,
    RootDataset,
    RootGroup,
}

impl BuilderEntryPoint {
    /// Returns the bytes of a file holding this object under `name`, or what the write reports
    /// for it.
    fn build(self, name: &str) -> Result<Vec<u8>, Error> {
        let mut builder = FileBuilder::new();
        match self {
            BuilderEntryPoint::CommittedDatatype => {
                builder.commit_datatype(name, Datatype::i32());
            }
            BuilderEntryPoint::GroupDataset => {
                let mut group = builder.create_group("g");
                group.create_dataset(name).with_data::<i32>(&[1]);
                builder.add_group(group.finish());
            }
            BuilderEntryPoint::RootDataset => {
                builder.create_dataset(name).with_data::<i32>(&[1]);
            }
            BuilderEntryPoint::RootGroup => {
                let group = builder.create_group(name);
                builder.add_group(group.finish());
            }
        }
        builder.finish()
    }
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::root_separator("/")]
#[case::nested_path("a/b")]
#[case::absolute_path("/a")]
fn a_builder_name_that_is_not_a_link_name_is_rejected_by_the_write(
    #[case] name: &str,
    #[values(
        BuilderEntryPoint::CommittedDatatype,
        BuilderEntryPoint::GroupDataset,
        BuilderEntryPoint::RootDataset,
        BuilderEntryPoint::RootGroup
    )]
    entry: BuilderEntryPoint,
) {
    let err = entry.build(name).unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(rejected)) = &err else {
        panic!("expected InvalidLinkName, got {err:?}");
    };
    assert_eq!(rejected, name);
}

/// `..` is one component like any other, and so is a name holding a space.
#[rstest]
#[case::simple("d")]
#[case::literal_parent("..")]
#[case::whitespace("a b")]
fn a_builder_name_that_is_one_link_name_is_written(#[case] name: &str) {
    let mut builder = FileBuilder::new();
    builder.create_dataset(name).with_data::<i32>(&[7]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    assert_eq!(file.root().datasets().unwrap(), vec![name]);
    assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), vec![7]);
}

#[rstest]
#[case::relative("a/b")]
#[case::absolute("/a/b")]
#[case::repeated_and_trailing_separators("a//b/")]
#[case::leading_and_interior_dots("./a/./b")]
fn every_spelling_of_a_reference_target_names_one_object(#[case] spelling: &str) {
    let mut builder = FileBuilder::new();
    let mut a = builder.create_group("a");
    a.create_dataset("b").with_data::<i32>(&[1]);
    builder.add_group(a.finish());
    builder
        .create_dataset("refs")
        .with_path_references(&[spelling]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let objects = file.dataset("refs").unwrap().dereference().unwrap();
    let [Object::Dataset(target)] = &objects[..] else {
        panic!("expected one referenced dataset, got {objects:?}");
    };
    assert_eq!(target.read::<i32>().unwrap(), vec![1]);
}

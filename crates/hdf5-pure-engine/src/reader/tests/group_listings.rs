use std::path::Path;

use super::*;
use crate::reader::session_observer;
use crate::reader::test_util as reader_test_util;

#[rstest]
#[case::datasets(Listing::Datasets, &["new dataset"])]
#[case::groups(Listing::Groups, &["new group"])]
#[case::iter_datasets(Listing::IterDatasets, &["new dataset"])]
#[case::iter_groups(Listing::IterGroups, &["new group"])]
#[case::named_datatypes(Listing::NamedDatatypes, &[])]
fn a_group_listing_returns_the_members_committed_before_its_only_session_acquisition(
    #[case] listing: Listing,
    #[case] expected: &[&str],
    #[values(LinkPhaseChange::default(), LinkPhaseChange::AlwaysDense)] storage: LinkPhaseChange,
) {
    let path = temp::temp_path("edited-group.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group_with("group", |group| {
            group.with_link_phase_change(storage);
            group.commit_datatype("type", Datatype::i32());
            group.create_dataset("dataset").with_data(&[1i32]);
            group.create_group_with("subgroup", |_| Ok(()))
        })
        .unwrap();
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = file.group("group").unwrap();

    let editor = file.clone();
    let (names, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                replace_group(&editor);
                reuse_released_storage(&editor);
            }
        },
        || listing.names(&group),
    );
    assert_eq!(names.unwrap(), expected);
    assert_eq!(acquisitions, 1);
}

#[test]
fn a_dataset_iterator_yields_handles_that_follow_commits_made_in_the_loop() {
    let path = temp::temp_path("edited-datasets.h5");
    let mut builder = FileBuilder::new();
    for (name, value) in [("kept", 1i32), ("replaced", 2), ("deleted", 3)] {
        builder.create_dataset(name).with_data(&[value]);
    }
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    let mut members = Vec::new();
    for (name, dataset) in root.iter_datasets().unwrap() {
        if name == "kept" {
            root.delete("replaced").unwrap();
            root.delete("deleted").unwrap();
            root.create_dataset("replaced", |builder| {
                builder.with_data(&[20i32]);
            })
            .unwrap();
            file.commit().unwrap();
            reuse_released_storage(&file);
        }
        members.push((name, dataset.read::<i32>()));
    }
    let [(kept, first), (replaced, second), (deleted, third)] = members.try_into().unwrap();
    assert_eq!((kept.as_str(), first.unwrap()), ("kept", vec![1]));
    assert_eq!((replaced.as_str(), second.unwrap()), ("replaced", vec![20]));
    assert_eq!(deleted, "deleted");
    reader_test_util::assert_path_not_found(&third.unwrap_err(), "deleted");
}

#[test]
fn a_group_iterator_yields_handles_that_follow_commits_made_in_the_loop() {
    let path = temp::temp_path("edited-groups.h5");
    let mut builder = FileBuilder::new();
    for name in ["kept", "replaced", "deleted"] {
        builder
            .create_group_with(name, |group| {
                group.create_dataset("original").with_data(&[1i32]);
                Ok(())
            })
            .unwrap();
    }
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    let mut members = Vec::new();
    for (name, group) in root.iter_groups().unwrap() {
        if name == "kept" {
            root.delete("replaced").unwrap();
            root.delete("deleted").unwrap();
            root.create_group_with("replaced", |group| {
                group.create_dataset("new", |builder| {
                    builder.with_data(&[2i32]);
                });
            })
            .unwrap();
            file.commit().unwrap();
            reuse_released_storage(&file);
        }
        members.push((name, group.datasets()));
    }
    let [(kept, first), (replaced, second), (deleted, third)] = members.try_into().unwrap();
    assert_eq!(
        (kept.as_str(), first.unwrap()),
        ("kept", vec!["original".into()])
    );
    assert_eq!(
        (replaced.as_str(), second.unwrap()),
        ("replaced", vec!["new".into()])
    );
    assert_eq!(deleted, "deleted");
    reader_test_util::assert_path_not_found(&third.unwrap_err(), "deleted");
}

#[rstest]
#[case::datasets(Listing::Datasets, &["group", "type"])]
#[case::groups(Listing::Groups, &["dataset", "added"])]
#[case::iter_datasets(Listing::IterDatasets, &["group", "type"])]
#[case::iter_groups(Listing::IterGroups, &["dataset", "added"])]
#[case::named_datatypes(Listing::NamedDatatypes, &["type"])]
fn only_dataset_and_group_listings_apply_staged_replacements_of_another_class(
    #[case] listing: Listing,
    #[case] expected: &[&str],
) {
    let path = temp::temp_path("staged-replacements.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("dataset").with_data(&[1i32]);
    builder.create_group_with("group", |_| Ok(())).unwrap();
    builder.commit_datatype("type", Datatype::i32());
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    for name in ["dataset", "group", "type"] {
        root.delete(name).unwrap();
    }
    root.create_group("dataset").unwrap();
    for name in ["group", "type"] {
        root.create_dataset(name, |builder| {
            builder.with_data(&[1i32]);
        })
        .unwrap();
    }
    root.create_group("added").unwrap();
    assert_eq!(listing.names(&root).unwrap(), expected);
}

#[rstest]
#[case::datasets(Listing::Datasets, &["dataset"])]
#[case::groups(Listing::Groups, &["group"])]
#[case::iter_datasets(Listing::IterDatasets, &["dataset"])]
#[case::iter_groups(Listing::IterGroups, &["group"])]
fn a_listing_of_a_staged_group_returns_its_staged_members(
    #[case] listing: Listing,
    #[case] expected: &[&str],
) {
    let path = temp::temp_path("staged-group.h5");
    let file = open_with_staged_group(&path);
    let group = file.group("staged").unwrap();
    assert_eq!(listing.names(&group).unwrap(), expected);
}

#[test]
fn a_named_datatype_listing_of_a_staged_group_returns_not_committed() {
    let path = temp::temp_path("staged-group-datatypes.h5");
    let file = open_with_staged_group(&path);
    let err = file.group("staged").unwrap().named_datatypes().unwrap_err();
    let Error::NotCommitted(group_path) = &err else {
        panic!("expected NotCommitted, got {err:?}");
    };
    assert_eq!(group_path, "staged");
}

#[rstest]
#[case::datasets(Listing::Datasets, &["dataset"])]
#[case::groups(Listing::Groups, &["subgroup"])]
#[case::iter_datasets(Listing::IterDatasets, &["dataset"])]
#[case::iter_groups(Listing::IterGroups, &["subgroup"])]
#[case::named_datatypes(Listing::NamedDatatypes, &["type"])]
fn a_listing_of_a_dereferenced_group_returns_its_members(
    #[case] listing: Listing,
    #[case] expected: &[&str],
    #[values(
        kept_metadata::open_bytes,
        kept_metadata::open_streaming,
        kept_metadata::open_editable,
        kept_metadata::open_swmr
    )]
    open: fn(&Path) -> File,
) {
    let path = temp::temp_path("dereferenced-group.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group_with("group", |group| {
            group.create_dataset("dataset").with_data(&[1i32]);
            group.commit_datatype("type", Datatype::i32());
            group.create_group_with("subgroup", |_| Ok(()))
        })
        .unwrap();
    builder
        .create_dataset("references")
        .with_path_references(&["group"]);
    builder.write(&path).unwrap();
    let file = open(&path);
    let objects = file.dataset("references").unwrap().dereference().unwrap();
    let [Object::Group(group)] = objects.as_slice() else {
        panic!("expected one group, got {objects:?}");
    };
    assert_eq!(listing.names(group).unwrap(), expected);
}

#[rstest]
fn a_group_listing_returns_the_error_of_the_first_damaged_child(
    #[values(
        Listing::Datasets,
        Listing::Groups,
        Listing::IterDatasets,
        Listing::IterGroups,
        Listing::NamedDatatypes
    )]
    listing: Listing,
    #[values(
        kept_metadata::open_bytes,
        kept_metadata::open_streaming,
        kept_metadata::open_editable,
        kept_metadata::open_swmr
    )]
    open: fn(&Path) -> File,
) {
    let path = temp::temp_path("damaged-children.h5");
    let mut builder = FileBuilder::new();
    for name in ["intact", "first damaged", "second damaged"] {
        builder.create_dataset(name).with_data(&[1i32]);
    }
    let mut bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    for (name, version) in [("first damaged", 7), ("second damaged", 9)] {
        let address = file.dataset(name).unwrap().header_address().unwrap();
        // Overwrites the first byte of `OHDR`, so the reader parses a version 1 prefix.
        bytes[usize::try_from(address).unwrap()] = version;
    }
    std::fs::write(&path, bytes).unwrap();

    let err = listing.names(&open(&path).root()).unwrap_err();
    let Error::Format(FormatError::InvalidObjectHeaderVersion(version)) = &err else {
        panic!("expected InvalidObjectHeaderVersion, got {err:?}");
    };
    assert_eq!(*version, 7);
}

/// A [`Group`] method that lists or iterates the children of one class.
#[derive(Clone, Copy, Debug)]
pub(super) enum Listing {
    Datasets,
    Groups,
    IterDatasets,
    IterGroups,
    NamedDatatypes,
}

impl Listing {
    pub(super) fn names(self, group: &Group) -> Result<Vec<String>, Error> {
        Ok(match self {
            Self::Datasets => group.datasets()?,
            Self::Groups => group.groups()?,
            Self::IterDatasets => group.iter_datasets()?.map(|(name, _)| name).collect(),
            Self::IterGroups => group.iter_groups()?.map(|(name, _)| name).collect(),
            Self::NamedDatatypes => group.named_datatypes()?,
        })
    }
}

fn replace_group(file: &File) {
    let root = file.root();
    root.delete("group").unwrap();
    root.create_group_with("group", |group| {
        group.create_group("new group");
        group.create_dataset("new dataset", |builder| {
            builder.with_data(&[1i32]);
        });
    })
    .unwrap();
    file.commit().unwrap();
}

fn reuse_released_storage(file: &File) {
    for index in 0..12 {
        file.root().create_group(&format!("other {index}")).unwrap();
    }
    file.commit().unwrap();
}

fn open_with_staged_group(path: &Path) -> File {
    let mut builder = FileBuilder::new();
    builder.create_dataset("stored").with_data(&[1i32]);
    builder.write(path).unwrap();
    let file = File::open_rw(path).unwrap();
    file.root()
        .create_group_with("staged", |group| {
            group.create_group("group");
            group.create_dataset("dataset", |builder| {
                builder.with_data(&[1i32]);
            });
        })
        .unwrap();
    file
}

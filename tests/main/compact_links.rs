use hdf5_pure::{AttrValue, Datatype, Error, FileBuilder, FormatError, GroupBuilder};
use rstest::rstest;
use test_util_hdf5::file_builder;

#[rstest]
#[case::committed_and_committed(DuplicateKind::CommittedAndCommitted)]
#[case::committed_and_dataset(DuplicateKind::CommittedAndDataset)]
#[case::committed_and_group(DuplicateKind::CommittedAndGroup)]
#[case::dataset_and_dataset(DuplicateKind::DatasetAndDataset)]
#[case::dataset_and_group(DuplicateKind::DatasetAndGroup)]
#[case::group_add_and_group_add(DuplicateKind::GroupAddAndGroupAdd)]
#[case::group_add_and_group_with(DuplicateKind::GroupAddAndGroupWith)]
#[case::group_with_and_group_with(DuplicateKind::GroupWithAndGroupWith)]
fn compact_groups_reject_duplicate_link_names(
    #[case] kind: DuplicateKind,
    #[values(false, true)] nested: bool,
    #[values(0, 2)] extra_siblings: usize,
) {
    let duplicate = "dup_λ";
    let mut builder = FileBuilder::new();
    if nested {
        builder
            .create_group_with("parent", |group| {
                for index in 0..extra_siblings {
                    group
                        .create_dataset(&format!("sibling_{index}"))
                        .with_data::<i32>(&[i32::try_from(index).unwrap()]);
                }
                kind.stage_group(group, duplicate);
                Ok(())
            })
            .unwrap();
    } else {
        for index in 0..extra_siblings {
            builder
                .create_dataset(&format!("sibling_{index}"))
                .with_data::<i32>(&[i32::try_from(index).unwrap()]);
        }
        kind.stage_root(&mut builder, duplicate);
    }

    let err = builder.finish().unwrap_err();
    let Error::Format(error) = err else {
        panic!("expected a format error, got {err:?}");
    };
    assert_eq!(error, FormatError::DuplicateLinkName(duplicate.into()));
}

#[test]
fn compact_groups_allow_distinct_link_names_and_attribute_replacement() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr("version", AttrValue::I32(1));
        builder.set_attr("version", AttrValue::I32(2));
        builder.commit_datatype("shared_t", Datatype::i32());
        builder
            .create_dataset("shared_name")
            .with_data::<i32>(&[10]);
        builder
            .create_group_with("nested", |group| {
                group.set_attr("tag", AttrValue::String(String::from("first")));
                group.set_attr("tag", AttrValue::String(String::from("second")));
                group.commit_datatype("shared_t", Datatype::f64());
                group.create_dataset("shared_name").with_data::<i32>(&[20]);
                group.create_group_with("leaf", |_| Ok(()))?;
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(
        file.root().attrs().unwrap().get("version"),
        Some(&AttrValue::I32(2))
    );
    assert_eq!(file.root().datasets().unwrap(), vec!["shared_name"]);
    assert_eq!(file.root().groups().unwrap(), vec!["nested"]);
    assert_eq!(file.root().named_datatypes().unwrap(), vec!["shared_t"]);
    assert_eq!(
        file.dataset("shared_name").unwrap().read::<i32>().unwrap(),
        vec![10]
    );
    assert_eq!(
        file.root().named_datatype("shared_t").unwrap(),
        Datatype::i32()
    );

    let nested = file.group("nested").unwrap();
    assert_eq!(
        nested.attrs().unwrap().get("tag"),
        Some(&AttrValue::String(String::from("second")))
    );
    assert_eq!(nested.datasets().unwrap(), vec!["shared_name"]);
    assert_eq!(nested.groups().unwrap(), vec!["leaf"]);
    assert_eq!(nested.named_datatypes().unwrap(), vec!["shared_t"]);
    assert_eq!(
        nested
            .dataset("shared_name")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![20]
    );
    assert_eq!(nested.named_datatype("shared_t").unwrap(), Datatype::f64());
}

#[derive(Clone, Copy, Debug)]
enum DuplicateKind {
    CommittedAndCommitted,
    CommittedAndDataset,
    CommittedAndGroup,
    DatasetAndDataset,
    DatasetAndGroup,
    GroupAddAndGroupAdd,
    GroupAddAndGroupWith,
    GroupWithAndGroupWith,
}

impl DuplicateKind {
    fn stage_root(self, builder: &mut FileBuilder, name: &str) {
        match self {
            Self::CommittedAndCommitted => {
                builder.commit_datatype(name, Datatype::i32());
                builder.commit_datatype(name, Datatype::f64());
            }
            Self::CommittedAndDataset => {
                builder.commit_datatype(name, Datatype::i32());
                builder.create_dataset(name).with_data::<i32>(&[1]);
            }
            Self::CommittedAndGroup => {
                builder.commit_datatype(name, Datatype::i32());
                builder.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::DatasetAndDataset => {
                builder.create_dataset(name).with_data::<i32>(&[1]);
                builder.create_dataset(name).with_data::<i32>(&[2]);
            }
            Self::DatasetAndGroup => {
                builder.create_dataset(name).with_data::<i32>(&[1]);
                builder.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::GroupAddAndGroupAdd => {
                let first = builder.create_group(name).finish();
                let second = builder.create_group(name).finish();
                builder.add_group(first);
                builder.add_group(second);
            }
            Self::GroupAddAndGroupWith => {
                let first = builder.create_group(name).finish();
                builder.add_group(first);
                builder.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::GroupWithAndGroupWith => {
                builder.create_group_with(name, |_| Ok(())).unwrap();
                builder.create_group_with(name, |_| Ok(())).unwrap();
            }
        }
    }

    fn stage_group(self, group: &mut GroupBuilder, name: &str) {
        match self {
            Self::CommittedAndCommitted => {
                group.commit_datatype(name, Datatype::i32());
                group.commit_datatype(name, Datatype::f64());
            }
            Self::CommittedAndDataset => {
                group.commit_datatype(name, Datatype::i32());
                group.create_dataset(name).with_data::<i32>(&[1]);
            }
            Self::CommittedAndGroup => {
                group.commit_datatype(name, Datatype::i32());
                group.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::DatasetAndDataset => {
                group.create_dataset(name).with_data::<i32>(&[1]);
                group.create_dataset(name).with_data::<i32>(&[2]);
            }
            Self::DatasetAndGroup => {
                group.create_dataset(name).with_data::<i32>(&[1]);
                group.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::GroupAddAndGroupAdd => {
                let first = group.create_group(name).finish();
                let second = group.create_group(name).finish();
                group.add_group(first);
                group.add_group(second);
            }
            Self::GroupAddAndGroupWith => {
                let first = group.create_group(name).finish();
                group.add_group(first);
                group.create_group_with(name, |_| Ok(())).unwrap();
            }
            Self::GroupWithAndGroupWith => {
                group.create_group_with(name, |_| Ok(())).unwrap();
                group.create_group_with(name, |_| Ok(())).unwrap();
            }
        }
    }
}

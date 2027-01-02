use core::panic::AssertUnwindSafe;
use std::panic;

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::GroupBuilder;
use rstest::rstest;

#[test]
fn attaching_groups_retain_their_contents_once() {
    let mut builder = FileBuilder::new();
    let data = vec![1, 2, 3];
    builder.create_group_with("outer", |outer| {
        outer.set_attr("version", AttrValue::I32(7));
        outer.create_dataset("data").with_data::<i32>(&data);
        drop(data);
        outer.create_group_with("inner", |inner| {
            inner.set_attr("scale", AttrValue::F64(0.5));
            inner.create_dataset("values").with_data::<f64>(&[4.0, 5.0]);
        });
    });
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().groups().unwrap(), vec!["outer"]);
    let outer = file.group("outer").unwrap();
    assert_eq!(outer.groups().unwrap(), vec!["inner"]);
    assert_eq!(outer.datasets().unwrap(), vec!["data"]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(outer.attrs().unwrap())["version"],
        AttrValue::I32(7)
    );
    assert_eq!(
        outer.dataset("data").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    let inner = outer.group("inner").unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(inner.attrs().unwrap())["scale"],
        AttrValue::F64(0.5)
    );
    assert_eq!(inner.datasets().unwrap(), vec!["values"]);
    assert_eq!(
        inner.dataset("values").unwrap().read::<f64>().unwrap(),
        [4.0, 5.0]
    );
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::path("a/b")]
#[case::embedded_nul("a\0b")]
fn invalid_names_skip_the_callback_and_fail_at_finish(
    #[case] name: &str,
    #[values(false, true)] nested: bool,
) {
    let mut builder = FileBuilder::new();
    let configure = |_: &mut GroupBuilder| {
        panic!("a rejected name reaches the callback");
    };
    if nested {
        builder.create_group_with("parent", |parent| {
            parent.create_group_with(name, configure);
        });
    } else {
        builder.create_group_with(name, configure);
    }
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::InvalidLinkName(name.into()));
}

#[test]
fn invalid_group_name_fails_in_finish_to_and_write() {
    let mut streamed_builder = FileBuilder::new();
    streamed_builder.create_group_with("a/b", |_| {
        panic!("a rejected name reaches the callback");
    });
    let mut sink = Vec::new();
    let streamed_error = streamed_builder.finish_to(&mut sink).unwrap_err();
    let Error::Format(streamed_error) = streamed_error else {
        panic!("expected a format error, got {streamed_error:?}");
    };
    assert_eq!(streamed_error, FormatError::InvalidLinkName("a/b".into()));
    assert!(sink.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid_group_name.h5");
    let mut file_builder = FileBuilder::new();
    file_builder.create_group_with("parent", |parent| {
        parent.create_group_with("a\0b", |_| {
            panic!("a rejected name reaches the callback");
        });
    });
    let file_error = file_builder.write(&path).unwrap_err();
    let Error::Format(file_error) = file_error else {
        panic!("expected a format error, got {file_error:?}");
    };
    assert_eq!(file_error, FormatError::InvalidLinkName("a\0b".into()));
    assert!(!path.exists());
    dir.close().unwrap();
}

#[rstest]
#[case::literal_parent("..")]
#[case::utf8("測定")]
fn attaching_groups_accept_link_names(#[case] name: &str) {
    let mut builder = FileBuilder::new();
    builder.create_group_with(name, |group| {
        group.create_group_with(name, |_| {});
    });
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().groups().unwrap(), [name]);
    assert_eq!(file.group(name).unwrap().groups().unwrap(), [name]);
}

#[rstest]
#[case::different_link("different")]
#[case::path_shaped_replacement("invalid/name")]
fn replacement_builders_attach_under_the_requested_name(#[case] replacement_name: &str) {
    let mut builder = FileBuilder::new();
    let mut detached_source = FileBuilder::new();
    let detached = detached_source.create_group(replacement_name);
    detached.create_dataset("data").with_data::<i32>(&[42]);
    builder.create_group_with("requested", |group| {
        core::mem::swap(group, detached);
        let mut nested_source = FileBuilder::new();
        group.create_group_with("nested", |nested| {
            core::mem::swap(nested, nested_source.create_group(replacement_name));
            nested.create_dataset("data").with_data::<i32>(&[7]);
        });
    });
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().groups().unwrap(), ["requested"]);
    assert_eq!(
        file.group("requested").unwrap().groups().unwrap(),
        ["nested"]
    );
    assert_eq!(
        file.dataset("requested/data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [42]
    );
    assert_eq!(
        file.dataset("requested/nested/data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [7]
    );
}

#[test]
fn create_group_attaches_chained_and_empty_groups_directly() {
    let mut builder = FileBuilder::new();
    builder.create_group("empty");
    builder
        .create_group("shed")
        .create_dataset("x")
        .with_data::<i32>(&[2]);
    builder
        .create_group("outer")
        .create_group("inner")
        .set_attr("version", AttrValue::I32(1))
        .create_dataset("data")
        .with_data::<i32>(&[42]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let mut root_groups = file.root().groups().unwrap();
    root_groups.sort();
    assert_eq!(root_groups, ["empty", "outer", "shed"]);
    assert!(file.group("empty").unwrap().datasets().unwrap().is_empty());
    assert!(file.group("empty").unwrap().groups().unwrap().is_empty());
    assert_eq!(file.dataset("shed/x").unwrap().read::<i32>().unwrap(), [2]);
    assert_eq!(file.group("outer").unwrap().groups().unwrap(), ["inner"]);
    assert_eq!(
        file.dataset("outer/inner/data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [42]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("outer/inner").unwrap().attrs().unwrap())["version"],
        AttrValue::I32(1)
    );
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::path("a/b")]
#[case::embedded_nul("a\0b")]
fn create_group_defers_invalid_names_until_finish(
    #[case] name: &str,
    #[values(false, true)] nested: bool,
) {
    let mut builder = FileBuilder::new();
    if nested {
        builder.create_group("parent").create_group(name);
    } else {
        builder.create_group(name);
    }
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::InvalidLinkName(name.into()));
}

#[test]
fn create_group_invalid_name_fails_in_finish_to_and_write() {
    let mut streamed_builder = FileBuilder::new();
    streamed_builder.create_group("a/b");
    let mut sink = Vec::new();
    let streamed_error = streamed_builder.finish_to(&mut sink).unwrap_err();
    let Error::Format(streamed_error) = streamed_error else {
        panic!("expected a format error, got {streamed_error:?}");
    };
    assert_eq!(streamed_error, FormatError::InvalidLinkName("a/b".into()));
    assert!(sink.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid_create_group_name.h5");
    let mut file_builder = FileBuilder::new();
    file_builder.create_group("parent").create_group("a\0b");
    let file_error = file_builder.write(&path).unwrap_err();
    let Error::Format(file_error) = file_error else {
        panic!("expected a format error, got {file_error:?}");
    };
    assert_eq!(file_error, FormatError::InvalidLinkName("a\0b".into()));
    assert!(!path.exists());
    dir.close().unwrap();
}

#[test]
fn create_group_rejects_duplicate_link_names_at_finish() {
    let mut root_builder = FileBuilder::new();
    root_builder.create_group("dup");
    root_builder.create_group("dup");
    let error = root_builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::DuplicateLinkName("dup".into()));

    let mut nested_builder = FileBuilder::new();
    let parent = nested_builder.create_group("parent");
    parent.create_group("dup");
    parent.create_dataset("dup").with_data::<i32>(&[1]);
    let error = nested_builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::DuplicateLinkName("dup".into()));
}

#[rstest]
#[case::root(false)]
#[case::nested(true)]
fn callback_panic_leaves_parent_empty(#[case] nested: bool) {
    let mut builder = FileBuilder::new();
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        builder.create_group_with("failed", |group| {
            group.create_dataset("data").with_data::<i32>(&[1]);
            if nested {
                group.create_group_with("child", |_| panic!("callback panic"));
            }
            panic!("callback panic");
        });
    }));
    let error = result.unwrap_err();
    assert_eq!(error.downcast_ref::<&str>(), Some(&"callback panic"));
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().groups().unwrap(), Vec::<String>::new());
}

#[rstest]
#[case::root(false)]
#[case::nested(true)]
fn callback_panic_preserves_existing_parent_siblings(#[case] nested: bool) {
    let mut builder = FileBuilder::new();
    builder.create_group_with("preserved", |_| {});
    let panicking = |group: &mut GroupBuilder| {
        group.set_attr("discarded", AttrValue::I32(1));
        group.create_dataset("discarded").with_data::<i32>(&[2]);
        group.create_group_with("discarded", |_| {});
        panic!("callback panic");
    };
    if nested {
        builder.create_group_with("parent", |parent| {
            let result = panic::catch_unwind(AssertUnwindSafe(|| {
                parent.create_group_with("failed", panicking);
            }));
            assert_eq!(
                result.unwrap_err().downcast_ref::<&str>(),
                Some(&"callback panic")
            );
            parent.create_group_with("retained", |_| {});
        });
    } else {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            builder.create_group_with("failed", panicking);
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"callback panic")
        );
    }
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    if nested {
        assert_eq!(file.root().groups().unwrap(), ["preserved", "parent"]);
        assert_eq!(
            file.group("parent").unwrap().groups().unwrap(),
            ["retained"]
        );
    } else {
        assert_eq!(file.root().groups().unwrap(), ["preserved"]);
    }
}

#[test]
fn create_group_with_chains_with_attributes_committed_datatypes_and_siblings() {
    let mut builder = FileBuilder::new();
    builder
        .commit_datatype("root_i32", Datatype::i32())
        .set_attr("root_plain", AttrValue::I32(1))
        .set_attr_committed("root_shared", AttrValue::I32(2), "root_i32")
        .create_group_with("first", |group| {
            group
                .commit_datatype("group_i32", Datatype::i32())
                .set_attr("group_plain", AttrValue::I32(3))
                .set_attr_committed("group_shared", AttrValue::I32(4), "first/group_i32")
                .create_group_with("leaf_a", |leaf| {
                    leaf.set_attr("tag", AttrValue::I32(5));
                })
                .create_group_with("leaf_b", |leaf| {
                    leaf.set_attr("tag", AttrValue::I32(6));
                });
        })
        .create_group_with("second", |group| {
            group.set_attr("tag", AttrValue::I32(7));
        });

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().named_datatypes().unwrap(), ["root_i32"]);
    assert_eq!(file.root().groups().unwrap(), ["first", "second"]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["root_plain"],
        AttrValue::I32(1)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["root_shared"],
        AttrValue::I32(2)
    );

    let first = file.group("first").unwrap();
    assert_eq!(first.named_datatypes().unwrap(), ["group_i32"]);
    assert_eq!(first.groups().unwrap(), ["leaf_a", "leaf_b"]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(first.attrs().unwrap())["group_plain"],
        AttrValue::I32(3)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(first.attrs().unwrap())["group_shared"],
        AttrValue::I32(4)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(first.group("leaf_a").unwrap().attrs().unwrap())["tag"],
        AttrValue::I32(5)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(first.group("leaf_b").unwrap().attrs().unwrap())["tag"],
        AttrValue::I32(6)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("second").unwrap().attrs().unwrap())["tag"],
        AttrValue::I32(7)
    );
}

#[test]
fn file_and_group_builders_chain_attributes_and_committed_datatypes() {
    let mut builder = FileBuilder::new();
    builder
        .commit_datatype("root_i32", Datatype::i32())
        .set_attr("root_plain", AttrValue::I32(1))
        .set_attr_committed("root_shared", AttrValue::I32(2), "root_i32");
    let group = builder.create_group("group");
    group
        .commit_datatype("group_i32", Datatype::i32())
        .set_attr("group_plain", AttrValue::I32(3))
        .set_attr_committed("group_shared", AttrValue::I32(4), "group/group_i32");

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().named_datatypes().unwrap(), ["root_i32"]);
    let root_attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert_eq!(root_attrs["root_plain"], AttrValue::I32(1));
    assert_eq!(root_attrs["root_shared"], AttrValue::I32(2));

    let group = file.group("group").unwrap();
    assert_eq!(group.named_datatypes().unwrap(), ["group_i32"]);
    let group_attrs = test_util_hdf5::attr::attrs_map(group.attrs().unwrap());
    assert_eq!(group_attrs["group_plain"], AttrValue::I32(3));
    assert_eq!(group_attrs["group_shared"], AttrValue::I32(4));
}

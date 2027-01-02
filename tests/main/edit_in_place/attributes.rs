use hdf5_pure::AttrValue;
use test_util::fractal_heap;
use test_util_hdf5::session::EditFixture;

use super::support;

#[test]
fn add_dataset_with_attributes() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_attrs.h5", support::write_starter);
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("measured", |ds| {
                ds.with_data::<f64>(&[1.0, 2.0]);
                ds.set_attr("count", AttrValue::I64(2));
                ds.set_attr("unit", AttrValue::String("m/s".into()));
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("measured").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0]);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(attrs.get("count"), Some(&AttrValue::I64(2)));
    assert_eq!(attrs.get("unit"), Some(&AttrValue::String("m/s".into())));
}

#[test]
fn create_group_with_attributes() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_group_attrs.h5", support::write_starter);
    fixture.edit(|session| {
        session
            .root()
            .create_group_with("run", |g| {
                g.set_attr("kind", AttrValue::AsciiString("trial".into()));
                g.set_attr("count", AttrValue::I64(2));
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.group("run").unwrap().attrs().unwrap());
    assert_eq!(
        attrs.get("kind"),
        Some(&AttrValue::AsciiString("trial".into()))
    );
    assert_eq!(attrs.get("count"), Some(&AttrValue::I64(2)));
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn edit_existing_group_attributes() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_existing_group_attrs.h5", |b| {
        let g = b.create_group("grp");
        g.set_attr("status", AttrValue::String("old".into()));
        g.set_attr("drop", AttrValue::I64(1));
        g.create_dataset("data").with_data::<i32>(&[5, 6]);
    });

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr("status", AttrValue::String("new".into()))
            .unwrap();
        session
            .group("grp")
            .unwrap()
            .set_attr("added", AttrValue::F64(3.5))
            .unwrap();
        session.group("grp").unwrap().remove_attr("drop").unwrap();
        session
            .root()
            .set_attr("root_tag", AttrValue::U64(9))
            .unwrap();
    });

    let file = fixture.reopen();
    let grp_attrs = test_util_hdf5::attr::attrs_map(file.group("grp").unwrap().attrs().unwrap());
    assert_eq!(
        grp_attrs.get("status"),
        Some(&AttrValue::String("new".into()))
    );
    assert_eq!(grp_attrs.get("added"), Some(&AttrValue::F64(3.5)));
    assert!(!grp_attrs.contains_key("drop"));
    assert_eq!(
        file.group("grp").unwrap().datasets().unwrap(),
        vec!["data".to_owned()]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap()).get("root_tag"),
        Some(&AttrValue::U64(9))
    );
}

#[test]
fn group_attribute_edit_uses_final_compact_count() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_group_attr_final_count.h5", |b| {
        let g = b.create_group("grp");
        for i in 0..8 {
            g.set_attr(&format!("a{i}"), AttrValue::I64(i));
        }
    });

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr("new", AttrValue::I64(99))
            .unwrap();
        session.group("grp").unwrap().remove_attr("a0").unwrap();
    });

    let attrs =
        test_util_hdf5::attr::attrs_map(fixture.reopen().group("grp").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 8);
    assert!(!attrs.contains_key("a0"));
    assert_eq!(attrs.get("new"), Some(&AttrValue::I64(99)));
}

#[test]
fn remove_missing_group_attribute_is_rejected_without_writing() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_missing_group_attr.h5", |b| {
        let g = b.create_group("grp");
        g.set_attr("present", AttrValue::I64(1));
    });
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .group("grp")
            .unwrap()
            .remove_attr("missing")
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(&err, "attribute to remove was not found");
    }

    assert_eq!(fixture.bytes(), before);
}

#[test]
fn add_variable_length_root_attribute_via_edit_session() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_vlen_group_attr.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .set_attr(
                "fields",
                AttrValue::VarLenAsciiCharArray(vec!["a".into(), "b".into()]),
            )
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert_eq!(
        attrs.get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "a".into(),
            "b".into()
        ]))
    );
    // The rest of the file is untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn add_variable_length_group_attribute_then_remove_then_reset_in_one_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_vlen_group_attr_sequence.h5", |b| {
        let g = b.create_group("grp");
        g.set_attr(
            "fields",
            AttrValue::VarLenAsciiCharArray(vec!["old1".into(), "old2".into()]),
        );
    });

    fixture.edit(|session| {
        // Replace the existing variable-length attribute with a fixed-size
        // one, then remove it, then set a fresh variable-length value.
        session
            .group("grp")
            .unwrap()
            .set_attr("fields", AttrValue::I64(1))
            .unwrap();
        session.group("grp").unwrap().remove_attr("fields").unwrap();
        session
            .group("grp")
            .unwrap()
            .set_attr(
                "fields",
                AttrValue::VarLenAsciiCharArray(vec!["new1".into(), "new2".into(), "new3".into()]),
            )
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.root().group("grp").unwrap().attrs().unwrap());
    assert_eq!(
        attrs.get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "new1".into(),
            "new2".into(),
            "new3".into()
        ]))
    );
}

#[test]
fn set_variable_length_group_attribute_over_existing_fixed_attribute_in_one_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_vlen_group_attr_over_fixed.h5", |b| {
        let g = b.create_group("grp");
        g.set_attr("fields", AttrValue::I64(42));
    });

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr(
                "fields",
                AttrValue::VarLenAsciiCharArray(vec!["new1".into(), "new2".into()]),
            )
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.root().group("grp").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 1);
    assert_eq!(
        attrs.get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "new1".into(),
            "new2".into()
        ]))
    );
}

// Six fixed-width attributes and two variable-length attributes fill the compact limit.
#[test]
fn add_variable_length_group_attributes_at_budget_boundary_in_one_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_vlen_group_attr_at_budget.h5", |b| {
        let g = b.create_group("grp");
        for i in 0..6i64 {
            g.set_attr(&format!("a{i}"), AttrValue::I64(i));
        }
    });

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr(
                "b0",
                AttrValue::VarLenAsciiCharArray(vec!["x0".into(), "x1".into()]),
            )
            .unwrap();
        session
            .group("grp")
            .unwrap()
            .set_attr(
                "b1",
                AttrValue::VarLenAsciiCharArray(vec!["y0".into(), "y1".into()]),
            )
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.root().group("grp").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 8);
    for i in 0..6i64 {
        assert_eq!(attrs.get(&format!("a{i}")), Some(&AttrValue::I64(i)));
    }
    assert_eq!(
        attrs.get("b0"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "x0".into(),
            "x1".into()
        ]))
    );
    assert_eq!(
        attrs.get("b1"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "y0".into(),
            "y1".into()
        ]))
    );
}

// Six fixed-width attributes and three variable-length attributes exceed the compact limit.
#[test]
fn add_variable_length_group_attributes_over_budget_use_a_heap() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_vlen_group_attr_over_budget.h5", |b| {
        let g = b.create_group("grp");
        for i in 0..6i64 {
            g.set_attr(&format!("a{i}"), AttrValue::I64(i));
        }
    });
    assert!(!fractal_heap::has_fractal_heap(&fixture.bytes()));

    fixture.edit(|session| {
        for i in 0..3 {
            session
                .group("grp")
                .unwrap()
                .set_attr(
                    &format!("b{i}"),
                    AttrValue::VarLenAsciiCharArray(vec![format!("x{i}")]),
                )
                .unwrap();
        }
    });

    assert!(
        fractal_heap::has_fractal_heap(&fixture.bytes()),
        "six fixed plus three variable-length attributes are past the compact budget",
    );
    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.group("grp").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 9);
    for i in 0..6i64 {
        assert_eq!(attrs.get(&format!("a{i}")), Some(&AttrValue::I64(i)));
    }
    for i in 0..3 {
        assert_eq!(
            attrs.get(&format!("b{i}")),
            Some(&AttrValue::VarLenAsciiCharArray(vec![format!("x{i}")])),
            "a variable-length attribute rebuilt into the heap kept its strings",
        );
    }
}

/// A group already storing its attributes in a fractal heap takes an edit by
/// rebuilding that heap, variable-length attributes included (issue #102): the
/// variable-length `Set` path added for issue #105 has to reach the same rebuild
/// the fixed-size one does.
#[test]
fn dense_group_attribute_storage_takes_a_variable_length_edit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_dense_group_attr.h5", |b| {
        let g = b.create_group("grp");
        for i in 0..12 {
            g.set_attr(&format!("a{i}"), AttrValue::I64(i));
        }
    });
    assert!(fractal_heap::has_fractal_heap(&fixture.bytes()));

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr(
                "fields",
                AttrValue::VarLenAsciiCharArray(vec!["a".into(), "b".into()]),
            )
            .unwrap();
    });

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.group("grp").unwrap().attrs().unwrap());
    assert_eq!(attrs.len(), 13);
    assert_eq!(
        attrs.get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "a".into(),
            "b".into()
        ])),
    );
    for i in 0..12 {
        assert_eq!(attrs.get(&format!("a{i}")), Some(&AttrValue::I64(i)));
    }
}

#[test]
fn deleting_group_with_attribute_edit_is_rejected_without_writing() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_delete_group_attr_overlap.h5", |b| {
        let g = b.create_group("grp");
        g.set_attr("tag", AttrValue::I64(1));
    });
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session.root().delete("grp").unwrap();
        session
            .group("grp")
            .unwrap()
            .set_attr("tag", AttrValue::I64(2))
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a deletion overlaps a group-attribute edit in the same commit\nHINT: use separate commits",
        );
    }

    assert_eq!(fixture.bytes(), before);
}

/// A dataset with a variable-length attribute (issue #105) can be added in
/// place: its global heap collection is placed and its placeholder reference
/// patched during commit, alongside the dataset's own fixed-size attributes.
#[test]
fn add_dataset_with_variable_length_attribute_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_dataset_vlen_attr.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("labeled", |ds| {
                ds.with_data::<i32>(&[1, 2, 3]);
                ds.set_attr(
                    "tags",
                    AttrValue::VarLenAsciiCharArray(vec![
                        "one".into(),
                        "two".into(),
                        "three".into(),
                    ]),
                );
                ds.set_attr("scale", AttrValue::F64(2.5));
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("labeled").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), vec![1, 2, 3]);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs.get("tags"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "one".into(),
            "two".into(),
            "three".into()
        ]))
    );
    assert_eq!(attrs.get("scale"), Some(&AttrValue::F64(2.5)));
    // The original, pre-existing dataset is untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

/// A variable-length attribute is patched before the chunked/non-chunked
/// apply branch, so a chunked dataset can carry one too (VL attributes live
/// in the object header, not inside a chunk. Only VL-string *data* is
/// rejected when chunked, not VL attributes).
#[test]
fn add_chunked_dataset_with_variable_length_attribute_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_chunked_vlen_attr.h5",
        support::write_starter,
    );

    let data: Vec<f64> = (0..100).map(|i| f64::from(i) * 0.5).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("chunky_labeled", |b| {
                b.with_data::<f64>(&data).with_chunks(&[25]).set_attr(
                    "tags",
                    AttrValue::VarLenAsciiCharArray(vec!["one".into(), "two".into()]),
                );
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("chunky_labeled").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), data);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(ds.attrs().unwrap()).get("tags"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "one".into(),
            "two".into()
        ]))
    );
}

/// A dataset attribute whose serialized message overflows the object header's
/// 2-byte message-size field cannot be stored compactly, so it goes to a fractal
/// heap, not rejected (issue #102). A `VarLenAsciiCharArray` with enough
/// strings is the practical way to reach that: each element serializes to a
/// fixed-size global-heap reference, so enough of them push the message past
/// `u16::MAX` bytes.
#[test]
fn add_dataset_with_oversized_variable_length_attribute_uses_a_heap() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_oversized_vlen_attr.h5",
        support::write_starter,
    );
    assert!(!fractal_heap::has_fractal_heap(&fixture.bytes()));

    // Each element serializes to a fixed-size 16-byte global-heap reference.
    // 5000 of them (80000 bytes) comfortably overflows the object header's
    // 2-byte (`u16::MAX` = 65535) message-size field.
    let strings: Vec<String> = (0..5000).map(|i| i.to_string()).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("oversized", |b| {
                b.with_data::<i32>(&[1])
                    .set_attr("tags", AttrValue::VarLenAsciiCharArray(strings.clone()));
            })
            .unwrap();
    });

    assert!(
        fractal_heap::has_fractal_heap(&fixture.bytes()),
        "an attribute the object header cannot describe belongs in a heap",
    );
    let file = fixture.reopen();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.dataset("oversized").unwrap().attrs().unwrap())
            .get("tags"),
        Some(&AttrValue::VarLenAsciiCharArray(strings)),
    );
}

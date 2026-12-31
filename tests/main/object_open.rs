use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::Object;
use rstest::rstest;
use test_util::data_layout;
use test_util::dataspace::VersionTwo as DataspaceV2;
use test_util::datatype;
use test_util::image::Image;
use test_util::link_message::{HardLink, SymbolicLink, UserDefinedLink};
use test_util::object_header::v2::Header as ObjectHeaderV2;
use test_util::object_header::{Message, MessageFlags, MessageType};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::assertion;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
fn file_and_group_object_open_groups_datasets_and_committed_datatypes(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let mut builder = FileBuilder::new();
    builder.commit_datatype("root_type", Datatype::f64());
    builder
        .create_group_with("nested", |group| {
            group.create_dataset("values").with_data::<i32>(&[10, 20]);
            group.commit_datatype("inner_type", Datatype::i32());
            group.create_group_with("leaf", |_| Ok(()))?;
            Ok(())
        })
        .unwrap();
    builder
        .create_dataset("refs")
        .with_path_references(&["nested"]);
    let file = backend.open_image(builder.finish().unwrap()).unwrap();

    for root_path in ["/", "", "."] {
        let Object::Group(group) = file.object(root_path).unwrap() else {
            panic!("expected Group for {root_path:?}");
        };
        assert_eq!(group.groups().unwrap(), ["nested"]);
    }

    let Object::NamedDatatype(root_type) = file.object("root_type").unwrap() else {
        panic!("expected NamedDatatype for root_type");
    };
    assert_eq!(root_type, Datatype::f64());
    assert_eq!(
        format!("{:?}", Object::NamedDatatype(root_type.clone())),
        format!("Object::NamedDatatype({root_type:?})")
    );

    let Object::Group(nested) = file.object("nested").unwrap() else {
        panic!("expected Group for nested");
    };
    for self_path in ["", "."] {
        let Object::Group(same) = nested.object(self_path).unwrap() else {
            panic!("expected Group for {self_path:?}");
        };
        assert_eq!(same.datasets().unwrap(), ["values"]);
    }

    let Object::Dataset(values) = nested.object("values").unwrap() else {
        panic!("expected Dataset for nested/values");
    };
    assert_eq!(values.read::<i32>().unwrap(), [10, 20]);

    let Object::NamedDatatype(inner_type) = nested.object("inner_type").unwrap() else {
        panic!("expected NamedDatatype for nested/inner_type");
    };
    assert_eq!(inner_type, Datatype::i32());

    let Object::NamedDatatype(abs_type) = nested.object("/root_type").unwrap() else {
        panic!("expected NamedDatatype for /root_type");
    };
    assert_eq!(abs_type, Datatype::f64());

    let Object::Group(leaf) = file.object("/nested/leaf").unwrap() else {
        panic!("expected Group for /nested/leaf");
    };
    assert!(leaf.datasets().unwrap().is_empty());

    let deref = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(deref_nested) = &deref[0] else {
        panic!("expected dereferenced Group, got {:?}", deref[0]);
    };
    let Object::Dataset(from_deref) = deref_nested.object("values").unwrap() else {
        panic!("expected Dataset through dereferenced group");
    };
    assert_eq!(from_deref.read::<i32>().unwrap(), [10, 20]);

    drop(from_deref);
    drop(deref);
    drop(leaf);
    drop(values);
    drop(nested);
    file.close().unwrap();
}

#[test]
fn object_open_follows_soft_links_and_reports_link_path_and_unknown_kind_errors() {
    let widths = Widths::EIGHT;
    let placeholder = Superblock::new(widths).build();
    let mut image = Image::starting_with(&vec![0u8; placeholder.len()]);

    let ds = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .message(Message::new(
                MessageType::DATASPACE,
                &DataspaceV2::simple(widths, &[1], None).build(),
            ))
            .message(Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::compact(&42.0_f64.to_le_bytes()),
            ))
            .build(),
    ) as u64;
    let dtype = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
            .build(),
    ) as u64;
    let shared_dtype = image.append(
        &ObjectHeaderV2::new()
            .message(
                Message::new(MessageType::DATATYPE, &datatype::committed_reference(dtype))
                    .with_flags(MessageFlags::SHARED),
            )
            .build(),
    ) as u64;
    let unknown = image.append(&ObjectHeaderV2::new().message(Message::nil(0)).build()) as u64;
    let nested = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("mystery", unknown).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &SymbolicLink::soft("to_abs_dtype", "/shared_dtype").build(),
            ))
            .build(),
    ) as u64;
    let root = image.append(
        &ObjectHeaderV2::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("ds", ds).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("dtype", dtype).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("shared_dtype", shared_dtype).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("nested", nested).build(widths),
            ))
            .message(Message::new(
                MessageType::LINK,
                &SymbolicLink::soft("soft_ds", "ds").build(),
            ))
            .message(Message::new(
                MessageType::LINK,
                &SymbolicLink::soft("dangling", "no_such_target").build(),
            ))
            .message(Message::new(
                MessageType::LINK,
                &SymbolicLink::soft("cycle", "cycle").build(),
            ))
            .message(Message::new(
                MessageType::LINK,
                &SymbolicLink::external("ext", "other.h5", "/target").build(),
            ))
            .message(Message::new(
                MessageType::LINK,
                &UserDefinedLink::new(b"ud", 65, b"payload").unwrap().build(),
            ))
            .build(),
    ) as u64;
    let superblock = Superblock::new(widths)
        .root_header_address(root)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &superblock);
    let file = File::from_bytes(image.build()).unwrap();

    let Object::Dataset(soft_ds) = file.object("soft_ds").unwrap() else {
        panic!("expected Dataset through soft link");
    };
    assert_eq!(soft_ds.read::<f64>().unwrap(), [42.0]);

    let Object::NamedDatatype(resolved_shared) = file.object("nested/to_abs_dtype").unwrap() else {
        panic!("expected NamedDatatype through soft link to shared datatype");
    };
    assert_eq!(resolved_shared, Datatype::f64());

    let error = file.object("dangling").unwrap_err();
    let Error::Format(FormatError::DanglingSoftLink { path, target }) = error else {
        panic!("expected DanglingSoftLink, got {error:?}");
    };
    assert_eq!(
        (path.as_str(), target.as_str()),
        ("dangling", "no_such_target")
    );

    let error = file.object("cycle").unwrap_err();
    let Error::Format(FormatError::SoftLinkTraversalLimit { path, limit }) = error else {
        panic!("expected SoftLinkTraversalLimit, got {error:?}");
    };
    assert_eq!((path.as_str(), limit), ("cycle", 64));

    let error = file.object("ext").unwrap_err();
    let Error::Format(FormatError::ExternalLinkUnsupported {
        path,
        filename,
        object_path,
    }) = error
    else {
        panic!("expected ExternalLinkUnsupported, got {error:?}");
    };
    assert_eq!(
        (path.as_str(), filename.as_str(), object_path.as_str()),
        ("ext", "other.h5", "/target")
    );

    for missing in ["ud", "missing"] {
        let error = file.object(missing).unwrap_err();
        let Error::Format(FormatError::PathNotFound(path)) = error else {
            panic!("expected PathNotFound for {missing:?}, got {error:?}");
        };
        assert_eq!(path, missing);
    }

    let error = file.object("ds/child").unwrap_err();
    let Error::NotAGroup(path) = error else {
        panic!("expected NotAGroup, got {error:?}");
    };
    assert_eq!(path, "ds");

    let error = file.object("bad\0name").unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::InvalidLinkName(ref s)) if s == "bad\0name"),
        "{error:?}"
    );

    let nested_group = file.group("nested").unwrap();
    for error in [
        file.object("nested/mystery").unwrap_err(),
        nested_group.object("mystery").unwrap_err(),
    ] {
        let Error::UnknownObjectKind(path) = error else {
            panic!("expected UnknownObjectKind, got {error:?}");
        };
        assert_eq!(path, "nested/mystery");
    }

    let unknown_root_image = {
        let mut img = Image::starting_with(&vec![0u8; placeholder.len()]);
        let empty_root = img.append(&ObjectHeaderV2::new().message(Message::nil(0)).build()) as u64;
        let sb = Superblock::new(widths)
            .root_header_address(empty_root)
            .eof_address(img.as_bytes().len() as u64)
            .build();
        img.place(0, &sb);
        img.build()
    };
    let unknown_root_file = File::from_bytes(unknown_root_image).unwrap();
    let error = unknown_root_file.object("/").unwrap_err();
    let Error::UnknownObjectKind(path) = error else {
        panic!("expected UnknownObjectKind for unknown root, got {error:?}");
    };
    assert_eq!(path, "");
}

#[test]
fn object_open_handles_staged_creations_discarded_stale_and_closed_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged-object-open.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("replaced", Datatype::f64());
    builder
        .create_group_with("existing", |group| {
            group.create_dataset("kept").with_data::<i32>(&[5]);
            Ok(())
        })
        .unwrap();
    builder
        .create_dataset("refs")
        .with_path_references(&["existing"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let root = file.root();
    let pending_group = root.create_group("staged_group").unwrap();
    pending_group
        .create_dataset("child_ds", |ds| {
            ds.with_data::<i32>(&[9]);
        })
        .unwrap();
    root.delete("replaced").unwrap();
    root.create_dataset("replaced", |ds| {
        ds.with_data::<i32>(&[11]);
    })
    .unwrap();

    let Object::Group(opened_group) = file.object("staged_group").unwrap() else {
        panic!("expected pending Group");
    };
    assert!(matches!(
        opened_group.attrs(),
        Err(Error::NotCommitted(ref p)) if p == "staged_group"
    ));

    let Object::Dataset(opened_child) = pending_group.object("child_ds").unwrap() else {
        panic!("expected pending Dataset");
    };
    assert_eq!(opened_child.shape().unwrap(), [1]);
    assert!(matches!(
        opened_child.read::<i32>(),
        Err(Error::NotCommitted(ref p)) if p == "staged_group/child_ds"
    ));

    let Object::Dataset(opened_replaced) = file.object("replaced").unwrap() else {
        panic!("expected pending Dataset for replaced path");
    };
    assert_eq!(opened_replaced.shape().unwrap(), [1]);

    let discarded = root.create_group("discarded").unwrap();
    root.delete("discarded").unwrap();
    assertion::creation_discarded(discarded.object("anything").unwrap_err(), "discarded");
    assertion::creation_discarded(discarded.object("/existing").unwrap_err(), "discarded");

    let deref = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(deref_group) = &deref[0] else {
        panic!("expected dereferenced Group");
    };
    file.commit().unwrap();
    assert_eq!(opened_child.read::<i32>().unwrap(), [9]);
    assert_eq!(opened_replaced.read::<i32>().unwrap(), [11]);
    assert!(matches!(
        deref_group.object("kept"),
        Err(Error::StaleHandle)
    ));

    drop(deref);
    drop(discarded);
    drop(opened_replaced);
    drop(opened_child);
    drop(opened_group);
    drop(pending_group);
    let closed_root = root;
    file.close().unwrap();
    assert!(matches!(
        closed_root.object("existing"),
        Err(Error::FileClosed)
    ));
    drop(closed_root);
    dir.close().unwrap();
}

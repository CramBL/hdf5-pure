use std::fs;

use hdf5_pure::CreationOrder;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::LengthWidth;
use hdf5_pure::LibVer;
use hdf5_pure::LinkPhaseChange;
use hdf5_pure::Object;
use hdf5_pure::OffsetWidth;
use hdf5_pure::SuperblockVersion;
use hdf5_pure::UserblockSize;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::LinkCreationOrderIndex;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectPath;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::PhysicalView;
use hdf5_pure_metadata::__private::group;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util::group_info::{
    self as group_info_bytes, HeaderVersion, LinkDamage, LinkOrder, Userblock,
};
use test_util::object_header::{Message, MessageType};
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[test]
fn root_creation_order_is_const_and_replacing_properties_restores_untracked() {
    const PROPERTIES: FileCreateProperties =
        FileCreateProperties::new().with_root_group_link_creation_order(CreationOrder::Indexed);
    assert_eq!(
        PROPERTIES.root_group_link_creation_order(),
        CreationOrder::Indexed
    );
    assert_eq!(
        FileCreateProperties::new().root_group_link_creation_order(),
        CreationOrder::Untracked
    );

    let mut builder = FileBuilder::new();
    builder.with_create_properties(PROPERTIES);
    builder.with_create_properties(FileCreateProperties::new());
    builder.create_dataset("z_ds").with_data::<i32>(&[1]);
    let bytes = builder.finish().unwrap();

    let storage = inspect_group(&bytes, "/");
    assert_eq!(storage.info().max_creation_order(), None);
    assert!(!storage.info().indexes_creation_order());
    assert_eq!(
        storage.info().creation_order_index(),
        LinkCreationOrderIndex::Absent
    );
    assert_eq!(observed_links(&storage), vec![("z_ds".into(), None)]);
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn interleaved_call_order_is_preserved_across_all_link_kinds(
    #[case] order: CreationOrder,
    #[values(false, true)] nested: bool,
    #[values(
        LinkPhaseChange::default(),
        COMPACT_LIMIT_TWO,
        LinkPhaseChange::AlwaysDense
    )]
    phase_change: LinkPhaseChange,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        builder.with_create_properties(
            FileCreateProperties::new()
                .with_root_group_link_creation_order(order)
                .with_root_group_link_phase_change(phase_change),
        );
        let detached = builder.create_group("b_detached");
        builder.create_dataset("z_ds").with_data::<i32>(&[10]);
        let mut a_grp = builder.create_group("a_grp");
        a_grp.create_dataset("leaf").with_data::<i32>(&[11]);
        builder.add_group(a_grp.finish());
        builder.commit_datatype("y_ct", Datatype::i32());
        let invalid = builder
            .create_group_with("bad/name", |_| Ok(()))
            .unwrap_err();
        assert!(
            matches!(invalid, Error::Format(FormatError::InvalidLinkName(ref s)) if s == "bad/name"),
            "{invalid:?}"
        );
        let callback_err = builder
            .create_group_with("aborted", |_| {
                Err(FormatError::InvalidLinkName("aborted".into()))
            })
            .unwrap_err();
        assert!(
            matches!(callback_err, Error::Format(FormatError::InvalidLinkName(ref s)) if s == "aborted"),
            "{callback_err:?}"
        );
        builder.create_dataset("m_ds").with_data::<i32>(&[12]);
        builder
            .create_group_with("c_callback", |child| {
                child.create_dataset("inner").with_data::<i32>(&[13]);
                Ok(())
            })
            .unwrap();
        builder.add_group(detached.finish());
        builder.commit_datatype("d_ct_λ", Datatype::f64());
    } else {
        builder
            .create_group_with("target", |group| {
                group
                    .with_link_creation_order(order)
                    .with_link_phase_change(phase_change);
                let detached = group.create_group("b_detached");
                group.create_dataset("z_ds").with_data::<i32>(&[10]);
                let mut a_grp = group.create_group("a_grp");
                a_grp.create_dataset("leaf").with_data::<i32>(&[11]);
                group.add_group(a_grp.finish());
                group.commit_datatype("y_ct", Datatype::i32());
                let invalid = group.create_group_with("bad/name", |_| Ok(())).unwrap_err();
                assert_eq!(invalid, FormatError::InvalidLinkName("bad/name".into()));
                let callback_err = group
                    .create_group_with("aborted", |_| {
                        Err(FormatError::InvalidLinkName("aborted".into()))
                    })
                    .unwrap_err();
                assert_eq!(callback_err, FormatError::InvalidLinkName("aborted".into()));
                group.create_dataset("m_ds").with_data::<i32>(&[12]);
                group.create_group_with("c_callback", |child| {
                    child.create_dataset("inner").with_data::<i32>(&[13]);
                    Ok(())
                })?;
                group.add_group(detached.finish());
                group.commit_datatype("d_ct_λ", Datatype::f64());
                Ok(())
            })
            .unwrap();
    }

    let bytes = builder.finish().unwrap();
    let path = if nested { "target" } else { "/" };
    let storage = inspect_group(&bytes, path);
    let dense = phase_change != LinkPhaseChange::default();
    assert_eq!(storage.info().fractal_heap_address().is_some(), dense);
    assert_eq!(storage.info().max_creation_order(), Some(7));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    match (order, dense) {
        (CreationOrder::Untracked | CreationOrder::Tracked, _) => {
            assert_eq!(
                storage.info().creation_order_index(),
                LinkCreationOrderIndex::Absent
            );
        }
        (CreationOrder::Indexed, false) => {
            assert_eq!(
                storage.info().creation_order_index(),
                LinkCreationOrderIndex::Undefined
            );
        }
        (CreationOrder::Indexed, true) => {
            assert!(
                storage
                    .info()
                    .creation_order_index()
                    .defined_address()
                    .is_some()
            );
        }
    }

    let mut actual = observed_links(&storage);
    actual.sort_by_key(|(_, corder)| *corder);
    assert_eq!(
        actual,
        vec![
            ("z_ds".into(), Some(0)),
            ("a_grp".into(), Some(1)),
            ("y_ct".into(), Some(2)),
            ("m_ds".into(), Some(3)),
            ("c_callback".into(), Some(4)),
            ("b_detached".into(), Some(5)),
            ("d_ct_λ".into(), Some(6)),
        ]
    );
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn configuring_creation_order_after_interleaved_attachments_preserves_attachment_order(
    #[case] order: CreationOrder,
    #[values(false, true)] nested: bool,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        builder.create_group_with("g_first", |_| Ok(())).unwrap();
        builder.create_dataset("d_second").with_data::<i32>(&[1]);
        builder.commit_datatype("c_third", Datatype::i32());
        builder.with_create_properties(
            FileCreateProperties::new().with_root_group_link_creation_order(order),
        );
    } else {
        builder
            .create_group_with("target", |group| {
                group.create_group_with("g_first", |_| Ok(()))?;
                group.create_dataset("d_second").with_data::<i32>(&[1]);
                group.commit_datatype("c_third", Datatype::i32());
                group.with_link_creation_order(order);
                Ok(())
            })
            .unwrap();
    }

    let bytes = builder.finish().unwrap();
    let storage = inspect_group(&bytes, if nested { "target" } else { "/" });
    assert_eq!(storage.info().max_creation_order(), Some(3));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    assert_eq!(
        observed_links(&storage),
        vec![
            ("g_first".into(), Some(0)),
            ("d_second".into(), Some(1)),
            ("c_third".into(), Some(2)),
        ]
    );
}

#[rstest]
#[case::root(false)]
#[case::nested(true)]
fn resetting_creation_order_to_untracked_after_interleaved_attachments_restores_canonical_order(
    #[case] nested: bool,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        builder.with_create_properties(
            FileCreateProperties::new().with_root_group_link_creation_order(CreationOrder::Indexed),
        );
        builder.create_group_with("g_first", |_| Ok(())).unwrap();
        builder.commit_datatype("c_second", Datatype::i32());
        builder.create_dataset("d_third").with_data::<i32>(&[1]);
        builder.with_create_properties(FileCreateProperties::new());
    } else {
        builder
            .create_group_with("target", |group| {
                group.with_link_creation_order(CreationOrder::Indexed);
                group.create_group_with("g_first", |_| Ok(()))?;
                group.commit_datatype("c_second", Datatype::i32());
                group.create_dataset("d_third").with_data::<i32>(&[1]);
                group.with_link_creation_order(CreationOrder::Untracked);
                Ok(())
            })
            .unwrap();
    }

    let bytes = builder.finish().unwrap();
    let storage = inspect_group(&bytes, if nested { "target" } else { "/" });
    assert_eq!(storage.info().max_creation_order(), None);
    assert!(!storage.info().indexes_creation_order());
    assert_eq!(
        observed_links(&storage),
        vec![
            ("d_third".into(), None),
            ("c_second".into(), None),
            ("g_first".into(), None),
        ]
    );
}

#[rstest]
#[case::untracked_root(
    CreationOrder::Untracked,
    CreationOrder::Tracked,
    CreationOrder::Indexed
)]
#[case::indexed_root(
    CreationOrder::Indexed,
    CreationOrder::Untracked,
    CreationOrder::Tracked
)]
fn nested_groups_keep_independent_creation_order_policies(
    #[case] root_order: CreationOrder,
    #[case] parent_order: CreationOrder,
    #[case] child_order: CreationOrder,
) {
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new().with_root_group_link_creation_order(root_order),
    );
    builder.create_dataset("z_root").with_data::<i32>(&[1]);
    let mut parent = builder.create_group("parent");
    parent
        .with_link_creation_order(CreationOrder::Indexed)
        .with_link_creation_order(parent_order);
    parent.create_dataset("z_parent").with_data::<i32>(&[2]);
    parent
        .create_group_with("child", |child| {
            child.with_link_creation_order(child_order);
            child.create_dataset("z_child").with_data::<i32>(&[3]);
            child.create_dataset("a_child").with_data::<i32>(&[4]);
            Ok(())
        })
        .unwrap();
    builder.add_group(parent.finish());

    let bytes = builder.finish().unwrap();
    for (path, order, expected_names) in [
        ("/", root_order, vec!["z_root", "parent"]),
        ("parent", parent_order, vec!["z_parent", "child"]),
        ("parent/child", child_order, vec!["z_child", "a_child"]),
    ] {
        let storage = inspect_group(&bytes, path);
        let expected_max =
            (order != CreationOrder::Untracked).then_some(expected_names.len() as u64);
        assert_eq!(storage.info().max_creation_order(), expected_max);
        assert_eq!(
            storage.info().indexes_creation_order(),
            order == CreationOrder::Indexed
        );
        let expected_links: Vec<(String, Option<u64>)> = expected_names
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                (
                    name.to_owned(),
                    (order != CreationOrder::Untracked).then_some(index as u64),
                )
            })
            .collect();
        assert_eq!(observed_links(&storage), expected_links);
    }
}

#[rstest]
#[case::untracked(CreationOrder::Untracked)]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn buffered_streaming_and_file_outputs_are_identical_across_file_space_strategies(
    #[case] order: CreationOrder,
    #[values(
        None,
        Some(FileSpaceSettings::none()),
        Some(FileSpaceSettings::aggr()),
        Some(FileSpaceSettings::fsm_aggr().with_persistence(true).build()),
        Some(FileSpaceSettings::page().with_persistence(true).build()),
        Some(FileSpaceSettings::page().with_persistence(false).build()),
    )]
    settings: Option<FileSpaceSettings>,
    #[values(false, true)] dense: bool,
) {
    let build = || {
        let mut properties = FileCreateProperties::new()
            .with_userblock(UserblockSize::try_from(4096).unwrap())
            .with_root_group_link_creation_order(order);
        if dense {
            properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
        }
        if let Some(settings) = settings {
            properties = properties.with_file_space_settings(settings);
        }
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        builder.create_dataset("z_root").with_data::<i32>(&[1, 2]);
        builder.commit_datatype("m_type", Datatype::i32());
        builder
            .create_group_with("a_nested", |group| {
                group.with_link_creation_order(order);
                if dense {
                    group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
                }
                group.create_dataset("z_child").with_data::<i32>(&[3]);
                group.commit_datatype("a_type", Datatype::f64());
                Ok(())
            })
            .unwrap();
        builder
    };

    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, buffered);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("creation-order.h5");
    build().write(&path).unwrap();
    let on_disk = fs::read(&path).unwrap();
    assert_eq!(on_disk, buffered);
    dir.close().unwrap();

    for (group_path, count) in [("/", 3usize), ("a_nested", 2usize)] {
        let storage = inspect_group(&buffered, group_path);
        assert_eq!(storage.info().fractal_heap_address().is_some(), dense);
        assert_eq!(
            storage.info().max_creation_order(),
            (order != CreationOrder::Untracked).then_some(count as u64)
        );
        assert_eq!(
            storage.info().indexes_creation_order(),
            order == CreationOrder::Indexed
        );
    }
}

#[rstest]
fn creation_order_writes_and_reads_across_offset_and_length_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(CreationOrder::Tracked, CreationOrder::Indexed)] order: CreationOrder,
    #[values(false, true)] dense: bool,
) {
    let mut properties = FileCreateProperties::new()
        .with_offset_width(offsets)
        .with_length_width(lengths)
        .with_root_group_link_creation_order(order);
    if dense {
        properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.create_dataset("z_one").with_data::<i32>(&[1]);
    builder
        .create_group_with("a_two", |group| {
            group.with_link_creation_order(order);
            if dense {
                group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
            }
            group.create_dataset("b_inner").with_data::<i32>(&[2]);
            group.create_dataset("a_inner").with_data::<i32>(&[3]);
            Ok(())
        })
        .unwrap();
    let bytes = builder.finish().unwrap();

    let file = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);
    assert_eq!(file.dataset("z_one").unwrap().read::<i32>().unwrap(), [1]);
    assert_eq!(
        file.dataset("a_two/b_inner")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [2]
    );
    assert_eq!(
        file.dataset("a_two/a_inner")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [3]
    );

    for (path, expected) in [
        ("/", vec![("z_one", 0u64), ("a_two", 1u64)]),
        ("a_two", vec![("b_inner", 0u64), ("a_inner", 1u64)]),
    ] {
        let storage = inspect_group(&bytes, path);
        assert_eq!(storage.info().fractal_heap_address().is_some(), dense);
        assert_eq!(
            storage.info().max_creation_order(),
            Some(expected.len() as u64)
        );
        assert_eq!(
            storage.info().indexes_creation_order(),
            order == CreationOrder::Indexed
        );
        let mut actual = observed_links(&storage);
        actual.sort_by_key(|(_, corder)| *corder);
        assert_eq!(
            actual,
            expected
                .into_iter()
                .map(|(name, corder)| (name.to_owned(), Some(corder)))
                .collect::<Vec<_>>()
        );
    }
}

#[rstest]
#[case::earliest_to_v18(LibVer::Earliest, LibVer::V18, SuperblockVersion::Two)]
#[case::v18_only(LibVer::V18, LibVer::V18, SuperblockVersion::Two)]
#[case::v18_to_latest(LibVer::V18, LibVer::LATEST, SuperblockVersion::Two)]
#[case::v110_to_latest(LibVer::V110, LibVer::LATEST, SuperblockVersion::Three)]
fn creation_order_honors_libver_bounds(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] expected_superblock: SuperblockVersion,
    #[values(CreationOrder::Tracked, CreationOrder::Indexed)] order: CreationOrder,
    #[values(false, true)] dense: bool,
) {
    let mut properties = FileCreateProperties::new()
        .with_libver_bounds(low, high)
        .with_root_group_link_creation_order(order);
    if dense {
        properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.create_dataset("z_ds").with_data::<i32>(&[7]);
    builder.commit_datatype("a_ct", Datatype::i32());
    let bytes = builder.finish().unwrap();

    assert_eq!(
        File::from_bytes(bytes.clone())
            .unwrap()
            .superblock()
            .version(),
        expected_superblock
    );
    let storage = inspect_group(&bytes, "/");
    assert_eq!(storage.info().fractal_heap_address().is_some(), dense);
    assert_eq!(storage.info().max_creation_order(), Some(2));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    let mut actual = observed_links(&storage);
    actual.sort_by_key(|(_, corder)| *corder);
    assert_eq!(
        actual,
        vec![("z_ds".into(), Some(0)), ("a_ct".into(), Some(1))]
    );
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn duplicate_link_names_are_rejected_under_tracked_and_indexed_policies(
    #[case] order: CreationOrder,
) {
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new().with_root_group_link_creation_order(order),
    );
    builder.create_dataset("dup").with_data::<i32>(&[1]);
    builder.commit_datatype("dup", Datatype::i32());
    let error = builder.finish().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, FormatError::DuplicateLinkName("dup".into()));
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn in_place_editing_continues_creation_order_across_additions_deletions_and_transitions(
    #[case] order: CreationOrder,
    #[values(false, true)] nested: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit-creation-order.h5");

    let mut builder = FileBuilder::new();
    if !nested {
        builder.with_create_properties(
            FileCreateProperties::new()
                .with_root_group_link_creation_order(order)
                .with_root_group_link_phase_change(COMPACT_LIMIT_TWO),
        );
        builder.create_dataset("z_zero").with_data::<i32>(&[0]);
        builder.create_dataset("a_one").with_data::<i32>(&[1]);
    } else {
        builder
            .create_group_with("target", |group| {
                group
                    .with_link_creation_order(order)
                    .with_link_phase_change(COMPACT_LIMIT_TWO);
                group.create_dataset("z_zero").with_data::<i32>(&[0]);
                group.create_dataset("a_one").with_data::<i32>(&[1]);
                Ok(())
            })
            .unwrap();
    }
    builder.write(&path).unwrap();

    let group_path = if nested { "target" } else { "/" };
    let file = session::open_rw(&path).unwrap();
    let group = file.group(group_path).unwrap();
    group
        .create_dataset("m_two", |dataset| {
            dataset.with_data::<i32>(&[2]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    let after_dense = fs::read(&path).unwrap();
    let storage = inspect_group(&after_dense, group_path);
    assert!(storage.info().fractal_heap_address().is_some());
    assert_eq!(storage.info().max_creation_order(), Some(3));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    assert_eq!(
        storage
            .info()
            .creation_order_index()
            .defined_address()
            .is_some(),
        order == CreationOrder::Indexed
    );
    let mut actual = observed_links(&storage);
    actual.sort_by_key(|(_, corder)| *corder);
    assert_eq!(
        actual,
        vec![
            ("z_zero".into(), Some(0)),
            ("a_one".into(), Some(1)),
            ("m_two".into(), Some(2)),
        ]
    );

    let file = session::open_rw(&path).unwrap();
    let group = file.group(group_path).unwrap();
    group.delete("a_one").unwrap();
    group
        .create_dataset("b_three", |dataset| {
            dataset.with_data::<i32>(&[3]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    let after_gap = fs::read(&path).unwrap();
    let storage = inspect_group(&after_gap, group_path);
    assert!(storage.info().fractal_heap_address().is_some());
    assert_eq!(storage.info().max_creation_order(), Some(4));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    let mut actual = observed_links(&storage);
    actual.sort_by_key(|(_, corder)| *corder);
    assert_eq!(
        actual,
        vec![
            ("z_zero".into(), Some(0)),
            ("m_two".into(), Some(2)),
            ("b_three".into(), Some(3)),
        ]
    );

    let file = session::open_rw(&path).unwrap();
    let group = file.group(group_path).unwrap();
    group.delete("z_zero").unwrap();
    group.delete("m_two").unwrap();
    group.delete("b_three").unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    let after_empty = fs::read(&path).unwrap();
    let storage = inspect_group(&after_empty, group_path);
    assert!(storage.info().fractal_heap_address().is_none());
    assert_eq!(storage.info().max_creation_order(), Some(4));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    assert_eq!(
        storage.info().creation_order_index(),
        if order == CreationOrder::Indexed {
            LinkCreationOrderIndex::Undefined
        } else {
            LinkCreationOrderIndex::Absent
        }
    );
    assert!(observed_links(&storage).is_empty());

    dir.close().unwrap();
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn owned_file_creation_keeps_root_creation_order_after_commit(#[case] order: CreationOrder) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("owned-root-corder.h5");
    let file = File::create_with_options(
        &path,
        FileCreateProperties::new().with_root_group_link_creation_order(order),
        FileAccessProperties::new(),
    )
    .unwrap();
    file.root()
        .create_dataset("z_first", |dataset| {
            dataset.with_data::<i32>(&[1]);
        })
        .unwrap();
    let child = file.root().create_group("a_second").unwrap();
    drop(child);
    file.commit().unwrap();
    file.close().unwrap();

    let bytes = fs::read(&path).unwrap();
    let storage = inspect_group(&bytes, "/");
    assert_eq!(storage.info().max_creation_order(), Some(2));
    assert_eq!(
        storage.info().indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    let mut actual = observed_links(&storage);
    actual.sort_by_key(|(_, corder)| *corder);
    assert_eq!(
        actual,
        vec![("z_first".into(), Some(0)), ("a_second".into(), Some(1))]
    );
    dir.close().unwrap();
}

#[rstest]
#[case::untracked(CreationOrder::Untracked)]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn group_link_creation_order_reads_compact_and_dense_policies(
    #[case] order: CreationOrder,
    #[values(false, true)] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let mut properties = FileCreateProperties::new().with_root_group_link_creation_order(order);
    if dense {
        properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.create_dataset("root_ds").with_data::<i32>(&[1]);
    builder
        .create_group_with("nested", |group| {
            group.with_link_creation_order(order);
            if dense {
                group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
            }
            group.create_dataset("child_ds").with_data::<i32>(&[2]);
            Ok(())
        })
        .unwrap();
    let file = backend.open_image(builder.finish().unwrap()).unwrap();
    assert_eq!(file.root().link_creation_order().unwrap(), order);
    assert_eq!(
        file.group("nested").unwrap().link_creation_order().unwrap(),
        order
    );
    file.close().unwrap();
}

#[rstest]
#[case::untracked_v1(LinkOrder::Untracked, HeaderVersion::V1, CreationOrder::Untracked)]
#[case::tracked_v1(LinkOrder::Tracked, HeaderVersion::V1, CreationOrder::Tracked)]
#[case::indexed_v1(LinkOrder::Indexed, HeaderVersion::V1, CreationOrder::Indexed)]
#[case::untracked_v2(LinkOrder::Untracked, HeaderVersion::V2, CreationOrder::Untracked)]
#[case::tracked_v2(LinkOrder::Tracked, HeaderVersion::V2, CreationOrder::Tracked)]
#[case::indexed_v2(LinkOrder::Indexed, HeaderVersion::V2, CreationOrder::Indexed)]
fn group_link_creation_order_decodes_v1_and_v2_header_link_info(
    #[case] order: LinkOrder,
    #[case] version: HeaderVersion,
    #[case] expected: CreationOrder,
) {
    let (bytes, _, _) = group_info_bytes::repack_link_file(order, version);
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.root().link_creation_order().unwrap(), expected);
}

#[test]
fn group_link_creation_order_returns_untracked_for_v1_symbol_table_and_omitted_link_info() {
    let v1_file = File::from_bytes(test_util::legacy::nested_groups()).unwrap();
    assert_eq!(
        v1_file.root().link_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert_eq!(
        v1_file.group("a").unwrap().link_creation_order().unwrap(),
        CreationOrder::Untracked
    );

    let mut bytes = group_info_bytes::file(&[], HeaderVersion::V2, Userblock::Absent);
    let root = usize::try_from(test_util::superblock::root_header_address(&bytes, 0)).unwrap();
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK_INFO,
        Message::nil(0),
    );
    let no_info_file = File::from_bytes(bytes).unwrap();
    assert_eq!(
        no_info_file.root().link_creation_order().unwrap(),
        CreationOrder::Untracked
    );
}

#[rstest]
#[case::duplicate(LinkDamage::RepeatedInfo, FormatError::DuplicateLinkInfo)]
#[case::indexed_without_tracking(
    LinkDamage::IndexingWithoutTracking,
    FormatError::LinkCreationOrderIndexedWithoutTracking
)]
#[case::counter_range(
    LinkDamage::CounterRange,
    FormatError::InvalidLinkCreationOrderCounter {
        next: u64::MAX,
        maximum: i64::MAX.cast_unsigned(),
    }
)]
fn group_link_creation_order_rejects_damaged_link_info(
    #[case] damage: LinkDamage,
    #[case] expected: FormatError,
) {
    let file = File::from_bytes(group_info_bytes::damaged_repack_link_file(damage)).unwrap();
    let error = file.root().link_creation_order().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
}

#[rstest]
#[case::reserved_flags(
    &[0, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    FormatError::InvalidLinkInfoFlags(0x80),
)]
#[case::trailing_byte(
    &[0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0],
    FormatError::TrailingMetadataBytes {
        consumed: 18,
        frame_len: 19,
    },
)]
fn group_link_creation_order_rejects_malformed_v2_link_info_bytes(
    #[case] body: &[u8],
    #[case] expected: FormatError,
) {
    let (mut bytes, _, _) =
        group_info_bytes::repack_link_file(LinkOrder::Tracked, HeaderVersion::V2);
    let root = usize::try_from(test_util::superblock::root_header_address(&bytes, 0)).unwrap();
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK_INFO,
        Message::new(MessageType::LINK_INFO, body),
    );
    let file = File::from_bytes(bytes).unwrap();
    let error = file.root().link_creation_order().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn group_link_creation_order_rejects_non_group_root_header() {
    let mut bytes = group_info_bytes::file(&[], HeaderVersion::V2, Userblock::Absent);
    let root = usize::try_from(test_util::superblock::root_header_address(&bytes, 0)).unwrap();
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK_INFO,
        Message::nil(0),
    );
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK,
        Message::nil(0),
    );
    let file = File::from_bytes(bytes).unwrap();
    let error = file.root().link_creation_order().unwrap_err();
    let Error::NotAGroup(path) = error else {
        panic!("expected NotAGroup, got {error:?}");
    };
    assert_eq!(path, "");
}

#[test]
fn group_link_creation_order_rejects_uncommitted_discarded_and_stale_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged-creation-order.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group_with("target", |group| {
            group.with_link_creation_order(CreationOrder::Tracked);
            Ok(())
        })
        .unwrap();
    builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let pending = file.root().create_group("pending").unwrap();
    let error = pending.link_creation_order().unwrap_err();
    let Error::NotCommitted(pending_path) = error else {
        panic!("expected NotCommitted, got {error:?}");
    };
    assert_eq!(pending_path, "pending");

    let discarded = file.root().create_group("discarded").unwrap();
    file.root().delete("discarded").unwrap();
    let error = discarded.link_creation_order().unwrap_err();
    let Error::CreationDiscarded(discarded_path) = error else {
        panic!("expected CreationDiscarded, got {error:?}");
    };
    assert_eq!(discarded_path, "discarded");

    let objects = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(deref_group) = &objects[0] else {
        panic!("expected group, got {:?}", objects[0]);
    };
    assert_eq!(
        deref_group.link_creation_order().unwrap(),
        CreationOrder::Tracked
    );

    file.commit().unwrap();
    assert_eq!(
        pending.link_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    assert!(matches!(
        deref_group.link_creation_order(),
        Err(Error::StaleHandle)
    ));

    drop(objects);
    drop(discarded);
    drop(pending);
    file.close().unwrap();
    dir.close().unwrap();
}

fn inspect_group(bytes: &[u8], path: &str) -> GroupLinkStorage {
    let sb = superblock::read(bytes).unwrap().superblock;
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let map = AddressMap::from_effective_base(sb.base_address());
    let physical = PhysicalBytes::new(bytes, map);
    let address = group::v2::resolve_path_any_from_bytes(
        physical,
        AccessMode::ReadOnly,
        &sb,
        widths,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let header = object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
    )
    .unwrap();
    group::v2::storage::inspect_group_links(
        PhysicalView::with_format(bytes, ImageFormat::new(widths, map)),
        AccessMode::ReadOnly,
        &header,
        None,
        None,
    )
    .unwrap()
    .storage
}

fn observed_links(storage: &GroupLinkStorage) -> Vec<(String, Option<u64>)> {
    storage
        .links()
        .iter()
        .map(|link| {
            (
                String::from_utf8(link.name().to_vec()).unwrap(),
                link.creation_order(),
            )
        })
        .collect()
}

const COMPACT_LIMIT_TWO: LinkPhaseChange = LinkPhaseChange::builder()
    .max_compact::<2>()
    .min_dense::<1>()
    .build();

use core::panic::AssertUnwindSafe;
use std::fs;
use std::panic;

use hdf5_pure::{
    CreationOrder, Datatype, Error, ExternalLink, File, FileBuilder, FileCreateProperties,
    FileSpaceSettings, FormatError, IterationOrder, LengthWidth, LibVer, Link, LinkPhaseChange,
    LinkTarget, MessageType, Object, OffsetWidth, SoftLink, SuperblockVersion, UserblockSize,
};
use hdf5_pure_format::__private::{AccessMode, FormatWidths, LinkInfoMessage};
use hdf5_pure_metadata::__private::{
    AddressMap, ObjectPath, PhysicalBytes, group, object_header, superblock,
};
use rstest::rstest;
use test_util::group_info::GroupInfo as WireGroupInfo;
use test_util::image::Image;
use test_util::link_info::{Body as LinkInfoBody, CreationIndex, Width as LinkInfoWidth};
use test_util::link_message::SymbolicLink;
use test_util::object_header::v2::Header as V2ObjectHeader;
use test_util::object_header::{Message, MessageType as WireMessageType};
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::widths::Widths;

#[test]
fn vtk_hdf_assembly_soft_link_resolves_to_geometry_group_and_datasets() {
    let mut builder = FileBuilder::new();
    let vtk = builder.create_group("VTKHDF");
    let geometry = vtk.create_group("geometry");
    geometry
        .create_dataset("points")
        .with_data::<f64>(&[0.0, 1.0, 2.0]);
    let assembly = builder.create_group("Assembly");
    assembly.create_soft_link("geometry", SoftLink::new("/VTKHDF/geometry").unwrap());

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let link = file
        .group("Assembly")
        .unwrap()
        .link("geometry")
        .unwrap()
        .unwrap();
    assert_eq!(
        link.target(),
        &LinkTarget::Soft(SoftLink::new("/VTKHDF/geometry").unwrap())
    );
    assert_eq!(
        file.dataset("Assembly/geometry/points")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [0.0, 1.0, 2.0]
    );
    assert_eq!(
        file.group("Assembly/geometry")
            .unwrap()
            .dataset("points")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        [0.0, 1.0, 2.0]
    );
}

#[rstest]
#[case::compact(LinkPhaseChange::from_constants::<16, 8>())]
#[case::dense(LinkPhaseChange::AlwaysDense)]
fn root_and_nested_soft_links_resolve_datasets_groups_committed_types_chains_and_dangling(
    #[case] phase_change: LinkPhaseChange,
) {
    let mut builder = FileBuilder::new();
    builder.with_root_group_link_phase_change(phase_change);
    builder.create_dataset("root_value").with_data::<i32>(&[10]);
    builder.commit_datatype("root_type", Datatype::i32());
    builder.create_group_with("target_group", |group| {
        group.with_link_phase_change(phase_change);
        group.create_dataset("leaf").with_data::<i32>(&[20]);
    });
    builder.create_soft_link("root_abs_ds", SoftLink::new("/root_value").unwrap());
    builder.create_soft_link("root_rel_ds", SoftLink::new("root_value").unwrap());
    builder.create_soft_link("root_chain", SoftLink::new("root_rel_ds").unwrap());
    builder.create_soft_link("root_to_group", SoftLink::new("/target_group").unwrap());
    builder.create_soft_link("root_to_type", SoftLink::new("/root_type").unwrap());
    builder.create_soft_link("root_dangling", SoftLink::new("/does/not/exist").unwrap());

    builder.create_group_with("nested", |group| {
        group.with_link_phase_change(phase_change);
        group.create_dataset("local").with_data::<i32>(&[30]);
        group.commit_datatype("local_type", Datatype::f64());
        group.create_soft_link("rel_local", SoftLink::new("local").unwrap());
        group.create_soft_link("abs_root", SoftLink::new("/root_value").unwrap());
        group.create_soft_link("chain_local", SoftLink::new("rel_local").unwrap());
        group.create_soft_link("to_target_group", SoftLink::new("/target_group").unwrap());
        group.create_soft_link("to_local_type", SoftLink::new("local_type").unwrap());
        group.create_soft_link("dangling", SoftLink::new("missing_leaf").unwrap());
    });

    let bytes = builder.finish().unwrap();
    let expected_dense = phase_change == LinkPhaseChange::AlwaysDense;
    assert_eq!(group_uses_dense_links(&bytes, "/"), expected_dense);
    assert_eq!(group_uses_dense_links(&bytes, "nested"), expected_dense);

    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(
        file.dataset("root_abs_ds").unwrap().read::<i32>().unwrap(),
        [10]
    );
    assert_eq!(
        file.dataset("root_rel_ds").unwrap().read::<i32>().unwrap(),
        [10]
    );
    assert_eq!(
        file.dataset("root_chain").unwrap().read::<i32>().unwrap(),
        [10]
    );
    assert_eq!(
        file.dataset("root_to_group/leaf")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [20]
    );
    assert!(matches!(
        file.object("root_to_type").unwrap(),
        Object::NamedDatatype(datatype) if datatype == Datatype::i32()
    ));
    let Error::Format(error) = file.dataset("root_dangling").unwrap_err() else {
        panic!("expected dangling soft link format error");
    };
    assert_eq!(
        error,
        FormatError::DanglingSoftLink {
            path: "root_dangling".into(),
            target: "/does/not/exist".into(),
        }
    );

    assert_eq!(
        file.dataset("nested/rel_local")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [30]
    );
    assert_eq!(
        file.dataset("nested/abs_root")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [10]
    );
    assert_eq!(
        file.dataset("nested/chain_local")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [30]
    );
    assert_eq!(
        file.dataset("nested/to_target_group/leaf")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [20]
    );
    assert!(matches!(
        file.object("nested/to_local_type").unwrap(),
        Object::NamedDatatype(datatype) if datatype == Datatype::f64()
    ));
    let Error::Format(error) = file.dataset("nested/dangling").unwrap_err() else {
        panic!("expected nested dangling soft link format error");
    };
    assert_eq!(
        error,
        FormatError::DanglingSoftLink {
            path: "nested/dangling".into(),
            target: "missing_leaf".into(),
        }
    );
}

#[rstest]
#[case::compact(LinkPhaseChange::default())]
#[case::dense(LinkPhaseChange::AlwaysDense)]
fn external_links_store_targets_and_preserve_non_utf8_raw_bytes(
    #[case] phase_change: LinkPhaseChange,
) {
    let source = File::from_bytes(build_raw_non_utf8_symbolic_links_file()).unwrap();
    let LinkTarget::Soft(raw_soft) = source
        .root()
        .link("raw_soft")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected raw soft link");
    };
    let LinkTarget::External(raw_external) = source
        .root()
        .link("raw_ext")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected raw external link");
    };
    drop(source);

    let mut builder = FileBuilder::new();
    builder.with_root_group_link_phase_change(phase_change);
    builder.create_external_link(
        "utf8_ext",
        ExternalLink::new("other.h5", "/group/data").unwrap(),
    );
    builder.create_soft_link("copied_soft", raw_soft.clone());
    builder.create_external_link("copied_ext", raw_external.clone());
    builder.create_group_with("nested", |group| {
        group.with_link_phase_change(phase_change);
        group.create_external_link(
            "nested_ext",
            ExternalLink::new("sibling.h5", "/values").unwrap(),
        );
        group.create_soft_link("nested_raw_soft", raw_soft.clone());
        group.create_external_link("nested_raw_ext", raw_external.clone());
    });

    let bytes = builder.finish().unwrap();
    let expected_dense = phase_change == LinkPhaseChange::AlwaysDense;
    assert_eq!(group_uses_dense_links(&bytes, "/"), expected_dense);
    assert_eq!(group_uses_dense_links(&bytes, "nested"), expected_dense);

    let file = File::from_bytes(bytes).unwrap();
    let utf8_ext = file.root().link("utf8_ext").unwrap().unwrap();
    assert_eq!(
        utf8_ext.target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/group/data").unwrap())
    );
    let Error::Format(error) = file.dataset("utf8_ext").unwrap_err() else {
        panic!("expected ExternalLinkUnsupported");
    };
    assert_eq!(
        error,
        FormatError::ExternalLinkUnsupported {
            path: "utf8_ext".into(),
            filename: "other.h5".into(),
            object_path: "/group/data".into(),
        }
    );

    let copied_soft = file.root().link("copied_soft").unwrap().unwrap();
    let LinkTarget::Soft(decoded_soft) = copied_soft.target() else {
        panic!("expected soft target, got {:?}", copied_soft.target());
    };
    assert_eq!(decoded_soft.as_bytes(), b"/raw/\xff/target");

    let copied_ext = file.root().link("copied_ext").unwrap().unwrap();
    let LinkTarget::External(decoded_ext) = copied_ext.target() else {
        panic!("expected external target, got {:?}", copied_ext.target());
    };
    assert_eq!(decoded_ext.filename_bytes(), b"file_\xfe.h5");
    assert_eq!(decoded_ext.object_path_bytes(), b"/obj/\xff");

    let nested = file.group("nested").unwrap();
    assert_eq!(
        nested.link("nested_ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("sibling.h5", "/values").unwrap())
    );
    let LinkTarget::Soft(nested_soft) = nested
        .link("nested_raw_soft")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected nested raw soft link");
    };
    assert_eq!(nested_soft.as_bytes(), b"/raw/\xff/target");
    let LinkTarget::External(nested_ext) = nested
        .link("nested_raw_ext")
        .unwrap()
        .unwrap()
        .into_target()
    else {
        panic!("expected nested raw external link");
    };
    assert_eq!(nested_ext.filename_bytes(), b"file_\xfe.h5");
    assert_eq!(nested_ext.object_path_bytes(), b"/obj/\xff");
}

#[rstest]
#[case::at_default_threshold_compact(LinkPhaseChange::default(), 8, false)]
#[case::above_default_threshold_dense(LinkPhaseChange::default(), 9, true)]
#[case::custom_threshold_compact(LinkPhaseChange::from_constants::<2, 1>(), 2, false)]
#[case::custom_threshold_dense(LinkPhaseChange::from_constants::<2, 1>(), 3, true)]
#[case::always_dense_single_soft(LinkPhaseChange::AlwaysDense, 1, true)]
fn symbolic_links_trigger_compact_to_dense_phase_change(
    #[case] phase_change: LinkPhaseChange,
    #[case] symbolic_count: usize,
    #[case] expected_dense: bool,
    #[values(false, true)] nested: bool,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        builder.with_root_group_link_phase_change(phase_change);
        for index in 0..symbolic_count {
            let name = format!("link_{index:02}");
            if index % 2 == 0 {
                builder
                    .create_soft_link(&name, SoftLink::new(&format!("/target_{index}")).unwrap());
            } else {
                builder.create_external_link(
                    &name,
                    ExternalLink::new(&format!("file_{index}.h5"), "/value").unwrap(),
                );
            }
        }
    } else {
        builder.create_group_with("target", |group| {
            group.with_link_phase_change(phase_change);
            for index in 0..symbolic_count {
                let name = format!("link_{index:02}");
                if index % 2 == 0 {
                    group.create_soft_link(
                        &name,
                        SoftLink::new(&format!("/target_{index}")).unwrap(),
                    );
                } else {
                    group.create_external_link(
                        &name,
                        ExternalLink::new(&format!("file_{index}.h5"), "/value").unwrap(),
                    );
                }
            }
        });
    }

    let bytes = builder.finish().unwrap();
    let path = if nested { "target" } else { "/" };
    assert_eq!(group_uses_dense_links(&bytes, path), expected_dense);

    let file = File::from_bytes(bytes).unwrap();
    let group = if nested {
        file.group("target").unwrap()
    } else {
        file.root()
    };
    let links: Vec<Link> = group.links().unwrap().collect::<Result<_, _>>().unwrap();
    assert_eq!(links.len(), symbolic_count);
    for index in 0..symbolic_count {
        let name = format!("link_{index:02}");
        let link = group.link(&name).unwrap().unwrap();
        if index % 2 == 0 {
            assert_eq!(
                link.target(),
                &LinkTarget::Soft(SoftLink::new(&format!("/target_{index}")).unwrap())
            );
        } else {
            assert_eq!(
                link.target(),
                &LinkTarget::External(
                    ExternalLink::new(&format!("file_{index}.h5"), "/value").unwrap()
                )
            );
        }
    }
}

#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn creation_order_preserves_interleaved_call_order_with_symbolic_links(
    #[case] order: CreationOrder,
    #[values(false, true)] nested: bool,
    #[values(
        LinkPhaseChange::default(),
        LinkPhaseChange::from_constants::<2, 1>(),
        LinkPhaseChange::AlwaysDense
    )]
    phase_change: LinkPhaseChange,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        builder
            .with_root_group_link_creation_order(order)
            .with_root_group_link_phase_change(phase_change);
        builder.create_soft_link("s_first", SoftLink::new("/d_fourth").unwrap());
        builder.create_group("g_second");
        builder.create_external_link("e_third", ExternalLink::new("ext.h5", "/data").unwrap());
        builder.create_dataset("d_fourth").with_data::<i32>(&[4]);
        let aborted = panic::catch_unwind(AssertUnwindSafe(|| {
            builder.create_group_with("aborted", |_| panic!("aborted"));
        }));
        assert_eq!(
            aborted.unwrap_err().downcast_ref::<&str>(),
            Some(&"aborted")
        );
        builder.commit_datatype("t_fifth", Datatype::i32());
        builder.create_group_with("g_sixth", |child| {
            child.create_dataset("inner").with_data::<i32>(&[6]);
        });
        builder.create_soft_link("s_seventh", SoftLink::new("g_sixth/inner").unwrap());
    } else {
        builder.create_group_with("target", |group| {
            group
                .with_link_creation_order(order)
                .with_link_phase_change(phase_change);
            group.create_soft_link("s_first", SoftLink::new("d_fourth").unwrap());
            group.create_group("g_second");
            group.create_external_link("e_third", ExternalLink::new("ext.h5", "/data").unwrap());
            group.create_dataset("d_fourth").with_data::<i32>(&[4]);
            let aborted = panic::catch_unwind(AssertUnwindSafe(|| {
                group.create_group_with("aborted", |_| panic!("aborted"));
            }));
            assert_eq!(
                aborted.unwrap_err().downcast_ref::<&str>(),
                Some(&"aborted")
            );
            group.commit_datatype("t_fifth", Datatype::i32());
            group.create_group_with("g_sixth", |child| {
                child.create_dataset("inner").with_data::<i32>(&[6]);
            });
            group.create_soft_link("s_seventh", SoftLink::new("g_sixth/inner").unwrap());
        });
    }

    let bytes = builder.finish().unwrap();
    let path = if nested { "target" } else { "/" };
    assert_eq!(
        group_uses_dense_links(&bytes, path),
        phase_change != LinkPhaseChange::default()
    );

    let file = File::from_bytes(bytes).unwrap();
    let group = if nested {
        file.group("target").unwrap()
    } else {
        file.root()
    };
    assert_eq!(group.link_creation_order().unwrap(), order);

    let ordered: Vec<(String, Option<u64>)> = group
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        ordered,
        vec![
            ("s_first".into(), Some(0)),
            ("g_second".into(), Some(1)),
            ("e_third".into(), Some(2)),
            ("d_fourth".into(), Some(3)),
            ("t_fifth".into(), Some(4)),
            ("g_sixth".into(), Some(5)),
            ("s_seventh".into(), Some(6)),
        ]
    );
    assert_eq!(
        group.dataset("s_first").unwrap().read::<i32>().unwrap(),
        [4]
    );
    assert_eq!(
        group.dataset("s_seventh").unwrap().read::<i32>().unwrap(),
        [6]
    );
}

#[test]
fn untracked_group_omits_creation_order_on_symbolic_links() {
    let mut builder = FileBuilder::new();
    builder.create_soft_link("s_first", SoftLink::new("/d").unwrap());
    builder.create_dataset("d").with_data::<i32>(&[1]);
    builder.create_external_link("e_last", ExternalLink::new("a.h5", "/b").unwrap());
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.root().link_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    let links: Vec<(String, Option<u64>)> = file
        .root()
        .links()
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        links,
        vec![
            ("d".into(), None),
            ("s_first".into(), None),
            ("e_last".into(), None),
        ]
    );
}

#[rstest]
fn symbolic_links_work_across_offset_and_length_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(false, true)] dense: bool,
) {
    let mut properties = FileCreateProperties::new()
        .with_offset_width(offsets)
        .with_length_width(lengths);
    if dense {
        properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.create_dataset("value").with_data::<i32>(&[77]);
    builder.create_soft_link("soft", SoftLink::new("/value").unwrap());
    builder.create_external_link("ext", ExternalLink::new("other.h5", "/value").unwrap());
    builder.create_group_with("sub", |group| {
        if dense {
            group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
        }
        group.create_soft_link("to_root", SoftLink::new("/value").unwrap());
        group.create_external_link("sub_ext", ExternalLink::new("sub.h5", "/v").unwrap());
    });

    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);
    assert_eq!(file.dataset("soft").unwrap().read::<i32>().unwrap(), [77]);
    assert_eq!(
        file.dataset("sub/to_root").unwrap().read::<i32>().unwrap(),
        [77]
    );
    assert_eq!(
        file.root().link("ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/value").unwrap())
    );
    assert_eq!(
        file.group("sub")
            .unwrap()
            .link("sub_ext")
            .unwrap()
            .unwrap()
            .target(),
        &LinkTarget::External(ExternalLink::new("sub.h5", "/v").unwrap())
    );
}

#[rstest]
#[case::earliest_to_v18(LibVer::Earliest, LibVer::V18, SuperblockVersion::Two)]
#[case::v18_only(LibVer::V18, LibVer::V18, SuperblockVersion::Two)]
#[case::v110_to_latest(LibVer::V110, LibVer::LATEST, SuperblockVersion::Three)]
fn symbolic_links_honor_libver_bounds(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] expected_superblock: SuperblockVersion,
    #[values(false, true)] dense: bool,
) {
    let mut properties = FileCreateProperties::new().with_libver_bounds(low, high);
    if dense {
        properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    }
    let mut builder = FileBuilder::new();
    builder.with_create_properties(properties);
    builder.create_dataset("data").with_data::<i32>(&[5]);
    builder.create_soft_link("alias", SoftLink::new("/data").unwrap());
    builder.create_external_link("ext", ExternalLink::new("other.h5", "/data").unwrap());

    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.superblock().version(), expected_superblock);
    assert_eq!(file.dataset("alias").unwrap().read::<i32>().unwrap(), [5]);
    assert_eq!(
        file.root().link("ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/data").unwrap())
    );
}

#[rstest]
#[case::default_settings(None)]
#[case::none(Some(FileSpaceSettings::none()))]
#[case::aggr(Some(FileSpaceSettings::aggr()))]
#[case::fsm_aggr(Some(FileSpaceSettings::fsm_aggr().with_persistence(true).build()))]
#[case::page_persistent(Some(FileSpaceSettings::page().with_persistence(true).build()))]
#[case::page_transient(Some(FileSpaceSettings::page().with_persistence(false).build()))]
fn buffered_streaming_and_file_outputs_match_across_file_space_settings(
    #[case] settings: Option<FileSpaceSettings>,
    #[values(false, true)] dense: bool,
) {
    let build = || {
        let mut properties = FileCreateProperties::new()
            .with_userblock(UserblockSize::try_from(4096).unwrap())
            .with_root_group_link_creation_order(CreationOrder::Indexed);
        if dense {
            properties = properties.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
        }
        if let Some(settings) = settings {
            properties = properties.with_file_space_settings(settings);
        }
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        builder.create_soft_link("alias", SoftLink::new("/nested/data").unwrap());
        builder.create_external_link("ext", ExternalLink::new("other.h5", "/data").unwrap());
        builder.create_group_with("nested", |group| {
            group.with_link_creation_order(CreationOrder::Tracked);
            if dense {
                group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
            }
            group.create_dataset("data").with_data::<i32>(&[9, 10]);
            group.create_soft_link("local", SoftLink::new("data").unwrap());
        });
        builder
    };

    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, buffered);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("symbolic-links.h5");
    build().write(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), buffered);
    dir.close().unwrap();

    let file = File::from_bytes(buffered).unwrap();
    assert_eq!(
        file.dataset("alias").unwrap().read::<i32>().unwrap(),
        [9, 10]
    );
    assert_eq!(
        file.dataset("nested/local").unwrap().read::<i32>().unwrap(),
        [9, 10]
    );
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::slash("a/b")]
#[case::embedded_nul("a\0b")]
fn invalid_symbolic_link_names_fail_at_finalization(
    #[case] bad_name: &str,
    #[values(false, true)] external: bool,
    #[values(false, true)] nested: bool,
) {
    let mut builder = FileBuilder::new();
    if !nested {
        if external {
            builder.create_external_link(bad_name, ExternalLink::new("f.h5", "/d").unwrap());
        } else {
            builder.create_soft_link(bad_name, SoftLink::new("/d").unwrap());
        }
    } else {
        builder.create_group_with("g", |group| {
            if external {
                group.create_external_link(bad_name, ExternalLink::new("f.h5", "/d").unwrap());
            } else {
                group.create_soft_link(bad_name, SoftLink::new("/d").unwrap());
            }
        });
    }

    let Error::Format(error) = builder.finish().unwrap_err() else {
        panic!("expected InvalidLinkName");
    };
    assert_eq!(error, FormatError::InvalidLinkName(bad_name.into()));
}

#[rstest]
#[case::soft_and_dataset(ChildKind::Soft, ChildKind::Dataset)]
#[case::soft_and_group(ChildKind::Soft, ChildKind::Group)]
#[case::soft_and_committed(ChildKind::Soft, ChildKind::Committed)]
#[case::soft_and_soft(ChildKind::Soft, ChildKind::Soft)]
#[case::soft_and_external(ChildKind::Soft, ChildKind::External)]
#[case::external_and_dataset(ChildKind::External, ChildKind::Dataset)]
#[case::external_and_group(ChildKind::External, ChildKind::Group)]
#[case::external_and_committed(ChildKind::External, ChildKind::Committed)]
#[case::external_and_external(ChildKind::External, ChildKind::External)]
fn duplicate_link_names_with_symbolic_links_fail_in_compact_and_dense_groups(
    #[case] first: ChildKind,
    #[case] second: ChildKind,
    #[values(false, true)] nested: bool,
    #[values(LinkPhaseChange::default(), LinkPhaseChange::AlwaysDense)]
    phase_change: LinkPhaseChange,
) {
    let mut builder = FileBuilder::new();
    let add_to_root = |builder: &mut FileBuilder, kind: ChildKind| match kind {
        ChildKind::Dataset => {
            builder.create_dataset("dup").with_data::<i32>(&[1]);
        }
        ChildKind::Group => {
            builder.create_group("dup");
        }
        ChildKind::Committed => {
            builder.commit_datatype("dup", Datatype::i32());
        }
        ChildKind::Soft => {
            builder.create_soft_link("dup", SoftLink::new("/target").unwrap());
        }
        ChildKind::External => {
            builder.create_external_link("dup", ExternalLink::new("f.h5", "/t").unwrap());
        }
    };
    if !nested {
        builder.with_root_group_link_phase_change(phase_change);
        add_to_root(&mut builder, first);
        add_to_root(&mut builder, second);
    } else {
        builder.create_group_with("g", |group| {
            group.with_link_phase_change(phase_change);
            for kind in [first, second] {
                match kind {
                    ChildKind::Dataset => {
                        group.create_dataset("dup").with_data::<i32>(&[1]);
                    }
                    ChildKind::Group => {
                        group.create_group("dup");
                    }
                    ChildKind::Committed => {
                        group.commit_datatype("dup", Datatype::i32());
                    }
                    ChildKind::Soft => {
                        group.create_soft_link("dup", SoftLink::new("/target").unwrap());
                    }
                    ChildKind::External => {
                        group.create_external_link("dup", ExternalLink::new("f.h5", "/t").unwrap());
                    }
                }
            }
        });
    }

    let Error::Format(error) = builder.finish().unwrap_err() else {
        panic!("expected DuplicateLinkName");
    };
    assert_eq!(error, FormatError::DuplicateLinkName("dup".into()));
}

#[rstest]
#[case::soft(false)]
#[case::external(true)]
fn oversized_compact_symbolic_link_reports_object_header_message_too_large(#[case] external: bool) {
    let mut builder = FileBuilder::new();
    if external {
        let filename = "f".repeat(usize::from(u16::MAX) - 4);
        builder.create_external_link("big", ExternalLink::new(&filename, "o").unwrap());
    } else {
        let target = "a".repeat(usize::from(u16::MAX));
        builder.create_soft_link("big", SoftLink::new(&target).unwrap());
    }
    let Error::Format(error) = builder.finish().unwrap_err() else {
        panic!("expected ObjectHeaderMessageTooLarge");
    };
    let FormatError::ObjectHeaderMessageTooLarge { message_type, size } = error else {
        panic!("expected ObjectHeaderMessageTooLarge, got {error:?}");
    };
    assert_eq!(message_type, MessageType::LINK.to_u16());
    assert!(
        size > usize::from(u16::MAX),
        "expected size > 65535, got {size}"
    );
}

#[rstest]
#[case::soft(false)]
#[case::external(true)]
fn oversized_dense_symbolic_link_reports_dense_link_object_too_large(#[case] external: bool) {
    let mut builder = FileBuilder::new();
    builder.with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    if external {
        let filename = "f".repeat(4_100);
        builder.create_external_link("big", ExternalLink::new(&filename, "/o").unwrap());
    } else {
        let target = "a".repeat(4_100);
        builder.create_soft_link("big", SoftLink::new(&target).unwrap());
    }
    let Error::Format(error) = builder.finish().unwrap_err() else {
        panic!("expected DenseLinkObjectTooLarge");
    };
    let FormatError::DenseLinkObjectTooLarge { size, limit } = error else {
        panic!("expected DenseLinkObjectTooLarge, got {error:?}");
    };
    assert_eq!(limit, 4096);
    assert!(size > limit, "expected size > 4096, got {size}");
}

#[derive(Clone, Copy)]
enum ChildKind {
    Committed,
    Dataset,
    External,
    Group,
    Soft,
}

fn group_uses_dense_links(bytes: &[u8], path: &str) -> bool {
    let sb = superblock::read(bytes).unwrap().superblock;
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let address = group::v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(bytes, AddressMap::from_effective_base(sb.base_address())),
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
    let info = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::LINK_INFO)
        .unwrap()
        .1
        .decode::<LinkInfoMessage>(widths.offsets)
        .unwrap()
        .into_value();
    info.fractal_heap_address().is_some()
}

fn build_raw_non_utf8_symbolic_links_file() -> Vec<u8> {
    let widths = Widths::EIGHT;
    let link_info = LinkInfoBody::new(
        LinkInfoWidth::Eight,
        None,
        None,
        None,
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let group_info = WireGroupInfo {
        phase_change: None,
        estimates: None,
    }
    .build();
    let root_header = V2ObjectHeader::new()
        .message(Message::new(WireMessageType::LINK_INFO, &link_info))
        .message(Message::new(WireMessageType::GROUP_INFO, &group_info))
        .message(Message::new(
            WireMessageType::LINK,
            &SymbolicLink::soft_bytes("raw_soft", b"/raw/\xff/target").build(),
        ))
        .message(Message::new(
            WireMessageType::LINK,
            &SymbolicLink::external_bytes("raw_ext", b"file_\xfe.h5", b"/obj/\xff").build(),
        ))
        .build();
    let superblock_len = V2Superblock::new(widths).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let root_address = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(widths)
        .root_header_address(root_address)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

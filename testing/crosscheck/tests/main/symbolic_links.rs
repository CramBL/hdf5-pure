#![cfg(feature = "libhdf5")]

use hdf5_pure::{
    CreationOrder, Datatype, ExternalLink, FileBuilder, FileCreateProperties, LibVer,
    LinkPhaseChange, SoftLink,
};
use libhdf5::plist::group_create::LinkCreationOrder;
use libhdf5::{
    GroupStorageType, IndexType, IterationOrder, LinkType, MajorErrorCode, MinorErrorCode,
};
use rstest::rstest;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::native::soft_link::{self, NativeLink};

#[rstest]
#[case::v18_compact(LibVer::V18, LinkPhaseChange::default(), GroupStorageType::Compact)]
#[case::v18_dense(LibVer::V18, LinkPhaseChange::AlwaysDense, GroupStorageType::Dense)]
#[cfg_attr(
    feature = "__libhdf5-1.10",
    case::v110_compact(LibVer::V110, LinkPhaseChange::default(), GroupStorageType::Compact)
)]
#[cfg_attr(
    feature = "__libhdf5-1.10",
    case::v110_dense(LibVer::V110, LinkPhaseChange::AlwaysDense, GroupStorageType::Dense)
)]
fn libhdf5_reads_vtk_hdf_and_soft_links_written_by_builders(
    #[case] libver: LibVer,
    #[case] phase_change: LinkPhaseChange,
    #[case] expected_storage: GroupStorageType,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("soft.h5");

    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::Earliest, libver)
        .with_root_group_link_phase_change(phase_change);
    let vtk = builder.create_group("VTKHDF");
    let geometry = vtk.create_group("geometry");
    geometry
        .create_dataset("points")
        .with_data::<f64>(&[1.5, 2.5, 3.5]);
    let assembly = builder.create_group("Assembly");
    assembly.with_link_phase_change(phase_change);
    assembly.create_soft_link("geometry", SoftLink::new("/VTKHDF/geometry").unwrap());
    assembly.create_soft_link("chain", SoftLink::new("geometry/points").unwrap());
    assembly.create_soft_link("dangling", SoftLink::new("/missing/target").unwrap());

    builder.create_dataset("root_ds").with_data::<i32>(&[42]);
    builder.create_soft_link("root_rel", SoftLink::new("root_ds").unwrap());
    builder.create_soft_link(
        "root_abs",
        SoftLink::new("/VTKHDF/geometry/points").unwrap(),
    );
    builder.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.group("/").unwrap().info().unwrap().storage_type,
        expected_storage
    );
    assert_eq!(
        file.group("Assembly").unwrap().info().unwrap().storage_type,
        expected_storage
    );
    assert_eq!(
        file.dataset("Assembly/geometry/points")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
        [1.5, 2.5, 3.5]
    );
    assert_eq!(
        file.dataset("Assembly/chain")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
        [1.5, 2.5, 3.5]
    );
    assert_eq!(
        file.dataset("root_rel").unwrap().read_raw::<i32>().unwrap(),
        [42]
    );
    assert_eq!(
        file.dataset("root_abs").unwrap().read_raw::<f64>().unwrap(),
        [1.5, 2.5, 3.5]
    );

    let dangling_err = file.dataset("Assembly/dangling").unwrap_err();
    assert!(
        dangling_err.contains_major(MajorErrorCode::SymbolTable),
        "{dangling_err:?}"
    );
    assert!(
        dangling_err.contains_minor(MinorErrorCode::NotFound),
        "{dangling_err:?}"
    );

    #[cfg(feature = "__libhdf5-1.10")]
    {
        let mut assembly_links = soft_link::native_links(&file, "/Assembly");
        assembly_links.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            assembly_links,
            vec![
                (
                    "chain".into(),
                    NativeLink::Soft {
                        target: "geometry/points".into(),
                    },
                ),
                (
                    "dangling".into(),
                    NativeLink::Soft {
                        target: "/missing/target".into(),
                    },
                ),
                (
                    "geometry".into(),
                    NativeLink::Soft {
                        target: "/VTKHDF/geometry".into(),
                    },
                ),
            ]
        );
    }

    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::v18_compact(LibVer::V18, LinkPhaseChange::default(), GroupStorageType::Compact)]
#[case::v18_dense(LibVer::V18, LinkPhaseChange::AlwaysDense, GroupStorageType::Dense)]
#[cfg_attr(
    feature = "__libhdf5-1.10",
    case::v110_compact(LibVer::V110, LinkPhaseChange::default(), GroupStorageType::Compact)
)]
#[cfg_attr(
    feature = "__libhdf5-1.10",
    case::v110_dense(LibVer::V110, LinkPhaseChange::AlwaysDense, GroupStorageType::Dense)
)]
fn libhdf5_reads_datasets_through_external_links_written_by_builders(
    #[case] libver: LibVer,
    #[case] phase_change: LinkPhaseChange,
    #[case] expected_storage: GroupStorageType,
) {
    let dir = tempfile::tempdir().unwrap();
    let target_path = dir.path().join("target.h5");
    let source_path = dir.path().join("source.h5");

    let mut target_builder = FileBuilder::new();
    target_builder.with_libver_bounds(LibVer::Earliest, libver);
    target_builder
        .create_group("data")
        .create_dataset("values")
        .with_data::<i32>(&[10, 20, 30]);
    target_builder.write(&target_path).unwrap();

    let mut source_builder = FileBuilder::new();
    source_builder
        .with_libver_bounds(LibVer::Earliest, libver)
        .with_root_group_link_phase_change(phase_change);
    source_builder.create_external_link(
        "ext_root_ds",
        ExternalLink::new("target.h5", "/data/values").unwrap(),
    );
    source_builder.create_group_with("links", |group| {
        group.with_link_phase_change(phase_change);
        group.create_external_link(
            "ext_group",
            ExternalLink::new("target.h5", "/data").unwrap(),
        );
    });
    source_builder.write(&source_path).unwrap();

    let file = libhdf5::File::open(&source_path).unwrap();
    assert_eq!(
        file.group("/").unwrap().info().unwrap().storage_type,
        expected_storage
    );
    assert_eq!(
        file.group("links").unwrap().info().unwrap().storage_type,
        expected_storage
    );
    assert_eq!(
        file.dataset("ext_root_ds")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [10, 20, 30]
    );
    assert_eq!(
        file.dataset("links/ext_group/values")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [10, 20, 30]
    );

    #[cfg(feature = "__libhdf5-1.10")]
    {
        let links = soft_link::native_links(&file, "/links");
        assert_eq!(
            links,
            vec![(
                "ext_group".into(),
                NativeLink::External {
                    filename: "target.h5".into(),
                    object_path: "/data".into(),
                },
            )]
        );
    }

    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::v18_tracked_compact(LibVer::V18, CreationOrder::Tracked, LinkPhaseChange::default())]
#[case::v18_indexed_compact(LibVer::V18, CreationOrder::Indexed, LinkPhaseChange::default())]
#[case::v18_tracked_dense(LibVer::V18, CreationOrder::Tracked, LinkPhaseChange::AlwaysDense)]
#[case::v18_indexed_dense(LibVer::V18, CreationOrder::Indexed, LinkPhaseChange::AlwaysDense)]
#[cfg_attr(
    feature = "__libhdf5-1.10",
    case::v110_indexed_dense(LibVer::V110, CreationOrder::Indexed, LinkPhaseChange::AlwaysDense)
)]
fn libhdf5_reads_interleaved_creation_order_with_symbolic_links(
    #[case] libver: LibVer,
    #[case] order: CreationOrder,
    #[case] phase_change: LinkPhaseChange,
    #[values(false, true)] nested: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("symbolic-corder.h5");

    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new().with_libver_bounds(LibVer::Earliest, libver),
    );
    if !nested {
        builder
            .with_root_group_link_creation_order(order)
            .with_root_group_link_phase_change(phase_change);
        builder.create_soft_link("s_zero", SoftLink::new("/d_three").unwrap());
        builder.create_group("g_one");
        builder.create_external_link("e_two", ExternalLink::new("other.h5", "/v").unwrap());
        builder.create_dataset("d_three").with_data::<i32>(&[3]);
        builder.commit_datatype("t_four", Datatype::i32());
    } else {
        builder.create_group_with("target", |group| {
            group
                .with_link_creation_order(order)
                .with_link_phase_change(phase_change);
            group.create_soft_link("s_zero", SoftLink::new("d_three").unwrap());
            group.create_group("g_one");
            group.create_external_link("e_two", ExternalLink::new("other.h5", "/v").unwrap());
            group.create_dataset("d_three").with_data::<i32>(&[3]);
            group.commit_datatype("t_four", Datatype::i32());
        });
    }
    builder.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let group_path = if nested { "/target" } else { "/" };
    let group = file.group(group_path).unwrap();
    let expected_storage = if phase_change == LinkPhaseChange::AlwaysDense {
        GroupStorageType::Dense
    } else {
        GroupStorageType::Compact
    };
    assert_eq!(group.info().unwrap().storage_type, expected_storage);
    let expected_policy = match order {
        CreationOrder::Untracked => LinkCreationOrder::Untracked,
        CreationOrder::Tracked => LinkCreationOrder::Tracked,
        CreationOrder::Indexed => LinkCreationOrder::Indexed,
    };
    assert_eq!(
        group.gcpl().unwrap().get_link_creation_order().unwrap(),
        expected_policy
    );

    let index_type =
        if order == CreationOrder::Indexed || expected_storage == GroupStorageType::Compact {
            IndexType::CreationOrder
        } else {
            IndexType::Name
        };
    let mut visited: Vec<(String, LinkType, Option<i64>)> = group
        .links(index_type, IterationOrder::Increasing)
        .unwrap()
        .into_iter()
        .map(|(name, info)| (name, info.link_type, info.creation_order))
        .collect();
    if index_type == IndexType::Name {
        visited.sort_by_key(|(_, _, corder)| *corder);
    }
    assert_eq!(
        visited,
        vec![
            ("s_zero".into(), LinkType::Soft, Some(0)),
            ("g_one".into(), LinkType::Hard, Some(1)),
            ("e_two".into(), LinkType::External, Some(2)),
            ("d_three".into(), LinkType::Hard, Some(3)),
            ("t_four".into(), LinkType::Hard, Some(4)),
        ]
    );
    assert_eq!(
        group.dataset("s_zero").unwrap().read_raw::<i32>().unwrap(),
        [3]
    );

    drop(group);
    file.close().unwrap();
    dir.close().unwrap();
}

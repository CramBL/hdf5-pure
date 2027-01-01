#![cfg(feature = "libhdf5")]

use std::fs;
use std::path::Path;

use hdf5_pure::CreationOrder;
use hdf5_pure::Datatype;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::ExternalLink;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::GroupBuilder;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::LengthWidth;
use hdf5_pure::LibVer;
use hdf5_pure::LinkPhaseChange;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::OffsetWidth;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::SoftLink;
use hdf5_pure::UserblockSize;
use libhdf5::GroupStorageType;
use libhdf5::IndexType;
use libhdf5::IterationOrder;
use libhdf5::plist::group_create::LinkCreationOrder;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::plist::group_create::LinkPhaseChange as NativeLinkPhaseChange;
use rstest::rstest;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::native::creation_order;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::session;

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::empty_default(LinkPhaseChange::default(), 0)]
#[case::empty_always_dense(LinkPhaseChange::AlwaysDense, 0)]
#[case::one_always_dense(LinkPhaseChange::AlwaysDense, 1)]
#[case::compact_interleaved(LinkPhaseChange::default(), 6)]
#[case::dense_interleaved(LinkPhaseChange::default(), 13)]
#[case::multi_block_dense(LinkPhaseChange::default(), 60)]
fn libhdf5_reads_created_link_creation_order_flags_and_call_order(
    #[case] phase_change: LinkPhaseChange,
    #[case] count: usize,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    order: CreationOrder,
    #[values(Target::Root, Target::Nested)] target: Target,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("created.h5");
    let properties = FileCreateProperties::new().with_userblock(UserblockSize::MIN);
    let expected = write_target_file(
        &path,
        target,
        order,
        phase_change,
        count,
        properties,
        streaming,
    );

    let dense = count > usize::from(phase_change.max_compact());
    assert_libhdf5_link_order(&path, target.path(), order, dense, &expected);
    assert_libhdf5_interleaved_contents(&path, target.path(), count);
    dir.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::page(FileSpaceSettings::page().with_persistence(true).build())]
fn libhdf5_reads_creation_order_across_file_space_strategies(
    #[case] settings: FileSpaceSettings,
    #[values(CreationOrder::Tracked, CreationOrder::Indexed)] order: CreationOrder,
    #[values(false, true)] dense: bool,
    #[values(Target::Root, Target::Nested)] target: Target,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strategy.h5");
    let phase_change = if dense {
        LinkPhaseChange::AlwaysDense
    } else {
        LinkPhaseChange::default()
    };
    let properties = FileCreateProperties::new()
        .with_userblock(UserblockSize::try_from(4096).unwrap())
        .with_file_space_settings(settings);
    let expected = write_target_file(&path, target, order, phase_change, 6, properties, false);

    assert_libhdf5_link_order(&path, target.path(), order, dense, &expected);
    dir.close().unwrap();
}

#[rstest]
#[case::empty(0)]
#[case::compact(6)]
#[case::dense(13)]
fn libhdf5_reads_creation_order_under_v18_libver_bounds(
    #[case] count: usize,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    order: CreationOrder,
    #[values(Target::Root, Target::Nested)] target: Target,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18.h5");
    let phase_change = LinkPhaseChange::default();
    let properties = FileCreateProperties::new()
        .with_userblock(UserblockSize::MIN)
        .with_libver_bounds(LibVer::Earliest, LibVer::V18);
    let expected = write_target_file(
        &path,
        target,
        order,
        phase_change,
        count,
        properties,
        streaming,
    );

    assert_libhdf5_link_order(
        &path,
        target.path(),
        order,
        count > usize::from(phase_change.max_compact()),
        &expected,
    );
    assert_libhdf5_interleaved_contents(&path, target.path(), count);
    dir.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
fn libhdf5_reads_creation_order_across_offset_and_length_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[values(CreationOrder::Tracked, CreationOrder::Indexed)] order: CreationOrder,
    #[values(false, true)] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("widths.h5");
    let phase_change = if dense {
        LinkPhaseChange::AlwaysDense
    } else {
        LinkPhaseChange::default()
    };
    let properties = FileCreateProperties::new()
        .with_offset_width(offsets)
        .with_length_width(lengths);
    let expected = write_target_file(
        &path,
        Target::Root,
        order,
        phase_change,
        4,
        properties,
        false,
    );

    assert_libhdf5_link_order(&path, "/", order, dense, &expected);
    dir.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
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
fn libhdf5_reads_mixed_creation_order_policies_in_one_file(
    #[case] root_order: CreationOrder,
    #[case] parent_order: CreationOrder,
    #[case] child_order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.h5");

    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new().with_root_group_link_creation_order(root_order),
    );
    builder.create_dataset("z_root").with_data::<i32>(&[1]);
    builder.create_group_with("parent", |parent| {
        parent.with_link_creation_order(parent_order);
        parent.create_dataset("z_parent").with_data::<i32>(&[2]);
        let child = parent.create_group("child");
        child
            .with_link_creation_order(child_order)
            .with_link_phase_change(LinkPhaseChange::AlwaysDense);
        child.create_dataset("z_child").with_data::<i32>(&[3]);
        child.commit_datatype("a_type", Datatype::i32());
    });
    builder.write(&path).unwrap();

    assert_libhdf5_link_order(
        &path,
        "/",
        root_order,
        false,
        &[("z_root".into(), 0), ("parent".into(), 1)],
    );
    assert_libhdf5_link_order(
        &path,
        "parent",
        parent_order,
        false,
        &[("z_parent".into(), 0), ("child".into(), 1)],
    );
    assert_libhdf5_link_order(
        &path,
        "parent/child",
        child_order,
        true,
        &[("z_child".into(), 0), ("a_type".into(), 1)],
    );
    dir.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::tracked(CreationOrder::Tracked)]
#[case::indexed(CreationOrder::Indexed)]
fn libhdf5_verifies_in_place_edits_and_continues_creation_order_on_written_groups(
    #[case] order: CreationOrder,
    #[values(Target::Root, Target::Nested)] target: Target,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edited.h5");
    write_target_file(
        &path,
        target,
        order,
        COMPACT_LIMIT_TWO,
        2,
        FileCreateProperties::new(),
        false,
    );

    let file = session::open_rw(&path).unwrap();
    let group = file.group(target.path()).unwrap();
    group
        .create_dataset("c_added_by_pure", |dataset| {
            dataset.with_data::<i32>(&[100]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    let first_name = interleaved_name(0);
    let second_name = interleaved_name(1);
    assert_libhdf5_link_order_with_next(
        &path,
        target.path(),
        order,
        true,
        3,
        &[
            (first_name.clone(), 0),
            (second_name.clone(), 1),
            ("c_added_by_pure".into(), 2),
        ],
    );

    let file = session::open_rw(&path).unwrap();
    let group = file.group(target.path()).unwrap();
    group.delete(&first_name).unwrap();
    group
        .create_dataset("a_after_delete", |dataset| {
            dataset.with_data::<i32>(&[101]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    let native_group_path = if matches!(target, Target::Root) {
        "b_added_by_libhdf5".to_owned()
    } else {
        format!("{}/b_added_by_libhdf5", target.path())
    };
    creation_order::add_reference_group(&path, &native_group_path);

    assert_libhdf5_link_order_with_next(
        &path,
        target.path(),
        order,
        true,
        5,
        &[
            (second_name, 1),
            ("c_added_by_pure".into(), 2),
            ("a_after_delete".into(), 3),
            ("b_added_by_libhdf5".into(), 4),
        ],
    );
    dir.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::default_compact(LinkPhaseChange::default(), false)]
#[case::always_dense(LinkPhaseChange::AlwaysDense, true)]
#[case::custom_dense(COMPACT_LIMIT_TWO, true)]
fn libhdf5_verifies_staged_group_creation_order_and_interleaved_link_order(
    #[case] phase_change: LinkPhaseChange,
    #[case] expect_dense: bool,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged-creation-order.h5");
    let foreign_path = dir.path().join("foreign.h5");

    let mut foreign_builder = FileBuilder::new();
    foreign_builder
        .create_dataset("foreign_ds")
        .with_data::<i32>(&[77]);
    foreign_builder.write(&foreign_path).unwrap();
    let foreign = File::open(&foreign_path).unwrap();

    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&[11]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_group_with("in_place", |group| {
            group
                .with_link_phase_change(phase_change)
                .with_link_creation_order(order);
            group.create_soft_link("z_soft", SoftLink::new("/seed").unwrap());
            group.create_dataset("y_refs", |dataset| {
                dataset.with_path_references(&["in_place/a_target"]);
            });
            group.create_group_with("x_sub", |sub| {
                sub.create_dataset("inner", |dataset| {
                    dataset.with_data::<i32>(&[5]);
                });
            });
            group.create_external_link("w_ext", ExternalLink::new("other.h5", "/payload").unwrap());
            group.create_dataset("a_target", |dataset| {
                dataset.with_data::<i32>(&[42]);
            });
        })
        .unwrap();
    file.copy("/seed", "/in_place/v_same").unwrap();
    file.copy_from(&foreign, "/foreign_ds", "/in_place/u_cross")
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    foreign.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    let native_group = native.group("in_place").unwrap();
    assert_eq!(
        native_group
            .gcpl()
            .unwrap()
            .get_link_phase_change()
            .unwrap(),
        NativeLinkPhaseChange {
            max_compact: u32::from(phase_change.max_compact()),
            min_dense: u32::from(phase_change.min_dense()),
        }
    );
    assert_eq!(
        native_group
            .dataset("a_target")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [42]
    );
    assert_eq!(
        native_group
            .dataset("v_same")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [11]
    );
    assert_eq!(
        native_group
            .dataset("u_cross")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [77]
    );
    drop(native_group);
    native.close().unwrap();

    assert_libhdf5_link_order_with_next(
        &path,
        "in_place",
        order,
        expect_dense,
        7,
        &[
            ("z_soft".into(), 0),
            ("y_refs".into(), 1),
            ("x_sub".into(), 2),
            ("w_ext".into(), 3),
            ("a_target".into(), 4),
            ("v_same".into(), 5),
            ("u_cross".into(), 6),
        ],
    );

    let file = session::open_rw(&path).unwrap();
    let group = file.group("in_place").unwrap();
    group.delete("x_sub").unwrap();
    group
        .create_dataset("b_added_by_pure", |dataset| {
            dataset.with_data::<i32>(&[99]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();

    creation_order::add_reference_group(&path, "in_place/c_added_by_libhdf5");

    assert_libhdf5_link_order_with_next(
        &path,
        "in_place",
        order,
        expect_dense,
        9,
        &[
            ("z_soft".into(), 0),
            ("y_refs".into(), 1),
            ("w_ext".into(), 3),
            ("a_target".into(), 4),
            ("v_same".into(), 5),
            ("u_cross".into(), 6),
            ("b_added_by_pure".into(), 7),
            ("c_added_by_libhdf5".into(), 8),
        ],
    );
    dir.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum Target {
    Nested,
    Root,
}

impl Target {
    fn path(self) -> &'static str {
        match self {
            Self::Root => "/",
            Self::Nested => "parent/group",
        }
    }
}

fn native_order(order: CreationOrder) -> LinkCreationOrder {
    match order {
        CreationOrder::Untracked => LinkCreationOrder::Untracked,
        CreationOrder::Tracked => LinkCreationOrder::Tracked,
        CreationOrder::Indexed => LinkCreationOrder::Indexed,
    }
}

fn interleaved_name(index: usize) -> String {
    match index {
        0 => "z_k69209".into(),
        1 => "a_k155448".into(),
        _ => {
            let prefix = char::from(b'z' - u8::try_from(index % 26).unwrap());
            format!("{prefix}_entry_{index:03}_λ")
        }
    }
}

fn write_target_file(
    path: &Path,
    target: Target,
    order: CreationOrder,
    phase_change: LinkPhaseChange,
    count: usize,
    properties: FileCreateProperties,
    streaming: bool,
) -> Vec<(String, u64)> {
    let mut builder = FileBuilder::new();
    let expected = match target {
        Target::Root => {
            builder.with_create_properties(
                properties
                    .with_root_group_link_creation_order(order)
                    .with_root_group_link_phase_change(phase_change),
            );
            populate_root(&mut builder, count)
        }
        Target::Nested => {
            builder.with_create_properties(properties);
            let mut expected = Vec::new();
            builder.create_group_with("parent", |parent| {
                parent.create_group_with("group", |group| {
                    group
                        .with_link_creation_order(order)
                        .with_link_phase_change(phase_change);
                    expected = populate_group(group, count);
                });
            });
            expected
        }
    };
    if streaming {
        let mut output = fs::File::create(path).unwrap();
        builder.finish_to(&mut output).unwrap();
        drop(output);
    } else {
        builder.write(path).unwrap();
    }
    expected
}

fn populate_root(builder: &mut FileBuilder, count: usize) -> Vec<(String, u64)> {
    let mut expected = Vec::with_capacity(count);
    for index in 0..count {
        let name = interleaved_name(index);
        match index % 4 {
            0 => {
                builder
                    .create_dataset(&name)
                    .with_data::<i32>(&[i32::try_from(index).unwrap(), 17]);
            }
            1 => {
                let child = builder.create_group(&name);
                child.create_dataset("payload").with_data::<i32>(&[23]);
            }
            2 => {
                builder.commit_datatype(&name, Datatype::i32());
            }
            _ => {
                builder.create_group_with(&name, |child| {
                    child.create_dataset("payload").with_data::<i32>(&[29]);
                });
            }
        }
        expected.push((name, u64::try_from(index).unwrap()));
    }
    expected
}

fn populate_group(builder: &mut GroupBuilder, count: usize) -> Vec<(String, u64)> {
    let mut expected = Vec::with_capacity(count);
    for index in 0..count {
        let name = interleaved_name(index);
        match index % 4 {
            0 => {
                builder
                    .create_dataset(&name)
                    .with_data::<i32>(&[i32::try_from(index).unwrap(), 17]);
            }
            1 => {
                let child = builder.create_group(&name);
                child.create_dataset("payload").with_data::<i32>(&[23]);
            }
            2 => {
                builder.commit_datatype(&name, Datatype::i32());
            }
            _ => {
                builder.create_group_with(&name, |child| {
                    child.create_dataset("payload").with_data::<i32>(&[29]);
                });
            }
        }
        expected.push((name, u64::try_from(index).unwrap()));
    }
    expected
}

fn assert_libhdf5_link_order(
    path: &Path,
    group_path: &str,
    order: CreationOrder,
    dense: bool,
    expected: &[(String, u64)],
) {
    assert_libhdf5_link_order_with_next(
        path,
        group_path,
        order,
        dense,
        u64::try_from(expected.len()).unwrap(),
        expected,
    );
}

fn assert_libhdf5_link_order_with_next(
    path: &Path,
    group_path: &str,
    order: CreationOrder,
    dense: bool,
    expected_next: u64,
    expected: &[(String, u64)],
) {
    let native = libhdf5::File::open(path).unwrap();
    let group = native.group(group_path).unwrap();
    assert_eq!(
        group.gcpl().unwrap().get_link_creation_order().unwrap(),
        native_order(order)
    );
    let info = group.info().unwrap();
    assert_eq!(info.nlinks, u64::try_from(expected.len()).unwrap());
    assert_eq!(
        info.storage_type,
        if dense {
            GroupStorageType::Dense
        } else {
            GroupStorageType::Compact
        }
    );
    match order {
        CreationOrder::Untracked => {
            assert_eq!(info.max_corder, 0);
            let links = group
                .links(IndexType::Name, IterationOrder::Increasing)
                .unwrap();
            let mut expected_names: Vec<String> =
                expected.iter().map(|(name, _)| name.clone()).collect();
            expected_names.sort();
            let mut actual_names = Vec::with_capacity(links.len());
            for (name, link_info) in links {
                assert_eq!(link_info.creation_order, None);
                actual_names.push(name);
            }
            actual_names.sort();
            assert_eq!(actual_names, expected_names);
            for (name, _) in expected {
                assert_eq!(group.link_info(name).unwrap().creation_order, None);
            }
        }
        CreationOrder::Tracked | CreationOrder::Indexed => {
            assert_eq!(info.max_corder, i64::try_from(expected_next).unwrap());
            let links = group
                .links(IndexType::CreationOrder, IterationOrder::Increasing)
                .unwrap();
            let actual: Vec<(String, u64)> = links
                .into_iter()
                .map(|(name, link_info)| {
                    (
                        name,
                        u64::try_from(link_info.creation_order.unwrap()).unwrap(),
                    )
                })
                .collect();
            assert_eq!(actual, expected);
            for (name, expected_corder) in expected {
                assert_eq!(
                    group.link_info(name).unwrap().creation_order,
                    Some(i64::try_from(*expected_corder).unwrap())
                );
            }
        }
    }
    drop(group);
    native.close().unwrap();
}

fn assert_libhdf5_interleaved_contents(path: &Path, group_path: &str, count: usize) {
    let native = libhdf5::File::open(path).unwrap();
    let group = native.group(group_path).unwrap();
    for index in 0..count {
        let name = interleaved_name(index);
        match index % 4 {
            0 => assert_eq!(
                group.dataset(&name).unwrap().read_raw::<i32>().unwrap(),
                [i32::try_from(index).unwrap(), 17]
            ),
            1 => assert_eq!(
                group
                    .group(&name)
                    .unwrap()
                    .dataset("payload")
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [23]
            ),
            2 => assert_eq!(
                group
                    .committed_datatype(&name)
                    .unwrap()
                    .as_datatype()
                    .size(),
                4
            ),
            _ => assert_eq!(
                group
                    .group(&name)
                    .unwrap()
                    .dataset("payload")
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [29]
            ),
        }
    }
    drop(group);
    native.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
const COMPACT_LIMIT_TWO: LinkPhaseChange = LinkPhaseChange::from_constants::<2, 1>();
